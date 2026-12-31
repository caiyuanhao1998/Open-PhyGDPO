"""Run Kiwi-Edit-5B + FastWan on case 016 or a custom edit."""
import argparse
import json
import math
import os
import shutil
from pathlib import Path

# Full-resolution FP32 VAE decoding can fragment a 24 GB GPU.
if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from assets import ADAPTER, BASE, DATA, FASTWAN, STUDIO, TEST_CASE, check_hash
from model import Kiwi, adapter_rank
from PIL import Image
from video import (
    conditions,
    load_vae,
    read_video,
    release_memory,
    validate_size,
    write_video,
)


def report(fraction, message):
    """Send the same progress events as the other local Gradio workers."""
    print("PROGRESS " + json.dumps([fraction, message]), flush=True)


def report_step(done, total):
    # Report completed GPU work, not kernels queued by the host.
    torch.cuda.current_stream().synchronize()
    report(0.25 + 0.50 * done / total, f"Editing video · step {done} of {total}")


def report_frames(done, total):
    report(0.78 + 0.20 * done / total, f"Decoding video · {done} of {total} frames")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--weights", choices=("base", "phygdpo"), help="Select one model. Omit to run both.")
    choice.add_argument("--base-only", dest="weights", action="store_const", const="base", help=argparse.SUPPRESS)
    choice.add_argument("--adapter-only", dest="weights", action="store_const", const="phygdpo", help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--width", type=int, default=TEST_CASE["width"])
    parser.add_argument("--height", type=int, default=TEST_CASE["height"])
    parser.add_argument("--frames", type=int, default=TEST_CASE["frames"])
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument(
        "--fast-decode",
        action=argparse.BooleanOptionalAction,
        help="Decode in FP16 with FP32 retry (default with FastWan)",
    )
    parser.add_argument("--steps", type=int, help="3 with FastWan, 50 by default with --no-fastwan")
    sampler = parser.add_mutually_exclusive_group()
    sampler.add_argument(
        "--fastwan-lora", type=Path, default=FASTWAN, help="FastWan 5B FullAttn rank-128 LoRA"
    )
    sampler.add_argument(
        "--no-fastwan",
        dest="fastwan_lora",
        action="store_const",
        const=None,
        help="Use the standard Kiwi-Edit sampler",
    )
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baseline-output", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.steps is None:
        args.steps = 3 if args.fastwan_lora else 50
    if args.fast_decode is None:
        args.fast_decode = args.fastwan_lora is not None
    if args.fastwan_lora:
        if args.steps != 3:
            parser.error("FastWan requires exactly three steps. Use --no-fastwan for standard sampling.")
        if not args.fastwan_lora.is_file():
            parser.error(f"Missing {args.fastwan_lora}. Run python examples/kiwi_edit/download.py fastwan")
    validate_size(args.width, args.height, args.frames)
    if min(args.steps, args.fps, args.shift) <= 0 or not math.isfinite(args.shift):
        parser.error("steps, fps and shift must be positive")
    if args.weights == "base" and args.output is not None:
        parser.error("Use --baseline-output for --weights base")
    if args.source is None:
        if args.prompt is not None or args.reference is not None:
            parser.error("For a custom edit pass --source and --prompt together")
        args.source = args.data_dir / TEST_CASE["source"]
        if not args.source.is_file():
            parser.error(
                f"Missing {args.source}. Run python examples/kiwi_edit/download.py test --cases {TEST_CASE['id']}"
            )
        check_hash(args.source, TEST_CASE["source_sha256"])
        args.prompt = TEST_CASE["prompt"]
        name = TEST_CASE["id"]
        if not args.fastwan_lora:
            name += "_standard"
    else:
        if not args.prompt or not args.prompt.strip():
            parser.error("A custom --source requires --prompt")
        name = args.source.stem
    folder = STUDIO / "outputs/kiwi"
    args.baseline_output = args.baseline_output or folder / f"{name}_base.mp4"
    args.output = args.output or folder / f"{name}_phygdpo.mp4"
    outputs = [] if args.weights == "phygdpo" else [args.baseline_output]
    if args.weights != "base":
        outputs.append(args.output)
    if len({p.resolve() for p in outputs}) != len(outputs) or any(
        p.suffix != ".mp4" or p.resolve() == args.source.resolve() for p in outputs
    ):
        parser.error("Use distinct .mp4 paths for input and outputs")
    if args.weights != "base" and not args.adapter.is_file():
        parser.error(f"Missing {args.adapter}. Run python examples/kiwi_edit/download.py model or pass --adapter.")
    if not shutil.which("ffmpeg"):
        parser.error("Install FFmpeg with libx264 to write the videos")
    return args


@torch.no_grad()
def run(args):
    interactive = args.weights == "phygdpo"
    rank = 0 if args.weights == "base" else adapter_rank(args.adapter)
    if interactive:
        report(0.05, "Reading input video")
    else:
        print(f"Encoding {args.source.name} with prompt {args.prompt}", flush=True)
    images = read_video(args.source, args.width, args.height, args.frames, crop=True)
    image = Image.open(args.reference).convert("RGB") if args.reference else None
    if interactive:
        report(0.08, "Encoding source and instructions")
    src, ctx, ref = conditions(args.base, images, args.prompt, image)
    del images
    release_memory()
    if interactive:
        report(0.18, "Loading Kiwi-Edit and the PhyGDPO adapter")
    model = Kiwi(args.base, rank, with_reference=ref is not None, fastwan_lora=args.fastwan_lora)
    outputs = [] if args.weights == "phygdpo" else [(False, args.baseline_output)]
    if args.weights != "base":
        model.load(args.adapter)
        outputs.append((True, args.output))
    latents = []
    for active, path in outputs:
        model.active(active)
        if interactive:
            report(0.25, f"Editing video · step 0 of {args.steps}")
        else:
            print(f"Sampling {path.name}, seed={args.seed}, steps={args.steps}", flush=True)
        z = model.sample(
            src,
            ctx,
            args.steps,
            [args.seed],
            ref=ref,
            shift=args.shift,
            on_step=report_step if interactive else None,
        )
        latents.append((path, z.cpu()))
    del model, src, ctx, ref, z
    release_memory()
    if interactive:
        report(0.78, "Preparing the video decoder")
    dtype = torch.float16 if args.fast_decode else torch.float32
    vae = load_vae(args.base, decode=True, dtype=dtype)
    on_frames = report_frames if interactive else None
    for path, z in latents:
        while True:
            try:
                write_video(args.base, vae, z, path, args.fps, on_frames=on_frames)
                break
            except FloatingPointError:
                if dtype == torch.float32:
                    raise
            # Retry these latents once in FP32 without resampling the video.
            del vae
            release_memory()
            dtype = torch.float32
            if interactive:
                report(0.78, "Retrying video decoding in FP32")
            vae = load_vae(args.base, decode=True, dtype=dtype)
    if interactive:
        report(1.0, "Video saved")
    print(f"Peak allocated GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    run(parse_args())
