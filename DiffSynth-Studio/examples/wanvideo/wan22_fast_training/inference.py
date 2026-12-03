"""Generate a WAMU v3 video from a starting image and text prompt."""
import argparse
import os
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
import torch.distributed as dist
from diffusers.video_processor import VideoProcessor

from model import MODEL_DIR, load_models, sample
from portable_training import init_distributed
from prepare import (
    LATENT_SHAPE,
    encode_text,
    first_frame_latent,
    input_frame,
    scale,
    vae_for,
    with_mask,
)
from sports_data import FRAMES, HEIGHT, WIDTH
from training_utils import install_adapter


@torch.no_grad()
def write_video(vae, latent, output):
    mean, std = scale(vae, latent.device)
    pixels = vae.decode(
        latent.to(vae.dtype) / std.to(vae.dtype).reciprocal() + mean.to(vae.dtype),
        return_dict=False,
    )[0]
    frames = VideoProcessor(vae_scale_factor=8).postprocess_video(
        pixels, output_type="np"
    )[0]
    if frames.shape != (FRAMES, HEIGHT, WIDTH, 3) or not np.isfinite(frames).all():
        raise ValueError("Invalid decoded video")
    frames = np.ascontiguousarray(np.rint(frames * 255).clip(0, 255), dtype=np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f".{output.stem}.{os.getpid()}.partial.mp4")
    writer = imageio_ffmpeg.write_frames(
        str(temp),
        (WIDTH, HEIGHT),
        fps=16,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        quality=None,
        output_params=["-movflags", "+faststart", "-crf", "17", "-threads", "2"],
    )
    try:
        try:
            writer.send(None)
            for frame in frames:
                writer.send(frame)
        finally:
            writer.close()
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=MODEL_DIR)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--baseline-output",
        type=Path,
        help="Optional baseline before loading the adapter",
    )
    parser.add_argument(
        "--cpu-offload", choices=("none", "low", "both"), default="none"
    )
    args = parser.parse_args()
    if args.baseline_output and (
        not args.adapter or args.baseline_output.resolve() == args.output.resolve()
    ):
        parser.error("--baseline-output requires an adapter and a different path")
    device, rank, _, mesh = init_distributed()
    dist.barrier()
    if rank == 0:
        # The archived Wan777 comparisons used the pinned UMT5 encoder on CPU.
        torch.set_num_threads(4)
        text = next(encode_text(args.base, [args.prompt], torch.device("cpu")))
        text = text.unsqueeze(0).to(device)
        torch.set_num_threads(1)
        vae = vae_for(args.base, device)
        pixels = input_frame(args.image, device)
        condition = with_mask(first_frame_latent(vae, pixels))
        del vae, pixels
    else:
        options = dict(device=device, dtype=torch.bfloat16)
        text = torch.empty((1, 512, 4096), **options)
        condition = torch.empty((1, 4 + LATENT_SHAPE[0], *LATENT_SHAPE[1:]), **options)
    dist.barrier()
    dist.broadcast(text, src=0)
    dist.broadcast(condition, src=0)
    torch.cuda.empty_cache()
    models, groups = load_models(args.base, mesh, args.cpu_offload)
    for net in models.values():
        net.eval()
    stages = [(args.adapter, args.output)]
    if args.baseline_output:
        stages.insert(0, (None, args.baseline_output))
    for adapter, output in stages:
        if adapter:
            for name, params in groups.items():
                install_adapter(adapter / name, params, mesh)
        latent = sample(args.base, models, condition, text, args.seed)
        if rank == 0:
            vae = vae_for(args.base, device)
            write_video(vae, latent, output)
            del vae
            print(output, flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
