"""Generate videos with the Wan2.2-VACE Fast baseline or the PhyGDPO checkpoint."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan

from assets import (
    CHECKPOINT,
    COMMON,
    HERE,
    RESULTS,
    REVISION,
    case_args,
    cases,
    check_model,
    digest,
    read,
    run_args,
    save,
    sha,
)
from controls import BASE_HASHES, baseline, check_baseline, load_policy
from dataset import evaluation_rows, stamp, verify_files
from encode import prepare_inputs
from expert import prepare, require_devices, say
from online import rollout
from pipeline import Engine


@torch.no_grad()
def decode(model_dir, items, dest):
    # Decode after the generation queue drains. GPU 7 hosts the final ten low-noise blocks.
    dev = torch.device("cuda:7")
    vae = (
        AutoencoderKLWan.from_pretrained(
            model_dir / COMMON / "vae", torch_dtype=torch.float32, local_files_only=True
        )
        .eval()
        .to(dev)
    )
    mu = torch.tensor(vae.config.latents_mean, device=dev).view(1, 16, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=dev).view(1, 16, 1, 1, 1)
    for item in items:
        z = item["z"][:, :, item["count"] :]
        assert item["level"] == 4 and z.shape == (1, 16, 13, 60, 104)
        x = vae.decode(z.to(dev, torch.float32) * std + mu, return_dict=False)[0]
        assert x.shape == (1, 3, 49, 480, 832) and torch.isfinite(x).all()
        rgb = (
            ((x[0].permute(1, 2, 3, 0).clamp(-1, 1) + 1) * 127.5)
            .round()
            .byte()
            .contiguous()
            .cpu()
            .numpy()
        )
        path = dest[item["key"]]
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.save(f, rgb, allow_pickle=False)
        tmp.replace(path)
        save(path.with_suffix(".json"), dict(sha=sha(path), id=item["key"]))
        del x, rgb


def generate(args, engine, rows, weights):
    """Only evaluation results are cached. Training negatives always come from Engine.infer."""
    code = {
        s: sha(HERE / (s + ".py"))
        for s in ("encode", "dataset", "expert", "online", "block", "pipeline", "inference")
    }
    identity = digest([REVISION, weights, code])
    folder = args.cache_dir / "benchmark" / identity
    folder.mkdir(parents=True, exist_ok=True)
    dest = {r["id"]: folder / (r["case"] + "-" + stamp(r) + ".npy") for r in rows}
    todo = []
    for r in rows:
        p = dest[r["id"]]
        record = p.with_suffix(".json")
        if not (p.is_file() and record.is_file() and read(record) == dict(sha=sha(p), id=r["id"])):
            todo.append(r)
    for start in range(0, len(todo), 32):
        items = [rollout(args.cache_dir, r) for r in todo[start : start + 32]]
        engine.infer(items, policy=True)
        decode(args.model_dir, items, dest)
        del items
        gc.collect()
        torch.cuda.empty_cache()
        say("Decoded", min(start + 32, len(todo)), "/", len(todo))
    return dest


def generate_baseline(args, engine, rows):
    say("Evaluating Wan2.2-VACE Fast 14B")
    with baseline(engine.models, args.vace_dir):
        return generate(args, engine, rows, BASE_HASHES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_args(parser)
    case_args(parser)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--weights", choices=("base", "phygdpo"), default="phygdpo")
    choice.add_argument("--base-only", dest="weights", action="store_const", const="base", help=argparse.SUPPRESS)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Directory with state.json, high.safetensors and low.safetensors",
    )
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.weights == "base":
        if args.checkpoint is not None:
            parser.error("--checkpoint requires --weights phygdpo")
    else:
        checkpoint = args.checkpoint or CHECKPOINT
        if not (checkpoint / "state.json").is_file():
            parser.error(f"Missing {checkpoint}/state.json. Run download.py model or pass --checkpoint.")
    rows = evaluation_rows(args.test_dir, cases(args.cases, args.panel, args.all))
    check_model(args.model_dir, verify=args.check_only)
    if args.check_only:
        verify_files(rows)
        if args.weights == "base":
            check_baseline(args.vace_dir)
        else:
            load_policy(checkpoint)
        print("Verified inputs for", len(rows), "cases")
        return
    from review import check_tools, save_videos, write_metrics

    check_tools(args)
    require_devices()
    prepare_inputs(args.model_dir, args.cache_dir, rows)
    engine = Engine(prepare(args.model_dir))
    try:
        if args.weights == "base":
            videos = generate_baseline(args, engine, rows)
        else:
            state = load_policy(checkpoint, engine.models)
            say("Generating PhyGDPO", state["step"])
            videos = generate(args, engine, rows, state["weights"])
    finally:
        engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    save_videos(rows, videos, args.output, args.weights)
    if args.dino_dir or args.face_dir:
        path = args.output / f"{args.weights}_metrics.json"
        if args.weights == "base":
            write_metrics(args, rows, path, base=videos)
        else:
            write_metrics(args, rows, path, policy=videos, state=state)


if __name__ == "__main__":
    main()
