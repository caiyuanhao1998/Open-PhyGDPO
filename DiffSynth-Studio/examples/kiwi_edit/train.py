"""Single-GPU LoRA post-training for Kiwi-Edit-5B on paired video edits."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from assets import BASE, DATA, REVISION, TRAIN_DIR
from model import Kiwi, adapter_rank
from prepare import prepare, read_pairs
from video import release_memory


def preference_loss(policy, reference, beta):
    """Unscored PhyGDPO with alpha=gamma=1 and one term per online negative."""
    delta = policy - reference.detach()
    logits = beta * (delta[0] - delta[1:])
    return F.softplus(logits).mean(), -logits.detach()


def sample_loss(model, data, args, index):
    src, ctx, pos = data["src"], data["ctx"], data["tgt"]
    generator = torch.Generator().manual_seed(args.seed + 100000 + index)
    noise = torch.randn(pos.shape, generator=generator).cuda()
    u = torch.rand((1,), generator=generator).clamp(0.001, 0.999)
    sigma = (args.shift * u / (1 + (args.shift - 1) * u)).cuda()
    if args.stage == "sft":
        return model.error(pos, src, ctx, noise, sigma)[0], None

    # Only the current policy generates negatives. All candidates share the
    # source, instruction, flow-matching noise and timestep.
    seeds = [args.seed + 10000000 + 64 * index + j for j in range(args.num_negatives)]
    neg = model.sample(src, ctx, args.rollout_steps, seeds, shift=args.shift)
    clean = torch.cat((pos, neg))
    common = (clean, src, ctx, noise.expand_as(clean), sigma)
    with torch.no_grad():
        model.active(False)
        try:
            reference = model.error(*common)
        finally:
            model.active(True)
        if args.init_adapter:
            # Use identical inference kernels to compare two nonzero adapters.
            current = model.error(*common)
    policy = model.error(*common)
    if args.init_adapter:
        policy = current + (policy - policy.detach())
    return preference_loss(policy, reference, args.beta)


def train(args):
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    rows = read_pairs(args.data_dir, args.manifest, args.limit)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Choose a new --output directory to preserve {args.output}")
    rank = adapter_rank(args.init_adapter) if args.init_adapter else (args.rank or 8)
    if args.rank is not None and args.rank != rank:
        raise ValueError("--rank must match the supplied --init-adapter")
    shape = (args.width, args.height, args.frames)
    features = prepare(args.base, rows, args.cache, shape)
    release_memory()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(args.seed)
    model = Kiwi(args.base, rank, seed=args.seed, checkpoint_blocks=True)
    if args.init_adapter:
        model.load(args.init_adapter, as_reference=True)
    params = list(model.params.values())
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.01, fused=True)
    rng = random.Random(args.seed)
    order = []
    while len(order) < args.steps * args.batch_size:
        order.extend(rng.sample(list(features), len(features)))

    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(
        vars(args),
        base_revision=REVISION,
        rank=rank,
        video_count=len(rows),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
    )
    if args.stage == "dpo":
        config.update(alpha=1, gamma=1, reference=args.init_adapter or "Kiwi-Edit frozen")
    (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    start = time.monotonic()
    with (args.output / "steps.jsonl").open("w") as log:
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            losses, margins = [], []
            offset = step * args.batch_size
            ids = order[offset : offset + args.batch_size]
            for i, key in enumerate(ids, start=offset):
                data = torch.load(features[key], weights_only=True, map_location="cuda")
                loss, margin = sample_loss(model, data, args, i)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss on {key}")
                (loss / args.batch_size).backward()
                losses.append(loss.item())
                if margin is not None:
                    margins.extend(margin.tolist())
            norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            stats = dict(
                step=step + 1,
                loss=sum(losses) / len(losses),
                grad_norm=norm.item(),
                wall_sec=round(time.monotonic() - start, 2),
                peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            if margins:
                stats["mean_margin"] = sum(margins) / len(margins)
            print(stats, flush=True)
            log.write(json.dumps(dict(stats, ids=ids)) + "\n")
            log.flush()
            if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
                model.save(args.output / f"step-{step+1:03}.safetensors")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "dpo"))
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--init-adapter", type=Path, help="Starting LoRA and frozen DPO reference")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument(
        "--rank", type=int, help="LoRA rank, defaults to 8 or the starting adapter rank"
    )
    parser.add_argument("--seed", type=int, default=721)
    parser.add_argument(
        "--deterministic", action="store_true", help="Use deterministic PyTorch kernels"
    )
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=50.0)
    parser.add_argument("--num-negatives", type=int, default=1)
    parser.add_argument("--rollout-steps", type=int, default=8)
    parser.add_argument("--shift", type=float, default=5.0)
    args = parser.parse_args()
    counts = [
        args.steps,
        args.batch_size,
        args.save_every,
        args.rollout_steps,
        args.limit,
        args.rank,
    ]
    if any(x is not None and x < 1 for x in counts) or not 1 <= args.num_negatives <= 64:
        parser.error("Use positive training counts and 1 to 64 negatives")
    if not all(math.isfinite(x) and x > 0 for x in (args.learning_rate, args.beta, args.shift)):
        parser.error("Learning rate, beta and shift must be finite and positive")
    args.manifest = args.manifest or args.data_dir / "reco_train.json"
    args.cache = args.cache or args.data_dir / "features"
    stage_dir = "phygdpo" if args.stage == "dpo" else args.stage
    args.output = args.output or TRAIN_DIR / stage_dir
    return args


if __name__ == "__main__":
    train(parse_args())
