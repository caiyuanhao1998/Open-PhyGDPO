"""Train WAMU v3 with SFT or unscored online preference optimization."""
import argparse
from functools import partial
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from model import (
    ADAPTER_DIR,
    BATCH,
    MODEL_DIR,
    RANK,
    REVISION,
    SEED,
    STUDIO,
    load_models,
    sample,
    scheduler_for,
    velocity,
)
from online_preference import backward_preference, frozen_adapter
from portable_training import (
    digest,
    fingerprint,
    init_distributed,
    locked_run,
    resume,
    save_checkpoint,
)
from prepare import feature_id, load_features, prepare
from sports_data import read_positives
from training_utils import install_adapter


def error(net, condition, text, noise, sigma, timestep, clean):
    noisy = torch.lerp(clean.float(), noise, sigma)
    prediction = velocity(net, condition, text, noisy, timestep)
    return F.mse_loss(prediction.float(), noise - clean.float())


def train(args, rows, device, rank, world, mesh):
    objective = args.stage
    stage_dir = "phygdpo" if objective == "dpo" else objective
    output = args.output or STUDIO / "models/train/Wan2.2-Fast-TI2V-14B" / stage_dir
    order = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(SEED)
    ).tolist()
    schedule, experts = scheduler_for(args.base, device)
    sigmas = schedule.sigmas[:-1].tolist()
    config = dict(
        base=str(args.base.resolve()),
        revision=REVISION,
        objective=objective,
        rank=RANK,
        world=world,
        batch=BATCH,
        seed=SEED,
        lr=args.learning_rate,
        timesteps=schedule.timesteps.tolist(),
        sigmas=sigmas,
        expert_order=experts,
        samples=[feature_id(row) for row in rows],
        interval=args.save_every,
    )
    if objective == "dpo":
        config.update(
            beta=args.beta,
            negatives=args.num_negatives,
            alpha=1,
            gamma=1,
            reference={
                kind: digest(args.init_adapter / f"{kind}_noise_lora.safetensors")
                for kind in ("high", "low")
            },
        )
    identity = fingerprint(config)

    with locked_run(output, rank, device):
        prepare(args.base, args.cache, rows[rank::world], device)
        dist.barrier()
        models, groups = load_models(args.base, mesh, args.cpu_offload)
        references = {}
        if objective == "dpo":
            for name, params in groups.items():
                install_adapter(args.init_adapter / name, params, mesh)
                references[name] = frozen_adapter(params)
        optimizer = torch.optim.AdamW(
            [p for group in groups.values() for p in group.values()],
            lr=args.learning_rate,
            foreach=False,
        )
        start = resume(output, identity, groups, optimizer)
        if rank == 0:
            (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            print(
                f"{objective}: {len(rows)} clips on {world} GPUs, starting at step {start}",
                flush=True,
            )
        steps = math.ceil(len(rows) / BATCH)
        stop = min(steps, args.stop_after or steps)
        for step in range(start + 1, stop + 1):
            begin_step, end_step = (step - 1) * BATCH, min(step * BATCH, len(rows))
            count = end_step - begin_step
            total = torch.zeros((), device=device)
            optimizer.zero_grad(set_to_none=True)
            for begin in range(begin_step, end_step, world):
                real = begin + rank < end_step
                ordinal = begin + rank if real else begin
                index = order[ordinal]
                condition, text, clean = load_features(args.cache, rows[index], device)
                slot = (begin // world) % len(experts)
                expert = experts[slot]
                key = expert + "_noise_lora.safetensors"
                noise = torch.randn(
                    clean.shape,
                    device=device,
                    dtype=torch.float32,
                    generator=torch.Generator(device=device).manual_seed(
                        SEED + ordinal
                    ),
                )
                branch = partial(
                    error,
                    models[expert],
                    condition,
                    text,
                    noise,
                    sigmas[slot],
                    schedule.timesteps[slot],
                )
                weight = world / count if real else 0.0
                if objective == "sft":
                    loss = branch(clean)
                    if not loss.isfinite():
                        raise FloatingPointError("Nonfinite Wan SFT loss")
                    (loss * weight).backward()
                    loss = loss.detach()
                else:
                    # Every rank follows the same four-expert schedule, including padded ranks.
                    if rank == 0:
                        print(
                            f"Step {step}: sampling {args.num_negatives} negatives per clip "
                            f"for samples {begin + 1}–{min(begin + world, end_step)}",
                            flush=True,
                        )
                    rejects = [
                        sample(
                            args.base,
                            models,
                            condition,
                            text,
                            SEED + 1_000_000 + index * args.num_negatives + k,
                        )
                        for k in range(args.num_negatives)
                    ]
                    loss = backward_preference(
                        groups[key],
                        references[key],
                        partial(branch, clean),
                        [partial(branch, rejected) for rejected in rejects],
                        beta=args.beta,
                        weight=weight,
                    )
                total += loss * int(real)
            dist.all_reduce(total)
            optimizer.step()
            if rank == 0:
                print(
                    json.dumps(
                        dict(
                            stage=objective,
                            step=step,
                            seen=end_step,
                            loss=total.item() / count,
                        )
                    ),
                    flush=True,
                )
            if step % args.save_every == 0 or step == stop:
                save_checkpoint(
                    output,
                    step,
                    end_step,
                    identity,
                    groups,
                    optimizer,
                    dict(
                        format="pt",
                        rank=str(RANK),
                        alpha=str(RANK),
                        base_revision=REVISION,
                        objective=objective,
                    ),
                    device,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "dpo"))
    parser.add_argument("--base", type=Path, default=MODEL_DIR)
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=ADAPTER_DIR,
        help="Step 8 LoRA directory for online DPO",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("PHYGDPO_DATA_DIR", STUDIO / "data")),
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--cpu-offload", choices=("none", "low", "both"), default="none"
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--save-every", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--beta", type=float, default=1000.0)
    parser.add_argument("--num-negatives", type=int, default=1)
    args = parser.parse_args()
    if min(
        args.save_every, args.num_negatives, args.limit or 1, args.stop_after or 1
    ) < 1 or not all(
        math.isfinite(x) and x > 0 for x in (args.learning_rate, args.beta)
    ):
        parser.error("Training limits, beta, and learning rate must be positive")
    args.cache = args.cache or args.data_dir / "features/wan22-fast"
    rows = read_positives(args.data_dir, args.manifest, args.limit)
    device, rank, world, mesh = init_distributed()
    if BATCH % world:
        raise ValueError(f"GPU count must divide the effective batch size {BATCH}")
    train(args, rows, device, rank, world, mesh)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
