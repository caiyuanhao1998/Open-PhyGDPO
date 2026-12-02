"""Eight-GPU LTX-2.5 audio-video SFT and on-policy unscored PhyGDPO."""
import argparse
from dataclasses import replace
from functools import partial
import json
import math
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
import yaml

from ltx_core.guidance.perturbations import (
    Perturbation,
    PerturbationConfig,
    PerturbationType,
)
from ltx_core.model.transformer.modality import TokenTimesteps
from ltx_trainer.config import LtxTrainerConfig
from ltx_trainer.model_loader import read_video_scale_factors
from ltx_trainer.training_strategies.flexible.conditioning import compute_modality_loss
from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy

from model import MissingAudioMask, make_model
from sampler import Sampler
from settings import (
    ADAPTER,
    AUDIO_VAE,
    BATCH,
    CODE_REVISION,
    MODEL_DIR,
    RANK,
    REVISION,
    ROOT,
    SEED,
    STUDIO,
    TEXT,
    TRANSFORMER,
    VIDEO_VAE,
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
from prepare import AUDIO_SHAPE, feature_id, has_audio, load_features, prepare
from sports_data import SOURCE_FPS, read_positives
from training_utils import install_adapter

RECIPE = ROOT / "ltx-av-sft.yaml"
LORA_NAME = "pytorch_lora_weights.safetensors"


def configuration(args, output):
    raw = yaml.safe_load(RECIPE.read_text())
    model = raw["training_strategy"]["model"]
    paths = dict(
        model_path=TRANSFORMER,
        text_encoder_path=TEXT,
        video_vae_path=VIDEO_VAE,
        audio_vae_path=AUDIO_VAE,
    )
    model.update({key: str(args.base / name) for key, name in paths.items()})
    data = raw["training_strategy"]["data"]
    data.update(preprocessed_data_root=str(args.cache), dataset_file=str(args.manifest))
    raw["output_dir"] = str(output)
    return LtxTrainerConfig.from_dict(raw)


def noisy_inputs(strategy, video, audio, text, seed):
    # Repeating this seed for the matched positive and online negatives draws identical training noise.
    torch.manual_seed(seed)
    random.seed(seed)
    _, _, frames, height, width = video.shape
    batch = {
        "video_latents": dict(
            latents=video,
            num_frames=frames,
            height=height,
            width=width,
            fps=float(SOURCE_FPS),
        ),
        "audio_latents": dict(latents=audio, num_frames=[audio.shape[2]]),
        "conditions": dict(
            video_prompt_embeds=text["context"].unsqueeze(0),
            audio_prompt_embeds=text["audio_context"].unsqueeze(0),
            prompt_attention_mask=text["mask"].unsqueeze(0),
        ),
    }
    inputs = strategy._prepare_training_inputs(batch)
    v, a = inputs.video, inputs.audio
    if v is None or a is None or not torch.equal(v.sigma, a.sigma):
        raise ValueError("Expected shared audio/video sigma")
    # Store clean and noised frame timesteps compactly, as in the original run.
    tv = v.timesteps.values
    table = torch.stack((tv[:, 0], tv[:, -1]), dim=1)
    indices = inputs.video_loss_mask.long()
    if not torch.equal(table.gather(1, indices), tv):
        raise ValueError("Invalid first-frame conditioning")
    inputs.video = replace(v, timesteps=TokenTimesteps(values=table, indices=indices))
    inputs.audio = replace(
        a, timesteps=TokenTimesteps(values=a.timesteps.values[:, :1])
    )
    return inputs


def modality_losses(net, inputs, perturbations):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        video, audio = net(
            video=inputs.video, audio=inputs.audio, perturbations=perturbations
        )
    video_loss = compute_modality_loss(
        video.float(), inputs.video_targets.float(), inputs.video_loss_mask
    ).mean()
    audio_loss = compute_modality_loss(
        audio.float(), inputs.audio_targets.float(), inputs.audio_loss_mask
    ).mean()
    return video_loss, audio_loss


def pair_error(net, inputs, perturbations, audible):
    video, audio = modality_losses(net, inputs, perturbations)
    return video + audio * int(audible)


def clip_gradients(parameters, maximum, device):
    norm = sum(
        (
            p.grad.to_local().float().square().sum()
            for p in parameters.values()
            if p.grad is not None
        ),
        torch.zeros((), device=device),
    )
    dist.all_reduce(norm)
    norm = norm.sqrt().item()
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite LTX adapter gradient")
    scale = min(1.0, maximum / (norm + 1e-6))
    for p in parameters.values():
        if p.grad is not None:
            p.grad.to_local().mul_(scale)
    return norm


def train(args, rows, rank, world, device, mesh, output):
    args.cache.mkdir(parents=True, exist_ok=True)
    config = configuration(args, output)
    strategy = FlexibleStrategy(config.training_strategy)
    strategy._video_scale_factors = read_video_scale_factors(str(args.base / VIDEO_VAE))
    order = torch.randperm(
        len(rows), generator=torch.Generator().manual_seed(SEED)
    ).tolist()
    rows = [rows[i] for i in order]
    features = [feature_id(row) for row in rows]
    prepare(args.base, args.cache, rows, rank, world, device)
    dist.barrier()
    supervised = [has_audio(args.cache, row) for row in rows]
    identity_data = dict(
        base=str(args.base.resolve()),
        revision=REVISION,
        code=CODE_REVISION,
        recipe=digest(RECIPE),
        mode=args.stage,
        world=world,
        batch=BATCH,
        seed=SEED,
        features=features,
        audio=supervised,
        learning_rate=args.learning_rate,
        interval=args.save_every,
    )
    online = args.stage == "dpo"
    if online:
        identity_data.update(
            reference=digest(args.init_adapter),
            beta=args.beta,
            negatives=args.num_negatives,
            alpha=1,
            gamma=1,
        )
    identity = fingerprint(identity_data)

    net, adapters = make_model(args.base, mesh, config.training_strategy.lora)
    if online:
        install_adapter(args.init_adapter, adapters, mesh)
        reference = frozen_adapter(adapters)
    empty_audio = torch.zeros((1, *AUDIO_SHAPE), device=device, dtype=torch.bfloat16)
    sampler = (
        Sampler(net, args.base, device, SOURCE_FPS, empty_audio.shape)
        if online
        else None
    )
    no_audio = [
        Perturbation(PerturbationType.SKIP_A2V_CROSS_ATTN, None),
        Perturbation(PerturbationType.SKIP_V2A_CROSS_ATTN, None),
    ]
    blocked = MissingAudioMask(
        [PerturbationConfig(no_audio)],
        len(net.transformer_blocks),
        device,
        torch.bfloat16,
    )
    optimizer = torch.optim.AdamW(
        list(adapters.values()), lr=args.learning_rate, foreach=False
    )
    groups = {LORA_NAME: adapters}
    start = resume(output, identity, groups, optimizer)
    if rank == 0:
        (output / "config.json").write_text(json.dumps(identity_data, indent=2) + "\n")
        print(
            f"{args.stage}: {len(rows)} clips on {world} GPUs, starting at step {start}",
            flush=True,
        )
    steps = math.ceil(len(rows) / BATCH)
    stop = min(args.stop_after or steps, steps)
    for step in range(start + 1, stop + 1):
        lower, upper = (step - 1) * BATCH, min(step * BATCH, len(rows))
        count = upper - lower
        audio_count = sum(supervised[lower:upper])
        totals = torch.zeros(2, device=device)
        optimizer.zero_grad(set_to_none=True)
        for begin in range(lower, upper, world):
            real = begin + rank < upper
            index = begin + rank if real else begin
            video, audio, text = load_features(args.cache, rows[index], device)
            audible = audio is not None
            audio = audio if audible else empty_audio
            perturbations = None if audible else blocked
            seed = SEED + index + 1
            inputs = noisy_inputs(strategy, video, audio, text, seed)
            weight = world / count if real else 0.0
            if online:
                if rank == 0:
                    print(
                        f"Step {step}: sampling {args.num_negatives} negatives per clip "
                        f"for samples {begin + 1}–{min(begin + world, upper)}",
                        flush=True,
                    )
                negative_inputs = []
                for k in range(args.num_negatives):
                    neg_seed = SEED + 1_000_000 + index * args.num_negatives + k
                    generated_video, generated_audio, _ = sampler.sample(
                        video[:, :, :1], text, neg_seed
                    )
                    if not audible:
                        generated_audio = empty_audio
                    negative_inputs.append(
                        noisy_inputs(
                            strategy, generated_video, generated_audio, text, seed
                        )
                    )
                winner = partial(pair_error, net, inputs, perturbations, audible)
                rejected = [
                    partial(pair_error, net, negative, perturbations, audible)
                    for negative in negative_inputs
                ]
                objective = backward_preference(
                    adapters, reference, winner, rejected, beta=args.beta, weight=weight
                )
                totals[0] += objective * int(real)
            else:
                lv, la = modality_losses(net, inputs, perturbations)
                loss = lv * weight + la * (
                    world / max(1, audio_count) if real and audible else 0.0
                )
                if not loss.isfinite():
                    raise FloatingPointError("Nonfinite LTX SFT loss")
                loss.backward()
                totals += torch.stack(
                    (lv.detach() * int(real), la.detach() * int(real and audible))
                )
        norm = clip_gradients(adapters, config.optimization.max_grad_norm, device)
        dist.all_reduce(totals)
        optimizer.step()
        if rank == 0:
            lv, la = totals[0].item() / count, totals[1].item() / max(1, audio_count)
            print(
                json.dumps(
                    dict(
                        stage=args.stage,
                        step=step,
                        seen=upper,
                        audio_examples=audio_count,
                        loss=lv + la,
                        gradient_norm=norm,
                    )
                ),
                flush=True,
            )
        if (not online and step == 1) or step % args.save_every == 0 or step == stop:
            save_checkpoint(
                output,
                step,
                upper,
                identity,
                groups,
                optimizer,
                dict(
                    format="pt",
                    rank=str(RANK),
                    alpha=str(RANK),
                    base_revision=REVISION,
                    modalities="video,audio",
                    objective=args.stage,
                ),
                device,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("sft", "dpo"))
    parser.add_argument("--base", type=Path, default=MODEL_DIR)
    parser.add_argument("--init-adapter", type=Path, default=ADAPTER)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("PHYGDPO_DATA_DIR", STUDIO / "data")),
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--save-every", type=int, default=8)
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
    args.cache = args.cache or args.data_dir / "features/ltx25-fast"
    args.manifest = (
        args.manifest
        or args.data_dir / "manifests/fast-14b-positives-only/positives.csv"
    )
    rows = read_positives(args.data_dir, args.manifest, args.limit)
    output = args.output or ROOT / "models/train" / args.stage
    device, rank, world, mesh = init_distributed()
    if BATCH % world:
        raise ValueError(f"GPU count must divide the effective batch size {BATCH}")
    with locked_run(output, rank, device):
        train(args, rows, rank, world, device, mesh, output)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
