"""WAMU v3 Wan2.2 I2V with a LoRA on each denoising expert."""
from contextlib import ExitStack
import json
from pathlib import Path
import re
import sys

from accelerate import init_empty_weights
from diffusers import UniPCMultistepScheduler, WanTransformer3DModel
from peft import LoraConfig
from safetensors import safe_open
import torch
from torch import nn
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    OffloadPolicy,
    fully_shard,
)

COMMON = Path(__file__).resolve().parent.parent / "fast_i2v_training"
sys.path.insert(0, str(COMMON))
from training_utils import GROUP, BlockGroup, group_checkpoint, reduce_block_memory

REVISION = "bab39b326fc38f031b8737603fb45dd7a883aa7a"
RELEASE_NAME = "Wan2.2-Fast-TI2V-14B_PhyGDPO"
STUDIO = COMMON.parents[2]
RELEASE = STUDIO / "models/pretrained" / RELEASE_NAME
MODEL_DIR = RELEASE / "base"
ADAPTER_DIR = RELEASE / "step-0008"
SEED = 20261121
RANK = 32
BATCH = 64
TARGETS = (
    "attn1.to_q",
    "attn1.to_k",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_q",
    "attn2.to_k",
    "attn2.to_v",
    "attn2.to_out.0",
    "ffn.net.0.proj",
    "ffn.net.2",
)


def adapter_key(name):
    grouped = re.fullmatch(r"blocks\.(\d+)\.layers\.(\d+)\.(.+)", name)
    if grouped:
        index = int(grouped[1]) * GROUP + int(grouped[2])
        name = f"blocks.{index}.{grouped[3]}"
    return "transformer." + name.replace(".sports_sft.weight", ".weight")


def make_expert(base, expert, mesh, *, cpu_offload=False):
    folder = base / ("transformer" if expert == "high" else "transformer_2")
    config = WanTransformer3DModel.load_config(folder)
    if (
        config["num_layers"] != 40
        or config["in_channels"] != 36
        or config.get("image_dim") is not None
    ):
        raise ValueError("Expected the WAMU v3 Wan2.2 I2V transformer")
    index_file = folder / "diffusion_pytorch_model.safetensors.index.json"
    index = json.loads(index_file.read_text())["weight_map"]
    targets = [f"blocks.{i}.{suffix}" for i in range(40) for suffix in TARGETS]
    rng = torch.Generator(device="cpu").manual_seed(SEED + (expert == "low"))
    precision = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=False,
    )
    options = dict(
        mesh=mesh,
        mp_policy=precision,
        reshard_after_forward=True,
        offload_policy=CPUOffloadPolicy(pin_memory=False)
        if cpu_offload
        else OffloadPolicy(),
    )
    with init_empty_weights():
        net = WanTransformer3DModel.from_config(config)
        if set(net.state_dict()) != set(index):
            raise ValueError(f"Weight index does not match {expert} expert")
        net.requires_grad_(False)
        net.add_adapter(
            LoraConfig(
                r=RANK,
                lora_alpha=RANK,
                lora_dropout=0.0,
                bias="none",
                target_modules=targets,
            ),
            adapter_name="sports_sft",
        )

    with ExitStack() as stack:
        handles = {
            shard: stack.enter_context(
                safe_open(folder / shard, framework="pt", device="cpu")
            )
            for shard in sorted(set(index.values()))
        }

        def materialize(module, prefix, recurse=True):
            for short, parameter in list(module.named_parameters(recurse=recurse)):
                name = prefix + short
                if ".lora_A." in name:
                    bound = parameter.shape[1] ** -0.5
                    value = torch.empty(parameter.shape, dtype=torch.float32).uniform_(
                        -bound, bound, generator=rng
                    )
                elif ".lora_B." in name:
                    value = torch.zeros(parameter.shape, dtype=torch.float32)
                else:
                    key = name.replace(".base_layer.", ".")
                    value = handles[index[key]].get_tensor(key)
                if value.shape != parameter.shape:
                    raise ValueError(f"Invalid tensor shape for {name}")
                parent, _, leaf = short.rpartition(".")
                module.get_submodule(parent).register_parameter(
                    leaf, nn.Parameter(value, requires_grad=parameter.requires_grad)
                )

        for index_block, block in enumerate(net.blocks):
            materialize(block, f"blocks.{index_block}.")
            reduce_block_memory(block)
            fully_shard(block, **options)
        for name, child in net.named_children():
            if name != "blocks":
                materialize(child, name + ".")
        materialize(net, "", False)
    blocks = list(net.blocks)
    net.blocks = nn.ModuleList(
        BlockGroup(blocks[i : i + GROUP]) for i in range(0, len(blocks), GROUP)
    )
    fully_shard(net, **options)
    net.enable_gradient_checkpointing(gradient_checkpointing_func=group_checkpoint)
    parameters = {
        adapter_key(name): p for name, p in net.named_parameters() if p.requires_grad
    }
    if len(parameters) != 800:
        raise ValueError(f"Expected 800 adapter tensors for {expert}")
    return net, parameters


def load_models(base, mesh, offload):
    models, groups = {}, {}
    for kind in ("high", "low"):
        models[kind], params = make_expert(
            base, kind, mesh, cpu_offload=offload in ("both", kind)
        )
        groups[kind + "_noise_lora.safetensors"] = params
    return models, groups


def scheduler_for(base, device):
    scheduler = UniPCMultistepScheduler.from_pretrained(
        base / "scheduler", local_files_only=True
    )
    scheduler.set_timesteps(4, device=device)
    ratio = json.loads((base / "model_index.json").read_text())["boundary_ratio"]
    timesteps = scheduler.timesteps.tolist()
    if timesteps != [999, 899, 749, 499]:
        raise ValueError(f"Unexpected WAMU v3 schedule: {timesteps}")
    cutoff = ratio * scheduler.config.num_train_timesteps
    return scheduler, ["high" if t >= cutoff else "low" for t in timesteps]


def velocity(model, condition, text, latent, timestep):
    x = torch.cat((latent, condition), dim=1).bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(x, timestep.reshape(1), text, return_dict=False)[0]


@torch.no_grad()
def sample(base, models, condition, text, seed):
    device = condition.device
    scheduler, experts = scheduler_for(base, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (1, 16, *condition.shape[2:])
    latents = torch.randn(
        shape, generator=generator, device=device, dtype=torch.float32
    )
    for timestep, expert in zip(scheduler.timesteps, experts):
        net = models[expert]
        with net.cache_context("cond"):
            prediction = velocity(net, condition, text, latents, timestep)
        latents = scheduler.step(prediction, timestep, latents, return_dict=False)[0]
    if not latents.isfinite().all():
        raise FloatingPointError("Nonfinite WAMU v3 rollout")
    return latents
