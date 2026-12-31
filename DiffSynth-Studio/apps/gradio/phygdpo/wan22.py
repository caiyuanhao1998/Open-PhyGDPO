"""Single-GPU inference for our WAMU v3 high- and low-noise Step 8 adapters."""

from dataclasses import dataclass
from functools import partial
from itertools import chain
import json
from pathlib import Path

from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
from diffusers.pipelines.wan.pipeline_wan_i2v import prompt_clean
from diffusers.video_processor import VideoProcessor
from huggingface_hub.errors import LocalEntryNotFoundError
import numpy as np
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from PIL import Image, ImageOps
from safetensors.torch import load_file
import torch
from transformers import T5TokenizerFast, UMT5EncoderModel

from demo_ui.presets import example_tensor
from video_io import write_wan_mp4

DTYPE = torch.bfloat16


STEPS, FPS = 4, 16
REVISION = "91ab6cd3008aab349d7d25ca1038cc8316739d90"


def example_tensors(name):
    try:
        path = example_tensor("Wan", REVISION, "wan22", name)
    except LocalEntryNotFoundError:
        print(f"Preset {name} unavailable. Computing locally.", flush=True)
        return None
    return load_file(str(path))


def evaluation_ffn(forward, tokens):
    return torch.cat([forward(chunk) for chunk in tokens.split(4096, dim=1)], dim=1)


def expert(base, directory, adapter):
    load_device = torch.device("cpu")
    model = WanTransformer3DModel.from_pretrained(
        base / directory,
        torch_dtype=DTYPE,
        device_map={"": load_device},
        local_files_only=True,
    )
    weights = {key.removeprefix("transformer."): value for key, value in load_file(adapter).items()}
    names = [key.removesuffix(".lora_A.weight") for key in weights if key.endswith(".lora_A.weight")]
    if len(names) != 400 or len(weights) != 800:
        raise ValueError("Expected both rank-32 weights for each Wan2.2 LoRA projection.")
    model.add_adapter(
        LoraConfig(r=32, lora_alpha=32, target_modules=names, bias="none"), adapter_name="sports_sft"
    )
    matches = set_peft_model_state_dict(model, weights, adapter_name="sports_sft")
    if matches.unexpected_keys or any("lora_" in key for key in matches.missing_keys):
        raise ValueError("The Wan2.2 adapter does not match the published expert.")
    # FSDP cast the evaluation parameters to BF16 and kept the rotary buffers in FP32.
    model.eval().requires_grad_(False).to(device=load_device)
    for parameter in model.parameters():
        if parameter.dtype != DTYPE:
            parameter.data = parameter.data.to(DTYPE)
    for block in model.blocks:
        block.ffn.forward = partial(evaluation_ffn, block.ffn.forward)
    return model


def vae_model(base, device):
    return AutoencoderKLWan.from_pretrained(
        base / "vae",
        torch_dtype=DTYPE,
        device_map={"": device},
        local_files_only=True,
    ).eval()


@dataclass
class PreparedModels:
    root: Path
    experts: dict
    vae: AutoencoderKLWan
    scheduler_config: dict
    cutoff: float


@torch.no_grad()
def prepare(root, tracker):
    base = root / "base"
    config = dict(UniPCMultistepScheduler.load_config(base / "scheduler"))
    cutoff = (
        json.loads((base / "model_index.json").read_text())["boundary_ratio"] * config["num_train_timesteps"]
    )
    experts = {}
    for stage, folder, percent in (("high", "transformer", 5), ("low", "transformer_2", 50)):
        tracker.phase(f"Loading the {stage}-noise model and PhyGDPO adapter", percent)
        experts[stage] = expert(base, folder, root / f"step-0008/{stage}_noise_lora.safetensors")
    tracker.phase("Preparing the video decoder", 95)
    return PreparedModels(root, experts, vae_model(base, torch.device("cpu")), config, cutoff)


def expert_forward(model, device):
    if device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory < 32 * 1024**3:
        from accelerate import cpu_offload

        if not hasattr(model, "_hf_hook"):
            cpu_offload(model, execution_device=device)
        return model
    # Retain CPU parameters for later jobs. Move one expert per stage, and
    # reuse its GPU tensors for every step in that stage.
    state = {name: value.to(device) for name, value in chain(model.named_parameters(), model.named_buffers())}

    def forward(*args, **kwargs):
        return torch.func.functional_call(model, state, args, kwargs, strict=True)

    return forward


def normalization(vae, device):
    return [
        torch.tensor(getattr(vae.config, name), device=device).view(1, -1, 1, 1, 1)
        for name in ("latents_mean", "latents_std")
    ]


@torch.inference_mode()
def encode_text(base, prompt):
    encoder = UMT5EncoderModel.from_pretrained(
        base / "text_encoder",
        torch_dtype=DTYPE,
        device_map={"": "cpu"},
        local_files_only=True,
    ).eval()
    tokenizer = T5TokenizerFast.from_pretrained(base / "tokenizer", local_files_only=True)
    tokens = tokenizer(prompt_clean(prompt), truncation=True, max_length=512, return_tensors="pt")
    output = encoder(tokens.input_ids, tokens.attention_mask).last_hidden_state
    return torch.nn.functional.pad(output, (0, 0, 0, 512 - output.shape[1]))


def encode_image(vae, image, width, height, frames, device):
    image = ImageOps.fit(image, (width, height), method=Image.Resampling.LANCZOS)
    pixels = (
        VideoProcessor(vae_scale_factor=8).preprocess(image, height=height, width=width).to(device, DTYPE)
    )
    condition = torch.zeros((1, 3, frames, height, width), device=device, dtype=DTYPE)
    condition[:, :, 0] = pixels
    mean, std = normalization(vae, device)
    latent = ((vae.encode(condition).latent_dist.mode().float() - mean) * std.reciprocal()).bfloat16()
    mask = latent.new_zeros((1, 4, *latent.shape[2:]))
    mask[:, :, 0] = 1
    return torch.cat((mask, latent), dim=1)


@torch.no_grad()
def generate(prepared, prompt, image, path, case_id, seed, width, height, frames, steps, target, progress):
    device = torch.device("cuda")
    progress(0.04, desc="Preparing the prompt and starting frame")
    native_size = (width, height, frames) == (832, 480, 81)
    cached = example_tensors(f"{case_id}.safetensors") if case_id else None
    if cached is not None:
        text = cached["text"].to(device)
        condition = cached["condition"].to(device) if native_size else None
    else:
        text = encode_text(prepared.root / "base", prompt).to(device)
        condition = None
    vae = prepared.vae.to(device)
    if condition is None:
        condition = encode_image(vae, image, width, height, frames, device)
    scheduler = UniPCMultistepScheduler.from_config(prepared.scheduler_config)
    scheduler.set_timesteps(STEPS, device=device)
    cutoff = prepared.cutoff
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (1, 16, *condition.shape[2:])
    noise = example_tensors(f"noise-{seed}.safetensors") if case_id and native_size else None
    if noise is not None:
        latent = noise["noise"]
        if tuple(latent.shape) != shape or latent.dtype != torch.float32:
            raise ValueError("Unexpected initial noise for this example.")
        latent = latent.to(device)
    else:
        latent = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    print(
        f"Wan2.2 Step 8 case={case_id or 'custom'} seed={seed} size={width}x{height} frames={frames} "
        f"timesteps={scheduler.timesteps.tolist()} GPU={torch.cuda.get_device_name(device)}",
        flush=True,
    )
    forward, active = None, None
    for number, timestep in enumerate(scheduler.timesteps, 1):
        stage = "high" if timestep >= cutoff else "low"
        if stage != active:
            del forward
            torch.cuda.empty_cache()
            progress(0.06 + 0.16 * (number - 1), desc=f"Moving the prepared {stage}-noise model to GPU")
            model = prepared.experts[stage]
            forward = expert_forward(model, device)
            active = stage
        progress(0.13 + 0.17 * (number - 1), desc=f"Denoising · step {number} of {STEPS}")
        sample = torch.cat((latent, condition), dim=1).bfloat16()
        with torch.autocast("cuda", dtype=DTYPE), model.cache_context("cond"):
            prediction = forward(sample, timestep.reshape(1), text, return_dict=False)[0]
        latent = scheduler.step(prediction, timestep, latent, return_dict=False)[0]
    del forward, model, sample, prediction, condition, text
    torch.cuda.empty_cache()
    progress(0.86, desc="Decoding video")
    mean, std = normalization(vae, device)
    decoded = vae.decode(latent.to(DTYPE) / std.to(DTYPE).reciprocal() + mean.to(DTYPE), return_dict=False)[0]
    vae.to("cpu")
    result = VideoProcessor(vae_scale_factor=8).postprocess_video(decoded, output_type="np")[0]
    if not np.isfinite(result).all():
        raise ValueError("The decoded video contains invalid frames.")
    progress(0.96, desc="Saving MP4")
    write_wan_mp4(
        target,
        (np.rint(frame * 255).clip(0, 255).astype(np.uint8) for frame in result),
        width,
        height,
        FPS,
        frames,
    )
