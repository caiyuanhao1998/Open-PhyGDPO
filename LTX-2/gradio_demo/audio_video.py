"""Single-GPU inference with the released joint audio-video adapter."""
from contextlib import nullcontext
import json

import numpy as np
from peft import LoraConfig, inject_adapter_in_model
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn

from ltx_core.model.transformer.model_configurator import LTXModelConfigurator
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_trainer.model_loader import load_video_vae_encoder
from ltx_trainer.validation.runner import ValidationRunner

from demo_ui.presets import example_tensor
from example_noise import ExampleNoise
from mux import Decoder, FPS
from sampler import Sampler
from settings import TRANSFORMER, VIDEO_VAE

DTYPE = torch.bfloat16
REVISION = "f2edf5c6682a60c5c84c1591e861cbf23b3d50f2"


def example_file(filename):
    return example_tensor("LTX", REVISION, "ltx25", filename)


def transformer(base, adapter_path, tracker):
    device = torch.device("cpu")
    # Warm the file cache in disk order. Offloaded layers can then share the mapped
    # weights with the OS instead of retaining a second 22B model in host RAM.
    files = (base / TRANSFORMER, adapter_path)
    tracker.phase(
        "Reading the audio-video model and PhyGDPO adapter", 1, 90, sum(p.stat().st_size for p in files)
    )
    block = bytearray(8 * 1024**2)
    for path in files:
        with path.open("rb", buffering=0) as stream:
            while count := stream.readinto(block):
                tracker.advance(count)
    with safe_open(base / TRANSFORMER, framework="pt") as source, safe_open(
        adapter_path, framework="pt"
    ) as adapter:
        architecture = {"config": json.loads(source.metadata()["config"])}
        adapter_keys = set(adapter.keys())
        targets = {
            key.split(".", 3)[3].removesuffix(".lora_A.weight")
            for key in adapter_keys
            if key.endswith(".lora_A.weight")
        }
        if len(targets) != 24 or len(adapter_keys) != 2304:
            raise ValueError("The Step 22 LTX adapter has an unexpected tensor layout.")
        with torch.device("meta"):
            model = LTXModelConfigurator.from_metadata(architecture)
            model.requires_grad_(False)
            inject_adapter_in_model(
                LoraConfig(r=32, lora_alpha=32, target_modules=list(targets), bias="none"),
                model,
                low_cpu_mem_usage=True,
            )
        core_targets, adapter_targets = {}, {}
        parameters = list(model.named_parameters())
        for name, parameter in parameters:
            if ".lora_" in name:
                key = "diffusion_model." + name.replace(".default.weight", ".weight")
                adapter_targets[key] = (name, parameter)
            else:
                key = "model.diffusion_model." + name.replace(".base_layer.", ".")
                core_targets[key] = (name, parameter)
        if set(adapter_targets) != adapter_keys or not set(core_targets).issubset(source.keys()):
            raise ValueError("The published transformer and Step 22 adapter do not match the model.")
        tracker.phase("Preparing the transformer layers", 90, 99, sum(p.numel() for _, p in parameters))
        for archive, targets in ((source, core_targets), (adapter, adapter_targets)):
            # Keep matching BF16 weights file-backed so the CPU prompt encoder can reuse host memory.
            for key in archive.offset_keys():
                if key not in targets:
                    continue
                name, parameter = targets[key]
                tensor = archive.get_tensor(key)
                if tensor.shape != parameter.shape:
                    raise ValueError(f"The shape of {name} does not match the LTX release.")
                parent, _, leaf = name.rpartition(".")
                weight = tensor.to(device=device, dtype=DTYPE)
                model.get_submodule(parent).register_parameter(
                    leaf, nn.Parameter(weight, requires_grad=False)
                )
                tracker.advance(parameter.numel())
    model.set_gradient_checkpointing(False)
    return model.eval().to(device)


class ProgressDenoiser(SimpleDenoiser):
    def __init__(self, progress, steps):
        super().__init__()
        self.progress = progress
        self.steps = steps
        self.index = 0

    def __call__(self, *args, **kwargs):
        self.index += 1
        self.progress(
            0.18 + 0.66 * (self.index - 1) / self.steps,
            desc=f"Denoising video and audio · step {self.index} of {self.steps}",
        )
        return super().__call__(*args, **kwargs)


@torch.inference_mode()
def generate(prepared, prompt, image, path, case, seed, width, height, frames, steps, target, progress):
    base, backbone = prepared
    device = torch.device("cuda")
    progress(0.03, desc="Preparing the prompt and starting frame")
    first = None
    if case:
        filename = "conditioning.safetensors" if case == "soccer-p3" else f"{case}.safetensors"
        tensors = load_file(example_file(filename), device="cuda")
        text = {key: tensors[key][0] for key in ("context", "audio_context")}
        if (width, height) == (832, 480):
            first = tensors["image"]
    else:
        from prepare import text_encoder

        text = text_encoder(base, device)(prompt)
    if first is None:
        vae = load_video_vae_encoder(base / VIDEO_VAE, device=device, dtype=DTYPE).eval()
        rgb = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float().div_(255)
        first = ValidationRunner._encode_image(rgb, height, width, vae, device).to(device)
        del vae
    torch.cuda.empty_cache()
    noise = None
    if case and (width, height, frames, steps, seed) == (832, 480, 81, 8, 0):
        noise = ExampleNoise(example_file("example-noise.safetensors"))
    offload_layers = torch.cuda.get_device_properties(device).total_memory < 48 * 1024**3
    if offload_layers:
        from accelerate import cpu_offload

        if not hasattr(backbone, "_hf_hook"):
            cpu_offload(backbone, execution_device=device)
    else:
        backbone.to(device)
    sampler = Sampler(backbone, base, device, FPS, width=width, height=height, frames=frames, steps=steps)
    try:
        video, audio, rng = sampler.sample(
            first, text, seed, denoiser=ProgressDenoiser(progress, steps), example_noise=noise
        )
    finally:
        if not offload_layers:
            backbone.to("cpu")
    del sampler, first, text
    torch.cuda.empty_cache()
    progress(0.87, desc="Decoding video and stereo audio")
    decoder = Decoder(base, device, width=width, height=height, frames=frames)
    with noise if noise is not None else nullcontext():
        decoder.save_video(video, audio, rng, target)
    if noise is not None:
        noise.check_complete()
