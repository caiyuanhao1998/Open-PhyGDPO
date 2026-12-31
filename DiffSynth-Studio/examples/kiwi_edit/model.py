"""Kiwi-Edit joint 5B with attention LoRAs shared by training and inference."""
import math

import fastwan
import torch
from assets import REVISION, component
from diffusers import WanTransformer3DModel
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

BF = torch.bfloat16


class Adapter(nn.Module):
    def __init__(self, layer, rank):
        super().__init__()
        self.base = layer
        device = layer.weight.device
        self.A = nn.Parameter(torch.empty(rank, layer.in_features, device=device))
        self.B = nn.Parameter(torch.zeros(layer.out_features, rank, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.active = True
        self.reference = None

    def forward(self, x):
        out = self.base(x)
        if not self.active and self.reference is None:
            return out
        a, b = (self.A, self.B) if self.active else self.reference
        return out + F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype))


def adapter_rank(path):
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
    if meta.get("base") != REVISION or meta.get("scale") != "1":
        raise ValueError(f"{path} is not a compatible Kiwi-Edit-5B LoRA")
    return int(meta["rank"])


def checkpoint_block(forward):
    # Kiwi calls individual DiT blocks directly, bypassing the Diffusers forward.
    def run(*args, **kwargs):
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        return checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=False, **kwargs)

    return run


class Kiwi:
    def __init__(
        self, base, rank, *, seed=721, with_reference=False, checkpoint_blocks=False, fastwan_lora=None
    ):
        embedder = component(base, "conditional_embedder").ConditionalEmbedder
        pipeline = component(base, "pipeline_kiwi_edit").KiwiEditPipeline

        def frozen(cls, subfolder):
            model = cls.from_pretrained(base / subfolder, torch_dtype=BF)
            return model.to("cuda", BF).eval().requires_grad_(False)

        transformer = frozen(WanTransformer3DModel, "transformer")
        self.fastwan = fastwan_lora is not None
        if self.fastwan:
            fastwan.apply_fastwan(transformer, fastwan_lora)
        # Keep the heavy encoders and the VAE out of memory while the DiT runs.
        self.pipe = pipeline(
            transformer=transformer,
            vae=None,
            scheduler=None,
            mllm_encoder=None,
            source_embedder=frozen(embedder, "source_embedder"),
            ref_embedder=frozen(embedder, "ref_embedder") if with_reference else None,
        )
        self.adapters = []
        self.rank = rank
        if rank:
            torch.manual_seed(seed)
            for name, layer in list(transformer.named_modules()):
                if (
                    isinstance(layer, nn.Linear)
                    and (".attn1." in name or ".attn2." in name)
                    and name.endswith((".to_q", ".to_k", ".to_v", ".to_out.0"))
                ):
                    adapter = Adapter(layer, rank)
                    parent, field = name.rsplit(".", 1)
                    setattr(transformer.get_submodule(parent), field, adapter)
                    self.adapters.append(adapter)
            if len(self.adapters) != 240:
                raise ValueError(f"Expected 240 attention projections, found {len(self.adapters)}")
        self.params = {k: p for k, p in transformer.named_parameters() if p.requires_grad}
        if checkpoint_blocks:
            for block in transformer.blocks:
                block.forward = checkpoint_block(block.forward)

    def active(self, enabled):
        for adapter in self.adapters:
            adapter.active = enabled

    @torch.no_grad()
    def load(self, path, *, as_reference=False):
        if adapter_rank(path) != self.rank:
            raise ValueError(f"Adapter rank mismatch for {path}")
        tensors = load_file(path)
        if tensors.keys() != self.params.keys():
            raise ValueError(f"Unexpected LoRA parameter names in {path}")
        for name, param in self.params.items():
            if param.shape != tensors[name].shape:
                raise ValueError(f"Unexpected shape for {name}")
            param.copy_(tensors[name])
        if as_reference:
            for adapter in self.adapters:
                adapter.reference = (adapter.A.clone(), adapter.B.clone())

    def save(self, path):
        tmp = path.with_suffix(".tmp")
        save_file(
            {k: p.detach().cpu().contiguous() for k, p in self.params.items()},
            tmp,
            metadata={"rank": str(self.rank), "scale": "1", "base": REVISION},
        )
        tmp.replace(path)

    @torch.no_grad()
    def sample(self, src, ctx, steps, seeds, *, ref=None, shift=5.0, on_step=None):
        """Draw new noise on CPU so both inference arms use the same initial latent."""
        if self.fastwan and steps != 3:
            raise ValueError("FastWan requires exactly three denoising steps")
        grid = fastwan.schedule(shift) if self.fastwan else self.pipe._setup_scheduler(steps, shift=shift)
        sigmas, times = [s.to(src.device) for s in grid]
        generators = [torch.Generator().manual_seed(seed) for seed in seeds]
        shape = src.shape

        def noise():
            return torch.cat([torch.randn(shape, generator=g) for g in generators]).to(src.device)

        x = noise().to(BF)
        src = src.expand_as(x)
        ctx = ctx.expand(len(seeds), -1, -1)
        images = [ref.expand(len(seeds), -1, -1, -1, -1)] if ref is not None else None
        for i in range(steps):
            pred = self.pipe._model_forward(x, times[i : i + 1].to(BF), ctx, src, images, sigmas, times)
            if self.fastwan:
                x = fastwan.dmd_step(pred, sigmas, i, x, noise)
            else:
                x = self.pipe._scheduler_step(pred, sigmas, i, x)
            if on_step is not None:
                on_step(i + 1, steps)
        if not torch.isfinite(x).all():
            raise FloatingPointError("Non-finite Kiwi rollout")
        return x

    def error(self, clean, src, ctx, noise, sigma):
        """One flow-matching error per candidate, using common noise and timestep."""
        x = torch.lerp(clean.float(), noise, sigma).to(BF)
        times = sigma * 1000
        v = self.pipe._model_forward(
            x, times.to(BF), ctx.expand(len(x), -1, -1), src.expand_as(x), None, sigma, times
        )
        return (v.float() - (noise - clean.float())).square().flatten(1).mean(1)
