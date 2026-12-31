"""Three-step inference with the pinned FastWan FullAttn 5B LoRA."""
import torch
from assets import FASTWAN_SHA256, check_hash
from safetensors.torch import load_file


def projection(name):
    """Translate the original Wan module names to Diffusers."""
    if name.startswith("blocks."):
        name = name.replace(".self_attn.", ".attn1.").replace(".cross_attn.", ".attn2.")
        name = name.replace(".ffn.0", ".ffn.net.0.proj").replace(".ffn.2", ".ffn.net.2")
        name = name.replace(".norm3", ".norm2")
        parent, _, field = name.rpartition(".")
        if field in ("q", "k", "v", "o"):
            return parent + (".to_out.0" if field == "o" else ".to_" + field)
        return name
    return {
        "patch_embedding": "patch_embedding",
        "head.head": "proj_out",
        "text_embedding.0": "condition_embedder.text_embedder.linear_1",
        "text_embedding.2": "condition_embedder.text_embedder.linear_2",
        "time_embedding.0": "condition_embedder.time_embedder.linear_1",
        "time_embedding.2": "condition_embedder.time_embedder.linear_2",
        "time_projection.1": "condition_embedder.time_proj",
    }[name]


@torch.no_grad()
def apply_fastwan(transformer, path):
    """Apply once to a fresh inference transformer, before wrapping the PhyGDPO layers."""
    check_hash(path, FASTWAN_SHA256)
    weights = load_file(path)
    for key in list(weights):
        if key.endswith(".lora_up.weight"):
            continue
        suffix = next(s for s in (".lora_down.weight", ".diff_b", ".diff") if key.endswith(s))
        stem = key.removesuffix(suffix)
        layer = transformer.get_submodule(projection(stem.removeprefix("diffusion_model.")))
        target = layer.bias if suffix == ".diff_b" else layer.weight
        delta = weights.pop(key).to(target.device, torch.float32)
        if suffix == ".lora_down.weight":
            up = weights.pop(stem + ".lora_up.weight").to(target.device, torch.float32)
            delta = up @ delta
        if delta.shape != target.shape:
            raise ValueError(f"Unexpected FastWan shape for {key}")
        target.copy_(target.float() + delta)
    if weights:
        raise ValueError("Unmatched FastWan tensors")


def schedule(shift):
    # FastWan DMD indices in the 1,000-step grid, warped by the Kiwi flow shift.
    s = torch.tensor([1.0, 0.757, 0.522])
    sigmas = shift * s / (1 + (shift - 1) * s)
    return sigmas, sigmas * 1000


def dmd_step(pred, sigmas, i, x, noise):
    clean = x.float() - sigmas[i] * pred.float()
    if i + 1 < len(sigmas):
        sigma = sigmas[i + 1]
        clean = (1 - sigma) * clean + sigma * noise()
    return clean.to(x)
