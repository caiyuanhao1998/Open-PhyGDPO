"""Verified PAI controls for evaluation and absolute high/low PhyGDPO checkpoints."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch
from safetensors import safe_open

from assets import ARMS, MODEL, REVISION, digest, read, sha

# SHA-256 of the sorted {Diffusers parameter name: hash of BF16 tensor bytes} mapping.
BASE_HASHES = {
    "high": "79daa29de356bc30033c5d2a9fcee9ca74dbc4768d1f62284e0269370e632f23",
    "low": "8ed45db0eea550ea6e55d935046a6c810a7be6db09ae56f2d62fe4bd8c323467",
}


def diffusers_key(key):
    for src, dst in (
        (".self_attn.", ".attn1."),
        (".cross_attn.", ".attn2."),
        (".o.", ".to_out.0."),
        (".k.", ".to_k."),
        (".q.", ".to_q."),
        (".v.", ".to_v."),
        (".norm3.", ".norm2."),
        (".ffn.0.", ".ffn.net.0.proj."),
        (".ffn.2.", ".ffn.net.2."),
        (".modulation", ".scale_shift_table"),
        (".before_proj.", ".proj_in."),
        (".after_proj.", ".proj_out."),
    ):
        key = key.replace(src, dst)
    return key


@torch.no_grad()
def pai_controls(root, arm, params=None):
    # The compact release already uses Diffusers names. Also accept the original PAI files.
    path = root / f"{arm}.safetensors"
    compact = path.is_file()
    if not compact:
        path = root / (arm + "_noise_model") / "diffusion_pytorch_model.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"Missing {arm} VACE controls in {root}. Run download.py vace.")
    hashes = {}
    with safe_open(path, framework="pt", device="cpu") as src:
        for raw in src.keys():
            if not raw.startswith(("vace_blocks.", "vace_patch_embedding.")):
                continue
            k = raw if compact else diffusers_key(raw)
            t = src.get_tensor(raw)
            if k in hashes or t.dtype != torch.bfloat16:
                raise ValueError(f"Invalid PAI tensor {k}")
            hashes[k] = hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()
            if params is not None:
                if t.shape != params[k].shape:
                    raise ValueError(f"Incorrect shape for {k}")
                params[k].copy_(t)
    if (
        len(hashes) != 236
        or digest(hashes) != BASE_HASHES[arm]
        or (params is not None and params.keys() != hashes.keys())
    ):
        raise ValueError(f"Unexpected PAI {arm} control weights in {path}")


def check_baseline(root):
    for arm in ARMS:
        pai_controls(root, arm)


@contextmanager
@torch.no_grad()
def baseline(models, root):
    """Only before optimizer or checkpoint loading. Preserve both frozen reference branches."""
    if any(not torch.equal(p, e.base[k]) for e in models for k, p in e.params.items()):
        raise RuntimeError("The PAI comparison must run before loading a policy")
    try:
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(pai_controls, root, e.arm, e.params) for e in models]
            for job in jobs:
                job.result()
        yield
    finally:
        for e in models:
            for k, p in e.params.items():
                p.copy_(e.base[k])
                if not torch.equal(p, e.base[k]):
                    raise RuntimeError(f"Could not restore the OmniVCus parameter {k}")


@torch.no_grad()
def load_policy(path, models=None):
    state = read(path / "state.json")
    if state["config"]["model"] != MODEL or state["config"]["version"] != REVISION:
        raise ValueError("Checkpoint and OmniVCus release differ")
    by_arm = {} if models is None else {e.arm: e.params for e in models}
    for arm in ARMS:
        f = path / (arm + ".safetensors")
        if sha(f) != state["weights"][arm]:
            raise ValueError(f"Hash mismatch for {f}")
        with safe_open(f, framework="pt") as sf:
            meta = sf.metadata()
            if (
                meta["expert"] != arm
                or meta["step"] != str(state["step"])
                or meta["type"] != "absolute"
                or meta["revision"] != REVISION
                or len(sf.keys()) != 236
            ):
                raise ValueError(f"Incorrect expert or checkpoint metadata in {f}")
            if models is not None:
                params = by_arm[arm]
                if set(sf.keys()) != params.keys():
                    raise ValueError(f"Missing control tensors in {f}")
                for name, p in params.items():
                    value = sf.get_tensor(name)
                    if (
                        value.shape != p.shape
                        or value.dtype != p.dtype
                        or not torch.isfinite(value).all()
                    ):
                        raise ValueError(f"Bad tensor {name} in {f}")
                    p.copy_(value)
    return state
