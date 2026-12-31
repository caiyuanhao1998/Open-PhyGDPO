"""One frozen Wan DiT per noise range, with two independent complete VACE branches (policy, frozen)."""
import copy
import gc
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from accelerate import init_empty_weights
from diffusers import WanVACETransformer3DModel
from safetensors import safe_open
from torch import nn

from assets import ARMS, EXPERT, read

BF = torch.bfloat16
TIMES = (1000.0, 937.5, 833.3333129882812, 625.0, 0.0)
PER_ARM = 3049101312
CUTS = (0, 10, 20, 30, 40)
ORDER = [1, 2, 3, 0, 4, 5, 6, 7]


def say(*a):
    print(time.ctime(), *a, flush=True)


def module_index(k):
    if k.startswith("blocks."):
        return int(k.split(".")[1]) // 10
    if k.startswith("vace_blocks."):
        return int(k.split(".")[1]) // 2
    if k == "scale_shift_table" or k.startswith("proj_out."):
        return 3
    return 0


class Expert:
    def __init__(self, arm, model_dir):
        self.arm = arm
        self.offset = 4 * ARMS.index(arm)
        self.devs = [torch.device("cuda", ORDER[i + self.offset]) for i in range(4)]
        self.root = model_dir / (EXPERT + arm)
        with init_empty_weights():
            self.m = WanVACETransformer3DModel.from_config(
                WanVACETransformer3DModel.load_config(self.root)
            )
        assert self.m.config.vace_layers == list(range(0, 40, 5))
        self.m.eval().requires_grad_(False)
        self.m.rope.to(self.devs[0])
        self.idx = read(self.root / "diffusion_pytorch_model.safetensors.index.json")["weight_map"]
        self.ctrl = {k for k in self.idx if k.startswith(("vace_blocks.", "vace_patch_embedding."))}
        assert set(self.idx) == set(dict(self.m.named_parameters())) and len(self.ctrl) == 236
        self.sizes = {k: p.shape for k, p in self.m.named_parameters()}
        self.buffers = {}

    def load_one(self, file):
        # Load every tensor from the published OmniVCus Fast checkpoint,
        # including its already trained VACE branch. No backbone adapter substitution.
        with safe_open(self.root / file, framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                assert self.idx[k] == file
                dev = self.devs[module_index(k)]
                t = f.get_tensor(k)
                assert t.shape == self.sizes[k] and t.dtype == BF
                self.buffers[k] = t.to(device=dev, dtype=BF)
        say(self.arm, file, "loaded")

    def install(self):
        assert set(self.idx) == set(self.buffers)
        for k, t in self.buffers.items():
            parent, _, leaf = k.rpartition(".")
            setattr(
                self.m.get_submodule(parent), leaf, nn.Parameter(t, requires_grad=k in self.ctrl)
            )
        self.buffers.clear()
        self.params = {k: p for k, p in self.m.named_parameters() if p.requires_grad}
        assert (
            set(self.params) == self.ctrl
            and sum(p.numel() for p in self.params.values()) == PER_ARM
        )
        self.reference = [copy.deepcopy(v).requires_grad_(False) for v in self.m.vace_blocks]
        self.ref_patch = copy.deepcopy(self.m.vace_patch_embedding).requires_grad_(False)
        self.base = {"vace_patch_embedding." + k: p for k, p in self.ref_patch.named_parameters()}
        for i, m in enumerate(self.reference):
            self.base.update({f"vace_blocks.{i}." + k: p for k, p in m.named_parameters()})
        assert set(self.base) == self.ctrl and all(
            p.data_ptr() != self.base[k].data_ptr() and not self.base[k].requires_grad
            for k, p in self.params.items()
        )
        assert all(torch.equal(self.base[k], p) for k, p in self.params.items())
        self.total = sum(p.numel() for p in self.m.parameters())
        say("READY", self.arm, self.total, "trainable", PER_ARM, "frozen", self.total - PER_ARM)


def require_devices():
    if torch.cuda.device_count() != 8:
        raise RuntimeError(
            "Expose exactly eight BF16 GPUs with CUDA_VISIBLE_DEVICES for this pipeline."
        )
    for device in range(8):
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f"GPU {device} does not support native BF16")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def prepare(model_dir):
    experts = [Expert(n, model_dir) for n in ARMS]
    with ThreadPoolExecutor(4) as pool:
        tasks = [
            pool.submit(e.load_one, file) for e in experts for file in sorted(set(e.idx.values()))
        ]
        for t in tasks:
            t.result()
    for e in experts:
        e.install()
    gc.collect()
    torch.cuda.empty_cache()
    say("Base memory GiB", [round(torch.cuda.memory_allocated(d) / 2**30, 3) for d in range(8)])
    return experts


def move(v, device):
    if isinstance(v, tuple):
        return tuple(move(x, device) for x in v)
    if torch.is_tensor(v):
        return v.detach().to(device)
    return v
