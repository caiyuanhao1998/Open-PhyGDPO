"""Full-size AdamW with FP32 weights, gradient accumulators, and host-resident FP32 moments."""
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from assets import read, save, sha
from expert import BF, PER_ARM, say


@torch.no_grad()
def apply(w, grad, m, v, step, lr):
    m.lerp_(grad, 0.1)
    v.mul_(0.999).addcmul_(grad, grad, value=0.001)
    den = v.sqrt().div_(math.sqrt(1.0 - 0.999**step)).add_(1e-8)
    w.mul_(1.0 - lr * 0.01).addcdiv_(m, den, value=-lr / (1.0 - 0.9**step))


def check_math():
    q = torch.linspace(-0.03, 0.03, 1000, device="cuda:0")
    w = q.clone()
    p = torch.nn.Parameter(q)
    opt = torch.optim.AdamW([p], lr=1e-6, weight_decay=0.01, fused=True)
    m, v = torch.zeros_like(q), torch.zeros_like(q)
    for k in range(1, 9):
        g = torch.cos(q.detach() * k) * 2.0e-5
        p.grad = g
        opt.step()
        apply(w, g, m, v, k, 1.0e-6)
    d = float((w - p.detach()).abs().max())
    assert d < 2.0e-8, d
    say("AdamW math PASS max abs", d)


class Shard:
    def __init__(self, slot, j):
        self.slot = slot
        self.dev = slot.e.devs[j]
        self.id = slot.e.arm + "-" + str(j)
        self.names = sorted(k for k, v in slot.e.params.items() if v.device == self.dev)
        self.moments = {}

    @torch.no_grad()
    def advance(self, step, lr, norm):
        torch.cuda.set_device(self.dev)
        clip = min(1.0, 1.0 / (norm + 1e-6))
        stats = []
        for k in self.names:
            p = self.slot.e.params[k]
            g = self.slot.grads[k]
            w = self.slot.weights[k]
            g.mul_(clip)
            if step == 1:
                m = torch.zeros_like(w)
                v = torch.zeros_like(w)
            else:
                m0, v0 = self.moments[k]
                m = m0.to(self.dev)
                v = v0.to(self.dev)
            apply(w, g, m, v, step, lr)
            if step == 1:
                self.moments[k] = (m.cpu(), v.cpu())
            else:
                m0.copy_(m)
                v0.copy_(v)
            g.zero_()
            p.copy_(w)
            base = self.slot.e.base[k]
            stats.append(
                torch.stack(
                    [
                        (p != base).sum().float(),
                        (w - base.float()).square().sum(),
                        (p.float() - base.float()).square().sum(),
                    ]
                )
            )
            del m, v
        vals = torch.stack(stats).cpu()
        assert torch.isfinite(vals).all()
        return dict(zip(self.names, vals.tolist()))

    def save_state(self, root, step):
        # One shard at a time per writer keeps optimizer snapshots within host memory.
        torch.cuda.set_device(self.dev)
        f = root / (self.id + ".pt")
        tmp = f.with_suffix(".writing")
        obj = dict(
            step=step,
            names=self.names,
            weights=[self.slot.weights[n].cpu() for n in self.names],
            moments=self.moments,
        )
        torch.save(obj, tmp)
        tmp.replace(f)
        return dict(name=f.name, size=f.stat().st_size, sha=sha(f))

    def restore(self, root, step):
        f = root / (self.id + ".pt")
        obj = torch.load(f, map_location="cpu", mmap=True, weights_only=True)
        assert self.names == obj["names"] and obj["step"] == step
        for k, w in zip(self.names, obj["weights"], strict=True):
            self.slot.weights[k].copy_(w)
            self.slot.e.params[k].copy_(self.slot.weights[k])
            self.moments[k] = tuple(x.clone() for x in obj["moments"][k])
        del obj


def shards_for(slots):
    return [Shard(slot, j) for slot in slots for j in range(4)]


def optimize(shards, pool, k, rates, norms):
    jobs = [pool.submit(s.advance, k, rates[i // 4], norms[i // 4]) for i, s in enumerate(shards)]
    vals = [{}, {}]
    for i, j in enumerate(jobs):
        vals[i // 4].update(j.result())
    assert all(len(q) == 236 for q in vals)
    return vals


class Slot:
    # Accumulate per chunk in FP32, releasing the temporary BF16 gradients immediately.
    def __init__(self, e):
        self.e = e
        self.grads = {}
        self.weights = {}
        self.count = Counter()
        self.allocate()
        for k, p in e.params.items():
            self.weights[k] = p.detach().float()
            p.register_post_accumulate_grad_hook(self.callback(k))

    def callback(self, k):
        def hook(p):
            assert p.grad is not None
            self.grads[k].add_(p.grad)
            p.grad = None
            self.count[k] += 1

        return hook

    def allocate(self):
        assert not self.grads
        self.grads.update(
            {k: torch.zeros_like(p, dtype=torch.float32) for k, p in self.e.params.items()}
        )

    def inspect(self, expected):
        assert set(self.count) == set(self.e.params) and min(self.count.values()) >= 2 * expected
        assert all(p.grad is None for p in self.e.m.parameters())
        assert all(p.grad is None and not p.requires_grad for p in self.e.base.values())
        norms = {k: g.norm() for k, g in self.grads.items()}
        nums = {k: float(g) for k, g in norms.items()}
        assert all(math.isfinite(v) for v in nums.values())
        assert sum(x > 0 for x in nums.values()) == 236, (
            self.e.arm,
            [k for k, v in nums.items() if not v],
        )
        self.count.clear()
        return sum(v * v for v in nums.values()) ** 0.5, nums


def verify(path, models, check_base=False):
    output = path.parent
    meta = read(path / "state.json")
    assert meta["config_sha"] == sha(output / "config.json")
    for e in models:
        f = path / (e.arm + ".safetensors")
        assert sha(f) == meta["weights"][e.arm]
        with safe_open(f, framework="pt") as z:
            assert set(z.keys()) == e.ctrl
            assert z.metadata()["expert"] == e.arm and z.metadata()["step"] == str(meta["step"])
            for name, p in e.params.items():
                val = z.get_tensor(name)
                assert (
                    val.dtype == BF
                    and torch.equal(val, p.detach().cpu())
                    and torch.isfinite(val).all()
                )
        if check_base:
            for file in sorted({e.idx[k] for k in e.ctrl}):
                with safe_open(e.root / file, framework="pt") as f:
                    for k in (k for k in e.ctrl if e.idx[k] == file):
                        assert torch.equal(f.get_tensor(k), e.base[k].cpu())
    return meta


def save_weights(output, step, models, config, info):
    root = output / f"step-{step:04d}"
    root.mkdir(exist_ok=True)
    hashes = {}
    for e in models:
        p = root / (e.arm + ".safetensors")
        tmp = p.with_suffix(".writing")
        obj = {k: v.detach().cpu().contiguous() for k, v in e.params.items()}
        assert set(obj) == e.ctrl and len(obj) == 236
        save_file(
            obj,
            tmp,
            metadata=dict(
                method="Online PhyGDPO",
                expert=e.arm,
                step=str(step),
                scope="vace_blocks.* and vace_patch_embedding.*",
                type="absolute",
                scorer="none",
                negative_count="1",
                base="CaiYuanhao/OmniVCus/Wan2.2-OmniVCus-Fast-14B-" + e.arm,
                revision=config["version"],
            ),
        )
        tmp.replace(p)
        del obj
        hashes[e.arm] = sha(p)
        say("Saved full OmniVCus VACE checkpoint", step, e.arm, p.stat().st_size)
    save(
        root / "state.json",
        dict(
            step=step,
            weights=hashes,
            config=config,
            config_sha=sha(output / "config.json"),
            samples=info["samples"],
            slots=info["slots"],
            padding=info["padding"],
        ),
    )
    verify(root, models)
    return root


def recovery(output, step, shards):
    old = read(output / "resume.json") if (output / "resume.json").exists() else {}
    slot = 1 - old.get("slot", 1)
    path = output / f"recovery-{slot}"
    path.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        sizes = [j.result() for j in [pool.submit(x.save_state, path, step) for x in shards]]
    assert sum(f["size"] for f in sizes) >= PER_ARM * 2 * 12
    save(path / "ready.json", dict(step=step, files=sizes, config_sha=sha(output / "config.json")))
    save(
        output / "resume.json",
        dict(step=step, slot=slot, path=path.name, sha=sha(path / "ready.json")),
    )
    say("Recovery saved", step, sum(q["size"] for q in sizes))


@torch.no_grad()
def load(output, shards):
    f = output / "resume.json"
    if not f.exists():
        return 0
    record = read(f)
    step = record["step"]
    path = output / f"recovery-{record['slot']}"
    if record["slot"] not in (0, 1) or path.name != record["path"]:
        raise ValueError("Invalid optimizer recovery slot")
    meta = read(path / "ready.json")
    if (
        sha(path / "ready.json") != record["sha"]
        or meta["config_sha"] != sha(output / "config.json")
        or step != meta["step"]
    ):
        raise ValueError("The recovery manifest does not match this run")
    for s, info in zip(shards, meta["files"], strict=True):
        p = path / (s.id + ".pt")
        if info["name"] != p.name or p.stat().st_size != info["size"] or sha(p) != info["sha"]:
            raise ValueError(f"Invalid optimizer shard {p}")
        s.restore(path, step)
        say("Restored", step, s.id)
    return step
