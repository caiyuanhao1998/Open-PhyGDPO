"""Score-free pairwise objective. One real video and one freshly generated negative per condition."""
import hashlib

import torch
import torch.nn.functional as F

from dataset import stamp
from expert import BF, TIMES

BETA = 50.0


def assemble(f):
    n = 1
    v = f["video"]
    h, w = v.shape[-2:]
    c = torch.zeros(1, 96, n + v.shape[2], h, w, dtype=BF)
    c[:, :16, :n] = f["ref"]
    c[:, :16, n:] = f["zero"]
    c[:, 16:32, n:] = v
    c[:, 32:, n:] = 1
    return c


def rollout(cache, r, high=None, seed=None):
    d = cache / r["split"]

    def read(t):
        return torch.load(d / t / (r["id"] + ".pt"), weights_only=True, map_location="cpu")

    f = read("video")
    p = read("text")
    assert f["stamp"] == p["stamp"] == stamp(r)
    t = p["ctx"]
    ctx = F.pad(t, (0, 0, 0, 512 - t.shape[0])).unsqueeze(0)
    c = assemble(f)
    w, h = r["size"]
    assert c.shape == (1, 96, 2 + (r["frames"] - 1) // 4, h // 8, w // 8)
    seed = r["seed"] if seed is None else seed
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(1, 16, *c.shape[2:], generator=gen)
    item = dict(key=r["id"], count=1, level=0, z=z, ctx=ctx, control=c, seed=seed, kind=r["kind"])
    if high is not None:
        assert r["split"] == "train"
        u = torch.rand((), generator=gen).item()
        u = 7 / 12 + u * 5 / 12 if high else max(0.005, u * 7 / 12)
        sigma = 5 * u / (1 + 4 * u)
        item.update(
            expert=int(not high),
            sigma=sigma,
            positive=f["target"],
            noise=torch.randn(z.shape, generator=gen),
        )
        assert (sigma >= 0.875) == high
    else:
        assert r["split"] == "test" and f["target"] is None
    return item


def pair(item):
    assert item["level"] == 4 and item["use_policy"] and item["z"].shape[0] == 1
    n = item["count"]
    pos = item.pop("positive").float()
    neg = item["z"][:, :, n:].float()
    assert pos.shape == neg.shape and torch.isfinite(neg).all() and not torch.equal(pos, neg)
    item["negative_sha256"] = hashlib.sha256(neg.contiguous().numpy().tobytes()).hexdigest()
    prefix = item["control"][:, :16, :n].float().expand(2, -1, -1, -1, -1)
    clean = torch.cat([prefix, torch.cat([pos, neg])], 2)
    noise = item.pop("noise").expand_as(clean)
    item.update(z=torch.lerp(clean, noise, item["sigma"]), velocity=(noise - clean)[:, :, n:])
    assert torch.equal(item["z"][0, :, :n], item["z"][1, :, :n])


def error(row, pred):
    return (
        (pred[:, :, row["count"] :].float() - row["velocity"].to(pred.device))
        .square()
        .flatten(1)
        .mean(1)
    )


def preference(policy, frozen, beta=BETA):
    assert policy.shape == frozen.shape == (2,)
    delta = policy - frozen.detach()
    margin = beta * (delta[1] - delta[0])
    return F.softplus(-margin), margin.detach()


def step(x, pred, i):
    # FlowMatch Euler with shift=5, matching the released Wan2.2 Fast model.
    dt = torch.tensor(TIMES[i + 1] / 1000, dtype=torch.float32) - torch.tensor(
        TIMES[i] / 1000, dtype=torch.float32
    )
    return (x.to(pred.device, torch.float32) + dt.to(pred.device) * pred).to(BF)
