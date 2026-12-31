"""Compare the complete trainable VACE branch with direct autograd on a 40-layer Wan."""
import copy
from types import SimpleNamespace

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, WanVACETransformer3DModel
from torch.nn.functional import cosine_similarity

from expert import BF, TIMES
from online import error, pair, preference, step
from pipeline import Stage


def check_gradients():
    torch.manual_seed(1226)
    torch.set_num_threads(1)
    device = torch.device("cuda", 0)
    m = (
        WanVACETransformer3DModel(
            num_attention_heads=2,
            attention_head_dim=64,
            num_layers=40,
            text_dim=128,
            freq_dim=128,
            ffn_dim=256,
        )
        .eval()
        .to(device, dtype=BF)
        .requires_grad_(False)
    )
    e = SimpleNamespace(
        m=m,
        arm="high",
        devs=[device] * 4,
        reference=copy.deepcopy(m.vace_blocks),
        ref_patch=copy.deepcopy(m.vace_patch_embedding),
    )
    stages = [Stage(e, i) for i in range(4)]
    row = dict(
        z=torch.randn(1, 16, 3, 8, 8).to(BF),
        ctx=torch.randn(1, 12, 128).to(BF),
        control=torch.randn(1, 96, 3, 8, 8).to(BF),
        level=4,
        expert=0,
        sigma=0.93,
        key="tiny",
        traces={},
        use_policy=True,
        count=1,
        positive=torch.randn(1, 16, 2, 8, 8),
        noise=torch.randn(1, 16, 3, 8, 8),
    )
    pair(row)

    def predict():
        return torch.cat(
            [
                m(
                    hidden_states=row["z"][j : j + 1].to(device, BF),
                    encoder_hidden_states=row["ctx"].to(device),
                    timestep=torch.full((1,), 930.0, device=device, dtype=torch.float32),
                    control_hidden_states=row["control"].to(device),
                    return_dict=False,
                )[0]
                for j in range(2)
            ]
        )

    with torch.no_grad():
        ref = error(row, predict())
        for k, p in m.named_parameters():
            if k.startswith(("vace_blocks.", "vace_patch_embedding.")):
                p.requires_grad_(True)
                p.add_(torch.randn_like(p) * 0.0001)
    pol = error(row, predict())
    val, margin = preference(pol, ref)
    val.backward()

    def grads():
        grads = {k: p.grad.detach().float() for k, p in m.named_parameters() if p.requires_grad}
        assert len(grads) == 236
        assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
        assert all(p.grad is None for r in [e.reference, e.ref_patch] for p in r.parameters())
        return grads

    gt = grads()
    m.zero_grad(set_to_none=True)
    for s in stages:
        s.train(row, 1.0)
    for i in [2, 1, 0]:
        stages[i].back(row)
    native = grads()

    def cat(d):
        return torch.cat([p.flatten() for p in d.values()])

    cos = cosine_similarity(cat(gt), cat(native), dim=0).item()
    dev = max(
        abs(x - y)
        for x, y in zip(row["stats"], [val.item(), margin.item(), *pol.tolist(), *ref.tolist()])
    )
    p = torch.zeros(2, requires_grad=True)
    frozen = torch.zeros(2, requires_grad=True)
    preference(p, frozen)[0].backward()
    assert p.grad.tolist() == [25.0, -25.0] and frozen.grad is None
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=5.0)
    sched.set_timesteps(sigmas=torch.linspace(1, 0, 5)[:-1].tolist(), device=device)
    assert sched.timesteps.tolist() == list(TIMES[:-1])
    z = torch.randn(1, 16, 6, 90, 160, device=device)
    for i, t in enumerate(sched.timesteps):
        v = torch.randn_like(z, dtype=BF)
        expected = sched.step(v, t, z, return_dict=False)[0]
        z = step(z, v, i)
        assert torch.equal(z, expected)
    out = dict(
        gradient_cosine=cos,
        metric_max_delta=dev,
        expected=val.item(),
        observed=row["stats"][0],
        loss_gradient=p.grad.tolist(),
        frozen_gradient=None,
        control_tensors=len(native),
        patch_gradient=native["vace_patch_embedding.weight"].norm().item(),
        euler_exact=True,
        grad_relative_error=((cat(gt) - cat(native)).norm() / cat(gt).norm()).item(),
    )
    print(out, flush=True)
    assert dev < 0.0001 and cos > 0.999 and out["patch_gradient"] > 0


if __name__ == "__main__":
    check_gradients()
