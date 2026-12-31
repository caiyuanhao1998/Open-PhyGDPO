"""Wan block for the 720p training pipeline. Only row-independent operations use chunks.
All self-attention queries attend to the entire sequence. Replay one block at a time in backward.
"""
import os

import torch
from torch.nn import functional as F

CHUNK = int(os.environ.get("OMNI_CHUNK", "4096"))


def ranges(n, batch=2):
    width = n if batch == 1 else CHUNK
    for a in range(0, n, width):
        yield slice(a, min(n, a + width))


def mods(b, tm):
    return (b.scale_shift_table + tm.float()).chunk(6, dim=1)


def rotary(x, cos, sin):
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    co = cos[..., ::2]
    si = sin[..., 1::2]
    z = torch.empty_like(x)
    z[..., ::2] = a * co - b * si
    z[..., 1::2] = a * si + b * co
    return z


def projections(b, x, mod, rope, s):
    a = b.attn1
    h = (b.norm1(x.float()) * (1 + mod[1]) + mod[0]).to(x.dtype)
    q = a.norm_q(a.to_q(h)).unflatten(-1, (a.heads, -1))
    k = a.norm_k(a.to_k(h)).unflatten(-1, (a.heads, -1))
    v = a.to_v(h).unflatten(-1, (a.heads, -1))
    co, si = rope[0][:, s], rope[1][:, s]
    return rotary(q, co, si), rotary(k, co, si), v


def finish(b, x, z, context, mod):
    out = b.attn1.to_out[1](b.attn1.to_out[0](z))
    x = (x.float() + out * mod[2]).to(x.dtype)
    x = x + b.attn2(b.norm2(x.float()).to(x.dtype), context, None, None)
    h = (b.norm3(x.float()) * (1 + mod[4]) + mod[3]).to(x.dtype)
    return (x.float() + b.ffn(h).float() * mod[5]).to(x.dtype)


@torch.no_grad()
def project(b, x, mod, rope, whole=False):
    n = x.shape[1]
    q, k, v = [
        torch.empty_like(x, memory_format=torch.contiguous_format).unflatten(
            -1, (b.attn1.heads, -1)
        )
        for _ in range(3)
    ]
    for s in ranges(n, 1 if whole else 2):
        vals = projections(b, x[:, s], mod, rope, s)
        for dest, val in zip((q, k, v), vals):
            dest[:, s].copy_(val)
    return q, k, v


def attention(q, k, v):
    return (
        F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        .transpose(1, 2)
        .flatten(2, 3)
    )


@torch.no_grad()
def forward(b, x, info, whole=False):
    ctx, tm, rope = info[:3]
    mod = mods(b, tm)
    a = attention(*project(b, x, mod, rope, whole))
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    for s in ranges(x.shape[1], 1 if whole else 2):
        out[:, s] = finish(b, x[:, s], a[:, s], ctx, mod)
    return out


def backward(b, x, info, dy, dhint=None):
    # The incoming gradient on the carry state and the gradient from the hint projection are independent.
    assert not x.requires_grad
    ctx, tm, rope = info[:3]
    with torch.no_grad():
        q, k, v = project(b, x, mods(b, tm), rope)
    for w in (q, k, v):
        w.requires_grad_(True)
    a = attention(q, k, v)
    dx = torch.empty_like(x, memory_format=torch.contiguous_format)
    da = torch.empty_like(a, memory_format=torch.contiguous_format)
    for s in ranges(x.shape[1]):
        xi = x[:, s].detach().requires_grad_(True)
        ai = a[:, s].detach().requires_grad_(True)
        y = finish(b, xi, ai, ctx, mods(b, tm))
        if dhint is not None:
            hint = b.proj_out(y)
            if dy is None:
                hint.backward(dhint[:, s])
            else:
                torch.autograd.backward((y, hint), (dy[:, s], dhint[:, s]))
            del hint
        else:
            y.backward(dy[:, s])
        dx[:, s] = xi.grad
        da[:, s] = ai.grad
        del y, xi, ai
    a.backward(da)
    dq, dk, dv = q.grad, k.grad, v.grad
    del q, k, v, a, da, w
    for s in ranges(x.shape[1]):
        xi = x[:, s].detach().requires_grad_(True)
        vals = projections(b, xi, mods(b, tm), rope, s)
        torch.autograd.backward(vals, (dq[:, s], dk[:, s], dv[:, s]))
        dx[:, s].add_(xi.grad)
        del xi, vals
    return dx
