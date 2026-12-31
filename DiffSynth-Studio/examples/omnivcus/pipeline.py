"""Full VACE branch training. Stage-boundary activations on host, one pair member replayed at a time."""
import os
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import torch

import block
from expert import BF, CUTS, TIMES, move
from online import BETA, error, preference, step

SLACK = int(os.environ.get("OMNI_LIVE", "4"))
KEEP = tuple(map(int, os.environ.get("OMNI_KEEP", "6,8,8,7").split(",")))


if SLACK < 1 or block.CHUNK < 1 or len(KEEP) != 4 or min(KEEP) < 0:
    raise ValueError("Expected OMNI_LIVE and OMNI_CHUNK > 0, and four nonnegative OMNI_KEEP counts")


class Stage:
    def __init__(self, e, i, beta=BETA):
        self.beta = beta
        self.e = e
        self.i = i
        self.dev = e.devs[i]
        self.m = e.m
        self.span = range(CUTS[i], CUTS[i + 1])

    @torch.no_grad()
    def begin(self, row, member):
        m = self.m
        z = row["z"][member : member + 1].to(self.dev, BF)
        ctx = row["ctx"].to(self.dev, BF)
        _, _, f, h, w = z.shape
        tm = row["sigma"] * 1000 if row["level"] == 4 else TIMES[row["level"]]
        x = m.patch_embedding(z).flatten(2).transpose(1, 2).contiguous()
        if "common" not in row:
            emb, mod, ctx, _ = m.condition_embedder(
                torch.full((1,), float(tm), device=self.dev, dtype=torch.float32), ctx, None
            )
            info = (ctx, mod.unflatten(1, (6, -1)), m.rope(z), emb, (1, f, h // 2, w // 2))
            row["common"] = move(info, "cpu")
        return x, row["control"].to(self.dev, BF)

    def head(self, x, info):
        b, f, h, w = info[-1]
        shift, scale = (self.m.scale_shift_table + info[3].unsqueeze(1)).chunk(2, dim=1)
        y = (self.m.norm_out(x.float()) * (1 + scale) + shift).to(BF)
        out = self.m.proj_out(y).reshape(b, f, h, w, 1, 2, 2, 16).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return out.flatten(6, 7).flatten(4, 5).flatten(2, 3)

    @torch.no_grad()
    def compute(self, x, c, info, teacher, whole=False, states=None):
        ctrl = self.e.reference if teacher else self.m.vace_blocks
        if self.i == 0:
            patch = self.e.ref_patch if teacher else self.m.vace_patch_embedding
            c = patch(c).flatten(2).transpose(1, 2).contiguous()
            c = ctrl[0].proj_in(c) + x

        def record(key, v):
            if states is not None:
                states[key] = v if len(states) < KEEP[self.i] else v.cpu()

        for idx in self.span:
            if idx % 5 == 0:
                branch = ctrl[idx // 5]
                record((idx, 1), c)
                c = block.forward(branch, c, info, whole)
                if whole:
                    hint = branch.proj_out(c)
                else:
                    hint = torch.cat(
                        [branch.proj_out(c[:, s]) for s in block.ranges(c.shape[1])], 1
                    )
            record((idx, 0), x)
            x = block.forward(self.m.blocks[idx], x, info, whole)
            if idx % 5 == 0:
                x = x + hint
                del hint
        return x, c

    @torch.no_grad()
    def infer(self, row):
        torch.cuda.set_device(self.dev)
        x, c = self.begin(row, 0) if self.i == 0 else move(row.pop("features"), self.dev)
        info = move(row["common"], self.dev)
        x, c = self.compute(x, c, info, not row["use_policy"], whole=True)
        if self.i < 3:
            row["features"] = move((x, c), "cpu")
        else:
            pred = self.head(x, info)
            row["z"] = step(row["z"], pred, row["level"]).cpu()
            del row["common"]
            row["level"] += 1
            assert torch.isfinite(row["z"]).all(), row["key"]
        return row

    def train(self, row, scale):
        torch.cuda.set_device(self.dev)
        assert row["expert"] == int(self.e.arm == "low") and row["z"].shape[0] == 2
        # Save only the policy boundary. All 40 trunk blocks participate in
        # the chain rule, while only the 8 VACE blocks and VACE patch are trainable.
        if self.i:
            old = row.pop("features")
            row["traces"][self.i] = old[False]
        outputs = {True: [], False: []}
        with torch.no_grad():
            for teacher in (True, False):
                for j in (0, 1):
                    x, c = self.begin(row, j) if self.i == 0 else move(old[teacher][j], self.dev)
                    info = move(row["common"], self.dev)
                    y, t = self.compute(x, c, info, teacher)
                    if self.i == 3:
                        outputs[teacher].append(self.head(y, info))
                    else:
                        outputs[teacher].append(move((y, t), "cpu"))
                    del x, c, y, t
        if self.i != 3:
            row["features"] = outputs
            return row
        del old
        teacher = error(row, torch.cat(outputs[True]))
        pred = torch.cat(outputs[False]).detach().requires_grad_(True)
        policy = error(row, pred)
        loss, margin = preference(policy, teacher, self.beta)
        assert torch.isfinite(loss)
        (scale * loss).backward()
        row["stats"] = [loss.item(), margin.item(), *policy.detach().tolist(), *teacher.tolist()]
        row["head_grad"] = pred.grad.detach()
        del loss, pred, teacher, policy, outputs
        return self.back(row)

    def back(self, row):
        torch.cuda.set_device(self.dev)
        info = move(row["common"], self.dev)
        if self.i:
            inputs = row["traces"].pop(self.i)
        if self.i < 3:
            errors = row.pop("up")
        else:
            head_grad = row.pop("head_grad")
        out = []
        for j in (0, 1):
            states = {}
            x, c = self.begin(row, j) if self.i == 0 else move(inputs[j], self.dev)
            y, last = self.compute(x, c, info, False, states=states)
            if self.i == 3:
                y.requires_grad_(True)
                self.head(y, info).backward(head_grad[j : j + 1])
                dx, dc = y.grad.detach(), None
            else:
                dx, dc = move(errors[j], self.dev)
            del x, c, y, last
            for idx in reversed(self.span):
                v = states.pop((idx, 0)).to(self.dev)
                if idx % 5 == 0:
                    hint_grad = dx
                dx = block.backward(self.m.blocks[idx], v, info, dx)
                del v
                if idx % 5 == 0:
                    saved = states.pop((idx, 1)).to(self.dev)
                    dc = block.backward(self.m.vace_blocks[idx // 5], saved, info, dc, hint_grad)
                    del saved, hint_grad
            assert not states and dc is not None
            if self.i:
                out.append(move((dx, dc), "cpu"))
            else:
                c = (
                    self.m.vace_patch_embedding(row["control"].to(self.dev, BF))
                    .flatten(2)
                    .transpose(1, 2)
                    .contiguous()
                )
                self.m.vace_blocks[0].proj_in(c).backward(dc)
                del c
            del dx, dc
        if self.i:
            row["up"] = out
        else:
            assert not row["traces"]
            del row["traces"], row["common"]
            torch.cuda.synchronize(self.dev)
        return row


class Engine:
    def __init__(self, models, beta=BETA):
        self.models = models
        self.stages = [Stage(m, i, beta) for m in models for i in range(4)]
        self.pool = ThreadPoolExecutor(8)

    def infer(self, items, policy=True, progress=None, *, on_denoise=None):
        """Report fractional denoising steps separately from the per-video callback."""
        q = [deque() for i in range(8)]
        for z in items:
            assert z["level"] == 0
            z["use_policy"] = policy
            q[0].append(z)
        if on_denoise is not None and items:
            total_steps = len(items) * (len(TIMES) - 1)
            stages_per_step = len(CUTS) - 1
            completed_stages = 0
            on_denoise(0, total_steps)
        todo = {}
        done = 0
        while done < len(items):
            for k in range(8):
                if k in todo.values() or not q[k]:
                    continue
                if k % 4 < 3 and len(q[k + 1]) >= 1:
                    continue
                todo[self.pool.submit(self.stages[k].infer, q[k].popleft())] = k
            assert todo
            for f in wait(todo, return_when=FIRST_COMPLETED)[0]:
                k = todo.pop(f)
                row = f.result()
                if on_denoise is not None:
                    completed_stages += 1
                    on_denoise(completed_stages / stages_per_step, total_steps)
                if k % 4 != 3:
                    q[k + 1].append(row)
                elif row["level"] == 4:
                    done += 1
                    if progress:
                        progress(row, done)
                elif row["level"] == 2:
                    q[4].append(row)
                else:
                    q[k - 3].appendleft(row)
        assert not todo and not any(q)

    def train(self, items, progress=None, scale=None):
        q = [deque() for _ in range(8)]
        up = [deque() for _ in range(8)]
        for row in items:
            assert row["level"] == 4
            row["traces"] = {}
            q[row["expert"] * 4].append(row)
        live = [0] * 8
        todo = {}
        count = 0
        while count < len(items):
            busy = {z[0] for z in todo.values()}
            for k in range(8):
                if k in busy:
                    continue
                if up[k]:
                    f = self.pool.submit(self.stages[k].back, up[k].popleft())
                    todo[f] = (k, True)
                elif q[k] and (k % 4 == 3 or not q[k + 1]) and live[k] < min(SLACK, 4 - k % 4):
                    f = self.pool.submit(
                        self.stages[k].train,
                        q[k].popleft(),
                        1 / len(items) if scale is None else scale,
                    )
                    live[k] += 1
                    todo[f] = (k, False)
            assert todo
            for f in wait(todo, return_when=FIRST_COMPLETED)[0]:
                k, rev = todo.pop(f)
                row = f.result()
                if rev or k % 4 == 3:
                    live[k] -= 1
                    if k % 4 > 0:
                        up[k - 1].append(row)
                    else:
                        count += 1
                        if progress:
                            progress(row, count)
                else:
                    q[k + 1].append(row)
        assert not todo and not any(q) and not any(live) and not any(up)

    def close(self):
        self.pool.shutdown()
