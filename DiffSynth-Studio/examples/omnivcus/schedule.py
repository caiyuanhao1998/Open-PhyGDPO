"""One pass, alternating noise experts by task, with fresh seeds for the final padding slots."""
import math
from collections import Counter

from assets import FIRST_SEED

BATCH = 32
SEED = 1226
LR = 6e-7
SAVE_EVERY = 512


def checkpoints(n, batch=BATCH, interval=SAVE_EVERY):
    if batch <= 0 or batch % 2 or interval <= 0 or interval % batch:
        raise ValueError(
            "Use an even batch size and a positive save interval divisible by the batch size"
        )
    steps = math.ceil(n / batch)
    return tuple(range(interval // batch, steps, interval // batch)) + (steps,)


def rate(step, steps, peak=LR):
    if step <= 4:
        return peak * step / 4
    return peak * (0.25 + 0.75 * (1 + math.cos(math.pi * (step - 4) / (steps - 4))) / 2)


def plan(rows, batch=BATCH):
    if batch <= 0 or batch % 2:
        raise ValueError("The two noise experts need an even global batch size")
    n = len(rows)
    if n < batch or n != len({r["id"] for r in rows}):
        raise ValueError("Expected at least one full batch of distinct training clips")
    if any(r["split"] != "train" or r["kind"] not in ("depth", "mask") for r in rows):
        raise ValueError("Only depth and mask training pairs may enter the update plan")
    batches = []
    for j in range(math.ceil(n / batch)):
        part = []
        for offset in range(j * batch, (j + 1) * batch):
            i = offset % n
            part.append(
                dict(
                    index=i,
                    id=rows[i]["id"],
                    kind=rows[i]["kind"],
                    pad=offset >= n,
                    seed=FIRST_SEED + offset,
                )
            )
        # Alternate assignments within each task while preserving the CSV order.
        grouped = [p for kind in ("depth", "mask") for p in part if p["kind"] == kind]
        for idx, p in enumerate(grouped):
            p["expert"] = (idx + j) % 2
        assert Counter(p["expert"] for p in part) == {0: batch // 2, 1: batch // 2}
        batches.append(part)
    return batches
