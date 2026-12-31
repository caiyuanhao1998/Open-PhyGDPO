"""Build a cache of frozen source, target and instruction features from training pairs."""
import hashlib
import json
from pathlib import Path

import torch

from assets import REVISION
from video import context, encode, load_encoder, load_vae, read_video, validate_size


def read_pairs(data_dir, manifest, limit=None):
    rows = json.loads(manifest.read_text())
    pairs = []
    seen = set()
    for row in rows:
        if row.get("split", "train") != "train":
            continue
        key = row["id"]
        if not isinstance(key, str) or not key or key in seen or Path(key).name != key:
            raise ValueError(f"Invalid or duplicate training ID {key!r}")
        seen.add(key)
        prompt = row["prompt"].strip()
        if not prompt:
            raise ValueError(f"Missing edit instruction for {key}")
        src, target = data_dir / row["src"], data_dir / row["target"]
        for path in (src, target):
            if not path.is_file():
                raise FileNotFoundError(path)
        if src.samefile(target):
            raise ValueError(f"Expected distinct source and positive videos for {key}")
        pairs.append(dict(id=key, prompt=prompt, src=src, target=target))
        if len(pairs) == limit:
            break
    if not pairs:
        raise ValueError(f"No training pairs in {manifest}")
    return pairs


def cache_path(cache, row, shape):
    # A changed clip, edit instruction, size or checkpoint invalidates only that pair.
    key = [REVISION, shape, row["prompt"]]
    for name in ("src", "target"):
        with row[name].open("rb") as f:
            key.append(hashlib.file_digest(f, "sha256").hexdigest())
    digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
    return cache / f"{digest}.pt"


@torch.no_grad()
def prepare(base, rows, cache, shape):
    validate_size(*shape)
    cache.mkdir(parents=True, exist_ok=True)
    features = {row["id"]: cache_path(cache, row, shape) for row in rows}
    todo = [row for row in rows if not features[row["id"]].exists()]
    if not todo:
        return features
    encoder = load_encoder(base)
    vae = load_vae(base)
    for i, row in enumerate(todo, start=1):
        images = read_video(row["src"], *shape)
        ctx = context(encoder, row["prompt"], images)
        src = encode(vae, images)
        tgt = encode(vae, read_video(row["target"], *shape))
        path = features[row["id"]]
        tmp = path.with_suffix(".tmp")
        torch.save(dict(src=src.cpu(), ctx=ctx.cpu(), tgt=tgt.cpu()), tmp)
        tmp.replace(path)
        if i == 1 or i % 10 == 0 or i == len(todo):
            print(f"Encoded {i}/{len(todo)} training pairs", flush=True)
    return features
