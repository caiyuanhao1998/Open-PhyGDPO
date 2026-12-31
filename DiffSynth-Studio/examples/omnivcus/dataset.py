"""Rebuild only the pinned single-subject pairs and preserve native training pixels."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from assets import FIRST_SEED, FRAMES, HERE, TRAIN_CSV, cases, csv_rows, digest, sha

cv2.setNumThreads(1)


def training_rows(root):
    src = root / "train.csv"
    if sha(src) != TRAIN_CSV:
        raise ValueError(
            f"Expected the ordered OmniVCus-5000 train.csv in {root}. See download.py train."
        )
    rows = []
    for i, (r, idx) in enumerate(
        zip(csv_rows(src), csv_rows(HERE / "train_pairs.csv"), strict=True)
    ):
        w, h = int(idx["width"]), int(idx["height"])
        if Path(r["video"]).stem != idx["id"] or w % 16 or h % 16:
            raise ValueError(f"Invalid native training row {i+1}")
        rows.append(
            dict(
                id=idx["id"],
                kind=idx["kind"],
                split="train",
                prompt=r["prompt"],
                target=str(root / r["video"]),
                control=str(root / r["vace_video"]),
                ref=str(root / r["vace_reference_image"]),
                size=[w, h],
                frames=FRAMES,
                checksums=[idx[f"{k}_sha256"] for k in ("control", "ref", "target")],
                seed=FIRST_SEED + i,
            )
        )
    test_hashes = {r[k + "_sha256"] for r in cases(all=True) for k in ("control", "ref")}
    if (
        len(rows) != 5000
        or len({r["checksums"][2] for r in rows}) != 5000
        or any(test_hashes.intersection(r["checksums"]) for r in rows)
    ):
        raise ValueError(
            "Unexpected training split, duplicate target or overlap with OmniVCus-Test"
        )
    return rows


def evaluation_rows(root, selected):
    rows = []
    for r in selected:
        text = root / r["text"]
        if sha(text) != r["text_sha256"]:
            raise ValueError(f"Unexpected test prompt file {text}")
        prompt = next(
            s.strip() for s in text.read_text(encoding="utf-8-sig").splitlines() if s.strip()
        )
        rows.append(
            dict(
                id=r["id"],
                kind=r["id"].split("-")[0],
                case=r["case"],
                seed=0,
                split="test",
                prompt=prompt,
                control=str(root / r["control"]),
                ref=str(root / r["ref"]),
                checksums=[r["control_sha256"], r["ref_sha256"]],
                size=[832, 480],
                frames=49,
            )
        )
    return rows


def stamp(r):
    # Reuse only frozen inputs across relocations. No generated video enters this cache.
    return digest({k: v for k, v in r.items() if k not in ("control", "ref", "target")})


def verify_files(rows):
    def check(r):
        for k, h in zip(("control", "ref", "target"), r["checksums"]):
            if sha(r[k]) != h:
                raise ValueError(f"Input hash mismatch for {r[k]}")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(check, rows))


def frames(r, key):
    path = r[key]
    assert sha(path) == r["checksums"][2 if key == "target" else 0]
    c = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    W, H = r["size"]
    out = np.empty((r["frames"], H, W, 3), dtype=np.uint8)
    try:
        for j in range(r["frames"]):
            ok, im = c.read()
            assert ok, path
            h, w = im.shape[:2]
            if r["split"] == "train":
                if (w, h) != (W, H):
                    raise ValueError(f"Expected native {W}x{H} for {path}, got {w}x{h}")
                out[j] = im[:, :, ::-1]
            else:
                # Same center crop and PIL resize as the released Fast test entry point.
                if h / w < H / W:
                    width = int(h / H * W)
                    a = (w - width) // 2
                    im = im[:, a : a + width]
                else:
                    height = int(w / W * H)
                    a = (h - height) // 2
                    im = im[a : a + height]
                out[j] = np.asarray(Image.fromarray(im[:, :, ::-1]).resize((W, H)))
    finally:
        c.release()
    return out


def reference(r):
    assert sha(r["ref"]) == r["checksums"][1]
    with Image.open(r["ref"]) as f:
        im = ImageOps.exif_transpose(f).convert("RGB")
        if r["split"] == "test":
            return im.resize(tuple(r["size"]))
        assert list(im.size) == r["size"]
        return im
