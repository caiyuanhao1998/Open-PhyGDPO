"""The released sports positives and the RGB preprocessing used by the I2V experiments."""
import csv
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np

WIDTH, HEIGHT, FRAMES, SOURCE_FPS = 832, 480, 81, 15


def read_positives(data_dir, manifest=None, limit=None):
    data_dir = Path(data_dir).resolve()
    manifest = (
        Path(manifest).resolve()
        if manifest
        else data_dir / "manifests/fast-14b-positives-only/positives.csv"
    )
    with manifest.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    rows = rows[:limit]
    ids = set()
    for row in rows:
        key = row["vid"]
        source = (data_dir / row["video"]).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if (
            not key
            or Path(key).name != key
            or key in (".", "..")
            or key in ids
            or not row["prompt"].strip()
        ):
            raise ValueError(f"Invalid or duplicate training row: {key}")
        ids.add(key)
        row["source"] = source
    if not rows:
        raise ValueError(f"No positive examples in {manifest}")
    return rows


def decode_clip(path):
    filters = (
        f"fps={SOURCE_FPS},scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:"
        f"flags=bilinear,crop={WIDTH}:{HEIGHT},setsar=1"
    )
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-an",
            "-filter_threads",
            "1",
            "-vf",
            filters,
            "-frames:v",
            str(FRAMES),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    stride = WIDTH * HEIGHT * 3
    if len(result.stdout) % stride or len(result.stdout) < 2 * stride:
        raise ValueError(f"{path}: fewer than two complete RGB frames")
    pixels = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    indices = np.rint(np.linspace(0, len(pixels) - 1, FRAMES)).astype(np.intp)
    return pixels[indices], len(pixels)
