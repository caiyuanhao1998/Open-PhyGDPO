"""Run one Wan2.2 I2V request and release its CPU and GPU weights."""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))


def progress(fraction, desc):
    print("PROGRESS " + json.dumps([fraction, desc]), flush=True)


class Loader:
    def phase(self, message, percent):
        progress(0.2 * percent / 100, message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from wan22 import generate, prepare

    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    prepared = prepare(args.root, Loader())
    generate(
        prepared,
        args.prompt,
        image,
        str(args.image),
        args.case,
        args.seed,
        args.width,
        args.height,
        args.frames,
        args.steps,
        args.output,
        lambda fraction, desc: progress(0.2 + 0.8 * fraction, desc),
    )


if __name__ == "__main__":
    main()
