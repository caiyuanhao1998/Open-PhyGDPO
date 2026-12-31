"""Generate one uploaded reference/control pair using the trained OmniVCus policy."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

STUDIO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(STUDIO / "examples/omnivcus"))

from assets import check_model, sha
from controls import load_policy
from encode import prepare_inputs
from expert import prepare, require_devices
from inference import decode
from online import rollout
from pipeline import Engine
from review import movie


def report(fraction, message):
    print("PROGRESS " + json.dumps([fraction, message]), flush=True)


def report_denoising(done, total):
    # Each step crosses four GPU stages. Show the active step while it runs.
    current = min(int(done) + 1, total)
    report(0.70 + 0.22 * done / total, f"Denoising · step {current} of {total}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_devices()
    check_model(args.model_dir)
    # The uploaded RGB map supplies the control signal for both depth and mask.
    row = {
        "id": "upload",
        "split": "test",
        "kind": "control",
        "size": [832, 480],
        "frames": 49,
        "seed": args.seed,
        "prompt": args.prompt,
        "ref": str(args.reference),
        "control": str(args.control),
        "checksums": [sha(args.control), sha(args.reference)],
    }
    with TemporaryDirectory(prefix="omnivcus-") as directory:
        cache = Path(directory)
        print("Encoding reference and control video")
        prepare_inputs(args.model_dir, cache, [row])
        print("Loading OmniVCus experts")
        engine = Engine(prepare(args.model_dir))
        try:
            print("Loading trained VACE controls")
            load_policy(args.checkpoint, engine.models)
            item = rollout(cache, row)
            engine.infer([item], policy=True, on_denoise=report_denoising)
            print("Decoding video")
            rgb = cache / "video.npy"
            decode(args.model_dir, [item], {item["key"]: rgb})
            report(0.99, "Saving MP4")
            movie(args.output, np.load(rgb, allow_pickle=False))
            report(1.0, "Video saved")
        finally:
            engine.close()


if __name__ == "__main__":
    main()
