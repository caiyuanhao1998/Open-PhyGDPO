"""Prepare PhyGDPO-Bench starting frames and Wan2.1 Fast demo inputs."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

DATASET_ID = "CaiYuanhao/PhyGDPO-Bench"
REVISION = "3a01ad2ee54f2a5e6c53065c099475c8d3a2a9ee"
ASSETS = Path(__file__).resolve().parent / "evaluation"
MANIFEST = ASSETS / "scenes.json"
PLAN = json.loads(MANIFEST.read_text(encoding="utf-8"))
CASES = {row["case_id"]: row for row in PLAN["scenes"]}
SPACE = json.loads((ASSETS.parent / "space-presets.json").read_text(encoding="utf-8"))


def demo_case_ids():
    """Use the same Wan2.1 and Wan2.2 scene lists as the local Gradio demo."""
    studio = Path(__file__).resolve().parents[3]
    wan22 = json.loads((studio / "apps/gradio/phygdpo/scenes.json").read_text(encoding="utf-8"))
    return list(dict.fromkeys([*SPACE["scenes"], *wan22]))


def demo_inputs(case_ids=None, verify_only=False):
    """Fetch and verify the released conditioning and noise for the selected Space presets."""
    from settings import ROOT, digest

    scenes = SPACE["scenes"]
    files = {key: scenes[key]["conditioning_sha256"] for key in (scenes if case_ids is None else case_ids)}
    files["seed-0"] = SPACE["noise_sha256"]
    directory = ROOT / "models/space-inputs"
    paths = {}
    for name, expected in files.items():
        filename = f"templates/fast14b/conditioning/{name}.safetensors"
        path = directory / filename
        if not path.is_file() and not verify_only:
            from huggingface_hub import hf_hub_download

            print(f"Downloading Wan2.1 Fast preset file {path.name}", file=sys.stderr, flush=True)
            path = Path(hf_hub_download("CaiYuanhao/PhyGDPO-Wan", filename, repo_type="space",
                                       revision=SPACE["revision"], local_dir=directory))
        if not path.is_file():
            raise FileNotFoundError(f"Missing Space input: {path}")
        if digest(path) != expected:
            raise ValueError(f"SHA-256 mismatch for Space input: {path}")
        paths[name] = path
    return paths


def frame_path(case_id, *, local_files_only=False):
    """Use a local PNG first, otherwise use the pinned Hugging Face snapshot."""
    row = CASES[case_id]
    name = row["image"]
    path = ASSETS / name
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        try:
            path = Path(hf_hub_download(
                DATASET_ID, name, repo_type="dataset", revision=REVISION,
                local_files_only=local_files_only,
            ))
        except OSError as exc:
            raise RuntimeError(
                f"Cannot load {case_id} from {DATASET_ID}. Connect once to cache {name}."
            ) from exc
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["image_sha256"]:
            raise ValueError(f"SHA-256 mismatch for {case_id} at {path}")
    return path


def matches_frame(case_id, image):
    """Recognize presets without downloading anything for a custom upload."""
    from PIL import Image, ImageChops

    try:
        path = frame_path(case_id, local_files_only=True)
    except RuntimeError:
        # An uncached preset cannot be compared. Keep the user's input.
        return False
    with Image.open(path) as source:
        return (
            image.size == source.size
            and ImageChops.difference(image, source.convert("RGB")).getbbox() is None
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--case", action="append", metavar="ID", help="Print a verified path. Repeat for several IDs."
    )
    selection.add_argument("--demo", action="store_true",
                           help="Cache and verify demo frames and Wan2.1 Fast conditioning and noise.")
    selection.add_argument("--all", action="store_true", help="Cache and verify all 64 frames.")
    args = parser.parse_args()
    if args.demo:
        ids = demo_case_ids()
    elif args.all:
        ids = list(CASES)
    else:
        ids = args.case
    unknown = set(ids) - CASES.keys()
    if unknown:
        parser.error(f"Unknown PhyGDPO-Bench cases: {sorted(unknown)}")
    for case_id in ids:
        print(frame_path(case_id))
    if args.demo:
        files = demo_inputs()
        print(f"Verified {len(files)} Wan2.1 Fast preset files.", file=sys.stderr)


if __name__ == "__main__":
    main()
