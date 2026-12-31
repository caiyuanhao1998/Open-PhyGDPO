"""Download Kiwi-Edit, FastWan and PhyGDPO weights or the selected training and test data."""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from assets import (
    ADAPTER,
    BASE,
    BENCHMARKS,
    DATA,
    FASTWAN,
    MODEL_NAME,
    SCENES,
    STUDIO,
    TEST_CASE,
    check_hash,
)
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(STUDIO / "downloads"))
from hub_ranges import byte_range
from phygdpo_weights import download_weights

RECO = ("HiDream-ai/ReCo-Data", "63c6481a4aedae39ec602ce8e17a836cc07b4ca9")


def fetch_member(row, kind, archive, path):
    if not path.is_file():
        payload = byte_range(RECO, archive, int(row[kind + "_offset"]), int(row[kind + "_bytes"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(payload)
        check_hash(tmp, row[kind + "_sha256"])
        tmp.replace(path)
    else:
        check_hash(path, row[kind + "_sha256"])


def training_pair(data_dir, row):
    key = row["id"]
    edit = data_dir / "remove" / "instructions" / f"{key}.json"
    fetch_member(row, "edit", "remove/remove_data_configs.json", edit)
    record = json.loads(edit.read_bytes())
    pair = {"id": key, "prompt": record["instruction_final_refine"].strip()}
    for kind, field in (("src", "src"), ("tar", "target")):
        if Path(record[kind + "_video"]).stem != key:
            raise ValueError(f"Incorrect ReCo pair for {key}")
        archive = f"remove/{kind}_videos/remove_{kind}_video_00.tar"
        pair[field] = f"clips/{kind}/00/{key}.mp4"
        fetch_member(row, kind, archive, data_dir / pair[field])
    return pair


def training_data(data_dir):
    # The pre-shuffle order reproduces all 24 original batches with seed 721.
    with Path(__file__).with_name("reco_train.csv").open(newline="") as f:
        index = list(csv.DictReader(f))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(partial(training_pair, data_dir), index))
    manifest = data_dir / "reco_train.json"
    manifest.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
    print(f"Prepared {len(rows)} pairs in {manifest}")


def test_data(data_dir, cases=None, demo=False):
    examples = {TEST_CASE["id"]: TEST_CASE, **SCENES}
    for key in cases or (SCENES if demo else examples):
        scene = examples[key]
        repo, revision = BENCHMARKS[scene["dataset"]]
        for field in ("source", "reference"):
            if field not in scene:
                continue
            name = scene[field]
            path = data_dir / name
            if not path.is_file():
                hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=data_dir)
            check_hash(path, scene[field + "_sha256"])
            print(f"Verified {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["model", "test", "train", "fastwan"])
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cases", nargs="+", choices=[TEST_CASE["id"], *SCENES])
    selection.add_argument("--demo", action="store_true", help="Only the nine Gradio examples")
    args = parser.parse_args()
    if args.asset != "test" and (args.cases or args.demo):
        parser.error("--cases and --demo are for test media only")
    if args.asset == "model":
        download_weights(f"{MODEL_NAME}/base", args.base)
        download_weights(f"{MODEL_NAME}/FastWan", FASTWAN.parent)
        download_weights(f"{MODEL_NAME}/{ADAPTER.name}", ADAPTER)
    elif args.asset == "fastwan":
        download_weights(f"{MODEL_NAME}/FastWan", FASTWAN.parent)
    elif args.asset == "test":
        test_data(args.data_dir, args.cases, args.demo)
    else:
        training_data(args.data_dir)


if __name__ == "__main__":
    main()
