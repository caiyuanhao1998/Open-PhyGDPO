"""Download OmniVCus Fast and PhyGDPO weights, VACE controls, optional LightX2V LoRAs or media."""
import argparse
import csv
import hashlib
import io
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from assets import (
    CHECKPOINT,
    HERE,
    MODEL,
    REVISION,
    STUDIO,
    TEST,
    TRAIN,
    TRAIN_CSV,
    VIDGEN,
    case_args,
    cases,
    check_model,
    csv_rows,
    file_args,
    read,
    sha,
)

sys.path.insert(0, str(STUDIO / "downloads"))
from hub_ranges import byte_range
from phygdpo_weights import download_weights

# Preserve the published folder name on the Hub independently of the local model directory.
HUB_FOLDER = "Wan-2.2-OmniVCus-Fast-14B"


def fetch(repo, name, root):
    return Path(
        hf_hub_download(
            repo_id=repo[0], revision=repo[1], filename=name, repo_type="dataset", local_dir=root
        )
    )


def video_bytes(idx):
    archive = idx["zip"]
    start = int(idx["header"])
    header = byte_range(VIDGEN, archive, start, 30)
    sig, _, flags, compression, *_, name_len, extra_len = struct.unpack("<4s5H3I2H", header)
    if sig != b"PK\x03\x04" or flags & 1 or compression != 8:
        raise ValueError(f"Unexpected ZIP member for {idx['id']}")
    prefix = name_len + extra_len
    data = byte_range(VIDGEN, archive, start + 30, prefix + int(idx["compressed"]))
    if data[:name_len].decode("ascii") != idx["id"] + ".mp4":
        raise ValueError(f"Wrong target for {idx['id']}")
    return zlib.decompress(data[prefix:], -15)


def selected_csv(source):
    if sha(source) != "722c3baa21e9834e3c5b52fe59a16569d599ca2a584f5136247b99ff4d6c10e6":
        raise ValueError("Expected the pinned part_all_aug.csv")
    table = csv_rows(source)
    pairs = [(table[int(idx["line"]) - 2], idx) for idx in csv_rows(HERE / "train_pairs.csv")]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=table[0].keys())
    writer.writeheader()
    writer.writerows(row for row, idx in pairs)
    data = stream.getvalue().encode()
    if hashlib.sha256(data).hexdigest() != TRAIN_CSV:
        raise ValueError("Unexpected 5,000-pair selection or order")
    return pairs, data


def get_pair(root, pair):
    row, idx = pair
    for key, field in (
        ("control", "vace_video"),
        ("ref", "vace_reference_image"),
        ("target", "video"),
    ):
        path = root / row[field]
        expected = idx[key + "_sha256"]
        if path.is_file() and sha(path) == expected:
            continue
        if key == "target":
            data = video_bytes(idx)
        else:
            archive = "label/" + path.parent.parent.name + ".tar"
            data = byte_range(TRAIN, archive, int(idx[key + "_offset"]), int(idx[key + "_bytes"]))
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Media hash mismatch for {path}")
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(path.suffix + ".partial")
        temp.write_bytes(data)
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["model", "vace", "lightning", "test", "train"])
    file_args(parser)
    case_args(parser)
    args = parser.parse_args()
    if args.asset != "test" and (args.panel or args.all or args.cases):
        parser.error("Case selection is for test media only.")
    if args.asset == "model":
        files = read(HERE / "model_files.json")
        if not all((args.model_dir / name).is_file() for name in files):
            snapshot_download(
                MODEL,
                revision=REVISION,
                local_dir=args.model_dir,
                allow_patterns=list(files),
            )
        check_model(args.model_dir, verify=True)
        download_weights(f"{HUB_FOLDER}/{CHECKPOINT.name}", CHECKPOINT)
    elif args.asset == "lightning":
        # Standalone originals only. The OmniVCus experts already include these LoRAs.
        download_weights(f"{HUB_FOLDER}/LightX2V", args.model_dir / "LightX2V")
    elif args.asset == "vace":
        download_weights(f"{HUB_FOLDER}/vace", args.vace_dir)
        from controls import check_baseline

        check_baseline(args.vace_dir)
    elif args.asset == "test":
        selected = cases(args.cases, args.panel, args.all)
        for r in selected:
            for key in ("control", "ref", "text"):
                f = args.test_dir / r[key]
                expected = r[key + "_sha256"]
                if f.is_file() and sha(f) == expected:
                    continue
                f = fetch(TEST, r[key], args.test_dir)
                if sha(f) != expected:
                    raise ValueError(f"Test media hash mismatch for {f}")
        print("Verified", len(selected), "single-subject cases")
    else:
        root = args.data_dir
        dest = root / "train.csv"
        data = None
        if dest.exists():
            if sha(dest) != TRAIN_CSV:
                raise FileExistsError(f"Use another --data-dir to preserve {dest}")
            pairs = list(zip(csv_rows(dest), csv_rows(HERE / "train_pairs.csv"), strict=True))
        else:
            pairs, data = selected_csv(fetch(TRAIN, "train_csv/part_all_aug.csv", root))
        with ThreadPoolExecutor(6) as pool:
            for n, _ in enumerate(pool.map(lambda p: get_pair(root, p), pairs), 1):
                if n % 50 == 0:
                    print(n, "/", len(pairs), flush=True)
        if data is not None:
            dest.write_bytes(data)
        print("Ready", dest)


if __name__ == "__main__":
    main()
