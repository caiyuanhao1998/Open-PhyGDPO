"""Shared layout and pinned manifests. All paths are relative to the studio or explicit CLI roots."""
import csv
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parents[1]
DATA = Path(os.environ.get("PHYGDPO_DATA_DIR", STUDIO / "data")) / "omnivcus"
MODEL = "CaiYuanhao/OmniVCus"
REVISION = "4e04c7018b0b9f6c3f33866f1f36575773a5ad04"
# The upstream OmniVCus configuration identifies the original VACE model by this name.
PAI = "PAI/Wan2.2-VACE-Fun-A14B"
MODEL_NAME = "Wan2.2-OmniVCus-Fast-14B"
MODEL_DIR = STUDIO / "models" / MODEL_NAME
CHECKPOINT = STUDIO / "models/pretrained" / f"{MODEL_NAME}_PhyGDPO" / "step-0016"
TRAIN = ("CaiYuanhao/OmniVCus-Train", "331d887707b5eedffe77d31994aed91ec656cbbc")
VIDGEN = ("Fudan-FUXI/VIDGEN-1M", "9158f218b6b81694a7809b6ee74e30003d58a70e")
TEST = ("CaiYuanhao/OmniVCus-Test", "93304aa5e801df1f6a1f57ed5821bdbe07314bde")
TRAIN_CSV = "c92aea57aa5dfcaf0be16716588fc352986d616040f3304ae080308749ef5b44"
OUTPUT = STUDIO / "models/train" / MODEL_NAME / "phygdpo"
RESULTS = STUDIO / "outputs/omnivcus"
COMMON = "Wan2.1-OmniVCus-Fast-14B"
EXPERT = MODEL_NAME + "-"
ARMS = ("high", "low")
FRAMES = 17
FIRST_SEED = 2026122600


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(".writing")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    tmp.replace(path)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def file_args(parser):
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--vace-dir", type=Path, default=MODEL_DIR / "vace")
    parser.add_argument("--test-dir", type=Path, default=DATA / "test")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA / "train",
        help="OmniVCus-5000 directory with train.csv and T2V_data/",
    )


def run_args(parser):
    file_args(parser)
    parser.add_argument("--cache-dir", type=Path, default=DATA / "features")
    parser.add_argument("--check-only", action="store_true", help="Verify inputs on CPU and exit.")
    parser.add_argument(
        "--dino-dir", type=Path, help="Optional local facebook/dinov2-small snapshot"
    )
    parser.add_argument(
        "--face-dir", type=Path, help="Optional directory with detector.onnx and sface.onnx"
    )


def case_args(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--cases", nargs="+", metavar="ID", help="Review numbers, e.g. 006 032 (default 006)"
    )
    group.add_argument("--panel", action="store_true", help="Fixed 30 depth and 20 mask cases")
    group.add_argument(
        "--all", action="store_true", help="All 176 single-subject depth and mask cases"
    )


def cases(numbers=None, panel=False, all=False):
    rows = csv_rows(HERE / "test_cases.csv")
    if all or panel:
        return rows if all else rows[:50]
    by_case = {r["case"]: r for r in rows}
    wanted = [s.zfill(3) for s in (numbers or ["006"])]
    if len(set(wanted)) != len(wanted) or any(x not in by_case for x in wanted):
        raise ValueError("Choose distinct single-subject cases from 001 to 176.")
    return [by_case[s] for s in wanted]


def check_model(model_dir, verify=False):
    for name, meta in read(HERE / "model_files.json").items():
        path = model_dir / name
        if not path.is_file() or path.stat().st_size != meta["size"]:
            raise FileNotFoundError(f"Missing or incomplete {path}. Run download.py model.")
        if verify and sha(path) != meta["sha256"]:
            raise ValueError(f"Unexpected model file {path}. Expected {MODEL} at {REVISION}.")
    for arm in ARMS:
        cfg = read(model_dir / (EXPERT + arm) / "omnivcus_fast_config.json")
        if not (
            cfg["expert"] == arm
            and cfg["adapter_model"] == MODEL
            and cfg["base_model"] == PAI
            and cfg["adapter_tensors"] == 236
            and cfg["inference"]["steps"] == 4
            and cfg["inference"]["boundary_ratio"] == 0.875
            and cfg["lightning_file"]
            == f"Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V1.1/{arm}_noise_model.safetensors"
        ):
            raise ValueError(f"Expected the published four-step {arm} OmniVCus expert")
