"""Pinned inputs for the Kiwi-Edit-5B experiment."""
import hashlib
import importlib.util
import json
import os
import sys
from functools import cache
from pathlib import Path

STUDIO = Path(__file__).resolve().parents[2]
# The adapter records the upstream Kiwi revision, independently of the PhyGDPO release.
REVISION = "2760d8197b6bdb49181bce8cceb2da781568b766"
MODEL_NAME = "Wan2.2-Kiwi-Fast-5B"
MODEL_DIR = STUDIO / "models" / MODEL_NAME
BASE = MODEL_DIR / "base"
ADAPTER = STUDIO / "models/pretrained" / f"{MODEL_NAME}_PhyGDPO" / "step-024.safetensors"
TRAIN_DIR = STUDIO / "models/train/Kiwi-Edit-5B"
FASTWAN_FILE = "FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors"
FASTWAN_SHA256 = "79290493711b022e1c6e655d803715cd8a91a75cdb139856cad46f354e2f681c"
FASTWAN = MODEL_DIR / FASTWAN_FILE
DATA = Path(os.environ.get("PHYGDPO_DATA_DIR", STUDIO / "data")) / "kiwi"
BENCHMARKS = {
    "RefVIE-Bench": ("linyq/RefVIE-Bench", "f67fd8bd88c1ce7597053b10718bf0cc11d01660"),
    "OpenVE-Bench": ("Lewandofski/OpenVE-Bench", "255b2ff91a8c7d45696f37f5aed14bd427b35e34"),
}
SCENES = json.loads(Path(__file__).with_name("scenes.json").read_text(encoding="utf-8"))
DEFAULT_DEMO_CASE = "r1-04"
# The CLI comparison is independent of the nine Gradio presets.
TEST_CASE = json.loads(Path(__file__).with_name("test_case.json").read_text(encoding="utf-8"))

# Kiwi ships its own pipeline, VAE and encoders alongside the weights.
CODE_HASHES = {
    "mllm_encoder": "f6d83e4f8dd9a31a476da90dab7d200b6e586e54332f33afc9cb276b92fd8fd3",
    "wan_video_vae": "060a659bdecf5f1674227a1cb2f9833a57d5d975f3cdc53a7f2fcf3919b780c3",
    "pipeline_kiwi_edit": "ddd1b9b1e90181f579eb01748b18899dcdd50edb838172885416170943517d87",
    "conditional_embedder": "10b6a0bc24d6270d7ba721b751f6c2fe5e6b3947694d88503e45b970d9e84958",
}


def check_hash(path, expected):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the pinned revision.")


@cache
def component(base, name):
    """Import only the verified implementation of each component from the local snapshot."""
    path = base / f"{name}.py"
    check_hash(path, CODE_HASHES[name])
    spec = importlib.util.spec_from_file_location(f"_kiwi_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
