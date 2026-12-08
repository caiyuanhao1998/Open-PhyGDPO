"""Run PhyGDPO LTX-2.5-Fast locally in the LTX environment."""
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LTX = HERE.parent
sys.path.insert(0, str(LTX))
sys.path.insert(0, str(LTX.parent))
from demo_ui.interface import Model, build, launch
from demo_ui.presets import IMAGE_FRAMES, image_scenes
from settings import RELEASE
from audio_video import generate, transformer

OUTPUT = Path(os.getenv("PHYGDPO_OUTPUT_DIR", LTX / "outputs/gradio/videos"))


def prepare(tracker):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Video generation requires an NVIDIA CUDA GPU.")
    root = Path(os.getenv("PHYGDPO_LTX25_MODEL_DIR", RELEASE)).expanduser().resolve()
    adapter = root / "step-0022/pytorch_lora_weights.safetensors"
    if not adapter.is_file():
        raise FileNotFoundError(f"Download the LTX base model and adapter to {root}.")
    return root / "base", transformer(root / "base", adapter, tracker)


MODEL = Model(
    "ltx25",
    "PhyGDPO · LTX-2.5-Fast-22B",
    image_scenes(json.loads((HERE / "scenes.json").read_text())),
    prepare,
    generate,
    "generate_video",
    IMAGE_FRAMES,
    8,
    1,
    16,
)
demo = build([MODEL], OUTPUT, online_demo_url="https://huggingface.co/spaces/CaiYuanhao/PhyGDPO-LTX")

if __name__ == "__main__":
    launch(demo, [MODEL], OUTPUT)
