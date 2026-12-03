"""Scene metadata shared with the published sports evaluation."""
from dataclasses import dataclass
import json
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
EVALUATION = ROOT / "DiffSynth-Studio/examples/wanvideo/fast_i2v_training/evaluation"
RESOLUTIONS = {
    "832 × 480": (832, 480),
    "512 × 288": (512, 288),
    "480 × 832": (480, 832),
    "320 × 192": (320, 192),
}
DEFAULT_SIZE = next(iter(RESOLUTIONS))
IMAGE_FRAMES = (17, 33, 49, 65, 81)


@dataclass(frozen=True)
class Scene:
    label: str
    prompt: str
    seed: int
    image: Path | None = None


def image_scenes(labels):
    plan = json.loads((EVALUATION / "scenes.json").read_text())["scenes"]
    by_id = {row["case_id"]: row for row in plan}
    result = {}
    for key, label in labels.items():
        row = by_id[key]
        result[key] = Scene(label, row["prompt"], row["seed"], EVALUATION / row["image"])
    return result


def match_scene(scenes, prompt, image):
    for key, scene in scenes.items():
        if scene.prompt != prompt:
            continue
        if scene.image is None and image is None:
            return key
        if image is not None and scene.image is not None:
            with Image.open(scene.image) as source:
                if (
                    image.size == source.size
                    and ImageChops.difference(image, source.convert("RGB")).getbbox() is None
                ):
                    return key
    return None


def example_tensor(space, revision, folder, filename):
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            "CaiYuanhao/PhyGDPO-" + space,
            f"templates/{folder}/{filename}",
            revision=revision,
            repo_type="space",
        )
    )
