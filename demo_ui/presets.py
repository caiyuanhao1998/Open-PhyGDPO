"""Scene metadata shared with the published sports evaluation."""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "DiffSynth-Studio/examples/wanvideo/fast_i2v_training"))
from phygdpo_bench import CASES, frame_path, matches_frame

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
    case_id: str | None = None

    @cached_property
    def image(self):
        return frame_path(self.case_id) if self.case_id is not None else None


def image_scenes(labels):
    return {
        key: Scene(label, CASES[key]["prompt"], CASES[key]["seed"], key)
        for key, label in labels.items()
    }


def match_scene(scenes, prompt, image):
    for key, scene in scenes.items():
        if scene.prompt != prompt:
            continue
        if scene.case_id is None:
            if image is None:
                return key
        elif image is not None and matches_frame(scene.case_id, image):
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
