"""Unified local PhyGDPO demo for video generation, editing and customization."""
import json
import os
import sys
from functools import partial
from pathlib import Path

import gradio as gr
import torch

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parents[2]
sys.path[:0] = [str(STUDIO.parent), str(STUDIO), str(HERE)]
from recipes import environment, extra_models, image_request, require, worker

from demo_ui.interface import Model, build, launch
from demo_ui.presets import IMAGE_FRAMES, Scene, image_scenes

RECIPE = STUDIO / "examples/wanvideo/fast_i2v_training"
sys.path.insert(0, str(RECIPE.parent))
sys.path.insert(0, str(RECIPE))
from inference import t2v_worker
from model_path import model_directory
from presets import TEMPLATES

RUN_DIR = Path(os.getenv("PHYGDPO_RUN_DIR", STUDIO / "runs/wan-fast")).expanduser().resolve()
OUTPUT = (
    Path(
        os.getenv("PHYGDPO_OUTPUT_DIR", Path(os.getenv("PHYGDPO_RUN_DIR", STUDIO / "runs")) / "gradio/videos")
    )
    .expanduser()
    .resolve()
)
MODEL22 = STUDIO / "models/pretrained/Wan2.2-Fast-TI2V-14B_PhyGDPO"

TEXT_SCENES = {
    "motorcycling": Scene("🏍️ Motorcycling", "A motorcyclist rides along a winding paved road.", 2898027816),
    "weightlifting": Scene(
        "🏋🏻 Weightlifting",
        "A weightlifter successfully completes a snatch with a 25kg barbell, holding it momentarily overhead.",
        0,
    ),
    "horse-riding": Scene(
        "🏇 Horse riding", "A person rides a trotting horse along a dirt trail.", 2427626026
    ),
    "ice-skating": Scene(
        "⛸️ Ice skating", "An ice skater glides around a curve on an outdoor ice rink.", 2292707491
    ),
}
LARGE_SCENES = {
    "gymnastics": Scene(
        "🤸 Gymnastics", "A gymnast drops from the parallel bars and lands safely on the mat below.", 0
    ),
    **{k: v for k, v in TEXT_SCENES.items() if k != "motorcycling"},
}
FAST_SCENES = image_scenes(
    {row["case_id"]: f"{row['icon']} {row['button_label']}" for row in TEMPLATES.values()}
)


def prepare(key, tracker):
    if not torch.cuda.is_available():
        raise RuntimeError("Video generation requires an NVIDIA CUDA GPU.")
    if key == "wan22":
        root = Path(os.getenv("PHYGDPO_WAN22_MODEL_DIR", MODEL22)).expanduser().resolve()
        for arm in ("high", "low"):
            require(root / f"step-0008/{arm}_noise_lora.safetensors", f"Download Wan2.2 to {root}.")
        return root
    if key == "fast21":
        root = model_directory(RUN_DIR)
        if not (root / "fusion.json").is_file() or not any(
            (p / "epoch-0.safetensors").is_file() and (p / "epoch-0.safetensors").stat().st_size > 256
            for p in (root, RUN_DIR / "models/hub" / "Wan2.1-Fast-TI2V-14B_PhyGDPO")
        ):
            raise FileNotFoundError(f"Download the Wan2.1-Fast model and adapter to {root}.")
        return root
    large = key == "text14"
    prefix, size = ("PHYGDPO_T2V_14B", "14B") if large else ("PHYGDPO_T2V", "1.3B")
    root = Path(os.getenv(f"{prefix}_MODEL_DIR", STUDIO / f"models/Wan-AI/Wan2.1-T2V-{size}"))
    adapter_name = "step-0001000.safetensors" if large else "epoch-0.safetensors"
    adapter = Path(
        os.getenv(f"{prefix}_LORA", STUDIO / f"models/pretrained/Wan2.1-T2V-{size}_PhyGDPO" / adapter_name)
    )
    for path in (root / "Wan2.1_VAE.pth", adapter):
        if not path.is_file():
            raise FileNotFoundError(f"Download the required model file: {path}")
    return root


def generate(key, weights, prompt, image, path, case, seed, width, height, frames, steps, target, progress):
    if key == "wan22":
        return image_request(weights, prompt, path, case, seed, width, height, frames, steps, target, progress)
    env = environment()
    env["PHYGDPO_RUN_DIR"] = str(RUN_DIR)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(STUDIO), env.get("PYTHONPATH"))))
    if key == "fast21":
        env["PHYGDPO_MODEL_DIR"] = str(weights)
        args = [
            str(RECIPE / "generate.py"),
            "video",
            "--image",
            str(path),
            "--output",
            str(target),
            "--steps",
            str(steps),
        ]
    else:
        args = t2v_worker("t2v-14b" if key == "text14" else "t2v-1.3b", "phygdpo", 1, steps, target)
        if key == "text13":
            args.append("--cpu-offload")
    args.extend(
        [
            "--prompt",
            prompt,
            "--seed",
            str(seed),
            "--width",
            str(width),
            "--height",
            str(height),
            "--frames",
            str(frames),
        ]
    )
    worker(sys.executable, args, env, progress)


def model(key, name, scenes, api, frames, steps, low, high, note=""):
    return Model(
        key,
        "PhyGDPO · " + name,
        scenes,
        partial(prepare, key),
        partial(generate, key),
        api,
        frames,
        steps,
        low,
        high,
        note,
    )


ALL_FRAMES = tuple(range(9, 82, 4))
FAST21_MODEL = model("fast21", "Wan2.1-Fast-14B", FAST_SCENES, "generate_from_frame", ALL_FRAMES, 4, 1, 30)
MODELS = [
    model(
        "wan22",
        "Wan2.2-Fast-14B",
        image_scenes(json.loads((HERE / "scenes.json").read_text())),
        "generate_wan22",
        IMAGE_FRAMES,
        4,
        4,
        4,
    ),
    FAST21_MODEL,
    model("text13", "Wan2.1-1.3B", TEXT_SCENES, "generate_video", ALL_FRAMES, 50, 2, 50),
    *extra_models(OUTPUT),
]
# Keep the existing T2V-14B API available without an extra model button.
large_text = model("text14", "Wan2.1-T2V-14B", LARGE_SCENES, "generate_video_14b", ALL_FRAMES, 50, 2, 50)
demo = build(
    MODELS,
    OUTPUT,
    model_labels={
        "wan22": "Text and Image to Video Generation",
        "kiwi": "Video Editing",
        "omnivcus": "Video Customization",
    },
    text_apis=[large_text],
    preset_api=(FAST21_MODEL, {label: row["case_id"] for label, row in TEMPLATES.items()}),
)


# Keep the original readiness endpoint available to local API clients.
def prepare_fast_model(model):
    if model != FAST21_MODEL.title or not torch.cuda.is_available():
        return False
    try:
        prepare("fast21", None)
    except FileNotFoundError:
        return False
    return True


with demo:
    legacy_model = gr.Dropdown([m.title for m in MODELS], value=FAST21_MODEL.title, visible=False)
    legacy_ready = gr.Checkbox(visible=False)
    gr.on(
        [],
        prepare_fast_model,
        legacy_model,
        legacy_ready,
        api_name="prepare_fast_model",
        show_progress="hidden",
        queue=False,
    )


if __name__ == "__main__":
    launch(demo, MODELS, OUTPUT)
