"""Run the four local Wan models in the DiffSynth-Studio environment."""
from collections import deque
from functools import partial
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import gradio as gr
import torch

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parents[2]
sys.path.insert(0, str(STUDIO.parent))
from demo_ui.interface import Model, build, launch
from demo_ui.presets import IMAGE_FRAMES, Scene, image_scenes

RECIPE = STUDIO / "examples/wanvideo/fast_i2v_training"
sys.path.insert(0, str(RECIPE.parent))
sys.path.insert(0, str(RECIPE))
from inference import t2v_worker
from model_path import model_directory
from presets import TEMPLATES

RUN_DIR = Path(os.getenv("PHYGDPO_RUN_DIR", STUDIO / "runs/wan-fast")).expanduser().resolve()
OUTPUT = Path(
    os.getenv("PHYGDPO_OUTPUT_DIR", Path(os.getenv("PHYGDPO_RUN_DIR", STUDIO / "runs")) / "gradio/videos")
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
        from wan22 import prepare as load_wan22

        root = Path(os.getenv("PHYGDPO_WAN22_MODEL_DIR", MODEL22)).expanduser().resolve()
        if not (root / "step-0008/high_noise_lora.safetensors").is_file():
            raise FileNotFoundError(f"Download the Wan2.2 base and both adapters to {root}.")
        return load_wan22(root, tracker)
    if key == "fast21":
        root = model_directory(RUN_DIR)
        if not (root / "fusion.json").is_file() or not any(
            (p / "epoch-0.safetensors").is_file()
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
        from wan22 import generate as generate_wan22

        return generate_wan22(
            weights, prompt, image, path, case, seed, width, height, frames, steps, target, progress
        )
    env = dict(os.environ, PHYGDPO_WORLD_SIZE="1", PHYGDPO_RUN_DIR=str(RUN_DIR), PYTHONUNBUFFERED="1")
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    for var in ("LOCAL_RANK", "RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE"):
        env.pop(var, None)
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
    recent = deque(maxlen=10)
    with subprocess.Popen(
        [sys.executable, *args],
        cwd=STUDIO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    ) as proc:
        for line in proc.stdout:
            msg = line.strip()
            if not msg:
                continue
            recent.append(msg)
            print(msg, flush=True)
            step = re.search(r"Denoising · step (\d+) of (\d+)", msg)
            if step:
                progress(0.06 + 0.82 * (int(step[1]) - 1) / int(step[2]), desc=step.group())
            elif "Decoding video" in msg:
                progress(0.93, desc="Decoding video")
        if proc.wait():
            raise RuntimeError("Wan generation failed.\n" + "\n".join(recent)[-1200:])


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
MODELS = [
    model("fast21", "Wan2.1-Fast-14B", FAST_SCENES, "generate_from_frame", ALL_FRAMES, 4, 1, 30),
    model(
        "text14",
        "Wan2.1-T2V-14B",
        LARGE_SCENES,
        "generate_video_14b",
        ALL_FRAMES,
        50,
        2,
        50,
        "To reproduce the published gymnastics example, use the eight-H100 command in README Section 2.3. "
        "BF16 rounding can vary across GPU architectures.",
    ),
    model("text13", "Wan2.1-1.3B", TEXT_SCENES, "generate_video", ALL_FRAMES, 50, 2, 50),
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
]
demo = build(
    MODELS, OUTPUT, preset_api=(MODELS[0], {label: row["case_id"] for label, row in TEMPLATES.items()})
)


# Keep the original readiness endpoint available to local API clients.
def prepare_fast_model(model):
    if model != MODELS[0].title or not torch.cuda.is_available():
        return False
    try:
        prepare("fast21", None)
    except FileNotFoundError:
        return False
    return True


with demo:
    legacy_model = gr.Dropdown([m.title for m in MODELS], value=MODELS[0].title, visible=False)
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
