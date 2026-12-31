"""Local assets and process boundaries for the additional demo tasks."""
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from collections import deque
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr
import torch
from examples.kiwi_edit import assets as kiwi
from examples.omnivcus import assets as omni

from demo_ui.clip_controls import Clip
from demo_ui.interface import Model

HERE = Path(__file__).resolve().parent
STUDIO = HERE.parents[2]


def path(name, default):
    return Path(os.environ.get("PHYGDPO_" + name, default)).expanduser().resolve()


def require(path, hint):
    if not path.is_file() or path.stat().st_size < 256:
        raise FileNotFoundError(f"Missing or incomplete {path.name}. {hint}")


def prepare(key, tracker):
    if not torch.cuda.is_available():
        raise RuntimeError("Video generation requires an NVIDIA CUDA GPU.")
    if key == "kiwi":
        root = path("KIWI_MODEL_DIR", kiwi.BASE)
        adapter = path("KIWI_ADAPTER", kiwi.ADAPTER)
        require(root / "pipeline_kiwi_edit.py", "Run python examples/kiwi_edit/download.py model.")
        require(adapter, "Run python examples/kiwi_edit/download.py model or set PHYGDPO_KIWI_ADAPTER.")
        return root, adapter
    if torch.cuda.device_count() != 8:
        raise RuntimeError("OmniVCus needs eight visible BF16 GPUs. Other tasks use one GPU.")
    root = path("OMNIVCUS_MODEL_DIR", omni.MODEL_DIR)
    checkpoint = path("OMNIVCUS_CHECKPOINT", omni.CHECKPOINT)
    omni.check_model(root)
    for file in ("state.json", "high.safetensors", "low.safetensors"):
        require(
            checkpoint / file,
            "Run python examples/omnivcus/download.py model or set PHYGDPO_OMNIVCUS_CHECKPOINT.",
        )
    return root, checkpoint


def worker(python, args, env, progress):
    recent = deque(maxlen=10)
    loaded_shards = 0
    phases = {
        "Encoding": (0.05, "Encoding inputs"),
        "Loading OmniVCus": (0.14, "Loading OmniVCus experts"),
        "Loading trained": (0.6, "Loading trained control weights"),
        "Decoding video": (0.93, "Decoding video"),
    }
    with subprocess.Popen(
        [str(python), "-u", *map(str, args)],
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
            if msg.startswith("PROGRESS "):
                value, desc = json.loads(msg.removeprefix("PROGRESS "))
                progress(value, desc=desc)
                continue
            recent.append(msg)
            print(msg, flush=True)
            step = re.search(r"Denoising · step (\d+) of (\d+)", msg)
            if step:
                progress(0.06 + 0.82 * (int(step[1]) - 1) / int(step[2]), desc=step.group())
            shard = re.search(r"(?:high|low) diffusion_pytorch_model-\d+-of-(\d+)\.safetensors loaded", msg)
            if shard:
                loaded_shards += 1
                total = 2 * int(shard[1])
                progress(
                    0.14 + 0.45 * loaded_shards / total, desc=f"Loading OmniVCus · {loaded_shards}/{total}"
                )
            for prefix, (value, desc) in phases.items():
                if msg.startswith(prefix):
                    progress(value, desc=desc)
                    break
        if proc.wait():
            reason = recent[-1][:300] if recent else "See the terminal for details."
            raise gr.Error(f"Generation failed. {reason}")


def environment(*, multi_gpu=False):
    env = dict(os.environ, PHYGDPO_WORLD_SIZE="1")
    if not multi_gpu:
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    for var in ("LOCAL_RANK", "RANK", "LOCAL_WORLD_SIZE", "WORLD_SIZE"):
        env.pop(var, None)
    return env


def image_request(root, prompt, source, case, seed, width, height, frames, steps, target, progress):
    args = [
        HERE / "image_worker.py",
        "--root",
        root,
        "--image",
        source,
        "--prompt=" + prompt,
        "--seed",
        seed,
        "--width",
        width,
        "--height",
        height,
        "--frames",
        frames,
        "--steps",
        steps,
        "--output",
        target,
    ]
    if case:
        args += ["--case", case]
    worker(sys.executable, args, environment(), progress)


def preview(source, output, *, convert=False):
    # Keep user datasets out of Gradio's allowed paths. Kiwi supplies MPEG-4 Part 2.
    if not source.is_file():
        return None
    folder = output / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (omni.sha(source) + ".mp4")
    if target.is_file() and target.stat().st_size:
        return target
    try:
        with TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp) / target.name
            if convert:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-loglevel",
                        "error",
                        "-i",
                        str(source),
                        "-an",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "2",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(temp),
                    ],
                    check=True,
                )
            else:
                shutil.copyfile(source, temp)
            temp.replace(target)
    except (OSError, subprocess.CalledProcessError) as exc:
        warnings.warn(f"Unable to load example {source.name}: {exc}", RuntimeWarning)
        return None
    return target


def edit(
    originals, weights, prompt, source, ref, width, height, frames, steps, target, progress, *, fastwan=True
):
    root, adapter = weights
    # Gradio copies videos into its cache. Match the preview by content, never by
    # uploaded filename or prompt, and use the original pixels for inference.
    source = originals.get(omni.sha(source), source)
    args = [
        STUDIO / "examples/kiwi_edit/inference.py",
        "--adapter-only",
        "--adapter",
        adapter,
        "--base",
        root,
        "--source",
        source,
        "--prompt=" + prompt,
        "--width",
        width,
        "--height",
        height,
        "--frames",
        frames,
        "--steps",
        steps,
        "--seed",
        0,
        "--output",
        target,
    ]
    fast_decode = os.environ.get("PHYGDPO_KIWI_FAST_DECODE", "1") != "0"
    args.append("--fast-decode" if fast_decode else "--no-fast-decode")
    if fastwan:
        lora = path("KIWI_FASTWAN", kiwi.FASTWAN)
        require(lora, "Run python examples/kiwi_edit/download.py fastwan or uncheck FastWan.")
        args += ["--fastwan-lora", lora]
    else:
        args.append("--no-fastwan")
    if ref:
        args += ["--reference", ref]
    worker(sys.executable, args, environment(), progress)


def customize(weights, prompt, source, ref, width, height, frames, steps, target, progress):
    root, checkpoint = weights
    args = [
        HERE / "omni_worker.py",
        "--model-dir",
        root,
        "--checkpoint",
        checkpoint,
        "--control",
        source,
        "--reference",
        ref,
        "--prompt=" + prompt,
        "--seed",
        0,
        "--output",
        target,
    ]
    env = environment(multi_gpu=True)
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    worker(sys.executable, args, env, progress)


def edit_examples(output):
    edits, originals = {}, {}
    for name, scene in kiwi.SCENES.items():
        source = kiwi.DATA / scene["source"]
        video = preview(source, output, convert=True)
        if video is not None:
            originals[omni.sha(video)] = source
        edits[name] = Clip(
            scene["label"],
            scene["prompt"],
            video,
            kiwi.DATA / scene["reference"] if "reference" in scene else None,
            resolution=f"{scene['width']} × {scene['height']}",
            frames=scene["frames"],
            default=name == kiwi.DEFAULT_DEMO_CASE,
        )
    return edits, originals


def extra_models(output):
    edits, originals = edit_examples(output)
    custom = {}
    root = omni.DATA / "test"
    for row in omni.cases(["006", "032"]):
        mode = row["id"].split("-")[0].title()
        text = root / row["text"]
        lines = text.read_text(encoding="utf-8-sig").splitlines() if text.is_file() else []
        prompt = next((s.strip() for s in lines if s.strip()), "")
        custom[row["case"]] = Clip(
            f"{mode} Control",
            prompt,
            preview(root / row["control"], output),
            root / row["ref"],
        )
    return [
        Model(
            "kiwi",
            "PhyGDPO · Kiwi-Edit-5B",
            edits,
            partial(prepare, "kiwi"),
            partial(edit, originals),
            "edit_video",
            (81, 73, 69, 49, 33, 17, 9),
            3,
            1,
            50,
        ),
        Model(
            "omnivcus",
            "PhyGDPO · Wan2.2-OmniVCus-Fast-14B",
            custom,
            partial(prepare, "omnivcus"),
            customize,
            "customize_video",
            (49,),
            4,
            4,
            4,
        ),
    ]
