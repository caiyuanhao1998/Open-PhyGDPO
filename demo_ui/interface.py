"""Build the PhyGDPO demo with the models installed in this environment."""
from dataclasses import dataclass
from functools import partial
import os
from pathlib import Path
from secrets import randbits
import time
from typing import Callable
from uuid import uuid4

import gradio as gr
from PIL import Image, ImageOps

from . import appearance
from .presets import DEFAULT_SIZE, RESOLUTIONS, Scene, match_scene
from .usage_stats import UsageStats
from .warmup import ModelWarmup


@dataclass
class Model:
    key: str
    title: str
    scenes: dict[str, Scene]
    prepare: Callable
    generate: Callable
    api_name: str
    frames: tuple
    steps: int
    min_steps: int
    max_steps: int
    note: str = ""

    @property
    def has_image(self):
        return next(iter(self.scenes.values())).image is not None


def read_image(path):
    if not path:
        raise gr.Error("Upload a starting frame or choose an example.")
    try:
        with Image.open(path) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise gr.Error("Choose a readable PNG, JPEG or WebP image.") from exc


def selected_buttons(model, active):
    return [gr.update(variant="primary" if key == active else "secondary") for key in model.scenes]


def controls(model):
    key = model.key
    first = next(iter(model.scenes))
    scene = model.scenes[first]
    selected = gr.State(first)
    grid_id = {
        "fast21": "fast-templates",
        "wan22": "wan22-templates",
        "ltx25": "ltx-templates",
        "text13": "scene-presets",
        "text14": "large-text-presets",
    }[key]
    with gr.Row(elem_id=grid_id, elem_classes=["scene-presets"]):
        buttons = [
            gr.Button(
                s.label,
                size="sm",
                min_width=0,
                variant="primary" if name == first else "secondary",
                elem_id=f"{key}-case-{name}",
            )
            for name, s in model.scenes.items()
        ]
    prompt = gr.Textbox(
        value=scene.prompt,
        label="Prompt",
        lines=3,
        max_lines=3,
        elem_id="text-prompt" if key == "text13" else None,
    )
    if model.has_image:
        with gr.Column(min_width=0, elem_classes=["new-frame-input"]):
            with gr.Row(elem_classes=["new-frame-toolbar"]):
                gr.Markdown("Starting frame", elem_classes=["new-frame-heading"], min_width=0)
                upload = gr.UploadButton(
                    "Upload image",
                    file_types=["image"],
                    size="sm",
                    min_width=0,
                    elem_classes=["new-upload-frame"],
                )
            frame = gr.Image(
                value=str(scene.image),
                label="Starting frame",
                show_label=False,
                container=False,
                interactive=True,
                sources=["upload"],
                type="filepath",
                buttons=[],
                format="png",
                placeholder="Drop an image here or click to upload a starting frame.",
                height=164,
                min_width=0,
                elem_classes=["new-frame"],
            )

        def deselect():
            return None, *selected_buttons(model, None)

        def uploaded(path):
            return read_image(path), *deselect()

        gr.on(
            [frame.clear, frame.upload],
            deselect,
            outputs=[selected, *buttons],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        upload.upload(
            uploaded,
            upload,
            [frame, selected, *buttons],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
    else:
        frame = None

    def choose(name, current_prompt, current_scene):
        s = model.scenes[name]
        if current_scene == name and current_prompt == s.prompt:
            return gr.skip()
        values = [s.prompt, str(s.image)] if model.has_image else [s.prompt]
        return *values, name, *selected_buttons(model, name)

    def edited(text, name):
        if not model.has_image:
            name = next((k for k, s in model.scenes.items() if s.prompt == text), None)
        return selected_buttons(
            model, name if name in model.scenes and model.scenes[name].prompt == text else None
        )

    inputs = [prompt, frame] if model.has_image else [prompt]
    # Separate listeners retain the identity of clicks arriving during another
    # selection. A shared queue applies their updates in submission order.
    for name, button in zip(model.scenes, buttons):
        button.click(
            partial(choose, name),
            inputs=[prompt, selected],
            outputs=[*inputs, selected, *buttons],
            concurrency_id=f"select-{key}",
            concurrency_limit=1,
            trigger_mode="multiple",
            show_progress="hidden",
            api_visibility="private",
        )
    prompt.input(
        edited, [prompt, selected], buttons, queue=False, show_progress="hidden", api_visibility="private"
    )
    if not model.has_image:
        with gr.Row(elem_classes=["text-settings"], elem_id="quick-settings" if key == "text13" else None):
            gr.HTML(
                f"<dl><dt>Model</dt><dd>{model.title}</dd></dl>", elem_classes=["text-model"], padding=False
            )
            size = gr.Dropdown(list(RESOLUTIONS), value=DEFAULT_SIZE, label="Resolution", min_width=0)
        with gr.Column(scale=0, min_width=0, elem_classes=["text-advanced"]):
            gr.Markdown("### Advanced settings")
            with gr.Row(elem_classes=["text-sliders"]):
                frames = gr.Slider(9, 81, value=81, step=4, label="Frames", min_width=0)
                steps = gr.Slider(
                    model.min_steps,
                    model.max_steps,
                    value=model.steps,
                    step=1,
                    label="Denoising steps",
                    min_width=0,
                )
        if model.note:
            gr.Markdown(model.note)
        inputs.extend([size, frames, steps])
    return inputs, buttons


def build(models, output, *, preset_api=None):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    local_state = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local/state"))
    stats_dir = Path(os.getenv("PHYGDPO_STATS_DIR", local_state / "phygdpo/gradio/stats"))
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats = UsageStats(stats_dir)
    warmups = {m.key: ModelWarmup(m.title.split(" · ")[-1]) for m in models}

    def run(model, text, path, size, frames, steps, progress):
        text = (text or "").strip()
        if not text:
            raise gr.Error("Enter a prompt.")
        if (
            size not in RESOLUTIONS
            or frames not in model.frames
            or isinstance(steps, bool)
            or steps not in range(model.min_steps, model.max_steps + 1)
        ):
            raise gr.Error("Select a supported resolution, frame count and number of denoising steps.")
        image = read_image(path) if model.has_image else None
        case = match_scene(model.scenes, text, image)
        seed = model.scenes[case].seed if case is not None else randbits(32)
        progress(0.01, desc="Preparing model and inputs")
        tracker = warmups[model.key]
        weights = tracker.start(partial(model.prepare, tracker)).result()
        target = output / (uuid4().hex + ".mp4")
        w, h = RESOLUTIONS[size]
        start = time.monotonic()
        model.generate(
            weights, text, image, path, case, seed, w, h, int(frames), int(steps), target, progress
        )
        if not target.is_file() or not target.stat().st_size:
            raise gr.Error("The model did not produce a video. See the terminal for details.")
        stats.record(target.stem)
        return (
            str(target),
            f"**{model.title}** · {w}×{h} · {int(frames)} frames · {int(steps)} steps · {time.monotonic() - start:.1f} s",
        )

    def binding(model):
        if model.has_image:

            def predict(
                prompt,
                starting_frame,
                resolution=DEFAULT_SIZE,
                frames=81,
                steps=model.steps,
                progress=gr.Progress(),
            ):
                return run(model, prompt, starting_frame, resolution, frames, steps, progress)

        else:

            def predict(prompt, resolution, frames, steps, progress=gr.Progress()):
                return run(model, prompt, None, resolution, frames, steps, progress)

        return predict

    with gr.Blocks(title=appearance.TITLE, analytics_enabled=False) as app:
        usage = appearance.header(stats)
        active = gr.State(models[0].key)
        busy = gr.State(False)
        with gr.Row(elem_id="model-switch"):
            with gr.Row(elem_id="model-switch-start"):
                gr.Markdown("Select a model:", elem_id="model-switch-label", min_width=0)
                buttons = [
                    gr.Button(
                        models[0].title,
                        size="sm",
                        min_width=0,
                        variant="primary",
                        elem_id="choose-" + models[0].key,
                    )
                ]
            for m in models[1:]:
                buttons.append(gr.Button(m.title, size="sm", min_width=0, elem_id="choose-" + m.key))

        panels, outputs, bars, ready, submits, inputs, scene_buttons = [], [], [], [], [], [], []
        with gr.Row(elem_id="space-workspace"):
            with gr.Column(min_width=0, elem_classes=["space-pane"], elem_id="input-pane"):
                for i, m in enumerate(models):
                    with gr.Column(
                        visible=i == 0,
                        min_width=0,
                        elem_classes=["model-controls"],
                        elem_id="text-controls" if m.key == "text13" else m.key + "-controls",
                    ) as panel:
                        args, choices = controls(m)
                    panels.append(panel)
                    inputs.append(args)
                    scene_buttons.append(choices)
            with gr.Column(min_width=0, elem_classes=["space-pane"], elem_id="output-pane"):
                video = gr.Video(
                    label="Video preview",
                    height=appearance.PREVIEW_HEIGHT,
                    format="mp4",
                    interactive=False,
                    elem_id="video-preview",
                )
                summary = gr.Markdown(
                    visible=models[0].key not in ("ltx25", "text13"), elem_id="generation-summary"
                )
                for i, m in enumerate(models):
                    with gr.Column(
                        visible=i == 0, scale=0, min_width=0, elem_classes=["output-controls"]
                    ) as panel:
                        if m.has_image:
                            with gr.Row(elem_classes=["output-fields"]):
                                size = gr.Dropdown(
                                    list(RESOLUTIONS),
                                    value=DEFAULT_SIZE,
                                    label="Resolution",
                                    interactive=True,
                                    filterable=False,
                                    min_width=0,
                                    elem_classes=["resolution-setting"],
                                )
                                frames = gr.Dropdown(
                                    list(m.frames),
                                    value=81,
                                    label="Frames",
                                    interactive=True,
                                    filterable=False,
                                    min_width=0,
                                    elem_classes=["frames-setting"],
                                )
                                steps = gr.Number(
                                    value=m.steps,
                                    minimum=m.min_steps,
                                    maximum=m.max_steps,
                                    step=1,
                                    precision=0,
                                    interactive=m.min_steps != m.max_steps,
                                    label="Denoising steps",
                                    min_width=0,
                                    elem_classes=["steps-setting"],
                                )
                            inputs[i].extend((size, frames, steps))
                            if m.key == "wan22":
                                for example in scene_buttons[i]:
                                    example.click(
                                        lambda: (DEFAULT_SIZE, 81),
                                        outputs=[size, frames],
                                        queue=False,
                                        show_progress="hidden",
                                        api_visibility="private",
                                    )
                        submits.append(
                            gr.Button(
                                "Generate video",
                                variant="primary",
                                interactive=False,
                                elem_classes=["generate-video"],
                            )
                        )
                    outputs.append(panel)
            for i, m in enumerate(models):
                bars.append(
                    gr.HTML(
                        "",
                        visible=i == 0,
                        elem_id="warmup-" + m.key,
                        elem_classes=["warmup-slot"],
                        min_width=0,
                    )
                )
                ready.append(gr.State(False))

        def switch(key, previous):
            if key == previous:
                return (gr.skip(),) * (3 + 4 * len(models))
            visible = [gr.update(visible=m.key == key) for m in models]
            height = "clamp(190px, 36vw, 340px)" if key.startswith("text") else appearance.PREVIEW_HEIGHT
            return (
                key,
                gr.update(value=None, height=height),
                gr.update(value="", visible=key not in ("ltx25", "text13")),
                *(gr.update(variant="primary" if m.key == key else "secondary") for m in models),
                *visible,
                *visible,
                *visible,
            )

        def unlock(ok, frame, generating):
            return gr.update(interactive=bool(ok and frame and not generating))

        def begin():
            return None, "", True, *(gr.update(interactive=False) for _ in buttons)

        def finish():
            return False, *(gr.update(interactive=True) for _ in buttons)

        for i, m in enumerate(models):
            btn, go, args = buttons[i], submits[i], inputs[i]
            btn.click(
                partial(switch, m.key),
                active,
                [active, video, summary, *buttons, *panels, *outputs, *bars],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            trigger = [btn.click, app.load] if i == 0 else [btn.click]
            tracker = warmups[m.key]
            gr.on(
                trigger,
                partial(tracker.watch, partial(m.prepare, tracker)),
                outputs=[bars[i], ready[i]],
                show_progress="hidden",
                concurrency_limit=None,
                api_visibility="private",
            )
            frame_or_prompt = args[1] if m.has_image else args[0]
            gr.on(
                [ready[i].change, frame_or_prompt.change, busy.change],
                unlock,
                [ready[i], frame_or_prompt, busy],
                go,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            cleared = go.click(
                begin,
                outputs=[video, summary, busy, *buttons],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            result = cleared.success(
                binding(m),
                args,
                [video, summary],
                show_progress_on=video,
                api_name=m.api_name,
                concurrency_id="generation",
                concurrency_limit=1,
            )
            for event in (result.success, result.failure):
                event(
                    finish,
                    outputs=[busy, *buttons],
                    queue=False,
                    show_progress="hidden",
                    api_visibility="private",
                )
            result.success(
                partial(appearance.usage_summary, stats),
                outputs=usage,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        if preset_api:
            model, original_labels = preset_api

            def preset(scene, prompt, progress=gr.Progress()):
                if scene not in original_labels:
                    raise gr.Error("Select a scene.")
                return run(
                    model,
                    prompt,
                    str(model.scenes[original_labels[scene]].image),
                    DEFAULT_SIZE,
                    81,
                    model.steps,
                    progress,
                )

            scene_name = gr.Dropdown(list(original_labels), visible=False)
            legacy_prompt = gr.Textbox(visible=False)
            gr.on(
                [],
                preset,
                [scene_name, legacy_prompt],
                [video, summary],
                api_name="generate_fast_video",
                concurrency_id="generation",
                concurrency_limit=1,
            )

        gr.on(
            [app.load, gr.Timer(30).tick],
            partial(appearance.usage_summary, stats),
            outputs=usage,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
    return app


def launch(app, models, output):
    files = {str(s.image) for m in models for s in m.scenes.values() if s.image}
    app.queue(default_concurrency_limit=1).launch(
        theme=appearance.theme(),
        css_paths=Path(__file__).with_name("style.css"),
        allowed_paths=[str(Path(output).resolve()), *sorted(files)],
        footer_links=[],
        share=False,
    )
