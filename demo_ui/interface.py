"""Build the PhyGDPO demo with the models installed in this environment."""
import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from secrets import randbits
from uuid import uuid4

import gradio as gr
from PIL import Image, ImageOps

from . import appearance, clip_controls
from .presets import DEFAULT_SIZE, RESOLUTIONS, Scene, match_scene
from .usage_stats import UsageStats
from .warmup import ModelWarmup


@dataclass
class Model:
    key: str
    title: str
    scenes: dict[str, Scene] | dict[str, clip_controls.Clip]
    prepare: Callable
    generate: Callable
    api_name: str
    frames: tuple
    steps: int
    min_steps: int
    max_steps: int
    note: str = ""

    @property
    def has_video(self):
        return isinstance(next(iter(self.scenes.values())), clip_controls.Clip)

    @property
    def has_image(self):
        return not self.has_video and next(iter(self.scenes.values())).case_id is not None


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
    if model.has_video:
        return clip_controls.controls(model)
    key = model.key
    first = next(iter(model.scenes))
    scene = model.scenes[first]
    initial = None
    if model.has_image:
        try:
            initial = read_image(scene.image)
        except RuntimeError as exc:
            # An uncached default should not block local uploads in an offline demo.
            warnings.warn(str(exc), RuntimeWarning)
            first = None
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
                value=initial,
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
        values = [s.prompt]
        if model.has_image:
            try:
                values.append(read_image(s.image))
            except RuntimeError as exc:
                raise gr.Error(str(exc)) from exc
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


def build(
    models,
    output,
    *,
    preset_api=None,
    model_labels=None,
    text_apis=(),
    online_demo_url="https://huggingface.co/spaces/CaiYuanhao/PhyGDPO-Wan",
):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    local_state = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local/state"))
    stats_dir = Path(os.getenv("PHYGDPO_STATS_DIR", local_state / "phygdpo/gradio/stats"))
    stats_dir.mkdir(parents=True, exist_ok=True)
    stats = UsageStats(stats_dir)
    warmups = {m.key: ModelWarmup(m.title.split(" · ")[-1]) for m in (*models, *text_apis)}

    def run(model, text, path, size, frames, steps, progress, *, reference=None, fastwan=False):
        text = (text or "").strip()
        if not text:
            raise gr.Error("Enter a prompt.")
        if fastwan:
            steps = model.steps
        sizes = clip_controls.sizes(model) if model.has_video else RESOLUTIONS
        if (
            size not in sizes
            or isinstance(frames, bool)
            or frames not in model.frames
            or isinstance(steps, bool)
            or steps not in range(model.min_steps, model.max_steps + 1)
        ):
            raise gr.Error("Select a supported resolution, frame count and number of denoising steps.")
        if model.has_video:
            clip_controls.validate(path, reference, model.key == "omnivcus", frames)
        else:
            image = read_image(path) if model.has_image else None
            case = match_scene(model.scenes, text, image)
            seed = model.scenes[case].seed if case is not None else randbits(32)
        progress(0.01, desc="Preparing model and inputs")
        tracker = warmups[model.key]
        weights = tracker.start(partial(model.prepare, tracker)).result()
        target = output / (uuid4().hex + ".mp4")
        w, h = sizes[size]
        start = time.monotonic()
        params = (w, h, int(frames), int(steps), target, progress)
        if model.key == "kiwi":
            model.generate(weights, text, path, reference, *params, fastwan=fastwan)
        elif model.has_video:
            model.generate(weights, text, path, reference, *params)
        else:
            model.generate(weights, text, image, path, case, seed, *params)
        if not target.is_file() or not target.stat().st_size:
            raise gr.Error("The model did not produce a video. See the terminal for details.")
        stats.record(target.stem)
        title = model.title + (" + FastWan" if fastwan else "")
        return (
            str(target),
            f"**{title}** · {w}×{h} · {int(frames)} frames · {int(steps)} steps · {time.monotonic() - start:.1f} s",
        )

    def binding(model):
        default_progress = gr.Progress()
        if model.key == "kiwi":

            def predict(
                instruction,
                source_video,
                reference_image,
                resolution,
                frames,
                steps,
                fastwan=True,
                progress=default_progress,
            ):
                return run(
                    model,
                    instruction,
                    source_video,
                    resolution,
                    frames,
                    steps,
                    progress,
                    reference=reference_image,
                    fastwan=fastwan,
                )

        elif model.key == "omnivcus":

            def predict(
                prompt, control_video, reference_image, resolution, frames, steps, progress=default_progress
            ):
                return run(
                    model,
                    prompt,
                    control_video,
                    resolution,
                    frames,
                    steps,
                    progress,
                    reference=reference_image,
                )

        elif model.has_image:

            def predict(
                prompt,
                starting_frame,
                resolution=DEFAULT_SIZE,
                frames=81,
                steps=model.steps,
                progress=default_progress,
            ):
                return run(model, prompt, starting_frame, resolution, frames, steps, progress)

        else:

            def predict(prompt, resolution, frames, steps, progress=default_progress):
                return run(model, prompt, None, resolution, frames, steps, progress)

        return predict

    with gr.Blocks(title=appearance.TITLE, analytics_enabled=False) as app:
        appearance.header(online_demo_url)
        active = gr.State(models[0].key)
        busy = gr.State(False)
        labels = model_labels or {models[0].key: "Select a model:"}
        buttons = []
        with gr.Row(elem_id="model-switch"):
            for m in models:
                if m.key in labels:
                    appearance.model_label(
                        labels[m.key],
                        elem_id="model-switch-label" if not buttons else "label-" + m.key,
                        key=m.key if model_labels else None,
                    )
                button = gr.Button(
                    m.title,
                    size="sm",
                    min_width=0,
                    elem_id="choose-" + m.key,
                    variant="primary" if not buttons else "secondary",
                )
                buttons.append(button)

        bars, ready, submits, inputs, scene_buttons = [], [], [], [], []
        with gr.Row(elem_id="space-workspace"):
            with gr.Column(min_width=0, elem_classes=["space-pane"], elem_id="input-pane"):
                for m in models:
                    with gr.Column(
                        min_width=0,
                        elem_classes=["model-controls"],
                        elem_id="text-controls" if m.key == "text13" else m.key + "-controls",
                    ):
                        args, cases = controls(m)
                    inputs.append(args)
                    scene_buttons.append(cases)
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
                        scale=0, min_width=0, elem_classes=["output-controls"], elem_id=f"output-{m.key}"
                    ):
                        if m.has_video:
                            inputs[i].extend(clip_controls.settings(m))
                            clip_controls.bind_examples(m, inputs[i], scene_buttons[i], video, summary)
                        elif m.has_image:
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
                                "Generate audio and video" if m.key == "ltx25" else "Generate video",
                                variant="primary",
                                interactive=False,
                                elem_classes=["generate-video"],
                            )
                        )
            for m in models:
                bars.append(
                    gr.HTML(
                        "",
                        elem_id="warmup-" + m.key,
                        elem_classes=["warmup-slot"],
                        min_width=0,
                    )
                )
                ready.append(gr.State(False))

        def switch(key, previous):
            if key == previous:
                return (gr.skip(),) * (3 + len(buttons))
            height = "clamp(190px, 36vw, 340px)" if key.startswith("text") else appearance.PREVIEW_HEIGHT
            return (
                key,
                gr.update(value=None, height=height),
                gr.update(value="", visible=key not in ("ltx25", "text13")),
                *(gr.update(variant="primary" if m.key == key else "secondary") for m in models),
            )

        def unlock(ok, generating, *required):
            return gr.update(interactive=bool(ok and not generating and all(required)))

        def begin():
            return None, "", True, *(gr.update(interactive=False) for _ in buttons)

        def finish():
            return False, *(gr.update(interactive=True) for _ in buttons)

        for i, m in enumerate(models):
            btn, go, args = buttons[i], submits[i], inputs[i]
            btn.click(
                partial(switch, m.key),
                active,
                [active, video, summary, *buttons],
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
            required = [args[0]]
            if m.has_image or m.has_video:
                required.append(args[1])
            if m.key == "omnivcus":
                required.append(args[2])
            gr.on(
                [ready[i].change, busy.change, *(component.change for component in required)],
                unlock,
                [ready[i], busy, *required],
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

        for m in text_apis:
            text_inputs = next(args for item, args in zip(models, inputs) if item.key == "text13")
            gr.on(
                [],
                binding(m),
                text_inputs,
                [video, summary],
                api_name=m.api_name,
                concurrency_id="generation",
                concurrency_limit=1,
            )

        if preset_api:
            model, original_labels = preset_api
            preset_progress = gr.Progress()

            def preset(scene, prompt, progress=preset_progress):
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

    return app


def launch(app, models, output):
    app.queue(default_concurrency_limit=1).launch(
        theme=appearance.theme(),
        css_paths=Path(__file__).with_name("style.css"),
        js=Path(__file__).with_name("fit_viewport.js").read_text(encoding="utf-8"),
        allowed_paths=[str(Path(output).resolve())],
        footer_links=[],
        share=False,
    )
