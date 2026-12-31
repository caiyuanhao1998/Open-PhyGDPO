"""Video inputs for editing and reference-guided customization."""
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps


@dataclass(frozen=True)
class Clip:
    label: str
    prompt: str
    video: Path | None
    reference: Path | None
    resolution: str | None = None
    frames: int | None = None
    default: bool = False

    @property
    def available(self):
        return (
            self.video is not None
            and self.video.is_file()
            and (self.reference is None or self.reference.is_file())
            and bool(self.prompt)
        )

    def values(self):
        ref = None
        if self.reference is not None:
            with Image.open(self.reference) as im:
                ref = ImageOps.exif_transpose(im).convert("RGB")
        return self.prompt, str(self.video), ref


def initial_case(examples):
    available = [key for key, scene in examples.items() if scene.available]
    return next((key for key in available if examples[key].default), available[0] if available else None)


def marks(examples, selected):
    return [gr.update(variant="primary" if key == selected else "secondary") for key in examples]


def controls(model):
    edit = model.key == "kiwi"
    examples = model.scenes
    first = initial_case(examples)
    prompt, source, ref = examples[first].values() if first else ("", None, None)
    with gr.Row(elem_id=f"{model.key}-templates", elem_classes=["scene-presets", "clip-presets"]):
        buttons = [
            gr.Button(
                s.label,
                size="sm",
                min_width=0,
                variant="primary" if k == first else "secondary",
                elem_id=f"{model.key}-case-{k}",
            )
            for k, s in examples.items()
        ]
    instruction = gr.Textbox(
        value=prompt,
        label="Editing instruction" if edit else "Prompt",
        placeholder="Describe your edit" if edit else "Describe the subject and motion",
        lines=5 if edit else 3,
        max_lines=5 if edit else 6,
        elem_id=f"{model.key}-prompt",
    )
    with gr.Row(elem_classes=["clip-pair"]):
        with gr.Column(min_width=0, elem_classes=["clip-media"]):
            gr.Markdown("Source video" if edit else "Control video", elem_classes=["clip-heading"])
            video = gr.Video(
                value=source,
                label="Source video" if edit else "Control video",
                show_label=False,
                interactive=True,
                sources=["upload"],
                height=170,
                min_width=0,
                buttons=[],
                elem_id=f"{model.key}-video",
                elem_classes=["clip-preview"],
            )
            upload_video = gr.UploadButton(
                "Upload video",
                file_types=["video"],
                size="sm",
                min_width=0,
                elem_classes=["new-upload-frame"],
                elem_id=f"{model.key}-upload-video",
            )
        with gr.Column(min_width=0, elem_classes=["clip-media"]):
            gr.Markdown(
                "Reference image (optional)" if edit else "Subject reference", elem_classes=["clip-heading"]
            )
            reference = gr.Image(
                value=ref,
                label="Reference image",
                show_label=False,
                interactive=True,
                sources=["upload"],
                type="filepath",
                format="png",
                height=170,
                min_width=0,
                buttons=[],
                elem_id=f"{model.key}-reference",
                elem_classes=["clip-preview"],
            )
            upload_ref = gr.UploadButton(
                "Upload image",
                file_types=["image"],
                size="sm",
                min_width=0,
                elem_classes=["new-upload-frame"],
                elem_id=f"{model.key}-upload-ref",
            )
    inputs = [instruction, video, reference]
    gr.Markdown(
        "Set Frames to the number of frames to edit from the start of the video."
        if edit
        else "Use a depth or mask video with at least 49 frames. Requires 8 GPUs.",
        elem_classes=["clip-help"],
    )

    for upload, component in ((upload_video, video), (upload_ref, reference)):
        upload.upload(
            lambda path: (path, *marks(examples, None)),
            inputs=upload,
            outputs=[component, *buttons],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
    gr.on(
        [video.upload, video.clear, reference.upload, reference.clear],
        lambda: marks(examples, None),
        outputs=buttons,
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )
    return inputs, buttons


def bind_examples(model, fields, buttons, preview, summary):
    edit = model.key == "kiwi"
    # Send the selected key with each text change. Server-side state can already
    # refer to a later click when switching between examples in quick succession.
    selected = gr.Textbox(value=initial_case(model.scenes), visible=False)
    instruction, source, reference = fields[:3]
    inputs = [instruction, source, reference]
    if edit:
        size, frames = fields[3:5]
        inputs.extend([size, frames])

    def choose(name):
        scene = model.scenes[name]
        if not scene.available:
            recipe = "kiwi_edit" if edit else "omnivcus"
            command = f"python examples/{recipe}/download.py test --cases {name}"
            raise gr.Error(f"Download this example with {command} and restart the demo.")
        # Update the source and its native settings in a single event. In particular,
        # an instruction-only edit must also remove the previous reference image.
        values = scene.values()
        if edit:
            values += (scene.resolution, scene.frames)
        return *values, name, *marks(model.scenes, name), None, ""

    def edited(text, name):
        if name in model.scenes and text == model.scenes[name].prompt:
            return gr.skip()
        return marks(model.scenes, None)

    instruction.change(
        edited,
        inputs=[instruction, selected],
        outputs=buttons,
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )

    for name, button in zip(model.scenes, buttons, strict=True):
        button.click(
            partial(choose, name),
            outputs=[*inputs, selected, *buttons, preview, summary],
            concurrency_id=f"select-{model.key}",
            concurrency_limit=1,
            trigger_mode="multiple",
            show_progress="hidden",
            api_visibility="private",
        )


def sizes(model):
    if model.key == "kiwi":
        landscape = [(1280, 704), (832, 480), (512, 288)]
        return {f"{w} × {h}": (w, h) for w, h in landscape + [(h, w) for w, h in landscape]}
    return {"832 × 480": (832, 480)}


def validate(path, reference, requires_reference, frames):
    import cv2

    if not path:
        raise gr.Error("Choose a video or load an example.")
    if requires_reference and not reference:
        raise gr.Error("Upload a subject reference image.")
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened() or not all(video.grab() for _ in range(int(frames))):
            raise gr.Error(f"Choose a readable video with at least {int(frames)} frames.")
    finally:
        video.release()


def settings(model):
    edit = model.key == "kiwi"
    scene = model.scenes.get(initial_case(model.scenes))
    with gr.Row(elem_classes=["output-fields"]):
        size = gr.Dropdown(
            list(sizes(model)),
            value=scene.resolution if edit and scene else next(iter(sizes(model))),
            label="Resolution",
            interactive=edit,
            filterable=False,
            min_width=0,
        )
        frames = gr.Dropdown(
            list(model.frames),
            value=scene.frames if edit and scene else model.frames[0],
            label="Frames",
            interactive=edit,
            filterable=False,
            min_width=0,
        )
        steps = gr.Number(
            value=model.steps,
            minimum=model.min_steps,
            maximum=model.max_steps,
            step=1,
            precision=0,
            interactive=False,
            label="Denoising steps",
            min_width=0,
        )
    inputs = [size, frames, steps]
    if edit:
        fastwan = gr.Checkbox(label="FastWan · 3 steps", value=True, elem_id="kiwi-fastwan")
        previous_steps = gr.State(50)  # Standard Kiwi sampler, only on explicit opt-out.

        def switch_sampling(enabled, current, previous):
            if enabled:
                return gr.update(value=model.steps, interactive=False), current
            return gr.update(value=previous, interactive=True), previous

        fastwan.input(
            switch_sampling,
            inputs=[fastwan, steps, previous_steps],
            outputs=[steps, previous_steps],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        inputs.append(fastwan)
    return inputs
