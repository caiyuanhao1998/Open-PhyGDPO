"""Header, model selection and theme shared by the two PhyGDPO Spaces."""
from base64 import b64encode
from html import escape
from pathlib import Path

import gradio as gr

TITLE = "PhyGDPO · ECCV 2026"
PREVIEW_HEIGHT = "clamp(180px, 30vw, 320px)"
PROJECT_RESOURCES = (
    ("github", "GitHub repository", "GitHub", "https://github.com/caiyuanhao1998/Open-PhyGDPO"),
    (
        "meta-ai",
        "Meta AI research report",
        "Meta",
        "https://ai.meta.com/research/publications/phygdpo-physics-aware-groupwise-direct-preference-optimization-for-physically-consistent-text-to-video-generation/",
    ),
    ("zhihu", "知乎解读", "知乎", "https://zhuanlan.zhihu.com/p/2060200098131350370"),
    ("arxiv", "arXiv paper", "arXiv", "https://arxiv.org/abs/2512.24551"),
    ("project", "Project page", "Project", "https://caiyuanhao1998.github.io/project/PhyGDPO/"),
    ("data", "Hugging Face dataset", "🤗 Data", "https://huggingface.co/datasets/CaiYuanhao/PhyGDPO"),
    ("model", "Hugging Face model", "🤗 Model", "https://huggingface.co/CaiYuanhao/PhyGDPO"),
)


TASK_ICONS = {
    "wan22": '<rect x="2" y="5" width="14" height="14" rx="3"/><path d="m16 10 6-3v10l-6-3"/>',
    "kiwi": '<path d="M4 20h4L21 7l-4-4L4 16v4Zm10-14 4 4M4 20h16"/>',
    "omnivcus": (
        '<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="12" cy="10" r="3"/>'
        '<path d="M6 20v-1a5 5 0 0 1 5-4h2a5 5 0 0 1 5 4v1"/>'
    ),
}


def model_label(title, elem_id, key=None):
    props = dict(elem_id=elem_id, elem_classes=["model-label"], min_width=0)
    if key not in TASK_ICONS:
        return gr.Markdown(title, **props)
    return gr.HTML(
        '<p class="task-name" role="heading" aria-level="2"><span>'
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{TASK_ICONS[key]}</svg>{escape(title)}</span></p>',
        padding=False,
        **props,
    )


def resource_badges(online_demo_url):
    directory = Path(__file__).with_name("badges")
    online_demo = ("online-demo", "Online Demo on Hugging Face", "🤗 Demo", online_demo_url)
    links = []
    for name, label, short_label, url in (*PROJECT_RESOURCES, online_demo):
        image = b64encode((directory / f"{name}.svg").read_bytes()).decode("ascii")
        links.append(
            f'<a class="resource-{name}" href="{escape(url)}" aria-label="{label}" title="{label}" '
            f'target="_blank" rel="noopener noreferrer">'
            f'<img class="badge-full" src="data:image/svg+xml;base64,{image}" alt="" height="20">'
            f'<span class="badge-short" aria-hidden="true">{short_label}</span></a>'
        )
    return '<nav aria-label="Project resources">' + "".join(links) + "</nav>"


def header(online_demo_url):
    with gr.Row(elem_id="space-header"):
        gr.Markdown(f"# {TITLE}", elem_id="space-title", min_width=0)
        gr.HTML(resource_badges(online_demo_url), elem_id="project-badges", min_width=0, padding=False)


def theme():
    return gr.themes.Base(
        primary_hue="indigo", neutral_hue="slate", font=("Inter", "system-ui", "sans-serif")
    ).set(
        body_background_fill="#f5f7fc",
        body_background_fill_dark="*neutral_950",
        body_text_color_subdued="*neutral_700",
        body_text_color_subdued_dark="*neutral_300",
        background_fill_primary_dark="*neutral_900",
        background_fill_secondary="*primary_50",
        background_fill_secondary_dark="*neutral_800",
        border_color_primary="#d8e0ef",
        border_color_primary_dark="*neutral_700",
        link_text_color="#3555a1",
        link_text_color_dark="#a5b7ff",
        button_primary_background_fill="#3555a1",
        button_primary_background_fill_hover="#294584",
        button_primary_background_fill_dark="#4761b7",
        button_primary_background_fill_hover_dark="#38529f",
        button_primary_border_color="*button_primary_background_fill",
        button_primary_border_color_dark="*button_primary_background_fill",
        button_primary_text_color="white",
        button_primary_text_color_dark="white",
        block_background_fill="transparent",
        block_background_fill_dark="transparent",
        block_border_width="0px",
        block_padding="0px",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_border_width="0px",
        block_title_background_fill="transparent",
        block_title_background_fill_dark="transparent",
        input_background_fill="*background_fill_primary",
        input_background_fill_dark="*background_fill_primary",
    )
