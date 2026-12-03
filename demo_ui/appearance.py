"""Header, model selection and theme shared by the two PhyGDPO Spaces."""
from base64 import b64encode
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


def usage_summary(stats):
    counts = stats.counts()
    last_30_days, today = (f"{value:,}" for value in counts) if counts is not None else ("—", "—")
    note = (
        "Successful video generations · Pacific Time"
        if counts is not None
        else "Success counts are temporarily unavailable"
    )
    return (
        f'<dl aria-label="Successful video generations" title="{note}">'
        f"<div><dt>Last 30 days</dt><dd>{last_30_days}</dd></div>"
        f"<div><dt>Today</dt><dd>{today}</dd></div></dl>"
    )


def resource_badges():
    directory = Path(__file__).with_name("badges")
    links = []
    for name, label, short_label, url in PROJECT_RESOURCES:
        image = b64encode((directory / f"{name}.svg").read_bytes()).decode("ascii")
        links.append(
            f'<a class="resource-{name}" href="{url}" aria-label="{label}" title="{label}" '
            f'target="_blank" rel="noopener noreferrer">'
            f'<img class="badge-full" src="data:image/svg+xml;base64,{image}" alt="" height="20">'
            f'<span class="badge-short" aria-hidden="true">{short_label}</span></a>'
        )
    return '<nav aria-label="Project resources">' + "".join(links) + "</nav>"


def header(stats):
    with gr.Row(elem_id="space-header"):
        gr.Markdown(f"# {TITLE}", elem_id="space-title", min_width=0)
        usage = gr.HTML(usage_summary(stats), elem_id="usage-panel", padding=False)
        gr.HTML(resource_badges(), elem_id="project-badges", min_width=0, padding=False)
    return usage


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
