"""Encode the training clips and exact first-frame conditions for Wan2.2."""
import gc
import os

from diffusers import AutoencoderKLWan
from diffusers.pipelines.wan.pipeline_wan_i2v import prompt_clean
from diffusers.video_processor import VideoProcessor
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from transformers import T5TokenizerFast, UMT5EncoderModel

from model import REVISION
from portable_training import fingerprint
from sports_data import FRAMES, HEIGHT, WIDTH, decode_clip

LATENT_SHAPE = (16, 21, 60, 104)


@torch.no_grad()
def encode_text(base, prompts, device):
    tokenizer = T5TokenizerFast.from_pretrained(
        base / "tokenizer", local_files_only=True
    )
    model = UMT5EncoderModel.from_pretrained(
        base / "text_encoder",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        device_map={"": device},
    ).eval()
    for begin in range(0, len(prompts), 6):
        tokens = tokenizer(
            [prompt_clean(p) for p in prompts[begin : begin + 6]],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        contexts = model(tokens.input_ids, tokens.attention_mask).last_hidden_state
        for context, mask in zip(contexts, tokens.attention_mask):
            # Match WanImageToVideoPipeline's zero-padding after UMT5.
            text = torch.zeros((512, contexts.shape[-1]), dtype=torch.bfloat16)
            n = int(mask.sum())
            text[:n] = context[:n].cpu()
            yield text


def vae_for(base, device):
    return (
        AutoencoderKLWan.from_pretrained(
            base / "vae", local_files_only=True, torch_dtype=torch.bfloat16
        )
        .eval()
        .to(device)
    )


def scale(vae, device):
    mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    return mean, std


@torch.no_grad()
def encode_latent(vae, video):
    mean, std = scale(vae, video.device)
    return (
        (vae.encode(video).latent_dist.mode().float() - mean) * std.reciprocal()
    ).bfloat16()


def first_frame_latent(vae, image):
    condition = torch.zeros(
        (1, 3, FRAMES, HEIGHT, WIDTH), device=image.device, dtype=vae.dtype
    )
    condition[:, :, 0] = image
    return encode_latent(vae, condition)


def with_mask(condition):
    mask = condition.new_zeros((1, 4, *condition.shape[2:]))
    mask[:, :, 0] = 1
    return torch.cat((mask, condition), dim=1)


def pixel_tensor(pixels, device):
    return (
        torch.from_numpy(pixels)
        .permute(3, 0, 1, 2)
        .unsqueeze(0)
        .to(device, dtype=torch.float32)
        .div_(127.5)
        .sub_(1)
        .bfloat16()
        .contiguous()
    )


def input_frame(path, device):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        if image.size != (WIDTH, HEIGHT):
            image = ImageOps.fit(
                image, (WIDTH, HEIGHT), method=Image.Resampling.LANCZOS
            )
        return (
            VideoProcessor(vae_scale_factor=8)
            .preprocess(image, height=HEIGHT, width=WIDTH)
            .to(device=device, dtype=torch.bfloat16)
        )


def feature_id(row):
    stat = row["source"].stat()
    return fingerprint(
        [
            REVISION,
            "i2v-rgb15-v1",
            row["vid"],
            row["prompt"],
            stat.st_size,
            stat.st_mtime_ns,
        ]
    )


def feature_paths(cache, row):
    return cache / "text" / (row["vid"] + ".safetensors"), cache / "pixels" / (
        row["vid"] + ".safetensors"
    )


def valid(path, row, shapes):
    try:
        with safe_open(path, framework="pt") as file:
            return (
                file.metadata() == {"input": feature_id(row)}
                and set(file.keys()) == set(shapes)
                and all(
                    tuple(file.get_slice(key).get_shape()) == shape
                    and file.get_slice(key).get_dtype() == "BF16"
                    for key, shape in shapes.items()
                )
            )
    except (OSError, ValueError, RuntimeError):
        return False


def write(path, row, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        state = {
            k: tensor.detach().cpu().contiguous().clone()
            for k, tensor in values.items()
        }
        if not all(tensor.isfinite().all() for tensor in state.values()):
            raise FloatingPointError(f"Invalid features for {row['vid']}")
        save_file(state, str(temp), metadata={"input": feature_id(row)})
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@torch.no_grad()
def prepare(base, cache, rows, device):
    text_rows = [(r, feature_paths(cache, r)[0]) for r in rows]
    pending = [(r, p) for r, p in text_rows if not valid(p, r, {"text": (512, 4096)})]
    if pending:
        contexts = encode_text(base, [r["prompt"] for r, _ in pending], device)
        for (row, path), text in zip(pending, contexts, strict=True):
            write(path, row, text=text)
        del contexts
        gc.collect()
        torch.cuda.empty_cache()

    pixel_rows = [(r, feature_paths(cache, r)[1]) for r in rows]
    pending = [
        (r, p)
        for r, p in pixel_rows
        if not valid(p, r, {"clean": LATENT_SHAPE, "condition": LATENT_SHAPE})
    ]
    if pending:
        vae = vae_for(base, device)
        for row, path in pending:
            pixels, _ = decode_clip(row["source"])
            video = pixel_tensor(pixels, device)
            clean = encode_latent(vae, video)
            condition = first_frame_latent(vae, video[:, :, 0])
            write(path, row, clean=clean[0], condition=condition[0])
            del video, clean, condition
        del vae
        torch.cuda.empty_cache()


def load_features(cache, row, device):
    text_path, pixel_path = feature_paths(cache, row)
    text = load_file(text_path)["text"].unsqueeze(0).to(device)
    pixels = load_file(pixel_path)
    return (
        with_mask(pixels["condition"].unsqueeze(0).to(device)),
        text,
        pixels["clean"].unsqueeze(0).to(device),
    )
