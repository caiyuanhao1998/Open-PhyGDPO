"""Cache joint LTX text, video and synchronized audio conditions."""
import gc
import os

import av
import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.distributed as dist

from ltx_core.text_encoders.gemma.embeddings_processor import convert_to_additive_mask
from ltx_core.types import Audio
from ltx_trainer.model_loader import (
    embedding_weight_paths,
    load_embeddings_processor,
    load_text_encoder,
    load_video_vae_encoder,
)
from ltx_trainer.preprocessing.encode import (
    _encode_audio,
    _encode_video,
    _load_audio_encoder,
)
from ltx_trainer.validation.runner import ValidationRunner

from settings import AUDIO_VAE, REVISION, TEXT, TRANSFORMER, VIDEO_VAE
from portable_training import fingerprint
from sports_data import FRAMES, HEIGHT, SOURCE_FPS, WIDTH, decode_clip

VIDEO_SHAPE = (128, 11, 15, 26)
AUDIO_SHAPE = (8, 136, 16)


def feature_id(row):
    stat = row["source"].stat()
    return fingerprint(
        [
            REVISION,
            "rgb15-av-v1",
            row["vid"],
            row["prompt"],
            stat.st_size,
            stat.st_mtime_ns,
        ]
    )


def feature_path(cache, row, kind):
    return cache / kind / (row["vid"] + ".safetensors")


def cached(path, row, kind):
    try:
        with safe_open(path, framework="pt") as file:
            dimensions = {
                key: tuple(file.get_slice(key).get_shape()) for key in file.keys()
            }
            if kind == "text":
                valid = dimensions == {
                    "context": (1024, 4096),
                    "audio_context": (1024, 2048),
                    "mask": (1024,),
                }
            else:
                valid = dimensions in (
                    {"video": VIDEO_SHAPE},
                    {"video": VIDEO_SHAPE, "audio": AUDIO_SHAPE},
                )
            return valid and file.metadata() == {"input": feature_id(row)}
    except (OSError, ValueError, RuntimeError):
        return False


def write(path, row, tensors):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        data = {
            k: tensor.detach().cpu().contiguous().clone()
            for k, tensor in tensors.items()
        }
        if not all(tensor.isfinite().all() for tensor in data.values()):
            raise FloatingPointError(f"Invalid LTX features for {row['vid']}")
        save_file(data, str(temp), metadata={"input": feature_id(row)})
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def text_encoder(base, device):
    text_path = str(base / TEXT)
    encoder = load_text_encoder(
        text_path, device=device, dtype=torch.bfloat16, load_in_8bit=True
    ).eval()
    processor = (
        load_embeddings_processor(
            embedding_weight_paths(base / TRANSFORMER, text_path),
            text_path,
            device="cpu",
            dtype=torch.bfloat16,
        )
        .eval()
        .to(device)
    )

    def encode(prompt):
        hidden, mask = encoder.encode([prompt])[0]
        v, a = processor.feature_extractor(hidden, mask, "left")
        video, audio, mask = processor.create_embeddings(
            v, a, convert_to_additive_mask(mask, v.dtype)
        )
        return {"context": video[0], "audio_context": audio[0], "mask": mask[0]}

    return encode


def aligned_wave(path, frame_count, rate):
    """Align to the video start and match the temporal sampling of short positives."""
    ratio = (frame_count - 1) / (FRAMES - 1)
    frames_out = round(FRAMES / SOURCE_FPS * rate)
    frames_in = round((frames_out - 1) * ratio) + 2
    pcm = np.zeros((2, frames_in), np.float32)
    with av.open(str(path)) as media:
        if not media.streams.audio:
            return None
        video = media.streams.video[0]
        start = float((video.start_time or 0) * video.time_base)
        stream = media.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
        written = 0

        def append(frame):
            nonlocal written
            index = (
                round((float(frame.pts * frame.time_base) - start) * rate)
                if frame.pts is not None
                else written
            )
            samples = frame.to_ndarray()
            first, end = max(index, 0), min(index + samples.shape[-1], frames_in)
            if end > first:
                pcm[:, first:end] = samples[:, first - index : end - index]
            written = max(written, index + samples.shape[-1])

        for frame in media.decode(stream):
            for converted in resampler.resample(frame):
                append(converted)
            if written >= frames_in:
                break
        for converted in resampler.resample(None):
            append(converted)
    if ratio == 1:
        clip = pcm[:, :frames_out]
    else:
        times = np.arange(frames_out, dtype=np.float64) * ratio
        clip = np.stack(
            [np.interp(times, np.arange(frames_in), channel) for channel in pcm]
        ).astype(np.float32)
    if not np.isfinite(clip).all():
        raise ValueError(f"Invalid audio in {path}")
    return torch.from_numpy(np.ascontiguousarray(clip)) if np.any(clip) else None


@torch.no_grad()
def prepare(base, cache, rows, rank, world, device):
    # Gemma's BF16-to-INT8 load temporarily needs a full text encoder in host memory.
    # Encode once on rank 0, synchronizing between batches instead of loading one copy per rank.
    encode = None
    for begin in range(0, len(rows), 64):
        if rank == 0:
            for row in rows[begin : begin + 64]:
                path = feature_path(cache, row, "text")
                if not cached(path, row, "text"):
                    if encode is None:
                        encode = text_encoder(base, device)
                    write(path, row, encode(row["prompt"]))
        dist.barrier()
    del encode
    gc.collect()
    torch.cuda.empty_cache()
    rows = rows[rank::world]
    pending = [
        row
        for row in rows
        if not cached(feature_path(cache, row, "media"), row, "media")
    ]
    if pending:
        vae = load_video_vae_encoder(
            base / VIDEO_VAE, device=device, dtype=torch.bfloat16
        ).eval()
        audio_encoder, processor = _load_audio_encoder(str(base / AUDIO_VAE), device)
        for row in pending:
            pixels, count = decode_clip(row["source"])
            video = torch.from_numpy(pixels).permute(3, 0, 1, 2).contiguous()
            video = video.to(device, dtype=torch.float32).div_(127.5).sub_(1)
            latent = _encode_video(vae, video, use_tiling=True)["latents"][0]
            del video, pixels
            if tuple(latent.shape) != VIDEO_SHAPE:
                raise ValueError(f"Unexpected video latent shape: {latent.shape}")
            result = {"video": latent}
            waveform = aligned_wave(row["source"], count, audio_encoder.sample_rate)
            if waveform is not None:
                audio = Audio(
                    waveform=waveform, sampling_rate=audio_encoder.sample_rate
                )
                target = _encode_audio(audio_encoder, processor, audio)[
                    "latents"
                ].bfloat16()
                if tuple(target.shape) != AUDIO_SHAPE:
                    raise ValueError(f"Unexpected audio latent shape: {target.shape}")
                result["audio"] = target
            write(feature_path(cache, row, "media"), row, result)
        del vae, audio_encoder, processor
        torch.cuda.empty_cache()


def load_features(cache, row, device):
    media = load_file(feature_path(cache, row, "media"), device=str(device))
    text = load_file(feature_path(cache, row, "text"), device=str(device))
    video = media["video"].unsqueeze(0)
    audio = media.get("audio")
    return video, audio.unsqueeze(0) if audio is not None else None, text


def has_audio(cache, row):
    with safe_open(feature_path(cache, row, "media"), framework="pt") as file:
        return "audio" in file.keys()


@torch.no_grad()
def encode_image(base, path, device):
    with Image.open(path) as file:
        image = np.asarray(ImageOps.exif_transpose(file).convert("RGB")).copy()
    rgb = torch.from_numpy(image).permute(2, 0, 1).float().div_(255)
    vae = load_video_vae_encoder(
        base / VIDEO_VAE, device=device, dtype=torch.bfloat16
    ).eval()
    return ValidationRunner._encode_image(rgb, HEIGHT, WIDTH, vae, device).to(device)
