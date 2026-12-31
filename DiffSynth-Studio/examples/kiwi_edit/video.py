"""Frame preparation, frozen conditioning and temporal VAE decoding for Kiwi-Edit."""
import gc
import hashlib
import subprocess

import cv2
import numpy as np
import torch
from assets import component
from PIL import Image, ImageOps


def release_memory():
    gc.collect()
    torch.cuda.empty_cache()


def validate_size(width, height, frames):
    if min(width, height, frames) <= 0 or width % 32 or height % 32 or frames % 4 != 1:
        raise ValueError("Use positive dimensions divisible by 32 and 4n+1 frames")


def read_video(path, width, height, frames, *, crop=False):
    """Use the ReCo resize for training and the benchmark center crop for testing."""
    validate_size(width, height, frames)
    cap = cv2.VideoCapture(str(path))
    images = []
    try:
        for i in range(frames):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {i} of {path}")
            if crop:
                h, w = frame.shape[:2]
                if h / w < height / width:
                    size = int(h / height * width)
                    left = (w - size) // 2
                    frame = frame[:, left : left + size]
                elif (h, w) != (height, width):
                    size = int(w / width * height)
                    top = (h - size) // 2
                    frame = frame[top : top + size]
                image = Image.fromarray(frame[:, :, ::-1].copy()).resize((width, height))
            else:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                image = Image.fromarray(frame[:, :, ::-1])
            images.append(image)
    finally:
        cap.release()
    return images


def load_encoder(base):
    cls = component(base, "mllm_encoder").MLLMEncoder
    encoder = cls.from_pretrained(base / "mllm_encoder", torch_dtype=torch.bfloat16).cuda().eval()
    encoder.load_qwen_model("cuda:0", torch.bfloat16)
    return encoder.requires_grad_(False)


def load_vae(base, *, decode=False, dtype=torch.float32):
    cls = component(base, "wan_video_vae").VAE
    vae = cls.from_pretrained(base / "vae", torch_dtype=dtype).eval().requires_grad_(False)
    # Keep the unused half on CPU. clear_cache() still needs both module trees.
    if decode:
        vae.conv2.cuda()
        vae.decoder.cuda()
    else:
        vae.encoder.cuda()
        vae.conv1.cuda()
    return vae


@torch.no_grad()
def context(encoder, prompt, images, reference=None):
    refs = [reference] if reference is not None else None
    ctx = encoder(prompt, src_video=images, ref_image=refs).bfloat16()
    if not torch.isfinite(ctx).all():
        raise FloatingPointError("Non-finite Kiwi conditioning")
    return ctx


@torch.no_grad()
def encode(vae, images):
    x = torch.from_numpy(np.stack([np.asarray(im) for im in images])).cuda().float() / 127.5 - 1
    z = vae.encode(x.permute(3, 0, 1, 2).unsqueeze(0)).latent_dist.sample().bfloat16()
    if not torch.isfinite(z).all():
        raise FloatingPointError("Non-finite VAE encoding")
    return z


@torch.no_grad()
def conditions(base, images, prompt, reference):
    encoder = load_encoder(base)
    ctx = context(encoder, prompt, images, reference)
    del encoder
    release_memory()
    vae = load_vae(base)
    src = encode(vae, images)
    ref = None
    if reference is not None:
        ref = encode(vae, [ImageOps.pad(reference, images[0].size, color="white")])
    return src, ctx, ref


class TemporalCache(list):
    """Offload large causal features. Kiwi's CausalConv3d restores them on use."""

    def __setitem__(self, index, value):
        if torch.is_tensor(value) and value.nbytes >= 256 << 20:
            value = value.cpu()
        super().__setitem__(index, value)


def decode_chunks(base, vae, z):
    """Match VideoVAE38_.decode while keeping only one decoded chunk on the GPU."""
    unpatchify = component(base, "wan_video_vae").unpatchify
    vae.clear_cache()
    # A 704p FP16 decode fits on a 24 GiB card without CPU transfers.
    min_memory_gib = 16 if z.element_size() == 2 else 32
    if torch.cuda.get_device_properties(z.device).total_memory < min_memory_gib << 30:
        vae._feat_map = TemporalCache(vae._feat_map)
    mean, inv_std = [s.to(z).view(1, vae.z_dim, 1, 1, 1) for s in vae._scale]
    x = vae.conv2(z / inv_std + mean)
    try:
        for i in range(x.shape[2]):
            vae._conv_idx = [0]
            chunk = vae.decoder(
                x[:, :, i : i + 1],
                feat_cache=vae._feat_map,
                feat_idx=vae._conv_idx,
                first_chunk=(i == 0),
            )
            if not torch.isfinite(chunk).all():
                raise FloatingPointError("Non-finite VAE decoding")
            rgb = unpatchify(chunk, 2)[0].permute(1, 2, 3, 0)
            yield ((rgb.float() + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
            del chunk, rgb
    finally:
        vae.clear_cache()


@torch.no_grad()
def write_video(base, vae, latent, path, fps, *, on_frames=None):
    """Stream RGB frames into FFmpeg and log the pre-compression digest for regression tests."""
    n, h, w = latent.shape[2:]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.mp4")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{16*w}x{16*h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "setsar=1",
        "-threads",
        "4",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    digest = hashlib.sha256()
    frames = 0
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            for chunk in decode_chunks(base, vae, latent.to(vae.conv2.weight)):
                buf = np.ascontiguousarray(chunk)
                digest.update(buf)
                process.stdin.write(buf)
                frames += len(chunk)
                if on_frames is not None:
                    on_frames(frames, 4 * n - 3)
        if process.returncode or frames != 4 * n - 3:
            raise RuntimeError(f"Failed to write {path} ({frames} frames)")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"{path}  frames={frames}  rgb_sha256={digest.hexdigest()}", flush=True)
