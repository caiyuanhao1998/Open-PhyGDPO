"""Decode the LTX-2.5 latents and mux the original-length stereo soundtrack."""
from fractions import Fraction
import json
import os

import av
import numpy as np
from safetensors import safe_open
import torch

from ltx_core.model.audio_vae import decode_audio
from ltx_core.model.video_vae.diffusion_tiling import recommended_decode_tiling_config
from ltx_core.model.video_vae.model_configurator import (
    diffvae_tiling_geometry_from_vae_config,
    estimate_diffusion_decoder_weight_bytes,
)
from ltx_core.model.video_vae.transformer.config import DiffVAEMode
from ltx_trainer.model_loader import (
    load_audio_vae_decoder,
    load_video_vae_decoder,
    load_vocoder,
)

from settings import AUDIO_VAE, VIDEO_VAE
from sports_data import FRAMES, HEIGHT, WIDTH

FPS = 24


class Decoder:
    def __init__(self, base, device, *, width=WIDTH, height=HEIGHT, frames=FRAMES):
        self.width, self.height, self.frames = width, height, frames
        audio = base / AUDIO_VAE
        video = base / VIDEO_VAE
        self.audio_decoder = load_audio_vae_decoder(
            audio, device=device, dtype=torch.float32
        ).eval()
        self.vocoder = load_vocoder(audio, device=device, dtype=torch.float32).eval()
        self.decoder = load_video_vae_decoder(
            video, device=device, dtype=torch.bfloat16
        ).eval()
        with safe_open(video, framework="pt") as file:
            metadata = json.loads(file.metadata()["config"])["vae"]
        self.tile = recommended_decode_tiling_config(
            **diffvae_tiling_geometry_from_vae_config(metadata),
            model_bytes=estimate_diffusion_decoder_weight_bytes(str(video)),
            width=self.width,
            height=self.height,
            num_frames=self.frames,
            mode=DiffVAEMode.CHUNKED_EAGER,
            free_bytes=12 * 2**30,
        )

    @torch.no_grad()
    def save_video(self, latent, audio_latent, generator, path):
        generated = decode_audio(audio_latent.float(), self.audio_decoder, self.vocoder)
        rate = generated.sampling_rate
        pcm = generated.waveform.detach().float().cpu()
        if (
            pcm.ndim != 2
            or pcm.shape[0] != 2
            or not pcm.isfinite().all()
            or pcm.square().mean() <= 0
        ):
            raise ValueError(
                "Vocoder did not generate a finite nonzero stereo waveform"
            )
        target_samples = round(self.frames / FPS * rate)
        original_samples = pcm.shape[-1]
        if abs(original_samples - target_samples) > 0.12 * rate:
            raise ValueError(
                f"Audio/video duration mismatch: {original_samples}, {target_samples}, {rate}"
            )
        # The native causal audio grid rounds clip duration in latent frames.
        # A short final pad/crop aligns the stream endpoint without shifting any events.
        pcm = torch.nn.functional.pad(
            pcm[:, :target_samples], (0, max(0, target_samples - original_samples))
        ).contiguous()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("." + path.stem + "." + str(os.getpid()) + ".partial.mp4")
        idx = 0
        try:
            with av.open(
                str(tmp), mode="w", format="mp4", options={"movflags": "+faststart"}
            ) as mp4:
                stream = mp4.add_stream("libx264", rate=FPS)
                astream = mp4.add_stream("aac", rate=rate)
                astream.layout = "stereo"
                astream.bit_rate = 192000
                astream.time_base = Fraction(1, rate)
                stream.width = self.width
                stream.height = self.height
                stream.pix_fmt = "yuv420p"
                stream.codec_context.thread_count = 2
                stream.options = {"preset": "veryfast", "crf": "18"}
                for chunk in self.decoder.tiled_decode(
                    latent, tiling_config=self.tile, generator=generator
                ):
                    if not torch.isfinite(chunk).all().item():
                        raise FloatingPointError("Non-finite decoded frames")
                    rgb = (
                        chunk[0]
                        .permute(1, 2, 3, 0)
                        .float()
                        .add_(1)
                        .mul_(127.5)
                        .round_()
                        .clamp_(0, 255)
                        .to(torch.uint8)
                        .contiguous()
                        .cpu()
                        .numpy()
                    )
                    for arr in rgb:
                        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                        frame.pts = idx
                        frame.time_base = Fraction(1, FPS)
                        for packet in stream.encode(frame):
                            mp4.mux(packet)
                        idx += 1
                for packet in stream.encode():
                    mp4.mux(packet)
                for offset in range(0, target_samples, 1024):
                    audio_frame = av.AudioFrame.from_ndarray(
                        pcm[:, offset : offset + 1024]
                        .clamp(-1, 1)
                        .contiguous()
                        .numpy(),
                        format="fltp",
                        layout="stereo",
                    )
                    audio_frame.sample_rate = rate
                    audio_frame.time_base = Fraction(1, rate)
                    audio_frame.pts = offset
                    for packet in astream.encode(audio_frame):
                        mp4.mux(packet)
                for packet in astream.encode():
                    mp4.mux(packet)
            with av.open(str(tmp)) as mp4:
                if len(mp4.streams.audio) != 1 or len(mp4.streams.video) != 1:
                    raise ValueError("Missing A/V streams")
                ast = mp4.streams.audio[0]
                if (
                    ast.codec_context.name != "aac"
                    or ast.codec_context.channels != 2
                    or ast.rate != rate
                    or ast.start_time != 0
                ):
                    raise ValueError("Invalid AAC stream format or starting timestamp")
                if abs(float(ast.duration * ast.time_base) - self.frames / FPS) > 1 / FPS:
                    raise ValueError("Muxed audio/video durations diverged")
                rms_sum = 0.0
                count = 0
                for af in mp4.decode(ast):
                    vals = af.to_ndarray().astype("float64")
                    rms_sum += np.square(vals).sum()
                    count += vals.size
                if not count or not np.isfinite(rms_sum) or rms_sum <= 0:
                    raise ValueError("Encoded audio is silent")
            with av.open(str(tmp)) as mp4:
                st = mp4.streams.video[0]
                if (st.width, st.height, st.average_rate) != (
                    self.width,
                    self.height,
                    Fraction(FPS),
                ):
                    raise ValueError(
                        f"Incorrect exported geometry or frame rate in {tmp}"
                    )
                n = sum(1 for _ in mp4.decode(st))
            if idx != self.frames or n != self.frames:
                raise ValueError(
                    f"Expected {self.frames} video frames; encoded {idx}, decoded {n}"
                )
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
