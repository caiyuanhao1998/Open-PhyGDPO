"""The native distilled LTX-2.5 image-to-audio-video sampler."""
from contextlib import nullcontext
from dataclasses import replace

import numpy as np

import torch

from ltx_core.components.noisers import GaussianNoiser
from ltx_core.components.patchifiers import AudioPatchifier, VideoLatentPatchifier
from ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
from ltx_core.model.transformer.model import X0Model
from ltx_core.tools import AudioLatentTools, VideoLatentTools
from ltx_core.types import AudioLatentShape, VideoLatentShape, VideoPixelShape
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.samplers import euler_ancestral_denoising_loop
from ltx_trainer.model_loader import read_video_scale_factors

from settings import VIDEO_VAE
from sports_data import FRAMES, HEIGHT, WIDTH


class Sampler:
    def __init__(self, net, base, device, fps, audio_shape=None, *,
                 width=WIDTH, height=HEIGHT, frames=FRAMES, steps=None):
        self.net = X0Model(net)
        self.device = device
        values = DISTILLED_SIGMA_VALUES
        if steps is not None and steps != len(values) - 1:
            positions = np.linspace(0, len(values) - 1, steps + 1)
            values = np.interp(positions, np.arange(len(values)), values)
        self.sigmas = torch.tensor(values, dtype=torch.float32, device=device)
        video = VideoPixelShape(
            batch=1, height=height, width=width, frames=frames, fps=fps
        )
        factors = read_video_scale_factors(str(base / VIDEO_VAE))
        self.video = VideoLatentTools(
            patchifier=VideoLatentPatchifier(patch_size=1),
            target_shape=VideoLatentShape.from_pixel_shape(
                shape=video, scale_factors=factors
            ),
            fps=fps,
            scale_factors=factors,
            causal_fix=True,
        )
        self.audio = AudioLatentTools(
            AudioPatchifier(patch_size=1),
            AudioLatentShape.from_torch_shape(audio_shape)
            if audio_shape is not None
            else AudioLatentShape.from_video_pixel_shape(video),
        )

    @torch.no_grad()
    def sample(self, image, text, seed, *, denoiser=None, example_noise=None):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        video = self.video.create_initial_state(
            device=self.device, dtype=torch.bfloat16
        )
        video = VideoConditionByLatentIndex(
            latent=image, strength=1.0, latent_idx=0
        ).apply_to(video, self.video)
        audio = self.audio.create_initial_state(
            device=self.device, dtype=torch.bfloat16
        )
        noise = GaussianNoiser(generator)
        with example_noise if example_noise is not None else nullcontext():
            video = noise(
                replace(video, denoise_mask=video.denoise_mask.compact(self.device))
            )
            audio = noise(
                replace(audio, denoise_mask=audio.denoise_mask.compact(self.device))
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = euler_ancestral_denoising_loop(
                self.sigmas,
                video,
                audio,
                self.net,
                denoiser if denoiser is not None else SimpleDenoiser(),
                v_context=text["context"].unsqueeze(0),
                a_context=text["audio_context"].unsqueeze(0),
                noise_seed=seed + 10_000,
                model_dtype=torch.bfloat16,
                eta=1.0,
                s_noise=1.0,
                **({"new_noise_fn": example_noise.like} if example_noise is not None else {}),
            )
        video = self.video.unpatchify(
            self.video.clear_conditioning(result.video)
        ).latent
        audio = self.audio.unpatchify(
            self.audio.clear_conditioning(result.audio)
        ).latent
        if not video.isfinite().all() or not audio.isfinite().all():
            raise FloatingPointError("Nonfinite LTX-2.5 rollout")
        return video, audio, generator
