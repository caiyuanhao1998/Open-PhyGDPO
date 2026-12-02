"""Paths shared by the LTX-2.5 PhyGDPO recipes."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
STUDIO = ROOT.parent / "DiffSynth-Studio"
sys.path.insert(0, str(STUDIO / "examples/wanvideo/fast_i2v_training"))

REVISION = "69ecadd4932572caf956135d41cbcdbd697aa442"
CODE_REVISION = "c3a7efb18256cba2d76cc32f5b47811d7c9ad642"
RELEASE_NAME = "LTX2.5-Fast-TI2V-22B"
RELEASE = ROOT / "models/pretrained" / RELEASE_NAME
MODEL_DIR = RELEASE / "base"
ADAPTER = RELEASE / "step-0022/pytorch_lora_weights.safetensors"
TRANSFORMER = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
TEXT = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "vae/ltx-2.5-video-vae-bf16.safetensors"
AUDIO_VAE = "vae/ltx-2.5-audio-vae-bf16.safetensors"
SEED = 20261121
BATCH = 64
RANK = 32
