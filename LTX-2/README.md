&nbsp;

<div align="center">

<p align="center"> <img src="../PhyAugPipe/img/logo.png" alt="PhyGDPO" width="250px"> </p>

[![Meta AI](../demo_ui/badges/meta-ai.svg)](https://ai.meta.com/research/publications/phygdpo-physics-aware-groupwise-direct-preference-optimization-for-physically-consistent-text-to-video-generation/)
[![Zhihu](../demo_ui/badges/zhihu.svg)](https://zhuanlan.zhihu.com/p/2060200098131350370)
[![arXiv](https://img.shields.io/badge/paper-arxiv-179bd3)](https://arxiv.org/abs/2512.24551)
[![project](https://img.shields.io/badge/project-page-green)](https://caiyuanhao1998.github.io/project/PhyGDPO/)
[![Hugging Face](https://img.shields.io/badge/🤗%20HF-Train_Data-yellow)](https://huggingface.co/datasets/CaiYuanhao/PhyGDPO)
[![Hugging Face](https://img.shields.io/badge/🤗%20HF-Test_Data-yellow)](https://huggingface.co/datasets/CaiYuanhao/PhyGDPO-Bench)
[![Hugging Face](https://img.shields.io/badge/🤗%20HF-Model-yellow)](https://huggingface.co/CaiYuanhao/PhyGDPO)
[![Hugging Face](https://img.shields.io/badge/🤗%20Online-Demo-yellow)](https://huggingface.co/spaces/CaiYuanhao/PhyGDPO-Wan)

<h3>PhyGDPO: Physics-Aware Groupwise Direct Preference <br> Optimization for Physically Consistent Text-to-Video Generation</h3>

<p style="font-size: 8px;">
  Applied to the post-training of
  <img src="https://cdn.simpleicons.org/meta/0866FF" height="12" style="vertical-align:middle;">
  <strong>Muse Video</strong> and
  <img src="https://commons.wikimedia.org/wiki/Special:Redirect/file/DeepMind_new_logo.svg" height="12" style="vertical-align:middle;">
  <strong>Gemini Omni Flash</strong>
</p>

</div>

&nbsp;

### Introduction

This directory applies PhyGDPO to **LTX-2.5-Fast-22B** for joint audio-video generation. Given a starting frame and a text prompt, the model generates a video and its stereo soundtrack. We provide supervised fine-tuning and unscored online PhyGDPO recipes using PEFT LoRA and PyTorch FSDP. Our implementation builds on the [Lightricks LTX-2 codebase](https://github.com/Lightricks/LTX-2/tree/c3a7efb18256cba2d76cc32f5b47811d7c9ad642).

<p align="center">
  <img src="../DiffSynth-Studio/img/method_pipeline.png" alt="Overview of the PhyGDPO post-training framework" width="900">
</p>

<p align="center"><strong>Figure 2:</strong> Overview of our Physics-Aware Groupwise Direct Preference Optimization framework</p>

&nbsp;
&nbsp;

## 1. Environment Installation

Run these commands from `LTX-2/` on a CUDA 12.8 environment.

```sh
conda create -n phygdpo-ltx python=3.11 -y
conda activate phygdpo-ltx
python -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
bash install_extra_packages.sh
```

## 2. Testing

### 2.1. Download Models

```sh
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/CaiYuanhao/PhyGDPO models/pretrained
git -C models/pretrained lfs pull --include="LTX2.5-Fast-TI2V-22B/**"
```

```text
|--models
  |--pretrained
    |--LTX2.5-Fast-TI2V-22B
      |--base
        |--diffusion_models
        |--text_encoders
        |--vae
      |--step-0022
        |--pytorch_lora_weights.safetensors
```

The LTX-2.5 weights are distributed under the LTX‑2.x Community License Agreement. [Model files and license](https://huggingface.co/CaiYuanhao/PhyGDPO/tree/main/LTX2.5-Fast-TI2V-22B)

### 2.2. Gradio Demo

From `LTX-2/`, launch the demo in the `phygdpo-ltx` environment and open `http://127.0.0.1:7860`. [Online demo](https://huggingface.co/spaces/CaiYuanhao/PhyGDPO-LTX)

```sh
python gradio_demo/app.py
```

Choose Soccer-3, Boxing-1, Motorcycling-2 or Gymnastics-4, or upload a starting frame and enter your own prompt. The demo generates video and stereo audio together on one GPU. The default is 832 × 480, 81 frames at 24 fps and eight denoising steps. On first use, each example downloads its cached inputs from Hugging Face.

<p align="center">
  <img src="img/gradio_demo.png" alt="LTX-2.5-Fast-22B Soccer-3 example with its starting frame and generated video in the local LTX demo" width="900">
</p>

### 2.3. Inference

Generate the baseline and Step 22 using the same image, prompt, and seed. Both MP4 files include stereo audio. The default is 832 × 480 at 24 fps, with 81 frames and eight denoising steps.

Fetch the Soccer-3 starting frame from [PhyGDPO-Bench](https://huggingface.co/datasets/CaiYuanhao/PhyGDPO-Bench). The helper verifies the image and prints its path in the Hugging Face cache.

```sh
frame=$(python ../DiffSynth-Studio/examples/wanvideo/fast_i2v_training/phygdpo_bench.py --case soccer-p3)
torchrun --standalone --nproc_per_node=8 inference.py \
  --image "$frame" \
  --prompt "On a grass practice pitch, a player steps into a penalty kick. The goalkeeper pushes off, dives across the goal, and blocks the ball." \
  --seed 0 --adapter models/pretrained/LTX2.5-Fast-TI2V-22B/step-0022/pytorch_lora_weights.safetensors \
  --baseline-output outputs/soccer_ltx25_base.mp4 --output outputs/soccer_ltx25_step22.mp4
```

<p align="center">
<table>
  <tr><th colspan="2">Soccer · Scene 3</th></tr>
  <tr>
    <td><img src="img/ltx25_soccer_3.gif" width="468" height="270" alt="Soccer Scene 3 with the LTX-2.5 base model"></td>
    <td><img src="img/ltx25_soccer_3_step22.gif" width="468" height="270" alt="Soccer Scene 3 after LTX-2.5 audio-video fine-tuning"></td>
  </tr>
  <tr><th>LTX2.5-Fast-TI2V-22B</th><th>LTX2.5-Fast-TI2V-22B · Step 22</th></tr>
</table>
</p>

[Watch the comparison with stereo audio on the project page.](https://caiyuanhao1998.github.io/project/PhyGDPO/#i2v-audio-video)

## 3. Training

### 3.1. Prepare Data

Use the same real sports clips and captions as the Wan recipe. Preserve the original audio tracks.

```sh
python ../DiffSynth-Studio/downloads/download_training_data.py fast-14b --positives-only
```

### 3.2. Train Model

Run SFT or online PhyGDPO with eight GPUs on a single node.

```sh
bash train_fast_22B.sh sft
bash train_fast_22B.sh dpo
```

Online PhyGDPO starts from the released Step 22 adapter by default. The current policy generates audio-video negatives using the first frame and caption of each positive. The frozen Step 22 adapter is the reference, with α = γ = 1. Clips with audio supervise both modalities, while clips without audio supervise video. Use `--num-negatives 2` to average preference terms across two negatives.

Checkpoints are saved under `models/train/`. To start online PhyGDPO from a locally trained adapter, run `bash train_fast_22B.sh dpo --init-adapter models/train/sft/step-0022/pytorch_lora_weights.safetensors`.
