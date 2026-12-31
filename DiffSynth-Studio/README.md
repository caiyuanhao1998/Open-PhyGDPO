&nbsp;

<div align="center">

<p align="center"> <img src="../PhyAugPipe/img/logo.png" width="250px"> </p>

[![Meta AI](../demo_ui/badges/meta-ai.svg)](https://ai.meta.com/research/publications/phygdpo-physics-aware-groupwise-direct-preference-optimization-for-physically-consistent-text-to-video-generation/)
[![Zhihu](../demo_ui/badges/zhihu.svg)](https://zhuanlan.zhihu.com/p/2060200098131350370)
[![arXiv](https://img.shields.io/badge/paper-arxiv-179bd3)](https://arxiv.org/abs/2512.24551)
[![project](https://img.shields.io/badge/project-page-green)](https://caiyuanhao1998.github.io/project/PhyGDPO/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Data-yellow)](https://huggingface.co/datasets/CaiYuanhao/PhyGDPO)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Benchmark-yellow)](https://huggingface.co/datasets/CaiYuanhao/PhyGDPO-Bench)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Model-yellow)](https://huggingface.co/CaiYuanhao/PhyGDPO)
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

We implement Physics-aware Groupwise Direct Preference Optimization (PhyGDPO) based on Wan series models. PhyGDPO supports text-to-video (T2V) generation, image-to-video (I2V) generation, audio-video generation, video editing, and video customization.

<p align="center">
  <img src="img/method_pipeline.png" alt="pipeline" width="900">
</p>

<p align="center"><strong>Figure 2:</strong> The Overview of our Physics-aware Groupwise Direct Preference Optimization framework</p>


&nbsp;
&nbsp;


## 1. Environment Installation

```sh
conda create -n phygdpo -c conda-forge python=3.11 'ffmpeg=*=gpl*' pip -y
conda activate phygdpo
bash install_extra_packages.sh
```

&nbsp;

## 2. Testing

### 2.1. Download Models

Download the models by

```sh
# Wan2.1 and Wan2.2
git lfs install
git clone https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B models/Wan-AI/Wan2.1-T2V-1.3B
git clone https://huggingface.co/Wan-AI/Wan2.1-T2V-14B models/Wan-AI/Wan2.1-T2V-14B
hf download CaiYuanhao/PhyGDPO --local-dir models/pretrained \
  --include "Wan2.1-*_PhyGDPO/**" "Wan2.2-Fast-TI2V-14B_PhyGDPO/**"

# Wan2.2-Kiwi-Fast-5B
python examples/kiwi_edit/download.py model  # Kiwi-Edit, FastWan and the Step 24 LoRA

# Wan2.2-OmniVCus-Fast-14B
python examples/omnivcus/download.py model  # OmniVCus Fast and the Step 16 controls
python examples/omnivcus/download.py vace   # VACE Fast baseline controls
```

The model folders are organized as follows.

```text
models/
├── Wan-AI/
│   ├── Wan2.1-T2V-1.3B/
│   └── Wan2.1-T2V-14B/
├── pretrained/
│   ├── Wan2.1-T2V-1.3B_PhyGDPO/
│   ├── Wan2.1-Fast-TI2V-14B_PhyGDPO/
│   ├── Wan2.1-T2V-14B_PhyGDPO/
│   ├── Wan2.2-Fast-TI2V-14B_PhyGDPO/
│   │   ├── base/
│   │   └── step-0008/
│   ├── Wan2.2-Kiwi-Fast-5B_PhyGDPO/
│   │   └── step-024.safetensors
│   └── Wan2.2-OmniVCus-Fast-14B_PhyGDPO/
│       └── step-0016/
│           ├── high.safetensors
│           ├── low.safetensors
│           └── state.json
├── Wan2.2-Kiwi-Fast-5B/
│   ├── base/
│   └── FastWan/
└── Wan2.2-OmniVCus-Fast-14B/
    ├── Wan2.1-OmniVCus-Fast-14B/
    ├── Wan2.2-OmniVCus-Fast-14B-high/
    ├── Wan2.2-OmniVCus-Fast-14B-low/
    └── vace/
        ├── high.safetensors
        └── low.safetensors
```

### 2.2. Download Test Data

Download the examples for [Gradio](#23-gradio-demo) and [inference](#24-inference). Text-to-video prompts are included.

```sh
# Wan2.1 and Wan2.2 starting frames, plus Wan2.1 Fast precomputed inputs
python examples/wanvideo/fast_i2v_training/phygdpo_bench.py --demo

# Video editing — nine Gradio examples and inference case 016
python examples/kiwi_edit/download.py test

# Video customization — depth control (006) and mask control (032)
python examples/omnivcus/download.py test --cases 006 032
```

For checkpoint evaluation during OmniVCus training, replace the last command with the one below. The 50-case [OmniVCus-Test](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Test) panel includes 006 and 032.

```sh
python examples/omnivcus/download.py test --panel
```

#### Data organization

The two gymnastics frames are stored in the repository. The other 12 [PhyGDPO-Bench](https://huggingface.co/datasets/CaiYuanhao/PhyGDPO-Bench) frames are stored in the Hugging Face cache.

```text
DiffSynth-Studio/
├── examples/wanvideo/fast_i2v_training/evaluation/inputs/
│   ├── gymnastics.png                   # Wan2.1-Fast-14B
│   └── gymnastics-p2.png                # Wan2.2-Fast-14B
├── runs/wan-fast/models/space-inputs/templates/fast14b/conditioning/
│   ├── <case_id>.safetensors            # Six Wan2.1 Fast presets
│   └── seed-0.safetensors               # Shared initial noise
└── data/
    ├── kiwi/
    │   ├── videos/                      # OpenVE-Bench
    │   ├── source_videos/               # RefVIE-Bench
    │   └── ref_images/
    │       ├── subjects/
    │       └── background/
    └── omnivcus/test/
        ├── depth/single_subject/25/     # Case 006
        │   ├── 25.png                   # Subject reference
        │   ├── 25.mp4                   # Depth control
        │   └── 25.txt                   # Prompt
        └── mask/single_subject/38/      # Case 032
            ├── 38.png                   # Subject reference
            ├── 38.mp4                   # Mask control
            └── 38.txt                   # Prompt
```

### 2.3. Gradio Demo

Launch the local demo and open [http://127.0.0.1:7860](http://127.0.0.1:7860).

```sh
conda activate phygdpo
python apps/gradio/phygdpo/app.py
```

<p align="center">
  <img src="img/gradio_demo.png" alt="PhyGDPO models for text and image to video generation, video editing and video customization, with the Kiwi-Edit tennis example" width="900">
</p>

### 2.4. Inference

(1) Wan2.1-T2V-1.3B

```sh
# Base model
python examples/wanvideo/inference.py --model t2v-1.3b --weights base --num-gpus 4 \
  --prompt "A weightlifter successfully completes a snatch with a 25kg barbell, holding it momentarily overhead." \
  --seed 0 --width 832 --height 480 --frames 81 --steps 50 \
  --output outputs/weightlifting_1.3B.mp4

# PhyGDPO
python examples/wanvideo/inference.py --model t2v-1.3b --weights phygdpo --num-gpus 4 \
  --prompt "A weightlifter successfully completes a snatch with a 25kg barbell, holding it momentarily overhead." \
  --seed 0 --width 832 --height 480 --frames 81 --steps 50 \
  --output outputs/weightlifting_1.3B_PhyGDPO.mp4
```

<p align="center"><em>A weightlifter successfully completes a snatch with a 25kg barbell, holding it momentarily overhead.</em></p>

<p align="center">
  <img src="img/wan.gif" width="48%" alt="Wan2.1-T2V-1.3B"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/ours.gif" width="48%" alt="PhyGDPO · Wan2.1-T2V-1.3B"><br>
  <img src="img/captions/wan21_t2v_1_3b.svg" width="100%" height="38" alt="Wan2.1-T2V-1.3B | PhyGDPO · Wan2.1-T2V-1.3B">
</p>

(2) Wan2.1-Fast-14B

```sh
# Base model
python examples/wanvideo/inference.py --model fast-14b --weights base --num-gpus 8 \
  --image examples/wanvideo/fast_i2v_training/evaluation/inputs/gymnastics.png \
  --prompt "A gymnast swings forward on the parallel bars, releases both hands, and lands on both feet on the mat." \
  --seed 0 --width 832 --height 480 --frames 81 --steps 4 \
  --output outputs/gymnastics_fast_14b_base.mp4

# PhyGDPO
python examples/wanvideo/inference.py --model fast-14b --weights phygdpo --num-gpus 8 \
  --image examples/wanvideo/fast_i2v_training/evaluation/inputs/gymnastics.png \
  --prompt "A gymnast swings forward on the parallel bars, releases both hands, and lands on both feet on the mat." \
  --seed 0 --width 832 --height 480 --frames 81 --steps 4 \
  --output outputs/gymnastics_fast_14b.mp4
```

<p align="center"><em>A gymnast swings forward on the parallel bars, releases both hands, and lands on both feet on the mat.</em></p>

<p align="center">
  <img src="img/wan_fast_14b.gif" width="48%" alt="Wan2.1-Fast-14B"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/ours_fast_14b.gif" width="48%" alt="PhyGDPO · Wan2.1-Fast-14B"><br>
  <img src="img/captions/wan21_fast_14b.svg" width="100%" height="38" alt="Wan2.1-Fast-14B | PhyGDPO · Wan2.1-Fast-14B">
</p>

(3) Wan2.1-T2V-14B

```sh
# Base model
python examples/wanvideo/inference.py --model t2v-14b --weights base --num-gpus 8 \
  --prompt "A gymnast drops from the parallel bars and lands safely on the mat below." \
  --seed 0 --width 832 --height 480 --frames 81 --steps 50 \
  --output outputs/gymnastic_14B.mp4

# PhyGDPO
python examples/wanvideo/inference.py --model t2v-14b --weights phygdpo --num-gpus 8 \
  --prompt "A gymnast drops from the parallel bars and lands safely on the mat below." \
  --seed 0 --width 832 --height 480 --frames 81 --steps 50 \
  --output outputs/gymnastics_14B_PhyGDPO.mp4
```

**Note.** To reproduce the original T2V-14B gymnastics example, run these commands on eight NVIDIA H100 GPUs with the default BF16 settings. Other GPUs can use different BF16 kernels and accumulation orders, so the generated frames may differ even with the same seed.

<p align="center"><em>A gymnast drops from the parallel bars and lands safely on the mat below.</em></p>

<p align="center">
  <img src="img/wan_72.gif" width="48%" alt="Wan2.1-T2V-14B"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/ours_72.gif" width="48%" alt="PhyGDPO · Wan2.1-T2V-14B"><br>
  <img src="img/captions/wan21_t2v_14b.svg" width="100%" height="38" alt="Wan2.1-T2V-14B | PhyGDPO · Wan2.1-T2V-14B">
</p>

(4) Wan2.2-Fast-14B

```sh
# Base model
torchrun --standalone --nproc_per_node=8 examples/wanvideo/wan22_fast_training/inference.py \
  --image examples/wanvideo/fast_i2v_training/evaluation/inputs/gymnastics-p2.png \
  --prompt "A gymnast takes a short run toward the vaulting table, plants both hands on it, and pushes off to land upright on the mat." \
  --seed 0 --output outputs/gymnastics_wan22_base.mp4

# PhyGDPO
torchrun --standalone --nproc_per_node=8 examples/wanvideo/wan22_fast_training/inference.py \
  --image examples/wanvideo/fast_i2v_training/evaluation/inputs/gymnastics-p2.png \
  --prompt "A gymnast takes a short run toward the vaulting table, plants both hands on it, and pushes off to land upright on the mat." \
  --seed 0 --adapter models/pretrained/Wan2.2-Fast-TI2V-14B_PhyGDPO/step-0008 \
  --output outputs/gymnastics_wan22_step8.mp4
```

<p align="center"><em>A gymnast takes a short run toward the vaulting table, plants both hands on it, and pushes off to land upright on the mat.</em></p>

<p align="center">
  <img src="img/wan22_gymnastics_2.gif" width="48%" alt="Wan2.2-Fast-14B"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/wan22_gymnastics_2_step8.gif" width="48%" alt="PhyGDPO · Wan2.2-Fast-14B"><br>
  <img src="img/captions/wan22_fast_14b.svg" width="100%" height="38" alt="Wan2.2-Fast-14B | PhyGDPO · Wan2.2-Fast-14B">
</p>

(5) Kiwi-Fast-Edit-5B

```sh
# Base model
bash test_kiwi_5B.sh --weights base
```

```sh
# PhyGDPO
bash test_kiwi_5B.sh --weights phygdpo
```

Videos are saved to `outputs/kiwi/016_base.mp4` or `outputs/kiwi/016_phygdpo.mp4`

<p align="center"><em>Overlay an animated pair of reading glasses onto the open book near the bottom right corner of the right page. The glasses must be perfectly tracked to the book's surface as the camera subtly moves. The reflections on the lenses should dynamically adapt to the flickering candlelight. All other parts of the video must remain unchanged.</em></p>

<p align="center">
  <img src="img/kiwi_016_fastwan.gif" width="48%" alt="Kiwi-Fast-Edit-5B"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/kiwi_016_fastwan_step24.gif" width="48%" alt="PhyGDPO · Kiwi-Fast-Edit-5B"><br>
  <img src="img/captions/kiwi_fast_edit_5b.svg" width="100%" height="38" alt="Kiwi-Fast-Edit-5B | PhyGDPO · Kiwi-Fast-Edit-5B">
</p>

(6) Wan2.2-OmniVCus-Fast-14B

```sh
# Base model
bash test_omnivcus_14B.sh --weights base --cases 006 032
```

```sh
# PhyGDPO
bash test_omnivcus_14B.sh --weights phygdpo --cases 006 032
```

Videos are saved to `outputs/omnivcus/<case>_base.mp4` or `outputs/omnivcus/<case>_phygdpo.mp4`


<p align="center"><em>a woman looking down, with her hair down and a pink shirt from IMG1 on</em></p>

<p align="center">
  <img src="img/omnivcus_depth_006_input.gif" width="18%" alt="Reference image above the depth control video"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/omnivcus_depth_006.gif" width="38%" alt="Wan2.2-VACE-Fast-14B"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/omnivcus_depth_006_step16.gif" width="38%" alt="PhyGDPO · Wan2.2-OmniVCus-Fast-14B"><br>
  <img src="img/captions/omnivcus_depth.svg" width="100%" height="38" alt="IMG1 + Depth | Wan2.2-VACE-Fast-14B | PhyGDPO · Wan2.2-OmniVCus-Fast-14B">
</p>

<p align="center"><em>a man picking up tomatoes as IMG1 with chopsticks</em></p>

<p align="center">
  <img src="img/omnivcus_mask_032_input.gif" width="18%" alt="Reference image above the mask control video"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/omnivcus_mask_032.gif" width="38%" alt="Wan2.2-VACE-Fast-14B"><img src="img/spacer.svg" width="2%" height="1" alt=""><img src="img/omnivcus_mask_032_step16.gif" width="38%" alt="PhyGDPO · Wan2.2-OmniVCus-Fast-14B"><br>
  <img src="img/captions/omnivcus_mask.svg" width="100%" height="38" alt="IMG1 + Mask | Wan2.2-VACE-Fast-14B | PhyGDPO · Wan2.2-OmniVCus-Fast-14B">
</p>

&nbsp;

## 3. Training

### 3.1. Prepare Data

#### 3.1.1. Text and Image to Video Generation

##### Download real positive data

```sh
# Wan2.1-T2V-1.3B
python downloads/download_training_data.py original-1.3b --positives-only --unscored

# Wan2.1-Fast-14B and Wan2.2-Fast-14B
python downloads/download_training_data.py fast-14b --positives-only

# Wan2.1-T2V-14B
python downloads/download_training_data.py original-14b --positives-only --unscored
```

For the three Wan2.1 models, choose one of the two options below to prepare negatives. For Wan2.2-Fast-14B, go directly to [Section 3.2](#32-train-model). Online PhyGDPO generates negatives during training.

##### Option 1. Generate your own negative data

Run the generation script for your model using the downloaded captions. Wan-2.1-Fast-14B uses the first frame of each real video.

```sh
# Wan2.1-T2V-1.3B
bash test_dpo_losing_case_1.3B.sh

# Wan-2.1-Fast-14B
bash test_dpo_losing_case_fast_14B.sh

# Wan2.1-T2V-14B
bash test_dpo_losing_case_14B.sh
```

##### Option 2. Download our negative data

Download the released negative video data for your model into the same data directory. The command also prepares the training manifests and the scores.

```sh
# Wan2.1-T2V-1.3B
python downloads/download_training_data.py original-1.3b --negatives-only

# Wan-2.1-Fast-14B
python downloads/download_training_data.py fast-14b --negatives-only

# Wan2.1-T2V-14B
python downloads/download_training_data.py original-14b --negatives-only
```

The downloaded negative videos are grouped by generator and seed. The paths in each CSV are relative to `data/`

##### Data organization

```text
data/
├── T2V_data/VIDGEN-1M_unzip/
├── DPO_data/
│   ├── Wan1.3B/
│   │   ├── seed_0/
│   │   ├── seed_1/
│   │   └── seed_3/
│   └── Wan14B/
│       ├── seed_0/
│       ├── seed_1/
│       └── seed_3/
└── manifests/
    ├── original-1.3b/
    ├── fast-14b/
    │   └── pairs.csv
    ├── fast-14b-positives-only/
    │   └── positives.csv
    └── original-14b/
```

#### 3.1.2. Video Editing

Download the training data for video editing by

```sh
python examples/kiwi_edit/download.py train
```

##### Data organization

```text
data/kiwi/
├── reco_train.json                     # Training manifest
├── clips/
│   ├── src/00/<id>.mp4                 # Source videos
│   └── tar/00/<id>.mp4                 # Target videos
└── remove/instructions/<id>.json       # Text prompts
```

#### 3.1.3. Video Customization

Download the [5,000 selected pairs](examples/omnivcus/train_pairs.csv) from [OmniVCus-Train](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Train).

```sh
python examples/omnivcus/download.py train
```

##### Data organization

```text
data/omnivcus/train/
├── train.csv                           # 5,000 selected pairs
├── train_csv/part_all_aug.csv          # Source metadata
└── T2V_data/
    ├── VIDGEN-1M_unzip/<id>.mp4        # Target videos
    └── label/part_<n>/<id>/
        ├── aug_entity_*.png            # Subject reference
        ├── depth.mp4                   # Depth samples
        └── entity_*.mp4                # Mask samples
```

### 3.2. Train Model

#### (1) Wan2.1

After preparing your training pairs, run the commands to train the models with 8 GPUs on a single node:

```sh
# Wan2.1-T2V-1.3B
bash train_1.3B.sh

# Wan-2.1-Fast-14B
bash train_fast_14B.sh

# Wan2.1-T2V-14B
bash train_14B.sh
```

Wan2.1-Fast-14B saves checkpoints to `models/train/Wan2.1-Fast-TI2V-14B/sft/` and `models/train/Wan2.1-Fast-TI2V-14B/phygdpo/`

Wan2.1-T2V-1.3B and Wan2.1-T2V-14B save checkpoints to `models/train/Wan2.1-T2V-1.3B/phygdpo/` and `models/train/Wan2.1-T2V-14B/phygdpo/`, respectively.

Each step directory, such as `step-0000500/`, contains the LoRA adapter `step-0000500.safetensors` and training state `state-step-0000500/`. Keep both and rerun the same command to resume from the latest complete checkpoint.

For Wan2.1-T2V-14B, the launcher enables FSDP2 with CPU offload when any of the eight GPUs has less than 40 GiB of VRAM. To resume an offloaded run on larger cards, use `PHYGDPO_TRAIN_CPU_OFFLOAD=1 bash train_14B.sh`

#### (2) Wan2.2

Train Wan2.2-Fast-14B with SFT or online PhyGDPO on eight GPUs.

```sh
bash train_wan22_fast_14B.sh sft
bash train_wan22_fast_14B.sh phygdpo
```

Checkpoints are saved to `models/train/Wan2.2-Fast-TI2V-14B/sft` and `models/train/Wan2.2-Fast-TI2V-14B/phygdpo/`

#### (3) Kiwi-Edit-5B

```sh
bash train_kiwi_5B.sh phygdpo
```

Checkpoints are saved to `models/train/Kiwi-Edit-5B/phygdpo/`

#### (4) Wan2.2-OmniVCus-Fast-14B

```sh
bash train_omnivcus_14B.sh phygdpo
```

Checkpoints are saved in `models/train/Wan2.2-OmniVCus-Fast-14B/phygdpo/`

&nbsp;

## 4. Citation

```sh
@inproceedings{phygdpo,
  title={PhyGDPO: Physics-Aware Groupwise Direct Preference Optimization for Physically Consistent Text-to-Video Generation},
  author={Cai, Yuanhao and Li, Kunpeng and Jia, Menglin and Wang, Jialiang and Sun, Junzhe and Liang, Feng and Chen, Weifeng and Juefei-Xu, Felix and Wang, Chu and Thabet, Ali and Dai, Xiaoliang and Ju, Xuan and Yuille, Alan and Hou, Ji},
  booktitle={ECCV},
  year={2026}
}
```
