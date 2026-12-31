# Online PhyGDPO for Wan2.2-OmniVCus-Fast-14B

## What changes during training

| Component | Role |
| --- | --- |
| [OmniVCus Fast](https://huggingface.co/CaiYuanhao/OmniVCus/tree/4e04c7018b0b9f6c3f33866f1f36575773a5ad04) high and low experts | Initialize the policy and frozen reference |
| `vace_blocks.0…7` and `vace_patch_embedding` | Directly optimize 236 tensors per expert, 3,049,101,312 parameters each |
| DiT with fused four-step acceleration, UMT5 and VAE | Frozen |
| [Original PAI controls](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B/tree/4438caabbfdd7437bbb0283d86cb200d1b7223ba) | Evaluate Wan2.2-VACE Fast 14B on the same frozen backbone |

During training the frozen reference stays at the initial OmniVCus weights. When checkpoint evaluation is enabled, the trainer generates the VACE Fast baseline once and restores the OmniVCus parameters before the first update.

Each positive is a real clip. The current policy generates one negative with the same reference, prompt and control video. Four Euler steps use shift 5 and CFG 1. The high-noise expert handles the first two steps and the low-noise expert handles the last two. Positive and negative share the noise and the sampled timestep. Velocity errors exclude the reference prefix. With `d = policy_error - reference_error`, each pair contributes `softplus(-beta * (d_negative - d_positive))`. Only frozen input features are cached for training.

## Setup and data

We used a single host with eight 24 GB GPUs and about 250 GiB of RAM. Use a filesystem with room for about 81 GB for the OmniVCus Fast backbone, 12.2 GB for Step 16, 12.2 GB for the baseline controls, 18 GB of training media, feature caches and evaluation outputs. Each exported checkpoint is about 12.2 GB. Two rotating optimizer recovery slots use about 146 GB together. Put the model, dataset and output directories on a large volume before downloading.

```sh
python examples/omnivcus/download.py model  # OmniVCus Fast and the Step 16 controls
python examples/omnivcus/download.py vace   # VACE Fast baseline controls
python examples/omnivcus/download.py train
python examples/omnivcus/download.py test --panel
```

The [PhyGDPO release](https://huggingface.co/CaiYuanhao/PhyGDPO/tree/main/Wan-2.2-OmniVCus-Fast-14B) includes the full Step 16 control branches and the VACE baseline. The four-step LightX2V LoRAs are already merged into OmniVCus Fast. Run `python examples/omnivcus/download.py lightning` to save the original adapters separately under `models/Wan2.2-OmniVCus-Fast-14B/LightX2V/`.

The downloader reads the [5,000-row index](train_pairs.csv) in order. Each `line` refers to a CSV record in the pinned [part_all_aug.csv](https://huggingface.co/datasets/CaiYuanhao/OmniVCus-Train/blob/331d887707b5eedffe77d31994aed91ec656cbbc/train_csv/part_all_aug.csv), counting the header as record 1. Byte ranges retrieve only the chosen label files and the matching [VIDGEN-1M](https://huggingface.co/datasets/Fudan-FUXI/VIDGEN-1M/tree/9158f218b6b81694a7809b6ee74e30003d58a70e) ZIP members. The script verifies the media hashes and reconstructs the ordered CSV. Existing files with matching hashes are reused.

| Option | Default path | Contents |
| --- | --- | --- |
| `--model-dir` | `models/Wan2.2-OmniVCus-Fast-14B` | Released high and low model directories and the shared Wan2.1 Fast components |
| `--checkpoint` | `models/pretrained/Wan2.2-OmniVCus-Fast-14B_PhyGDPO/step-0016` | PhyGDPO high and low controls and `state.json` |
| `--vace-dir` | `models/Wan2.2-OmniVCus-Fast-14B/vace` | Original high and low VACE controls |
| `--data-dir` | `data/omnivcus/train` | Selected `train.csv` and `T2V_data/` |
| `--test-dir` | `data/omnivcus/test` | `depth/single_subject/` and `mask/single_subject/` |
| `--cache-dir` | `data/omnivcus/features` | Text, VAE inputs and a separate evaluation RGB cache |

Set `PHYGDPO_DATA_DIR` to change the common `data/` root. Pass the same path overrides to download and run commands. An existing cleaned `OmniVCus-5000/` directory with the selected CSV works directly with `--data-dir`.

## Training and recovery

```sh
bash train_omnivcus_14B.sh phygdpo --plan-only
bash train_omnivcus_14B.sh phygdpo --check-only
bash train_omnivcus_14B.sh phygdpo
```

The first command prints the schedule using the ordered CSV. The second hashes all media and weights on CPU. Both exit without updates. The last command prepares the frozen features, then runs training. Use `--prepare-only` to stop after encoding.

The first 17 consecutive frames retain all native pixels. The split contains 4,990 clips at 1280 × 720, six at 720 × 720 and four at 960 × 720. Mask and depth videos supply RGB control signals. A default batch of 32 divides evenly between the two experts. After 156 updates the final batch uses eight new inputs plus the first 24 with fresh seeds. The default run saves at steps 16, 32, …, 144 and 157.

`--batch-size 32 --lr 6e-7 --beta 50 --save-every 512` reproduces the schedule. Choose an even batch size that divides the checkpoint interval. AdamW uses four warmup steps followed by cosine decay to 25% of the peak rate, weight decay 0.01 and gradient clipping at norm 1 separately per expert. Computation uses BF16 with FP32 master weights, gradient accumulation and host-resident optimizer moments. The pipeline recomputes activations in backward. Self-attention sees the entire sequence. For lower GPU memory use, set `OMNI_LIVE=2 OMNI_CHUNK=2048 OMNI_KEEP=3,4,4,3`.

The default output directory is `models/train/Wan2.2-OmniVCus-Fast-14B/phygdpo/`. Use an empty `--output` for a new run. For recovery, repeat the same command with `--resume`. The loader checks the configuration, manifests, code and optimizer shards. It restores the last complete recovery slot recorded in `resume.json`. Updates after that checkpoint are replayed. Keep the run directory to resume. For inference alone, copy the entire `step-XXXX/` directory containing `state.json`, `high.safetensors` and `low.safetensors`.

The trainer saves baseline videos in `eval/vace-fast/` and each checkpoint’s PhyGDPO videos and paired `metrics.json` in `eval/step-XXXX/`. Use `--eval all` with the full test set, or `--eval none` to train without the PAI baseline and test assets.

## Testing

```sh
# Depth 006 and mask 032
python examples/omnivcus/download.py test --cases 006 032
```

```sh
# VACE Fast
bash test_omnivcus_14B.sh --weights base --cases 006 032
```

```sh
# PhyGDPO Step 16
bash test_omnivcus_14B.sh --weights phygdpo --cases 006 032
```

Use the same selection flag for downloading and testing. `--panel` selects the first 50 cases. `--all` selects 108 depth and 68 mask cases, all single-subject. The [index](test_cases.csv) preserves review numbers and official IDs. For example, 006 is `depth-25` and 032 is `mask-38`. The two official directories `mask-35` and `mask-37` contain identical inputs and keep separate case numbers.

Run either model independently. VACE Fast saves `006_base.mp4` and `032_base.mp4`. PhyGDPO saves `006_phygdpo.mp4` and `032_phygdpo.mp4`. The default directory is `outputs/omnivcus/`. Use `--output` to keep results from different checkpoints separate.

Passing `--dino-dir` or `--face-dir` during inference also saves `base_metrics.json` or `phygdpo_metrics.json` for the selected model. Metrics use decoded RGB before video compression. Sharpness uses the median Laplacian variance of every eighth frame. Contrast, motion and flicker use grayscale standard deviation and first and second frame differences. During training, checkpoint evaluation reports median per-case ratios to VACE Fast and the mean absolute RGB difference (MAE). Optional `--dino-dir` takes a local DINOv2-small snapshot for full-frame reference similarity. Optional `--face-dir` takes YuNet and SFace models named `detector.onnx` and `sface.onnx`. Face similarity includes only references with a detected face, assigning zero to frames with no detection. These measurements never enter the training objective.

## Regression checks

```sh
python examples/omnivcus/test_omnivcus.py
python examples/omnivcus/check_gradients.py
```

The CPU tests exercise the split, final batch, shared noise, prefix masking, baseline restoration, two-slot optimizer recovery and indexed ZIP extraction. The second test uses a small randomly initialized 40-layer model on one BF16 GPU to compare replayed gradients with direct autograd and the four-step Euler schedule with Diffusers.
