# Wan-2.1-Fast-14B 训练与评测

在 `DiffSynth-Studio/` 下运行以下命令。请先按说明下载模型。[模型下载与目录结构](../../../README.md#21-download-models)

## 训练

```sh
python downloads/download_training_data.py fast-14b
bash train_fast_14B.sh
```

训练使用真实视频的首帧和 caption，分辨率为 832×480，共 81 帧。默认八张卡，每张卡每次读一条样本，累积八次更新梯度，有效 batch 为 64。第一阶段每处理 512 个正例保存一次 checkpoint。进入无评分 PhyGDPO 训练后，每处理 256 对正负例保存一次。各阶段也会保存最后一次更新。

两个阶段的 checkpoint 默认保存在 `models/train/Wan2.1-Fast-TI2V-14B/sft/step-XXXX/` 和 `models/train/Wan2.1-Fast-TI2V-14B/phygdpo/step-XXXX/`。PhyGDPO 使用 `sft/step-0008/pytorch_lora_weights.safetensors` 初始化。运行 `bash train_fast_14B.sh --plan` 可查看保存路径和步数。

重复运行同一命令即可续训。要继续旧实验，将 `PHYGDPO_TRAIN_DIR` 指向原实验根目录，脚本会识别已有的 `sft/checkpoints/` 和 `dpo/checkpoints/`。可用 `PHYGDPO_CACHE_DIR` 指定预处理特征的目录。

若要直接从发布的 Wan-2.1-Fast-14B 权重开始无评分 PhyGDPO 训练，可单独运行

```sh
PHYGDPO_INIT_ADAPTER=models/pretrained/Wan2.1-Fast-TI2V-14B_PhyGDPO/epoch-0.safetensors \
  python examples/wanvideo/fast_i2v_training/run.py dpo --skip-eval
```

## 生成负例

原实验为每个正视频配一个已发布的 Wan2.1-T2V-14B 负例。也可以用 Wan-2.1-Fast-14B 从正视频首帧和 caption 生成新的负例。

```sh
python downloads/download_training_data.py fast-14b --positives-only
bash test_dpo_losing_case_fast_14B.sh
```

每个负视频按训练帧率 15 fps 保存。默认训练复现原实验，使用 Wan2.1-T2V-14B 的发布负例。要使用自生成负例，运行

```sh
bash train_fast_14B.sh --negative-source generated
```

显式指定的负例来源优先。生成了多个 seed 时，可用 `PHYGDPO_PAIRS_CSV` 指定其中一份自生成清单。自生成负例的 checkpoint 默认保存在各阶段目录下的 `generated/seed_<n>/`，特征也按 seed 分开缓存。

## 无评分 PhyGDPO 的目标函数

正负视频使用同一段 caption、正视频首帧和时间步。策略模型和冻结的参考模型对同一分支使用相同的噪声。记 $d_w=L_\theta^w-L_{\mathrm{ref}}^w$、$d_l=L_\theta^l-L_{\mathrm{ref}}^l$，其中 $L$ 为去噪 MSE。取 $\alpha=\gamma=1$ 时，训练目标为

$$
\mathcal L_{\mathrm{DPO}}=\operatorname{softplus}\!\left(1000(d_w-d_l)\right).
$$

策略和参考从相同权重初始化，初始偏好损失为 $\log 2$。

## 手动评测

[PhyGDPO-Bench](https://huggingface.co/datasets/CaiYuanhao/PhyGDPO-Bench) 包含 16 种运动、每种 4 个场景。仓库保留了 [64 题清单](evaluation/scenes.json) 和两个 README 示例的首帧 `gymnastics.png`、`gymnastics-p2.png`。对其余题，脚本只下载选中的首帧，保存在 Hugging Face 缓存中，并按照清单核对 SHA-256。可以用 `HF_HOME` 设置缓存根目录。

```sh
# 下载并输出一张首帧的路径
python examples/wanvideo/fast_i2v_training/phygdpo_bench.py --case soccer-p3

# 下载并校验 Gradio 示例首帧、Wan2.1 Fast 的 6 份预计算特征和共用初始噪声
python examples/wanvideo/fast_i2v_training/phygdpo_bench.py --demo

# 预先缓存全部首帧，供离线评测使用
python examples/wanvideo/fast_i2v_training/phygdpo_bench.py --all

# 检查完整评测集，不需要加载模型
python examples/wanvideo/fast_i2v_training/evaluate.py check
```

当首帧和提示词与示例一致，且使用 832×480、81 帧和 seed 0 时，Gradio 和 `inference.py` 会复用本地预计算特征和初始噪声，自动下载当前示例缺少的文件。离线时若文件不全、下载失败或使用自定义输入，推理会在本地编码并按 seed 生成噪声。仅在 UMT5 前向计算时关闭 BF16 低精度累加。

同一运动的四个场景使用不同的源视频、首帧和 prompt。每个场景跨 checkpoint 固定首帧、prompt 和 seed。默认设置为 832×480、81 帧、4 步、CFG 1 和 24 fps，VAE 以 FP32 解码。以下命令单独评测发布权重的 Gymnastics-1，视频和同名 JSON 保存在 `runs/wan-fast/evaluation/phygdpo/`。

```sh
python examples/wanvideo/fast_i2v_training/evaluate.py check --case gymnastics-p1
torchrun --standalone --nproc_per_node=8 examples/wanvideo/fast_i2v_training/evaluate.py features --case gymnastics-p1
torchrun --standalone --nproc_per_node=8 examples/wanvideo/fast_i2v_training/evaluate.py generate --case gymnastics-p1 \
  --label phygdpo --adapter models/pretrained/Wan2.1-Fast-TI2V-14B_PhyGDPO/epoch-0.safetensors
```

## 基座权重

原始 CausVid rank-32 LoRA 以 0.95 合并到 Wan I2V 基座，来源版本记录在 `fusion.json`。重建基座可用 `fuse_model.py` 的 `--base`、`--causvid` 和 `--out` 指定输入权重和输出目录。可通过 `PHYGDPO_MODEL_DIR` 选择本地融合模型。[原 Space](https://huggingface.co/spaces/ysharma/wan2-1-fast/blob/18146426e964a4cd009f596ec17da34793df48c3/app.py) · [发布权重](https://huggingface.co/CaiYuanhao/PhyGDPO/tree/main/Wan2.1-Fast-TI2V-14B_PhyGDPO)
