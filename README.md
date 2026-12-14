# FlashVSR+

单步扩散流式视频超分辨率（Video Super-Resolution）推理框架，支持在单张 24GB 显存显卡上完成高分辨率（2K / 4K）流式超分推理，默认集成显存自适应调度、Triton 融合算子与精确分辨率缩放模式。

---

## 核心特性与优化

- **自适应显存与 KV Cache 调度（`inference/adaptive.py`、`inference/streaming/kv_staging.py`）**
  - 根据输入分辨率与当前可用显存自动决定 DiT KV Cache 的驻留策略（`--cache-offload-mode auto|never|always`）与 FFN 分块大小（`stream_ffn_chunk_tokens`）。
  - 支持 Pinned Host Memory 异步传输（`--stream_cache_pin_memory`），大幅降低主机内存占用与 CPU-GPU 往返延迟。
- **Triton 算子与内核融合（`models/opt7_kernels.py`、`operators/flashvsr_attn/`）**
  - 为稀疏块注意力、3D RoPE 与 RMSNorm 引入 Triton 融合内核，优化 `stream_block_m=128` 分块与紧凑张量布局（`packing.py`）。
- **解码器与流式 I/O 优化（`inference/decoders/`、`inference/preprocessing/`、`inference/output.py`）**
  - TinyDecoder 默认启用 BF16 `channels_last` 卷积，并支持 `auto|serial|parallel` 时序并行解码。
  - `--decode-every auto` 根据分辨率自适应分块增量解码；Wan2.1 VAE 支持流式分块（tiled）解码。
  - 提供 `--resolution-mode strict|relaxed`：`strict` 对齐 128 的倍数，`relaxed` 通过居中边缘填充与裁剪严格保持精确缩放分辨率（如精确 2 倍超分）。
- **开箱即用的默认配置（`inference/run_stream.py`）**
  - 默认采用 `base` 模式、`--scale 2.0`、`--decoder tiny`、`--cf`（低频小波色彩校正）、`--temporal-compression 1`（`gaussian` 融合）、`--attn-kernel auto`。
- **后处理与阶段剖析（`inference/postprocessing/`、`inference/performance_trace.py`、`inference/metrics.py`）**
  - 支持分块小波色彩校正及可选 NAFNet / Phase DeGrid 去网格后处理。
  - 内置 `--profile-stages` 阶段级耗时统计与显存/内存峰值采样。

---

## 性能对比

以下数据均在单卡 24GB GPU 环境下，以 `base` 模式、2 倍超分、`temporal_compression=1`、开启色彩校正（`--cf`）实测统计：

### 2K 超分优化前后对比（1344×768 → 2688×1536, 24fps）

| 测试视频 | 版本 | 推理耗时 | 显存峰值 (Allocated / Reserved) | 内存峰值 (RAM) |
| --- | --- | --- | --- | --- |
| 1344×768 · 2s (48帧, 样本A) | 优化前 | 200.77s | 15.27 GB / 20.96 GB | 71.73 GB |
| 1344×768 · 2s (48帧, 样本A) | 优化后 | **142.13s** (-29.2%) | **14.70 GB / 19.13 GB** | **21.56 GB** (-69.9%) |
| 1344×768 · 2s (48帧, 样本B) | 优化前 | 200.23s | 15.27 GB / 20.82 GB | 51.36 GB |
| 1344×768 · 2s (48帧, 样本B) | 优化后 | **121.05s** (-39.5%) | **14.70 GB / 19.13 GB** | **21.70 GB** (-57.7%) |
| 1344×768 · 3s (72帧) | 优化前 | 302.16s | 15.27 GB / 20.82 GB | 68.87 GB |
| 1344×768 · 3s (72帧) | 优化后 | **207.72s** (-31.3%) | **14.70 GB / 19.13 GB** | **21.72 GB** (-68.5%) |
| 1344×768 · 6s (144帧) | 优化前 | 598.45s | 15.27 GB / 20.82 GB | 68.87 GB |
| 1344×768 · 6s (144帧) | 优化后 | **494.48s** (-17.4%) | **14.70 GB / 19.13 GB** | **21.57 GB** (-68.7%) |

### 4K 超分实测表现（1920×1080 → 3840×2160, 24fps, 优化后）

| 测试视频 | 推理耗时 | 显存峰值 (Allocated / Reserved) | 内存峰值 (RAM) |
| --- | --- | --- | --- |
| 1920×1080 · 3.0s (72帧) | 471.19s | 11.53 GB / 17.67 GB | 57.14 GB |
| 1920×1080 · 4.2s (100帧) | 692.67s | 11.53 GB / 17.67 GB | 57.17 GB |
| 1920×1080 · 4.7s (113帧) | 788.98s | 11.53 GB / 17.67 GB | 57.16 GB |

---

## 环境安装

### 1. 创建环境与安装依赖

```bash
conda create -n flashvsr_plus python=3.10 -y
conda activate flashvsr_plus

# 请根据本机 CUDA 版本安装对应的 PyTorch
pip install -r requirements.txt
pip install -e .
```

### 2. 编译 / 安装 Triton 注意力算子（可选，默认 `auto` 会优先检测可用后端）

```bash
pip install -e operators/flashvsr_attn --no-build-isolation
```

---

## 模型文件准备

从 Hugging Face 下载权重后，可放入项目 `ckpts/` 目录，或存放于 `/path/to/ckpts` 并在运行时通过 `--ckpt-dir` 指定：

```text
FlashVSR_Plus/
├── ckpts/
│   ├── Wan2.1_VAE.pth
│   ├── TCDecoder.ckpt
│   ├── base/
│   │   ├── dit.safetensors
│   │   └── lq_proj_in.safetensors
│   ├── turbo/
│   │   ├── dit.safetensors
│   │   └── lq_proj_in.safetensors
│   └── v1/
│       └── ...
└── prompt_tensor/
    └── posi_prompt.pth
```

- 模型下载：[ruchangyao/FlashVSR_plus (Hugging Face)](https://huggingface.co/ruchangyao/FlashVSR_plus)

---

## 快速开始

### 单视频流式超分

```bash
python -B -m inference.run_stream \
  --input /path/to/input.mp4 \
  --output /path/to/output.mp4
```

### 精确 2 倍缩放（不对齐 128 倍数）

```bash
python -B -m inference.run_stream \
  --input /path/to/input.mp4 \
  --output /path/to/output.mp4 \
  --resolution-mode relaxed \
  --scale 2.0
```

### 启用阶段耗时与显存统计

```bash
python -B -m inference.run_stream \
  --input /path/to/input.mp4 \
  --output /path/to/output.mp4 \
  --ckpt-dir /path/to/ckpts/base \
  --stats-json /path/to/stats.json \
  --log-file /path/to/run.log \
  --profile-stages
```

### 批量视频推理

```bash
export FLASHVSR_INPUT_DIR=/path/to/input_videos
python -B -m inference.batch_videos
```

---

## 常用参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--mode` | `base` | 推理预设：`base`、`turbo`、`v1` |
| `--scale` | `2.0` | 超分缩放倍率（未指定 `--width`/`--height` 时生效） |
| `--resolution-mode` | `strict` | `strict` 对齐 128 倍数；`relaxed` 保持精确缩放分辨率 |
| `--decoder` | `tiny` | 解码器类型：`tiny`（TCDecoder）或 `vae`（Wan2.1_VAE） |
| `--decode-every` | `auto` | `auto` 自适应分块；传入 4 的正整数倍启用增量流式解码 |
| `--temporal-compression` | `1` | 时序压缩倍率（`1`、`2`、`4`），`1` 可最大程度保留大运动细节 |
| `--cf` / `--no-cf` | 开启 | 是否启用低频小波色彩校正 |
| `--cache-offload-mode` | `auto` | KV Cache 显存/内存调度策略：`auto`、`never`、`always` |
| `--attn-kernel` | `auto` | 注意力后端：`auto`、`sdpa`、`block_sparse`、`triton_block_sparse` |

---

## 参考与引用

- 原项目仓库：[OpenImagingLab/FlashVSR_Plus](https://github.com/OpenImagingLab/FlashVSR_Plus)
- 论文：[FlashVSR+ (arXiv:2610.17552)](https://arxiv.org/abs/2610.17552)
