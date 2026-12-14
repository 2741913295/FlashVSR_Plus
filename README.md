# FlashVSR+ (Custom Optimized Edition)

基于 [OpenImagingLab/FlashVSR_Plus](https://github.com/OpenImagingLab/FlashVSR_Plus) 进行工程化重构与推理性能深度优化的分支版本，重点提升了高分辨率（2K/4K）流式视频超分在单卡显存受限环境下的推理速度、显存利用率与画质稳定性。

---

## 主要改造与优化

- **自适应显存与 KV Cache 调度（`inference/adaptive.py`、`inference/streaming/kv_staging.py`）**
  - 根据输入分辨率与当前可用显存自动决定 DiT KV Cache 的驻留策略（`--cache-offload-mode auto|never|always`）与 FFN 分块大小（`stream_ffn_chunk_tokens`）。
  - 支持 Pinned Host Memory 异步传输（`--stream_cache_pin_memory`），降低 CPU-GPU 往返延迟。
- **Triton 算子与内核融合（`models/opt7_kernels.py`、`operators/flashvsr_attn/`）**
  - 针对稀疏块注意力、3D RoPE 与 RMSNorm 引入 Triton 融合内核，优化 `stream_block_m=128` 分块与紧凑张量布局（`packing.py`）。
- **解码器与流式 I/O 优化（`inference/decoders/`、`inference/preprocessing/`、`inference/output.py`）**
  - TinyDecoder 默认启用 BF16 `channels_last` 卷积，并支持 `auto|serial|parallel` 时序并行解码。
  - `--decode-every auto` 根据分辨率自适应分块增量解码；Wan2.1 VAE 支持流式分块（tiled）解码。
  - 新增 `--resolution-mode strict|relaxed`：`strict` 对齐 128 的倍数，`relaxed` 通过居中边缘填充与裁剪严格保持精确缩放分辨率（如精确 2 倍超分）。
- **默认配置即最佳策略（`inference/run_stream.py`）**
  - 默认以 `base` 模式、`--scale 2.0`、`--decoder tiny`、`--cf`（低频小波色彩校正）、`--temporal-compression 1`（`gaussian` 融合）、`--attn-kernel auto` 运行，开箱即得高精度低伪影输出。
- **后处理与性能剖析（`inference/postprocessing/`、`inference/performance_trace.py`、`inference/metrics.py`）**
  - 支持分块小波色彩校正及可选 NAFNet / Phase DeGrid 去网格后处理。
  - 内置 `--profile-stages` 阶段级耗时统计与显存/内存峰值采样。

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

从原项目官方仓库下载权重后，按如下结构放置（可使用 `/path/to/ckpts` 并在运行命令中通过 `--ckpt-dir` 指定，或直接放入仓库 `ckpts/` 目录）：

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

### 单视频流式超分（默认 `opt9` 优化配置）

```bash
python -B -m inference.run_stream \
  --input /path/to/input.mp4 \
  --output /path/to/output.mp4
```

### 精确 2 倍缩放（不强制对齐 128 倍数）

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

## 致谢

本项目基于 [OpenImagingLab/FlashVSR_Plus](https://github.com/OpenImagingLab/FlashVSR_Plus)（论文：[arXiv:2610.17552](https://arxiv.org/abs/2610.17552)）进行二次开发与性能优化，感谢原作者及开源社区的贡献。
