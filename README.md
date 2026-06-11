# MLX 全流程微调教程

在 Apple Silicon (M1/M2/M3/M4/M5) 上，全程使用 MLX 生态，从零微调一个 LLM。

## 硬件要求

| 项目 | 最低 | 本教程环境 |
|------|------|-----------|
| 芯片 | M1 | M1 Max 32 GPU 核 |
| 内存 | 16 GB | 32 GB 统一内存 |
| 存储 | 30 GB | 1TB |
| 系统 | macOS 14+ | macOS 27 |

## 环境

```bash
git clone https://github.com/YOUR/mlx-finetune-tutorial
cd mlx-finetune-tutorial
source venv/bin/activate   # Python 3.14 + MLX 0.31
```

核心依赖：`mlx`, `mlx-lm`, `mlx-metal`, `transformers`

## 第一章 · 环境搭建与模型拉取

**目标**：验证 MLX GPU 可用，拉取基座模型并完成首次推理

- `01_setup.py` — 打印环境信息、GPU 可用性
- `01_download.py` — 下载 Qwen2.5-0.5B，保存到本地
- `01_infer.py` — 用基座模型做一次对话推理

## 第二章 · 数据准备

**目标**：理解微调数据格式，准备好训练/验证集

- `02_format.py` — 微调数据格式说明 (chat template, JSONL)
- `02_data.py` — 从 Alpaca-ZH 构造 1000 条训练数据
- `02_tokenize.py` — tokenize + 可视化 token 分布

## 第三章 · LoRA 微调

**目标**：理解 LoRA 原理，完成第一次微调

- `03_lora_theory.md` — LoRA 原理图解 (rank/alpha/merge)
- `03_lora_train.py` — 用 `mlx_lm.lora` 微调 Qwen2.5-0.5B
- `03_lora_compare.py` — 对比基座 vs LoRA 的输出

## 第四章 · 全量微调

**目标**：理解全量微调与 LoRA 的区别，在 0.5B 上实践

- `04_full_train.py` — 用 `mlx_lm.finetune` 全量微调
- `04_full_compare.py` — 对比 基座 / LoRA / 全量 三者效果

## 第五章 · 评估

**目标**：科学评估微调效果

- `05_eval_perplexity.py` — 计算困惑度 (PPL)
- `05_eval_generate.py` — 同一 prompt 对比三个模型的生成

## 第六章 · 量化部署

**目标**：把模型压到最小，加速推理

- `06_quantize.py` — 4-bit / 8-bit 量化
- `06_compare.py` — 对比量化前后：体积 / 速度 / 质量

## 第七章 · 推理服务

**目标**：把微调好的模型变成一个可用的 API

- `07_server.py` — `mlx_lm.server` 启动 OpenAI 兼容 API
- `07_client.py` — curl / Python 客户端调用测试
