# MLX 全流程微调教程

在 Apple Silicon (M1 Max) 上，全程使用 MLX 生态，从零微调 Qwen2.5-0.5B。

## 硬件 & 环境

| 项目 | 配置 |
|------|------|
| 芯片 | M1 Max (32 GPU 核) |
| 内存 | 32 GB 统一内存 |
| 带宽 | 206 GB/s (实测) |
| 算力 | ~3.8 TFLOPS FP16 (实测) |

```bash
git clone https://github.com/Yunle-Lee/MLX-Swift-KiLee-notes
cd MLX-Swift-KiLee-notes
python3 -m venv venv
source venv/bin/activate
pip install mlx mlx-lm matplotlib
```

## 教程结构

```
├── 01-setup/          # 环境搭建 + 模型下载 + 首次推理
├── 02-data/           # 训练数据生成 (JSONL)
├── 03-lora/           # LoRA 微调 (rank=8, 200 iters)
├── 04-full-finetune/  # 全量微调 (100 iters)
├── 05-eval/           # 评估 + 可视化
├── 06-quantize/       # 4-bit 量化
└── 07-inference/      # 推理服务 (OpenAI API)
```

## 微调结果

### Loss 曲线

LoRA 200 iters (26s) 快速收敛，全量 100 iters (10s) 逐步下降。

![Loss 曲线](charts/01_loss_curves.png)

### 三模型指标对比

| 指标 | Base | LoRA | Full |
|------|------|------|------|
| 峰值内存 | 1.07 GB | 1.65 GB | 3.07 GB |
| 训练吞吐 | 222 tok/s | 700 tok/s | 434 tok/s |
| 可训参数 | 0% | 0.59% | 48.3% |
| Val Loss | 2.531 | 0.000 | 0.012 |

![模型对比](charts/02_model_comparison.png)

### 验证集 Loss

![Val Loss](charts/03_val_loss_bar.png)

### 综合雷达图

![雷达图](charts/04_radar.png)

## 快速开始

```bash
# 1. 环境检查
python 01-setup/check_env.py

# 2. 下载模型
python 01-setup/download.py

# 3. 首次推理
python 01-setup/infer.py

# 4. 生成数据
python 02-data/generate_data.py

# 5. LoRA 微调 (~30s)
python 03-lora/train.py

# 6. 对比效果
python 03-lora/compare.py

# 7. 生成图表
python 05-eval/visualize.py

# 8. 启动服务
python 07-inference/server.py
# curl http://localhost:8080/v1/chat/completions
```
