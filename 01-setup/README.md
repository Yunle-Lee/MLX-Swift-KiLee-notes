# 第一章 · 环境搭建与模型拉取

## 目标

- 确认 MLX GPU 可用
- 下载 Qwen2.5-0.5B-Instruct
- 完成首次推理

## 为什么选 Qwen2.5-0.5B

| 优势 | 说明 |
|------|------|
| 足够小 | 0.5B 参数，全量微调只需 ~2h |
| 中文好 | 阿里 Qwen 系列中文能力第一梯队 |
| 效果不差 | 0.5B 在小任务上不输 7B |
| 迭代快 | 改个参数几分钟出结果，适合教学 |

## 步骤

### 1. 检查环境

```bash
source venv/bin/activate
python 01-setup/check_env.py
```

应该看到：
```
MLX version:    0.31.x
Metal GPU:      True
Device:         gpu
```

### 2. 下载模型

```bash
python 01-setup/download.py
```

模型会缓存到 `~/.cache/huggingface/hub/`，
同时导出到 `./models/qwen2.5-0.5b-instruct/`。

### 3. 首次推理

```bash
python 01-setup/infer.py
```

应该输出类似：
```
用户: 什么是机器学习？
基座模型: 机器学习是...
Tokens: 128, Speed: 45 tok/s
```
