# 第二章 · 数据准备

## 核心概念

微调数据就是「提问 → 回答」对，放在 JSONL 文件里。

## 数据格式 (Chat Template)

```jsonl
{"messages": [{"role": "user", "content": "什么是机器学习？"}, {"role": "assistant", "content": "机器学习是..."}]}
{"messages": [{"role": "user", "content": "解释一下神经网络"}, {"role": "assistant", "content": "神经网络是..."}]}
```

## 为什么是 JSONL + messages 格式

- 每行一条完整对话，方便流式处理
- `messages` 字段兼容 OpenAI / HuggingFace 标准
- MLX 的 `mlx_lm` 直接支持这个格式

## 数据量

| 场景 | 数据量 | 时间 (LoRA 0.5B) |
|------|--------|-------------------|
| 概念验证 | 100 条 | ~5 分钟 |
| 入门微调 | 1,000 条 | ~15 分钟 |
| 生产级 | 10,000+ 条 | ~1-2 小时 |

本教程用 1,000 条，平衡迭代速度与效果。
