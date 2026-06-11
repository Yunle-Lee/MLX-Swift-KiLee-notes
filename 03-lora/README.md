# 第三章 · LoRA 微调

## LoRA (Low-Rank Adaptation) 原理

基座权重 W (d×d) 冻结不动，只训两个小矩阵 A (d×r) 和 B (r×d)：

```
W' = W + A × B

参数量: d×d → 2×d×r
r=8 时，参数量可缩到原来的 ~0.1%
```

**关键参数：**

| 参数 | 作用 | 推荐值 |
|------|------|--------|
| rank (r) | 低秩矩阵维度，越大越强也越慢 | 8 (0.5B) / 16 (7B) |
| alpha | 缩放因子，通常设为 rank 的 2 倍 | 16 |
| learning_rate | 太大了炸，太小了不动 | 1e-4 ~ 5e-5 |
| batch_size | 受内存限制 | 2~4 |
| steps / epochs | 训练量 | 100~500 steps |

## 执行

```bash
python 03-lora/train.py
```

在 M1 Max 32GB 上：
- 0.5B LoRA: ~20 分钟 / 1000 条 × 3 epochs
- 7B LoRA: ~2 小时 / 1000 条 × 3 epochs

## 微调后对比

```bash
python 03-lora/compare.py
```

同一 prompt，对比基座模型和微调后模型。
