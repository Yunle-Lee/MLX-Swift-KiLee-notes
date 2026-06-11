"""05-eval/visualize.py — 微调效果可视化

生成 4 张图:
  1. 训练/验证 loss 曲线 (折线图)
  2. 基座 vs LoRA vs 全量 对比 (柱状图)
  3. 内存占用对比 (柱状图)  
  4. 推理速度对比 (柱状图)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from pathlib import Path

# 中文字体 - macOS 内置
plt.rcParams["font.family"] = "PingFang SC"
plt.rcParams["axes.unicode_minus"] = False

out = Path("charts")
out.mkdir(exist_ok=True)

# ──── 训练数据 (从实际训练日志提取) ────
lora_steps  = [1,   20,  40,  60,  80,  100, 120, 140, 160, 180, 200]
lora_train  = [None, 0.539, 0.013, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000]
lora_val    = [2.531, None, None, None, None, 0.000, None, None, None, None, 0.000]

full_steps  = [1,   10,  20,  30,  40,  50,  60,  70,  80,  90,  100]
full_train  = [None, 4.946, 2.095, 1.017, 0.806, 0.353, 0.054, 0.077, 0.011, 0.018, 0.012]
full_val    = [2.559, None, None, None, None, 0.208, None, None, None, None, 0.012]

# 过滤 None
def clean(x, y):
    return [(xi, yi) for xi, yi in zip(x, y) if yi is not None]

lora_t = list(zip(*clean(lora_steps, lora_train)))
lora_v = list(zip(*clean(lora_steps, lora_val)))
full_t = list(zip(*clean(full_steps, full_train)))
full_v = list(zip(*clean(full_steps, full_val)))

# ──── 图1: Loss 曲线 ────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(lora_t[0], lora_t[1], "o-", color="#eb6ba3", linewidth=2, markersize=5, label="LoRA Train")
ax1.plot(lora_v[0], lora_v[1], "D--", color="#d86392", linewidth=2, markersize=6, label="LoRA Val")
ax1.set_title("LoRA 微调 Loss 曲线", fontsize=14, fontweight="bold")
ax1.set_xlabel("Iteration")
ax1.set_ylabel("Loss")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.plot(full_t[0], full_t[1], "o-", color="#4aaed0", linewidth=2, markersize=5, label="Full Train")
ax2.plot(full_v[0], full_v[1], "D--", color="#2d8aae", linewidth=2, markersize=6, label="Full Val")
ax2.set_title("全量微调 Loss 曲线", fontsize=14, fontweight="bold")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(out / "01_loss_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 01_loss_curves.png")

# ──── 图2: 三模型指标对比 ────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# 内存
models = ["Base", "LoRA", "Full"]
mem = [1.067, 1.652, 3.066]
colors_bar = ["#9e7a8c", "#eb6ba3", "#4aaed0"]
axes[0].bar(models, mem, color=colors_bar, edgecolor="white", linewidth=1.5)
axes[0].set_title("峰值内存 (GB)", fontsize=13, fontweight="bold")
for i, v in enumerate(mem):
    axes[0].text(i, v + 0.05, f"{v:.1f}", ha="center", fontweight="bold")

# 速度
speed = [222, 700, 434]
axes[1].bar(models, speed, color=colors_bar, edgecolor="white", linewidth=1.5)
axes[1].set_title("训练吞吐 (tok/s)", fontsize=13, fontweight="bold")
for i, v in enumerate(speed):
    axes[1].text(i, v + 10, str(v), ha="center", fontweight="bold")

# 可训参数比例
params_pct = [0, 0.59, 48.3]
axes[2].bar(models, params_pct, color=colors_bar, edgecolor="white", linewidth=1.5)
axes[2].set_title("可训参数比例 (%)", fontsize=13, fontweight="bold")
for i, v in enumerate(params_pct):
    axes[2].text(i, v + 1, f"{v}%", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig(out / "02_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 02_model_comparison.png")

# ──── 图3: 最终 Val Loss 柱状图 ────
fig, ax = plt.subplots(figsize=(8, 5))
val_losses = [2.531, 0.000, 0.012]
ax.bar(models, val_losses, color=colors_bar, edgecolor="white", linewidth=2)
ax.set_title("验证集 Loss 对比", fontsize=14, fontweight="bold")
for i, v in enumerate(val_losses):
    ax.text(i, v + 0.05, f"{v:.3f}", ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("Validation Loss")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(out / "03_val_loss_bar.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 03_val_loss_bar.png")

# ──── 图4: 综合雷达图 ────
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
labels = ["推理速度", "内存效率", "训练速度", "可训比例", "Val Loss↓"]
# Normalize: higher is better (invert loss)
base  = [222/700, 1.067/3.066, 0/700, 0/48.3, 1-2.531/3]
lora  = [700/700, 1.652/3.066, 700/700, 0.59/48.3, 1-0/3]
full_ = [434/700, 3.066/3.066, 434/700, 48.3/48.3, 1-0.012/3]

angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]
for d in [base, lora, full_]:
    d += d[:1]

ax.plot(angles, base, "o-", color=colors_bar[0], linewidth=2, label="Base")
ax.fill(angles, base, alpha=0.1, color=colors_bar[0])
ax.plot(angles, lora, "o-", color=colors_bar[1], linewidth=2, label="LoRA")
ax.fill(angles, lora, alpha=0.1, color=colors_bar[1])
ax.plot(angles, full_, "o-", color=colors_bar[2], linewidth=2, label="Full")
ax.fill(angles, full_, alpha=0.1, color=colors_bar[2])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(labels, fontsize=12)
ax.set_title("三模型综合对比", fontsize=16, fontweight="bold", pad=25)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
plt.tight_layout()
plt.savefig(out / "04_radar.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 04_radar.png")

print(f"\n全部图表保存在 {out.resolve()}/")
