"""04-full-finetune/train.py — 全量微调 Qwen2.5-0.5B-Instruct

LoRA vs 全量微调对比:
  LoRA:        只训 A×B (0.1% 参数), 快但上限低
  全量微调:    所有参数都更新, 慢但效果好
"""
import time
from mlx_lm import load, finetune


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA = "data"
OUTPUT = "adapters/full"

print(f"加载基座模型: {MODEL}")
model, tokenizer = load(MODEL)

t0 = time.time()

finetune.train(
    model=model,
    tokenizer=tokenizer,
    train_data=f"{DATA}/train.jsonl",
    valid_data=f"{DATA}/valid.jsonl",
    output_path=OUTPUT,
    learning_rate=5e-5,       # 全量微调 lr 要更小
    batch_size=1,              # 全量微调 batch=1 省内存
    iters=100,                 # 全量微调收敛快, iter 可少
    steps_per_report=10,
    steps_per_eval=50,
    save_every=50,
    max_seq_length=2048,
    grad_checkpoint=True,      # 省内存
)

elapsed = time.time() - t0
print(f"\n完成! 耗时 {elapsed/60:.1f} 分钟")
print(f"模型保存在: {OUTPUT}/")
