"""03-lora/train.py — LoRA 微调 Qwen2.5-0.5B-Instruct"""
import time
from mlx_lm import load, lora


MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DATA = "data"
ADAPTER = "adapters/lora"

print(f"加载基座模型: {MODEL}")
model, tokenizer = load(MODEL)

print(f"\n训练数据: {DATA}/train.jsonl")
print(f"验证数据: {DATA}/valid.jsonl")

print("\nLoRA 配置:")
print(f"  rank = 8")
print(f"  alpha = 16")
print(f"  learning_rate = 1e-4")
print(f"  batch_size = 2")
print(f"  iters = 200")
print()

t0 = time.time()

lora.train(
    model=model,
    tokenizer=tokenizer,
    train_data=f"{DATA}/train.jsonl",
    valid_data=f"{DATA}/valid.jsonl",
    adapter_path=ADAPTER,
    lora_layers=16,          # 对前 16 层做 LoRA
    lora_rank=8,
    lora_alpha=16,
    learning_rate=1e-4,
    batch_size=2,
    iters=200,
    steps_per_report=20,
    steps_per_eval=50,
    save_every=100,
    max_seq_length=2048,
)

elapsed = time.time() - t0
print(f"\n完成! 耗时 {elapsed/60:.1f} 分钟")
print(f"Adapter 权重保存在: {ADAPTER}/")
