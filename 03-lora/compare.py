"""03-lora/compare.py — 对比基座模型 vs LoRA 微调后"""
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = "adapters/lora"

PROMPTS = [
    "什么是机器学习？请用两句话简单解释。",
    "Python 中列表和元组有什么区别？",
    "如何提高代码的可读性？",
]

print("=" * 60)
print("基座模型 vs LoRA 微调后")
print("=" * 60)

# 基座模型
print("\n\n>>> 基座模型 <<<")
model, tokenizer = load(MODEL)
for p in PROMPTS:
    messages = [{"role": "user", "content": p}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    response = generate(model, tokenizer, prompt=prompt, max_tokens=80, sampler=make_sampler(temp=0.7))
    print(f"\nQ: {p}")
    print(f"A: {response}")

# LoRA 微调后
print("\n\n>>> LoRA 微调后 <<<")
model, tokenizer = load(MODEL, adapter_path=ADAPTER)
for p in PROMPTS:
    messages = [{"role": "user", "content": p}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    response = generate(model, tokenizer, prompt=prompt, max_tokens=80, sampler=make_sampler(temp=0.7))
    print(f"\nQ: {p}")
    print(f"A: {response}")
