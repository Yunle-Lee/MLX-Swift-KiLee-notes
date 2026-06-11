"""05-eval/eval.py — 评估微调效果

对比三个模型:
  1. 基座 (原始)
  2. LoRA (第三章产出)
  3. 全量 (第四章产出)
"""
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TEST_PROMPTS = [
    "什么是机器学习？",
    "Python 中列表和元组有什么区别？",
    "如何提高代码可读性？",
    "解释一下 RESTful API",
    "什么是 Git？",
]


def ask(model, tokenizer, question):
    messages = [{"role": "user", "content": question}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=128, sampler=make_sampler(temp=0.7))


print("=" * 60)
print("评估: 基座 / LoRA / 全量微调")
print("=" * 60)

variants = [
    ("基座", None),
    ("LoRA", "adapters/lora"),
    ("全量", "adapters/full"),
]

for name, path in variants:
    print(f"\n{'='*20} {name} {'='*20}")
    model, tokenizer = load(MODEL, adapter_path=path)
    for q in TEST_PROMPTS:
        a = ask(model, tokenizer, q)
        print(f"\nQ: {q}")
        print(f"A: {a[:200]}...")
