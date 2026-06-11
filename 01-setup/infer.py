"""01-setup/infer.py — 基座模型首次推理"""
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "什么是机器学习？请用两句话简单解释。"

print(f"加载 {MODEL} ...")
model, tokenizer = load(MODEL)

messages = [{"role": "user", "content": PROMPT}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print(f"\n用户: {PROMPT}\n")
print("基座模型: ", end="", flush=True)

response = generate(
    model, tokenizer,
    prompt=prompt,
    max_tokens=128,
    sampler=make_sampler(temp=0.7),
    verbose=True,
)

print()
