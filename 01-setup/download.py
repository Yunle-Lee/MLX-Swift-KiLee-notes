"""01-setup/download.py — 下载 Qwen2.5-0.5B-Instruct

模型会自动缓存到 ~/.cache/huggingface/hub/
不需要手动导出，直接用 mlx_lm.load(MODEL) 即可加载
"""
from mlx_lm import load

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

print(f"下载 {MODEL} ...")
model, tokenizer = load(MODEL)
print(f"完成! 模型已缓存")
print(f"参数量: {sum(p.size for p in model.parameters()):,}")
