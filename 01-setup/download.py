"""01-setup/download.py — 下载 Qwen2.5-0.5B-Instruct 并导出"""
from mlx_lm import load
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT = Path("models/qwen2.5-0.5b-instruct")

print(f"下载 {MODEL} ...")
model, tokenizer = load(MODEL)

OUTPUT.mkdir(parents=True, exist_ok=True)

# 导出权重到本地
from mlx_lm.utils import save_config
save_config(str(OUTPUT), model.config_dict)

# 用 transformers 的 save_pretrained 导出 safetensors
tokenizer.save_pretrained(str(OUTPUT))
print(f"已保存到 {OUTPUT.resolve()}")
