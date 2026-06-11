"""07-inference/server.py — 启动推理服务

一行命令启动 OpenAI 兼容 API:
  python 07-inference/server.py

然后:
  curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}]}'
"""
import subprocess
import sys

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = "adapters/lora"  # 改为 None 用基座, "adapters/full" 用全量

print(f"模型: {MODEL}")
print(f"Adapter: {ADAPTER or '无 (基座)'}")
print(f"API: http://localhost:8080/v1")
print()

cmd = [
    sys.executable, "-m", "mlx_lm.server",
    "--model", MODEL,
    "--port", "8080",
]
if ADAPTER:
    cmd += ["--adapter-path", ADAPTER]

subprocess.run(cmd)
