"""03-lora/train.py — LoRA 微调 Qwen2.5-0.5B-Instruct"""
import subprocess, sys

cmd = [
    sys.executable, "-m", "mlx_lm", "lora",
    "--model", "Qwen/Qwen2.5-0.5B-Instruct",
    "--train",
    "--data", "data",
    "--fine-tune-type", "lora",
    "--num-layers", "16",
    "--batch-size", "2",
    "--iters", "200",
    "--learning-rate", "1e-4",
    "--steps-per-report", "20",
    "--steps-per-eval", "100",
    "--save-every", "100",
    "--max-seq-length", "2048",
    "--adapter-path", "adapters/lora",
    "--mask-prompt",
]

print(" ".join(cmd))
print()
subprocess.run(cmd, check=True)
