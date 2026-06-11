"""01-setup/check_env.py — 检查 MLX 环境和硬件信息"""
import mlx.core as mx
import sys

print("=" * 50)
print("MLX 环境检查")
print("=" * 50)

print(f"  Python:       {sys.version.split()[0]}")
print(f"  MLX:          {mx.__version__}")
print(f"  Device:       {mx.default_device()}")
print(f"  Metal GPU:    {mx.metal.is_available()}")
print(f"  GPU memory:   {mx.get_active_memory() / 1e9:.1f} GB")
print(f"  Arch:         {mx.metal.device_info()['architecture']}")

# GPU compute test
a = mx.ones((1000, 1000))
b = mx.ones((1000, 1000))
mx.eval(a @ b)
print(f"  Compute test: OK")
print()
