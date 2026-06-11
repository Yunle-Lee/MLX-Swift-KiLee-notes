"""06-quantize/quantize.py — 模型量化 (4-bit / 8-bit)

量化效果:
  4-bit: 模型缩小 ~4x, 速度提升 ~2x, 质量轻微下降
  8-bit: 模型缩小 ~2x, 速度几乎不变, 质量几乎无损
"""
from mlx_lm import load, convert

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

print("量化模型...")
for bits in [8, 4]:
    output = f"adapters/full-q{bits}bit"

    # 如果有全量微调就用它，否则用量化基座
    try:
        model, tokenizer = load("adapters/full")
        source = "adapters/full"
        print(f"\n[全量微调模型] → {bits}-bit")
    except:
        model, tokenizer = load(MODEL)
        source = MODEL
        print(f"\n[基座模型] → {bits}-bit")

    convert(
        source,
        q_group_size=64,
        q_bits=bits,
        output_path=output,
    )

    import os
    size = sum(
        os.path.getsize(os.path.join(output, f))
        for f in os.listdir(output)
        if f.endswith(".safetensors")
    )
    print(f"  大小: {size/1e6:.1f} MB")
    print(f"  保存在: {output}/")
