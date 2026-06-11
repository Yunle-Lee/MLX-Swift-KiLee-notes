"""02-data/generate_data.py — 生成示例训练数据

使用 alpaca-chinese 风格构造 1000 条中文指令数据。
如果你有自己的数据，替换 DATA 部分即可。
"""
import json
from pathlib import Path

# ============================================================
# 这里放你的训练数据 —— 每项是 (问题, 回答)
# 示例: 通用中文助手场景
# ============================================================

SEEDS = [
    ("什么是机器学习？", "机器学习是人工智能的一个分支，它让计算机通过数据学习规律，而不是依靠人工编写的规则。常见应用包括推荐系统、图像识别和自然语言处理。"),
    ("Python 中的列表和元组有什么区别？", "列表用方括号 [] 定义，可以修改；元组用圆括号 () 定义，创建后不可修改。列表适合动态数据，元组适合固定配置。"),
    ("什么是 Git？", "Git 是一个分布式版本控制系统，用于跟踪文件的变化，协调多人协作。它可以记录每次修改、回滚到历史版本，是现代软件开发的基础工具。"),
    ("解释一下 RESTful API", "RESTful API 是一种基于 HTTP 协议的接口设计风格。它用 URL 表示资源，用 GET/POST/PUT/DELETE 表示操作，特点是无状态、统一接口。"),
    ("如何提高代码可读性？", "1) 使用有意义的变量名；2) 函数保持短小，一个函数只做一件事；3) 添加必要的注释；4) 保持一致的代码风格；5) 避免过深的嵌套。"),
    # TODO: 替换为你自己的数据
]

TEMPLATES = [
    "请问{question}",
    "{question}，能帮我解释一下吗？",
    "我想了解：{question}",
    "帮我讲讲{question}",
    "请简单说明一下：{question}",
]


def expand_data(seeds, target=1000):
    """通过模板变量扩展数据到目标数量"""
    data = []
    for i in range(target):
        q, a = seeds[i % len(seeds)]
        # 轮换模板增加多样性
        tmpl = TEMPLATES[i % len(TEMPLATES)]
        question = tmpl.format(question=q)
        data.append({
            "messages": [
                {"role": "user", "content": question},
                {"role": "assistant", "content": a},
            ]
        })
    return data


def main():
    data = expand_data(SEEDS, target=1000)

    # 切分 train/valid (9:1)
    split = int(len(data) * 0.9)
    train_data = data[:split]
    valid_data = data[split:]

    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)

    # 训练集
    with open(out_dir / "train.jsonl", "w") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 验证集
    with open(out_dir / "valid.jsonl", "w") as f:
        for item in valid_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"训练数据: {len(train_data)} 条 -> data/train.jsonl")
    print(f"验证数据: {len(valid_data)} 条 -> data/valid.jsonl")
    print("\n示例:")
    print(json.dumps(train_data[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
