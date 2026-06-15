"""打乱已有 RL JSONL 数据集，并原地覆盖写回。"""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def shuffle_jsonl(path: Path, seed: int) -> int:
    """打乱单个 JSONL 文件，返回记录数。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    rng = random.Random(seed)
    rng.shuffle(lines)
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="打乱已有 RL JSONL 数据集并覆盖写出")
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        default=[Path("data/rl_train.json"), Path("data/rl_val.json")],
        help="要打乱的 JSONL 文件，默认 data/rl_train.json data/rl_val.json",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    args = parser.parse_args()

    for i, path in enumerate(args.files):
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        count = shuffle_jsonl(path, args.seed + i)
        print(f"shuffled {count} records: {path}")


if __name__ == "__main__":
    main()
