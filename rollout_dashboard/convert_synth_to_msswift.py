"""
convert_synth_to_msswift.py — 把 OpenAI 风格的 synth jsonl 转成 ms-swift 原生 agent 格式

旧版 synthesize_data.py 输出的格式：
    {"role": "assistant", "content": "<think>...</think>", "tool_calls": [{...}]}
    {"role": "tool", "tool_call_id": "...", "content": "..."}

ms-swift MessagesPreprocessor 不认 OpenAI 的 `tool_calls` 字段，会静默丢弃。
正确格式：每个 tool_call 一条独立 message，role 是 "tool_call"：

    {"role": "assistant", "content": "<think>...</think>"}    ← 只放 thinking
    {"role": "tool_call", "content": "{\\"name\\":...,\\"arguments\\":{...}}"}  ← 每调一条
    {"role": "tool_call", "content": "{...}"}
    {"role": "tool", "content": "..."}                         ← tool ≡ tool_response

训练时务必加 `--agent_template qwen3_5`（或 hermes / qwen_en 等），
ms-swift 才会按目标模型的 native 格式渲染 tool_call。

Usage:
    python convert_synth_to_msswift.py \\
        -i /data/data/synth_grpo-192607_150_20260518_025912.jsonl \\
        -o /data/data/synth_grpo-192607_150_msswift.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_args(raw) -> dict:
    """tool_call.function.arguments 兼容 string 或 dict 输入，统一返回 dict。"""
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def convert_record(rec: dict) -> tuple[dict, int]:
    """转换一条记录，返回 (转换后记录, 拆出的 tool_call 数)。"""
    new_messages: list[dict] = []
    n_tc = 0

    for m in rec.get("messages", []):
        role = m.get("role")

        if role == "assistant":
            content = (m.get("content") or "").strip()
            tool_calls = m.get("tool_calls") or []

            # assistant 的 thinking / 文本部分（如果有）
            if content:
                new_messages.append({"role": "assistant", "content": content})

            # 每个 tool_call 拆成独立 message
            for tc in tool_calls:
                fn = tc.get("function", {}) or {}
                name = fn.get("name", "")
                args = _parse_args(fn.get("arguments"))
                tc_content = json.dumps(
                    {"name": name, "arguments": args}, ensure_ascii=False
                )
                new_messages.append({"role": "tool_call", "content": tc_content})
                n_tc += 1

        elif role == "tool":
            # ms-swift 文档明确 tool ≡ tool_response。保留为 "tool" 即可。
            # tool_call_id 是 OpenAI 字段，ms-swift 用不到，丢掉。
            new_messages.append({
                "role": "tool",
                "content": m.get("content", ""),
            })

        else:
            # system / user / 其它，原样保留（剥掉 OpenAI 专有字段）
            new_messages.append({
                k: v for k, v in m.items()
                if k not in ("tool_call_id",)
            })

    rec["messages"] = new_messages
    return rec, n_tc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-i", "--input", required=True,
        help="OpenAI 风格 synth jsonl 路径",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="输出路径（默认: <input_stem>_msswift.jsonl）",
    )
    parser.add_argument(
        "--preview", type=int, default=12,
        help="转换完后预览第一条记录前 N 条 message 的 role",
    )
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"输入文件不存在: {src}")

    dst = Path(args.output) if args.output else src.with_name(f"{src.stem}_msswift.jsonl")
    dst.parent.mkdir(parents=True, exist_ok=True)

    n_lines = 0
    n_tc_total = 0
    n_drop_empty = 0
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  跳过 (JSON 解析失败): {e}", file=sys.stderr)
                continue

            rec, n_tc = convert_record(rec)
            n_lines += 1
            n_tc_total += n_tc

            # 没有任何 tool_call 的样本对训练 tool-calling 没价值，但保留也无害
            if n_tc == 0:
                n_drop_empty += 1

            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"✓ 写入 {dst}")
    print(f"  样本数      : {n_lines}")
    print(f"  其中无 tool_call: {n_drop_empty}")
    print(f"  累计 tool_call : {n_tc_total}")
    print()

    # 预览第一条
    with open(dst, encoding="utf-8") as f:
        sample = json.loads(f.readline())
    roles = [m["role"] for m in sample.get("messages", [])]
    print(f"第一条记录 message 角色序列（前 {args.preview} 条）:")
    print(f"  {roles[:args.preview]}")

    # 抽一个 tool_call message 看 content
    for m in sample.get("messages", []):
        if m["role"] == "tool_call":
            print()
            print(f"示例 tool_call.content (JSON 字符串):")
            print(f"  {m['content'][:300]}")
            break


if __name__ == "__main__":
    main()
