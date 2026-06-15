"""
synthesize_data.py — 单日交易数据合成（独立实现，不复用 backtest_cli）

用微调后的模型通过 vLLM OpenAI 兼容 endpoint，在指定时间窗内逐日合成
单日交易 episode。只有同时满足以下条件的样本会被写入：

1. function calling 行为正常（JSON 可解析、工具名合法、必填字段齐全、
   TakeAction 的 type/symbol/amount 合规）
2. 以 `TakeAction(type="stop")` 主动结束
3. 当日 NAV 收益严格大于 0

# 输出格式（ms-swift 原生 agent 格式）

每行：
    {
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user",   "content": "..."},
        {"role": "assistant", "content": "<think>...</think>"},      # 只放 thinking/pre-call 文本
        {"role": "tool_call", "content": "{\"name\":...,\"arguments\":{...}}"},  # 每个调用一条
        {"role": "tool_call", "content": "{...}"},
        {"role": "tool", "content": "..."},                           # tool ≡ tool_response
        ...
        {"role": "assistant", "content": "<think>...</think>"},
        {"role": "tool_call", "content": "{...}"},
        ...
      ],
      "tools": "<JSON string of tool schemas>",
      "_meta": {"date": "...", "sample_idx": N}   # 训练时可丢弃
    }

# 训练命令必须带 --agent_template qwen3_5（或 hermes/qwen_en 等），否则
# ms-swift 不会渲染 tool_call 消息。qwen3_5 对应 Qwen3.5 native XML 格式
# <tool_call><function=name><parameter=k>v</parameter></function></tool_call>。

# 历史教训：早期版本用 OpenAI 风格 (assistant 消息带 tool_calls 字段)，
# ms-swift 的 MessagesPreprocessor 静默忽略该字段，导致模型只学到
# <think>...</think> 立即 <|im_end|>，完全不输出工具调用。

vLLM 返回的 reasoning_content（若有）会被合并回 assistant content 的
<think>…</think> 块中，使训练数据与推理时模型自然输出格式一致。

# 批量与并发

- `--target-kept N` ：以"保留 N 条"为目标，自动多采（按 task_multiplier 估
  算总任务数），达到 N 条后立即停止剩余 worker。
- `--total-tasks N` ：精确跑 N 个 rollout（不论保留率）。
- 未指定时回落到 `samples_per_day × len(trading_dates)`。
- `--max-workers` 控制对 vLLM 的并发请求数（默认 16）。vLLM 自身可处理高
  并发，瓶颈一般在 Qlib 数据访问；遇到 Qlib 竞态时降到 1。

Usage:
    cd rollout_dashboard && uv run python synthesize_data.py \
        --base-url http://localhost:8000/v1 \
        --start-date 2025-01-01 --end-date 2025-06-30 \
        --target-kept 10000 --max-workers 32 \
        -o ../data/synth_trajectories.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import threading
import time
import types as _types
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))


# ---------------------------------------------------------------------------
# verl mock — trading_tools.py 顶层 import verl，CLI 环境无需训练侧依赖
# ---------------------------------------------------------------------------

def _install_verl_stubs() -> None:
    verl = _types.ModuleType("verl")
    tools = _types.ModuleType("verl.tools")
    base = _types.ModuleType("verl.tools.base_tool")
    schemas = _types.ModuleType("verl.tools.schemas")

    class _Stub:
        def __init__(self, *a: object, **kw: object) -> None: ...

    base.BaseTool = _Stub  # type: ignore[attr-defined]
    base.OpenAIFunctionToolSchema = _Stub  # type: ignore[attr-defined]
    schemas.ToolResponse = _Stub  # type: ignore[attr-defined]
    verl.tools = tools  # type: ignore[attr-defined]
    tools.base_tool = base  # type: ignore[attr-defined]
    tools.schemas = schemas  # type: ignore[attr-defined]
    for name, mod in [
        ("verl", verl), ("verl.tools", tools),
        ("verl.tools.base_tool", base), ("verl.tools.schemas", schemas),
    ]:
        sys.modules.setdefault(name, mod)


_install_verl_stubs()


# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

import openai  # noqa: E402
from transformers.utils import get_json_schema  # type: ignore[import-untyped]  # noqa: E402

from core import (  # noqa: E402
    EnvConfig,
    Portfolio,
    format_observation,
    get_current_price,
    get_prev_close,
    update_portfolio_prices,
)
from trading_tools import (  # noqa: E402
    ComputeAlphaFactorTool,
    GetMacroIndicatorsTool,
    GetPriceDataTool,
)
from market_state import MarketStateCalculator  # noqa: E402
from train_data_config import (  # noqa: E402
    DEFAULT_UNIVERSE,
    END_DATE,
    INITIAL_CASH,
    START_DATE,
)
from gen_rl_dataset import (  # noqa: E402
    format_user_message,
    generate_initial_positions,
    get_open_prices_bulk,
    render_daily_system_prompt,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("synth")


# ---------------------------------------------------------------------------
# Tools schema  (与训练侧 trading_tools 完全对齐，从函数签名自动生成)
# ---------------------------------------------------------------------------

_VALID_ACTION_TYPES = {"buy", "sell", "stop"}


def _take_action_stub(
    type: str, symbol: str = "", amount: int = 0, reasoning: str = ""
) -> str:
    """Execute a trading decision: buy, sell, or stop.

    Args:
        type: Action type (choices: ["buy", "sell", "stop"])
        symbol: Stock code, required for buy/sell
        amount: Number of shares, must be a multiple of 100, required for buy/sell
        reasoning: Explanation for the trading decision
    """
    return ""


def _build_tools_schema() -> list[dict]:
    schemas: list[dict] = []
    for fn in (
        GetPriceDataTool.get_price_data,
        GetMacroIndicatorsTool.get_macro_indicators,
        ComputeAlphaFactorTool.compute_alpha_factor,
    ):
        schema = get_json_schema(fn)
        params = schema["function"]["parameters"]
        params["properties"].pop("current_date", None)
        if "required" in params:
            params["required"] = [r for r in params["required"] if r != "current_date"]
        schemas.append(schema)

    ta = get_json_schema(_take_action_stub)
    ta["function"]["name"] = "TakeAction"
    schemas.append(ta)
    return schemas


TOOLS_SCHEMA: list[dict] = _build_tools_schema()
_VALID_TOOL_NAMES: set[str] = {s["function"]["name"] for s in TOOLS_SCHEMA}
_REQUIRED_BY_TOOL: dict[str, list[str]] = {
    s["function"]["name"]: list(s["function"]["parameters"].get("required", []))
    for s in TOOLS_SCHEMA
}


# ---------------------------------------------------------------------------
# Function-calling 校验
# ---------------------------------------------------------------------------


class FunctionCallError(Exception):
    """模型 function calling 输出不合法。"""


def _validate_tool_call(name: str, args: Any) -> None:
    if name not in _VALID_TOOL_NAMES:
        raise FunctionCallError(f"未知工具: {name!r}")
    if not isinstance(args, dict):
        raise FunctionCallError(f"{name} 参数不是 dict: {type(args).__name__}")

    for req in _REQUIRED_BY_TOOL.get(name, []):
        if req not in args or args[req] in (None, "", []):
            raise FunctionCallError(f"{name} 缺少必填字段 {req}")

    if name == "TakeAction":
        action = args.get("type")
        if action not in _VALID_ACTION_TYPES:
            raise FunctionCallError(f"非法 action_type: {action!r}")
        if action in ("buy", "sell"):
            if not args.get("symbol"):
                raise FunctionCallError(f"{action} 缺少 symbol")
            amount = args.get("amount")
            if not isinstance(amount, int) or amount <= 0 or amount % 100 != 0:
                raise FunctionCallError(f"{action} amount 非法: {amount!r}")
    else:
        # 数据工具的 symbols 参数必须是 list
        if name == "compute_alpha_factor":
            if not isinstance(args.get("symbols"), list) or not args["symbols"]:
                raise FunctionCallError("compute_alpha_factor.symbols 必须为非空 list")


# ---------------------------------------------------------------------------
# 数据工具分发
# ---------------------------------------------------------------------------


def _execute_data_tool(name: str, args: dict, current_date: str) -> str:
    try:
        if name == "get_price_data":
            return GetPriceDataTool.get_price_data(
                current_date,
                symbol=args["symbol"],
                period=args.get("period", "5d"),
                indicators=args.get("indicators", []),
            )
        if name == "get_macro_indicators":
            return GetMacroIndicatorsTool.get_macro_indicators(
                current_date,
                index=args.get("index", "SH000300"),
                period=args.get("period", "20d"),
            )
        if name == "compute_alpha_factor":
            return ComputeAlphaFactorTool.compute_alpha_factor(
                current_date,
                expression=args["expression"],
                symbols=args["symbols"],
                period=args.get("period", "60d"),
            )
    except Exception as e:
        return f"[错误] {name} 执行失败: {e}"
    return f"[错误] 未实现工具: {name}"


# ---------------------------------------------------------------------------
# 单日 episode 结果
# ---------------------------------------------------------------------------


@dataclass
class EpisodeOutput:
    messages: list[dict]
    ended_with_stop: bool
    daily_return: float
    n_turns: int
    n_trades: int
    skip_reason: str | None  # None=保留


# ---------------------------------------------------------------------------
# 单日 rollout
# ---------------------------------------------------------------------------


def run_single_day(
    *,
    client: openai.OpenAI,
    model_name: str,
    date: str,
    universe: list[str],
    initial_cash: float,
    initial_positions: list[dict],
    macro_text: str,
    temperature: float,
    max_turns: int,
    calendar: list[str],
    api_retries: int = 3,
) -> EpisodeOutput:
    """单日 rollout。结束/异常情况都通过 skip_reason 标记，由调用方决定剔除。"""
    env_cfg = EnvConfig()
    portfolio = Portfolio(
        initial_cash=initial_cash,
        open_cost=env_cfg.open_cost,
        close_cost=env_cfg.close_cost,
        min_cost=env_cfg.min_cost,
        slippage_rate=env_cfg.slippage_rate,
    )

    # 初始持仓的 buy_date 设为上一交易日，允许当日卖出
    try:
        t_idx = calendar.index(date)
        prev_date = calendar[t_idx - 1] if t_idx > 0 else date
    except ValueError:
        prev_date = date
    for p in initial_positions:
        portfolio.add_initial_position(p["symbol"], p["shares"], p["price"], prev_date)

    nav_before = portfolio.get_nav()

    system_prompt = render_daily_system_prompt(universe, macro_text)
    positions_view = [
        {"symbol": sym, "shares": pos.shares, "price": pos.cost_basis}
        for sym, pos in portfolio.positions.items()
    ]
    user_msg = format_user_message(date, positions_view, portfolio.cash, initial_cash)
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]

    actions_done = 0
    max_actions = len(universe) if universe else env_cfg.max_actions_per_day
    ended_with_stop = False
    n_trades = 0

    def _finalize(reason: str | None, turns: int) -> EpisodeOutput:
        if reason != "non_positive_return":
            # 还未做收盘价更新时补一次（stop 分支会自行更新）
            try:
                update_portfolio_prices(portfolio, date)
            except Exception:
                pass
        nav_after = portfolio.get_nav()
        daily_return = nav_after / nav_before - 1 if nav_before > 0 else 0.0
        final_reason = reason
        if final_reason is None:
            if not ended_with_stop:
                final_reason = "no_stop_action"
            elif daily_return <= 0:
                final_reason = "non_positive_return"
        return EpisodeOutput(
            messages=messages,
            ended_with_stop=ended_with_stop,
            daily_return=daily_return,
            n_turns=turns,
            n_trades=n_trades,
            skip_reason=final_reason,
        )

    for turn_idx in range(1, max_turns + 1):
        # ---- LLM 调用（含简单重试） ----
        response = None
        last_err: Exception | None = None
        for attempt in range(1, api_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                    temperature=temperature,
                    top_p=0.95,
                    presence_penalty=1.5,
                    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
                )
                break
            except Exception as e:
                last_err = e
                logger.warning(
                    f"[{date}] API 失败 (attempt {attempt}/{api_retries}): {e}"
                )
                if attempt < api_retries:
                    time.sleep(2 * attempt)

        if response is None:
            return _finalize(f"api_error:{last_err!s}", turn_idx - 1)

        assistant_msg = response.choices[0].message
        raw_content = assistant_msg.content or ""

        # vLLM/SGLang 把 <think>…</think> 拆到 reasoning_content 时，
        # 合并回 content 以保证训练数据与推理输出格式一致
        reasoning = (
            getattr(assistant_msg, "reasoning_content", None)
            or getattr(assistant_msg, "reasoning", None)
        )
        if reasoning and "<think>" not in raw_content:
            raw_content = (
                f"<think>\n{reasoning.strip()}\n</think>\n\n{raw_content.lstrip()}"
            )

        # ---- 没有 tool_calls 直接终止 ----
        if not assistant_msg.tool_calls:
            messages.append({"role": "assistant", "content": raw_content})
            return _finalize("no_tool_call", turn_idx)

        # ---- 记录 assistant turn (ms-swift 格式) ----
        # ms-swift 的 MessagesPreprocessor 不识别 OpenAI 风格的 `tool_calls` 字段，
        # 它把 tool_calls 作为独立的 `{"role": "tool_call", "content": "..."}` 消息处理。
        # 配合训练参数 `--agent_template qwen3_5` 会自动渲染成 Qwen3.5 native XML 格式。
        # arguments 字段必须是 dict (非 JSON string)。
        def _parse_args(raw: str | None) -> dict:
            if not raw:
                return {}
            try:
                v = json.loads(raw)
                return v if isinstance(v, dict) else {}
            except json.JSONDecodeError:
                return {}

        # 单独一条 assistant 消息放 thinking / pre-call 文本（如果有）
        if raw_content.strip():
            messages.append({"role": "assistant", "content": raw_content})
        # 每个 tool_call 作为独立 message
        for tc in assistant_msg.tool_calls:
            tc_content = json.dumps(
                {"name": tc.function.name, "arguments": _parse_args(tc.function.arguments)},
                ensure_ascii=False,
            )
            messages.append({"role": "tool_call", "content": tc_content})

        # ---- 顺序执行 tool_calls ----
        for tc in assistant_msg.tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 1) JSON 可解析
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as e:
                return _finalize(f"function_call_invalid:json:{name}:{e!s}", turn_idx)

            # 2) schema 校验
            try:
                _validate_tool_call(name, args)
            except FunctionCallError as e:
                return _finalize(f"function_call_invalid:{e!s}", turn_idx)

            # 3) 执行
            if name == "TakeAction":
                action_type = args["type"]
                result_text = ""

                if action_type in ("buy", "sell"):
                    sym = args["symbol"]
                    amount = args["amount"]
                    price = get_current_price(sym, date)
                    if price is None:
                        result_text = f"[错误] 无法获取 {sym} 当前价格"
                    else:
                        prev_close = get_prev_close(sym, date)
                        record = portfolio.execute_trade(
                            symbol=sym,
                            direction=action_type,
                            shares=amount,
                            current_price=price,
                            prev_close=prev_close or price,
                            current_date=date,
                        )
                        if record is not None:
                            record.reasoning = args.get("reasoning", "")
                            n_trades += 1
                    actions_done += 1
                elif action_type == "stop":
                    ended_with_stop = True

                local_done = ended_with_stop or actions_done >= max_actions
                if local_done:
                    update_portfolio_prices(portfolio, date)

                obs_text = format_observation(
                    portfolio=portfolio,
                    current_date=date,
                    universe=universe,
                    actions_this_day=actions_done,
                    max_actions_per_day=max_actions,
                    done=local_done,
                )
                content = (result_text + "\n\n" + obs_text).strip() if result_text else obs_text
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": content,
                })

                if local_done:
                    return _finalize(None, turn_idx)
            else:
                result_text = _execute_data_tool(name, args, date)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_text,
                })

    # 跑满 max_turns 仍未 stop
    return _finalize("max_turns_no_stop", max_turns)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="单日交易数据合成（vLLM OpenAI endpoint）")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="empty")
    parser.add_argument("--model", default=None, help="模型名；留空则取服务端第一个")
    parser.add_argument("--start-date", default=START_DATE)
    parser.add_argument("--end-date", default=END_DATE)
    parser.add_argument("--universe", nargs="+", default=None,
                        help=f"默认 {DEFAULT_UNIVERSE}")
    parser.add_argument("--initial-cash", type=float, default=INITIAL_CASH)
    parser.add_argument("--max-position-value", type=float, default=400_000.0)
    parser.add_argument("--samples-per-day", type=int, default=4,
                        help="同一交易日做多少次独立随机初始持仓 rollout "
                             "(--target-kept / --total-tasks 指定时此项被忽略)")
    parser.add_argument("--target-kept", type=int, default=None,
                        help="目标保留条数；达到后自动停止剩余 worker。"
                             "实际跑的任务数 = target_kept × task_multiplier")
    parser.add_argument("--total-tasks", type=int, default=None,
                        help="精确跑多少个 rollout（不论保留率）；"
                             "与 --target-kept 二选一")
    parser.add_argument("--task-multiplier", type=float, default=4.0,
                        help="--target-kept 模式下的过采样倍数；"
                             "保留率低时调高（默认 4.0，对应 25%% 保留率）")
    parser.add_argument("--qlib-data-dir",
                        default=str(_PROJECT_ROOT / "data" / "qlib_data" / "cn_data"))
    parser.add_argument("--max-zero-trade-ratio", type=float, default=0.25,
                        help="保留样本中 hold-only(0 交易) 样本的最大占比。"
                             "超过该比例后多余的 0-trade 样本会被丢弃，"
                             "1+ 交易样本不受影响。设为 1.0 关闭配额。"
                             "前 20 条保留样本不参与配额，避免冷启动锁死。")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-workers", type=int, default=16,
                        help="并发线程数；vLLM 高并发友好，瓶颈通常在 Qlib。"
                             "遇到 Qlib 竞态降到 1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output",
                        default=str(_PROJECT_ROOT / "data" / "synth_trajectories.jsonl"))
    parser.add_argument("--resume", action="store_true",
                        help="跳过输出文件中已存在的 (date, sample_idx)")
    args = parser.parse_args()

    if args.max_position_value > args.initial_cash:
        parser.error(
            f"--max-position-value ({args.max_position_value:.0f}) "
            f"不能大于 --initial-cash ({args.initial_cash:.0f})"
        )
    if args.target_kept is not None and args.total_tasks is not None:
        parser.error("--target-kept 与 --total-tasks 二选一")

    random.seed(args.seed)
    universe = args.universe or DEFAULT_UNIVERSE

    # ---- Qlib ----
    import qlib
    from qlib.data import D

    try:
        qlib.init(provider_uri=args.qlib_data_dir, region="cn")
    except Exception as e:
        if "has been initialized" not in str(e):
            raise

    calendar = [d.strftime("%Y-%m-%d") for d in D.calendar(freq="day")]
    trading_dates = [d for d in calendar if args.start_date <= d <= args.end_date]
    if not trading_dates:
        sys.exit(f"无交易日: {args.start_date} ~ {args.end_date}")

    logger.info(
        f"交易日 {trading_dates[0]} ~ {trading_dates[-1]} "
        f"({len(trading_dates)} 天) × samples_per_day={args.samples_per_day}"
    )
    logger.info(f"股票池: {universe}")

    # ---- OpenAI client ----
    client = openai.OpenAI(base_url=args.base_url, api_key=args.api_key)
    model_name = args.model
    if model_name is None:
        model_name = client.models.list().data[0].id
    logger.info(f"模型: {model_name}")

    # ---- 批量预热缓存 ----
    env_cfg = EnvConfig(qlib_data_dir=args.qlib_data_dir)
    market_calc = MarketStateCalculator(env_cfg)
    logger.info("批量计算市场状态...")
    market_calc.batch_calculate(trading_dates)

    logger.info("批量获取开盘价...")
    cache_prices = get_open_prices_bulk(args.start_date, args.end_date, universe)

    macro_cache: dict[str, str] = {}
    for d in trading_dates:
        try:
            macro_cache[d] = market_calc.calculate(d).to_text()
        except Exception as e:
            logger.warning(f"[{d}] macro_insights 获取失败: {e}")
            macro_cache[d] = ""
        cache_prices.setdefault(d, {})

    # ---- 决定总任务数 ----
    if args.target_kept is not None:
        n_tasks = int(args.target_kept * args.task_multiplier)
        logger.info(
            f"目标保留 {args.target_kept} 条 × multiplier {args.task_multiplier} "
            f"→ 预计跑 {n_tasks} 条（达标后提前停止）"
        )
    elif args.total_tasks is not None:
        n_tasks = args.total_tasks
        logger.info(f"指定总任务数 {n_tasks}")
    else:
        n_tasks = len(trading_dates) * args.samples_per_day
        logger.info(
            f"默认任务数 = {len(trading_dates)} 天 × {args.samples_per_day} = {n_tasks}"
        )

    # 任务以"日期轮转 × 不同 sample_idx"方式铺平
    tasks: list[tuple[str, int, list[dict]]] = []
    sample_idx = 0
    while len(tasks) < n_tasks:
        for date in trading_dates:
            if len(tasks) >= n_tasks:
                break
            positions, _cash = generate_initial_positions(
                cache_prices[date], args.initial_cash, args.max_position_value,
            )
            tasks.append((date, sample_idx, positions))
        sample_idx += 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen: set[tuple[str, int]] = set()
    if args.resume and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    meta = rec.get("_meta") or {}
                    key = (meta.get("date"), meta.get("sample_idx"))
                    if key[0] is not None and key[1] is not None:
                        seen.add(key)
                except Exception:
                    continue
        logger.info(f"resume: 已存在 {len(seen)} 条，将跳过")

    tasks = [t for t in tasks if (t[0], t[1]) not in seen]
    logger.info(f"待跑 {len(tasks)} 条")

    # ---- 计数 / 互斥 ----
    counters = {
        "total": 0, "kept": 0,
        "kept_zero_trade": 0, "kept_with_trade": 0,
        "drop_no_stop": 0, "drop_negative_return": 0,
        "drop_function_call": 0, "drop_api": 0,
        "drop_no_tool_call": 0,
        "drop_zero_trade_quota": 0,
    }
    _ZERO_TRADE_BOOTSTRAP = 20  # 前 N 条保留样本不参与配额，避免冷启动锁死
    counters_lock = threading.Lock()
    write_lock = threading.Lock()
    stop_event = threading.Event()
    # ms-swift 标准：tools 是 JSON string
    tools_json = json.dumps(TOOLS_SCHEMA, ensure_ascii=False)
    t_start = time.time()

    def _classify_drop(reason: str) -> str:
        if reason in ("no_stop_action", "max_turns_no_stop"):
            return "drop_no_stop"
        if reason == "non_positive_return":
            return "drop_negative_return"
        if reason.startswith("function_call_invalid"):
            return "drop_function_call"
        if reason.startswith("api_error"):
            return "drop_api"
        if reason == "no_tool_call":
            return "drop_no_tool_call"
        if reason == "zero_trade_quota_full":
            return "drop_zero_trade_quota"
        return "drop_no_stop"

    def _worker(date: str, sample_idx: int, positions: list[dict]) -> None:
        # 已达目标的提前剪枝（线程池中尚未启动的任务会瞬间返回）
        if stop_event.is_set():
            return
        try:
            out = run_single_day(
                client=client,
                model_name=model_name,
                date=date,
                universe=universe,
                initial_cash=args.initial_cash,
                initial_positions=positions,
                macro_text=macro_cache[date],
                temperature=args.temperature,
                max_turns=args.max_turns,
                calendar=calendar,
            )
        except Exception as e:
            logger.exception(f"[{date}#{sample_idx}] 未捕获异常: {e}")
            with counters_lock:
                counters["total"] += 1
                counters["drop_api"] += 1
            return

        # 决定本条最终命运：先在锁内决定 final_reason，再统一更新计数
        with counters_lock:
            counters["total"] += 1
            final_reason = out.skip_reason

            # 0-trade 配额检查：仅对本可保留且 0 交易的样本生效
            if final_reason is None and out.n_trades == 0 and args.max_zero_trade_ratio < 1.0:
                if counters["kept"] >= _ZERO_TRADE_BOOTSTRAP:
                    new_ratio = (counters["kept_zero_trade"] + 1) / (counters["kept"] + 1)
                    if new_ratio > args.max_zero_trade_ratio:
                        final_reason = "zero_trade_quota_full"

            if final_reason is None:
                counters["kept"] += 1
                if out.n_trades == 0:
                    counters["kept_zero_trade"] += 1
                else:
                    counters["kept_with_trade"] += 1
            else:
                counters[_classify_drop(final_reason)] += 1

            done = counters["total"]
            kept = counters["kept"]
            zt = counters["kept_zero_trade"]
            wt = counters["kept_with_trade"]
            if args.target_kept is not None and kept >= args.target_kept:
                stop_event.set()

        if final_reason is None:
            record = {
                "messages": out.messages,
                "tools": tools_json,
                "_meta": {"date": date, "sample_idx": sample_idx},
            }
            with write_lock:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info(
                f"[KEEP {done}/{len(tasks)} kept={kept} (hold={zt}/trade={wt})] "
                f"{date}#{sample_idx} return={out.daily_return:+.2%} "
                f"turns={out.n_turns} trades={out.n_trades}"
            )
        else:
            logger.info(
                f"[DROP {done}/{len(tasks)} kept={kept}] "
                f"{date}#{sample_idx} reason={final_reason} "
                f"return={out.daily_return:+.2%} turns={out.n_turns}"
            )

    # ---- 跑 ----
    if args.max_workers <= 1:
        for d, s, p in tasks:
            if stop_event.is_set():
                break
            _worker(d, s, p)
    else:
        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futs = [ex.submit(_worker, d, s, p) for d, s, p in tasks]
            for fut in as_completed(futs):
                if stop_event.is_set():
                    # 取消尚未启动的；正在跑的 worker 在下一次检查时退出
                    for f in futs:
                        f.cancel()
                    break

    elapsed = time.time() - t_start
    logger.info(
        f"完成 | 用时 {elapsed/60:.1f} min | "
        f"total={counters['total']} kept={counters['kept']} "
        f"({counters['kept']/max(counters['total'],1):.1%})"
    )
    logger.info(
        f"kept 明细 | hold-only={counters['kept_zero_trade']} "
        f"with-trade={counters['kept_with_trade']} "
        f"(hold 占比 {counters['kept_zero_trade']/max(counters['kept'],1):.1%}, "
        f"上限 {args.max_zero_trade_ratio:.0%})"
    )
    logger.info(
        f"drop 明细 | no_stop={counters['drop_no_stop']} "
        f"neg_return={counters['drop_negative_return']} "
        f"fc={counters['drop_function_call']} "
        f"api={counters['drop_api']} "
        f"no_call={counters['drop_no_tool_call']} "
        f"zero_trade_quota={counters['drop_zero_trade_quota']}"
    )
    logger.info(f"输出: {out_path}")


if __name__ == "__main__":
    main()
