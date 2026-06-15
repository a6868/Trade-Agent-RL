"""
Backtest CLI — 连续多日交易回测（命令行版）

与 backtest.py (Streamlit) 功能一致，但脱离 UI，
输出完整 JSON 记录（含每轮 thinking / tool_calls / tool_results / reward）。

Usage:
    cd rollout_dashboard && uv run python backtest_cli.py --start-date 2025-06-01 --num-days 5
    uv run python backtest_cli.py --start-date 2025-06-01 --num-days 10 -o logs/bt_result.json
    uv run python backtest_cli.py --positions '[{"symbol":"SH600519","shares":500}]'
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# 项目根目录
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))

# Mock verl 模块（训练专用依赖，CLI 环境无需安装）
import types as _types

_verl_stub = _types.ModuleType("verl")
_verl_tools = _types.ModuleType("verl.tools")
_verl_base = _types.ModuleType("verl.tools.base_tool")
_verl_schemas = _types.ModuleType("verl.tools.schemas")


class _BaseTool:
    def __init__(self, *a: object, **kw: object) -> None: ...


class _ToolSchema:
    def __init__(self, *a: object, **kw: object) -> None: ...


class _ToolResponse:
    def __init__(self, *a: object, **kw: object) -> None: ...


_verl_base.BaseTool = _BaseTool  # type: ignore[attr-defined]
_verl_base.OpenAIFunctionToolSchema = _ToolSchema  # type: ignore[attr-defined]
_verl_schemas.ToolResponse = _ToolResponse  # type: ignore[attr-defined]
_verl_stub.tools = _verl_tools  # type: ignore[attr-defined]
_verl_tools.base_tool = _verl_base  # type: ignore[attr-defined]
_verl_tools.schemas = _verl_schemas  # type: ignore[attr-defined]
for _name, _mod in [
    ("verl", _verl_stub), ("verl.tools", _verl_tools),
    ("verl.tools.base_tool", _verl_base), ("verl.tools.schemas", _verl_schemas),
]:
    sys.modules.setdefault(_name, _mod)

from core import (  # noqa: E402
    EnvConfig,
    Portfolio,
    format_observation,
    get_current_price,
    get_prev_close,
    update_portfolio_prices,
)
from trading_tools import (  # noqa: E402
    GetPriceDataTool,
    GetMacroIndicatorsTool,
    ComputeAlphaFactorTool,
)
from market_state import MarketStateCalculator  # noqa: E402
from train_data_config import DEFAULT_UNIVERSE  # noqa: E402
from gen_rl_dataset import (  # noqa: E402
    render_daily_system_prompt,
    format_user_message,
)
from transformers.utils import get_json_schema  # type: ignore[import-untyped]  # noqa: E402

import openai  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tools Schema
# ---------------------------------------------------------------------------

def _build_tools_schema() -> list[dict]:
    schemas = []
    for fn in [
        GetPriceDataTool.get_price_data,
        GetMacroIndicatorsTool.get_macro_indicators,
        ComputeAlphaFactorTool.compute_alpha_factor,
    ]:
        schema = get_json_schema(fn)
        func = schema["function"]
        params = func["parameters"]
        params["properties"].pop("current_date", None)
        if "required" in params:
            params["required"] = [r for r in params["required"] if r != "current_date"]
        schemas.append(schema)

    def take_action(type: str, symbol: str = "", amount: int = 0, reasoning: str = "") -> str:
        """Execute a trading decision: buy, sell, or stop.

        Args:
            type: Action type (choices: ["buy", "sell", "stop"])
            symbol: Stock code, required for buy/sell
            amount: Number of shares, must be a multiple of 100, required for buy/sell
            reasoning: Explanation for the trading decision
        """
        return ""

    ta_schema = get_json_schema(take_action)
    ta_schema["function"]["name"] = "TakeAction"
    schemas.append(ta_schema)
    return schemas


TOOLS_SCHEMA = _build_tools_schema()


def execute_data_tool(func_name: str, args: dict, current_date: str) -> str:
    try:
        if func_name == "get_price_data":
            return GetPriceDataTool.get_price_data(
                current_date, symbol=args["symbol"],
                period=args.get("period", "5d"),
                indicators=args.get("indicators", []),
            )
        elif func_name == "get_macro_indicators":
            return GetMacroIndicatorsTool.get_macro_indicators(
                current_date,
                index=args.get("index", "SH000300"),
                period=args.get("period", "20d"),
            )
        elif func_name == "compute_alpha_factor":
            return ComputeAlphaFactorTool.compute_alpha_factor(
                current_date,
                expression=args["expression"],
                symbols=args["symbols"],
                period=args.get("period", "60d"),
            )
        else:
            return f"[错误] 未知工具: {func_name}"
    except Exception as e:
        return f"[错误] {func_name} 执行失败: {e}"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TurnLog:
    turn: int = 0
    thinking: str = ""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    usage: dict | None = None
    elapsed_s: float = 0.0


@dataclass
class DayResult:
    date: str = ""
    nav_before: float = 0.0
    nav_after: float = 0.0
    daily_return: float = 0.0
    trades: list[dict] = field(default_factory=list)
    turns: int = 0
    error: str | None = None
    turn_logs: list[TurnLog] = field(default_factory=list)
    final_positions: list[dict] = field(default_factory=list)
    final_cash: float = 0.0


# ---------------------------------------------------------------------------
# API call with retry
# ---------------------------------------------------------------------------

def _api_call_with_retry(
    client: openai.OpenAI,
    model_name: str,
    messages: list[dict],
    temperature: float,
    enable_thinking: bool,
    seed: int,
    max_retries: int = 3,
):
    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": True}}
        if enable_thinking else None
    )
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                temperature=temperature,
                seed=seed,
                top_p=0.95,
                presence_penalty=1.5,
                extra_body=extra_body,
            )
        except Exception as e:
            logger.warning(f"  API 调用失败 (attempt {attempt}/{max_retries}): {e}")
            if attempt < max_retries:
                time.sleep(2 * attempt)
    return None


# ---------------------------------------------------------------------------
# Core: run single day
# ---------------------------------------------------------------------------

def run_backtest_day(
    client: openai.OpenAI,
    model_name: str,
    portfolio: Portfolio,
    date_str: str,
    universe: list[str],
    env_config: EnvConfig,
    market_calc: MarketStateCalculator,
    enable_thinking: bool,
    temperature: float,
    max_turns: int,
    seed: int,
) -> DayResult:
    """运行单日交易回测。"""
    nav_before = portfolio.get_nav()

    # System prompt
    try:
        macro_insights = market_calc.calculate(date_str).to_text()
    except Exception:
        macro_insights = ""

    system_prompt = render_daily_system_prompt(universe, macro_insights)
    positions_list = [
        {"symbol": sym, "shares": pos.shares, "price": pos.cost_basis}
        for sym, pos in portfolio.positions.items()
    ]
    user_msg = format_user_message(date_str, positions_list, portfolio.cash, portfolio.get_nav())

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]

    actions_this_day = 0
    max_actions = len(universe) if universe else env_config.max_actions_per_day
    done = False
    turn = 0
    trade_records: list[dict] = []
    turn_logs: list[TurnLog] = []

    while not done and turn < max_turns:
        turn += 1
        print(f"    Turn {turn}", end="", flush=True)

        t0 = time.time()
        response = _api_call_with_retry(
            client, model_name, messages, temperature, enable_thinking, seed,
        )
        elapsed = time.time() - t0

        if response is None:
            print(f" [FAIL]")
            return DayResult(
                date=date_str, nav_before=nav_before,
                nav_after=portfolio.get_nav(), turns=turn,
                error="API 3次重试均失败", turn_logs=turn_logs,
            )

        choice = response.choices[0]
        assistant_msg = choice.message
        usage = response.usage

        # 解析 thinking
        raw_content = assistant_msg.content or ""
        reasoning_content = (
            getattr(assistant_msg, "reasoning_content", None)
            or getattr(assistant_msg, "reasoning", None)
        )
        if reasoning_content:
            thinking = reasoning_content.strip()
            content = raw_content.strip()
        else:
            think_match = re.search(r"<think>(.*?)</think>", raw_content, re.DOTALL)
            if think_match:
                thinking = think_match.group(1).strip()
                content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
            else:
                thinking = ""
                content = raw_content

        turn_log = TurnLog(
            turn=turn,
            thinking=thinking,
            content=content,
            usage={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
            } if usage else None,
            elapsed_s=round(elapsed, 2),
        )

        # 长度截断：thinking / tool_call 参数可能不完整，标记为可重试异常
        if choice.finish_reason == "length":
            print(f" [LENGTH TRUNCATED, {elapsed:.1f}s]")
            turn_logs.append(turn_log)
            update_portfolio_prices(portfolio, date_str)
            return DayResult(
                date=date_str,
                nav_before=round(nav_before, 2),
                nav_after=round(portfolio.get_nav(), 2),
                turns=turn,
                error="length_truncated",
                turn_logs=turn_logs,
            )

        if not assistant_msg.tool_calls:
            print(f" (no tool calls, {elapsed:.1f}s)")
            turn_logs.append(turn_log)
            break

        # 构建 assistant message
        msg_dict: dict[str, Any] = {"role": "assistant", "content": raw_content}
        msg_dict["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in assistant_msg.tool_calls
        ]
        messages.append(msg_dict)

        tool_names = []
        for tc in assistant_msg.tool_calls:
            func_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

            if func_name == "TakeAction":
                action_type = args.get("type", "stop")
                symbol = args.get("symbol", "")
                amount = args.get("amount", 0)
                reasoning = args.get("reasoning", "")

                result_text = ""
                if action_type in ("buy", "sell") and symbol and amount:
                    current_price = get_current_price(symbol, date_str)
                    if current_price is None:
                        result_text = f"[错误] 无法获取 {symbol} 当前价格"
                    else:
                        prev_close = get_prev_close(symbol, date_str)
                        record = portfolio.execute_trade(
                            symbol=symbol, direction=action_type,
                            shares=amount, current_price=current_price,
                            prev_close=prev_close or current_price,
                            current_date=date_str,
                        )
                        if record is not None:
                            trade_records.append({
                                "action": action_type, "symbol": symbol,
                                "shares": amount, "price": record.price,
                                "reasoning": reasoning,
                            })

                    actions_this_day += 1
                    if actions_this_day >= max_actions:
                        done = True
                elif action_type == "stop":
                    done = True

                if done:
                    update_portfolio_prices(portfolio, date_str)

                obs_text = format_observation(
                    portfolio=portfolio, current_date=date_str, universe=universe,
                    actions_this_day=actions_this_day,
                    max_actions_per_day=max_actions, done=done,
                )
                result_text = (result_text + "\n\n" + obs_text).strip()

                turn_log.tool_calls.append({
                    "name": func_name, "arguments": args, "result": result_text,
                })
                tool_names.append(f"TakeAction({action_type})")

                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "content": result_text,
                })

                if done:
                    break
            else:
                result_text = execute_data_tool(func_name, args, date_str)
                turn_log.tool_calls.append({
                    "name": func_name, "arguments": args, "result": result_text,
                })
                tool_names.append(func_name)
                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "content": result_text,
                })

        print(f" → {', '.join(tool_names)} ({elapsed:.1f}s)")
        turn_logs.append(turn_log)

    # 用尽 max_turns 但模型没有主动 stop / 达到 max_actions：标记为可重试异常
    exhausted_no_stop = (not done) and turn >= max_turns

    if not done:
        update_portfolio_prices(portfolio, date_str)

    nav_after = portfolio.get_nav()
    daily_return = (nav_after / nav_before - 1) if nav_before > 0 else 0.0

    final_positions = [
        {
            "symbol": sym,
            "shares": pos.shares,
            "cost": round(pos.cost_basis, 4),
            "price": round(pos.current_price, 4),
            "market_value": round(pos.market_value, 2),
            "pnl_pct": round(pos.unrealized_pnl_pct, 6),
        }
        for sym, pos in portfolio.positions.items()
    ]

    return DayResult(
        date=date_str, nav_before=round(nav_before, 2),
        nav_after=round(nav_after, 2), daily_return=round(daily_return, 6),
        trades=trade_records, turns=turn, turn_logs=turn_logs,
        final_positions=final_positions, final_cash=round(portfolio.cash, 2),
        error="max_turns_no_stop" if exhausted_no_stop else None,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_backtest(
    base_url: str,
    api_key: str,
    model_name: str | None,
    start_date: str,
    num_days: int,
    universe: list[str],
    initial_cash: float,
    initial_positions: list[dict],
    qlib_data_dir: str,
    enable_thinking: bool,
    temperature: float,
    max_turns: int,
    seed: int,
    output: str,
):
    # 初始化 Qlib
    import qlib
    from qlib.data import D

    try:
        qlib.init(provider_uri=qlib_data_dir, region="cn")
    except Exception as e:
        if "has been initialized" not in str(e):
            raise

    # 获取交易日历
    cal = [d.strftime("%Y-%m-%d") for d in D.calendar(freq="day")]
    try:
        start_idx = cal.index(start_date)
    except ValueError:
        for i, d in enumerate(cal):
            if d >= start_date:
                start_idx = i
                break
        else:
            print(f"找不到 {start_date} 之后的交易日")
            sys.exit(1)

    trade_dates = cal[start_idx: start_idx + num_days]
    print(f"交易日: {trade_dates[0]} ~ {trade_dates[-1]} ({len(trade_dates)} 天)")
    print(f"股票池: {universe}")

    # 获取模型名
    client = openai.OpenAI(base_url=base_url, api_key=api_key)
    if model_name is None:
        models = client.models.list()
        model_name = models.data[0].id
    print(f"模型: {model_name}")

    # 构建 Portfolio
    env_config = EnvConfig(qlib_data_dir=qlib_data_dir)
    portfolio = Portfolio(
        initial_cash=initial_cash,
        open_cost=env_config.open_cost,
        close_cost=env_config.close_cost,
        min_cost=env_config.min_cost,
        slippage_rate=env_config.slippage_rate,
    )

    # 加载初始持仓
    first_date = trade_dates[0]
    for p in initial_positions:
        sym = p["symbol"]
        shares = p["shares"]
        price = get_current_price(sym, first_date)
        if price is None:
            logger.warning(f"无法获取 {sym} 在 {first_date} 的价格，跳过")
            continue
        try:
            t_idx = cal.index(first_date)
            prev_date = cal[t_idx - 1] if t_idx > 0 else first_date
        except (ValueError, IndexError):
            prev_date = first_date
        portfolio.add_initial_position(sym, shares, price, prev_date)

    initial_nav = portfolio.get_nav()
    print(f"初始 NAV: {initial_nav:,.2f} (现金: {portfolio.cash:,.2f}, "
          f"持仓: {len(portfolio.positions)} 只)")

    # 运行回测
    market_calc = MarketStateCalculator(env_config)
    day_results: list[DayResult] = []

    # 可重试的当日异常：API 全失败 / 长度截断 / 用尽 max_turns 没主动停
    RETRYABLE_DAY_ERRORS = {
        "API 3次重试均失败",
        "length_truncated",
        "max_turns_no_stop",
    }
    MAX_DAY_RETRIES = 3

    for i, date_str in enumerate(trade_dates):
        print(f"\n[Day {i+1}/{len(trade_dates)}] {date_str}")

        # 快照当日开始时的 portfolio，用于重试时回滚
        portfolio_snapshot = copy.deepcopy(portfolio)
        res: DayResult | None = None

        for attempt in range(1, MAX_DAY_RETRIES + 1):
            if attempt > 1:
                assert res is not None
                print(f"  [当日重试 {attempt}/{MAX_DAY_RETRIES}] 原因: {res.error}")
                portfolio = copy.deepcopy(portfolio_snapshot)

            res = run_backtest_day(
                client=client,
                model_name=model_name,
                portfolio=portfolio,
                date_str=date_str,
                universe=universe,
                env_config=env_config,
                market_calc=market_calc,
                enable_thinking=enable_thinking,
                temperature=temperature,
                max_turns=max_turns,
                seed=seed,
            )

            if res.error not in RETRYABLE_DAY_ERRORS:
                break

        assert res is not None
        day_results.append(res)

        trades_str = ", ".join(
            f"{t['action']} {t['symbol']} x{t['shares']}" for t in res.trades
        ) or "(hold)"
        ret_str = f"{res.daily_return:+.2%}"
        print(f"  NAV {res.nav_before:,.0f} → {res.nav_after:,.0f} ({ret_str}) | {trades_str}")
        if res.error:
            print(f"  ERROR: {res.error}")

    # 汇总
    final_nav = day_results[-1].nav_after if day_results else initial_nav
    total_return = final_nav / initial_nav - 1
    total_trades = sum(len(r.trades) for r in day_results)

    print(f"\n{'=' * 60}")
    print(f"回测完成: {trade_dates[0]} ~ {trade_dates[-1]}")
    print(f"  NAV: {initial_nav:,.0f} → {final_nav:,.0f} ({total_return:+.2%})")
    print(f"  总交易次数: {total_trades}")
    print(f"  交易天数: {len(trade_dates)}")

    # 保存 JSON
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    log_data = {
        "config": {
            "model": model_name,
            "base_url": base_url,
            "start_date": trade_dates[0],
            "end_date": trade_dates[-1],
            "num_days": len(trade_dates),
            "universe": universe,
            "initial_cash": initial_cash,
            "initial_positions": initial_positions,
            "initial_nav": round(initial_nav, 2),
            "enable_thinking": enable_thinking,
            "temperature": temperature,
            "max_turns": max_turns,
            "seed": seed,
        },
        "summary": {
            "final_nav": round(final_nav, 2),
            "total_return": round(total_return, 6),
            "total_trades": total_trades,
            "num_days": len(trade_dates),
        },
        "days": [asdict(r) for r in day_results],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)

    print(f"  结果已保存: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="连续多日交易回测（CLI）")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="empty")
    parser.add_argument("--model", default=None, help="模型名称，默认自动检测")
    parser.add_argument("--start-date", required=True, help="起始交易日 (YYYY-MM-DD)")
    parser.add_argument("--num-days", type=int, default=5, help="连续交易天数")
    parser.add_argument(
        "--universe", nargs="+", default=None,
        help="股票池，默认使用 train_data_config.DEFAULT_UNIVERSE",
    )
    parser.add_argument("--initial-cash", type=float, default=1_000_000)
    parser.add_argument(
        "--positions", default="[]",
        help='初始持仓 JSON，如 \'[{"symbol":"SH600519","shares":500}]\'',
    )
    parser.add_argument(
        "--qlib-data-dir",
        default=str(_PROJECT_ROOT / "data" / "qlib_data" / "cn_data"),
    )
    parser.add_argument("--enable-thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument(
        "-o", "--output",
        default=str(_PROJECT_ROOT / "logs" / "backtest_result.json"),
        help="输出 JSON 路径",
    )

    args = parser.parse_args()

    run_backtest(
        base_url=args.base_url,
        api_key=args.api_key,
        model_name=args.model,
        start_date=args.start_date,
        num_days=args.num_days,
        universe=args.universe or DEFAULT_UNIVERSE[:3],
        initial_cash=args.initial_cash,
        initial_positions=json.loads(args.positions),
        qlib_data_dir=args.qlib_data_dir,
        enable_thinking=args.enable_thinking,
        temperature=args.temperature,
        max_turns=args.max_turns,
        seed=args.seed,
        output=args.output,
    )
