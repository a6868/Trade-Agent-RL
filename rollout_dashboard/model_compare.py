"""
模型对比推理面板 — Baseline vs Fine-tuned

在连续 N 个交易日上对比两个模型（通过 vLLM Server）的交易行为和盈亏。

Usage:
    cd rollout_dashboard && uv run streamlit run model_compare.py

前置条件:
    1. 启动两个 vLLM server（不同端口），分别加载 baseline 和 fine-tuned 模型
    2. Qlib 数据已就绪
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from dataclasses import dataclass, field

# 项目根目录 — 必须在其他项目导入之前设置 sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "scripts"))

# Mock verl 模块 — trading_tools.py 依赖 verl（训练专用），dashboard 环境无需安装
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

import openai
import streamlit as st

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Model A/B Compare", page_icon="⚖️", layout="wide")
st.title("⚖️ 模型对比推理")

# Tools Schema
# 从 trading_tools 的函数签名 + docstring 自动生成，与训练时完全一致


def _build_tools_schema() -> list[dict]:
    """从实际工具函数生成 OpenAI tool schema，与训练时 get_openai_tool_schema() 逻辑一致。"""
    schemas = []
    # 3 个数据工具：从 @staticmethod 的签名+docstring 生成，排除 current_date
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

    # TakeAction：从 stub 方法生成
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
                period=args["period"],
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


@dataclass
class TurnLog:
    """单轮对话的详细日志。"""
    thinking: str = ""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)


@dataclass
class DayResult:
    date: str
    nav_before: float
    nav_after: float
    trades: list[dict] = field(default_factory=list)
    turns: int = 0
    error: str | None = None
    logs: list[TurnLog] = field(default_factory=list)


def run_single_day(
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
) -> DayResult:
    """对单个模型运行一天交易，返回结果，修改 portfolio in-place。"""
    nav_before = portfolio.get_nav()

    # System prompt
    try:
        macro_insights = market_calc.calculate(date_str).to_text()
    except Exception:
        macro_insights = ""

    system_prompt = render_daily_system_prompt(universe, macro_insights)
    # 将 Portfolio 转换为 gen_rl_dataset.format_user_message 需要的 list[dict] 格式
    positions_list = [
        {"symbol": sym, "shares": pos.shares, "price": pos.cost_basis}
        for sym, pos in portfolio.positions.items()
    ]
    user_msg = format_user_message(date_str, positions_list, portfolio.cash, portfolio.get_nav())

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]

    actions_this_day = 0
    max_actions = len(universe)
    done = False
    turn = 0
    trade_records = []
    turn_logs: list[TurnLog] = []

    while not done and turn < max_turns:
        turn += 1
        extra_body = (
            {"chat_template_kwargs": {"enable_thinking": True}}
            if enable_thinking else None
        )
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                temperature=temperature,
                extra_body=extra_body,
            )
        except Exception as e:
            return DayResult(date=date_str, nav_before=nav_before,
                             nav_after=portfolio.get_nav(), turns=turn,
                             error=str(e))

        choice = response.choices[0]
        assistant_msg = choice.message

        # 收集本轮日志
        turn_log = TurnLog()

        raw_content = assistant_msg.content or ""

        # 提取 thinking: 优先从 reasoning_content 字段读取（vLLM / DeepSeek 格式），
        # 回退到 <think>...</think> 标签解析
        reasoning_content = getattr(assistant_msg, "reasoning_content", None) or getattr(assistant_msg, "reasoning", None)
        if reasoning_content:
            turn_log.thinking = reasoning_content.strip()
            turn_log.content = raw_content.strip()
        else:
            think_match = re.search(r"<think>(.*?)</think>", raw_content, re.DOTALL)
            if think_match:
                turn_log.thinking = think_match.group(1).strip()
                turn_log.content = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
            else:
                turn_log.content = raw_content

        if not assistant_msg.tool_calls:
            turn_logs.append(turn_log)
            break

        msg_dict = {"role": "assistant", "content": raw_content}
        msg_dict["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in assistant_msg.tool_calls
        ]
        messages.append(msg_dict)

        for tc in assistant_msg.tool_calls:
            func_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args = {}

            if func_name == "TakeAction":
                action_type = args.get("type", "stop")
                symbol = args.get("symbol")
                amount = args.get("amount")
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
                            trade_info = {
                                "action": action_type, "symbol": symbol,
                                "shares": amount, "price": record.price,
                                "reasoning": reasoning,
                            }
                            trade_records.append(trade_info)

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
                    "name": func_name, "args": args, "result": result_text,
                })

                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "content": result_text,
                })

                if done:
                    break
            else:
                result_text = execute_data_tool(func_name, args, date_str)
                turn_log.tool_calls.append({
                    "name": func_name, "args": args, "result": result_text,
                })
                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "content": result_text,
                })

        turn_logs.append(turn_log)

    # 确保结束时价格更新
    if not done:
        update_portfolio_prices(portfolio, date_str)

    nav_after = portfolio.get_nav()
    return DayResult(
        date=date_str, nav_before=nav_before, nav_after=nav_after,
        trades=trade_records, turns=turn, logs=turn_logs,
    )

with st.sidebar:
    st.header("模型 A — Baseline")
    url_a = st.text_input("API URL", value="http://localhost:8000/v1", key="url_a")
    model_a = st.text_input("模型名称", value="/data/models/Qwen/Qwen3.5-4B", key="model_a",
                            help="基座模型名称或路径")
    api_key_a = st.text_input("API Key", value="empty", key="api_key_a",
                              type="password", help="本地 vLLM 填 empty，外部 API 填真实 key")

    st.divider()
    st.header("模型 B — Fine-tuned")
    url_b = st.text_input("API URL", value="http://localhost:8001/v1", key="url_b")
    model_b = st.text_input("模型名称", value="checkpoint", key="model_b",
                            help="LoRA checkpoint 名称，或完整模型路径")
    api_key_b = st.text_input("API Key", value="empty", key="api_key_b",
                              type="password", help="本地 vLLM 填 empty，外部 API 填真实 key")

    st.divider()
    st.header("交易参数")
    start_date = st.date_input("起始日期", value=None, help="连续交易的第一天")
    num_days = st.number_input("连续交易天数", value=10, min_value=1, max_value=30)
    initial_cash = st.number_input("初始资金", value=1_000_000, step=100_000,
                                   min_value=100_000, max_value=10_000_000)
    universe = st.multiselect("股票池", options=DEFAULT_UNIVERSE, default=DEFAULT_UNIVERSE[:3], accept_new_options=True)
    _default_qlib_dir = str(_PROJECT_ROOT / "data" / "qlib_data" / "cn_data")
    qlib_data_dir = st.text_input("Qlib 数据目录", value=_default_qlib_dir)

    st.divider()
    st.header("推理参数")
    enable_thinking = st.checkbox("启用 Thinking Mode", value=True)
    max_turns = st.slider("每日最大轮数", min_value=3, max_value=20, value=10)
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.6, step=0.1)

    st.divider()
    run_btn = st.button("🚀 开始对比", type="primary", use_container_width=True)


# ──────────────────────────── Main ───────────────────────────────────

if run_btn:
    if not start_date:
        st.error("请选择起始日期")
        st.stop()
    if not universe:
        st.error("请选择至少一只股票")
        st.stop()

    # 初始化 Qlib（直接调用 qlib.init，绕过 ensure_qlib 的全局缓存）
    with st.spinner("初始化 Qlib 环境..."):
        try:
            import qlib
            qlib.init(provider_uri=qlib_data_dir, region="cn")
        except Exception as e:
            if "has been initialized" not in str(e):
                st.error(f"Qlib 初始化失败: {e}")
                st.stop()

    # 获取交易日历
    from qlib.data import D
    cal = [d.strftime("%Y-%m-%d") for d in D.calendar(freq="day")]
    start_str = start_date.strftime("%Y-%m-%d")
    try:
        start_idx = cal.index(start_str)
    except ValueError:
        # 找到最近的交易日
        for i, d in enumerate(cal):
            if d >= start_str:
                start_idx = i
                break
        else:
            st.error(f"找不到 {start_str} 之后的交易日")
            st.stop()

    trade_dates = cal[start_idx : start_idx + num_days]
    if len(trade_dates) < num_days:
        st.warning(f"仅找到 {len(trade_dates)} 个交易日（不足 {num_days} 天）")

    st.info(f"交易日范围: {trade_dates[0]} ~ {trade_dates[-1]}（{len(trade_dates)} 天）")

    env_config = EnvConfig(qlib_data_dir=qlib_data_dir)
    market_calc = MarketStateCalculator(env_config)

    # 创建两个独立 portfolio
    def make_portfolio() -> Portfolio:
        return Portfolio(
            initial_cash=initial_cash,
            open_cost=env_config.open_cost,
            close_cost=env_config.close_cost,
            min_cost=env_config.min_cost,
            slippage_rate=env_config.slippage_rate,
        )

    portfolio_a = make_portfolio()
    portfolio_b = make_portfolio()

    client_a = openai.OpenAI(base_url=url_a, api_key=api_key_a)
    client_b = openai.OpenAI(base_url=url_b, api_key=api_key_b)

    results_a: list[DayResult] = []
    results_b: list[DayResult] = []

    progress = st.progress(0, text="开始对比...")

    def _render_day_result(res: DayResult, label: str) -> None:
        """在 st.status 内渲染单日结果（含详细日志）。"""
        if res.error:
            st.error(f"{label} 错误: {res.error}")
            return

        ret = (res.nav_after / res.nav_before - 1) if res.nav_before > 0 else 0
        trades_str = ", ".join(
            f"{t['action']} {t['symbol']} x{t['shares']}" for t in res.trades
        ) or "(hold)"
        st.write(f"NAV {res.nav_before:,.0f} → {res.nav_after:,.0f} ({ret:+.2%}) | {trades_str}")

        for j, log in enumerate(res.logs):
            with st.expander(f"Turn {j+1}", expanded=False):
                if log.thinking:
                    st.caption("Thinking")
                    st.text(log.thinking[:2000])
                if log.content:
                    st.caption("Response")
                    st.text(log.content[:1000])
                for tc_log in log.tool_calls:
                    args_str = json.dumps(tc_log["args"], ensure_ascii=False)
                    st.code(f'{tc_log["name"]}({args_str})', language="python")
                    result = tc_log.get("result", "")
                    if result:
                        st.text(result[:1000])

    for i, date_str in enumerate(trade_dates):
        progress.progress((i + 1) / len(trade_dates), text=f"Day {i+1}/{len(trade_dates)}: {date_str}")

        col_a, col_b = st.columns(2)

        with col_a:
            with st.status(f"[A] {date_str}", expanded=False):
                res_a = run_single_day(
                    client_a, model_a, portfolio_a, date_str, universe,
                    env_config, market_calc, enable_thinking, temperature, max_turns,
                )
                results_a.append(res_a)
                _render_day_result(res_a, "模型 A")

        with col_b:
            with st.status(f"[B] {date_str}", expanded=False):
                res_b = run_single_day(
                    client_b, model_b, portfolio_b, date_str, universe,
                    env_config, market_calc, enable_thinking, temperature, max_turns,
                )
                results_b.append(res_b)
                _render_day_result(res_b, "模型 B")

    progress.empty()

    st.divider()
    st.header("汇总对比")

    nav_a_final = results_a[-1].nav_after if results_a else initial_cash
    nav_b_final = results_b[-1].nav_after if results_b else initial_cash
    total_ret_a = nav_a_final / initial_cash - 1
    total_ret_b = nav_b_final / initial_cash - 1
    total_trades_a = sum(len(r.trades) for r in results_a)
    total_trades_b = sum(len(r.trades) for r in results_b)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        st.subheader("模型 A (Baseline)")
        st.metric("累计收益", f"{total_ret_a:+.2%}")
        st.metric("最终 NAV", f"¥{nav_a_final:,.0f}")
        st.metric("总交易次数", total_trades_a)

    with col2:
        st.subheader("对比")
        diff = total_ret_b - total_ret_a
        st.metric("B 超额收益", f"{diff:+.2%}",
                  delta=f"{diff:+.2%}", delta_color="normal")
        winner = "模型 B" if total_ret_b > total_ret_a else "模型 A" if total_ret_a > total_ret_b else "平局"
        st.metric("胜出", winner)

    with col3:
        st.subheader("模型 B (Fine-tuned)")
        st.metric("累计收益", f"{total_ret_b:+.2%}")
        st.metric("最终 NAV", f"¥{nav_b_final:,.0f}")
        st.metric("总交易次数", total_trades_b)

    # ──────────────── NAV 曲线 ────────────────

    st.subheader("NAV 曲线")

    import plotly.graph_objects as go

    dates_plot = [r.date for r in results_a]
    navs_a = [initial_cash] + [r.nav_after for r in results_a]
    navs_b = [initial_cash] + [r.nav_after for r in results_b]
    x_labels = ["初始"] + dates_plot

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x_labels, y=navs_a, mode="lines+markers", name="A (Baseline)",
        line=dict(color="#636EFA"),
    ))
    fig.add_trace(go.Scatter(
        x=x_labels, y=navs_b, mode="lines+markers", name="B (Fine-tuned)",
        line=dict(color="#EF553B"),
    ))
    fig.update_layout(
        xaxis_title="交易日", yaxis_title="NAV (¥)",
        height=400, hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ──────────────── 每日明细表 ────────────────

    st.subheader("每日明细")

    rows = []
    for ra, rb in zip(results_a, results_b):
        ret_a = (ra.nav_after / ra.nav_before - 1) if ra.nav_before > 0 else 0
        ret_b = (rb.nav_after / rb.nav_before - 1) if rb.nav_before > 0 else 0
        trades_a = ", ".join(f"{t['action']} {t['symbol']} x{t['shares']}" for t in ra.trades) or "(hold)"
        trades_b = ", ".join(f"{t['action']} {t['symbol']} x{t['shares']}" for t in rb.trades) or "(hold)"
        rows.append({
            "日期": ra.date,
            "A 日收益": f"{ret_a:+.2%}",
            "A NAV": f"{ra.nav_after:,.0f}",
            "A 交易": trades_a,
            "B 日收益": f"{ret_b:+.2%}",
            "B NAV": f"{rb.nav_after:,.0f}",
            "B 交易": trades_b,
        })

    import pandas as pd
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # 保存结果
    log_path = _PROJECT_ROOT / "logs" / "model_compare.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_data = {
        "config": {
            "model_a": model_a, "model_b": model_b,
            "dates": trade_dates, "initial_cash": initial_cash,
        },
        "results_a": [{"date": r.date, "nav_before": r.nav_before, "nav_after": r.nav_after,
                        "trades": r.trades, "turns": r.turns} for r in results_a],
        "results_b": [{"date": r.date, "nav_before": r.nav_before, "nav_after": r.nav_after,
                        "trades": r.trades, "turns": r.turns} for r in results_b],
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    st.caption(f"结果已保存到 {log_path}")
