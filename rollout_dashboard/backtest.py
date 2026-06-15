"""
Backtest — 连续多日交易回测面板

配置初始持仓（股票代码 + 持仓数量）和现金，连接模型 API，
在连续 N 个交易日上运行 Agent 自动交易，展示完整思考 + 工具调用 + 交易过程。

启动方式:
    cd rollout_dashboard && uv run streamlit run backtest.py
"""

from __future__ import annotations

import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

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
    format_portfolio_stats,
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
import streamlit as st  # noqa: E402

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Backtest", page_icon="", layout="wide")
st.title("连续回测")

# ---------------------------------------------------------------------------
# Tools Schema — 与训练时完全一致
# ---------------------------------------------------------------------------


def _build_tools_schema() -> list[dict]:
    """从实际工具函数生成 OpenAI tool schema，与训练时 get_openai_tool_schema() 逻辑一致。"""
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


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class TurnLog:
    """单轮对话的详细日志。"""
    thinking: str = ""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)


@dataclass
class BacktestResult:
    date: str
    nav_before: float
    nav_after: float
    trades: list[dict] = field(default_factory=list)
    turns: int = 0
    error: str | None = None
    logs: list[TurnLog] = field(default_factory=list)
    final_positions: list[dict] = field(default_factory=list)
    final_cash: float = 0.0


# ---------------------------------------------------------------------------
# Core: run single day backtest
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
    status_container,
) -> BacktestResult:
    """运行单日交易回测，实时流式展示过程。"""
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

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg},
    ]

    actions_this_day = 0
    max_actions = len(universe) if universe else env_config.max_actions_per_day
    done = False
    turn = 0
    trade_records = []
    turn_logs: list[TurnLog] = []

    # 在 status_container 中展示 system prompt 和 user msg
    with status_container:
        with st.expander("System Prompt", expanded=False):
            st.markdown(system_prompt)
        st.markdown("**User**")
        st.info(user_msg)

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
            return BacktestResult(
                date=date_str, nav_before=nav_before,
                nav_after=portfolio.get_nav(), turns=turn,
                error=str(e),
            )

        choice = response.choices[0]
        assistant_msg = choice.message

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

        # 实时渲染当前轮
        with status_container:
            st.markdown("---")
            st.markdown(f"**Assistant (Turn {turn})**")

            if turn_log.thinking:
                with st.expander("Thinking", expanded=True):
                    st.markdown(turn_log.thinking)

            if turn_log.content:
                st.markdown(turn_log.content)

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

                # 实时渲染交易动作
                with status_container:
                    if action_type == "stop":
                        st.warning("TakeAction(type=\"stop\")")
                    elif action_type in ("buy", "sell"):
                        color = "red" if action_type == "sell" else "green"
                        label = "SELL" if action_type == "sell" else "BUY"
                        st.markdown(f":{color}[**{label}**] **{symbol}** x{amount}")
                        if reasoning:
                            st.caption(reasoning)

                    if "交易日结束" in result_text:
                        st.caption(result_text)
                    else:
                        st.success(result_text)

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

                # 实时渲染数据工具调用
                with status_container:
                    args_str = ", ".join(
                        f"{k}={json.dumps(v, ensure_ascii=False)}"
                        for k, v in args.items()
                    )
                    st.code(f"{func_name}({args_str})", language="python")
                    st.success(result_text)

                messages.append({
                    "role": "tool", "tool_call_id": tc.id,
                    "content": result_text,
                })

        turn_logs.append(turn_log)

    if not done:
        update_portfolio_prices(portfolio, date_str)

    nav_after = portfolio.get_nav()

    final_positions = [
        {
            "symbol": sym,
            "shares": pos.shares,
            "cost": pos.cost_basis,
            "price": pos.current_price,
            "market_value": pos.market_value,
            "pnl_pct": pos.unrealized_pnl_pct,
        }
        for sym, pos in portfolio.positions.items()
    ]

    return BacktestResult(
        date=date_str, nav_before=nav_before, nav_after=nav_after,
        trades=trade_records, turns=turn, logs=turn_logs,
        final_positions=final_positions, final_cash=portfolio.cash,
    )


# ---------------------------------------------------------------------------
# Sidebar: 配置
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("模型配置")
    base_url = st.text_input("API Base URL", value="http://localhost:8000/v1",
                             help="vLLM / OpenAI 兼容 API 地址")
    api_key = st.text_input("API Key", value="empty", type="password",
                            help="本地 vLLM 填 empty，外部 API 填真实 key")
    model_name = st.text_input("Model Name", value="/data/models/Qwen/Qwen3.5-4B",
                               help="模型名称或路径")

    st.divider()
    st.header("交易日")
    trade_date = st.date_input("起始日期", value=None, help="连续交易的第一天")
    num_days = st.number_input("连续交易天数", value=1, min_value=1, max_value=30)

    st.divider()
    st.header("初始资金")
    initial_cash = st.number_input("现金 (元)", value=1_000_000, step=100_000,
                                   min_value=0, max_value=10_000_000)

    st.divider()
    st.header("初始持仓")
    st.caption("配置初始持仓的股票代码和数量（留空表示空仓）")

    # 动态添加持仓行
    if "position_rows" not in st.session_state:
        st.session_state.position_rows = []

    def add_position_row():
        st.session_state.position_rows.append({"symbol": "", "shares": 0})

    def remove_position_row(idx):
        st.session_state.position_rows.pop(idx)

    for i, row in enumerate(st.session_state.position_rows):
        col1, col2, col3 = st.columns([3, 2, 1])
        with col1:
            st.session_state.position_rows[i]["symbol"] = st.text_input(
                "股票代码", value=row["symbol"], key=f"sym_{i}",
                placeholder="如 SH600519",
                label_visibility="collapsed",
            )
        with col2:
            st.session_state.position_rows[i]["shares"] = st.number_input(
                "股数", value=row["shares"], step=100, min_value=0,
                key=f"shares_{i}", label_visibility="collapsed",
            )
        with col3:
            st.button("X", key=f"del_{i}", on_click=remove_position_row, args=(i,))

    st.button("+ 添加持仓", on_click=add_position_row, use_container_width=True)

    st.divider()
    st.header("股票池")
    universe = st.multiselect(
        "可交易股票池", options=DEFAULT_UNIVERSE, default=DEFAULT_UNIVERSE[:3],
        accept_new_options=True,
        help="Agent 可交易的股票范围",
    )

    st.divider()
    st.header("推理参数")
    _default_qlib_dir = str(_PROJECT_ROOT / "data" / "qlib_data" / "cn_data")
    qlib_data_dir = st.text_input("Qlib 数据目录", value=_default_qlib_dir)
    enable_thinking = st.checkbox("启用 Thinking Mode", value=True)
    max_turns = st.slider("最大轮数", min_value=3, max_value=20, value=10)
    temperature = st.slider("Temperature", min_value=0.0, max_value=2.0, value=0.6, step=0.1)

    st.divider()
    run_btn = st.button("开始回测", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Main: 执行回测
# ---------------------------------------------------------------------------

if run_btn:
    if not trade_date:
        st.error("请选择起始日期")
        st.stop()
    if not universe:
        st.error("请选择至少一只股票到股票池")
        st.stop()

    # 初始化 Qlib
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
    start_str = trade_date.strftime("%Y-%m-%d")
    try:
        start_idx = cal.index(start_str)
    except ValueError:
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

    # 构建 Portfolio
    env_config = EnvConfig(qlib_data_dir=qlib_data_dir)
    portfolio = Portfolio(
        initial_cash=initial_cash,
        open_cost=env_config.open_cost,
        close_cost=env_config.close_cost,
        min_cost=env_config.min_cost,
        slippage_rate=env_config.slippage_rate,
    )

    # 加载初始持仓（使用第一个交易日的价格）
    first_date = trade_dates[0]
    positions_for_display = []
    init_position_value = 0.0
    for row in st.session_state.position_rows:
        sym = row["symbol"].strip().upper()
        shares = int(row["shares"])
        if sym and shares > 0:
            price = get_current_price(sym, first_date)
            if price is None:
                st.warning(f"无法获取 {sym} 在 {first_date} 的价格，跳过该持仓")
                continue
            try:
                t_idx = cal.index(first_date)
                prev_date = cal[t_idx - 1] if t_idx > 0 else first_date
            except (ValueError, IndexError):
                prev_date = first_date
            portfolio.add_initial_position(sym, shares, price, prev_date)
            mv = shares * price
            init_position_value += mv
            positions_for_display.append({
                "symbol": sym, "shares": shares, "price": price, "market_value": mv,
            })

    initial_nav = portfolio.get_nav()

    # 展示初始状态
    m_cols = st.columns(4)
    with m_cols[0]:
        st.metric("总资产", f"{initial_nav:,.0f}")
    with m_cols[1]:
        st.metric("现金", f"{portfolio.cash:,.0f}")
    with m_cols[2]:
        st.metric("持仓市值", f"{init_position_value:,.0f}")
    with m_cols[3]:
        st.metric("持仓只数", len(positions_for_display))

    if positions_for_display:
        st.markdown("**初始持仓明细**")
        import pandas as pd
        df_pos = pd.DataFrame(positions_for_display)
        df_pos.columns = ["股票代码", "股数", "价格", "市值"]
        st.dataframe(df_pos, use_container_width=True, hide_index=True)

    # 运行多日回测
    market_calc = MarketStateCalculator(env_config)
    client = openai.OpenAI(base_url=base_url, api_key=api_key)

    results: list[BacktestResult] = []
    progress = st.progress(0, text="开始回测...")

    for i, date_str in enumerate(trade_dates):
        progress.progress((i + 1) / len(trade_dates), text=f"Day {i+1}/{len(trade_dates)}: {date_str}")

        with st.status(f"Day {i+1}: {date_str}", expanded=False) as day_status:
            result_container = st.container()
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
                status_container=result_container,
            )
            results.append(res)

            # 单日摘要
            if res.error:
                st.error(f"错误: {res.error}")
                day_status.update(label=f"Day {i+1}: {date_str} (错误)", state="error")
            else:
                ret = (res.nav_after / res.nav_before - 1) if res.nav_before > 0 else 0
                trades_str = ", ".join(
                    f"{t['action']} {t['symbol']} x{t['shares']}" for t in res.trades
                ) or "(hold)"
                st.write(f"NAV {res.nav_before:,.0f} -> {res.nav_after:,.0f} ({ret:+.2%}) | {trades_str}")
                day_status.update(label=f"Day {i+1}: {date_str} ({ret:+.2%})", state="complete")

    progress.empty()

    # ──────────────── 汇总 ────────────────

    st.divider()
    st.header("回测汇总")

    final_nav = results[-1].nav_after if results else initial_nav
    total_ret = final_nav / initial_nav - 1
    total_trades = sum(len(r.trades) for r in results)

    r_cols = st.columns(5)
    with r_cols[0]:
        st.metric("期初总资产", f"{initial_nav:,.0f}")
    with r_cols[1]:
        st.metric("期末总资产", f"{final_nav:,.0f}")
    with r_cols[2]:
        st.metric("累计收益", f"{total_ret:+.2%}")
    with r_cols[3]:
        st.metric("总交易次数", total_trades)
    with r_cols[4]:
        st.metric("交易天数", len(trade_dates))

    # 最终持仓
    last_res = results[-1] if results else None
    if last_res and last_res.final_positions:
        st.markdown("**最终持仓**")
        import pandas as pd
        df_final = pd.DataFrame(last_res.final_positions)
        df_final.columns = ["股票", "股数", "成本", "现价", "市值", "浮盈%"]
        df_final["浮盈%"] = df_final["浮盈%"].apply(lambda x: f"{x:+.2%}")
        st.dataframe(df_final, use_container_width=True, hide_index=True)
    elif last_res:
        st.info("最终持仓: 空仓")

    if last_res:
        st.caption(f"最终现金: {last_res.final_cash:,.2f}")

    # ──────────────── NAV 曲线 ────────────────

    if len(results) > 1:
        st.subheader("NAV 曲线")

        import plotly.graph_objects as go

        dates_plot = [r.date for r in results]
        navs = [initial_nav] + [r.nav_after for r in results]
        x_labels = ["初始"] + dates_plot

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=x_labels, y=navs, mode="lines+markers", name="NAV",
            line=dict(color="#636EFA"),
        ))
        fig.update_layout(
            xaxis_title="交易日", yaxis_title="NAV",
            height=400, hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ──────────────── 每日明细表 ────────────────

    st.subheader("每日明细")

    import pandas as pd
    rows = []
    for res in results:
        ret = (res.nav_after / res.nav_before - 1) if res.nav_before > 0 else 0
        trades_str = ", ".join(
            f"{t['action']} {t['symbol']} x{t['shares']}" for t in res.trades
        ) or "(hold)"
        rows.append({
            "日期": res.date,
            "日收益": f"{ret:+.2%}",
            "NAV": f"{res.nav_after:,.0f}",
            "交易": trades_str,
            "轮数": res.turns,
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # 保存结果
    log_path = _PROJECT_ROOT / "logs" / "backtest_result.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_data = {
        "config": {
            "model": model_name,
            "dates": trade_dates,
            "initial_cash": initial_cash,
            "initial_positions": positions_for_display,
            "universe": universe,
        },
        "results": [{
            "date": r.date, "nav_before": r.nav_before, "nav_after": r.nav_after,
            "trades": r.trades, "turns": r.turns,
            "final_positions": r.final_positions, "final_cash": r.final_cash,
            "error": r.error,
        } for r in results],
    }
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    st.caption(f"结果已保存到 {log_path}")
