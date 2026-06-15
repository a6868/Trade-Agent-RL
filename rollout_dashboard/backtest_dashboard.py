"""
Backtest Dashboard — 可视化 backtest_cli.py 生成的 JSON 记录

加载回测结果 JSON，展示 NAV 曲线、每日收益、交易明细、Agent 思考过程。

启动方式:
    cd rollout_dashboard && uv run streamlit run backtest_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LOG = _PROJECT_ROOT / "logs" / "backtest_result.json"

st.set_page_config(page_title="Backtest Dashboard", layout="wide")
st.title("Backtest Dashboard")

# ---------------------------------------------------------------------------
# Sidebar: 加载数据
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("数据源")
    upload = st.file_uploader("上传 JSON 文件", type=["json"])
    local_path = st.text_input("或输入本地路径", value=str(_DEFAULT_LOG))
    load_btn = st.button("加载", type="primary", use_container_width=True)


@st.cache_data
def load_data(content: str) -> dict:
    return json.loads(content)


data = None
if upload is not None:
    data = load_data(upload.read().decode("utf-8"))
elif load_btn and Path(local_path).exists():
    data = load_data(Path(local_path).read_text(encoding="utf-8"))
elif _DEFAULT_LOG.exists() and not load_btn:
    data = load_data(_DEFAULT_LOG.read_text(encoding="utf-8"))

if data is None:
    st.info("请加载回测结果 JSON 文件。")
    st.stop()

config = data["config"]
summary = data["summary"]
days = data["days"]

# ---------------------------------------------------------------------------
# 顶部：配置 & 汇总
# ---------------------------------------------------------------------------

st.subheader("回测配置")
cfg_cols = st.columns(5)
with cfg_cols[0]:
    st.metric("模型", config.get("model", "N/A"))
with cfg_cols[1]:
    st.metric("日期范围", f"{config['start_date']} ~ {config['end_date']}")
with cfg_cols[2]:
    st.metric("交易天数", config["num_days"])
with cfg_cols[3]:
    st.metric("初始资金", f"{config['initial_cash']:,.0f}")
with cfg_cols[4]:
    st.metric("股票池", ", ".join(config["universe"]))

if config.get("initial_positions"):
    st.caption(f"初始持仓: {config['initial_positions']}")

st.divider()
st.subheader("回测汇总")

s_cols = st.columns(5)
with s_cols[0]:
    st.metric("期初 NAV", f"{config['initial_nav']:,.0f}")
with s_cols[1]:
    st.metric("期末 NAV", f"{summary['final_nav']:,.0f}")
with s_cols[2]:
    tr = summary["total_return"]
    st.metric("累计收益", f"{tr:+.2%}",
              delta=f"{tr:+.2%}", delta_color="normal")
with s_cols[3]:
    st.metric("总交易次数", summary["total_trades"])
with s_cols[4]:
    win_days = sum(1 for d in days if d.get("daily_return", 0) > 0)
    st.metric("胜率(天)", f"{win_days}/{len(days)}")

# ---------------------------------------------------------------------------
# NAV 曲线
# ---------------------------------------------------------------------------

st.divider()
st.subheader("NAV 曲线")

navs = [config["initial_nav"]] + [d["nav_after"] for d in days]
dates_plot = ["初始"] + [d["date"] for d in days]

fig_nav = go.Figure()
fig_nav.add_trace(go.Scatter(
    x=dates_plot, y=navs, mode="lines+markers", name="NAV",
    line=dict(color="#636EFA", width=2),
    hovertemplate="%{x}<br>NAV: %{y:,.0f}<extra></extra>",
))
fig_nav.update_layout(
    xaxis_title="交易日", yaxis_title="NAV",
    height=400, hovermode="x unified",
    yaxis=dict(tickformat=","),
)
st.plotly_chart(fig_nav, use_container_width=True)

# ---------------------------------------------------------------------------
# 日收益柱状图
# ---------------------------------------------------------------------------

st.subheader("每日收益")

ret_dates = [d["date"] for d in days]
ret_values = [d.get("daily_return", 0) * 100 for d in days]
colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in ret_values]

fig_ret = go.Figure()
fig_ret.add_trace(go.Bar(
    x=ret_dates, y=ret_values, marker_color=colors,
    hovertemplate="%{x}<br>收益: %{y:.2f}%<extra></extra>",
))
fig_ret.update_layout(
    xaxis_title="交易日", yaxis_title="日收益 (%)",
    height=350, hovermode="x unified",
)
st.plotly_chart(fig_ret, use_container_width=True)

# ---------------------------------------------------------------------------
# 每日明细表
# ---------------------------------------------------------------------------

st.subheader("每日明细")

rows = []
for d in days:
    trades_str = ", ".join(
        f"{t['action']} {t['symbol']} x{t['shares']}" for t in d.get("trades", [])
    ) or "(hold)"
    rows.append({
        "日期": d["date"],
        "日收益": f"{d.get('daily_return', 0):+.2%}",
        "NAV": f"{d['nav_after']:,.0f}",
        "交易": trades_str,
        "轮数": d.get("turns", 0),
        "错误": d.get("error") or "",
    })

df_daily = pd.DataFrame(rows)
st.dataframe(df_daily, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 最终持仓
# ---------------------------------------------------------------------------

last_day = days[-1] if days else None
if last_day and last_day.get("final_positions"):
    st.subheader("最终持仓")
    df_pos = pd.DataFrame(last_day["final_positions"])
    rename = {
        "symbol": "股票", "shares": "股数", "cost": "成本",
        "price": "现价", "market_value": "市值", "pnl_pct": "浮盈",
    }
    df_pos = df_pos.rename(columns={k: v for k, v in rename.items() if k in df_pos.columns})
    if "浮盈" in df_pos.columns:
        df_pos["浮盈"] = df_pos["浮盈"].apply(lambda x: f"{x:+.2%}")
    st.dataframe(df_pos, use_container_width=True, hide_index=True)
    st.caption(f"最终现金: {last_day.get('final_cash', 0):,.2f}")

# ---------------------------------------------------------------------------
# 交易记录汇总
# ---------------------------------------------------------------------------

all_trades = []
for d in days:
    for t in d.get("trades", []):
        all_trades.append({
            "日期": d["date"],
            "操作": t["action"],
            "股票": t["symbol"],
            "股数": t["shares"],
            "价格": f"{t['price']:.2f}",
            "理由": t.get("reasoning", ""),
        })

if all_trades:
    st.divider()
    st.subheader("全部交易记录")
    st.dataframe(pd.DataFrame(all_trades), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Agent 思考过程（按天展开）
# ---------------------------------------------------------------------------

st.divider()
st.subheader("Agent 推理过程")

selected_day = st.selectbox(
    "选择交易日",
    options=range(len(days)),
    format_func=lambda i: f"{days[i]['date']} ({days[i].get('daily_return', 0):+.2%})",
)

day = days[selected_day]
turn_logs = day.get("turn_logs", [])

if not turn_logs:
    st.info("该日无推理记录。")
else:
    for tl in turn_logs:
        turn_num = tl.get("turn", 0)
        elapsed = tl.get("elapsed_s", 0)
        usage = tl.get("usage")
        usage_str = (
            f"prompt={usage['prompt_tokens']} completion={usage['completion_tokens']}"
            if usage else ""
        )

        with st.expander(
            f"Turn {turn_num} ({elapsed:.1f}s {usage_str})",
            expanded=(turn_num == 1),
        ):
            # Thinking
            thinking = tl.get("thinking", "")
            if thinking:
                st.markdown("**Thinking**")
                st.text(thinking[:3000] + ("..." if len(thinking) > 3000 else ""))

            # Content
            content = tl.get("content", "")
            if content:
                st.markdown("**Content**")
                st.markdown(content)

            # Tool calls
            tool_calls = tl.get("tool_calls", [])
            if tool_calls:
                st.markdown(f"**Tool Calls** ({len(tool_calls)})")
                for tc in tool_calls:
                    name = tc.get("name", "")
                    args = tc.get("arguments", {})
                    result = tc.get("result", "")

                    args_str = ", ".join(
                        f"{k}={json.dumps(v, ensure_ascii=False)}"
                        for k, v in args.items()
                    )
                    st.code(f"{name}({args_str})", language="python")

                    # 截断过长结果
                    if len(result) > 2000:
                        st.text(result[:2000] + f"\n... (共 {len(result)} 字符)")
                    else:
                        st.text(result)
