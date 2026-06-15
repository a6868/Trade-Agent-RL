"""
Multi-Model Backtest Compare — 叠加多个 backtest_cli.py 输出的 JSON

加载 N 个回测结果 JSON，在同一张图上叠加对比 NAV 曲线 / 日收益 / 交易统计。

启动方式:
    cd rollout_dashboard && uv run streamlit run multi_compare.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LOG_DIR = _PROJECT_ROOT / "logs"

st.set_page_config(page_title="Multi-Model Backtest Compare", layout="wide")
st.title("Multi-Model Backtest Compare")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def derive_tag(data: dict, fallback: str) -> str:
    model = data.get("config", {}).get("model", "")
    if model:
        return model.rstrip("/").split("/")[-1]
    return fallback


def normalize_run_data(data: dict) -> tuple[dict, str | None]:
    """
    把不同来源的 backtest JSON 规范化到 multi_compare 期望的结构:
      data["config"]["start_date"/"end_date"/"num_days"/"initial_nav"/"universe"/"initial_positions"]
      data["days"][i]["daily_return"/"nav_before"/"nav_after"/"trades"/...]
      data["summary"]["num_days"/"final_nav"/"total_return"/"total_trades"]

    兼容:
      - backtest_cli.py 早期/不完整输出（缺 summary）
      - backtest.py (Streamlit) 输出：把 results 当成 days

    返回 (data, err)；err 非 None 时表示这条数据无法使用。
    """
    if not isinstance(data, dict):
        return data, "JSON 顶层不是 dict"

    # backtest.py 用 results；backtest_cli.py 用 days
    if "days" not in data and "results" in data:
        data["days"] = data["results"]
    if "days" not in data or not isinstance(data["days"], list):
        return data, "缺 days/results 字段或类型不是 list"

    data.setdefault("config", {})
    cfg = data["config"]
    days = data["days"]

    # 每天补 daily_return
    for d in days:
        if "daily_return" not in d or d.get("daily_return") is None:
            nb = d.get("nav_before", 0) or 0
            na = d.get("nav_after", 0) or 0
            d["daily_return"] = (na / nb - 1) if nb > 0 else 0

    # 补 config 必填项
    if "start_date" not in cfg and days:
        cfg["start_date"] = days[0].get("date", "")
    if "end_date" not in cfg and days:
        cfg["end_date"] = days[-1].get("date", "")
    cfg.setdefault("num_days", len(days))
    cfg.setdefault("universe", [])
    cfg.setdefault("initial_positions", [])

    if "initial_nav" not in cfg:
        if days:
            cfg["initial_nav"] = days[0].get("nav_before") or cfg.get("initial_cash", 0)
        else:
            cfg["initial_nav"] = cfg.get("initial_cash", 0)
    cfg.setdefault("initial_cash", cfg["initial_nav"])

    # 补 summary
    if "summary" not in data:
        initial_nav = cfg.get("initial_nav", 0) or 0
        final_nav = (days[-1].get("nav_after") if days else initial_nav) or initial_nav
        total_return = (final_nav / initial_nav - 1) if initial_nav > 0 else 0
        total_trades = sum(len(d.get("trades", []) or []) for d in days)
        data["summary"] = {
            "num_days": len(days),
            "final_nav": final_nav,
            "total_return": total_return,
            "total_trades": total_trades,
        }

    return data, None


def add_run(source: str, data: dict, fallback_name: str) -> None:
    existing = {r["source"] for r in st.session_state.runs}
    if source in existing:
        return
    data, err = normalize_run_data(data)
    if err:
        st.error(f"{source}: {err}")
        return
    st.session_state.runs.append({
        "tag": derive_tag(data, fallback_name),
        "source": source,
        "data": data,
    })


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

if "runs" not in st.session_state:
    st.session_state.runs: list[dict[str, Any]] = []

with st.sidebar:
    st.header("加载结果")

    uploads = st.file_uploader(
        "上传 JSON（可多选）", type=["json"], accept_multiple_files=True,
    )
    if uploads:
        for up in uploads:
            try:
                data = json.loads(up.read().decode("utf-8"))
                add_run(f"upload:{up.name}", data, up.name.replace(".json", ""))
            except Exception as e:
                st.error(f"{up.name}: {e}")

    st.markdown("---")
    paths_text = st.text_area(
        "本地路径（每行一个）",
        value=str(_DEFAULT_LOG_DIR / "backtest_result.json"),
        height=120,
    )
    if st.button("加载本地路径", use_container_width=True):
        for line in paths_text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            p = Path(line)
            if not p.exists():
                st.error(f"未找到: {line}")
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                add_run(f"path:{p.resolve()}", data, p.stem)
            except Exception as e:
                st.error(f"{line}: {e}")

    st.markdown("---")
    st.subheader("已加载")
    if not st.session_state.runs:
        st.caption("（无）")
    else:
        del_idx = None
        for idx, r in enumerate(st.session_state.runs):
            col_t, col_x = st.columns([4, 1])
            with col_t:
                r["tag"] = st.text_input(
                    f"#{idx + 1} 标签",
                    value=r["tag"],
                    key=f"tag_{r['source']}",
                    label_visibility="collapsed",
                )
            with col_x:
                if st.button("✕", key=f"del_{r['source']}", use_container_width=True):
                    del_idx = idx
        if del_idx is not None:
            st.session_state.runs.pop(del_idx)
            st.rerun()

        if st.button("清空全部", use_container_width=True):
            st.session_state.runs = []
            st.rerun()

runs = st.session_state.runs

if not runs:
    st.info("请在侧边栏加载至少一个回测结果 JSON。")
    st.stop()

# 防止 tag 重复（同名 tag 会让 plotly 颜色映射塌缩）
seen_tags: dict[str, int] = {}
for r in runs:
    base = r["tag"]
    if base in seen_tags:
        seen_tags[base] += 1
        r["tag"] = f"{base}#{seen_tags[base]}"
    else:
        seen_tags[base] = 1


# ---------------------------------------------------------------------------
# 给每笔 trade 标注实现盈亏（按平均成本法回放）
# JSON 里没有 cost_basis 字段，前端自己 walk 一遍 trades 算
# ---------------------------------------------------------------------------

def _annotate_trades_with_pnl(days: list[dict]) -> None:
    """对每个 sell trade 注入 _avg_cost / _realized_abs / _realized_pct。"""
    positions: dict[str, dict[str, float]] = {}  # sym -> {shares, total_cost}
    for day in days:
        for trade in day.get("trades", []) or []:
            sym = trade.get("symbol", "")
            shares = trade.get("shares", 0) or 0
            price = trade.get("price", 0) or 0
            action = trade.get("action", "")

            if action == "buy":
                pos = positions.setdefault(sym, {"shares": 0.0, "total_cost": 0.0})
                pos["shares"] += shares
                pos["total_cost"] += shares * price
            elif action == "sell":
                pos = positions.get(sym, {"shares": 0.0, "total_cost": 0.0})
                if pos["shares"] > 0:
                    avg_cost = pos["total_cost"] / pos["shares"]
                    sold = min(shares, pos["shares"])
                    trade["_avg_cost"] = avg_cost
                    trade["_realized_abs"] = (price - avg_cost) * sold
                    trade["_realized_pct"] = (
                        (price - avg_cost) / avg_cost if avg_cost > 0 else 0
                    )
                    pos["total_cost"] -= avg_cost * sold
                    pos["shares"] -= sold
                    if pos["shares"] <= 1e-9:
                        pos["shares"] = 0.0
                        pos["total_cost"] = 0.0


for r in runs:
    _annotate_trades_with_pnl(r["data"].get("days", []))


def format_trade_str(t: dict) -> str:
    """格式化单笔 trade：buy 显示价，sell 显示价+实现盈亏。"""
    sym = t.get("symbol", "")
    shares = t.get("shares", 0)
    price = t.get("price", 0) or 0
    action = t.get("action", "")
    base = f"{action} {sym} x{shares} @ {price:.2f}"
    if action == "sell" and "_realized_pct" in t:
        pct = t["_realized_pct"] * 100
        abs_pnl = t["_realized_abs"]
        base += f" ({pct:+.2f}%, {abs_pnl:+,.0f}元)"
    return base


palette = (
    px.colors.qualitative.Set2
    + px.colors.qualitative.Set3
    + px.colors.qualitative.Pastel
)
color_map = {r["tag"]: palette[i % len(palette)] for i, r in enumerate(runs)}


# ---------------------------------------------------------------------------
# 选项
# ---------------------------------------------------------------------------

opt_cols = st.columns([1, 1, 2])
with opt_cols[0]:
    align_mode = st.radio(
        "对齐方式", options=["按日期", "按交易日序号"],
        index=0, horizontal=True,
    )
with opt_cols[1]:
    nav_mode = st.radio(
        "NAV 显示", options=["相对收益 (%)", "绝对 NAV"],
        index=0, horizontal=True,
    )


# ---------------------------------------------------------------------------
# 汇总表
# ---------------------------------------------------------------------------

st.subheader("汇总")

summary_rows = []
for r in runs:
    cfg = r["data"]["config"]
    summ = r["data"]["summary"]
    days = r["data"]["days"]
    win = sum(1 for d in days if d.get("daily_return", 0) > 0)
    err = sum(1 for d in days if d.get("error"))
    avg_turns = sum(d.get("turns", 0) for d in days) / max(len(days), 1)
    summary_rows.append({
        "标签": r["tag"],
        "模型": cfg.get("model", "N/A"),
        "日期范围": f"{cfg['start_date']} ~ {cfg['end_date']}",
        "天数": summ["num_days"],
        "期初 NAV": f"{cfg['initial_nav']:,.0f}",
        "期末 NAV": f"{summ['final_nav']:,.0f}",
        "累计收益": f"{summ['total_return']:+.2%}",
        "总交易": summ["total_trades"],
        "胜天数": f"{win}/{summ['num_days']}",
        "异常天数": err,
        "平均轮数": f"{avg_turns:.1f}",
    })

st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# NAV 叠加曲线
# ---------------------------------------------------------------------------

st.divider()
st.subheader("NAV 曲线")

fig_nav = go.Figure()
for r in runs:
    cfg = r["data"]["config"]
    days = r["data"]["days"]
    init_nav = cfg["initial_nav"]

    nav_after = [d["nav_after"] for d in days]
    if align_mode == "按日期":
        xs: list[Any] = [d["date"] for d in days]
    else:
        xs = list(range(1, len(days) + 1))

    if nav_mode == "相对收益 (%)":
        ys = [(v / init_nav - 1) * 100 for v in nav_after]
        ytitle = "累计收益 (%)"
        hover = "%{x}<br>" + r["tag"] + ": %{y:+.2f}%<extra></extra>"
    else:
        ys = nav_after
        ytitle = "NAV"
        hover = "%{x}<br>" + r["tag"] + ": %{y:,.0f}<extra></extra>"

    fig_nav.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers", name=r["tag"],
        line=dict(color=color_map[r["tag"]], width=2),
        hovertemplate=hover,
    ))

xtitle = "交易日" if align_mode == "按日期" else "交易日序号"
fig_nav.update_layout(
    xaxis_title=xtitle, yaxis_title=ytitle,
    height=450, hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
if nav_mode == "相对收益 (%)":
    fig_nav.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1)
st.plotly_chart(fig_nav, use_container_width=True)


# ---------------------------------------------------------------------------
# 每日收益对比 (分组柱)
# ---------------------------------------------------------------------------

st.subheader("每日收益")

daily_rows = []
for r in runs:
    for i, d in enumerate(r["data"]["days"]):
        daily_rows.append({
            "标签": r["tag"],
            "date": d["date"],
            "day_idx": i + 1,
            "日收益(%)": (d.get("daily_return", 0) or 0) * 100,
        })

df_daily = pd.DataFrame(daily_rows)
x_col = "date" if align_mode == "按日期" else "day_idx"

fig_daily = px.bar(
    df_daily, x=x_col, y="日收益(%)", color="标签", barmode="group",
    color_discrete_map=color_map,
    labels={x_col: "交易日" if align_mode == "按日期" else "交易日序号"},
)
fig_daily.update_layout(height=380, hovermode="x unified")
fig_daily.add_hline(y=0, line_dash="dash", line_color="gray", line_width=1)
st.plotly_chart(fig_daily, use_container_width=True)


# ---------------------------------------------------------------------------
# 交易行为对比
# ---------------------------------------------------------------------------

st.subheader("交易行为")

behavior_rows = []
for r in runs:
    days = r["data"]["days"]
    n_trades = sum(len(d.get("trades", [])) for d in days)
    n_buys = sum(1 for d in days for t in d.get("trades", []) if t.get("action") == "buy")
    n_sells = sum(1 for d in days for t in d.get("trades", []) if t.get("action") == "sell")
    n_hold = sum(1 for d in days if not d.get("trades"))
    behavior_rows.append({
        "标签": r["tag"], "买入": n_buys, "卖出": n_sells,
        "空仓天": n_hold, "总交易": n_trades,
    })

df_behavior = pd.DataFrame(behavior_rows)
b_cols = st.columns([2, 3])
with b_cols[0]:
    st.dataframe(df_behavior, use_container_width=True, hide_index=True)
with b_cols[1]:
    df_long = df_behavior.melt(
        id_vars="标签", value_vars=["买入", "卖出", "空仓天"],
        var_name="类型", value_name="次数",
    )
    fig_b = px.bar(
        df_long, x="标签", y="次数", color="类型", barmode="group",
        height=320,
    )
    st.plotly_chart(fig_b, use_container_width=True)


# ---------------------------------------------------------------------------
# 每日明细 (按模型展开)
# ---------------------------------------------------------------------------

st.divider()
st.subheader("每日明细")

for r in runs:
    days = r["data"]["days"]
    with st.expander(f"{r['tag']}  ({len(days)} 天)"):
        rows = []
        for d in days:
            trades = d.get("trades", []) or []
            trades_str = "\n".join(format_trade_str(t) for t in trades) or "(hold)"
            # 当日所有 sell 的累计实现盈亏（同 symbol 可能多笔）
            day_realized = sum(
                t.get("_realized_abs", 0) or 0 for t in trades if t.get("action") == "sell"
            )
            rows.append({
                "日期": d["date"],
                "日收益": f"{(d.get('daily_return', 0) or 0):+.2%}",
                "NAV": f"{d['nav_after']:,.0f}",
                "交易": trades_str,
                "当日实现盈亏": f"{day_realized:+,.0f}" if day_realized else "",
                "轮数": d.get("turns", 0),
                "错误": d.get("error") or "",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Agent 推理详情 (按 模型 × 日期 钻取)
# ---------------------------------------------------------------------------

st.divider()
st.subheader("Agent 推理详情")

det_cols = st.columns([1, 2])
with det_cols[0]:
    selected_run_idx = st.selectbox(
        "选择模型",
        options=list(range(len(runs))),
        format_func=lambda i: runs[i]["tag"],
        key="detail_run",
    )

selected_run = runs[selected_run_idx]
selected_days = selected_run["data"].get("days", []) or []

with det_cols[1]:
    if not selected_days:
        st.info("该模型无数据")
        st.stop()
    selected_day_idx = st.selectbox(
        "选择交易日",
        options=list(range(len(selected_days))),
        format_func=lambda i: (
            f"{selected_days[i]['date']} "
            f"({(selected_days[i].get('daily_return', 0) or 0):+.2%}, "
            f"turns={selected_days[i].get('turns', 0)}"
            + (f", err={selected_days[i].get('error')}"
               if selected_days[i].get('error') else "")
            + ")"
        ),
        # key 包含 run source，切换模型时 day 选择会独立
        key=f"detail_day::{selected_run['source']}",
    )

day = selected_days[selected_day_idx]
turn_logs = day.get("turn_logs", []) or []

# 当日 trade 概览（再贴一次，方便对照 thinking）
day_trades = day.get("trades", []) or []
if day_trades:
    st.caption("当日成交")
    st.code(
        "\n".join(
            format_trade_str(t)
            + (f"\n    reasoning: {t['reasoning']}" if t.get("reasoning") else "")
            for t in day_trades
        ),
        language="text",
    )
else:
    st.caption("当日: (hold)")

if not turn_logs:
    st.info("该日无 turn_logs 记录")
else:
    block_idx = 0  # 全局块计数，用来决定哪个默认展开
    for tl in turn_logs:
        turn_num = tl.get("turn", 0)
        elapsed = tl.get("elapsed_s", 0) or 0
        usage = tl.get("usage") or {}
        completion = usage.get("completion_tokens") if usage else None
        prompt_tk = usage.get("prompt_tokens") if usage else None

        thinking = (tl.get("thinking") or "").strip()
        content = (tl.get("content") or "").strip()
        tool_calls = tl.get("tool_calls") or []

        # ===== Thinking 块（每个 turn 一个） =====
        if thinking or content:
            block_idx += 1
            meta = [f"T{turn_num}", f"{elapsed:.1f}s"]
            if completion is not None:
                meta.append(f"{completion} tok")
            if prompt_tk is not None:
                meta.append(f"prompt={prompt_tk}")
            label = "Thinking · " + " · ".join(meta)
            with st.expander(label, expanded=(block_idx == 1)):
                if thinking:
                    preview_len = 4000
                    if len(thinking) > preview_len:
                        st.text(thinking[:preview_len] + f"\n\n... (共 {len(thinking)} 字符)")
                    else:
                        st.text(thinking)
                if content:
                    if thinking:
                        st.divider()
                    st.markdown("**Content** (post-thinking)")
                    st.markdown(content)

        # ===== 每个 tool_call 一个块 =====
        for tc_idx, tc in enumerate(tool_calls, 1):
            block_idx += 1
            name = tc.get("name", "")
            args = tc.get("arguments") or {}
            result = tc.get("result") or ""

            args_str = ", ".join(
                f"{k}={json.dumps(v, ensure_ascii=False)}"
                for k, v in args.items()
            )
            args_label = args_str if len(args_str) <= 80 else args_str[:77] + "..."
            label = f"Tool · T{turn_num}.{tc_idx} · {name}({args_label})"

            with st.expander(label, expanded=False):
                st.markdown("**Call**")
                st.code(f"{name}({args_str})", language="python")
                st.markdown("**Result**")
                if len(result) > 2500:
                    st.text(result[:2500] + f"\n\n... (共 {len(result)} 字符)")
                else:
                    st.text(result)

        # 该 turn 啥都没有的兜底（API 失败 / length truncated 等）
        if not thinking and not content and not tool_calls:
            st.caption(f"T{turn_num}: (空 turn — 可能 API 失败或被截断)")
