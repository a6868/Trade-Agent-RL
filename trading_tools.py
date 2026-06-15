"""
Trading Tools — verl 训练模块

训练相关组件：
  - 4 个 BaseTool 类：3 个数据工具 + 1 个交易工具（含 get_json_schema 自动 Schema）
  - compute_forward_return()：TakeActionTool done=True 时计算相对原始策略的前瞻收益提升

可复用基础设施（数据类型、Portfolio、Qlib 查询、格式化）在 core.py 中。

所有工具遵循 gsm8k_tool 的 self._instance_dict 模式，create_kwargs 通过数据集 tools_kwargs[tool_name] 传入。

生命周期
  进程启动：
    __init__()  → 初始化 self._instance_dict
  每次 tool_call：
    create(create_kwargs=...)  → 存入 self._instance_dict[instance_id]
    execute(instance_id, ...)  → 读取 self._instance_dict[instance_id]
    release(instance_id)       → 清理 self._instance_dict[instance_id]

数据工具 ×3 — 完全 per-call 无状态，create/release 一一对应。
TakeActionTool — per-call 数据存 self._instance_dict，
                 env 跨调用存活存 self._envs[request_id]。

在同一个 rollout 内，instance_id 每次都不同，request_id 始终相同。整个 rollout 的所有 tool_call 共享 request_id
"""

import concurrent.futures
import copy
import json
import logging
import math
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
from transformers.utils import get_json_schema  # type: ignore[import-untyped]
from verl.tools.base_tool import BaseTool, OpenAIFunctionToolSchema  # type: ignore[import-not-found]
from verl.tools.schemas import ToolResponse  # type: ignore[import-not-found]

# Re-export core.py 的所有公开名称，保持 `from trading_tools import EnvConfig` 等路径不变
from core import *  # noqa: F401,F403
from core import (  # noqa: F811 — explicit imports for linter; star import handles re-export
    INDICATOR_MAP,
    EnvConfig,
    Portfolio,
    Position,
    ensure_qlib,
    fetch_weighted_close,
    format_observation,
    get_current_price,
    get_prev_close,
    normalize_date,
    qlib_dir,
    update_portfolio_prices,
)
from core import (  # private helpers used by Tool @staticmethod implementations
    _BASE_FIELDS,
    _EXPRESSION_PATTERN,
    _QLIB_TIMEOUT,
    _compute_rsi_python,
    _format_date,
    _format_volume,
    _parse_period_days,
    _resolve_start_date,
    _safe_features,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.FileHandler("logs/trading_tools.log"))

tool_logger = logging.getLogger("tools_calls")
tool_logger.setLevel(logging.DEBUG)
tool_logger.addHandler(logging.FileHandler("logs/tools_calls.log"))

# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _tool_schema_from(
    fn: Callable[..., Any],
    *,
    exclude: tuple[str, ...] = ("current_date",),
    name: str | None = None,
) -> OpenAIFunctionToolSchema:
    """Build OpenAI tool schema from a real function, excluding internal params."""
    schema = get_json_schema(fn)
    func = schema["function"]
    params = func["parameters"]
    for p in exclude:
        params["properties"].pop(p, None)
    if "required" in params:
        params["required"] = [r for r in params["required"] if r not in exclude]
    if name:
        func["name"] = name
    return OpenAIFunctionToolSchema(**schema)


def _resolve_current_date(
    instance: dict[str, Any],
    tool_name: str,
    kwargs: dict[str, Any],
) -> str:
    """从多个来源尝试获取 current_date。

    优先级：
    1. create() 存入 _instance_dict 的 scenario.start_date
    2. execute() kwargs 中 agent_data.tools_kwargs[tool_name]
    3. execute() kwargs 中 agent_data 的其他属性
    """
    # 来源 1：create() 存入的 scenario
    date = normalize_date(instance.get("scenario", {}).get("start_date", ""))
    if date:
        return date

    # 来源 2：agent_data.tools_kwargs（verl 在 AgentLoop 中存储）
    agent_data = kwargs.get("agent_data")
    if agent_data is not None:
        tools_kwargs = getattr(agent_data, "tools_kwargs", None)
        if tools_kwargs and isinstance(tools_kwargs, dict):
            tool_kw = tools_kwargs.get(tool_name, {})
            scenario = tool_kw.get("create_kwargs", {}).get("scenario", {})
            date = normalize_date(scenario.get("start_date", ""))
            if date:
                logger.info(f"[{tool_name}] 从 agent_data.tools_kwargs 获取 start_date={date}")
                return date

    logger.warning(f"[{tool_name}] 无法获取 current_date")

    return ""


# ---------------------------------------------------------------------------
# 前瞻收益计算 — TakeActionTool done=True 时调用
# ---------------------------------------------------------------------------

_EMPTY_METRICS: dict[str, Any] = {
    "r_outcome": -0.03,  # 失败 episode 惩罚（-3%）
    "portfolio_return": 0.0,
    "original_strategy_return": 0.0,
    "improvement_return": 0.0,
    "cash_ratio": 1.0,
    "cash_penalty": 0.002,
    "total_trades": 0,
    "total_investment": 0.0,
    "win_rate": 0.0,
}


def compute_forward_return(
    portfolio: Portfolio,
    final_positions: dict[str, Position],
    current_date: str,
    original_positions: dict[str, Position] | None = None,
    forward_days: int = 3,
    cash_penalty_rate: float = 0.002,
) -> dict[str, Any]:
    """计算新策略相对原始策略的前瞻收益提升。

    调用时 portfolio 已经 liquidate_all()，因此 portfolio.cash 包含清盘所得。
    final_positions 是清盘前的持仓快照（deepcopy）。
    original_positions 是 episode 开始时的原始持仓，表示不执行新策略时的基线。

    公式：
      pre_liq_cash     = portfolio.cash - Σ(shares × current_price)  # 还原清盘前现金
      forward_pos_val  = Σ(shares × weighted_forward_price)          # 持仓按前瞻价格估值
      portfolio_return = (pre_liq_cash + forward_pos_val - initial_value) / initial_value
      original_return  = (original_cash + original_forward_pos_val - initial_value) / initial_value
      improvement      = portfolio_return - original_return
      cash_ratio       = pre_liq_cash / initial_value
      r_outcome        = improvement
    """
    positions = final_positions or dict(portfolio.positions)
    original_positions = original_positions or {}
    initial_value = portfolio.initial_cash

    # ── 0. 还原清盘前现金（portfolio.cash 已含清盘所得，需减去持仓市值） ──
    position_value_at_close = sum(
        pos.shares * pos.current_price for pos in positions.values()
    )
    pre_liq_cash = portfolio.cash - position_value_at_close

    from qlib.data import D

    try:
        cal = [d.strftime("%Y-%m-%d") for d in D.calendar(freq="day")]
        t_idx = cal.index(current_date)
    except ValueError:
        logger.warning(f"[forward_return] 无法在日历中找到 {current_date}")
        return dict(_EMPTY_METRICS)

    future_dates = cal[t_idx + 1 : t_idx + 1 + forward_days]
    if not future_dates:
        logger.warning(f"[forward_return] {current_date} 之后无交易日")
        return dict(_EMPTY_METRICS)

    # 权重 T+1=0.5, T+2=0.3, T+3=0.2，不足时在 fetch_weighted_close 内归一化
    raw_weights = [0.5, 0.3, 0.2][: len(future_dates)]
    total_w = sum(raw_weights)
    weights = [w / total_w for w in raw_weights]

    # ── 1. 持仓按前瞻价格估值 ──
    forward_pos_value = 0.0
    for symbol, pos in positions.items():
        wp = fetch_weighted_close(
            symbol, future_dates, weights, total_w, pos.current_price
        )
        forward_pos_value += pos.shares * wp

    # ── 2. 新策略组合收益（清盘前现金 + 持仓前瞻价值） ──
    final_value = pre_liq_cash + forward_pos_value
    portfolio_return = (
        (final_value - initial_value) / initial_value if initial_value > 0 else 0.0
    )

    # ── 3. 原始策略收益（初始持仓和现金保持不变） ──
    original_position_value = sum(
        pos.shares * pos.cost_basis for pos in original_positions.values()
    )
    original_cash = initial_value - original_position_value
    original_forward_pos_value = 0.0
    for symbol, pos in original_positions.items():
        wp = fetch_weighted_close(
            symbol, future_dates, weights, total_w, pos.current_price
        )
        original_forward_pos_value += pos.shares * wp

    original_final_value = original_cash + original_forward_pos_value
    original_strategy_return = (
        (original_final_value - initial_value) / initial_value if initial_value > 0 else 0.0
    )
    improvement_return = portfolio_return - original_strategy_return

    # ── 4. 现金比例仅记录，不再参与 r_outcome ──
    cash_ratio = (
        max(0.0, min(1.0, pre_liq_cash / initial_value)) if initial_value > 0 else 1.0
    )
    cash_penalty = cash_ratio * cash_penalty_rate if cash_ratio >= 0.4 else 0.0

    # ── 5. 最终收益：新策略相对原始策略的前瞻收益提升 ──
    r_outcome = improvement_return
    total_trades = len(portfolio.trade_history)

    logger.info(
        f"[forward_return] new={portfolio_return:+.4f} "
        f"original={original_strategy_return:+.4f} improvement={improvement_return:+.4f} "
        f"cash_ratio={cash_ratio:.2f} "
        f"r_outcome={r_outcome:+.4f} trades={total_trades}"
    )

    return {
        "r_outcome": r_outcome,
        "portfolio_return": portfolio_return,
        "original_strategy_return": original_strategy_return,
        "improvement_return": improvement_return,
        "cash_ratio": cash_ratio,
        "cash_penalty": cash_penalty,
        "total_trades": total_trades,
        "total_investment": forward_pos_value,
    }


# ---------------------------------------------------------------------------
# Episode 日志
# ---------------------------------------------------------------------------

_EPISODE_LOG_PATH = Path("logs/episodes.jsonl")


def _log_episode(*, request_id: str, env_id: str, date: str, metrics: dict[str, Any] | None) -> None:
    record = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "env_id": env_id,
        "request_id": request_id,
        "date": date,
        "r_outcome": round(metrics["r_outcome"], 6) if metrics else 0.0,
        "portfolio_return": round(metrics.get("portfolio_return", 0.0), 6) if metrics else 0.0,
        "original_strategy_return": round(metrics.get("original_strategy_return", 0.0), 6) if metrics else 0.0,
        "improvement_return": round(metrics.get("improvement_return", 0.0), 6) if metrics else 0.0,
        "cash_ratio": round(metrics.get("cash_ratio", 1.0), 4) if metrics else 1.0,
        "cash_penalty": round(metrics.get("cash_penalty", 0.0), 6) if metrics else 0.0,
        "trades": metrics.get("total_trades", 0) if metrics else 0,
        "total_investment": round(metrics.get("total_investment", 0.0), 2) if metrics else 0.0,
        "win": 1 if metrics and metrics.get("r_outcome", 0) > 0 else 0,
    }
    try:
        _EPISODE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_EPISODE_LOG_PATH, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 3 个数据工具 — per-call 无状态，gsm8k self._instance_dict 模式
# ---------------------------------------------------------------------------


class GetPriceDataTool(BaseTool):
    """get_price_data — retrieve stock price data and technical indicators."""

    def __init__(self, config: dict, tool_schema: Any) -> None:
        super().__init__(config=config, tool_schema=tool_schema)
        self._instance_dict: dict[str, dict[str, Any]] = {}

    @staticmethod
    def get_price_data(
        current_date: str,
        symbol: str,
        period: str,
        indicators: list[str] | None = None,
    ) -> str:
        """Retrieve historical price data and technical indicators for a stock.

        Args:
            current_date: Current trading date in YYYY-MM-DD format.
            symbol: Stock code, e.g. 'SH600519'
            period: Lookback period, e.g. '5d', '20d', '60d'
            indicators: Technical indicators to include, e.g. ['MA5', 'MA10', 'MA20', 'MA60', 'EMA12', 'EMA26', 'VOL_20', 'ROC_5', 'ROC_20', 'VWAP', 'VOL_RATIO_5_20', 'MACD_DIF', 'BOLL_UPPER', 'BOLL_LOWER', 'RSI_14']
        """
        period_days = _parse_period_days(period)
        if period_days is None:
            return f"[错误] 不支持的 period 格式: {period}"

        start_date = _resolve_start_date(current_date, period_days)

        fields = list(_BASE_FIELDS)
        field_names = ["open", "high", "low", "close", "volume"]
        rsi_needed = False

        for ind in indicators or []:
            ind_upper = ind.upper()
            if ind_upper in INDICATOR_MAP:
                fields.append(INDICATOR_MAP[ind_upper])
                field_names.append(ind)
                if ind_upper.startswith("RSI"):
                    rsi_needed = True
            else:
                return f"[错误] 未知指标 '{ind}'，请使用 compute_alpha_factor 自定义表达式"

        try:
            df = _safe_features(
                [symbol], fields,
                start_time=start_date, end_time=current_date,
            )
        except concurrent.futures.TimeoutError:
            return f"[错误] 获取 {symbol} 数据超时 ({_QLIB_TIMEOUT}s)"
        except Exception as e:
            return f"[错误] 获取 {symbol} 数据失败: {e}"

        if df.empty:
            return f"[错误] {symbol} 在 {start_date} ~ {current_date} 无数据"

        df.columns = field_names

        if isinstance(df.index, pd.MultiIndex):
            if symbol in df.index.get_level_values(0):
                df = df.xs(symbol, level=0)
            else:
                return f"[错误] {symbol} 无数据"

        # RSI fallback: inf/nan → Python 重算
        if rsi_needed:
            rsi_cols = [c for c in df.columns if c.upper().startswith("RSI")]
            for col in rsi_cols:
                if df[col].isna().all() or np.isinf(df[col]).any():
                    logger.warning("RSI Qlib 表达式异常，使用 Python fallback")
                    period_match = re.search(r"(\d+)", col)
                    rsi_period = int(period_match.group(1)) if period_match else 14
                    df[col] = _compute_rsi_python(df["close"], rsi_period)

        df = df.tail(period_days)

        n = len(df)
        lines: list[str] = []
        lines.append(f"## {symbol} 近{n}个交易日行情\n")

        latest = df.iloc[-1]
        vol_str = _format_volume(latest.get("volume", 0))
        lines.append(
            f"最新：{_format_date(df.index[-1])} "
            f"开{latest.get('open', 0):.2f} 高{latest.get('high', 0):.2f} "
            f"低{latest.get('low', 0):.2f} 收{latest.get('close', 0):.2f} 量{vol_str}"
        )

        if "high" in df.columns and "low" in df.columns and "close" in df.columns:
            high_idx = df["high"].idxmax()
            low_idx = df["low"].idxmin()
            period_return = df["close"].iloc[-1] / df["close"].iloc[0] - 1
            lines.append(
                f"区间：最高{df['high'].max():.2f}({_format_date(high_idx)}) "
                f"最低{df['low'].min():.2f}({_format_date(low_idx)}) "
                f"涨跌幅{period_return:+.1%}"
            )

        indicator_cols = [
            c for c in df.columns if c not in ("open", "high", "low", "close", "volume")
        ]
        if indicator_cols:
            lines.append("\n技术指标（最新值）：")
            for col in indicator_cols:
                val = latest.get(col)
                if pd.notna(val):
                    lines.append(f"- {col}: {val:.2f}")
                else:
                    lines.append(f"- {col}: N/A")

        recent = df.tail(5)
        lines.append(f"\n近{len(recent)}日走势：")
        prev_close = None
        for idx, row in recent.iterrows():
            close = row.get("close", 0)
            vol_s = _format_volume(float(row.get("volume") or 0))
            arrow = ""
            if prev_close is not None:
                arrow = " ▲" if close > prev_close else (" ▼" if close < prev_close else " ─")
            lines.append(f"{_format_date(idx)}: 收{close:.2f} 量{vol_s}{arrow}")
            prev_close = close

        return "\n".join(lines)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _tool_schema_from(self.get_price_data)

    # -- verl lifecycle --

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        tool_logger.debug(f"[GetPriceDataTool] create called with kwargs={kwargs}, instance_id={instance_id}")
        if instance_id is None:
            instance_id = uuid4().hex
        create_kwargs = kwargs.get("create_kwargs", {})
        self._instance_dict[instance_id] = {
            "scenario": create_kwargs.get("scenario", {}),
        }
        return instance_id, ToolResponse()

    # @trace_tool_execute
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict]:
        tool_logger.debug(f"[GetPriceDataTool] execute called with instance_id={instance_id[:12]}…, parameters={parameters}, kwargs={kwargs}")
        instance = self._instance_dict.get(instance_id, {})
        current_date = _resolve_current_date(instance, "get_price_data", kwargs)
        if not current_date:
            return ToolResponse(text="[错误] 无法确定当前交易日"), float("nan"), {}

        ensure_qlib(qlib_dir(self.config))
        result = self.get_price_data(
            current_date,
            symbol=parameters["symbol"],
            period=parameters["period"],
            indicators=parameters.get("indicators", []),
        )
        return ToolResponse(text=result), float("nan"), {}

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self._instance_dict.pop(instance_id, None)


class GetMacroIndicatorsTool(BaseTool):
    """get_macro_indicators — retrieve market index data."""

    def __init__(self, config: dict, tool_schema: Any) -> None:
        super().__init__(config=config, tool_schema=tool_schema)
        self._instance_dict: dict[str, dict[str, Any]] = {}

    @staticmethod
    def get_macro_indicators(
        current_date: str, index: str = "SH000300", period: str = "20d"
    ) -> str:
        """Retrieve market index price data and statistics.

        Args:
            current_date: Current trading date in YYYY-MM-DD format.
            index: Index code, e.g. 'SH000300' (CSI 300)
            period: Lookback period, e.g. '5d', '20d'
        """
        period_days = _parse_period_days(period)
        if period_days is None:
            return f"[错误] 不支持的 period 格式: {period}"

        start_date = _resolve_start_date(current_date, period_days)

        try:
            df = _safe_features(
                [index], _BASE_FIELDS,
                start_time=start_date, end_time=current_date,
            )
        except concurrent.futures.TimeoutError:
            return f"[错误] 获取指数 {index} 数据超时 ({_QLIB_TIMEOUT}s)"
        except Exception as e:
            return f"[错误] 获取指数 {index} 数据失败: {e}"

        if df.empty:
            return f"[错误] 指数 {index} 在 {start_date} ~ {current_date} 无数据"

        df.columns = ["open", "high", "low", "close", "volume"]

        if isinstance(df.index, pd.MultiIndex):
            if index in df.index.get_level_values(0):
                df = df.xs(index, level=0)
            else:
                return f"[错误] 指数 {index} 无数据"

        df = df.tail(period_days)

        n = len(df)
        lines: list[str] = []
        lines.append(f"## 指数 {index} 近{n}个交易日行情\n")

        latest = df.iloc[-1]
        vol_str = _format_volume(float(latest.get("volume") or 0))
        lines.append(
            f"最新：{_format_date(df.index[-1])} "
            f"开{latest.get('open', 0):.2f} 高{latest.get('high', 0):.2f} "
            f"低{latest.get('low', 0):.2f} 收{latest.get('close', 0):.2f} 量{vol_str}"
        )

        if "close" in df.columns and len(df) > 1:
            period_return = df["close"].iloc[-1] / df["close"].iloc[0] - 1
            volatility = df["close"].pct_change().std()
            lines.append(f"区间涨跌幅：{period_return:+.1%}，日波动率：{volatility:.3f}")

        recent = df.tail(5)
        lines.append(f"\n近{len(recent)}日走势：")
        prev_close = None
        for idx, row in recent.iterrows():
            close = row.get("close", 0)
            vol_s = _format_volume(float(row.get("volume") or 0))
            arrow = ""
            if prev_close is not None:
                arrow = " ▲" if close > prev_close else (" ▼" if close < prev_close else " ─")
            lines.append(f"{_format_date(idx)}: 收{close:.2f} 量{vol_s}{arrow}")
            prev_close = close

        return "\n".join(lines)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _tool_schema_from(self.get_macro_indicators)

    # -- verl lifecycle --

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        tool_logger.debug(f"[GetMacroIndicatorsTool] create called with kwargs={kwargs}, instance_id={instance_id}")
        if instance_id is None:
            instance_id = uuid4().hex
        create_kwargs = kwargs.get("create_kwargs", {})
        self._instance_dict[instance_id] = {
            "scenario": create_kwargs.get("scenario", {}),
        }
        return instance_id, ToolResponse()

    # @trace_tool_execute
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict]:
        tool_logger.debug(f"[GetMacroIndicatorsTool] execute called with instance_id={instance_id[:12]}…, parameters={parameters}, kwargs={kwargs}")
        instance = self._instance_dict.get(instance_id, {})
        current_date = _resolve_current_date(instance, "get_macro_indicators", kwargs)
        if not current_date:
            return ToolResponse(text="[错误] 无法确定当前交易日"), float("nan"), {}

        ensure_qlib(qlib_dir(self.config))
        result = self.get_macro_indicators(
            current_date,
            index=parameters.get("index", "SH000300"),
            period=parameters.get("period", "20d"),
        )
        return ToolResponse(text=result), float("nan"), {}

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self._instance_dict.pop(instance_id, None)


class ComputeAlphaFactorTool(BaseTool):
    """compute_alpha_factor — compute custom alpha factors via Qlib expressions."""

    def __init__(self, config: dict, tool_schema: Any) -> None:
        super().__init__(config=config, tool_schema=tool_schema)
        self._instance_dict: dict[str, dict[str, Any]] = {}

    @staticmethod
    def compute_alpha_factor(
        current_date: str,
        expression: str,
        symbols: list[str],
        period: str = "60d",
    ) -> str:
        """Compute a custom alpha factor using Qlib expression engine.If RSI_14 or other built-in indicators are needed, call get_price_data with indicators instead of compute_alpha_factor.
        
        Args:
            current_date: Current trading date in YYYY-MM-DD format.
            expression: Pure Qlib expression only. Use only raw fields
                ($open, $high, $low, $close, $volume), numbers, operators, and Qlib
                functions such as Mean, Std, Ref, Sum, Min, Max, Rank, If, Corr, EMA.
                Valid examples: '$close / Ref($close, 5) - 1',
                'Mean($close, 5) / Mean($close, 20) - 1',
                'Corr($close, $volume, 10)'.
            symbols: List of stock codes.
            period: Lookback period, e.g. '60d'.
        """
        if not _EXPRESSION_PATTERN.match(expression):
            return f"[错误] 表达式包含非法字符: {expression}"

        period_days = _parse_period_days(period)
        if period_days is None:
            return f"[错误] 不支持的 period 格式: {period}"

        start_date = _resolve_start_date(current_date, period_days)

        try:
            df = _safe_features(
                symbols, [expression],
                start_time=start_date, end_time=current_date,
            )
        except concurrent.futures.TimeoutError:
            return f"[错误] 表达式计算超时 ({_QLIB_TIMEOUT}s)"
        except Exception as e:
            return f"[错误] 表达式计算失败: {e}"

        if df.empty:
            return "[错误] 计算结果为空"

        df.columns = ["factor"]
        df = df.tail(period_days * len(symbols))

        lines: list[str] = []
        lines.append(f"## 因子: {expression}\n")

        latest_vals: dict[str, float] = {}
        if isinstance(df.index, pd.MultiIndex):
            for instrument in df.index.get_level_values(0).unique():
                sub = df.xs(instrument, level=0)
                if not sub.empty and pd.notna(sub.iloc[-1, 0]):
                    latest_vals[instrument] = float(sub.iloc[-1, 0])
        else:
            if pd.notna(df["factor"].iloc[-1]):
                sym = symbols[0] if symbols else "unknown"
                latest_vals = {sym: float(df["factor"].iloc[-1])}

        if not latest_vals:
            lines.append("无有效计算结果")
            return "\n".join(lines)

        lines.append("最新值排名：")
        for rank, (sym, val) in enumerate(sorted(latest_vals.items(), key=lambda x: x[1], reverse=True), 1):
            lines.append(f"{rank}. {sym}: {val:+.4f}")

        return "\n".join(lines)

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        return _tool_schema_from(self.compute_alpha_factor)

    # -- verl lifecycle --

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        tool_logger.debug(f"[ComputeAlphaFactorTool] create called with kwargs={kwargs}, instance_id={instance_id}")
        if instance_id is None:
            instance_id = uuid4().hex
        create_kwargs = kwargs.get("create_kwargs", {})
        self._instance_dict[instance_id] = {
            "scenario": create_kwargs.get("scenario", {}),
        }
        return instance_id, ToolResponse()

    # @trace_tool_execute
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict]:
        instance = self._instance_dict.get(instance_id, {})
        current_date = _resolve_current_date(instance, "compute_alpha_factor", kwargs)
        if not current_date:
            return ToolResponse(text="[错误] 无法确定当前交易日"), float("nan"), {}

        ensure_qlib(qlib_dir(self.config))
        result = self.compute_alpha_factor(
            current_date,
            expression=parameters["expression"],
            symbols=parameters["symbols"],
            period=parameters.get("period", "60d"),
        )
        return ToolResponse(text=result), float("nan"), {}

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self._instance_dict.pop(instance_id, None)


# ---------------------------------------------------------------------------
# TakeActionTool — 有状态（单日 episode）
#
# per-call 数据 → self._instance_dict[instance_id]  (create/release 管理)
# 跨调用状态   → self._envs[request_id]             (首次 execute 创建, done 时销毁)
#
# 一个 rollout 内会多次调用 TakeAction（buy → buy → stop），
# 每次都是独立的 create/execute/release 周期（instance_id 不同），
# 但 portfolio（持仓/现金状态）必须在这些调用之间保持。
# request_id 在同一 rollout 内不变，所以用它做 key。
# ---------------------------------------------------------------------------


class TakeActionTool(BaseTool):
    """TakeAction — execute trading decisions (buy / sell / stop)."""

    def __init__(self, config: dict, tool_schema: Any) -> None:
        super().__init__(config=config, tool_schema=tool_schema)
        self._instance_dict: dict[str, dict[str, Any]] = {}  # per-call
        self._envs: dict[str, dict[str, Any]] = {}  # per-rollout, keyed by request_id

    # -- Schema method (no core counterpart; stub defines the LLM-facing API) --

    def take_action(self, type: str, symbol: str = "", amount: int = 0, reasoning: str = "") -> str:
        """Execute a trading decision: buy, sell, or stop.

        Args:
            type: Action type (choices: ["buy", "sell", "stop"])
            symbol: Stock code, required for buy/sell
            amount: Number of shares, must be a multiple of 100, required for buy/sell
            reasoning: Explanation for the trading decision
        """
        return ""

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        schema = get_json_schema(self.take_action)
        schema["function"]["name"] = "TakeAction"
        return OpenAIFunctionToolSchema(**schema)

    # -- verl lifecycle --

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> tuple[str, ToolResponse]:
        tool_logger.debug(f"[TakeActionTool] create called with kwargs={kwargs}, instance_id={instance_id}")
        if instance_id is None:
            instance_id = uuid4().hex
        create_kwargs = kwargs.get("create_kwargs", {})
        self._instance_dict[instance_id] = {
            "scenario": create_kwargs.get("scenario"),
            "env_id": create_kwargs.get("env_id", ""),
        }
        tool_logger.debug(f"TakeActionTool 创建实例 {instance_id[:12]}… create_kwargs={create_kwargs}")
        return instance_id, ToolResponse()

    # @trace_tool_execute
    async def execute(
        self, instance_id: str, parameters: dict[str, Any], **kwargs: Any
    ) -> tuple[ToolResponse, float, dict]:
        tool_logger.debug(f"[TakeActionTool] execute called with instance_id={instance_id[:12]}…, parameters={parameters}, kwargs={kwargs}")
        tool_logger.info(f"[TakeAction] instance_id={instance_id[:12]}… parameters={parameters}")
        instance = self._instance_dict.get(instance_id, {})
        agent_data = kwargs.get("agent_data")
        request_id = getattr(agent_data, "request_id", instance_id) if agent_data else instance_id

        # ── 首次调用：创建 Portfolio ──
        if request_id not in self._envs:
            scenario = instance.get("scenario")

            # fallback: 从 agent_data.tools_kwargs 获取 scenario
            if not scenario and agent_data is not None:
                tools_kwargs = getattr(agent_data, "tools_kwargs", None)
                if tools_kwargs and isinstance(tools_kwargs, dict):
                    scenario = tools_kwargs.get("TakeAction", {}).get("create_kwargs", {}).get("scenario")
                    if scenario:
                        logger.info("[TakeAction] 从 agent_data.tools_kwargs 获取 scenario")

            if scenario is None:
                return ToolResponse(text="[错误] scenario 未设置"), float("nan"), {"done": True}

            ensure_qlib(qlib_dir(self.config))
            cfg = EnvConfig()

            current_date = normalize_date(scenario["start_date"])
            universe = scenario.get("universe", [])
            portfolio = Portfolio(
                initial_cash=scenario.get("initial_cash", cfg.initial_cash),
                open_cost=cfg.open_cost,
                close_cost=cfg.close_cost,
                min_cost=cfg.min_cost,
                slippage_rate=cfg.slippage_rate,
            )

            # 加载预生成的初始持仓
            original_positions: dict[str, Position] = {}
            initial_positions = scenario.get("initial_positions")
            if initial_positions:
                from qlib.data import D
                try:
                    cal = [d.strftime("%Y-%m-%d") for d in D.calendar(freq="day")]
                    t_idx = cal.index(current_date)
                    prev_date = cal[t_idx - 1] if t_idx > 0 else current_date
                except (ValueError, IndexError):
                    prev_date = current_date
                for p in initial_positions:
                    portfolio.add_initial_position(p["symbol"], p["shares"], p["price"], prev_date)
                    original_positions[p["symbol"]] = Position(
                        symbol=p["symbol"],
                        shares=p["shares"],
                        cost_basis=p["price"],
                        current_price=p["price"],
                        buy_date=prev_date,
                    )

            self._envs[request_id] = {
                "portfolio": portfolio,
                "current_date": current_date,
                "universe": universe,
                "original_positions": original_positions,
                "actions_this_day": 0,
                "max_actions_per_day": len(universe) if universe else cfg.max_actions_per_day,
            }
            logger.debug(f"[TakeAction] 创建 portfolio request_id={request_id[:12]}…")

        env = self._envs[request_id]
        portfolio: Portfolio = env["portfolio"]
        current_date: str = env["current_date"]
        done = False

        # ── 执行动作 ──
        action_type = parameters["type"]
        symbol = parameters.get("symbol")
        amount = parameters.get("amount")
        reasoning = parameters.get("reasoning", "")

        if action_type in ("buy", "sell"):
            if symbol is None or amount is None:
                logger.warning(f"{action_type} 动作参数不完整: symbol={symbol} amount={amount}")
            elif env["universe"] and symbol not in env["universe"]:
                logger.warning(f"{symbol} 不在股票池中，交易被拒绝")
            else:
                current_price = get_current_price(symbol, current_date)
                if current_price is None:
                    logger.warning(f"无法获取 {symbol} 当前价格")
                else:
                    prev_close = get_prev_close(symbol, current_date)
                    record = portfolio.execute_trade(
                        symbol=symbol,
                        direction=action_type,
                        shares=amount,
                        current_price=current_price,
                        prev_close=prev_close or current_price,
                        current_date=current_date,
                    )
                    if record is not None:
                        record.reasoning = reasoning
                        logger.info(f"交易执行: {action_type} {symbol} {amount}股 @ {record.price:.2f}")
                    else:
                        logger.info(f"交易被拒绝: {action_type} {symbol} {amount}股")

                    # 无论成功/拒绝都计数（防止 Agent 刷无效交易）
                    env["actions_this_day"] += 1
                    if env["actions_this_day"] >= env["max_actions_per_day"]:
                        done = True

        elif action_type == "stop":
            logger.info(f"stop 决策: {reasoning}")
            done = True

        # ── 结束处理：更新价格 → 保存快照 → 清盘 ──
        final_positions: dict[str, Position] = {}
        if done:
            update_portfolio_prices(portfolio, current_date)
            final_positions = copy.deepcopy(dict(portfolio.positions))
            portfolio.liquidate_all(current_date)

        obs_text = format_observation(
            portfolio=portfolio,
            current_date=current_date,
            universe=env["universe"],
            actions_this_day=env["actions_this_day"],
            max_actions_per_day=env["max_actions_per_day"],
            done=done,
        )

        reward = float("nan")  # 中间步返回 nan，compute_score 过滤
        if done:
            metrics: dict[str, Any] | None = None
            try:
                metrics = compute_forward_return(
                    portfolio=portfolio,
                    final_positions=final_positions,
                    current_date=current_date,
                    original_positions=env["original_positions"],
                    forward_days=3,
                )
                reward = metrics["r_outcome"]
                logger.info(
                    f"[{request_id[:12]}…] 回测结束 R={reward:.4f} "
                    f"trades={metrics['total_trades']}"
                )
            except Exception as e:
                logger.error(f"[{request_id[:12]}…] 前瞻收益计算失败: {e}")
            finally:
                _log_episode(
                    request_id=request_id,
                    env_id=instance.get("env_id", ""),
                    date=current_date,
                    metrics=metrics,
                )
                self._envs.pop(request_id, None)

        return ToolResponse(text=obs_text), reward, {"done": done}

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self._instance_dict.pop(instance_id, None)


# ---------------------------------------------------------------------------
# Module-level re-exports — scripts 直接 `from trading_tools import get_price_data` 兼容
# ---------------------------------------------------------------------------

get_price_data = GetPriceDataTool.get_price_data
get_macro_indicators = GetMacroIndicatorsTool.get_macro_indicators
compute_alpha_factor = ComputeAlphaFactorTool.compute_alpha_factor
