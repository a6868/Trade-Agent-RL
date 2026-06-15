"""
Trade Agent 核心模块 — 可复用基础设施。

包含：
- 数据类型（BoardType / EnvConfig / Position / TradeRecord / MarketState）
- Portfolio 持仓管理（A 股规则：T+1、100 股整手、分板块涨跌停、滑点 & 手续费）
- Qlib 底层查询辅助（初始化、超时保护、价格查询、技术指标映射）
- 文本格式化（行情摘要、持仓报告、观测文本）

本模块不依赖 verl / transformers，可独立用于回测脚本和数据分析。
高层数据查询函数（get_price_data / get_macro_indicators / compute_alpha_factor）
作为 @staticmethod 定义在 trading_tools.py 的 Tool 类上。
"""

import concurrent.futures
import enum
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logger.addHandler(logging.FileHandler("logs/trading_tools.log"))


# ---------------------------------------------------------------------------
# A 股板块与涨跌停
# ---------------------------------------------------------------------------


class BoardType(enum.Enum):
    """A 股板块类型，决定涨跌停阈值。

    板块-阈值映射见 ``LIMIT_THRESHOLDS``。
    """

    MAIN = "main"  # 主板 ±10%
    GEM = "gem"  # 创业板 ±20%
    STAR = "star"  # 科创板 ±20%
    ST = "st"  # ST / *ST ±5%
    BEIJING = "beijing"  # 北交所 ±30%


LIMIT_THRESHOLDS: dict[BoardType, float] = {
    BoardType.MAIN: 0.10,
    BoardType.GEM: 0.20,
    BoardType.STAR: 0.20,
    BoardType.ST: 0.05,
    BoardType.BEIJING: 0.30,
}


def get_board_type(symbol: str) -> BoardType:
    """根据股票代码前缀判定板块类型。

    规则：SH68→科创板 / SZ30→创业板 / BJ→北交所 / 其余→主板。
    """
    if symbol.startswith("SH68"):
        return BoardType.STAR
    if symbol.startswith("SZ30"):
        return BoardType.GEM
    if symbol.startswith("BJ"):
        return BoardType.BEIJING
    return BoardType.MAIN


def get_limit_threshold(symbol: str, is_st: bool = False) -> float:
    """返回对应板块的涨跌停阈值（小数形式，如 0.10 表示 ±10%）。

    当 ``is_st=True`` 时固定返回 5%，忽略板块类型。
    """
    if is_st:
        return LIMIT_THRESHOLDS[BoardType.ST]
    return LIMIT_THRESHOLDS[get_board_type(symbol)]


@dataclass
class EnvConfig:
    """回测 & 训练环境配置。

    撮合参数参照 Qlib ``exchange_kwargs``。
    """

    qlib_data_dir: str = "data/qlib_data"
    initial_cash: float = 1_000_000.0

    # 撮合：买入费率 / 卖出费率 / 最低手续费 / 滑点
    open_cost: float = 0.0005
    close_cost: float = 0.0015
    min_cost: float = 5.0
    slippage_rate: float = 0.0005

    # 市场状态（scripts/market_state.py 使用）
    index: str = "SH000001"
    volatility_lookback: int = 252
    large_cap_index: str = "SH000300"
    small_cap_index: str = "SH000905"

    # Agent 行为限制
    max_actions_per_day: int = 10
    universe: list[str] = field(default_factory=list)


@dataclass
class Position:
    """单只股票的持仓状态。

    ``buy_date`` 记录最近一次买入日期，用于 T+1 检查。
    """

    symbol: str
    shares: int
    cost_basis: float  # 加权平均成本（含滑点）
    current_price: float
    buy_date: str = ""

    @property
    def market_value(self) -> float:
        """持仓市值 = 股数 × 现价。"""
        return self.shares * self.current_price

    @property
    def unrealized_pnl(self) -> float:
        """浮动盈亏（绝对值）。"""
        return (self.current_price - self.cost_basis) * self.shares

    @property
    def unrealized_pnl_pct(self) -> float:
        """浮动盈亏（百分比）。cost_basis=0 时返回 0。"""
        if self.cost_basis == 0:
            return 0.0
        return self.current_price / self.cost_basis - 1


@dataclass
class TradeRecord:
    """一笔已成交的交易记录。``price`` 为含滑点的实际成交价。"""

    date: str
    symbol: str
    direction: str  # "buy" | "sell"
    shares: int
    price: float  # 含滑点的成交价
    commission: float
    slippage_cost: float
    reasoning: str = ""


@dataclass
class MarketState:
    """全市场状态标签（每个交易日计算一次，由 scripts/market_state.py 生成）。"""

    date: str
    volatility_label: str
    trend_short_label: str
    trend_mid_label: str
    breadth_label: str
    activity_label: str
    style_label: str
    volatility_percentile: float
    momentum_5d: float
    momentum_20d: float
    advance_ratio: float
    volume_deviation: float
    style_excess: float

    def to_text(self) -> str:
        return (
            f"## 当前市场状态（{self.date}）\n\n"
            f"- 波动率环境：{self.volatility_label}（近20日波动率处于过去一年的 {self.volatility_percentile:.0f} 分位）\n"
            f"- 市场趋势：短期{self.trend_short_label}（5日动量 {self.momentum_5d:+.1f}%），"
            f"中期{self.trend_mid_label}（20日动量 {self.momentum_20d:+.1f}%）\n"
            f"- 市场宽度：{self.breadth_label}（上涨股票占比 {self.advance_ratio:.0%}）\n"
            f"- 成交活跃度：{self.activity_label}（近5日成交额较20日均值"
            f"{'上升' if self.volume_deviation > 0 else '下降'} "
            f"{abs(self.volume_deviation):.0f}%）\n"
            f"- 风格倾向：{self.style_label}（近20日超额 {self.style_excess:+.1f}%）"
        )


# ---------------------------------------------------------------------------
# 持仓管理
# ---------------------------------------------------------------------------


class Portfolio:
    """模拟 A 股账户：持仓跟踪、交易撮合、NAV 计算。

    交易规则：
    - T+1：当日买入次日方可卖出
    - 100 股整手：买卖数量必须为 100 的倍数
    - 涨跌停：按板块阈值检查（见 ``LIMIT_THRESHOLDS``）

    撮合逻辑（参照 Qlib exchange_kwargs）：
    - 买入成交价 = base_price × (1 + slippage_rate)
    - 卖出成交价 = base_price × (1 - slippage_rate)
    - 手续费 = max(成交额 × 费率, min_cost)
    """

    def __init__(
        self,
        initial_cash: float = 1_000_000.0,
        open_cost: float = 0.0005,
        close_cost: float = 0.0015,
        min_cost: float = 5.0,
        slippage_rate: float = 0.0005,
    ) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.open_cost = open_cost
        self.close_cost = close_cost
        self.min_cost = min_cost
        self.slippage_rate = slippage_rate

        self.positions: dict[str, Position] = {}
        self.trade_history: list[TradeRecord] = []
        self.realized_pnl: float = 0.0

    def add_initial_position(
        self, symbol: str, shares: int, price: float, buy_date: str
    ) -> None:
        """直接添加初始持仓（无手续费/滑点，NAV 不变）。

        用于 episode 开始时初始化持仓。``buy_date`` 设为前一交易日以允许当日卖出。
        """
        self.positions[symbol] = Position(
            symbol=symbol,
            shares=shares,
            cost_basis=price,
            current_price=price,
            buy_date=buy_date,
        )
        self.cash -= shares * price

    def execute_trade(
        self,
        symbol: str,
        direction: str,
        shares: int,
        current_price: float,
        prev_close: float,
        current_date: str,
        is_st: bool = False,
    ) -> TradeRecord | None:
        """执行交易，返回 TradeRecord 或 None（被拒绝）。

        校验顺序：整手 → T+1 → 涨跌停 → 资金/持仓 → 撮合成交。
        """
        # 1. 整手检查
        if shares % 100 != 0:
            logger.debug(f"拒绝交易：{symbol} {direction} {shares}股，非100股整数倍")
            return None

        # 2. T+1 检查（仅卖出）
        if direction == "sell":
            pos = self.positions.get(symbol)
            if pos is None:
                logger.debug(f"拒绝交易：{symbol} 无持仓")
                return None
            if pos.buy_date == current_date:
                logger.debug(f"拒绝交易：{symbol} T+1限制，当日买入不可卖出")
                return None

        # 3. 涨跌停检查（加 1e-9 容差处理浮点精度）
        if prev_close > 0:
            change_pct = abs(current_price / prev_close - 1)
            limit = get_limit_threshold(symbol, is_st=is_st)
            if change_pct > limit + 1e-9:
                logger.debug(
                    f"拒绝交易：{symbol} 涨跌停限制，变动 {change_pct:.2%} 超过阈值 {limit:.0%}"
                )
                return None

        # 4 & 5. 执行交易
        if direction == "buy":
            return self._execute_buy(symbol, shares, current_price, current_date)
        elif direction == "sell":
            return self._execute_sell(symbol, shares, current_price, current_date)
        else:
            logger.warning(f"未知交易方向: {direction}")
            return None

    def _execute_buy(
        self, symbol: str, shares: int, base_price: float, current_date: str
    ) -> TradeRecord | None:
        """执行买入。"""
        deal_price = base_price * (1 + self.slippage_rate)
        slippage_cost = (deal_price - base_price) * shares
        commission = max(deal_price * shares * self.open_cost, self.min_cost)
        total_cost = deal_price * shares + commission

        if total_cost > self.cash:
            logger.debug(
                f"拒绝交易：{symbol} 买入 {shares}股需 {total_cost:.2f}，现金仅 {self.cash:.2f}"
            )
            return None

        self.cash -= total_cost

        if symbol in self.positions:
            pos = self.positions[symbol]
            total_shares = pos.shares + shares
            pos.cost_basis = (
                pos.cost_basis * pos.shares + deal_price * shares
            ) / total_shares
            pos.shares = total_shares
            pos.current_price = base_price
            pos.buy_date = current_date
        else:
            self.positions[symbol] = Position(
                symbol=symbol,
                shares=shares,
                cost_basis=deal_price,
                current_price=base_price,
                buy_date=current_date,
            )

        record = TradeRecord(
            date=current_date,
            symbol=symbol,
            direction="buy",
            shares=shares,
            price=deal_price,
            commission=commission,
            slippage_cost=slippage_cost,
        )
        self.trade_history.append(record)
        logger.debug(
            f"买入 {symbol} {shares}股 @ {deal_price:.4f}，手续费 {commission:.2f}"
        )
        return record

    def _execute_sell(
        self, symbol: str, shares: int, base_price: float, current_date: str
    ) -> TradeRecord | None:
        """执行卖出。"""
        pos = self.positions.get(symbol)
        if pos is None or pos.shares < shares:
            logger.debug(
                f"拒绝交易：{symbol} 持仓不足，持有 {pos.shares if pos else 0}股，要求 {shares}股"
            )
            return None

        deal_price = base_price * (1 - self.slippage_rate)
        slippage_cost = (base_price - deal_price) * shares
        commission = max(deal_price * shares * self.close_cost, self.min_cost)
        proceeds = deal_price * shares - commission

        trade_pnl = (deal_price - pos.cost_basis) * shares
        self.realized_pnl += trade_pnl

        self.cash += proceeds
        pos.shares -= shares

        if pos.shares == 0:
            del self.positions[symbol]
        else:
            pos.current_price = base_price

        record = TradeRecord(
            date=current_date,
            symbol=symbol,
            direction="sell",
            shares=shares,
            price=deal_price,
            commission=commission,
            slippage_cost=slippage_cost,
        )
        self.trade_history.append(record)
        logger.debug(
            f"卖出 {symbol} {shares}股 @ {deal_price:.4f}，手续费 {commission:.2f}"
        )
        return record

    def update_prices(self, prices: dict[str, float]) -> None:
        """每日收盘后更新持仓市值。"""
        for symbol, price in prices.items():
            if symbol in self.positions:
                self.positions[symbol].current_price = price

    def get_nav(self) -> float:
        """总资产 = 现金 + 所有持仓市值。"""
        position_value = sum(pos.market_value for pos in self.positions.values())
        return self.cash + position_value

    def liquidate_all(self, current_date: str) -> list[TradeRecord]:
        """强制清盘所有持仓（跳过 T+1 和整手校验，含滑点和手续费）。"""
        records: list[TradeRecord] = []
        for symbol in list(self.positions.keys()):
            pos = self.positions[symbol]
            record = self._execute_sell(symbol, pos.shares, pos.current_price, current_date)
            if record:
                record.reasoning = "回测结束强制清盘"
                records.append(record)
        return records


# ---------------------------------------------------------------------------
# 日期 & 文本格式化
# ---------------------------------------------------------------------------


def normalize_date(val) -> str:
    """将 datetime / Timestamp / str 统一为 'YYYY-MM-DD' 字符串。

    verl 反序列化 JSONL 时可能将日期字符串转为 datetime 对象。
    """
    if isinstance(val, str):
        return val
    if isinstance(val, datetime):
        return val.strftime("%Y-%m-%d")
    if hasattr(val, "strftime"):  # pd.Timestamp 等
        return val.strftime("%Y-%m-%d")
    return str(val) if val else ""


def _format_date(idx) -> str:
    """日期 → "MM-DD" 短格式（支持 Timestamp / str）。"""
    if isinstance(idx, pd.Timestamp):
        return idx.strftime("%m-%d")
    return str(idx)[-5:]


def _format_volume(vol: float) -> str:
    """成交量 → 可读字符串（亿 / 万 / 原值）。"""
    if vol >= 1e8:
        return f"{vol / 1e8:.1f}亿"
    if vol >= 1e4:
        return f"{vol / 1e4:.0f}万"
    return f"{vol:.0f}"


def format_portfolio_stats(portfolio: Portfolio) -> str:
    nav = portfolio.get_nav()
    cumulative_return = nav / portfolio.initial_cash - 1 if portfolio.initial_cash > 0 else 0.0
    lines: list[str] = [
        "## 当前持仓状态\n",
        f"总资产：{nav:.2f}  现金：{portfolio.cash:.2f}",
        f"累计收益：{cumulative_return:+.2%}  已实现盈亏：{portfolio.realized_pnl:+.2f}",
    ]

    if portfolio.positions:
        lines.append(f"\n持仓明细（{len(portfolio.positions)}只）：")
        for pos in portfolio.positions.values():
            weight = pos.market_value / nav if nav > 0 else 0.0
            lines.append(
                f"- {pos.symbol}: {pos.shares}股 "
                f"成本{pos.cost_basis:.2f} 现价{pos.current_price:.2f} "
                f"浮盈{pos.unrealized_pnl:+.2f}({pos.unrealized_pnl_pct:+.1%}) "
                f"占比{weight:.1%}"
            )
    else:
        lines.append("\n当前无持仓")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Qlib 数据查询（行情 / 指数 / Alpha 因子）
# ---------------------------------------------------------------------------

# 技术指标名 → Qlib 表达式（GetPriceData 的 indicators 参数解析用）
INDICATOR_MAP: dict[str, str] = {
    # 均线
    "MA5": "Mean($close, 5)",
    "MA10": "Mean($close, 10)",
    "MA20": "Mean($close, 20)",
    "MA60": "Mean($close, 60)",
    "EMA12": "EMA($close, 12)",
    "EMA26": "EMA($close, 26)",
    # 波动率
    "VOL_20": "Std($close / Ref($close, 1) - 1, 20)",
    # 动量
    "ROC_5": "$close / Ref($close, 5) - 1",
    "ROC_20": "$close / Ref($close, 20) - 1",
    # 量价
    "VWAP": "Sum($close * $volume, 5) / Sum($volume, 5)",
    "VOL_RATIO_5_20": "Mean($volume, 5) / Mean($volume, 20)",
    # MACD（近似）
    "MACD_DIF": "EMA($close, 12) - EMA($close, 26)",
    # 布林带
    "BOLL_UPPER": "Mean($close, 20) + 2 * Std($close, 20)",
    "BOLL_LOWER": "Mean($close, 20) - 2 * Std($close, 20)",
    # RSI（Qlib 表达式有除零风险，异常时 fallback 到 _compute_rsi_python）
    "RSI_14": (
        "100 - 100 / (1 + "
        "Mean(If($close - Ref($close, 1) > 0, $close - Ref($close, 1), 0), 14) / "
        "Mean(If(Ref($close, 1) - $close > 0, Ref($close, 1) - $close, 0), 14))"
    ),
}

_BASE_FIELDS = ["$open", "$high", "$low", "$close", "$volume"]  # 每次查询都带的 OHLCV
_EXPRESSION_PATTERN = re.compile(r"^[\w\s\$\+\-\*/\(\),\.\<\>\=\!&\|]+$")  # 表达式安全校验
_PERIOD_PATTERN = re.compile(r"^(\d+)d$")  # "5d" / "20d" 格式


def _parse_period_days(period: str) -> int | None:
    """'5d' → 5。格式非法返回 None。"""
    m = _PERIOD_PATTERN.match(period.strip())
    if m:
        return int(m.group(1))
    return None


def _resolve_start_date(current_date: str, period_days: int) -> str:
    """往前推 period_days 个自然日（含 1.5× buffer 覆盖非交易日）。"""
    dt = datetime.strptime(current_date, "%Y-%m-%d")
    buffer_days = max(int(period_days * 1.5), period_days + 10)
    start_dt = dt - timedelta(days=buffer_days)
    return start_dt.strftime("%Y-%m-%d")


def _compute_rsi_python(close_series: pd.Series, period: int = 14) -> pd.Series:
    """SMA-based RSI 计算（Qlib 表达式异常时的 fallback）。"""
    delta = close_series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=close_series.index)
    valid = pd.notna(avg_gain) & pd.notna(avg_loss)  # pyright: ignore[reportAttributeAccessIssue]
    both_zero = valid & (avg_gain == 0) & (avg_loss == 0)
    loss_zero = valid & (avg_loss == 0) & (avg_gain > 0)
    gain_zero = valid & (avg_gain == 0) & (avg_loss > 0)
    normal = valid & (avg_loss > 0) & (avg_gain >= 0)

    rsi[both_zero] = 50.0
    rsi[loss_zero] = 100.0
    rsi[gain_zero] = 0.0
    rs = avg_gain[normal] / avg_loss[normal]
    rsi[normal] = 100 - 100 / (1 + rs)
    return rsi


# ---------------------------------------------------------------------------
# Qlib 初始化 & 超时保护
# ---------------------------------------------------------------------------

_qlib_initialized: bool = False


def qlib_dir(config) -> str | None:
    """从 tool config dict 中提取 qlib_data_dir，非 dict 返回 None。"""
    return config.get("qlib_data_dir") if isinstance(config, dict) else None


def ensure_qlib(qlib_data_dir: str | None = None) -> None:
    """进程级 Qlib 单例初始化（重复调用安全）。"""
    global _qlib_initialized
    if _qlib_initialized:
        return
    if qlib_data_dir:
        import qlib
        try:
            qlib.init(provider_uri=qlib_data_dir, region="cn")
            logger.info(f"Qlib 初始化完成: {qlib_data_dir}")
        except Exception:
            logger.debug("Qlib 已初始化，跳过")
    _qlib_initialized = True


_QLIB_TIMEOUT = 30  # D.features 超时秒数（防 joblib 死锁）



def _safe_features(
    instruments: list[str],
    fields: list[str],
    start_time: str,
    end_time: str,
    freq: str = "day",
) -> pd.DataFrame:
    """D.features 的超时封装（daemon thread + join）。

    防止 Qlib joblib worker 崩溃导致父进程永久阻塞。
    """
    import threading

    from qlib.data import D

    result_holder: list[pd.DataFrame | None] = [None]
    error_holder: list[BaseException | None] = [None]

    def _call() -> None:
        try:
            result_holder[0] = D.features(
                instruments, fields,
                start_time=start_time, end_time=end_time, freq=freq,
            )
        except BaseException as e:
            error_holder[0] = e

    t = threading.Thread(target=_call, daemon=True)
    t.start()
    t.join(timeout=_QLIB_TIMEOUT)

    if t.is_alive():
        logger.error(
            f"D.features 超时 ({_QLIB_TIMEOUT}s)，instruments={instruments}"
        )
        raise concurrent.futures.TimeoutError(
            f"D.features timed out after {_QLIB_TIMEOUT}s"
        )

    if error_holder[0] is not None:
        raise error_holder[0]

    assert result_holder[0] is not None
    return result_holder[0]


def get_current_price(symbol: str, current_date: str) -> float | None:
    """查询当日收盘价，失败返回 None。"""
    try:
        df = _safe_features(
            [symbol], ["$close"],
            start_time=current_date, end_time=current_date,
        )
        if df.empty:
            return None
        return float(df.iloc[-1, 0])
    except concurrent.futures.TimeoutError:
        logger.error(f"[get_current_price] D.features 超时 ({_QLIB_TIMEOUT}s)，symbol={symbol}")
        return None
    except Exception as e:
        logger.warning(f"获取 {symbol} 价格失败: {e}")
        return None


def get_prev_close(symbol: str, current_date: str) -> float | None:
    """查询前一交易日收盘价（涨跌停检查用），失败返回 None。"""
    try:
        start_dt = pd.Timestamp(current_date) - pd.Timedelta(days=10)
        df = _safe_features(
            [symbol], ["$close"],
            start_time=start_dt.strftime("%Y-%m-%d"),  # pyright: ignore[reportAttributeAccessIssue]
            end_time=current_date,
        )
        if df.empty or len(df) < 2:
            return None
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(symbol, level=0)
        return float(df.iloc[-2, 0])
    except concurrent.futures.TimeoutError:
        logger.error(f"[get_prev_close] D.features 超时 ({_QLIB_TIMEOUT}s)，symbol={symbol}")
        return None
    except Exception as e:
        logger.warning(f"获取 {symbol} 前收价失败: {e}")
        return None


def update_portfolio_prices(portfolio: Portfolio, current_date: str) -> None:
    """批量更新持仓现价（遍历 Qlib 查询）。"""
    prices = {}
    for symbol in portfolio.positions:
        price = get_current_price(symbol, current_date)
        if price is not None:
            prices[symbol] = price
    if prices:
        portfolio.update_prices(prices)


def fetch_weighted_close(
    symbol: str,
    future_dates: list[str],
    weights: list[float],
    total_w: float,
    fallback_price: float = 0.0,
) -> float:
    """为单个标的计算前瞻加权收盘价。缺失日期自动归一化权重。"""
    weighted_price = 0.0
    weight_sum = 0.0
    for i, fdate in enumerate(future_dates):
        try:
            df = _safe_features([symbol], ["$close"], start_time=fdate, end_time=fdate)
            if not df.empty:
                close = float(
                    df.xs(symbol, level=0)["$close"].iloc[-1]
                    if isinstance(df.index, pd.MultiIndex)
                    and symbol in df.index.get_level_values(0)
                    else df.iloc[-1, 0]
                )
                if close > 0:
                    weighted_price += weights[i] * close
                    weight_sum += weights[i]
        except concurrent.futures.TimeoutError:
            logger.error(f"[forward_reward] {symbol} {fdate} D.features 超时")
        except Exception as e:
            logger.debug(f"[forward_reward] {symbol} {fdate} 价格获取失败: {e}")

    if weight_sum < 1e-9:
        return fallback_price
    if weight_sum < total_w - 1e-9:
        return weighted_price / weight_sum
    return weighted_price


def format_observation(
    portfolio: Portfolio,
    current_date: str,
    universe: list[str],
    actions_this_day: int,
    max_actions_per_day: int,
    done: bool,
) -> str:
    """TakeAction 执行后返回给 Agent 的观测文本。

    包含：持仓摘要 + 股票池最新价格/可买量 + 交易次数。
    ``done=True`` 时仅返回 "交易日结束。"。
    """
    if done:
        return "交易日结束。"

    parts: list[str] = []
    parts.append(format_portfolio_stats(portfolio))

    # 股票池最新价格 + 可买量（考虑手续费 & 单股 40% 上限）
    if universe:
        cash = portfolio.cash
        nav = portfolio.get_nav()
        lot_size = 100
        max_position_pct = 0.40

        lines = ["## 股票池最新价格\n"]
        lines.append(f"可用现金：{cash:,.2f} 元（总资产 {nav:,.2f} 元）\n")
        for symbol in universe:
            price = get_current_price(symbol, current_date)
            if price is None:
                lines.append(f"- {symbol}: 价格不可用")
                continue

            deal_price = price * (1 + portfolio.slippage_rate)
            cost_per_share = deal_price * (1 + portfolio.open_cost)

            max_shares_by_cash = int(cash / cost_per_share) if cost_per_share > 0 else 0
            max_lots_by_cash = max_shares_by_cash // lot_size
            if max_lots_by_cash > 0:
                gross = deal_price * max_lots_by_cash * lot_size
                commission = max(gross * portfolio.open_cost, portfolio.min_cost)
                if gross + commission > cash:
                    max_lots_by_cash -= 1

            existing_value = portfolio.positions[symbol].market_value if symbol in portfolio.positions else 0.0
            remaining_budget = max(nav * max_position_pct - existing_value, 0.0)
            max_lots_by_limit = int(remaining_budget / deal_price) // lot_size if deal_price > 0 else 0

            max_lots = max(min(max_lots_by_cash, max_lots_by_limit), 0)
            max_shares = max_lots * lot_size
            lot_cost = price * lot_size

            constraint_hint = ""
            if max_lots_by_limit < max_lots_by_cash:
                pct = existing_value / nav * 100 if nav > 0 else 0
                constraint_hint = f"（当前持仓占比{pct:.0f}%，受40%上限约束）"

            lines.append(
                f"- {symbol}: 现价 {price:.2f}，{lot_size}股≈{lot_cost:,.0f}元，"
                f"最多可买 {max_shares} 股{constraint_hint}"
            )
        parts.extend(["", "\n".join(lines)])

    parts.append(
        f"\n（已执行 {actions_this_day}/{max_actions_per_day} 次交易）"
    )
    return "\n".join(parts)
