"""
市场状态标签提示词计算

所有计算都通过 D.features() 完成，本类只负责：
1. 构造正确的 Qlib 表达式
2. 将计算结果转为标签
3. 按日缓存计算结果（同一天不重复查询）
"""

import logging
import sys
from pathlib import Path

import pandas as pd
from qlib.data import D

sys.path.insert(0, str(Path(__file__).parent.parent))
from core import EnvConfig, MarketState

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# 标签阈值常量，经验值，可根据需要调整以适应不同市场环境

# 波动率分位数 → 标签
_VOL_LOW = 30
_VOL_HIGH = 70

# 动量 → 趋势标签（%）
_TREND_UP = 0.01
_TREND_DOWN = -0.01

# 上涨股票占比 → 宽度标签
_BREADTH_STRONG = 0.60
_BREADTH_WEAK = 0.40

# 成交量偏离 → 活跃度标签（%）
_ACTIVITY_HIGH = 0.20
_ACTIVITY_LOW = -0.20


class MarketStateCalculator:
    """
    基于 Qlib 数据计算标签化市场状态。

    使用按日缓存避免同一天内重复查询 Qlib。
    数据不足时降级：标签设为 "数据不足"，数值设为 0.0。
    """

    def __init__(self, config: EnvConfig | None = None) -> None:
        self._cache: dict[str, MarketState] = {}
        self._config = config or EnvConfig()

    def batch_calculate(self, dates: list[str], index: str | None = None) -> None:
        """批量计算多个日期的市场状态并写入缓存。

        用 4 次 Qlib 批量查询替代 N×4 次逐日查询，大幅加速。
        """
        dates_todo = [d for d in dates if d not in self._cache]
        if not dates_todo:
            return
        index = index or self._config.index

        # --- 1. 指数指标（波动率 / 动量 / 成交量偏离）---
        index_data: dict[str, tuple[float, float, float, float]] = {}
        try:
            index_data = self._batch_index_metrics(dates_todo, index)
        except Exception as e:
            logger.warning(f"批量指数数据获取失败 ({index}): {e}")

        # --- 2. 市场宽度（上涨股票占比）---
        advance_data: dict[str, float] = {}
        try:
            advance_data = self._batch_advance_ratio(dates_todo)
        except Exception as e:
            logger.warning(f"批量市场宽度计算失败: {e}")

        # --- 3. 风格倾向（大盘 vs 小盘）---
        style_data: dict[str, float] = {}
        try:
            style_data = self._batch_style_excess(dates_todo)
        except Exception as e:
            logger.warning(f"批量风格数据获取失败: {e}")

        # --- 组装 MarketState ---
        for date in dates_todo:
            vol_label, vol_pct = "数据不足", 0.0
            trend_short_label, mom_5d = "数据不足", 0.0
            trend_mid_label, mom_20d = "数据不足", 0.0
            breadth_label, adv_ratio = "数据不足", 0.0
            activity_label, vol_dev = "数据不足", 0.0
            style_label, style_excess = "数据不足", 0.0

            if date in index_data:
                vol_pct, mom_5d, mom_20d, vol_dev = index_data[date]
                vol_label = self._classify_volatility(vol_pct)
                trend_short_label = self._classify_trend(mom_5d)
                trend_mid_label = self._classify_trend(mom_20d)
                activity_label = self._classify_activity(vol_dev)

            if date in advance_data:
                adv_ratio = advance_data[date]
                breadth_label = self._classify_breadth(adv_ratio)

            if date in style_data:
                style_excess = style_data[date]
                style_label = self._classify_style(style_excess)

            self._cache[date] = MarketState(
                date=date,
                volatility_label=vol_label,
                trend_short_label=trend_short_label,
                trend_mid_label=trend_mid_label,
                breadth_label=breadth_label,
                activity_label=activity_label,
                style_label=style_label,
                volatility_percentile=vol_pct,
                momentum_5d=mom_5d * 100,
                momentum_20d=mom_20d * 100,
                advance_ratio=adv_ratio,
                volume_deviation=vol_dev * 100,
                style_excess=style_excess * 100,
            )
        logger.info(f"批量计算完成，共 {len(dates_todo)} 个交易日")

    # ------ batch helpers ------

    def _batch_index_metrics(
        self, dates: list[str], index: str
    ) -> dict[str, tuple[float, float, float, float]]:
        """一次查询获取所有日期的指数指标。"""
        lookback = self._config.volatility_lookback
        earliest = pd.Timestamp(min(dates)) - pd.Timedelta(days=int(lookback * 1.6))
        latest = max(dates)

        fields = [
            "Std($close / Ref($close, 1) - 1, 20)",
            "$close / Ref($close, 5) - 1",
            "$close / Ref($close, 20) - 1",
            "Mean($volume, 5) / Mean($volume, 20) - 1",
        ]

        df = D.features(
            [index], fields,
            start_time=earliest.strftime("%Y-%m-%d"),
            end_time=latest, freq="day",
        )
        if df.empty:
            return {}
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(index, level=0)
        df.columns = ["vol_20d", "mom_5d", "mom_20d", "vol_dev"]

        date_set = set(dates)
        result: dict[str, tuple[float, float, float, float]] = {}

        vol_col = df["vol_20d"]
        for i, (idx, row) in enumerate(df.iterrows()):
            date_str = idx.strftime("%Y-%m-%d")
            if date_str not in date_set:
                continue

            # 波动率分位：用到当前日期为止的窗口（最多 lookback 个交易日）
            start_idx = max(0, i - lookback)
            vol_window = vol_col.iloc[start_idx : i + 1].dropna()
            if len(vol_window) < 20:
                continue

            current_vol = row["vol_20d"]
            if pd.isna(current_vol):
                continue
            vol_pct = float((vol_window < current_vol).mean() * 100)

            mom_5d = float(row["mom_5d"]) if pd.notna(row["mom_5d"]) else 0.0
            mom_20d = float(row["mom_20d"]) if pd.notna(row["mom_20d"]) else 0.0
            vol_dev = float(row["vol_dev"]) if pd.notna(row["vol_dev"]) else 0.0
            result[date_str] = (vol_pct, mom_5d, mom_20d, vol_dev)

        return result

    def _batch_advance_ratio(self, dates: list[str]) -> dict[str, float]:
        """一次查询获取所有日期的上涨股票占比。"""
        instruments = D.instruments("all")
        returns = D.features(
            instruments,
            ["$close / Ref($close, 1) - 1"],
            start_time=min(dates), end_time=max(dates), freq="day",
        )
        if returns.empty:
            return {}

        # MultiIndex: (instrument, datetime) → 按 datetime 分组
        if isinstance(returns.index, pd.MultiIndex):
            grouped = returns.groupby(level=1)
        else:
            return {}

        date_set = set(dates)
        result: dict[str, float] = {}
        for ts, group in grouped:
            date_str = ts.strftime("%Y-%m-%d")
            if date_str not in date_set:
                continue
            valid = group.dropna()
            if len(valid) == 0:
                continue
            result[date_str] = float((valid.iloc[:, 0] > 0).mean())
        return result

    def _batch_style_excess(self, dates: list[str]) -> dict[str, float]:
        """一次查询获取所有日期的风格超额。"""
        large_cap = self._config.large_cap_index
        small_cap = self._config.small_cap_index
        earliest = pd.Timestamp(min(dates)) - pd.Timedelta(days=40)
        latest = max(dates)
        fields = ["$close / Ref($close, 20) - 1"]

        df_large = D.features(
            [large_cap], fields,
            start_time=earliest.strftime("%Y-%m-%d"),
            end_time=latest, freq="day",
        )
        df_small = D.features(
            [small_cap], fields,
            start_time=earliest.strftime("%Y-%m-%d"),
            end_time=latest, freq="day",
        )
        if df_large.empty or df_small.empty:
            return {}
        if isinstance(df_large.index, pd.MultiIndex):
            df_large = df_large.xs(large_cap, level=0)
        if isinstance(df_small.index, pd.MultiIndex):
            df_small = df_small.xs(small_cap, level=0)

        date_set = set(dates)
        result: dict[str, float] = {}
        for idx in df_large.index:
            date_str = idx.strftime("%Y-%m-%d")
            if date_str not in date_set:
                continue
            if idx not in df_small.index:
                continue
            large_ret = float(df_large.loc[idx].iloc[0]) if pd.notna(df_large.loc[idx].iloc[0]) else 0.0
            small_ret = float(df_small.loc[idx].iloc[0]) if pd.notna(df_small.loc[idx].iloc[0]) else 0.0
            result[date_str] = large_ret - small_ret
        return result

    def calculate(self, current_date: str, index: str | None = None) -> MarketState:
        """计算当日市场状态标签。

        Args:
            current_date: 当前交易日。
            index: 指数代码，默认使用配置中的 index。

        Returns:
            MarketState 实例。
        """
        if current_date in self._cache:
            return self._cache[current_date]

        index = index or self._config.index
        state = self._compute(current_date, index)
        self._cache[current_date] = state
        return state

    def _compute(self, current_date: str, index: str) -> MarketState:
        """实际计算逻辑。"""
        # 各维度默认值（数据不足时降级）
        vol_label, vol_pct = "数据不足", 0.0
        trend_short_label, mom_5d = "数据不足", 0.0
        trend_mid_label, mom_20d = "数据不足", 0.0
        breadth_label, adv_ratio = "数据不足", 0.0
        activity_label, vol_dev = "数据不足", 0.0
        style_label, style_excess = "数据不足", 0.0

        # 1. 波动率 + 动量 + 成交量偏离（从指数数据一次获取）
        try:
            vol_pct, mom_5d, mom_20d, vol_dev = self._fetch_index_metrics(
                current_date, index
            )
            vol_label = self._classify_volatility(vol_pct)
            trend_short_label = self._classify_trend(mom_5d)
            trend_mid_label = self._classify_trend(mom_20d)
            activity_label = self._classify_activity(vol_dev)
        except Exception as e:
            logger.warning(f"指数数据获取失败 ({index}): {e}")

        # 2. 市场宽度（上涨股票占比）
        try:
            adv_ratio = self._fetch_advance_ratio(current_date)
            breadth_label = self._classify_breadth(adv_ratio)
        except Exception as e:
            logger.warning(f"市场宽度计算失败: {e}")

        # 3. 风格倾向（大盘 vs 小盘）
        try:
            style_excess = self._fetch_style_excess(current_date)
            style_label = self._classify_style(style_excess)
        except Exception as e:
            logger.warning(f"风格数据获取失败: {e}")

        return MarketState(
            date=current_date,
            volatility_label=vol_label,
            trend_short_label=trend_short_label,
            trend_mid_label=trend_mid_label,
            breadth_label=breadth_label,
            activity_label=activity_label,
            style_label=style_label,
            volatility_percentile=vol_pct,
            momentum_5d=mom_5d * 100,  # 转为百分比
            momentum_20d=mom_20d * 100,
            advance_ratio=adv_ratio,
            volume_deviation=vol_dev * 100,
            style_excess=style_excess * 100,
        )

    def _fetch_index_metrics(
        self, current_date: str, index: str
    ) -> tuple[float, float, float, float]:
        """从指数获取波动率分位数、5d/20d 动量、成交量偏离。"""
        lookback = self._config.volatility_lookback
        start_dt = pd.Timestamp(current_date) - pd.Timedelta(days=int(lookback * 1.6))
        start_date: str = start_dt.strftime("%Y-%m-%d")  # pyright: ignore[reportAttributeAccessIssue]

        fields = [
            "Std($close / Ref($close, 1) - 1, 20)",  # 20日波动率
            "$close / Ref($close, 5) - 1",  # 5日动量
            "$close / Ref($close, 20) - 1",  # 20日动量
            "Mean($volume, 5) / Mean($volume, 20) - 1",  # 成交量偏离
        ]

        df = D.features(
            [index], fields, start_time=start_date, end_time=current_date, freq="day"
        )

        if df.empty:
            raise ValueError(f"指数 {index} 无数据")

        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(index, level=0)

        df.columns = ["vol_20d", "mom_5d", "mom_20d", "vol_dev"]

        vol_series = df["vol_20d"].dropna()
        if len(vol_series) < 20:
            raise ValueError("波动率数据不足")

        current_vol = vol_series.iloc[-1]
        vol_percentile = float((vol_series < current_vol).mean() * 100)

        latest = df.iloc[-1]
        mom_5d = float(latest["mom_5d"]) if pd.notna(latest["mom_5d"]) else 0.0
        mom_20d = float(latest["mom_20d"]) if pd.notna(latest["mom_20d"]) else 0.0
        vol_dev = float(latest["vol_dev"]) if pd.notna(latest["vol_dev"]) else 0.0

        return vol_percentile, mom_5d, mom_20d, vol_dev

    def _fetch_advance_ratio(self, current_date: str) -> float:
        """计算当日上涨股票占比。"""
        instruments = D.instruments("all")
        returns = D.features(
            instruments,
            ["$close / Ref($close, 1) - 1"],
            start_time=current_date,
            end_time=current_date,
            freq="day",
        )

        if returns.empty:
            raise ValueError("全市场数据为空")

        valid = returns.dropna()
        if len(valid) == 0:
            raise ValueError("无有效涨跌数据")

        return float((valid.iloc[:, 0] > 0).mean())

    def _fetch_style_excess(self, current_date: str) -> float:
        """计算大盘 vs 小盘的近 20 日超额收益。"""
        large_cap = self._config.large_cap_index
        small_cap = self._config.small_cap_index

        start_dt = pd.Timestamp(current_date) - pd.Timedelta(days=40)
        start_date: str = start_dt.strftime("%Y-%m-%d")  # pyright: ignore[reportAttributeAccessIssue]

        fields = ["$close / Ref($close, 20) - 1"]

        df_large = D.features(
            [large_cap],
            fields,
            start_time=start_date,
            end_time=current_date,
            freq="day",
        )
        df_small = D.features(
            [small_cap],
            fields,
            start_time=start_date,
            end_time=current_date,
            freq="day",
        )

        if df_large.empty or df_small.empty:
            raise ValueError("大/小盘指数数据缺失")

        if isinstance(df_large.index, pd.MultiIndex):
            df_large = df_large.xs(large_cap, level=0)
        if isinstance(df_small.index, pd.MultiIndex):
            df_small = df_small.xs(small_cap, level=0)

        large_ret = (
            float(df_large.iloc[-1, 0]) if pd.notna(df_large.iloc[-1, 0]) else 0.0
        )
        small_ret = (
            float(df_small.iloc[-1, 0]) if pd.notna(df_small.iloc[-1, 0]) else 0.0
        )

        return large_ret - small_ret

    @staticmethod
    def _classify_volatility(percentile: float) -> str:
        if percentile < _VOL_LOW:
            return "低"
        elif percentile > _VOL_HIGH:
            return "高"
        return "中"

    @staticmethod
    def _classify_trend(momentum: float) -> str:
        if momentum > _TREND_UP:
            return "上行"
        elif momentum < _TREND_DOWN:
            return "下行"
        return "震荡"

    @staticmethod
    def _classify_breadth(advance_ratio: float) -> str:
        if advance_ratio > _BREADTH_STRONG:
            return "强"
        elif advance_ratio < _BREADTH_WEAK:
            return "偏弱"
        return "中性"

    @staticmethod
    def _classify_activity(volume_deviation: float) -> str:
        if volume_deviation > _ACTIVITY_HIGH:
            return "放量"
        elif volume_deviation < _ACTIVITY_LOW:
            return "萎缩"
        return "正常"

    @staticmethod
    def _classify_style(excess: float) -> str:
        if excess > 0.01:
            return "大盘价值优于小盘成长"
        elif excess < -0.01:
            return "小盘成长优于大盘价值"
        return "风格均衡"
