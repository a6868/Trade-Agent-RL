"""
生成 RL 训练数据集（JSONL 格式）。

每条样本代表一个单日交易 episode：
- prompt: [system_msg, user_msg] — 初始对话上下文（含初始持仓和现金）
- create_kwargs.scenario: 环境初始化参数（日期、股票池、初始资金、初始持仓）

初始持仓在数据集生成时随机确定并固化，确保：
1. 同一 GRPO 组内的所有 rollout 使用完全相同的初始持仓
2. 数据集可读 — 打开 JSONL 即可看到每条样本的完整初始条件

支持 --num-samples 生成超过交易日数量的样本：同一交易日可出现多条记录，
每条具有不同的随机初始持仓，增加训练多样性。

Usage (需在训练环境 verl-next conda 中运行):
    python scripts/gen_rl_dataset.py
    python scripts/gen_rl_dataset.py --num-samples 500 --max-position-value 300000
    python scripts/gen_rl_dataset.py --initial-cash 500000 --max-position-value 100000
    python scripts/gen_rl_dataset.py --universe SH600519 SH601398 SH600036
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import sys
from pathlib import Path

import pandas as pd

# 确保项目根目录在 sys.path 中
sys.path.insert(0, str(Path(__file__).parent.parent))

from market_state import MarketStateCalculator
from core import EnvConfig
from train_data_config import (
    DEFAULT_UNIVERSE,
    END_DATE,
    INITIAL_CASH,
    START_DATE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

_MAX_POSITION_STOCKS = 3  # 最多持有几只（固定）


def render_daily_system_prompt(
    universe: list[str] | None = None,
    macro_insights: str = "",
) -> str:
    """渲染单日 MVP 的系统提示词。"""
    if universe:
        universe_text = "- 可交易标的范围：" + "、".join(universe)
    else:
        universe_text = "- 可交易标的范围：全部 A 股"

    return f"""
# Role

你是一个专业的量化交易分析师，负责分析 A 股市场并做出交易决策。你需要通过分析市场数据、计算技术指标和 Alpha 因子来决定是否买入或卖出持仓标的。

## Rules
- 每次交易股数须为 100 的整数倍
- 当日买入的股票不能当日卖出（初始持仓可当日卖出）
- 交易成本：买入万五 + 千一滑点，卖出千一点五+ 千一滑点
- 每日最多分析 3 轮，每轮最多调用 3 个数据工具
- 最多执行 {len(universe) if universe else 2} 次交易操作（买入或卖出均计入）
- **必须**在每个交易日结束时调用 TakeAction(type="stop")，不允许在未调用 stop 的情况下结束
{universe_text}

## Workflow

每个交易日你会收到最近 5 天的市场状态、持仓明细和现金余额。你的工作流程是：

1. **获取数据**：调用数据工具获取需要的行情、指标或因子数据
2. **分析推理**：在工具返回数据后，在思考中综合分析所有信息，形成交易观点。
   - 信息不足：跳回步骤 1 继续获取数据
   - 信息充分：进入步骤 3 执行交易
   - 达到最大分析轮数仍无法形成明确观点：跳转步骤 4 结束操作
3. **执行交易**：
   - 买入/卖出：调用 TakeAction(type="buy"/"sell", symbol=..., amount=...)
   - 若还有分析轮数，可跳回步骤 1 继续获取数据并分析其他标的
4. **结束操作**：调用 TakeAction(type="stop")

## Tools
你可以调用如下数据工具，每次调用后，你会得到工具返回的数据结果：

### get_price_data
获取**单个**标的的历史行情和技术指标（symbol 为字符串，不接受列表）。indicators 只能使用一下名称（区分大小写）：

MA5, MA10, MA20, MA60, EMA12, EMA26, VOL_20, ROC_5, ROC_20, VWAP, VOL_RATIO_5_20,
MACD_DIF, BOLL_UPPER, BOLL_LOWER, RSI_14

如需计算其他指标，请使用 compute_alpha_factor 自定义表达式。

### compute_alpha_factor
计算自定义因子。`expression` 必须是**纯 Qlib 表达式**，只能包含 `$open/$high/$low/$close/$volume`、数字、运算符和 Qlib 函数。

禁止：
- 加中文解释、注释、Markdown，例如 `--5日均价偏离`
- 使用指标别名，例如 `MA5`、`MA20`、`RSI_14`

正确示例：
- `$close / Ref($close, 5) - 1`
- `Mean($close, 5) / Mean($close, 20) - 1`
- `Corr($close, $volume, 10)`

如需 `RSI_14`，请调用 `get_price_data(indicators=["RSI_14"])`。

### get_macro_indicators
获取大盘环境指标，period 如 "20d"、"60d" 可查询不同时间跨度的大盘行情。index 参数可选，默认为沪深300（SH000300）。

> period 参数统一使用 "5d"/"20d"/"60d" 格式，每次请求最多并行调用 3 个数据工具。

## 分析要求

- **多维分析**：综合考虑趋势、波动率、量价关系、大盘环境等多个维度
- **证据驱动**：每个判断都要引用具体数据支持，并在 reasoning 字段中清晰表达你的分析逻辑
- **风险意识**：始终评估下行风险，避免过度集中持仓
- **效率优先**：尽量用最少的工具调用获取关键信息，避免冗余查询，可以在一次请求中最大调用 3 个数据工具
- **坦诚表达不确定性**：在信息不充分时，明确表达你的置信度

请严格按照上述规则和流程进行分析和决策。

# 大盘环境说明

{macro_insights}
""".strip()


def get_trading_dates(
    start_date: str,
    end_date: str,
    qlib_data_dir: str = "data/qlib_data",
) -> list[str]:
    """从 Qlib 获取 A 股交易日历。"""
    import qlib
    from qlib.data import D

    qlib.init(provider_uri=qlib_data_dir, region="cn")
    cal = D.calendar(start_time=start_date, end_time=end_date, freq="day")
    return [d.strftime("%Y-%m-%d") for d in cal]


def make_env_id(date: str, universe: list[str], sample_idx: int = 0) -> str:
    """生成 env_id：同一 prompt 的所有 GRPO rollout 共享此 ID。

    sample_idx 区分同一交易日的不同持仓样本。
    """
    key = f"{date}:{'|'.join(universe)}:{sample_idx}"
    return hashlib.md5(key.encode()).hexdigest()[:16]


def get_open_prices(
    date: str,
    universe: list[str],
) -> dict[str, float]:
    """获取 universe 各股当日开盘价，返回 {symbol: price}。"""
    from qlib.data import D

    try:
        df = D.features(
            universe, ["$open"],
            start_time=date, end_time=date, freq="day",
        )
    except Exception as e:
        logger.warning(f"[{date}] 获取开盘价失败: {e}")
        return {}

    if df.empty:
        return {}

    open_prices: dict[str, float] = {}
    for sym in universe:
        try:
            if isinstance(df.index, pd.MultiIndex):
                lvl0 = df.index.get_level_values(0)
                if sym in lvl0:
                    sub = df.xs(sym, level=0)
                    if not sub.empty:
                        val = float(sub.iloc[-1, 0])
                    else:
                        continue
                else:
                    continue
            else:
                val = float(df.iloc[-1, 0])
            if val > 0:
                open_prices[sym] = val
        except Exception:
            continue
    return open_prices


def get_open_prices_bulk(
    start_date: str,
    end_date: str,
    universe: list[str],
) -> dict[str, dict[str, float]]:
    """
    批量获取所有交易日的开盘价，返回 {date: {symbol: price}}。

    一次 Qlib 查询替代 N 次逐日查询。
    """
    from qlib.data import D

    try:
        df = D.features(
            universe, ["$open"],
            start_time=start_date, end_time=end_date, freq="day",
        )
    except Exception as e:
        logger.warning(f"批量获取开盘价失败: {e}")
        return {}

    if df.empty:
        return {}

    result: dict[str, dict[str, float]] = {}

    if isinstance(df.index, pd.MultiIndex):
        # MultiIndex: (instrument, datetime)
        for sym in universe:
            lvl0 = df.index.get_level_values(0)
            if sym not in lvl0:
                continue
            sub = df.xs(sym, level=0)
            for idx, row in sub.iterrows():
                date_str = idx.strftime("%Y-%m-%d")
                val = float(row.iloc[0])
                if val > 0:
                    result.setdefault(date_str, {})[sym] = val
    else:
        # 单只股票
        sym = universe[0]
        for idx, row in df.iterrows():
            date_str = idx.strftime("%Y-%m-%d")
            val = float(row.iloc[0])
            if val > 0:
                result.setdefault(date_str, {})[sym] = val

    return result


def generate_initial_positions(
    open_prices: dict[str, float],
    initial_cash: float,
    max_position_value: float,
) -> tuple[list[dict], float]:
    """随机生成初始持仓。

    Args:
        open_prices: {symbol: price} 当日可用股票及开盘价。
        initial_cash: 初始总资产。
        max_position_value: 持仓总市值上限。

    Returns:
        (positions, cash) — positions 为 [{symbol, shares, price}, ...], cash 为剩余现金。
    """
    if not open_prices:
        return [], initial_cash

    # 随机选 0~3 只股票
    n_stocks = random.randint(0, min(_MAX_POSITION_STOCKS, len(open_prices)))
    if n_stocks == 0:
        return [], initial_cash

    selected = random.sample(list(open_prices.keys()), n_stocks)

    # 在预算内随机分配手数
    positions: list[dict] = []
    remaining_budget = max_position_value
    for sym in selected:
        price = open_prices[sym]
        lot_cost = price * 100
        if remaining_budget < lot_cost:
            break
        max_lots = int(remaining_budget / lot_cost)
        if max_lots == 0:
            continue
        lots = random.randint(1, max_lots)
        shares = lots * 100
        cost = shares * price
        positions.append({"symbol": sym, "shares": shares, "price": round(price, 2)})
        remaining_budget -= cost

    position_value = sum(p["shares"] * p["price"] for p in positions)
    cash = round(initial_cash - position_value, 2)
    return positions, cash


def format_user_message(
    date: str,
    positions: list[dict],
    cash: float,
    initial_cash: float,
) -> str:
    """构造 user message，包含交易日、初始持仓和现金。"""
    lines = [f"当前交易日：{date}。"]

    if positions:
        lines.append("初始持仓：")
        for p in positions:
            value = p["shares"] * p["price"]
            lines.append(
                f'- {p["symbol"]} {p["shares"]}股，成本 {p["price"]:.2f} 元/股'
                f"（市值 {value:,.0f} 元）"
            )
        lines.append(f"可用现金：{cash:,.2f} 元（总资产 {initial_cash:,.0f} 元）")
    else:
        lines.append("初始持仓：空仓")
        lines.append(f"可用现金：{cash:,.2f} 元")

    lines.append("")
    lines.append("请开始分析市场并做出交易决策。")
    return "\n".join(lines)


def build_record(
    date: str,
    universe: list[str],
    initial_cash: float,
    positions: list[dict],
    cash: float,
    system_prompt: str,
    sample_idx: int = 0,
) -> dict:
    """构造单条 JSONL 训练样本。"""
    env_id = make_env_id(date, universe, sample_idx)

    user_msg = format_user_message(date, positions, cash, initial_cash)

    return {
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "data_source": "a_stock_single_day",
        "agent_name": "trader_agent",
        "reward_model": {"ground_truth": ""},
        # verl RLHFDataset 从 extra_info 中提取 tools_kwargs（见 rl_dataset.py L354）
        "extra_info": {
            "date": date,
            "env_id": env_id,
            "sample_idx": sample_idx,
            "need_tools_kwargs": True,
            "tools_kwargs": {
                tool_name: {
                    "create_kwargs": {
                        "env_id": env_id,
                        "scenario": {
                            "start_date": date,
                            "end_date": date,
                            "initial_cash": initial_cash,
                            "universe": universe,
                            "initial_positions": positions,
                        },
                    },
                }
                for tool_name in [
                    "get_price_data",
                    "get_macro_indicators",
                    "compute_alpha_factor",
                    "TakeAction",
                ]
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 RL 训练数据集")
    parser.add_argument(
        "--output-dir", default="data", help="输出目录（默认 data/）"
    )
    parser.add_argument(
        "--universe",
        nargs="+",
        default=None,
        help="股票池（同时作为可交易范围和可选持仓），默认使用 train_data_config.DEFAULT_UNIVERSE",
    )
    parser.add_argument(
        "--initial-cash",
        type=float,
        default=INITIAL_CASH,
        help=f"初始总资产（默认 {INITIAL_CASH:.0f}，取自 train_data_config.INITIAL_CASH）",
    )
    parser.add_argument(
        "--max-position-value",
        type=float,
        default=400_000.0,
        help="初始持仓总市值上限（默认 400000）",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=0,
        help="总样本数。0=每个交易日一条；>交易日数时同日可出现多条不同持仓",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="验证集比例（按交易日切分，默认 0.1）",
    )
    parser.add_argument(
        "--qlib-data-dir",
        default="data/qlib_data/cn_data",
        help="Qlib 数据目录（默认 data/qlib_data/cn_data）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子（控制初始持仓生成和数据顺序的可复现性）",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    universe = args.universe or DEFAULT_UNIVERSE

    if args.max_position_value > args.initial_cash:
        parser.error(
            f"--max-position-value ({args.max_position_value:.0f}) "
            f"不能大于 --initial-cash ({args.initial_cash:.0f})，否则 cash 会为负"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"获取 A 股交易日历: {START_DATE} ~ {END_DATE}")
    trading_dates = get_trading_dates(START_DATE, END_DATE, args.qlib_data_dir)
    logger.info(f"共 {len(trading_dates)} 个交易日，股票池 {len(universe)} 只")

    num_samples = args.num_samples if args.num_samples > 0 else len(trading_dates)

    # --- 批量预计算：macro_insights / system_prompt / open_prices ---
    env_config = EnvConfig(qlib_data_dir=args.qlib_data_dir)
    market_calc = MarketStateCalculator(env_config)

    # 批量计算市场状态（4 次 Qlib 查询替代 ~N×4 次）
    logger.info("批量计算市场状态...")
    market_calc.batch_calculate(trading_dates)

    # 批量获取开盘价（1 次 Qlib 查询替代 N 次）
    logger.info("批量获取开盘价...")
    cache_prices = get_open_prices_bulk(START_DATE, END_DATE, universe)

    # 生成 system_prompt 缓存
    cache_prompt: dict[str, str] = {}
    for date in trading_dates:
        try:
            macro_insights = market_calc.calculate(date).to_text()
        except Exception as e:
            logger.warning(f"[{date}] macro_insights 获取失败: {e}")
            macro_insights = ""
        cache_prompt[date] = render_daily_system_prompt(
            universe=universe,
            macro_insights=macro_insights,
        )
        # 确保每个日期都有 open_prices 条目
        cache_prices.setdefault(date, {})

    logger.info(f"缓存完成，开始生成 {num_samples} 条样本")

    # --- 生成样本：循环遍历交易日，同日可出现多次 ---
    records: list[dict] = []
    for i in range(num_samples):
        date = trading_dates[i % len(trading_dates)]
        sample_idx = i // len(trading_dates)  # 第几轮遍历

        positions, cash = generate_initial_positions(
            cache_prices[date], args.initial_cash, args.max_position_value,
        )
        records.append(
            build_record(
                date, universe, args.initial_cash,
                positions, cash, cache_prompt[date],
                sample_idx=sample_idx,
            )
        )

    # --- 按日期切分 train/val（防止数据泄露） ---
    n_val_dates = max(1, int(len(trading_dates) * args.val_ratio))
    val_date_set = set(trading_dates[-n_val_dates:])
    train_records = [r for r in records if r["extra_info"]["date"] not in val_date_set]
    val_records = [r for r in records if r["extra_info"]["date"] in val_date_set]

    # 打乱各 split 内部顺序，避免 JSONL 记录按交易日期递增排列。
    # 使用独立 RNG，避免初始持仓生成逻辑变化影响最终数据顺序。
    shuffle_rng = random.Random(args.seed)
    shuffle_rng.shuffle(train_records)
    shuffle_rng.shuffle(val_records)

    for split, recs in [("train", train_records), ("val", val_records)]:
        path = output_dir / f"rl_{split}.json"
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logger.info(f"{split}: {len(recs)} 条样本 → {path}")

    logger.info(
        f"数据集生成完毕 | 总样本 {len(records)} | "
        f"交易日 {len(trading_dates)} | "
        f"每日最多 {num_samples // len(trading_dates) + 1} 条"
    )

    # 抽查
    sample = records[0]
    logger.info(
        f"抽查第 0 条:\n"
        f"  date: {sample['extra_info']['date']}, "
        f"sample_idx: {sample['extra_info']['sample_idx']}\n"
        f"  user_msg:\n{sample['prompt'][1]['content']}\n"
        f"  positions: {sample['extra_info']['tools_kwargs']['TakeAction']['create_kwargs']['scenario']['initial_positions']}"
    )


if __name__ == "__main__":
    main()
