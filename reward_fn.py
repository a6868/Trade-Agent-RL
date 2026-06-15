import logging
import math
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
logger.addHandler(logging.FileHandler("logs/reward_fn.log"))

# Step 级别日志：每个训练 step 记录一条摘要
step_logger = logging.getLogger("train_steps")
step_logger.setLevel(logging.INFO)
_step_handler = logging.FileHandler("logs/train_steps.log")
_step_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
step_logger.addHandler(_step_handler)

# 用于检测新 step 的模块级状态
_step_tracker: dict[str, Any] = {
    "last_call_time": 0.0,
    "step_count": 0,
    "batch_scores": [],
    "batch_num_turns": [],
}

# ---------------------------------------------------------------------------
# 离散奖励分桶 — 将连续 r_outcome 映射为 GRPO 可用的离散信号
# ---------------------------------------------------------------------------

_REWARD_BUCKETS: list[tuple[float, float]] = [
    (0.008, 3.0),   # r_outcome >= +0.80% → +3（强于原始策略）
    (0.004, 2.0),   # r_outcome >= +0.40% → +2（明显优于原始策略）
    (0.001, 1.0),   # r_outcome >= +0.10% → +1（小幅优于原始策略）
    (-0.001, 0.0),  # r_outcome >= -0.10% →  0（基本持平）
    (-0.003, -1.0), # r_outcome >= -0.30% → -1（小幅弱于原始策略）
    (-0.008, -2.0), # r_outcome >= -0.80% → -2（明显弱于原始策略）
]
_REWARD_BUCKET_FLOOR: float = -2.0  # r_outcome < -0.80% → -2（严重弱于原始策略）
_INVALID_ROLLOUT_SCORE: float = -3.0  # 工具调用失败 / 无有效 terminal reward


def _bucket_reward(r_outcome: float) -> float:
    """将连续 r_outcome（比率）映射到离散奖励值 {-2, -1, 0, +1, +2, +3}。"""
    for threshold, value in _REWARD_BUCKETS:
        if r_outcome >= threshold:
            return value
    return _REWARD_BUCKET_FLOOR


# ---------------------------------------------------------------------------
# verl compute_score 接口
# ---------------------------------------------------------------------------


def _log_step_boundary() -> None:
    """检测新 step 边界并输出上一个 step 的摘要日志。

    启发式：同一 step 内的 compute_score 调用密集（<10s 间隔），
    不同 step 之间间隔远大于 10s（包含 rollout + 训练时间）。
    """
    now = time.time()
    gap = (
        now - _step_tracker["last_call_time"]
        if _step_tracker["last_call_time"] > 0
        else 0.0
    )
    _step_tracker["last_call_time"] = now

    if gap > 10 and _step_tracker["batch_scores"]:
        # 上一个 step 的所有 compute_score 调用已结束，输出摘要
        scores = _step_tracker["batch_scores"]
        turns = _step_tracker["batch_num_turns"]
        n_degen = _step_tracker.get("batch_degenerate", 0)
        degen_pct = n_degen / len(scores) * 100 if scores else 0
        step_logger.info(
            f"Step {_step_tracker['step_count']} 完成 | "
            f"样本数={len(scores)} | "
            f"reward: mean={np.mean(scores):.4f} min={np.min(scores):.4f} max={np.max(scores):.4f} | "
            f"turns: mean={np.mean(turns):.1f} | "
            f"degenerate: {n_degen}/{len(scores)} ({degen_pct:.0f}%)"
        )
        if degen_pct > 30:
            step_logger.warning(
                f"Step {_step_tracker['step_count']} 退化率 {degen_pct:.0f}% > 30%，"
                f"可能出现 model collapse！"
            )
        _step_tracker["batch_scores"] = []
        _step_tracker["batch_num_turns"] = []
        _step_tracker["batch_degenerate"] = 0

    if gap > 10 or _step_tracker["step_count"] == 0:
        # 新 step 开始
        _step_tracker["step_count"] += 1
        step_logger.info(
            f"Step {_step_tracker['step_count']} 开始 | "
            f"reward 计算阶段（rollout 已完成，即将进入训练）"
        )


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any],
    **kwargs: Any,
) -> float:
    """verl 在 rollout 结束后调用，返回 float score。

    reward 来源（tool_rewards 列表中的值类型）：
      - nan:       数据工具 / TakeAction 中间步（被过滤）
      - r_outcome:  TakeAction done=True 的新策略相对原始策略前瞻收益提升（比率）

    过滤 nan 后取 r_outcome，通过 _bucket_reward() 映射到离散值 {-2, -1, 0, +1, +2, +3}。
    若无有效 reward（未执行 TakeAction stop），返回工具调用失败分数 -3.0。
    """
    _log_step_boundary()

    logger.info(f"[compute_score] data_source={data_source} extra_info={extra_info}")
    num_turns = extra_info.get("num_turns", 0)

    tool_rewards = extra_info.get("tool_rewards", [])
    if not isinstance(tool_rewards, list) or not tool_rewards:
        rollout_scores = extra_info.get("rollout_reward_scores", [])
        tool_rewards = rollout_scores if isinstance(rollout_scores, list) else []

    # 过滤数据工具的 nan，只保留 TakeAction 的有效 reward
    valid_rewards = [r for r in tool_rewards if not math.isnan(r)]

    # 退化 rollout 检测：轮次极少 + 无有效 reward → 工具调用完全失败
    is_degenerate = (num_turns <= 2) and not valid_rewards

    if valid_rewards:
        raw_r_outcome = sum(valid_rewards)
        score = _bucket_reward(raw_r_outcome)
        logger.info(
            f"[compute_score] raw_r_outcome={raw_r_outcome:+.6f} → bucket={score:.1f}"
        )
    else:
        # 未执行任何有效 TakeAction → 工具调用失败分数
        score = _INVALID_ROLLOUT_SCORE
        logger.info(f"[compute_score] no valid rewards → fallback={score:.1f}")

    if is_degenerate:
        logger.warning(
            f"[compute_score] DEGENERATE rollout: num_turns={num_turns}, "
            f"tool_rewards={tool_rewards} → score={score:.1f}"
        )

    _step_tracker["batch_scores"].append(score)
    _step_tracker["batch_num_turns"].append(num_turns or 0)
    if is_degenerate:
        _step_tracker.setdefault("batch_degenerate", 0)
        _step_tracker["batch_degenerate"] += 1

    return score
