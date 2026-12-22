"""Centralized internal tuning defaults (not exposed as CLI flags; edit here to tune)."""
from __future__ import annotations

# ── MCTS / optimize loop ──────────────────────────────
EXPLORATION = 1.4              # UCB1 探索系数
EXPLORATION_MIN = 0.5         # 余弦退火终点;None=不退火
EARLY_STOP_PATIENCE = 5        # 连续 N 轮 Dev 分数未严格提升即停;0=禁用


# ── 工具运行时 ────────────────────────────────────────
TOOL_MAX_CALLS = 1             # 单 tool 节点扇出工具调用次数上限

# ── 评测故障注入(方向 A)──────────────────────────────
# CLI 只保留 --fault-injection {off|eval|full} 总开关;子参数在这里调
FAULT_P_ERR = 0.30             # F1 transient_error 概率, [0,1]
FAULT_SEED = 42                # 注入 RNG seed(同 seed → 同决策, A/B 可比)
FAULT_RECOVER_AFTER = 2        # 第 K 次起确定性恢复(retry_max>=K-1 可恢复)
