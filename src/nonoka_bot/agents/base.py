"""智能体统一协议与预测输出结构。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from riichienv import Action, Observation


@dataclass(frozen=True)
class ActionPrediction:
    """单步推理的完整输出（供竞技场、MJAI 适配器与逐打复盘共用）。"""

    action: Action
    action_id: int
    probs: np.ndarray        # 形状 (84,), float32，非法动作严格为 0
    rank_probs: np.ndarray   # 形状 (4,), float32，终局 1..4 位概率分布
    legal_mask: np.ndarray   # 形状 (84,), bool


class BaseAgent(Protocol):
    """NonokaBot 所有对局智能体的统一最小协议。"""

    def reset(self) -> None:
        """在每场新半庄开始前重置内部状态。"""
        ...

    def act(self, obs: Observation) -> Action:
        """根据当前玩家视角 Observation 返回一个合法 Action。"""
        ...
