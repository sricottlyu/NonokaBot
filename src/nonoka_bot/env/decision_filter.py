"""统一决策点过滤器。

在训练、验证、测试与牌谱分析中共用同一函数，
避免因多张同种物理牌（136-TID）映射为同一编码动作而把强制单选步误算为真实决策。
"""

from __future__ import annotations

from riichienv import Observation

from nonoka_bot.env.action_codec import build_legal_mask


def is_decision_step(obs: Observation) -> bool:
    """判断当前 Observation 是否存在至少 2 个实质不同的编码合法动作。"""
    return int(build_legal_mask(obs).sum()) > 1
