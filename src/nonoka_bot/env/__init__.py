"""环境接口、动作编解码与空间特征编码模块。"""

from __future__ import annotations

from nonoka_bot.env.action_codec import (
    ACTION_CATEGORIES,
    NUM_ACTIONS,
    RED_FIVE_TIDS,
    action_id_to_category,
    build_legal_mask,
    decode_action,
    encode_action,
    format_action_id,
)
from nonoka_bot.env.decision_filter import is_decision_step

__all__ = [
    "ACTION_CATEGORIES",
    "NUM_ACTIONS",
    "RED_FIVE_TIDS",
    "action_id_to_category",
    "build_legal_mask",
    "decode_action",
    "encode_action",
    "format_action_id",
    "is_decision_step",
]
