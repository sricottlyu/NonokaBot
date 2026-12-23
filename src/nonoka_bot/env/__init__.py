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
from nonoka_bot.env.board_state import IncrementalBoardState, mjai_to_tile34
from nonoka_bot.env.decision_filter import is_decision_step
from nonoka_bot.env.encoder import (
    CHANNEL_SPECS,
    NUM_FEATURE_CHANNELS,
    NUM_TILE_TYPES,
    SpatialFeatureEncoder,
)

__all__ = [
    "ACTION_CATEGORIES",
    "CHANNEL_SPECS",
    "NUM_ACTIONS",
    "NUM_FEATURE_CHANNELS",
    "NUM_TILE_TYPES",
    "RED_FIVE_TIDS",
    "IncrementalBoardState",
    "SpatialFeatureEncoder",
    "action_id_to_category",
    "build_legal_mask",
    "decode_action",
    "encode_action",
    "format_action_id",
    "is_decision_step",
    "mjai_to_tile34",
]
