"""84 维立直麻将动作编解码器（对齐 riichienv 两步立直与摸切保真）。"""

from __future__ import annotations

import numpy as np
from riichienv import Action, ActionType, Observation

# 统一动作空间维度与赤宝牌 136 编码 ID（5mr=16, 5pr=52, 5sr=88）
NUM_ACTIONS: int = 84
RED_FIVE_TIDS: tuple[int, int, int] = (16, 52, 88)
_RED_FIVE_SET: frozenset[int] = frozenset(RED_FIVE_TIDS)
_RED_TID_TO_DISCARD_ID: dict[int, int] = {16: 34, 52: 35, 88: 36}

# 6 大监控类别：用于分项追踪稀有动作（吃/碰/杠/立直/过）的准确率
ACTION_CATEGORIES: tuple[str, ...] = ("discard", "chi", "pon", "kan", "riichi", "pass")

# 34 种标准牌名（与 riichienv 34 进制索引 0..33 一一对应）
TILE_NAMES_34: tuple[str, ...] = tuple(
    [f"{n}m" for n in range(1, 10)]
    + [f"{n}p" for n in range(1, 10)]
    + [f"{n}s" for n in range(1, 10)]
    + ["E", "S", "W", "N", "P", "F", "C"]
)

_ACTION_ID_RIICHI = 37
_ACTION_ID_CHI_NO_RED = 38  # 38=低吃, 39=嵌吃, 40=高吃
_ACTION_ID_CHI_RED = 41     # 41=低吃(含赤), 42=嵌吃(含赤), 43=高吃(含赤)
_ACTION_ID_PON_NO_RED = 44
_ACTION_ID_PON_RED = 45
_ACTION_ID_DAIMINKAN = 46
_ACTION_ID_KAN_BASE = 47    # 47..80: 暗杠或加杠，按 tile // 4 索引
_ACTION_ID_AGARI = 81       # 自摸或荣和
_ACTION_ID_KYUSHU = 82      # 九种九牌
_ACTION_ID_PASS = 83        # 跳过/过


def _classify_chi_offset(called_tile: int, consume_tiles: list[int]) -> int:
    """根据目标牌相对消耗牌的数值位置判定低吃(0)/嵌吃(1)/高吃(2)。

    注意：riichienv 会对 consume_tiles 排序，绝不能依赖列表原始顺序。
    """
    if len(consume_tiles) != 2:
        raise ValueError(f"CHI 动作必须恰好消耗 2 张手牌，实际收到: {consume_tiles}")
    t_called = called_tile // 4
    c0, c1 = sorted(t // 4 for t in consume_tiles)
    if t_called < c0:
        return 0  # 低吃（例如吃 3 消耗 4, 5）
    if c0 < t_called < c1:
        return 1  # 嵌吃（例如吃 4 消耗 3, 5）
    if t_called > c1:
        return 2  # 高吃（例如吃 6 消耗 4, 5）
    raise ValueError(f"非法的 CHI 组合: tile={called_tile}, consume_tiles={consume_tiles}")


def encode_action(action: Action) -> int:
    """将 riichienv 的 Action 对象编码为 0..83 离散动作 ID。"""
    at = action.action_type

    if at == ActionType.DISCARD:
        if action.tile is None:
            raise ValueError("DISCARD 动作缺少 tile")
        if action.tile in _RED_TID_TO_DISCARD_ID:
            return _RED_TID_TO_DISCARD_ID[action.tile]
        return int(action.tile) // 4

    if at == ActionType.RIICHI:
        return _ACTION_ID_RIICHI

    if at == ActionType.CHI:
        if action.tile is None:
            raise ValueError("CHI 动作缺少 tile")
        consumed = list(action.consume_tiles)
        offset = _classify_chi_offset(int(action.tile), consumed)
        has_red = any(int(t) in _RED_FIVE_SET for t in consumed)
        return (_ACTION_ID_CHI_RED if has_red else _ACTION_ID_CHI_NO_RED) + offset

    if at == ActionType.PON:
        has_red = any(int(t) in _RED_FIVE_SET for t in action.consume_tiles)
        return _ACTION_ID_PON_RED if has_red else _ACTION_ID_PON_NO_RED

    if at == ActionType.DAIMINKAN:
        return _ACTION_ID_DAIMINKAN

    if at in (ActionType.ANKAN, ActionType.KAKAN):
        if action.tile is not None:
            tile_tid = int(action.tile)
        elif action.consume_tiles:
            tile_tid = int(action.consume_tiles[0])
        else:
            raise ValueError(f"{at} 动作缺少 tile 与 consume_tiles")
        return _ACTION_ID_KAN_BASE + (tile_tid // 4)

    if at in (ActionType.TSUMO, ActionType.RON):
        return _ACTION_ID_AGARI

    if at == ActionType.KYUSHU_KYUHAI:
        return _ACTION_ID_KYUSHU

    if at == ActionType.PASS:
        return _ACTION_ID_PASS

    raise ValueError(f"不支持的四麻动作类型: {at}")


def build_legal_mask(obs: Observation) -> np.ndarray:
    """根据 Observation 的合法动作列表构建形状为 (84,) 的布尔掩码。"""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    for act in obs.legal_actions():
        mask[encode_action(act)] = True
    return mask


def decode_action(action_id: int, obs: Observation) -> Action:
    """将 0..83 动作 ID 确定性反向解码为当前局面下的合法 Action。

    保真规则：
    1. 普通切牌（0..33）：若 obs.drawn_tile 在候选集合中，一律优先选它，
       确保引擎记录真实的摸切（tsumogiri），避免向对手泄露虚假的手切情报。
    2. 等价吃/碰组合：确定性挑选字典序最小的 consume_tiles。
    """
    candidates = [act for act in obs.legal_actions() if encode_action(act) == action_id]
    if not candidates:
        raise ValueError(f"动作 ID {action_id} ({format_action_id(action_id)}) 在当前局面不合法")

    if len(candidates) == 1:
        return candidates[0]

    # 普通切牌优先匹配刚摸到的牌（真实摸切）
    if 0 <= action_id < 34 and obs.drawn_tile is not None:
        for act in candidates:
            if act.tile == obs.drawn_tile:
                return act

    # 其余等价多对一动作按 (tile, consume_tiles) 字典序确定性选取
    return min(
        candidates,
        key=lambda a: (
            -1 if a.tile is None else int(a.tile),
            tuple(sorted(int(t) for t in a.consume_tiles)),
        ),
    )


def action_id_to_category(action_id: int) -> str:
    """将动作 ID 归入 6 大监控类别之一。"""
    if 0 <= action_id <= 36:
        return "discard"
    if action_id == _ACTION_ID_RIICHI:
        return "riichi"
    if 38 <= action_id <= 43:
        return "chi"
    if 44 <= action_id <= 45:
        return "pon"
    if 46 <= action_id <= 80:
        return "kan"
    # 和牌/九种九牌/过统一归入响应终结类统计（不污染高频切牌准确率）
    if 81 <= action_id <= 83:
        return "pass"
    raise ValueError(f"非法动作 ID: {action_id}")


def format_action_id(action_id: int) -> str:
    """返回适合日志与复盘报告阅读的动作名称。"""
    if 0 <= action_id < 34:
        return f"DISCARD_{TILE_NAMES_34[action_id]}"
    if action_id == 34:
        return "DISCARD_5mr"
    if action_id == 35:
        return "DISCARD_5pr"
    if action_id == 36:
        return "DISCARD_5sr"
    if action_id == 37:
        return "RIICHI"
    chi_labels = {
        38: "CHI_LOW",
        39: "CHI_MID",
        40: "CHI_HIGH",
        41: "CHI_LOW_RED",
        42: "CHI_MID_RED",
        43: "CHI_HIGH_RED",
    }
    if action_id in chi_labels:
        return chi_labels[action_id]
    if action_id == 44:
        return "PON"
    if action_id == 45:
        return "PON_RED"
    if action_id == 46:
        return "DAIMINKAN"
    if 47 <= action_id <= 80:
        return f"KAN_{TILE_NAMES_34[action_id - 47]}"
    if action_id == 81:
        return "AGARI"
    if action_id == 82:
        return "KYUSHU_KYUHAI"
    if action_id == 83:
        return "PASS"
    raise ValueError(f"非法动作 ID: {action_id}")
