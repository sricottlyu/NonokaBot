"""(146, 34) 纯空间无泄露特征编码器。

特征通道总表（严格相对座位 [自家, 下家, 对家, 上家]，零标量牌 ID 广播）：
- 0..5    (5)  own_hand             : 自家手牌 4 层计数 + 赤 5 持有标记
- 5..11   (6)  dora_and_remaining   : 宝牌指示牌 4 层 + 实际宝牌计数 + 未见余量
- 11..43  (32) rivers_defense       : 4 家 × (4 层弃牌计数 + 衰减 + 手切 + 赤 5 + 现物)
- 43..47  (4)  riichi_declared      : 4 家立直已确认广播
- 47..51  (4)  riichi_sutehai       : 4 家立直宣言牌 1-hot
- 51..55  (4)  last_tedashi         : 4 家最近一次手切牌 1-hot
- 55..103 (48) melds_and_ankans     : 4 家 × 12 副露与暗杠空间平面
- 103..104 (1) offered_tile         : 当前响应目标牌 1-hot
- 104..107 (3) offered_actor_rel    : 响应目标来源相对座位广播（下/对/上）
- 107..109 (2) offered_flags        : 目标牌是否赤 5 / 是否宝牌广播
- 109..110 (1) riichi_discard_stage : 两步立直第二步显式标志广播
- 110..111 (1) own_furiten          : 自家当前可见振听提示广播（由牌河与听牌推导）
- 111..112 (1) own_shanten          : 自家向听数归一化广播（仅一次 Rust calculate_shanten）
- 112..113 (1) legal_normal_discard : 合法普通切牌掩码 [34]
- 113..114 (1) legal_red_discard    : 合法赤 5 切牌掩码 [34]
- 114..115 (1) legal_kan            : 合法暗/加杠掩码 [34]
- 115..121 (6) action_availability  : 可立直/可吃/可碰/可大明杠/可和或九种/可过广播
- 121..146 (25) global_state        : 场风/自风/庄家/局数/本场/供托/余山/点数/分差/西入
合计 = 5+6+32+4+4+4+48+1+3+2+1+1+1+1+1+1+6+25 = 146。
"""

from __future__ import annotations

import numpy as np
from riichienv import HandEvaluator, Observation, calculate_shanten

from nonoka_bot.env.action_codec import RED_FIVE_TIDS, build_legal_mask
from nonoka_bot.env.board_state import IncrementalBoardState, dora_indicator_to_dora34

NUM_FEATURE_CHANNELS: int = 146
NUM_TILE_TYPES: int = 34

CHANNEL_SPECS: tuple[tuple[str, int, int], ...] = (
    ("own_hand", 0, 5),
    ("dora_and_remaining", 5, 11),
    ("rivers_defense", 11, 43),
    ("riichi_declared", 43, 47),
    ("riichi_sutehai", 47, 51),
    ("last_tedashi", 51, 55),
    ("melds_and_ankans", 55, 103),
    ("offered_tile", 103, 104),
    ("offered_actor_rel", 104, 107),
    ("offered_flags", 107, 109),
    ("riichi_discard_stage", 109, 110),
    ("own_furiten", 110, 111),
    ("own_shanten", 111, 112),
    ("legal_normal_discard", 112, 113),
    ("legal_red_discard", 113, 114),
    ("legal_kan", 114, 115),
    ("action_availability", 115, 121),
    ("global_state", 121, 146),
)

_RED_SET: frozenset[int] = frozenset(RED_FIVE_TIDS)
_RED_TILE34_SLOTS: tuple[int, int, int] = (4, 13, 22)  # 5m, 5p, 5s
_THRESH_4: np.ndarray = np.arange(1, 5, dtype=np.int32)[:, None]


def _clamp(val: float, lo: float, hi: float) -> float:
    """标量裁剪辅助函数（避免频繁调用 np.clip 产生 Python/NumPy 调度开销）。"""
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


class SpatialFeatureEncoder:
    """将 IncrementalBoardState + Observation 编码为 (146, 34) 张量。"""

    def encode(
        self,
        state: IncrementalBoardState,
        obs: Observation,
        *,
        is_riichi_discard_stage: bool | None = None,
        legal_mask: np.ndarray | None = None,
        dtype: np.dtype | type = np.float16,
    ) -> np.ndarray:
        """编码单个决策视角特征。

        注意：未显式传入 is_riichi_discard_stage 时自动读取
        state.players[me].riichi_pending；离线与在线均通过权威 MJAI 事件流
        逐事件调用 state.apply_event() 即可确保训练/推理 100% 逐位一致。
        """
        buf = np.zeros((NUM_FEATURE_CHANNELS, NUM_TILE_TYPES), dtype=np.float32)
        me = int(obs.player_id)
        if is_riichi_discard_stage is None:
            is_riichi_discard_stage = bool(state.players[me].riichi_pending)
        seen_counts = np.zeros(NUM_TILE_TYPES, dtype=np.float32)

        # 1. 自家手牌（0..5）
        hand_tids = list(obs.hand)
        hand_counts = np.zeros(NUM_TILE_TYPES, dtype=np.int32)
        for tid in hand_tids:
            t34 = int(tid) // 4
            hand_counts[t34] += 1
            seen_counts[t34] += 1.0
            if int(tid) in _RED_SET:
                buf[4, t34] = 1.0
        buf[0:4] = hand_counts >= _THRESH_4

        # 2. 宝牌指示牌、实际宝牌与未见余量（5..11）
        dora_ind_counts = np.zeros(NUM_TILE_TYPES, dtype=np.int32)
        dora_counts = np.zeros(NUM_TILE_TYPES, dtype=np.float32)
        for tid in obs.dora_indicators:
            ind34 = int(tid) // 4
            dora_ind_counts[ind34] += 1
            seen_counts[ind34] += 1.0
            dora_counts[dora_indicator_to_dora34(ind34)] += 1.0
        buf[5:9] = dora_ind_counts >= _THRESH_4
        buf[9] = np.clip(dora_counts * 0.25, 0.0, 1.0)

        # 3. 四家牌河与防守特征（11..43）+ 立直/读牌（43..55）+ 副露/暗杠（55..103）
        players = state.players
        for rel in range(4):
            abs_seat = (me + rel) & 3
            ps = players[abs_seat]

            # 向量化累加公开可见牌数量（避免逐格 Python 循环）
            seen_counts += ps.river_counts
            seen_counts += ps.meld_counts

            r_base = 11 + rel * 8
            buf[r_base : r_base + 4] = ps.river_counts >= _THRESH_4
            buf[r_base + 4] = ps.river_decay
            buf[r_base + 5] = ps.river_tedashi
            buf[r_base + 6] = ps.river_aka
            buf[r_base + 7] = ps.genbutsu

            # 立直状态与读牌特征（43..55）
            if ps.riichi_declared:
                buf[43 + rel] = 1.0
            if ps.riichi_sutehai is not None:
                buf[47 + rel, ps.riichi_sutehai] = 1.0
            if ps.last_tedashi is not None:
                buf[51 + rel, ps.last_tedashi] = 1.0

            # 副露与暗杠（55..103）
            m_base = 55 + rel * 12
            buf[m_base : m_base + 4] = ps.meld_counts >= _THRESH_4
            buf[m_base + 4] = ps.meld_aka
            buf[m_base + 5] = ps.chi_tiles
            buf[m_base + 6] = ps.pon_tiles
            buf[m_base + 7] = ps.open_kan_tiles
            buf[m_base + 8] = ps.ankan_tiles
            buf[m_base + 9] = ps.open_meld_count * 0.25
            buf[m_base + 10] = ps.total_meld_count * 0.25
            if ps.open_meld_count == 0:
                buf[m_base + 11] = 1.0

        # 扣除已被吃/碰/大明杠从牌河鸣走的牌，避免在牌河与副露中重复计数
        seen_counts -= state.called_from_river_counts

        # 回填未见余量平面（10）
        buf[10] = np.clip((4.0 - seen_counts) * 0.25, 0.0, 1.0)

        # 4. 决策上下文与合法动作提示（103..121）
        if legal_mask is None:
            legal_mask = build_legal_mask(obs)
        is_response_turn = bool(legal_mask[38:47].any() or legal_mask[83])

        if is_response_turn and state.last_offered_tile is not None:
            ot = state.last_offered_tile
            buf[103, ot] = 1.0
            if state.last_offered_actor is not None:
                rel_actor = (state.last_offered_actor - me) & 3
                if rel_actor in (1, 2, 3):
                    buf[104 + (rel_actor - 1)] = 1.0
            if state.last_offered_aka:
                buf[107] = 1.0
            if dora_counts[ot] > 0:
                buf[108] = 1.0

        if is_riichi_discard_stage:
            buf[109] = 1.0

        # 自家现物振听提示（门清/听牌且听牌在自家牌河中）
        if len(hand_tids) in (1, 4, 7, 10, 13):
            he = HandEvaluator(hand_tids, [])
            if he.is_tenpai():
                waits = he.get_waits()
                my_river = players[me].river_counts
                if any(my_river[w] > 0 for w in waits):
                    buf[110] = 1.0

        # 自家向听数（单次快速 Rust 调用，不执行 14 次试切循环）
        if hand_tids:
            shanten = calculate_shanten(hand_tids)
            buf[111] = _clamp(max(shanten, 0) / 8.0, 0.0, 1.0)

        # 合法动作空间提示（112..121）
        buf[112] = legal_mask[0:34]
        for offset, t34 in enumerate(_RED_TILE34_SLOTS):
            if legal_mask[34 + offset]:
                buf[113, t34] = 1.0
        buf[114] = legal_mask[47:81]

        buf[115] = 1.0 if legal_mask[37] else 0.0
        buf[116] = 1.0 if legal_mask[38:44].any() else 0.0
        buf[117] = 1.0 if legal_mask[44:46].any() else 0.0
        buf[118] = 1.0 if legal_mask[46] else 0.0
        buf[119] = 1.0 if (legal_mask[81] or legal_mask[82]) else 0.0
        buf[120] = 1.0 if legal_mask[83] else 0.0

        # 5. 全局对局状态广播（121..146）
        bakaze_idx = state.bakaze if 0 <= state.bakaze <= 3 else (0 if state.bakaze < 0 else 3)
        buf[121 + bakaze_idx] = 1.0

        seat_wind = (me - state.oya) & 3
        buf[125 + seat_wind] = 1.0

        oya_rel = (state.oya - me) & 3
        buf[129 + oya_rel] = 1.0

        buf[133] = _clamp((state.kyoku - 1) / 3.0, 0.0, 1.0)
        buf[134] = _clamp(state.honba / 8.0, 0.0, 1.0)
        buf[135] = _clamp(state.kyotaku / 8.0, 0.0, 1.0)
        buf[136] = _clamp(state.remaining_draws / 70.0, 0.0, 1.0)

        scores = state.scores
        rel_scores = [scores[(me + r) & 3] for r in range(4)]
        for r, sc in enumerate(rel_scores):
            buf[137 + r] = _clamp((sc - 25000.0) / 25000.0, -2.0, 3.0)

        max_s = max(rel_scores)
        min_s = min(rel_scores)
        sorted_desc = sorted(rel_scores, reverse=True)
        own_s = rel_scores[0]
        second_s = sorted_desc[1]
        buf[141] = _clamp((own_s - max_s) / 25000.0, -3.0, 3.0)
        buf[142] = _clamp((own_s - min_s) / 25000.0, -3.0, 3.0)
        buf[143] = _clamp((own_s - second_s) / 25000.0, -3.0, 3.0)
        buf[144] = _clamp((own_s - 25000.0) / 25000.0, -2.0, 3.0)
        buf[145] = 1.0 if state.bakaze >= 2 else 0.0

        return buf.astype(dtype, copy=False)
