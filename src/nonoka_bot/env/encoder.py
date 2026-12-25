"""纯空间无泄露特征编码器（支持 v1 146 通道与 v2 174 通道双版本兼容）。

v1 通道总表（146 通道，严格相对座位 [自家, 下家, 对家, 上家]）：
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
- 110..111 (1) own_furiten          : 自家当前可见振听提示广播
- 111..112 (1) own_shanten          : 自家向听数归一化广播
- 112..113 (1) legal_normal_discard : 合法普通切牌掩码 [34]
- 113..114 (1) legal_red_discard    : 合法赤 5 切牌掩码 [34]
- 114..115 (1) legal_kan            : 合法暗/加杠掩码 [34]
- 115..121 (6) action_availability  : 可立直/可吃/可碰/可大明杠/可和或九种/可过广播
- 121..146 (25) global_state        : 场风/自风/庄家/局数/本场/供托/余山/点数/分差/西入

v2 扩展通道（146..174，共 +28 通道，合计 174 通道）：
- 146..152 (6) v2_hand_efficiency      : 向听保持/退向听/听牌切/进张余量/听牌等待/切后振听
- 152..154 (2) v2_drawn_tile           : 刚摸进的牌 1-hot + 是否赤 5 广播
- 154..160 (6) v2_opp_defense          : 三家筋牌安全度（半筋0.5/双筋1.0）+ 纯手切衰减
- 160..164 (4) v2_kabe_and_riichi_river: 壁牌 no/one chance、壁牌外侧保护、立直后全场弃牌
- 164..166 (2) v2_own_value_context    : 自家役牌掩码（连风1.0/单役0.5）+ 总宝牌数（含赤）
- 166..170 (4) v2_own_rank_onehot      : 自家当前瞬时顺位 1-hot
- 170..174 (4) v2_rank_score_diffs     : 与第 1 / 上一位 / 下一位 / 第 4 名的归一化分差
并在 v2 下修正 43..46（立直宣言响应瞬间即标威胁）与 110（传入真实副露 + 3k+2 振听判断）。
"""

from __future__ import annotations

import numpy as np
from riichienv import HandEvaluator, Observation, calculate_shanten

from nonoka_bot.env.action_codec import RED_FIVE_TIDS, build_legal_mask
from nonoka_bot.env.board_state import IncrementalBoardState, dora_indicator_to_dora34

NUM_FEATURE_CHANNELS_V1: int = 146
NUM_FEATURE_CHANNELS_V2: int = 174
NUM_FEATURE_CHANNELS: int = NUM_FEATURE_CHANNELS_V1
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

CHANNEL_SPECS_V2: tuple[tuple[str, int, int], ...] = CHANNEL_SPECS + (
    ("v2_hand_efficiency", 146, 152),
    ("v2_drawn_tile", 152, 154),
    ("v2_opp_defense", 154, 160),
    ("v2_kabe_and_riichi_river", 160, 164),
    ("v2_own_value_context", 164, 166),
    ("v2_own_rank_onehot", 166, 170),
    ("v2_rank_score_diffs", 170, 174),
)

_VERSION_TO_CHANNELS: dict[str, int] = {
    "v1": NUM_FEATURE_CHANNELS_V1,
    "v2": NUM_FEATURE_CHANNELS_V2,
}

_RED_SET: frozenset[int] = frozenset(RED_FIVE_TIDS)
_RED_TILE34_SLOTS: tuple[int, int, int] = (4, 13, 22)  # 5m, 5p, 5s
_THRESH_4: np.ndarray = np.arange(1, 5, dtype=np.int32)[:, None]
_YAOCHUU_34: frozenset[int] = frozenset(
    {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}
)


def feature_channels_for_version(feature_version: str) -> int:
    """根据特征版本号返回对应输入通道数。"""
    if feature_version not in _VERSION_TO_CHANNELS:
        raise ValueError(
            f"不支持的特征版本: {feature_version}（仅支持 {tuple(_VERSION_TO_CHANNELS)}）"
        )
    return _VERSION_TO_CHANNELS[feature_version]


def _clamp(val: float, lo: float, hi: float) -> float:
    """标量裁剪辅助函数（避免频繁调用 np.clip 产生 Python/NumPy 调度开销）。"""
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _compute_suji_safety(genbutsu: np.ndarray) -> np.ndarray:
    """由某家现物向量推导筋牌安全度（单筋/两筋外侧为 1.0，中张半筋为 0.5、双筋为 1.0）。"""
    out = np.zeros(NUM_TILE_TYPES, dtype=np.float32)
    for b in (0, 9, 18):
        if genbutsu[b + 3] > 0:
            out[b + 0] = 1.0
            out[b + 6] = 1.0
        if genbutsu[b + 4] > 0:
            out[b + 1] = 1.0
            out[b + 7] = 1.0
        if genbutsu[b + 5] > 0:
            out[b + 2] = 1.0
            out[b + 8] = 1.0
        out[b + 3] = 0.5 * (1.0 if genbutsu[b + 0] > 0 else 0.0) + 0.5 * (
            1.0 if genbutsu[b + 6] > 0 else 0.0
        )
        out[b + 4] = 0.5 * (1.0 if genbutsu[b + 1] > 0 else 0.0) + 0.5 * (
            1.0 if genbutsu[b + 7] > 0 else 0.0
        )
        out[b + 5] = 0.5 * (1.0 if genbutsu[b + 2] > 0 else 0.0) + 0.5 * (
            1.0 if genbutsu[b + 8] > 0 else 0.0
        )
    return out


class SpatialFeatureEncoder:
    """将 IncrementalBoardState + Observation 编码为 (C, 34) 张量（v1=146, v2=174）。"""

    def __init__(self, feature_version: str = "v1") -> None:
        self.num_channels = feature_channels_for_version(feature_version)
        self.feature_version = str(feature_version)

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

        注意：v1 保持与历史权重完全逐位一致；v2 在 146 基础上追加 28 个显式牌效/攻防通道。
        """
        is_v2 = self.feature_version == "v2"
        buf = np.zeros((self.num_channels, NUM_TILE_TYPES), dtype=np.float32)
        me = int(obs.player_id)
        if is_riichi_discard_stage is None:
            is_riichi_discard_stage = bool(state.players[me].riichi_pending)
        seen_counts = np.zeros(NUM_TILE_TYPES, dtype=np.float32)

        # 1. 自家手牌（0..5）
        hand_tids = [int(t) for t in obs.hand]
        hand_counts = np.zeros(NUM_TILE_TYPES, dtype=np.int32)
        for tid in hand_tids:
            t34 = tid // 4
            hand_counts[t34] += 1
            seen_counts[t34] += 1.0
            if tid in _RED_SET:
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

            seen_counts += ps.river_counts
            seen_counts += ps.meld_counts

            r_base = 11 + rel * 8
            buf[r_base : r_base + 4] = ps.river_counts >= _THRESH_4
            buf[r_base + 4] = ps.river_decay
            buf[r_base + 5] = ps.river_tedashi
            buf[r_base + 6] = ps.river_aka
            buf[r_base + 7] = ps.genbutsu

            # v2 在他家立直宣言牌刚打出的响应瞬间即标记立直威胁
            if ps.riichi_declared or (
                is_v2 and ps.riichi_pending and ps.riichi_sutehai is not None
            ):
                buf[43 + rel] = 1.0
            if ps.riichi_sutehai is not None:
                buf[47 + rel, ps.riichi_sutehai] = 1.0
            if ps.last_tedashi is not None:
                buf[51 + rel, ps.last_tedashi] = 1.0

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

        my_melds: list = []
        if is_v2 and hasattr(obs, "melds") and len(obs.melds) > me:
            my_melds = list(obs.melds[me])

        # v1 保持原有 [] 行为不变以兼容老权重；v2 传入真实副露并覆盖 3k+2 听牌切
        if len(hand_tids) in (1, 4, 7, 10, 13):
            he = HandEvaluator(hand_tids, my_melds if is_v2 else [])
            if he.is_tenpai():
                waits = he.get_waits()
                my_river = players[me].river_counts
                if any(my_river[w] > 0 for w in waits):
                    buf[110] = 1.0
                if is_v2:
                    for w in waits:
                        buf[150, w] = 1.0

        # 自家向听数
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

        if is_v2:
            self._fill_v2_features(
                buf=buf,
                state=state,
                obs=obs,
                me=me,
                hand_tids=hand_tids,
                hand_counts=hand_counts,
                my_melds=my_melds,
                seen_counts=seen_counts,
                dora_counts=dora_counts,
                legal_mask=legal_mask,
                bakaze_idx=bakaze_idx,
                seat_wind=seat_wind,
                scores=scores,
                own_s=own_s,
            )

        return buf.astype(dtype, copy=False)

    def _fill_v2_features(
        self,
        *,
        buf: np.ndarray,
        state: IncrementalBoardState,
        obs: Observation,
        me: int,
        hand_tids: list[int],
        hand_counts: np.ndarray,
        my_melds: list,
        seen_counts: np.ndarray,
        dora_counts: np.ndarray,
        legal_mask: np.ndarray,
        bakaze_idx: int,
        seat_wind: int,
        scores: list[int],
        own_s: int,
    ) -> None:
        """填充 v2 新增的 28 个显式牌效、摸牌、防守与顺位分差通道（146..174）。"""
        players = state.players
        unseen_int = np.clip(4 - np.rint(seen_counts).astype(np.int32), 0, 4)

        # 6. 手牌试切牌效核心（146..152），仅在 3k+2 切牌回合执行试切
        if len(hand_tids) % 3 == 2:
            legal_t34: list[int] = list(np.flatnonzero(legal_mask[0:34]).tolist())
            for offset, t34 in enumerate(_RED_TILE34_SLOTS):
                if legal_mask[34 + offset] and t34 not in legal_t34:
                    legal_t34.append(t34)

            t34_to_tid: dict[int, int] = {}
            for tid in hand_tids:
                t34 = tid // 4
                if t34 not in t34_to_tid:
                    t34_to_tid[t34] = tid

            sh_map: dict[int, tuple[int, list[int]]] = {}
            s_min = 99
            for t34 in legal_t34:
                tid = t34_to_tid.get(t34)
                if tid is None:
                    continue
                rem = list(hand_tids)
                rem.remove(tid)
                sh = calculate_shanten(rem)
                sh_map[t34] = (sh, rem)
                if sh < s_min:
                    s_min = sh

            for t34, (sh, _rem) in sh_map.items():
                if sh == s_min:
                    buf[146, t34] = 1.0  # shanten_keep
                elif sh > s_min:
                    buf[147, t34] = 1.0  # shanten_back

            my_river = players[me].river_counts
            if s_min == 0:
                tenpai_cuts = 0
                furiten_cuts = 0
                for t34, (sh, rem) in sh_map.items():
                    if sh != 0:
                        continue
                    tenpai_cuts += 1
                    buf[148, t34] = 1.0  # tenpai_cut
                    waits = HandEvaluator(rem, my_melds).get_waits()
                    uke = 0
                    is_fur = False
                    for w in waits:
                        uke += int(unseen_int[w])
                        buf[150, w] = 1.0  # waits_map
                        if my_river[w] > 0 or w == t34:
                            is_fur = True
                    buf[149, t34] = _clamp(uke / 32.0, 0.0, 1.0)
                    if is_fur:
                        buf[151, t34] = 1.0  # furiten_after_cut
                        furiten_cuts += 1
                if tenpai_cuts > 0 and furiten_cuts == tenpai_cuts:
                    buf[110] = 1.0
            elif 1 <= s_min <= 3:
                for t34, (sh, rem) in sh_map.items():
                    if sh != s_min:
                        continue
                    cands: set[int] = set()
                    yaochuu_cnt = 0
                    for rt in rem:
                        r34 = rt // 4
                        if r34 in _YAOCHUU_34:
                            yaochuu_cnt += 1
                        if r34 < 27:
                            suit_base = (r34 // 9) * 9
                            idx = r34 % 9
                            lo = 0 if idx < 2 else idx - 2
                            hi = 8 if idx > 6 else idx + 2
                            for k in range(lo, hi + 1):
                                cands.add(suit_base + k)
                        else:
                            cands.add(r34)
                    if len(hand_tids) == 14 and yaochuu_cnt >= 9:
                        cands.update(_YAOCHUU_34)

                    uke = 0
                    for c34 in cands:
                        # 严防手牌已持 4 张同牌时试摸第 5 张触发 Rust calculate_shanten 越界 panic
                        rem_c = int(hand_counts[c34]) - (1 if c34 == t34 else 0)
                        if rem_c < 4 and unseen_int[c34] > 0:
                            if calculate_shanten(rem + [c34 * 4]) < s_min:
                                uke += int(unseen_int[c34])
                    buf[149, t34] = _clamp(uke / 32.0, 0.0, 1.0)

        # 7. 刚摸进的牌与赤 5 标记（152..154）
        if obs.drawn_tile is not None:
            dt = int(obs.drawn_tile)
            buf[152, dt // 4] = 1.0
            if dt in _RED_SET:
                buf[153] = 1.0

        # 8. 三家筋牌安全度与纯手切时序衰减（154..160）
        for rel in (1, 2, 3):
            idx = rel - 1
            ps_opp = players[(me + rel) & 3]
            buf[154 + idx] = _compute_suji_safety(ps_opp.genbutsu)
            buf[157 + idx] = ps_opp.river_tedashi_decay

        # 9. 壁牌（no/one chance）、壁牌外侧保护与立直后全场弃牌（160..164）
        nc = unseen_int == 0
        buf[160] = nc.astype(np.float32)
        buf[161] = (unseen_int == 1).astype(np.float32)
        for b in (0, 9, 18):
            if nc[b + 1] or nc[b + 2]:
                buf[162, b + 0] = 1.0
            if nc[b + 2]:
                buf[162, b + 1] = 1.0
            if nc[b + 3]:
                buf[162, b + 2] = 1.0
            if nc[b + 5]:
                buf[162, b + 6] = 1.0
            if nc[b + 6]:
                buf[162, b + 7] = 1.0
            if nc[b + 6] or nc[b + 7]:
                buf[162, b + 8] = 1.0
        buf[163] = state.riichi_post_discards

        # 10. 自家役牌掩码与总宝牌数（含赤）（164..166）
        buf[164, 27 + bakaze_idx] += 0.5
        buf[164, 27 + seat_wind] += 0.5
        buf[164, 31:34] = 0.5
        own_aka = sum(1.0 for tid in hand_tids if tid in _RED_SET) + float(
            players[me].meld_aka.sum()
        )
        own_dora = float(np.dot(dora_counts, hand_counts + players[me].meld_counts)) + own_aka
        buf[165] = _clamp(own_dora / 8.0, 0.0, 1.0)

        # 11. 自家当前瞬时顺位 1-hot（166..170）与顺位分差（170..174）
        standings = sorted(range(4), key=lambda s: (-scores[s], s))
        my_rank_idx = standings.index(me)
        buf[166 + my_rank_idx] = 1.0

        ordered_s = [scores[s] for s in standings]
        s_above = ordered_s[my_rank_idx - 1] if my_rank_idx > 0 else own_s
        s_below = ordered_s[my_rank_idx + 1] if my_rank_idx < 3 else own_s
        buf[170] = _clamp((own_s - ordered_s[0]) / 25000.0, -3.0, 3.0)
        buf[171] = _clamp((own_s - s_above) / 25000.0, -3.0, 3.0)
        buf[172] = _clamp((own_s - s_below) / 25000.0, -3.0, 3.0)
        buf[173] = _clamp((own_s - ordered_s[3]) / 25000.0, -3.0, 3.0)
