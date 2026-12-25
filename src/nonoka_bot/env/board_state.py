"""O(1) 增量牌桌公开状态追踪器。

设计原则：
1. 仅从玩家视角可见的公开 MJAI 事件更新状态，绝不触碰对手暗牌或未来牌山。
2. 离线回放与在线推理均可通过 sync_from_events(obs.events) 或 apply_event 逐事件同步，
   确保训练特征与实战推理特征严格一致。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from riichienv import convert as cvt

_RIVER_DECAY: float = 0.85
_WIND_TO_IDX: dict[str, int] = {"E": 0, "S": 1, "W": 2, "N": 3}
_RED_MJAI_SET: frozenset[str] = frozenset({"5mr", "5pr", "5sr"})
_DORA_NEXT_MAP: dict[int, int] = {}
for _base in (0, 9, 18):
    for _i in range(9):
        _DORA_NEXT_MAP[_base + _i] = _base + ((_i + 1) % 9)
# 东南西北 -> 东；白发中 -> 白
_DORA_NEXT_MAP[27], _DORA_NEXT_MAP[28], _DORA_NEXT_MAP[29], _DORA_NEXT_MAP[30] = 28, 29, 30, 27
_DORA_NEXT_MAP[31], _DORA_NEXT_MAP[32], _DORA_NEXT_MAP[33] = 32, 33, 31


def mjai_to_tile34(pai: str) -> tuple[int, bool]:
    """将 MJAI 牌名转换为 (34 进制索引 0..33, 是否赤宝牌)。"""
    is_aka = pai in _RED_MJAI_SET
    tid = cvt.mjai_to_tid(pai)
    return int(tid) // 4, is_aka


def dora_indicator_to_dora34(indicator_tid_or_34: int, is_tid: bool = False) -> int:
    """将宝牌指示牌转换为实际宝牌的 34 进制索引。"""
    t34 = indicator_tid_or_34 // 4 if is_tid else indicator_tid_or_34
    return _DORA_NEXT_MAP[t34]


def _parse_event(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


@dataclass
class PlayerPublicState:
    """单个席位的公开信息快照（直接维护 NumPy 向量，避免编码阶段反复转换）。"""

    # 牌河记录：顺序保存 (tile34, is_aka, is_tedashi)
    river: list[tuple[int, bool, bool]] = field(default_factory=list)
    river_counts: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int32))
    river_decay: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    river_aka: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    river_tedashi: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    river_tedashi_decay: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    # 现物标记：自家弃牌以及立直宣言后全场弃过的牌均为 100% 安全牌
    genbutsu: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    riichi_declared: bool = False
    riichi_pending: bool = False
    riichi_sutehai: int | None = None
    last_tedashi: int | None = None

    # 副露与暗杠信息
    open_meld_count: int = 0
    total_meld_count: int = 0
    meld_counts: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.int32))
    meld_aka: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    chi_tiles: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    pon_tiles: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    open_kan_tiles: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))
    ankan_tiles: np.ndarray = field(default_factory=lambda: np.zeros(34, dtype=np.float32))


class IncrementalBoardState:
    """O(1) 增量更新的四人麻将公开牌桌状态。"""

    def __init__(self) -> None:
        self.bakaze: int = 0  # 0=东, 1=南, 2=西, 3=北
        self.kyoku: int = 1   # 1..4
        self.honba: int = 0
        self.kyotaku: int = 0
        self.oya: int = 0
        self.scores: list[int] = [25000, 25000, 25000, 25000]
        self.dora_indicators: list[int] = []  # 34 进制索引列表
        self.remaining_draws: int = 70
        self.players: list[PlayerPublicState] = [PlayerPublicState() for _ in range(4)]
        # 记录已被吃/碰/大明杠从牌河中鸣走的牌张计数，汇总未见余量时扣除以免重复计入
        self.called_from_river_counts: np.ndarray = np.zeros(34, dtype=np.float32)
        # 记录任一家已立直后全场打出的牌种（供 v2 防守特征使用）
        self.riichi_post_discards: np.ndarray = np.zeros(34, dtype=np.float32)

        # 当前响应目标牌信息（鸣牌/荣和/抢杠窗口有效，摸牌回合自动清空）
        self.last_offered_tile: int | None = None
        self.last_offered_aka: bool = False
        self.last_offered_actor: int | None = None

    def reset_kyoku(self, start_kyoku_event: dict[str, Any]) -> None:
        """在新的一局开始时重置所有局内公开状态。"""
        self.bakaze = _WIND_TO_IDX.get(str(start_kyoku_event.get("bakaze", "E")), 0)
        self.kyoku = int(start_kyoku_event.get("kyoku", 1))
        self.honba = int(start_kyoku_event.get("honba", 0))
        self.kyotaku = int(start_kyoku_event.get("kyotaku", 0))
        self.oya = int(start_kyoku_event.get("oya", 0))
        raw_scores = start_kyoku_event.get("scores", [25000, 25000, 25000, 25000])
        self.scores = [int(s) for s in raw_scores]
        self.dora_indicators = []
        dora_marker = start_kyoku_event.get("dora_marker")
        if dora_marker and dora_marker != "?":
            t34, _ = mjai_to_tile34(str(dora_marker))
            self.dora_indicators.append(t34)
        # 四人麻将开局配牌 52 + 14 王牌，共 70 张可摸牌（含岭上交换保持上限 70）
        self.remaining_draws = 70
        self.players = [PlayerPublicState() for _ in range(4)]
        self.called_from_river_counts = np.zeros(34, dtype=np.float32)
        self.riichi_post_discards = np.zeros(34, dtype=np.float32)
        self.last_offered_tile = None
        self.last_offered_aka = False
        self.last_offered_actor = None

    def apply_event(self, raw_event: str | dict[str, Any]) -> None:
        """增量应用单条 MJAI 公开事件。"""
        ev = _parse_event(raw_event)
        ev_type = ev.get("type")

        if ev_type == "start_kyoku":
            self.reset_kyoku(ev)
            return

        if ev_type == "tsumo":
            self.remaining_draws = max(0, self.remaining_draws - 1)
            self.last_offered_tile = None
            self.last_offered_aka = False
            self.last_offered_actor = None
            return

        if ev_type == "dahai":
            actor = int(ev["actor"])
            pai = str(ev["pai"])
            t34, is_aka = mjai_to_tile34(pai)
            is_tedashi = not bool(ev.get("tsumogiri", False))
            ps = self.players[actor]
            ps.river.append((t34, is_aka, is_tedashi))
            ps.river_counts[t34] += 1
            ps.river_decay *= _RIVER_DECAY
            ps.river_decay[t34] = 1.0
            ps.river_tedashi_decay *= _RIVER_DECAY
            if is_aka:
                ps.river_aka[t34] = 1.0
            if is_tedashi:
                ps.river_tedashi[t34] = 1.0
                ps.river_tedashi_decay[t34] = 1.0
                ps.last_tedashi = t34
            if any(p.riichi_declared for p in self.players):
                self.riichi_post_discards[t34] = 1.0
            # 弃牌对该玩家自身及所有已宣言立直的玩家均为现物
            ps.genbutsu[t34] = 1.0
            for other in self.players:
                if other.riichi_declared:
                    other.genbutsu[t34] = 1.0
            # 若刚声明立直（待确认），记录立直宣言牌
            if ps.riichi_pending:
                ps.riichi_sutehai = t34
            self.last_offered_tile = t34
            self.last_offered_aka = is_aka
            self.last_offered_actor = actor
            return

        if ev_type == "reach":
            actor = int(ev["actor"])
            self.players[actor].riichi_pending = True
            return

        if ev_type == "reach_accepted":
            actor = int(ev["actor"])
            ps = self.players[actor]
            ps.riichi_pending = False
            ps.riichi_declared = True
            self.scores[actor] -= 1000
            self.kyotaku += 1
            return

        if ev_type == "dora":
            dora_marker = ev.get("dora_marker")
            if dora_marker and dora_marker != "?":
                t34, _ = mjai_to_tile34(str(dora_marker))
                self.dora_indicators.append(t34)
            return

        if ev_type in ("chi", "pon", "daiminkan"):
            actor = int(ev["actor"])
            ps = self.players[actor]
            ps.open_meld_count += 1
            ps.total_meld_count += 1
            called_t34, _ = mjai_to_tile34(str(ev["pai"]))
            self.called_from_river_counts[called_t34] += 1.0
            all_pais = [str(ev["pai"])] + [str(p) for p in ev.get("consumed", [])]
            for pai in all_pais:
                t34, is_aka = mjai_to_tile34(pai)
                ps.meld_counts[t34] += 1
                if is_aka:
                    ps.meld_aka[t34] = 1.0
                if ev_type == "chi":
                    ps.chi_tiles[t34] = 1.0
                elif ev_type == "pon":
                    ps.pon_tiles[t34] = 1.0
                else:
                    ps.open_kan_tiles[t34] = 1.0
            self.last_offered_tile = None
            self.last_offered_aka = False
            self.last_offered_actor = None
            return

        if ev_type == "kakan":
            actor = int(ev["actor"])
            pai = str(ev["pai"])
            t34, is_aka = mjai_to_tile34(pai)
            ps = self.players[actor]
            ps.meld_counts[t34] += 1
            if is_aka:
                ps.meld_aka[t34] = 1.0
            ps.pon_tiles[t34] = 0.0
            ps.open_kan_tiles[t34] = 1.0
            # 加杠窗口可能被他家抢杠荣和，记录目标牌与开杠者
            self.last_offered_tile = t34
            self.last_offered_aka = is_aka
            self.last_offered_actor = actor
            return

        if ev_type == "ankan":
            actor = int(ev["actor"])
            ps = self.players[actor]
            ps.total_meld_count += 1
            consumed = [str(p) for p in ev.get("consumed", [])]
            if consumed and consumed[0] != "?":
                for pai in consumed:
                    t34, is_aka = mjai_to_tile34(pai)
                    ps.meld_counts[t34] += 1
                    if is_aka:
                        ps.meld_aka[t34] = 1.0
                    ps.ankan_tiles[t34] = 1.0
                t34_rob, is_aka_rob = mjai_to_tile34(consumed[0])
                self.last_offered_tile = t34_rob
                self.last_offered_aka = is_aka_rob
                self.last_offered_actor = actor
            else:
                self.last_offered_tile = None
                self.last_offered_aka = False
                self.last_offered_actor = None
            return

        if ev_type in ("hora", "ryukyoku"):
            deltas = ev.get("deltas")
            if isinstance(deltas, list) and len(deltas) == 4:
                for i in range(4):
                    self.scores[i] += int(deltas[i])
            self.last_offered_tile = None
            self.last_offered_aka = False
            self.last_offered_actor = None
            return

    def sync_from_events(self, events: Sequence[str | dict[str, Any]]) -> None:
        """从完整的可见事件列表重建当前局公开状态（保证离线/在线一致）。"""
        last_start_idx = -1
        parsed: list[dict[str, Any]] = []
        for idx, raw in enumerate(events):
            ev = _parse_event(raw)
            parsed.append(ev)
            if ev.get("type") == "start_kyoku":
                last_start_idx = idx
        if last_start_idx >= 0:
            for ev in parsed[last_start_idx:]:
                self.apply_event(ev)
        else:
            for ev in parsed:
                self.apply_event(ev)
