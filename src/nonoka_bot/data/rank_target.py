"""天凤标准终局点数与顺位真值提取器。

直接从原始 MJAI 事件流结算最终点数，绕开 MjaiReplay 缺少 game_end_scores
以及流局未把供托立直棒算给当前一位的缺陷。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class IncompleteGameError(ValueError):
    """牌谱缺少 start_game / end_game 或终局事件不完整时抛出。"""


def scores_to_ranks(final_scores: Sequence[int]) -> list[int]:
    """将四家终局点数转换为 0..3 的顺位列表（0=一位, 3=四位）。

    同分时严格按天凤规则使用起家座位优先：seat 0 > 1 > 2 > 3。
    """
    if len(final_scores) != 4:
        raise ValueError(f"四麻终局点数长度必须为 4，实际收到: {len(final_scores)}")
    order = sorted(range(4), key=lambda seat: (-int(final_scores[seat]), seat))
    ranks = [0, 0, 0, 0]
    for rank, seat in enumerate(order):
        ranks[seat] = rank
    return ranks


def compute_hanchan_final_scores(events: Sequence[dict[str, Any]]) -> list[int]:
    """从完整的半庄 MJAI 事件流精确计算四家终局点数。

    结算规则（对齐天凤与 RiichiEnv）：
    - 校验存在 start_game 与 end_game，且至少完成一局（有 start_kyoku 与终局事件）。
    - 从最后一局的 start_kyoku.scores 与 kyotaku 起算。
    - 每条 reach_accepted 扣除声明者 1000 点并增加 1 根供托棒。
    - 每条 hora / ryukyoku 累加 deltas（hora 后供托已由赢家收走，置 0）。
    - 若半庄结束时桌上仍有未归属供托棒（终局流局），按天凤规则全额加给当前最高分
      （同分起家优先）的玩家。
    """
    if not events:
        raise IncompleteGameError("事件流为空")

    has_start_game = False
    has_end_game = False
    scores: list[int] | None = None
    kyotaku = 0
    saw_round_end = False

    for ev in events:
        ev_type = ev.get("type")
        if ev_type == "start_game":
            has_start_game = True
        elif ev_type == "end_game":
            has_end_game = True
        elif ev_type == "start_kyoku":
            raw_scores = ev.get("scores")
            if not isinstance(raw_scores, list) or len(raw_scores) != 4:
                raise IncompleteGameError("start_kyoku 缺少合法的 4 人 scores")
            scores = [int(s) for s in raw_scores]
            kyotaku = int(ev.get("kyotaku", 0))
            saw_round_end = False
        elif ev_type == "reach_accepted" and scores is not None:
            actor = int(ev["actor"])
            scores[actor] -= 1000
            kyotaku += 1
        elif ev_type == "hora" and scores is not None:
            deltas = ev.get("deltas")
            if isinstance(deltas, list) and len(deltas) == 4:
                for i in range(4):
                    scores[i] += int(deltas[i])
            kyotaku = 0
            saw_round_end = True
        elif ev_type == "ryukyoku" and scores is not None:
            deltas = ev.get("deltas")
            if isinstance(deltas, list) and len(deltas) == 4:
                for i in range(4):
                    scores[i] += int(deltas[i])
            saw_round_end = True

    if not has_start_game or not has_end_game:
        raise IncompleteGameError("牌谱缺少 start_game 或 end_game 事件")
    if scores is None or not saw_round_end:
        raise IncompleteGameError("牌谱缺少完整的最终局结算事件")

    # 终局若仍有未归属供托立直棒，全部划归当前第一名（同分起家优先）
    if kyotaku > 0:
        leader_seat = min(range(4), key=lambda seat: (-scores[seat], seat))
        scores[leader_seat] += kyotaku * 1000

    return scores


def compute_hanchan_final_ranks(events: Sequence[dict[str, Any]]) -> list[int]:
    """从完整半庄 MJAI 事件流返回四家终局顺位（0..3）。"""
    return scores_to_ranks(compute_hanchan_final_scores(events))
