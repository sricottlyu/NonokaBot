"""用于强度锚定与冒烟测试的基线智能体（随机 + 门清向听启发式）。"""

from __future__ import annotations

import random

from riichienv import Action, ActionType, Observation, calculate_shanten

from nonoka_bot.env.action_codec import RED_FIVE_TIDS

_RED_FIVE_SET: frozenset[int] = frozenset(RED_FIVE_TIDS)


class RandomBaselineAgent:
    """可复现随机基线：在合法动作中均匀随机选择。"""

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        # 竞技场中按对局重建实例或调用 reset；保持当前随机流不重复重置以免跨局相关
        return None

    def act(self, obs: Observation) -> Action:
        legal = obs.legal_actions()
        if not legal:
            raise ValueError("当前局面没有合法动作")
        return self._rng.choice(legal)


class ShantenHeuristicAgent:
    """门清向听启发式基线：见和必和、听牌立直、非和牌副露一律过、切牌最小化向听。

    平手切牌优先级（分数越小越先切出）：
    1. 字牌/老头牌优先打出（保留中张靠张牌）
    2. 优先切普通 5，保留赤宝牌 5
    3. 稳定按 tile ID 打破平手，保证确定性可复现
    """

    def __init__(self, seed: int = 0) -> None:
        self._rng = random.Random(seed)

    def reset(self) -> None:
        return None

    @staticmethod
    def _discard_tie_break(tid: int) -> tuple[int, int, int]:
        t34 = tid // 4
        # 字牌（27..33）最先切
        if t34 >= 27:
            kind_score = 0
        else:
            rank = (t34 % 9) + 1  # 1..9
            # 边张距离中心 5 越远越先切（1/9 -> 1, 2/8 -> 2, 3/7 -> 3, 4/6 -> 4, 5 -> 5）
            dist_from_edge = min(rank, 10 - rank)
            kind_score = dist_from_edge
        # 赤宝牌给予更高的保留优先级
        is_red = 1 if tid in _RED_FIVE_SET else 0
        return (kind_score, is_red, tid)

    def act(self, obs: Observation) -> Action:
        legal = obs.legal_actions()
        if not legal:
            raise ValueError("当前局面没有合法动作")

        # 1. 能自摸或荣和立即和牌
        for act in legal:
            if act.action_type in (ActionType.TSUMO, ActionType.RON):
                return act

        # 2. 能立直直接宣告（提升实战打点与进攻效率）
        for act in legal:
            if act.action_type == ActionType.RIICHI:
                return act

        # 3. 切牌局面（含立直宣言后的第二步切牌）：按切后向听数最小化选择
        discards = [
            act for act in legal if act.action_type == ActionType.DISCARD and act.tile is not None
        ]
        if discards:
            hand = list(obs.hand)
            best_act: Action | None = None
            best_key: tuple[int, int, int, int] | None = None

            # 缓存相同 tile ID 的评估结果，避免重复计算
            seen_eval: dict[int, int] = {}
            for act in discards:
                tid = int(act.tile)  # type: ignore[arg-type]
                if tid not in seen_eval:
                    remaining = hand.copy()
                    try:
                        remaining.remove(tid)
                    except ValueError:
                        seen_eval[tid] = 99
                    else:
                        seen_eval[tid] = int(calculate_shanten(remaining))
                key = (seen_eval[tid], *self._discard_tie_break(tid))
                if best_key is None or key < best_key:
                    best_key = key
                    best_act = act
            if best_act is not None:
                return best_act

        # 4. 非和牌的响应窗口（吃/碰/大明杠/暗杠/加杠/九种）优先选择过，维持门清结构
        for act in legal:
            if act.action_type == ActionType.PASS:
                return act

        return legal[0]
