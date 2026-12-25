"""同牌山四座位轮换竞技场（Duplicate-Wall Arena）。

核心设计：
同一种子下锁定同一组牌山，让候选智能体与对手轮换座位（1v3 四次轮换或 2v2 对坐轮换），
先在种子内部计算候选平均顺位，再跨种子计算配对 95% 置信区间，最大限度抵消起手运与座次偏差。
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from riichienv import GameRule, RiichiEnv

from nonoka_bot.agents.base import BaseAgent

AgentFactory = Callable[[int], BaseAgent]


@dataclass(frozen=True)
class ArenaReport:
    """同牌山轮换评测汇总报告（顺位均为 1-based: 1..4）。"""

    num_seeds: int
    num_games: int
    mode: str
    avg_rank: float
    rank_ci95: tuple[float, float]
    rank_rates: tuple[float, float, float, float]
    win_rate: float
    deal_in_rate: float
    call_rate: float
    riichi_rate: float
    per_seed_avg_ranks: list[float]
    sample_log_path: str | None = None


def _parse_log_event(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


def _accumulate_game_stats(
    mjai_log: list[str | dict[str, Any]],
    candidate_seats: set[int],
) -> tuple[int, int, int, int, int]:
    """从单局 MJAI 日志统计候选方参与的 (局数, 和牌数, 放铳数, 副露局数, 立直局数)。"""
    kyoku_count = 0
    win_count = 0
    deal_in_count = 0
    call_kyoku_count = 0
    riichi_kyoku_count = 0

    called_this_kyoku: set[int] = set()
    riichi_this_kyoku: set[int] = set()
    in_kyoku = False

    def _flush_kyoku() -> None:
        nonlocal call_kyoku_count, riichi_kyoku_count
        if not in_kyoku:
            return
        call_kyoku_count += len(called_this_kyoku & candidate_seats)
        riichi_kyoku_count += len(riichi_this_kyoku & candidate_seats)

    for raw in mjai_log:
        ev = _parse_log_event(raw)
        et = ev.get("type")
        if et == "start_kyoku":
            _flush_kyoku()
            in_kyoku = True
            kyoku_count += len(candidate_seats)
            called_this_kyoku.clear()
            riichi_this_kyoku.clear()
        elif et in ("chi", "pon", "daiminkan"):
            called_this_kyoku.add(int(ev["actor"]))
        elif et == "reach_accepted":
            riichi_this_kyoku.add(int(ev["actor"]))
        elif et == "hora":
            actor = int(ev["actor"])
            target = int(ev.get("target", actor))
            if actor in candidate_seats:
                win_count += 1
            if target != actor and target in candidate_seats:
                deal_in_count += 1

    _flush_kyoku()
    return kyoku_count, win_count, deal_in_count, call_kyoku_count, riichi_kyoku_count


def run_duplicate_wall_arena(
    candidate_factory: AgentFactory,
    opponent_factory: AgentFactory,
    num_seeds: int = 100,
    mode: str = "1v3",
    base_seed: int = 2026,
    save_sample_log_path: Path | str | None = None,
) -> ArenaReport:
    """运行同牌山轮换评测并返回包含配对 95% 置信区间的汇总报告。"""
    if mode == "1v3":
        rotations: list[tuple[int, ...]] = [(0,), (1,), (2,), (3,)]
    elif mode == "2v2":
        rotations = [(0, 2), (1, 3)]
    else:
        raise ValueError(f"不支持的竞技场模式: {mode}（仅支持 '1v3' 或 '2v2'）")

    if num_seeds <= 0:
        raise ValueError("num_seeds 必须为正整数")

    all_candidate_ranks: list[int] = []
    per_seed_avg_ranks: list[float] = []
    total_kyoku_seats = 0
    total_wins = 0
    total_deal_ins = 0
    total_call_kyokus = 0
    total_riichi_kyokus = 0
    total_games = 0
    saved_log_str: str | None = None

    for seed_offset in range(num_seeds):
        seed = base_seed + seed_offset
        seed_ranks: list[int] = []

        for rot_idx, cand_tuple in enumerate(rotations):
            cand_seats = set(cand_tuple)
            agents: list[BaseAgent] = []
            for seat in range(4):
                agent_seed = seed * 16 + rot_idx * 4 + seat
                if seat in cand_seats:
                    agents.append(candidate_factory(agent_seed))
                else:
                    agents.append(opponent_factory(agent_seed))
                agents[-1].reset()

            if len({id(a) for a in agents}) != 4:
                raise ValueError(
                    "竞技场中不同席位禁止共享同一个有状态 Agent 实例"
                    "（会导致牌桌状态重复推进污染），"
                    "请让 factory 为每个席位返回独立实例（例如共享权重的 NeuralAgent.clone(seed)）"
                )

            env = RiichiEnv(
                game_mode="4p-red-half",
                rule=GameRule.default_tenhou(),
                seed=seed,
                validate_actions=True,
            )
            obs_dict = env.reset()
            while not env.done():
                actions = {pid: agents[pid].act(obs) for pid, obs in obs_dict.items()}
                obs_dict = env.step(actions)

            ranks = [int(r) for r in env.ranks()]
            for s in cand_tuple:
                r = ranks[s]
                seed_ranks.append(r)
                all_candidate_ranks.append(r)

            k_cnt, w_cnt, d_cnt, c_cnt, ri_cnt = _accumulate_game_stats(
                list(env.mjai_log), cand_seats
            )
            total_kyoku_seats += k_cnt
            total_wins += w_cnt
            total_deal_ins += d_cnt
            total_call_kyokus += c_cnt
            total_riichi_kyokus += ri_cnt
            total_games += 1

            # 保存首局样本日志供 GameViewer 可视化或复盘抽查
            if save_sample_log_path is not None and saved_log_str is None:
                out_path = Path(save_sample_log_path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                lines: list[str] = []
                for raw_ev in env.mjai_log:
                    if isinstance(raw_ev, str):
                        lines.append(raw_ev.strip())
                    else:
                        lines.append(json.dumps(raw_ev, ensure_ascii=False, separators=(",", ":")))
                out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                saved_log_str = str(out_path)

        per_seed_avg_ranks.append(float(sum(seed_ranks) / len(seed_ranks)))

    avg_rank = float(np.mean(per_seed_avg_ranks))
    if len(per_seed_avg_ranks) >= 2:
        std_err = float(np.std(per_seed_avg_ranks, ddof=1)) / math.sqrt(len(per_seed_avg_ranks))
        margin = 1.96 * std_err
    else:
        margin = 0.0

    total_r = max(len(all_candidate_ranks), 1)
    rank_rates = tuple(
        float(sum(1 for r in all_candidate_ranks if r == rank_val) / total_r)
        for rank_val in (1, 2, 3, 4)
    )
    denom_k = max(total_kyoku_seats, 1)

    return ArenaReport(
        num_seeds=num_seeds,
        num_games=total_games,
        mode=mode,
        avg_rank=avg_rank,
        rank_ci95=(avg_rank - margin, avg_rank + margin),
        rank_rates=rank_rates,  # type: ignore[arg-type]
        win_rate=float(total_wins / denom_k),
        deal_in_rate=float(total_deal_ins / denom_k),
        call_rate=float(total_call_kyokus / denom_k),
        riichi_rate=float(total_riichi_kyokus / denom_k),
        per_seed_avg_ranks=per_seed_avg_ranks,
        sample_log_path=saved_log_str,
    )
