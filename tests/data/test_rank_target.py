"""天凤终局点数与顺位真值提取器单元测试。"""

from __future__ import annotations

import random

import pytest
from riichienv import GameRule, RiichiEnv

from nonoka_bot import RANK_INDEX_BASE
from nonoka_bot.data.rank_target import (
    IncompleteGameError,
    compute_hanchan_final_ranks,
    compute_hanchan_final_scores,
    scores_to_ranks,
)


def _base_kyoku(scores: list[int], kyotaku: int = 0) -> list[dict]:
    return [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "S",
            "kyoku": 4,
            "honba": 0,
            "kyotaku": kyotaku,
            "oya": 3,
            "scores": list(scores),
            "dora_marker": "1m",
            "tehais": [["?"] * 13 for _ in range(4)],
        },
    ]


def test_terminal_draw_awards_unclaimed_kyoutaku_to_first() -> None:
    # 当前第一名 30000、第二名 29000 + 2 根未领走立直棒 -> 第一名得棒变为 32000（不会由第二名反超）
    events = _base_kyoku([29000, 30000, 21000, 20000], kyotaku=2) + [
        {"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [0, 0, 0, 0]},
        {"type": "end_game"},
    ]
    final_scores = compute_hanchan_final_scores(events)
    assert final_scores == [29000, 32000, 21000, 20000]
    assert scores_to_ranks(final_scores) == [1, 0, 2, 3]

    # 同分第一 [29000, 29000, 22000, 20000] + 2 根立直棒 -> 起家顺位靠前者（seat 0）得棒
    tie_events = _base_kyoku([29000, 29000, 22000, 20000], kyotaku=2) + [
        {"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [0, 0, 0, 0]},
        {"type": "end_game"},
    ]
    assert compute_hanchan_final_scores(tie_events) == [31000, 29000, 22000, 20000]


def test_tie_break_uses_starting_seat_order() -> None:
    assert scores_to_ranks([25000, 25000, 25000, 25000]) == [0, 1, 2, 3]
    assert scores_to_ranks([20000, 30000, 30000, 20000]) == [2, 0, 1, 3]


def test_double_ron_and_reach_accepted_updates_scores_and_kyotaku() -> None:
    events = _base_kyoku([25000, 25000, 25000, 25000], kyotaku=1) + [
        {"type": "reach_accepted", "actor": 0},
        {"type": "hora", "actor": 1, "target": 0, "deltas": [-8000, 10000, 0, 0]},
        {"type": "hora", "actor": 2, "target": 0, "deltas": [-8000, 0, 8000, 0]},
        {"type": "end_game"},
    ]
    final_scores = compute_hanchan_final_scores(events)
    assert final_scores == [8000, 35000, 33000, 25000]
    assert compute_hanchan_final_ranks(events) == [3, 0, 1, 2]


def test_truncated_game_raises_incomplete_error() -> None:
    events = _base_kyoku([25000, 25000, 25000, 25000], kyotaku=0) + [
        {"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [0, 0, 0, 0]},
    ]
    with pytest.raises(IncompleteGameError):
        compute_hanchan_final_scores(events)


def test_matches_riichienv_scores_and_ranks_on_30_games() -> None:
    for seed in range(30):
        rng = random.Random(100 + seed)
        env = RiichiEnv(
            game_mode="4p-red-half",
            rule=GameRule.default_tenhou(),
            seed=100 + seed,
            validate_actions=True,
        )
        obs_dict = env.reset()
        while not env.done():
            actions = {pid: rng.choice(obs.legal_actions()) for pid, obs in obs_dict.items()}
            obs_dict = env.step(actions)
        log = list(env.mjai_log)
        got_scores = compute_hanchan_final_scores(log)
        got_ranks = compute_hanchan_final_ranks(log)
        exp_scores = list(env.scores())
        exp_ranks = [int(r) - RANK_INDEX_BASE for r in env.ranks()]
        assert got_scores == exp_scores, f"seed={seed}: {got_scores} != {exp_scores}"
        assert got_ranks == exp_ranks, f"seed={seed}: {got_ranks} != {exp_ranks}"
