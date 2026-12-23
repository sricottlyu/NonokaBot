"""同牌山四座位轮换竞技场单元测试。"""

from __future__ import annotations

from pathlib import Path

from nonoka_bot.agents import RandomBaselineAgent, ShantenHeuristicAgent
from nonoka_bot.eval import run_duplicate_wall_arena


def test_duplicate_wall_arena_deterministic_and_saves_sample_log(tmp_path: Path) -> None:
    sample_log = tmp_path / "sample_game.jsonl"
    report1 = run_duplicate_wall_arena(
        candidate_factory=lambda s: ShantenHeuristicAgent(seed=s),
        opponent_factory=lambda s: RandomBaselineAgent(seed=s),
        num_seeds=2,
        mode="1v3",
        base_seed=2026,
        save_sample_log_path=sample_log,
    )
    report2 = run_duplicate_wall_arena(
        candidate_factory=lambda s: ShantenHeuristicAgent(seed=s),
        opponent_factory=lambda s: RandomBaselineAgent(seed=s),
        num_seeds=2,
        mode="1v3",
        base_seed=2026,
    )

    assert report1.num_games == 8
    assert report1.avg_rank == report2.avg_rank
    assert report1.per_seed_avg_ranks == report2.per_seed_avg_ranks
    assert 1.0 <= report1.avg_rank <= 4.0
    assert report1.rank_ci95[0] <= report1.avg_rank <= report1.rank_ci95[1]
    assert abs(sum(report1.rank_rates) - 1.0) < 1e-6
    assert 0.0 <= report1.win_rate <= 1.0
    assert 0.0 <= report1.deal_in_rate <= 1.0
    assert sample_log.exists()
    assert len(sample_log.read_text(encoding="utf-8").splitlines()) > 10
