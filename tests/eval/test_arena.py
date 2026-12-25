"""同牌山四座位轮换竞技场单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from nonoka_bot.agents import NeuralAgent, RandomBaselineAgent, ShantenHeuristicAgent
from nonoka_bot.config import ModelConfig
from nonoka_bot.eval import run_duplicate_wall_arena
from nonoka_bot.models.riichi_resnet import RiichiResNet


def _tiny_neural_agent(seed: int = 0) -> NeuralAgent:
    cfg = ModelConfig(preset="tiny", channels=32, num_blocks=2, num_attn_layers=1, attn_heads=4)
    return NeuralAgent(RiichiResNet(cfg), device="cpu", seed=seed)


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


def test_arena_rejects_shared_agent_instance_in_2v2() -> None:
    """不同席位共享同一个有状态 NeuralAgent 时竞技场必须报错拦截。"""
    shared = _tiny_neural_agent()
    with pytest.raises(ValueError, match="共享"):
        run_duplicate_wall_arena(
            candidate_factory=lambda _s: shared,
            opponent_factory=lambda s: RandomBaselineAgent(seed=s),
            num_seeds=1,
            mode="2v2",
            base_seed=42,
        )


def test_neural_agent_clone_isolates_state_in_2v2() -> None:
    """NeuralAgent.clone() 必须共享同一模型权重但隔离各席位的增量牌桌状态。"""
    base = _tiny_neural_agent()
    c1 = base.clone(seed=1)
    c2 = base.clone(seed=2)
    assert c1.model is base.model
    assert c2.model is base.model
    assert c1._state is not c2._state
    assert c1._state is not base._state

    report = run_duplicate_wall_arena(
        candidate_factory=lambda s: base.clone(seed=s),
        opponent_factory=lambda s: base.clone(seed=s),
        num_seeds=1,
        mode="2v2",
        base_seed=42,
    )
    assert report.num_games == 2
    assert report.mode == "2v2"
    assert base._state.remaining_draws == 70
