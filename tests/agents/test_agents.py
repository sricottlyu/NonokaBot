"""智能体模块单元测试：合法性、存档往返加载与基线强度验证。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from riichienv import GameRule, RiichiEnv

from nonoka_bot import RANK_INDEX_BASE
from nonoka_bot.agents import (
    NeuralAgent,
    RandomBaselineAgent,
    ShantenHeuristicAgent,
)
from nonoka_bot.config import ModelConfig
from nonoka_bot.models.riichi_resnet import RiichiResNet
from nonoka_bot.training.checkpoint import save_checkpoint_atomic


def _play_hanchan(agents: list, seed: int) -> list[int]:
    """运行一场启用严格合法性校验的四人半庄，返回 1-based 终局顺位 [1..4]。"""
    for ag in agents:
        ag.reset()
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
    return [int(r) for r in env.ranks()]


def test_neural_agent_five_hanchans_legal_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cfg = ModelConfig(preset="tiny", channels=32, num_blocks=2, num_attn_layers=1, attn_heads=4)
    model = RiichiResNet(cfg)
    ckpt_path = tmp_path / "best.pt"
    save_checkpoint_atomic(
        ckpt_path,
        {
            "model_state": model.state_dict(),
            "model_cfg": cfg.__dict__,
            "global_step": 1,
        },
    )

    loaded_agent = NeuralAgent.from_checkpoint(ckpt_path, device="cpu", temperature=0.0)
    agents = [
        loaded_agent,
        ShantenHeuristicAgent(seed=1),
        RandomBaselineAgent(seed=2),
        RandomBaselineAgent(seed=3),
    ]

    for seed in range(100, 105):
        ranks = _play_hanchan(agents, seed=seed)
        assert sorted(ranks) == [1, 2, 3, 4]

    # 验证 predict 输出的概率分布严格守恒且非法动作概率为 0
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), seed=7)
    obs0 = env.reset()[0]
    loaded_agent.reset()
    pred = loaded_agent.predict(obs0)
    assert pred.probs.shape == (84,)
    assert pred.rank_probs.shape == (4,)
    assert np.isclose(float(pred.probs.sum()), 1.0, atol=1e-5)
    assert np.isclose(float(pred.rank_probs.sum()), 1.0, atol=1e-5)
    assert np.all(pred.probs[~pred.legal_mask] == 0.0)


def test_shanten_heuristic_beats_random_in_20_games() -> None:
    shanten_ranks: list[int] = []
    for i in range(20):
        target_seat = i % 4
        agents = [RandomBaselineAgent(seed=1000 + i * 4 + s) for s in range(4)]
        agents[target_seat] = ShantenHeuristicAgent(seed=2000 + i)
        ranks = _play_hanchan(agents, seed=500 + i)
        shanten_ranks.append(ranks[target_seat])
        assert 1 <= ranks[target_seat] <= 4
        assert 0 <= ranks[target_seat] - RANK_INDEX_BASE <= 3

    avg_rank = sum(shanten_ranks) / len(shanten_ranks)
    assert avg_rank < 2.0, f"向听基线 20 局均顺应 < 2.0，实测 {avg_rank:.3f}"


def test_v1_and_v2_neural_agents_play_mixed_2v2_cleanly(tmp_path: Path) -> None:
    """验证 v1(146ch) 与 v2(174ch) 存档可自动路由编码器并同场打完 2v2 半庄。"""
    cfg_v1 = ModelConfig(
        preset="tiny_v1",
        feature_version="v1",
        in_channels=146,
        channels=32,
        num_blocks=2,
        num_attn_layers=1,
        attn_heads=4,
    )
    cfg_v2 = ModelConfig(
        preset="tiny_v2",
        feature_version="v2",
        in_channels=174,
        channels=32,
        num_blocks=2,
        num_attn_layers=1,
        attn_heads=4,
        value_dropout=0.2,
    )
    p_v1 = tmp_path / "v1.pt"
    p_v2 = tmp_path / "v2.pt"
    save_checkpoint_atomic(
        p_v1, {"model_state": RiichiResNet(cfg_v1).state_dict(), "model_cfg": cfg_v1.__dict__}
    )
    save_checkpoint_atomic(
        p_v2, {"model_state": RiichiResNet(cfg_v2).state_dict(), "model_cfg": cfg_v2.__dict__}
    )

    ag_v1 = NeuralAgent.from_checkpoint(p_v1, device="cpu", seed=1)
    ag_v2 = NeuralAgent.from_checkpoint(p_v2, device="cpu", seed=2)
    assert ag_v1._encoder.feature_version == "v1"
    assert ag_v2._encoder.feature_version == "v2"

    ranks = _play_hanchan(
        [ag_v1.clone(10), ag_v2.clone(11), ag_v1.clone(12), ag_v2.clone(13)],
        seed=777,
    )
    assert sorted(ranks) == [1, 2, 3, 4]
