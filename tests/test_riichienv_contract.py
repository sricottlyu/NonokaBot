"""riichienv 上游契约探针测试。

用于在编写编码器、数据管线和评测框架之前，
实测当前安装的 riichienv 版本、规则行为和关键 API 返回结构。
"""

from __future__ import annotations

import json
import random
from importlib.metadata import version
from pathlib import Path

from riichienv import ActionType, GameRule, MjaiReplay, RiichiEnv


def _play_random_hanchan(seed: int) -> tuple[RiichiEnv, bool]:
    """用固定随机种子打完一局四人半庄，返回环境及是否出现过两步立直。"""
    rng = random.Random(seed)
    env = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=seed,
        validate_actions=True,
    )
    obs_dict = env.reset()
    saw_two_step_riichi = False
    pending_riichi_seat: int | None = None

    while not env.done():
        actions = {}
        for pid, obs in obs_dict.items():
            legal = obs.legal_actions()
            assert legal, f"seat {pid} 收到空合法动作列表"
            if pending_riichi_seat == pid:
                # 两步立直的第二步必须只允许弃牌
                assert all(a.action_type == ActionType.DISCARD for a in legal)
                saw_two_step_riichi = True
                pending_riichi_seat = None

            riichi_acts = [a for a in legal if a.action_type == ActionType.RIICHI]
            if riichi_acts:
                chosen = riichi_acts[0]
                assert chosen.tile is None, "两步立直第一步 ActionType.RIICHI 的 tile 应为 None"
                pending_riichi_seat = pid
            else:
                chosen = rng.choice(legal)
            actions[pid] = chosen
        obs_dict = env.step(actions)

    return env, saw_two_step_riichi


def test_riichienv_tenhou_contract(tmp_path: Path) -> None:
    riichienv_ver = version("riichienv")
    print(f"\n[contract] installed riichienv version = {riichienv_ver}")

    # 1. 验证非行动席位的 drawn_tile 已被隔离（回归 Issue #265）
    env0 = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=1,
        validate_actions=True,
    )
    obs_dict = env0.reset()
    assert set(obs_dict.keys()) == {0}
    assert env0.get_observation(1).drawn_tile is None
    assert env0.get_observation(2).drawn_tile is None
    assert env0.get_observation(3).drawn_tile is None

    # 2. 验证两步立直、validate_actions=True 与 env.ranks() 索引/值域契约
    saw_riichi = False
    sample_env = None
    for seed in range(1, 20):
        env, has_riichi = _play_random_hanchan(seed)
        ranks = list(env.ranks())
        scores = list(env.scores())
        assert len(ranks) == 4
        assert len(scores) == 4
        assert sorted(ranks) == [0, 1, 2, 3] or sorted(ranks) == [1, 2, 3, 4]
        if seed == 1:
            print(f"[contract] env.scores()={scores}, env.ranks()={ranks}")
        if has_riichi and sample_env is None:
            saw_riichi = True
            sample_env = env
            break

    assert saw_riichi and sample_env is not None, "前 20 局未触发两步立直，无法确认契约"

    # 3. 验证 MjaiReplay.from_jsonl + Kyoku.steps(seat=None, skip_single_action=False) 返回 3 元组
    log_path = tmp_path / "sample_hanchan.jsonl"
    lines = [json.dumps(ev, ensure_ascii=False) for ev in sample_env.mjai_log]
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    replay = MjaiReplay.from_jsonl(str(log_path), rule="tenhou")
    kyokus = list(replay.take_kyokus())
    assert len(kyokus) >= 1

    step_iter = kyokus[0].steps(
        seat=None,
        rule=GameRule.default_tenhou(),
        skip_single_action=False,
    )
    first_step = next(iter(step_iter))
    assert isinstance(first_step, tuple) and len(first_step) == 3
    pid, obs, action = first_step
    assert pid in {0, 1, 2, 3}
    assert hasattr(obs, "legal_actions")
    assert hasattr(action, "action_type")
    from nonoka_bot import RANK_INDEX_BASE

    assert sorted(sample_env.ranks()) == [RANK_INDEX_BASE + i for i in range(4)]
    print(f"[contract] kyoku.steps(seat=None) yields (pid={pid}, obs, action={action.action_type})")
    print(f"[contract] sample ranks sorted={sorted(sample_env.ranks())} (base={RANK_INDEX_BASE})")
