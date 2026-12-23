"""84 维动作编解码器与统一决策过滤器单元测试。"""

from __future__ import annotations

import random
from types import SimpleNamespace

from riichienv import Action, ActionType, GameRule, RiichiEnv

from nonoka_bot.env.action_codec import (
    NUM_ACTIONS,
    action_id_to_category,
    build_legal_mask,
    decode_action,
    encode_action,
    format_action_id,
)
from nonoka_bot.env.decision_filter import is_decision_step


def test_red_five_and_normal_discard_ids() -> None:
    assert NUM_ACTIONS == 84
    assert encode_action(Action(type=ActionType.DISCARD, tile=0)) == 0    # 1m
    assert encode_action(Action(type=ActionType.DISCARD, tile=16)) == 34  # 5mr
    assert encode_action(Action(type=ActionType.DISCARD, tile=17)) == 4   # 5m
    assert encode_action(Action(type=ActionType.DISCARD, tile=52)) == 35  # 5pr
    assert encode_action(Action(type=ActionType.DISCARD, tile=88)) == 36  # 5sr
    assert encode_action(Action(type=ActionType.RIICHI, tile=None)) == 37
    assert encode_action(Action(type=ActionType.DAIMINKAN, tile=12)) == 46
    assert encode_action(Action(type=ActionType.TSUMO)) == 81
    assert encode_action(Action(type=ActionType.RON)) == 81
    assert encode_action(Action(type=ActionType.KYUSHU_KYUHAI)) == 82
    assert encode_action(Action(type=ActionType.PASS)) == 83


def test_chi_position_independent_of_consume_tiles_order() -> None:
    # 无赤吃 4m(12)，使用 3m(8) 与 5m(17)：嵌吃 chi_mid -> 39
    a_sorted = Action(type=ActionType.CHI, tile=12, consume_tiles=[8, 17])
    a_rev = Action(type=ActionType.CHI, tile=12, consume_tiles=[17, 8])
    assert encode_action(a_sorted) == encode_action(a_rev) == 39

    # 无赤低吃：吃 3m(8)，消耗 4m(12), 5m(17) -> 38
    assert encode_action(Action(type=ActionType.CHI, tile=8, consume_tiles=[17, 12])) == 38
    # 无赤高吃：吃 6m(20)，消耗 4m(12), 5m(17) -> 40
    assert encode_action(Action(type=ActionType.CHI, tile=20, consume_tiles=[17, 12])) == 40

    # 带赤吃：消耗 5mr(16) -> 41/42/43
    assert encode_action(Action(type=ActionType.CHI, tile=8, consume_tiles=[16, 12])) == 41
    assert encode_action(Action(type=ActionType.CHI, tile=12, consume_tiles=[16, 8])) == 42
    assert encode_action(Action(type=ActionType.CHI, tile=20, consume_tiles=[16, 12])) == 43


def test_pon_and_multi_kan_disambiguation() -> None:
    assert encode_action(Action(type=ActionType.PON, tile=17, consume_tiles=[18, 19])) == 44
    assert encode_action(Action(type=ActionType.PON, tile=17, consume_tiles=[16, 18])) == 45

    ankan_1m = Action(type=ActionType.ANKAN, tile=0, consume_tiles=[0, 1, 2, 3])
    kakan_9p = Action(type=ActionType.KAKAN, tile=68, consume_tiles=[68])
    assert encode_action(ankan_1m) == 47 + 0
    assert encode_action(kakan_9p) == 47 + (68 // 4)
    assert encode_action(ankan_1m) != encode_action(kakan_9p)


def test_decode_normal_discard_prefers_drawn_tile_for_tsumogiri() -> None:
    a0 = Action(type=ActionType.DISCARD, tile=0)
    a1 = Action(type=ActionType.DISCARD, tile=1)
    obs = SimpleNamespace(legal_actions=lambda: [a0, a1], drawn_tile=1)
    decoded = decode_action(0, obs)  # type: ignore[arg-type]
    assert decoded.tile == 1


def test_decode_call_picks_lexicographically_smallest_consume_tiles() -> None:
    c1 = Action(type=ActionType.PON, tile=0, consume_tiles=[2, 3])
    c2 = Action(type=ActionType.PON, tile=0, consume_tiles=[1, 3])
    obs = SimpleNamespace(legal_actions=lambda: [c1, c2], drawn_tile=None)
    decoded = decode_action(44, obs)  # type: ignore[arg-type]
    assert list(decoded.consume_tiles) == [1, 3]


def test_is_decision_step_uses_encoded_legal_mask_not_raw_len() -> None:
    # 唯一合法动作是两张物理编号不同但同种的 1m（tid=0 与 tid=1）
    # len(legal_actions) == 2，但编码后 legal_mask.sum() == 1 -> 不是真实决策点
    a0 = Action(type=ActionType.DISCARD, tile=0)
    a1 = Action(type=ActionType.DISCARD, tile=1)
    obs = SimpleNamespace(legal_actions=lambda: [a0, a1], drawn_tile=1)
    assert len(obs.legal_actions()) == 2
    assert int(build_legal_mask(obs).sum()) == 1  # type: ignore[arg-type]
    assert is_decision_step(obs) is False  # type: ignore[arg-type]


def test_action_category_and_format() -> None:
    assert action_id_to_category(0) == "discard"
    assert action_id_to_category(36) == "discard"
    assert action_id_to_category(37) == "riichi"
    assert action_id_to_category(39) == "chi"
    assert action_id_to_category(44) == "pon"
    assert action_id_to_category(50) == "kan"
    assert action_id_to_category(83) == "pass"
    assert "5mr" in format_action_id(34)
    assert format_action_id(37) == "RIICHI"
    assert format_action_id(83) == "PASS"


def test_multi_game_legal_action_roundtrip() -> None:
    rng = random.Random(2026)
    for seed in range(20):
        env = RiichiEnv(
            game_mode="4p-red-half",
            rule=GameRule.default_tenhou(),
            seed=seed,
            validate_actions=True,
        )
        obs_dict = env.reset()
        while not env.done():
            actions = {}
            for pid, obs in obs_dict.items():
                mask = build_legal_mask(obs)
                assert mask.shape == (NUM_ACTIONS,)
                assert mask.any(), "合法动作掩码不应全为 False"
                legal_ids = [idx for idx, flag in enumerate(mask) if flag]
                for act in obs.legal_actions():
                    aid = encode_action(act)
                    assert 0 <= aid < NUM_ACTIONS
                    assert mask[aid]
                chosen_id = rng.choice(legal_ids)
                chosen_act = decode_action(chosen_id, obs)
                actions[pid] = chosen_act
            obs_dict = env.step(actions)
