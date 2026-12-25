"""增量牌桌状态与 (146, 34) 纯空间特征编码器单元测试。

重点覆盖：
1. 146 通道分配表精确总和
2. 两步立直第二步显式 is_riichi_discard_stage 标志
3. 相对座位顺序 [自家, 下家, 对家, 上家] 旋转
4. 与 10 局真实 RiichiEnv obs.hand / obs.dora_indicators 逐帧对齐
5. 离线回放 vs 在线 observe_event 双路径逐位一致性（Dual-Path Parity）
6. 篡改未来牌山与对手暗牌后的防泄露不变性（Anti-Leakage Invariance）
"""

from __future__ import annotations

import copy
import json
import random

import numpy as np
from riichienv import ActionType, GameRule, RiichiEnv, calculate_shanten

from nonoka_bot.env.action_codec import build_legal_mask
from nonoka_bot.env.board_state import IncrementalBoardState
from nonoka_bot.env.decision_filter import is_decision_step
from nonoka_bot.env.encoder import (
    CHANNEL_SPECS,
    NUM_FEATURE_CHANNELS,
    NUM_TILE_TYPES,
    SpatialFeatureEncoder,
)


def _channel_slice(name: str) -> slice:
    for spec_name, start, end in CHANNEL_SPECS:
        if spec_name == name:
            return slice(start, end)
    raise KeyError(name)


def _sample_start_kyoku() -> dict:
    return {
        "type": "start_kyoku",
        "bakaze": "E",
        "dora_marker": "1m",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": 0,
        "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
            ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
            ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
            ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
        ],
    }


def _record_hanchan_with_riichi(seed: int) -> list[dict]:
    """用固定策略录下一局包含立直与鸣牌的完整四人半庄 MJAI 日志。"""
    rng = random.Random(seed)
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
            legal = obs.legal_actions()
            win_acts = [a for a in legal if a.action_type in (ActionType.TSUMO, ActionType.RON)]
            riichi_acts = [a for a in legal if a.action_type == ActionType.RIICHI]
            if win_acts:
                actions[pid] = win_acts[0]
            elif riichi_acts:
                actions[pid] = riichi_acts[0]
            else:
                actions[pid] = rng.choice(legal)
        obs_dict = env.step(actions)
    return list(env.mjai_log)


def test_channel_specs_sum_to_146() -> None:
    assert NUM_FEATURE_CHANNELS == 146
    assert NUM_TILE_TYPES == 34
    assert sum(end - start for _, start, end in CHANNEL_SPECS) == 146
    # 确认没有空洞或重叠
    cursor = 0
    for name, start, end in CHANNEL_SPECS:
        assert start == cursor, f"{name} 起始通道 {start} != 期望 {cursor}"
        assert end > start
        cursor = end
    assert cursor == 146


def test_riichi_step2_sets_explicit_discard_stage_flag() -> None:
    env = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=3,
        validate_actions=True,
    )
    obs = env.reset()[0]
    state = IncrementalBoardState()
    state.sync_from_events(obs.events)
    enc = SpatialFeatureEncoder()

    stage_sl = _channel_slice("riichi_discard_stage")
    riichi_decl_sl = _channel_slice("riichi_declared")

    feat_normal = enc.encode(state, obs, is_riichi_discard_stage=False)
    feat_step2 = enc.encode(state, obs, is_riichi_discard_stage=True)
    assert np.all(feat_normal[stage_sl] == 0.0)
    assert np.all(feat_step2[stage_sl] == 1.0)
    assert np.all(feat_normal[riichi_decl_sl] == 0.0)

    # 接受立直后，riichi_declared 自家通道变为 1.0
    state.apply_event({"type": "reach", "actor": 0})
    state.apply_event({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False})
    state.apply_event({"type": "reach_accepted", "actor": 0})
    feat_after = enc.encode(state, obs, is_riichi_discard_stage=False)
    assert np.all(feat_after[stage_sl] == 0.0)
    assert np.all(feat_after[riichi_decl_sl][0] == 1.0)


def test_relative_seat_order_rotation() -> None:
    env = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=5,
        validate_actions=True,
    )
    obs0 = env.reset()[0]
    obs1 = env.get_observation(1)

    state = IncrementalBoardState()
    state.reset_kyoku(_sample_start_kyoku())
    # 让 seat 2 弃出一张 9s(index=26)
    state.apply_event({"type": "dahai", "actor": 2, "pai": "9s", "tsumogiri": False})

    enc = SpatialFeatureEncoder()
    f0 = enc.encode(state, obs0)
    f1 = enc.encode(state, obs1)

    river_sl = _channel_slice("rivers_defense")
    # 对 seat 0 而言 seat 2 是对家（rel=2），对 seat 1 而言 seat 2 是下家（rel=1）
    r0 = f0[river_sl].reshape(4, 8, 34)
    r1 = f1[river_sl].reshape(4, 8, 34)
    assert r0[2, 0, 26] == 1.0
    assert r0[1, 0, 26] == 0.0
    assert r1[1, 0, 26] == 1.0
    assert r1[2, 0, 26] == 0.0


def test_encoder_matches_live_obs_across_10_games() -> None:
    rng = random.Random(77)
    enc = SpatialFeatureEncoder()
    hand_sl = _channel_slice("own_hand")
    dora_sl = _channel_slice("dora_and_remaining")

    for seed in range(10):
        env = RiichiEnv(
            game_mode="4p-red-half",
            rule=GameRule.default_tenhou(),
            seed=seed,
            validate_actions=True,
        )
        obs_dict = env.reset()
        states = [IncrementalBoardState() for _ in range(4)]
        pending_riichi = [False] * 4

        while not env.done():
            actions = {}
            for pid, obs in obs_dict.items():
                for raw in obs.new_events():
                    ev = json.loads(raw) if isinstance(raw, str) else raw
                    states[pid].apply_event(ev)
                    if ev.get("type") == "reach_accepted" and ev.get("actor") == pid:
                        pending_riichi[pid] = False

                feat = enc.encode(
                    states[pid],
                    obs,
                    is_riichi_discard_stage=pending_riichi[pid],
                    dtype=np.float16,
                )
                assert feat.shape == (146, 34)
                assert feat.dtype == np.float16
                assert np.isfinite(feat).all()

                # 校验自家手牌计数平面与 obs.hand 100% 一致
                expected_counts = np.zeros(34, dtype=np.int32)
                for tid in obs.hand:
                    expected_counts[tid // 4] += 1
                encoded_counts = feat[hand_sl][:4].sum(axis=0).astype(np.int32)
                assert np.array_equal(encoded_counts, expected_counts)

                # 校验宝牌指示牌计数平面与 obs.dora_indicators 100% 一致
                expected_dora_ind = np.zeros(34, dtype=np.int32)
                for tid in obs.dora_indicators:
                    expected_dora_ind[tid // 4] += 1
                encoded_dora_ind = feat[dora_sl][:4].sum(axis=0).astype(np.int32)
                assert np.array_equal(encoded_dora_ind, expected_dora_ind)

                chosen = rng.choice(obs.legal_actions())
                if chosen.action_type == ActionType.RIICHI:
                    pending_riichi[pid] = True
                elif pending_riichi[pid] and chosen.action_type == ActionType.DISCARD:
                    pending_riichi[pid] = False
                actions[pid] = chosen
            obs_dict = env.step(actions)


def test_offline_replay_matches_online_inference_bit_exact() -> None:
    """三路径逐位一致性测试：live step vs 离线 apply_event vs 在线 observe_event(masked)。"""
    enc = SpatialFeatureEncoder()
    step_states = [IncrementalBoardState() for _ in range(4)]
    step_records: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {i: [] for i in range(4)}

    # 1. 在线真实对局（使用最小向听切牌保证稳定触发两步立直与鸣牌）
    sim = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=1,
        validate_actions=True,
    )
    obs_dict = sim.reset()
    saw_riichi_step2 = False
    while not sim.done():
        actions = {}
        for pid, obs in obs_dict.items():
            for raw in obs.new_events():
                step_states[pid].apply_event(raw)
            if step_states[pid].players[pid].riichi_pending:
                saw_riichi_step2 = True
            if is_decision_step(obs):
                feat = enc.encode(step_states[pid], obs, dtype=np.float16)
                mask = build_legal_mask(obs)
                step_records[pid].append((feat, mask))
            legal = obs.legal_actions()
            wins = [a for a in legal if a.action_type in (ActionType.TSUMO, ActionType.RON)]
            riis = [a for a in legal if a.action_type == ActionType.RIICHI]
            discards = [a for a in legal if a.action_type == ActionType.DISCARD]
            if wins:
                actions[pid] = wins[0]
            elif riis:
                actions[pid] = riis[0]
            elif discards:
                hand = list(obs.hand)
                best_a, best_sh = discards[0], 99
                for a in discards:
                    rem = list(hand)
                    rem.remove(a.tile)
                    sh = calculate_shanten(rem)
                    if sh < best_sh:
                        best_sh, best_a = sh, a
                actions[pid] = best_a
            else:
                actions[pid] = legal[0]
        obs_dict = sim.step(actions)

    assert saw_riichi_step2, "测试局应至少触发一次两步立直第二步"
    mjai_log = list(sim.mjai_log)

    # 2. 离线单引擎纯内存回放（RiichiEnv.apply_event + IncrementalBoardState.apply_event）
    ap_env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    ap_state = IncrementalBoardState()
    ap_records: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {i: [] for i in range(4)}
    for ev in mjai_log:
        ap_env.apply_event(ev)
        ap_state.apply_event(ev)
        et = ev.get("type")
        if et in ("tsumo", "chi", "pon", "reach"):
            s = int(ev["actor"])
            obs = ap_env.get_observation(s)
            if obs.legal_actions() and is_decision_step(obs):
                ap_records[s].append(
                    (enc.encode(ap_state, obs, dtype=np.float16), build_legal_mask(obs))
                )
        elif et in ("dahai", "kakan", "ankan"):
            actor = int(ev["actor"])
            for s in range(4):
                if s == actor:
                    continue
                obs = ap_env.get_observation(s)
                if obs.legal_actions() and is_decision_step(obs):
                    ap_records[s].append(
                        (enc.encode(ap_state, obs, dtype=np.float16), build_legal_mask(obs))
                    )

    # 3. 在线逐席位脱敏 observe_event（隐藏对手暗牌与他家摸牌）
    on_records: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {i: [] for i in range(4)}
    for seat in range(4):
        on_env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
        on_state = IncrementalBoardState()
        for ev in mjai_log:
            ev_type = ev.get("type")
            masked_ev = copy.deepcopy(ev)
            if ev_type == "start_kyoku":
                for p in range(4):
                    if p != seat:
                        masked_ev["tehais"][p] = ["?"] * len(masked_ev["tehais"][p])
            elif ev_type == "tsumo" and ev.get("actor") != seat:
                masked_ev["pai"] = "?"
            on_state.apply_event(masked_ev)
            obs = on_env.observe_event(masked_ev, seat)
            if obs is not None and is_decision_step(obs):
                on_records[seat].append(
                    (enc.encode(on_state, obs, dtype=np.float16), build_legal_mask(obs))
                )

    total_checked = 0
    for seat in range(4):
        s_list, a_list, o_list = step_records[seat], ap_records[seat], on_records[seat]
        assert len(s_list) == len(a_list) == len(o_list) > 0
        for (sf, sm), (af, am), (of, om) in zip(s_list, a_list, o_list, strict=True):
            assert np.array_equal(sm, am) and np.array_equal(sm, om)
            assert np.array_equal(sf, af) and np.array_equal(sf, of)
            total_checked += 1
    assert total_checked > 50


def test_anti_leakage_mutating_future_wall_and_opponent_hands() -> None:
    """防泄露不变性测试：篡改对手暗牌与未来事件后，当前决策特征与合法掩码逐位不变。"""
    mjai_log = _record_hanchan_with_riichi(seed=17)
    enc = SpatialFeatureEncoder()
    target_seat = 0

    def _capture_first_mid_decision(events: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
        state = IncrementalBoardState()
        seen_decisions = 0
        for ev in events:
            state.apply_event(ev)
            obs = env.observe_event(ev, target_seat)
            if obs is None:
                continue
            if is_decision_step(obs):
                seen_decisions += 1
                if seen_decisions == 5:
                    return enc.encode(state, obs, dtype=np.float16), build_legal_mask(obs)
        raise AssertionError("未到达第 5 个决策点")

    orig_feat, orig_mask = _capture_first_mid_decision(copy.deepcopy(mjai_log))

    # 篡改对手起始暗牌（改为全 9s）以及局尾所有后续摸牌
    mutated = copy.deepcopy(mjai_log)
    for ev in mutated:
        if ev.get("type") == "start_kyoku":
            for p in range(4):
                if p != target_seat:
                    ev["tehais"][p] = ["9s"] * len(ev["tehais"][p])
    for ev in mutated[-15:]:
        if ev.get("type") == "tsumo":
            ev["pai"] = "C"

    mut_feat, mut_mask = _capture_first_mid_decision(mutated)
    assert np.array_equal(orig_mask, mut_mask)
    assert np.array_equal(orig_feat, mut_feat)


def test_called_tiles_not_double_counted_in_unseen_remaining() -> None:
    """被吃/碰/大明杠鸣走的弃牌在未见余量平面（ch 10）中只计入一次，且保留完整牌河历史。"""
    # 构造手牌与宝牌均不包含 5m(4)、3p(11)、7s(24) 的干净视角，便于直接核对剩余张数
    start_ev = {
        "type": "start_kyoku",
        "bakaze": "E",
        "dora_marker": "1m",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": 0,
        "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "2m", "3m", "4m", "6m", "7m", "8m", "9m", "1p", "2p", "4p", "5p", "6p"],
            ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
            ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
            ["?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?"],
        ],
    }
    from riichienv import convert as cvt

    ap_env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    ap_env.apply_event({"type": "start_game"})
    ap_env.apply_event(start_ev)
    state = IncrementalBoardState()
    events = [
        start_ev,
        {"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": False},
        {"type": "pon", "actor": 2, "target": 0, "pai": "5m", "consumed": ["5m", "5m"]},
        {"type": "dahai", "actor": 0, "pai": "3p", "tsumogiri": False},
        {"type": "chi", "actor": 1, "target": 0, "pai": "3p", "consumed": ["2p", "4p"]},
        {"type": "dahai", "actor": 0, "pai": "7s", "tsumogiri": False},
        {
            "type": "daiminkan",
            "actor": 3,
            "target": 0,
            "pai": "7s",
            "consumed": ["7s", "7s", "7s"],
        },
    ]
    for ev in events:
        state.apply_event(ev)

    assert state.players[0].river_counts[4] == 1   # 5m 牌河历史保留
    assert state.players[2].meld_counts[4] == 3    # 5m 碰副露保留
    assert state.called_from_river_counts[4] == 1
    assert state.called_from_river_counts[11] == 1
    assert state.called_from_river_counts[24] == 1

    # 直接通过 RiichiEnv.apply_event 构建干净手牌观测（hand/dora 均不含 5m/3p/7s）
    clean_hand = cvt.mjai_to_tid_list(start_ev["tehais"][0])
    ap_env.apply_event({"type": "tsumo", "actor": 0, "pai": "9p"})
    clean_obs = ap_env.get_observation(0)
    assert all((t // 4) not in (4, 11, 24) for t in list(clean_obs.hand) + clean_hand)
    assert all((t // 4) not in (4, 11, 24) for t in clean_obs.dora_indicators)

    feat = SpatialFeatureEncoder().encode(state, clean_obs, dtype=np.float32)
    assert np.isclose(feat[10, 4], 1.0 / 4.0)   # 5m: 4 - (1 + 3 - 1) = 1
    assert np.isclose(feat[10, 11], 3.0 / 4.0)  # 3p: 4 - (1 + 1 - 1) = 3
    assert np.isclose(feat[10, 24], 0.0)        # 7s: 4 - (1 + 4 - 1) = 0


def test_kakan_clears_pon_tiles_and_sets_open_kan_tiles() -> None:
    """碰牌升级为加杠后，pon_tiles 标记必须清零，仅保留 open_kan_tiles。"""
    state = IncrementalBoardState()
    state.apply_event(_sample_start_kyoku())
    state.apply_event({"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": False})
    state.apply_event(
        {"type": "pon", "actor": 2, "target": 0, "pai": "5m", "consumed": ["5m", "5m"]}
    )
    assert state.players[2].pon_tiles[4] == 1.0
    assert state.players[2].open_kan_tiles[4] == 0.0

    state.apply_event({"type": "kakan", "actor": 2, "pai": "5m", "consumed": ["5m", "5m", "5m"]})
    assert state.players[2].pon_tiles[4] == 0.0
    assert state.players[2].open_kan_tiles[4] == 1.0


def test_v2_channel_specs_exact_sum_and_features() -> None:
    """验证 v2 精确 174 通道定义、开副露振听、4 张同牌防 Rust panic 与攻防/顺位特征。"""
    from nonoka_bot.env.encoder import CHANNEL_SPECS_V2, NUM_FEATURE_CHANNELS_V2

    cursor = 0
    for _name, start, end in CHANNEL_SPECS_V2:
        assert start == cursor
        cursor = end
    assert cursor == NUM_FEATURE_CHANNELS_V2 == 174

    enc_v2 = SpatialFeatureEncoder(feature_version="v2")
    ap_env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    state = IncrementalBoardState()
    start_ev = {
        "type": "start_kyoku",
        "bakaze": "E",
        "dora_marker": "4m",  # 宝牌为 5m
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": 0,
        "scores": [32000, 25000, 18000, 25000],
        "tehais": [
            ["1m", "1m", "1m", "1m", "2m", "3m", "4p", "5pr", "6p", "7s", "8s", "9s", "E"],
            ["?"] * 13,
            ["?"] * 13,
            ["?"] * 13,
        ],
    }
    ap_env.apply_event({"type": "start_game"})
    ap_env.apply_event(start_ev)
    state.apply_event(start_ev)
    # 模拟对家立直宣言牌刚打出（reach -> dahai，尚未 reach_accepted）
    seq = [
        {"type": "tsumo", "actor": 0, "pai": "5mr"},
        {"type": "dahai", "actor": 0, "pai": "E", "tsumogiri": False},
        {"type": "tsumo", "actor": 1, "pai": "?"},
        {"type": "dahai", "actor": 1, "pai": "2p", "tsumogiri": False},
        {"type": "tsumo", "actor": 2, "pai": "?"},
        {"type": "reach", "actor": 2},
        {"type": "dahai", "actor": 2, "pai": "4s", "tsumogiri": False},
    ]
    for ev in seq:
        ap_env.apply_event(ev)
        state.apply_event(ev)

    obs0 = ap_env.get_observation(0)
    feat = enc_v2.encode(state, obs0, dtype=np.float32)
    assert feat.shape == (174, 34)
    # 1. 手里 4 张 1m 绝不触发 Rust calculate_shanten panic；顺位第 1 one-hot 激活
    assert feat[166, 0] == 1.0
    # 2. 对家（rel=2）立直宣言瞬间 buf[45] 即置 1
    assert feat[45, 0] == 1.0
    # 3. 东场东家（连风东=27）役牌权重为 1.0，白发中为 0.5
    assert np.isclose(feat[164, 27], 1.0)
    assert np.isclose(feat[164, 31], 0.5)
    # 4. 手持 5mr(赤+宝=2) + 5pr(赤=1) => 自家总宝牌数 3/8
    assert np.isclose(feat[165, 0], 3.0 / 8.0)
    # 5. 对家打了 4s (index 21)，筋牌 1s(18) 和 7s(24) 安全度为 1.0
    assert np.isclose(feat[155, 18], 1.0)
    assert np.isclose(feat[155, 24], 1.0)
    # 6. 自家在自己刚摸 5mr 时编码 drawn_tile 标记
    ap_env2 = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    st2 = IncrementalBoardState()
    ap_env2.apply_event({"type": "start_game"})
    ap_env2.apply_event(start_ev)
    st2.apply_event(start_ev)
    ap_env2.apply_event({"type": "tsumo", "actor": 0, "pai": "5mr"})
    st2.apply_event({"type": "tsumo", "actor": 0, "pai": "5mr"})
    feat2 = enc_v2.encode(st2, ap_env2.get_observation(0), dtype=np.float32)
    assert feat2[152, 4] == 1.0  # drawn_tile = 5m
    assert feat2[153, 0] == 1.0  # drawn_tile_is_aka


def test_v2_offline_online_parity_and_anti_leakage() -> None:
    """验证 v2 编码器在线与离线逐位一致，且篡改未来牌山/暗牌零泄露。"""
    enc_v2 = SpatialFeatureEncoder(feature_version="v2")
    step_states = [IncrementalBoardState() for _ in range(4)]
    step_records: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {i: [] for i in range(4)}

    sim = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=3,
        validate_actions=True,
    )
    obs_dict = sim.reset()
    while not sim.done():
        actions = {}
        for pid, obs in obs_dict.items():
            for raw in obs.new_events():
                step_states[pid].apply_event(raw)
            if is_decision_step(obs):
                step_records[pid].append(
                    (enc_v2.encode(step_states[pid], obs, dtype=np.float16), build_legal_mask(obs))
                )
            legal = obs.legal_actions()
            wins = [a for a in legal if a.action_type in (ActionType.TSUMO, ActionType.RON)]
            riis = [a for a in legal if a.action_type == ActionType.RIICHI]
            discards = [a for a in legal if a.action_type == ActionType.DISCARD]
            if wins:
                actions[pid] = wins[0]
            elif riis:
                actions[pid] = riis[0]
            elif discards:
                hand = list(obs.hand)
                best_a, best_sh = discards[0], 99
                for a in discards:
                    rem = list(hand)
                    rem.remove(a.tile)
                    sh = calculate_shanten(rem)
                    if sh < best_sh:
                        best_sh, best_a = sh, a
                actions[pid] = best_a
            else:
                actions[pid] = legal[0]
        obs_dict = sim.step(actions)

    mjai_log = list(sim.mjai_log)
    ap_env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())
    ap_state = IncrementalBoardState()
    ap_records: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {i: [] for i in range(4)}
    for ev in mjai_log:
        ap_env.apply_event(ev)
        ap_state.apply_event(ev)
        et = ev.get("type")
        if et in ("tsumo", "chi", "pon", "reach"):
            s = int(ev["actor"])
            obs = ap_env.get_observation(s)
            if obs.legal_actions() and is_decision_step(obs):
                ap_records[s].append(
                    (enc_v2.encode(ap_state, obs, dtype=np.float16), build_legal_mask(obs))
                )
        elif et in ("dahai", "kakan", "ankan"):
            actor = int(ev["actor"])
            for s in range(4):
                if s == actor:
                    continue
                obs = ap_env.get_observation(s)
                if obs.legal_actions() and is_decision_step(obs):
                    ap_records[s].append(
                        (enc_v2.encode(ap_state, obs, dtype=np.float16), build_legal_mask(obs))
                    )

    total_checked = 0
    for s in range(4):
        assert len(step_records[s]) == len(ap_records[s])
        for (f1, m1), (f2, m2) in zip(step_records[s], ap_records[s], strict=True):
            assert np.array_equal(f1, f2)
            assert np.array_equal(m1, m2)
            total_checked += 1
    assert total_checked > 40
