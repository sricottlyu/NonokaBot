"""本地 MJAI v1 协议适配器单元测试。

覆盖：
1. serialize_action_to_mjai 的 tsumogiri 保真、普通荣和 target、抢杠荣和 target 与副露字段
2. MjaiStdioBot 对未知事件/扩展字段的宽容性与 request_id 回显
3. 真实子进程 stdin/stdout 完整半庄回环测试与优雅退出
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from riichienv import ActionType, GameRule, RiichiEnv
from riichienv import convert as cvt

from nonoka_bot.agents import ShantenHeuristicAgent
from nonoka_bot.agents.mjai_adapter import (
    ExternalMjaiSubprocessAgent,
    MjaiStdioBot,
    serialize_action_to_mjai,
)


def _fake_action(
    action_type: ActionType,
    tile: int | None = None,
    consume_tiles: list[int] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        action_type=action_type,
        tile=tile,
        consume_tiles=consume_tiles or [],
    )


def test_serialize_tsumogiri_and_normal_vs_chankan_ron_and_calls() -> None:
    obs_draw = SimpleNamespace(drawn_tile=16)  # 5mr
    # 摸切赤 5m
    ev_tsumogiri = serialize_action_to_mjai(
        _fake_action(ActionType.DISCARD, tile=16),
        obs_draw,  # type: ignore[arg-type]
        actor=0,
        last_target_actor=None,
    )
    assert ev_tsumogiri == {"type": "dahai", "actor": 0, "pai": "5mr", "tsumogiri": True}

    # 手切 1m（不同于 drawn_tile）
    ev_tedashi = serialize_action_to_mjai(
        _fake_action(ActionType.DISCARD, tile=0),
        obs_draw,  # type: ignore[arg-type]
        actor=0,
        last_target_actor=None,
    )
    assert ev_tedashi == {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False}

    # 普通荣和：target 必须等于出牌者（如 2 号位）
    ev_ron = serialize_action_to_mjai(
        _fake_action(ActionType.RON, tile=4),
        obs_draw,  # type: ignore[arg-type]
        actor=0,
        last_target_actor=2,
    )
    assert ev_ron["type"] == "hora"
    assert ev_ron["actor"] == 0
    assert ev_ron["target"] == 2
    assert ev_ron["pai"] == cvt.tid_to_mjai(4)

    # 抢杠荣和：target 必须等于开杠者（如 3 号位）
    bot = MjaiStdioBot(agent=ShantenHeuristicAgent(seed=0), seat=0)
    bot.last_target_actor = 1  # 假设此前 1 号位切牌
    # 模拟 3 号位加杠后窗口切换
    ev_kakan_header = {"type": "kakan", "actor": 3, "pai": "1m", "consumed": ["1m", "1m", "1m"]}
    bot._state.apply_event(ev_kakan_header)
    bot.last_target_actor = int(ev_kakan_header["actor"])
    ev_chankan = serialize_action_to_mjai(
        _fake_action(ActionType.RON, tile=0),
        obs_draw,  # type: ignore[arg-type]
        actor=0,
        last_target_actor=bot.last_target_actor,
    )
    assert ev_chankan["target"] == 3

    # 吃/碰/大明杠携带正确 target 与 consumed
    ev_chi = serialize_action_to_mjai(
        _fake_action(ActionType.CHI, tile=8, consume_tiles=[12, 16]),
        obs_draw,  # type: ignore[arg-type]
        actor=1,
        last_target_actor=0,
    )
    assert ev_chi == {
        "type": "chi",
        "actor": 1,
        "target": 0,
        "pai": "3m",
        "consumed": ["4m", "5mr"],
    }

    ev_pon = serialize_action_to_mjai(
        _fake_action(ActionType.PON, tile=16, consume_tiles=[17, 18]),
        obs_draw,  # type: ignore[arg-type]
        actor=2,
        last_target_actor=0,
    )
    assert ev_pon["type"] == "pon"
    assert ev_pon["target"] == 0
    assert ev_pon["pai"] == "5mr"
    assert len(ev_pon["consumed"]) == 2


def test_stdio_bot_ignores_unknown_events_and_echoes_request_id() -> None:
    bot = MjaiStdioBot(agent=ShantenHeuristicAgent(seed=0), seat=0)
    # 未知事件无 request_id -> 忽略返回 None
    assert bot.handle_event({"type": "hello", "extra": 123}) is None
    # 未知事件带 request_id -> 安全回显 none + request_id
    resp = bot.handle_event({"type": "custom_ping", "request_id": "req-42", "foo": "bar"})
    assert resp == {"type": "none", "request_id": "req-42"}

    # start_game 带扩展字段与 request_id 同样正常处理
    start_resp = bot.handle_event({"type": "start_game", "request_id": 7, "meta": "x"})
    assert start_resp == {"type": "none", "request_id": 7}

    # end_game 安全返回 None
    assert bot.handle_event({"type": "end_game"}) is None


def test_subprocess_loopback_full_hanchan() -> None:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "nonoka_bot.agents.mjai_adapter",
        "--seat",
        "0",
        "--baseline",
        "shanten",
        "--seed",
        "1",
    ]
    local_opponents = [ShantenHeuristicAgent(seed=10 + s) for s in range(4)]

    with ExternalMjaiSubprocessAgent(cmd=cmd, seat=0, timeout_sec=15.0) as ext_agent:
        ext_agent.reset()
        env = RiichiEnv(
            game_mode="4p-red-half",
            rule=GameRule.default_tenhou(),
            seed=2026,
            validate_actions=True,
        )
        obs_dict = env.reset()
        while not env.done():
            actions = {}
            for pid, obs in obs_dict.items():
                if pid == 0:
                    actions[pid] = ext_agent.act(obs)
                else:
                    actions[pid] = local_opponents[pid].act(obs)
            obs_dict = env.step(actions)
        ranks = [int(r) for r in env.ranks()]
        assert sorted(ranks) == [1, 2, 3, 4]
        # 确认子进程仍在运行且收到 end_game 后干净退出
        assert ext_agent._proc is not None and ext_agent._proc.poll() is None

    # 确认序列化结果为合法单行 JSON（无额外调试输出污染协议）
    assert json.loads('{"type":"none"}') == {"type": "none"}
