"""双向本地 MJAI v1 协议适配器（stdin/stdout）。

范围声明：
Phase 1 仅实现本地标准 MJAI v1 行分隔 JSON（stdin/stdout）通信协议，
用于本地回环测试与标准 MJAI 兼容引擎对接；不直接宣称兼容 RiichiLab 的
WebSocket / request_action / action_ack 线上协议。

关键协议修正：
- 普通荣和的 target 为放铳切牌者。
- 抢杠荣和（kakan / ankan 窗口）的 target 为开杠声明者。
- 切牌必须显式携带布尔字段 tsumogiri，保持摸切/手切信息保真。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from riichienv import Action, ActionType, GameRule, Observation, RiichiEnv
from riichienv import convert as cvt

from nonoka_bot.agents.base import BaseAgent
from nonoka_bot.agents.baselines import RandomBaselineAgent, ShantenHeuristicAgent
from nonoka_bot.agents.neural_agent import NeuralAgent
from nonoka_bot.env.board_state import IncrementalBoardState

_KNOWN_ENGINE_EVENTS: frozenset[str] = frozenset(
    {
        "start_kyoku",
        "tsumo",
        "dahai",
        "chi",
        "pon",
        "daiminkan",
        "kakan",
        "ankan",
        "reach",
        "reach_accepted",
        "dora",
        "hora",
        "ryukyoku",
        "end_kyoku",
    }
)
_SELF_DECISION_EVENTS: frozenset[str] = frozenset({"tsumo", "chi", "pon", "reach"})
_RESPONSE_EVENTS: frozenset[str] = frozenset({"dahai", "kakan", "ankan"})


def _clean_mjai_event(ev: dict[str, Any]) -> dict[str, Any]:
    """移除协议扩展字段（如 request_id），只向 riichienv 传入标准字段。"""
    return {k: v for k, v in ev.items() if k != "request_id"}


def _parse_event_obj(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


def serialize_action_to_mjai(
    action: Action,
    obs: Observation,
    actor: int,
    last_target_actor: int | None,
) -> dict[str, Any]:
    """将 riichienv Action 精确序列化为标准 MJAI v1 动作事件字典。

    注意：riichienv 自带的 Action.to_mjai() 不补全 tsumogiri / target 等字段，
    因此必须使用本函数确保摸切、普通荣和与抢杠荣和的 target 完全准确。
    """
    at = action.action_type

    if at == ActionType.DISCARD:
        if action.tile is None:
            raise ValueError("DISCARD 动作缺少 tile")
        tile_tid = int(action.tile)
        is_tsumogiri = bool(obs.drawn_tile is not None and tile_tid == int(obs.drawn_tile))
        return {
            "type": "dahai",
            "actor": int(actor),
            "pai": cvt.tid_to_mjai(tile_tid),
            "tsumogiri": is_tsumogiri,
        }

    if at == ActionType.RIICHI:
        return {"type": "reach", "actor": int(actor)}

    if at in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
        if action.tile is None:
            raise ValueError(f"{at} 动作缺少 tile")
        if last_target_actor is None:
            raise ValueError(f"{at} 动作缺少 last_target_actor")
        ev_type = {
            ActionType.CHI: "chi",
            ActionType.PON: "pon",
            ActionType.DAIMINKAN: "daiminkan",
        }[at]
        return {
            "type": ev_type,
            "actor": int(actor),
            "target": int(last_target_actor),
            "pai": cvt.tid_to_mjai(int(action.tile)),
            "consumed": [cvt.tid_to_mjai(int(t)) for t in action.consume_tiles],
        }

    if at == ActionType.ANKAN:
        if action.consume_tiles:
            consumed = [cvt.tid_to_mjai(int(t)) for t in action.consume_tiles]
        elif action.tile is not None:
            base_tid = (int(action.tile) // 4) * 4
            consumed = [cvt.tid_to_mjai(base_tid + k) for k in range(4)]
        else:
            raise ValueError("ANKAN 动作缺少 tile 与 consume_tiles")
        return {
            "type": "ankan",
            "actor": int(actor),
            "consumed": consumed,
        }

    if at == ActionType.KAKAN:
        if action.tile is None:
            raise ValueError("KAKAN 动作缺少 tile")
        return {
            "type": "kakan",
            "actor": int(actor),
            "pai": cvt.tid_to_mjai(int(action.tile)),
            "consumed": [cvt.tid_to_mjai(int(t)) for t in action.consume_tiles],
        }

    if at == ActionType.TSUMO:
        resp: dict[str, Any] = {
            "type": "hora",
            "actor": int(actor),
            "target": int(actor),
        }
        win_tid = action.tile if action.tile is not None else obs.drawn_tile
        if win_tid is not None:
            resp["pai"] = cvt.tid_to_mjai(int(win_tid))
        return resp

    if at == ActionType.RON:
        if last_target_actor is None:
            raise ValueError("RON 动作缺少 last_target_actor（普通荣和=出牌者，抢杠=开杠者）")
        resp = {
            "type": "hora",
            "actor": int(actor),
            "target": int(last_target_actor),
        }
        if action.tile is not None:
            resp["pai"] = cvt.tid_to_mjai(int(action.tile))
        return resp

    if at == ActionType.KYUSHU_KYUHAI:
        return {"type": "ryukyoku", "actor": int(actor), "reason": "kyuushu_kyuhai"}

    if at == ActionType.PASS:
        return {"type": "none"}

    raise ValueError(f"不支持的 MJAI 序列化动作类型: {at}")


def _needs_reply(ev: dict[str, Any], seat: int) -> bool:
    """判定该 MJAI 事件是否会触发指定席位的应答输出。"""
    ev_type = str(ev.get("type", ""))
    if ev_type in _SELF_DECISION_EVENTS and int(ev.get("actor", -1)) == seat:
        return True
    if ev_type in _RESPONSE_EVENTS and int(ev.get("actor", -1)) != seat:
        return True
    return False


class MjaiStdioBot:
    """本地标准 MJAI v1 行协议 Bot（从 stdin 读事件，向 stdout 立即 flush 响应）。"""

    def __init__(
        self,
        agent: BaseAgent,
        seat: int,
        rule: GameRule | None = None,
    ) -> None:
        self.agent = agent
        self.seat = int(seat)
        self.rule = rule if rule is not None else GameRule.default_tenhou()
        self._env = RiichiEnv(game_mode="4p-red-half", rule=self.rule)
        self._state = IncrementalBoardState()
        self.last_target_actor: int | None = None

    def reset_game(self) -> None:
        """收到 start_game 时重置内部引擎、牌桌状态与智能体。"""
        self._env = RiichiEnv(game_mode="4p-red-half", rule=self.rule)
        self._state = IncrementalBoardState()
        self.last_target_actor = None
        self.agent.reset()

    def _choose_action(self, obs: Observation) -> Action:
        # 神经智能体直接使用外部同步好的 IncrementalBoardState，杜绝事件重复或遗漏
        if isinstance(self.agent, NeuralAgent):
            return self.agent.predict_with_state(self._state, obs).action
        return self.agent.act(obs)

    def handle_event(self, ev: dict[str, Any]) -> dict[str, Any] | None:
        """处理单条 MJAI 事件；若需本席位作答则返回 MJAI 动作字典，否则返回 None。"""
        ev_type = str(ev.get("type", ""))
        request_id = ev.get("request_id")

        if ev_type == "start_game":
            self.reset_game()
            return {"type": "none", "request_id": request_id} if request_id is not None else None

        if ev_type == "end_game":
            return None

        if ev_type not in _KNOWN_ENGINE_EVENTS:
            # 对未知事件/扩展事件保持宽容跳过（不崩溃）
            return {"type": "none", "request_id": request_id} if request_id is not None else None

        cleaned = _clean_mjai_event(ev)
        self._env.apply_event(cleaned)
        self._state.apply_event(cleaned)

        # 维护当前响应窗口的 target（dahai -> 出牌者；kakan/ankan -> 开杠者）
        if ev_type in _RESPONSE_EVENTS:
            self.last_target_actor = int(cleaned["actor"])
        elif ev_type in ("start_kyoku", "tsumo", "chi", "pon", "daiminkan", "hora", "ryukyoku"):
            self.last_target_actor = None

        need_reply = _needs_reply(cleaned, self.seat)

        if not need_reply:
            return {"type": "none", "request_id": request_id} if request_id is not None else None

        obs = self._env.get_observation(self.seat)
        legal = obs.legal_actions()
        if not legal:
            resp: dict[str, Any] = {"type": "none"}
        else:
            action = self._choose_action(obs)
            resp = serialize_action_to_mjai(action, obs, self.seat, self.last_target_actor)

        if request_id is not None:
            resp["request_id"] = request_id
        return resp

    def run_stdio(
        self,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
    ) -> None:
        """阻塞运行本地 stdin/stdout 行分隔 JSON 事件循环。"""
        reader = in_stream if in_stream is not None else sys.stdin
        writer = out_stream if out_stream is not None else sys.stdout

        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            ev = json.loads(line)
            resp = self.handle_event(ev)
            if resp is not None:
                writer.write(json.dumps(resp, ensure_ascii=False) + "\n")
                writer.flush()
            if ev.get("type") == "end_game":
                break


class ExternalMjaiSubprocessAgent:
    """将任意标准 MJAI v1 子进程包装为可接入本地竞技场的智能体。"""

    def __init__(
        self,
        cmd: Sequence[str],
        seat: int,
        timeout_sec: float = 15.0,
    ) -> None:
        self.cmd = list(cmd)
        self.seat = int(seat)
        self.timeout_sec = float(timeout_sec)
        self._proc: subprocess.Popen[str] | None = None
        self._seq = 0
        self._start()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            encoding="utf-8",
        )

    def _send_and_receive(self, ev: dict[str, Any], expect_reply: bool) -> dict[str, Any] | None:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("MJAI 子进程未启动或已关闭")
        payload = dict(ev)
        if expect_reply:
            self._seq += 1
            payload["request_id"] = self._seq
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        if not expect_reply:
            return None
        line = self._proc.stdout.readline()
        if not line:
            stderr_out = self._proc.stderr.read() if self._proc.stderr is not None else ""
            raise RuntimeError(f"MJAI 子进程意外退出 (stderr={stderr_out.strip()})")
        return json.loads(line)

    def reset(self) -> None:
        """发送 start_game 事件通知子进程重置局状态。"""
        self._send_and_receive({"type": "start_game"}, expect_reply=False)

    def send_event(
        self, raw_event: str | dict[str, Any], expect_reply: bool = False
    ) -> dict[str, Any] | None:
        """向子进程发送单条 MJAI 事件，可选等待单行 JSON 响应。"""
        return self._send_and_receive(_parse_event_obj(raw_event), expect_reply=expect_reply)

    def act(self, obs: Observation) -> Action:
        """增量转发 obs.new_events()，并根据最后一条触发事件解析子进程返回的合法 Action。"""
        events = [_parse_event_obj(e) for e in obs.new_events()]
        if not events:
            raise ValueError("Observation.new_events() 为空，无法向 MJAI 子进程发送触发事件")
        for ev in events[:-1]:
            # 对中途可能触发子进程应答的历史事件同步读取并丢弃过期响应，避免 stdout 管道错位
            self._send_and_receive(ev, expect_reply=_needs_reply(ev, self.seat))
        resp = self._send_and_receive(events[-1], expect_reply=True)
        if resp is None or resp.get("type") == "none":
            for act in obs.legal_actions():
                if act.action_type == ActionType.PASS:
                    return act
            return obs.legal_actions()[0]
        clean_resp = _clean_mjai_event(resp)
        act = obs.select_action_from_mjai(clean_resp)
        if act is None:
            raise RuntimeError(f"子进程返回的 MJAI 动作无法匹配合法动作: {resp}")
        return act

    def close(self) -> None:
        """优雅关闭子进程并确保清理资源。"""
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"type": "end_game"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=self.timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()

    def __enter__(self) -> ExternalMjaiSubprocessAgent:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _build_agent_from_args(args: argparse.Namespace) -> BaseAgent:
    if args.checkpoint is not None:
        return NeuralAgent.from_checkpoint(Path(args.checkpoint), device=args.device)
    if args.baseline == "random":
        return RandomBaselineAgent(seed=args.seed)
    return ShantenHeuristicAgent(seed=args.seed)


def main(argv: Sequence[str] | None = None) -> int:
    """支持 `python -u -m nonoka_bot.agents.mjai_adapter` 启动本地 MJAI v1 Bot。"""
    parser = argparse.ArgumentParser(description="NonokaBot 本地标准 MJAI v1 stdin/stdout 适配器")
    parser.add_argument(
        "--seat", type=int, required=True, choices=[0, 1, 2, 3], help="席位编号 0..3"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=str, help="模型存档路径（best.pt / latest.pt）")
    group.add_argument("--baseline", choices=["random", "shanten"], help="使用内置基线智能体")
    parser.add_argument("--device", type=str, default="auto", help="推理设备（cpu/cuda/auto）")
    parser.add_argument("--seed", type=int, default=0, help="基线智能体随机种子")
    args = parser.parse_args(argv)

    agent = _build_agent_from_args(args)
    bot = MjaiStdioBot(agent=agent, seat=args.seat)
    bot.run_stdio()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
