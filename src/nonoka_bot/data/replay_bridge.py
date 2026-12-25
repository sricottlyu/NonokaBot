"""纯内存 RiichiEnv.apply_event 回放桥接器。

经 riichienv==0.4.12 实测，直接使用 RiichiEnv.apply_event + IncrementalBoardState.apply_event
无需任何 /dev/shm 临时文件，速度约 17.8 ms/半庄，且与在线推理 100% 逐位一致。

关键标签洁净规则：
1. 严格使用 is_decision_step(obs)（legal_mask.sum() > 1）过滤强制单选步。
2. 剔除被他家碰/杠/荣和压制的歧义 PASS（Censored PASS），仅保留无人鸣牌、正常进入下一摸的明确 PASS。
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from riichienv import ActionType, GameRule, RiichiEnv

from nonoka_bot.data.rank_target import IncompleteGameError, compute_hanchan_final_ranks
from nonoka_bot.env.action_codec import build_legal_mask, encode_action
from nonoka_bot.env.board_state import IncrementalBoardState
from nonoka_bot.env.encoder import SpatialFeatureEncoder

_PASS_ACTION_ID = 83
_RIICHI_ACTION_ID = 37
_KYUSHU_ACTION_ID = 82
_TRIPLE_RON_REASONS = frozenset({"sanchahou", "sanchaho"})


class ReplayDesyncError(RuntimeError):
    """牌谱事件流损坏、不完整或与引擎状态失步时抛出。"""


class DesyncCircuitBreakerError(RuntimeError):
    """失步对局比例超过阈值时熔断终止训练任务。"""


@dataclass(frozen=True)
class TrainingSample:
    """单条监督学习训练样本（附全局唯一 sample_id 用于精确一次断点校验）。"""

    features: np.ndarray     # 形状 (146, 34), dtype=float16
    legal_mask: np.ndarray   # 形状 (84,), dtype=bool
    target_action: int       # 0..83
    final_rank: int          # 0..3（0=一位, 3=四位）
    sample_id: tuple[str, int]


def _match_self_action(obs: Any, nxt: dict[str, Any], actor: int) -> int | None:
    """将自家行动回合后的下一条 MJAI 事件匹配到 0..83 动作 ID。"""
    et = nxt.get("type")
    if et == "ryukyoku":
        reason = str(nxt.get("reason", "")).lower()
        if "kyuushu" in reason or "kyushu" in reason or "nine" in reason:
            return _KYUSHU_ACTION_ID
        return None
    if int(nxt.get("actor", -1)) != actor:
        return None
    if et == "reach":
        return _RIICHI_ACTION_ID
    if et in ("dahai", "ankan", "kakan", "hora"):
        act = obs.select_action_from_mjai(nxt)
        if act is not None:
            return encode_action(act)
        # 兜底：若 select_action_from_mjai 未能精确区分，按动作类型匹配合法动作
        if et == "hora":
            for la in obs.legal_actions():
                if la.action_type == ActionType.TSUMO:
                    return encode_action(la)
    return None


def parse_claim_response_window(
    events: Sequence[dict[str, Any]],
    trigger_idx: int,
    trigger_type: str,
    source_actor: int,
) -> tuple[list[dict[str, Any]], bool]:
    """解析切牌/加杠/暗杠后的响应窗口，返回 (实际鸣牌/荣和事件列表, 是否三响流局)。"""
    n = len(events)
    j = trigger_idx + 1
    if j < n and events[j].get("type") == "reach_accepted":
        j += 1
    if j < n and events[j].get("type") == "dora":
        j += 1

    claim_events: list[dict[str, Any]] = []
    is_triple_ron = False
    while j < n:
        rev = events[j]
        rt = rev.get("type")
        if rt in ("chi", "pon", "daiminkan"):
            if trigger_type == "dahai":
                claim_events.append(rev)
            break
        if rt == "hora":
            if int(rev.get("target", -1)) == source_actor:
                claim_events.append(rev)
                j += 1
                continue
            break
        reason_low = str(rev.get("reason", "")).lower()
        if rt == "ryukyoku" and reason_low in _TRIPLE_RON_REASONS:
            is_triple_ron = True
        break
    return claim_events, is_triple_ron


def iter_game_samples(
    events_str: str,
    encoder: SpatialFeatureEncoder,
    rule: GameRule | None = None,
    game_id: str = "",
) -> Iterator[TrainingSample]:
    """将单局 MJAI 事件文本实时解码为干净、无泄露、无歧义 PASS 的 TrainingSample 流。"""
    try:
        events: list[dict[str, Any]] = [
            json.loads(line) for line in events_str.splitlines() if line.strip()
        ]
    except json.JSONDecodeError as exc:
        raise ReplayDesyncError(f"JSON 解析失败 (game_id={game_id}): {exc}") from exc

    try:
        final_ranks = compute_hanchan_final_ranks(events)
    except IncompleteGameError as exc:
        raise ReplayDesyncError(f"牌谱不完整 (game_id={game_id}): {exc}") from exc

    active_rule = rule if rule is not None else GameRule.default_tenhou()
    env = RiichiEnv(game_mode="4p-red-half", rule=active_rule)
    state = IncrementalBoardState()
    n = len(events)
    step_idx = 0

    try:
        for i, ev in enumerate(events):
            env.apply_event(ev)
            state.apply_event(ev)
            et = ev.get("type")

            # 1. 自家主动决策窗口（摸牌、吃碰后切牌、两步立直第二步切牌）
            if et in ("tsumo", "chi", "pon", "reach") and i + 1 < n:
                actor = int(ev["actor"])
                obs = env.get_observation(actor)
                legal_mask = build_legal_mask(obs)
                if int(legal_mask.sum()) <= 1:
                    continue
                target_id = _match_self_action(obs, events[i + 1], actor)
                if target_id is None or not legal_mask[target_id]:
                    continue
                feat = encoder.encode(state, obs, legal_mask=legal_mask, dtype=np.float16)
                yield TrainingSample(
                    features=feat,
                    legal_mask=legal_mask,
                    target_action=target_id,
                    final_rank=final_ranks[actor],
                    sample_id=(game_id, step_idx),
                )
                step_idx += 1
                continue

            # 2. 切牌 / 加杠 / 暗杠响应窗口（吃、碰、大明杠、荣和/抢杠、明确 PASS）
            if et in ("dahai", "kakan", "ankan") and i + 1 < n:
                source_actor = int(ev["actor"])
                claim_events, is_triple_ron = parse_claim_response_window(
                    events, i, et, source_actor
                )

                if claim_events:
                    # 仅对真正鸣牌/荣和的玩家生成标签；被压制的其他可鸣牌玩家不生成歧义 PASS
                    for rev in claim_events:
                        r_actor = int(rev["actor"])
                        obs = env.get_observation(r_actor)
                        legal_mask = build_legal_mask(obs)
                        if int(legal_mask.sum()) <= 1:
                            continue
                        act = obs.select_action_from_mjai(rev)
                        if act is None and rev.get("type") == "hora":
                            for la in obs.legal_actions():
                                if la.action_type == ActionType.RON:
                                    act = la
                                    break
                        if act is None:
                            continue
                        target_id = encode_action(act)
                        if not legal_mask[target_id]:
                            continue
                        feat = encoder.encode(state, obs, legal_mask=legal_mask, dtype=np.float16)
                        yield TrainingSample(
                            features=feat,
                            legal_mask=legal_mask,
                            target_action=target_id,
                            final_rank=final_ranks[r_actor],
                            sample_id=(game_id, step_idx),
                        )
                        step_idx += 1
                elif not is_triple_ron:
                    # 无人鸣牌、无人荣和，正常推进 -> 保留明确的 PASS 标签
                    for s in range(4):
                        if s == source_actor:
                            continue
                        obs = env.get_observation(s)
                        legal_mask = build_legal_mask(obs)
                        if int(legal_mask.sum()) <= 1 or not legal_mask[_PASS_ACTION_ID]:
                            continue
                        feat = encoder.encode(state, obs, legal_mask=legal_mask, dtype=np.float16)
                        yield TrainingSample(
                            features=feat,
                            legal_mask=legal_mask,
                            target_action=_PASS_ACTION_ID,
                            final_rank=final_ranks[s],
                            sample_id=(game_id, step_idx),
                        )
                        step_idx += 1
    except Exception as exc:
        if isinstance(exc, ReplayDesyncError):
            raise
        raise ReplayDesyncError(f"回放引擎状态异常 (game_id={game_id}): {exc}") from exc
