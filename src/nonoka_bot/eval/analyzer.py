"""逐打客观分层复盘分析器（Phase 1 优先支持 MJAI .jsonl，兼容雀魂预设）。

设计原则：
1. 主路径完全复用纯内存 RiichiEnv.apply_event + IncrementalBoardState.apply_event，
   保证复盘时的特征张量与训练/实战推理逐位一致。
2. 行为克隆概率反映“模型认为该打法有多常见”，并不等价于期望顺位损失。
   因此严禁使用“恶手/Blunder”等断言性标签，统一采用客观分层：
   - Match     : 与模型一致（Top-1）
   - Close     : 合理备选（概率比 >= 0.2）
   - Divergent : 明显偏离（0.05 <= 概率比 < 0.2）
   - Review    : 高度偏离模型偏好，建议复查（概率比 < 0.05）
3. 将两步立直的“立直宣言”与“立直切牌”拆分为独立决策阶段记录。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from riichienv import ActionType, GameRule, MjSoulReplay, RiichiEnv

from nonoka_bot.agents.neural_agent import NeuralAgent
from nonoka_bot.env.action_codec import encode_action, format_action_id
from nonoka_bot.env.board_state import IncrementalBoardState
from nonoka_bot.env.decision_filter import is_decision_step

_PASS_ACTION_ID = 83
_RIICHI_ACTION_ID = 37
_KYUSHU_ACTION_ID = 82

_GRADE_LABELS_ZH: dict[str, str] = {
    "Match": "与模型一致",
    "Close": "合理备选",
    "Divergent": "明显偏离",
    "Review": "高度偏离模型偏好，建议复查",
}


@dataclass(frozen=True)
class MoveReview:
    """单个真实决策点的模型偏好与分层复盘记录。"""

    kyoku_label: str
    step_index: int
    decision_phase: str  # riichi_declare | riichi_discard | normal_discard | claim_response
    played_action: str
    played_action_id: int
    played_prob: float
    top1_action: str
    top1_action_id: int
    top1_prob: float
    prob_ratio: float
    grade: str  # Match | Close | Divergent | Review
    top_k: list[dict[str, Any]]
    rank_probs: list[float]
    expected_rank_score: float


@dataclass(frozen=True)
class ReplayAnalysisReport:
    """整场半庄的逐打分析汇总。"""

    replay_path: str
    input_format: str
    rule_preset: str
    seat: int
    total_decisions: int
    match_rate: float
    grade_counts: dict[str, int]
    score_curve: list[dict[str, Any]]
    reviews: list[MoveReview]


def _classify_grade(played_id: int, top1_id: int, prob_ratio: float) -> str:
    if played_id == top1_id:
        return "Match"
    if prob_ratio >= 0.2:
        return "Close"
    if prob_ratio >= 0.05:
        return "Divergent"
    return "Review"


def _resolve_rule(rule_preset: str) -> GameRule:
    preset = rule_preset.lower()
    if preset == "tenhou":
        return GameRule.default_tenhou()
    if preset == "mjsoul":
        return GameRule.default_mjsoul()
    raise ValueError(f"不支持的规则预设: {rule_preset}（仅支持 'tenhou' 或 'mjsoul'）")


def _load_events_from_replay(
    replay_path: Path,
    input_format: str,
) -> tuple[list[dict[str, Any]], str]:
    raw_text = replay_path.read_text(encoding="utf-8")
    fmt = input_format.lower()
    if fmt == "auto":
        suffix = replay_path.suffix.lower()
        if suffix in (".jsonl", ".mjai"):
            fmt = "mjai"
        else:
            stripped = raw_text.lstrip()
            if stripped.startswith("{") and "\n" not in stripped.rstrip():
                fmt = "mjsoul"
            else:
                # 尝试判断是否包含单行 MJAI 事件
                first_line = stripped.splitlines()[0] if stripped else ""
                try:
                    first_obj = json.loads(first_line)
                    is_mjai = isinstance(first_obj, dict) and "type" in first_obj
                    fmt = "mjai" if is_mjai else "mjsoul"
                except json.JSONDecodeError:
                    fmt = "mjai"

    if fmt == "mjai":
        events = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        return events, "mjai"

    if fmt == "mjsoul":
        replay = MjSoulReplay.from_json(raw_text)
        events = []
        for kyoku in replay.take_kyokus():
            if hasattr(kyoku, "events"):
                for ev in kyoku.events():
                    events.append(json.loads(ev) if isinstance(ev, str) else ev)
            else:
                raise ValueError("当前 riichienv 版本的 MjSoulReplay 局对象不提供 events() 导出")
        return events, "mjsoul"

    raise ValueError(f"不支持的牌谱格式: {input_format}（支持 'auto' / 'mjai' / 'mjsoul'）")


def _match_played_self_action(obs: Any, nxt: dict[str, Any], seat: int) -> int | None:
    et = nxt.get("type")
    if et == "ryukyoku":
        reason = str(nxt.get("reason", "")).lower()
        if "kyuushu" in reason or "kyushu" in reason or "nine" in reason:
            return _KYUSHU_ACTION_ID
        return None
    if int(nxt.get("actor", -1)) != seat:
        return None
    if et == "reach":
        return _RIICHI_ACTION_ID
    if et in ("dahai", "ankan", "kakan", "hora"):
        act = obs.select_action_from_mjai(nxt)
        if act is not None:
            return encode_action(act)
        if et == "hora":
            for la in obs.legal_actions():
                if la.action_type == ActionType.TSUMO:
                    return encode_action(la)
    return None


def _build_review(
    kyoku_label: str,
    step_index: int,
    phase: str,
    played_id: int,
    probs: np.ndarray,
    rank_probs: np.ndarray,
    rank_points: tuple[float, float, float, float],
    top_k: int,
) -> MoveReview:
    order = np.argsort(-probs)
    top1_id = int(order[0])
    top1_prob = float(probs[top1_id])
    played_prob = float(probs[played_id])
    prob_ratio = float(played_prob / max(top1_prob, 1e-12))
    grade = _classify_grade(played_id, top1_id, prob_ratio)

    top_k_list: list[dict[str, Any]] = []
    for idx in order[:top_k]:
        aid = int(idx)
        p = float(probs[aid])
        if p <= 0.0 and len(top_k_list) >= 1:
            break
        top_k_list.append({"action_id": aid, "action": format_action_id(aid), "prob": p})

    exp_score = float(np.dot(rank_probs, np.asarray(rank_points, dtype=np.float32)))
    return MoveReview(
        kyoku_label=kyoku_label,
        step_index=step_index,
        decision_phase=phase,
        played_action=format_action_id(played_id),
        played_action_id=played_id,
        played_prob=played_prob,
        top1_action=format_action_id(top1_id),
        top1_action_id=top1_id,
        top1_prob=top1_prob,
        prob_ratio=prob_ratio,
        grade=grade,
        top_k=top_k_list,
        rank_probs=[float(v) for v in rank_probs],
        expected_rank_score=exp_score,
    )


def analyze_replay(
    replay_path: Path | str,
    seat: int,
    agent: NeuralAgent,
    input_format: str = "auto",
    rule_preset: str = "tenhou",
    rank_points: tuple[float, float, float, float] = (90.0, 45.0, 0.0, -135.0),
    top_k: int = 3,
) -> ReplayAnalysisReport:
    """对单场牌谱指定席位执行逐打模型偏好与期望顺位分复盘。"""
    path = Path(replay_path)
    events, resolved_fmt = _load_events_from_replay(path, input_format)
    rule = _resolve_rule(rule_preset)

    env = RiichiEnv(game_mode="4p-red-half", rule=rule)
    state = IncrementalBoardState()
    reviews: list[MoveReview] = []
    score_curve: list[dict[str, Any]] = []
    grade_counts: dict[str, int] = {"Match": 0, "Close": 0, "Divergent": 0, "Review": 0}
    kyoku_label = "E1-0"
    step_idx = 0
    n = len(events)

    for i, ev in enumerate(events):
        env.apply_event(ev)
        state.apply_event(ev)
        et = ev.get("type")

        if et == "start_kyoku":
            kyoku_label = f"{ev.get('bakaze', 'E')}{ev.get('kyoku', 1)}-{ev.get('honba', 0)}"
            continue

        # 1. 指定席位主动决策窗口（摸牌、吃碰后切牌、立直第二步切牌）
        if (
            et in ("tsumo", "chi", "pon", "reach")
            and i + 1 < n
            and int(ev.get("actor", -1)) == seat
        ):
            obs = env.get_observation(seat)
            if not is_decision_step(obs):
                continue
            played_id = _match_played_self_action(obs, events[i + 1], seat)
            if played_id is None:
                continue
            pred = agent.predict_with_state(state, obs)
            if not pred.legal_mask[played_id]:
                continue

            if et == "reach":
                phase = "riichi_discard"
            elif played_id == _RIICHI_ACTION_ID:
                phase = "riichi_declare"
            else:
                phase = "normal_discard"

            rev = _build_review(
                kyoku_label=kyoku_label,
                step_index=step_idx,
                phase=phase,
                played_id=played_id,
                probs=pred.probs,
                rank_probs=pred.rank_probs,
                rank_points=rank_points,
                top_k=top_k,
            )
            reviews.append(rev)
            grade_counts[rev.grade] += 1
            score_curve.append(
                {
                    "step": step_idx,
                    "kyoku": kyoku_label,
                    "expected_rank_score": rev.expected_rank_score,
                }
            )
            step_idx += 1
            continue

        # 2. 他家切牌 / 加杠 / 暗杠响应窗口（吃、碰、大明杠、荣和/抢杠、明确 PASS）
        if (
            et in ("dahai", "kakan", "ankan")
            and i + 1 < n
            and int(ev.get("actor", -1)) != seat
        ):
            source_actor = int(ev["actor"])
            obs = env.get_observation(seat)
            if not is_decision_step(obs):
                continue

            j = i + 1
            if j < n and events[j].get("type") == "reach_accepted":
                j += 1
            if j < n and events[j].get("type") == "dora":
                j += 1

            played_id: int | None = None
            other_claimed = False
            while j < n:
                rev_ev = events[j]
                rt = rev_ev.get("type")
                if rt in ("chi", "pon", "daiminkan"):
                    if int(rev_ev.get("actor", -1)) == seat and et == "dahai":
                        act = obs.select_action_from_mjai(rev_ev)
                        played_id = encode_action(act) if act is not None else None
                    else:
                        other_claimed = True
                    break
                if rt == "hora":
                    if int(rev_ev.get("target", -1)) == source_actor:
                        if int(rev_ev.get("actor", -1)) == seat:
                            act = obs.select_action_from_mjai(rev_ev)
                            if act is None:
                                for la in obs.legal_actions():
                                    if la.action_type == ActionType.RON:
                                        act = la
                                        break
                            played_id = encode_action(act) if act is not None else None
                            break
                        other_claimed = True
                        j += 1
                        continue
                    break
                break

            if played_id is None:
                # 排除被他家鸣牌/荣和压制的歧义 PASS，仅分析明确的自主 PASS
                if other_claimed:
                    continue
                played_id = _PASS_ACTION_ID

            pred = agent.predict_with_state(state, obs)
            if not pred.legal_mask[played_id]:
                continue

            rev = _build_review(
                kyoku_label=kyoku_label,
                step_index=step_idx,
                phase="claim_response",
                played_id=played_id,
                probs=pred.probs,
                rank_probs=pred.rank_probs,
                rank_points=rank_points,
                top_k=top_k,
            )
            reviews.append(rev)
            grade_counts[rev.grade] += 1
            score_curve.append(
                {
                    "step": step_idx,
                    "kyoku": kyoku_label,
                    "expected_rank_score": rev.expected_rank_score,
                }
            )
            step_idx += 1

    total = len(reviews)
    match_rate = float(grade_counts["Match"] / total) if total > 0 else 0.0
    return ReplayAnalysisReport(
        replay_path=str(path),
        input_format=resolved_fmt,
        rule_preset=rule_preset,
        seat=seat,
        total_decisions=total,
        match_rate=match_rate,
        grade_counts=grade_counts,
        score_curve=score_curve,
        reviews=reviews,
    )


def export_report_markdown(
    report: ReplayAnalysisReport,
    path: Path | str | None = None,
) -> str:
    """导出简洁客观的简体中文 Markdown 复盘报告（不将低概率动作断言为失误）。"""
    lines = [
        "# NonokaBot 逐打复盘分析报告",
        "",
        f"- **牌谱文件**: `{report.replay_path}`",
        f"- **格式 / 规则**: `{report.input_format}` / `{report.rule_preset}`",
        f"- **分析席位**: `Seat {report.seat}`",
        f"- **有效决策总数**: `{report.total_decisions}`",
        f"- **模型 Top-1 一致率**: `{report.match_rate * 100:.1f}%`",
        "",
        "## 分层统计说明",
        "",
        "> 行为克隆概率反映“模型认为该选择有多常见”，不直接等价于期望顺位损失。",
        "",
        "| 分层 | 含义 | 数量 |",
        "| --- | --- | ---: |",
    ]
    for key in ("Match", "Close", "Divergent", "Review"):
        lines.append(f"| `{key}` | {_GRADE_LABELS_ZH[key]} | {report.grade_counts.get(key, 0)} |")

    notable = [r for r in report.reviews if r.grade in ("Review", "Divergent")]
    lines.extend(["", "## 建议优先复查的决策点", ""])
    if not notable:
        lines.append("本次对局未出现明显偏离或需重点复查的决策点。")
    else:
        lines.append("| 局况 | 步序 | 阶段 | 实战选择 (概率) | 模型首选 (概率) | 概率比 | 分层 |")
        lines.append("| --- | ---: | --- | --- | --- | ---: | --- |")
        for r in notable:
            lines.append(
                f"| {r.kyoku_label} | {r.step_index} | `{r.decision_phase}` | "
                f"`{r.played_action}` ({r.played_prob:.3f}) | "
                f"`{r.top1_action}` ({r.top1_prob:.3f}) | "
                f"{r.prob_ratio:.3f} | `{r.grade}` |"
            )

    content = "\n".join(lines) + "\n"
    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
    return content


def export_report_json(
    report: ReplayAnalysisReport,
    path: Path | str | None = None,
) -> str:
    """导出结构化 JSON 复盘报告。"""
    content = json.dumps(asdict(report), ensure_ascii=False, indent=2) + "\n"
    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
    return content
