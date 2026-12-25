"""逐打客观分层复盘分析器单元测试。"""

from __future__ import annotations

import json
import random
from pathlib import Path

from riichienv import ActionType, GameRule, RiichiEnv

from nonoka_bot.agents import NeuralAgent
from nonoka_bot.config import ModelConfig
from nonoka_bot.env.action_codec import build_legal_mask
from nonoka_bot.eval import analyze_replay, export_report_json, export_report_markdown
from nonoka_bot.models.riichi_resnet import RiichiResNet


def _record_replay_with_riichi(out_path: Path) -> int:
    """录下一局包含真实多选立直切牌（legal_mask.sum() > 1）的四麻 MJAI 牌谱。"""
    for seed in range(1, 200):
        rng = random.Random(seed)
        env = RiichiEnv(
            game_mode="4p-red-half",
            rule=GameRule.default_tenhou(),
            seed=seed,
            validate_actions=True,
        )
        obs_dict = env.reset()
        riichi_choice_seat: int | None = None
        awaiting_riichi_discard: set[int] = set()
        while not env.done():
            actions = {}
            for pid, obs in obs_dict.items():
                legal = obs.legal_actions()
                if pid in awaiting_riichi_discard:
                    awaiting_riichi_discard.discard(pid)
                    if int(build_legal_mask(obs).sum()) > 1 and riichi_choice_seat is None:
                        riichi_choice_seat = pid
                win_acts = [a for a in legal if a.action_type in (ActionType.TSUMO, ActionType.RON)]
                riichi_acts = [a for a in legal if a.action_type == ActionType.RIICHI]
                if win_acts:
                    actions[pid] = win_acts[0]
                elif riichi_acts:
                    actions[pid] = riichi_acts[0]
                    awaiting_riichi_discard.add(pid)
                else:
                    actions[pid] = rng.choice(legal)
            obs_dict = env.step(actions)
        if riichi_choice_seat is not None:
            lines = [
                ev.strip() if isinstance(ev, str) else json.dumps(ev, ensure_ascii=False)
                for ev in env.mjai_log
            ]
            out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return riichi_choice_seat
    raise AssertionError("未能录到包含多选立直切牌的测试牌谱")


def test_analyze_replay_splits_riichi_phases_and_avoids_blunder_label(tmp_path: Path) -> None:
    replay_path = tmp_path / "test_game.jsonl"
    seat = _record_replay_with_riichi(replay_path)

    cfg = ModelConfig(preset="tiny", channels=32, num_blocks=2, num_attn_layers=1, attn_heads=4)
    agent = NeuralAgent(RiichiResNet(cfg), device="cpu")

    report = analyze_replay(
        replay_path=replay_path,
        seat=seat,
        agent=agent,
        input_format="auto",
        rule_preset="tenhou",
    )

    assert report.input_format == "mjai"
    assert report.total_decisions > 0
    assert len(report.score_curve) == report.total_decisions
    phases = {r.decision_phase for r in report.reviews}
    assert "riichi_declare" in phases
    assert "riichi_discard" in phases
    grades = {r.grade for r in report.reviews}
    assert grades.issubset({"Match", "Close", "Divergent", "Review"})

    md_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"
    md_text = export_report_markdown(report, md_path)
    json_text = export_report_json(report, json_path)

    assert "恶手" not in md_text
    assert "恶手" not in json_text
    assert md_path.exists() and json_path.exists()
    parsed = json.loads(json_text)
    assert parsed["total_decisions"] == report.total_decisions


def test_analyzer_skips_triple_ron_sanchahou_instead_of_false_pass(tmp_path: Path) -> None:
    """三响流局（sanchahou）中断的响应窗口不得被误判为玩家主动选了 PASS。"""
    events = [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": "9s",
            "tehais": [
                ["1m", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "4s", "E"],
                ["2m", "3m", "1p", "2p", "3p", "4s", "5s", "6s", "7s", "8s", "9s", "S", "S"],
                ["2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "5s", "6s", "7s", "W", "W"],
                ["1m", "1m", "1p", "1p", "2p", "2p", "3p", "3p", "4p", "4p", "5p", "5p", "N"],
            ],
        },
        {"type": "tsumo", "actor": 0, "pai": "N"},
        {"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False},
        {"type": "ryukyoku", "reason": "sanchahou", "deltas": [0, 0, 0, 0]},
        {"type": "end_game"},
    ]
    replay_path = tmp_path / "triple_ron.jsonl"
    replay_path.write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )
    cfg = ModelConfig(preset="tiny", channels=32, num_blocks=2, num_attn_layers=1, attn_heads=4)
    agent = NeuralAgent(RiichiResNet(cfg), device="cpu")
    report = analyze_replay(
        replay_path=replay_path,
        seat=1,
        agent=agent,
        input_format="mjai",
        rule_preset="tenhou",
    )
    assert all(
        not (r.decision_phase == "claim_response" and r.played_action == "PASS")
        for r in report.reviews
    )
