"""nonoka 统一 CLI 单元测试（覆盖全部子命令帮助页与端到端冒烟）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nonoka_bot.cli import main
from nonoka_bot.config import ModelConfig
from nonoka_bot.models.riichi_resnet import RiichiResNet
from nonoka_bot.training.checkpoint import save_checkpoint_atomic


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["download", "--help"],
        ["benchmark", "--help"],
        ["train", "--help"],
        ["eval", "--help"],
        ["analyze", "--help"],
        ["mjai-bot", "--help"],
    ],
)
def test_cli_help_exits_zero(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    assert exc_info.value.code == 0


def test_cli_eval_and_analyze_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sample_log = tmp_path / "sample.jsonl"
    rc_eval = main(
        [
            "eval",
            "--opponent",
            "random",
            "--seeds",
            "1",
            "--mode",
            "1v3",
            "--save-sample-log",
            str(sample_log),
            "--device",
            "cpu",
        ]
    )
    assert rc_eval == 0
    assert sample_log.exists()
    out_eval = json.loads(capsys.readouterr().out)
    assert out_eval["num_games"] == 4

    cfg = ModelConfig(preset="tiny", channels=32, num_blocks=2, num_attn_layers=1, attn_heads=4)
    model = RiichiResNet(cfg)
    ckpt_path = tmp_path / "tiny.pt"
    save_checkpoint_atomic(
        ckpt_path,
        {"model_state": model.state_dict(), "model_cfg": cfg.__dict__, "global_step": 1},
    )

    md_path = tmp_path / "review.md"
    json_path = tmp_path / "review.json"
    rc_an = main(
        [
            "analyze",
            "--replay",
            str(sample_log),
            "--seat",
            "0",
            "--checkpoint",
            str(ckpt_path),
            "--output-md",
            str(md_path),
            "--output-json",
            str(json_path),
            "--device",
            "cpu",
        ]
    )
    assert rc_an == 0
    assert md_path.exists() and json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "恶手" not in md_text
