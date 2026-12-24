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
        ["cache", "--help"],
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


def test_cli_cache_and_compact_benchmark_smoke(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    sample_log = tmp_path / "g.jsonl"
    rc_ev = main(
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
    assert rc_ev == 0

    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "game_id": "g0",
                    "source": "nanfeng",
                    "kyoku_first": 0,
                    "aka_flag": True,
                    "events": sample_log.read_text(encoding="utf-8"),
                }
            ]
        ),
        pq_dir / "tenhou-00000.parquet",
    )

    cache_dir = tmp_path / "cache"
    rc_cache = main(
        [
            "cache",
            "--data-dir",
            str(pq_dir),
            "--out-dir",
            str(cache_dir),
            "--chunk-size-games",
            "10",
            "--num-workers",
            "0",
        ]
    )
    assert rc_cache == 0
    assert list(cache_dir.glob("*.zst"))

    m_cfg = tmp_path / "m.yaml"
    m_cfg.write_text(
        yaml.safe_dump(
            {
                "preset": "tiny",
                "channels": 32,
                "num_blocks": 2,
                "num_attn_layers": 1,
                "attn_heads": 4,
            }
        ),
        encoding="utf-8",
    )
    t_cfg = tmp_path / "t.yaml"
    t_cfg.write_text(
        yaml.safe_dump(
            {
                "tier": "smoke",
                "batch_size": 16,
                "ring_buffer_size": 32,
                "precision": "fp32",
                "use_compact_cache": True,
            }
        ),
        encoding="utf-8",
    )
    rc_bm = main(
        [
            "benchmark",
            "--data-dir",
            str(cache_dir),
            "--model-config",
            str(m_cfg),
            "--train-config",
            str(t_cfg),
            "--duration",
            "0.5",
            "--device",
            "cpu",
        ]
    )
    assert rc_bm == 0


def test_cli_parses_tier2_flags() -> None:
    from nonoka_bot.cli import build_parser

    parser = build_parser()
    bm_args = parser.parse_args(
        ["benchmark", "--data-dir", "data", "--compile", "--reverse-shards"]
    )
    assert bm_args.compile is True
    assert bm_args.reverse_shards is True

    tr_args = parser.parse_args(
        [
            "train",
            "--data-dir",
            "data",
            "--model-config",
            "configs/model_large.yaml",
            "--train-config",
            "configs/train_tier2.yaml",
            "--compile",
            "--reverse-shards",
            "--total-steps",
            "1234",
        ]
    )
    assert tr_args.compile is True
    assert tr_args.reverse_shards is True
    assert tr_args.total_steps == 1234
