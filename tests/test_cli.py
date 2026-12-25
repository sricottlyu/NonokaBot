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


def test_cli_compact_cache_manifest_validation(tmp_path: Path) -> None:
    """zstd 缓存必须记录并校验冻结划分 manifest_id，防止混入验证/测试集。"""
    import random

    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from riichienv import GameRule, RiichiEnv

    from nonoka_bot.data.compact_cache import CACHE_META_FILENAME, load_cache_metadata
    from nonoka_bot.data.dedup import build_split_manifests, load_manifest_id

    rows = []
    for seed in (101, 102, 103):
        rng = random.Random(seed)
        env = RiichiEnv(
            game_mode="4p-red-half",
            rule=GameRule.default_tenhou(),
            seed=seed,
            validate_actions=True,
        )
        od = env.reset()
        while not env.done():
            acts = {pid: rng.choice(obs.legal_actions()) for pid, obs in od.items()}
            od = env.step(acts)
        rows.append(
            {
                "game_id": f"g_{seed}",
                "source": "nanfeng",
                "kyoku_first": 0,
                "aka_flag": True,
                "events": "\n".join(json.dumps(e) for e in env.mjai_log),
            }
        )

    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    pq_path = pq_dir / "tenhou-00000.parquet"
    pq.write_table(pa.Table.from_pylist(rows), pq_path)

    mdir1 = tmp_path / "manifest1"
    mdir2 = tmp_path / "manifest2"
    build_split_manifests([pq_path], mdir1, val_count=1, test_count=1, seed=1)
    # 确定性构造不同的第二份清单（交换 val/test 指纹并重算 manifest_id），避免小样本随机碰撞
    from nonoka_bot.data.dedup import compute_manifest_id

    mdir2.mkdir()
    v1 = json.loads((mdir1 / "val_manifest.json").read_text(encoding="utf-8"))
    t1 = json.loads((mdir1 / "test_manifest.json").read_text(encoding="utf-8"))
    v2 = dict(v1, fingerprints=t1["fingerprints"], game_ids=t1["game_ids"])
    t2 = dict(t1, fingerprints=v1["fingerprints"], game_ids=v1["game_ids"])
    mid2 = compute_manifest_id(v2["fingerprints"], t2["fingerprints"])
    v2["manifest_id"] = mid2
    t2["manifest_id"] = mid2
    (mdir2 / "val_manifest.json").write_text(json.dumps(v2, indent=2), encoding="utf-8")
    (mdir2 / "test_manifest.json").write_text(json.dumps(t2, indent=2), encoding="utf-8")
    mid1 = load_manifest_id(mdir1)
    assert mid1 and mid1 != load_manifest_id(mdir2)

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
                "num_workers": 0,
            }
        ),
        encoding="utf-8",
    )

    # 1. 未传 --manifest-dir 构建的缓存必须拒绝用于带 --manifest-dir 的训练
    cache_unfiltered = tmp_path / "cache_unfiltered"
    assert (
        main(
            [
                "cache",
                "--data-dir",
                str(pq_dir),
                "--out-dir",
                str(cache_unfiltered),
                "--chunk-size-games",
                "10",
                "--num-workers",
                "0",
            ]
        )
        == 0
    )
    assert (cache_unfiltered / CACHE_META_FILENAME).exists()
    meta_unfiltered = load_cache_metadata(cache_unfiltered)
    assert meta_unfiltered is not None and meta_unfiltered["manifest_id"] == ""
    with pytest.raises(ValueError, match="manifest_id"):
        main(
            [
                "train",
                "--data-dir",
                str(cache_unfiltered),
                "--model-config",
                str(m_cfg),
                "--train-config",
                str(t_cfg),
                "--manifest-dir",
                str(mdir1),
                "--save-dir",
                str(tmp_path / "ckpt_bad1"),
                "--log-dir",
                str(tmp_path / "tb_bad1"),
                "--total-steps",
                "1",
                "--device",
                "cpu",
            ]
        )

    # 2. 携带 --manifest-dir 构建的缓存：错配清单必须拒绝，匹配清单正常训练
    cache_filtered = tmp_path / "cache_filtered"
    assert (
        main(
            [
                "cache",
                "--data-dir",
                str(pq_dir),
                "--out-dir",
                str(cache_filtered),
                "--manifest-dir",
                str(mdir1),
                "--chunk-size-games",
                "10",
                "--num-workers",
                "0",
            ]
        )
        == 0
    )
    meta_filtered = load_cache_metadata(cache_filtered)
    assert meta_filtered is not None and meta_filtered["manifest_id"] == mid1

    with pytest.raises(ValueError, match="manifest_id"):
        main(
            [
                "train",
                "--data-dir",
                str(cache_filtered),
                "--model-config",
                str(m_cfg),
                "--train-config",
                str(t_cfg),
                "--manifest-dir",
                str(mdir2),
                "--save-dir",
                str(tmp_path / "ckpt_bad2"),
                "--log-dir",
                str(tmp_path / "tb_bad2"),
                "--total-steps",
                "1",
                "--device",
                "cpu",
            ]
        )

    assert (
        main(
            [
                "train",
                "--data-dir",
                str(cache_filtered),
                "--model-config",
                str(m_cfg),
                "--train-config",
                str(t_cfg),
                "--manifest-dir",
                str(mdir1),
                "--save-dir",
                str(tmp_path / "ckpt_ok"),
                "--log-dir",
                str(tmp_path / "tb_ok"),
                "--total-steps",
                "1",
                "--device",
                "cpu",
            ]
        )
        == 0
    )


def test_cli_eval_opponent_checkpoint_2v2_smoke(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证 nonoka eval --opponent-checkpoint --mode 2v2 可正常克隆独立席位状态运行。"""
    cfg = ModelConfig(preset="tiny", channels=32, num_blocks=2, num_attn_layers=1, attn_heads=4)
    model = RiichiResNet(cfg)
    ckpt_path = tmp_path / "tiny_2v2.pt"
    save_checkpoint_atomic(
        ckpt_path,
        {"model_state": model.state_dict(), "model_cfg": cfg.__dict__, "global_step": 1},
    )
    rc = main(
        [
            "eval",
            "--checkpoint",
            str(ckpt_path),
            "--opponent-checkpoint",
            str(ckpt_path),
            "--seeds",
            "1",
            "--mode",
            "2v2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "2v2"
    assert out["num_games"] == 2


def test_cli_build_manifest_eval_val_and_init_weights(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """验证 build-manifest、eval-val 跨版本同尺评估以及 train --shards/--init-weights。"""
    import random

    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from riichienv import GameRule, RiichiEnv

    def _make_pq(path: Path, seeds: list[int]) -> None:
        rows = []
        for s in seeds:
            rng = random.Random(s)
            env = RiichiEnv(
                game_mode="4p-red-half",
                rule=GameRule.default_tenhou(),
                seed=s,
                validate_actions=True,
            )
            od = env.reset()
            while not env.done():
                acts = {pid: rng.choice(obs.legal_actions()) for pid, obs in od.items()}
                od = env.step(acts)
            rows.append(
                {
                    "game_id": f"cli_{s}",
                    "source": "nanfeng",
                    "kyoku_first": 0,
                    "aka_flag": True,
                    "events": "\n".join(json.dumps(e) for e in env.mjai_log),
                }
            )
        pq.write_table(pa.Table.from_pylist(rows), path)

    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    _make_pq(data_dir / "tenhou-00000.parquet", [201, 202])
    _make_pq(data_dir / "tenhou-new-00000.parquet", [203, 204])
    mdir = tmp_path / "manifests_v2"

    assert (
        main(
            [
                "build-manifest",
                "--data-dir",
                str(data_dir),
                "--shards",
                "new:0,base:0",
                "--manifest-dir",
                str(mdir),
                "--val-count",
                "1",
                "--test-count",
                "1",
                "--stratified",
                "--export-parquets",
            ]
        )
        == 0
    )
    val_pq = mdir / "val_games.parquet"
    test_pq = mdir / "test_games.parquet"
    assert val_pq.exists() and test_pq.exists()

    # 分别创建 v1 与 v2 模型存档并用 eval-val 对同一 val_games.parquet 评分
    cfg_v1 = ModelConfig(
        preset="tiny_v1",
        feature_version="v1",
        in_channels=146,
        channels=32,
        num_blocks=2,
        num_attn_layers=1,
        attn_heads=4,
    )
    cfg_v2 = ModelConfig(
        preset="tiny_v2",
        feature_version="v2",
        in_channels=174,
        channels=32,
        num_blocks=2,
        num_attn_layers=1,
        attn_heads=4,
        value_dropout=0.2,
    )
    ck_v1 = tmp_path / "v1.pt"
    ck_v2 = tmp_path / "v2.pt"
    save_checkpoint_atomic(
        ck_v1,
        {"model_state": RiichiResNet(cfg_v1).state_dict(), "model_cfg": cfg_v1.__dict__},
    )
    save_checkpoint_atomic(
        ck_v2,
        {"model_state": RiichiResNet(cfg_v2).state_dict(), "model_cfg": cfg_v2.__dict__},
    )
    capsys.readouterr()

    rc1 = main(
        [
            "eval-val",
            "--checkpoint",
            str(ck_v1),
            "--val-parquet",
            str(val_pq),
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc1 == 0
    out_v1 = json.loads(capsys.readouterr().out)
    assert out_v1["feature_version"] == "v1" and out_v1["num_samples"] > 0

    rc2 = main(
        [
            "eval-val",
            "--checkpoint",
            str(ck_v2),
            "--val-parquet",
            str(val_pq),
            "--num-workers",
            "0",
            "--device",
            "cpu",
        ]
    )
    assert rc2 == 0
    out_v2 = json.loads(capsys.readouterr().out)
    assert out_v2["feature_version"] == "v2" and out_v2["num_samples"] == out_v1["num_samples"]

    # 验证 train --shards --init-weights 在无 latest.pt 时热启动成功
    m_cfg = tmp_path / "mv2.yaml"
    m_cfg.write_text(yaml.safe_dump(cfg_v2.__dict__), encoding="utf-8")
    t_cfg = tmp_path / "tv2.yaml"
    t_cfg.write_text(
        yaml.safe_dump(
            {
                "tier": "v2_smoke",
                "batch_size": 16,
                "ring_buffer_size": 32,
                "precision": "fp32",
                "ema_decay": 0.99,
                "value_weight": 0.12,
                "num_workers": 0,
            }
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "train",
                "--data-dir",
                str(data_dir),
                "--shards",
                "new:0,base:0",
                "--model-config",
                str(m_cfg),
                "--train-config",
                str(t_cfg),
                "--manifest-dir",
                str(mdir),
                "--init-weights",
                str(ck_v2),
                "--save-dir",
                str(tmp_path / "cd_ckpt"),
                "--log-dir",
                str(tmp_path / "cd_tb"),
                "--total-steps",
                "1",
                "--device",
                "cpu",
            ]
        )
        == 0
    )


def test_cli_train_rejects_empty_manifest_dir_and_benchmark_auto_target_samples(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """显式传入空 --manifest-dir 必须报错拦截；benchmark 未传目标样本时自动按配置计算。"""
    import random

    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml
    from riichienv import GameRule, RiichiEnv

    rng = random.Random(303)
    env = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=303,
        validate_actions=True,
    )
    od = env.reset()
    while not env.done():
        od = env.step({pid: rng.choice(obs.legal_actions()) for pid, obs in od.items()})

    pq_dir = tmp_path / "pq"
    pq_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "game_id": "bm_auto_0",
                    "source": "nanfeng",
                    "kyoku_first": 0,
                    "aka_flag": True,
                    "events": "\n".join(json.dumps(e) for e in env.mjai_log),
                }
            ]
        ),
        pq_dir / "tenhou-00000.parquet",
    )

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
                "tier": "bm_auto",
                "batch_size": 16,
                "total_steps": 50,
                "ring_buffer_size": 32,
                "precision": "fp32",
                "num_workers": 0,
            }
        ),
        encoding="utf-8",
    )

    empty_manifest_dir = tmp_path / "empty_manifests"
    empty_manifest_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="val_manifest.json"):
        main(
            [
                "train",
                "--data-dir",
                str(pq_dir),
                "--model-config",
                str(m_cfg),
                "--train-config",
                str(t_cfg),
                "--manifest-dir",
                str(empty_manifest_dir),
                "--save-dir",
                str(tmp_path / "ckpt"),
                "--log-dir",
                str(tmp_path / "tb"),
                "--device",
                "cpu",
            ]
        )

    capsys.readouterr()
    rc_bm = main(
        [
            "benchmark",
            "--data-dir",
            str(pq_dir),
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
    raw_out = capsys.readouterr().out.lstrip()
    out_bm, _ = json.JSONDecoder().raw_decode(raw_out)
    assert out_bm["target_samples"] == 800.0
