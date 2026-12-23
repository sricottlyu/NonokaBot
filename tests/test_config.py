"""配置文件加载单元测试。"""

from __future__ import annotations

from pathlib import Path

from nonoka_bot.config import (
    load_eval_config,
    load_model_config,
    load_train_config,
)


def test_load_model_presets() -> None:
    small = load_model_config(Path("configs/model_small.yaml"))
    base = load_model_config(Path("configs/model_base.yaml"))
    large = load_model_config(Path("configs/model_large.yaml"))

    assert (small.in_channels, small.num_actions, small.channels, small.num_blocks) == (
        146,
        84,
        128,
        8,
    )
    assert (base.channels, base.num_blocks, base.num_attn_layers, base.attn_heads) == (
        256,
        16,
        2,
        8,
    )
    assert (large.channels, large.num_blocks, large.num_attn_layers, large.attn_heads) == (
        384,
        24,
        2,
        8,
    )


def test_load_train_tiers() -> None:
    t0 = load_train_config(Path("configs/train_tier0.yaml"))
    t1 = load_train_config(Path("configs/train_tier1.yaml"))
    t2 = load_train_config(Path("configs/train_tier2.yaml"))

    assert t0.batch_size == 256
    assert t0.ring_buffer_size == 4096
    assert t0.precision == "fp16"

    assert t1.batch_size == 1024
    assert t1.chunk_size_games == 2000
    assert t1.ring_buffer_size == 16384
    assert t1.precision == "bf16"

    assert t2.ring_buffer_size == 65536
    assert t2.target_samples_per_sec_min >= 2778.0


def test_default_eval_config() -> None:
    cfg = load_eval_config()
    assert cfg.num_seeds == 100
    assert cfg.mode == "1v3"
    assert cfg.rank_points == (90.0, 45.0, 0.0, -135.0)
