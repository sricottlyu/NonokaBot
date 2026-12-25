"""原子存档防损坏与微块精确一次恢复（Sample-ID 集合校验）单元测试。"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from riichienv import GameRule, RiichiEnv

from nonoka_bot.config import ModelConfig, TrainConfig
from nonoka_bot.data.dataset import MahjongChunkIterableDataset, RingShuffleDataLoader
from nonoka_bot.models.riichi_resnet import RiichiResNet
from nonoka_bot.training.checkpoint import load_checkpoint, save_checkpoint_atomic
from nonoka_bot.training.trainer import Trainer


def _tiny_model_cfg() -> ModelConfig:
    return ModelConfig(
        preset="tiny",
        in_channels=146,
        num_actions=84,
        channels=32,
        num_blocks=2,
        num_attn_layers=1,
        attn_heads=4,
        dropout=0.0,
    )


def _tiny_train_cfg() -> TrainConfig:
    return TrainConfig(
        tier="test",
        batch_size=32,
        lr=1e-3,
        total_steps=2000,
        chunk_size_games=2,
        ring_buffer_size=128,
        num_workers=0,
        precision="fp32",
        val_interval_steps=99999,
    )


def _make_parquet(path: Path, seeds: list[int]) -> None:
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
                "game_id": f"game_{s}",
                "source": "nanfeng",
                "kyoku_first": 0,
                "aka_flag": True,
                "events": "\n".join(json.dumps(e) for e in env.mjai_log),
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_atomic_save_preserves_previous_checkpoint_on_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = tmp_path / "latest.pt"
    save_checkpoint_atomic(ckpt, {"global_step": 10, "tag": "good"})

    def _boom(src: str | Path, dst: str | Path) -> None:
        raise RuntimeError("模拟 Colab 写盘中断")

    monkeypatch.setattr("nonoka_bot.training.checkpoint.os.replace", _boom)
    with pytest.raises(RuntimeError):
        save_checkpoint_atomic(ckpt, {"global_step": 99, "tag": "broken"})

    recovered = load_checkpoint(ckpt)
    assert recovered["global_step"] == 10
    assert recovered["tag"] == "good"


def test_resume_auto_exact_once_sample_ids_and_tensorboard(tmp_path: Path) -> None:
    shard = tmp_path / "train.parquet"
    _make_parquet(shard, [1, 2, 3, 4])
    val_shard = tmp_path / "val.parquet"
    _make_parquet(val_shard, [5])

    val_ds = MahjongChunkIterableDataset([val_shard], chunk_size_games=1)
    val_batches = list(RingShuffleDataLoader(val_ds, batch_size=32, buffer_size=64, seed=1))

    # 1. 连续跑完 2 个微块，记录精确参与梯度更新的 (game_id, step_idx) 集合
    m_cont = RiichiResNet(_tiny_model_cfg())
    t_cont = Trainer(
        m_cont,
        _tiny_train_cfg(),
        save_dir=tmp_path / "cont_ckpt",
        log_dir=tmp_path / "cont_tb",
        device="cpu",
    )
    ds_cont = MahjongChunkIterableDataset([shard], chunk_size_games=2)
    ld_cont = RingShuffleDataLoader(ds_cont, batch_size=32, buffer_size=128, seed=7)
    cont_ids: list[tuple[str, int]] = []
    t_cont.fit(
        ld_cont,
        val_loader=val_batches,
        resume="none",
        on_batch_callback=lambda b: cont_ids.extend(b.sample_ids),
    )

    # 2. 跑完第 1 个微块后中断，再用 restore_if_available("auto") 恢复跑完第 2 个微块
    save_dir = tmp_path / "res_ckpt"
    log_dir = tmp_path / "res_tb"
    m1 = RiichiResNet(_tiny_model_cfg())
    t1 = Trainer(m1, _tiny_train_cfg(), save_dir=save_dir, log_dir=log_dir, device="cpu")
    ds1 = MahjongChunkIterableDataset([shard], chunk_size_games=2, start_chunk=(0, 0))
    ld1 = RingShuffleDataLoader(ds1, batch_size=32, buffer_size=128, seed=7)
    resume_ids: list[tuple[str, int]] = []
    t1.fit(
        ld1,
        val_loader=val_batches,
        resume="none",
        on_batch_callback=lambda b: resume_ids.extend(b.sample_ids),
        stop_after_chunks=1,
    )
    assert t1.completed_chunk_cursor == (0, 1)

    m2 = RiichiResNet(_tiny_model_cfg())
    t2 = Trainer(m2, _tiny_train_cfg(), save_dir=save_dir, log_dir=log_dir, device="cpu")
    start_cursor = t2.restore_if_available("auto")
    assert start_cursor == (0, 1)
    ds2 = MahjongChunkIterableDataset([shard], chunk_size_games=2, start_chunk=start_cursor)
    ld2 = RingShuffleDataLoader(ds2, batch_size=32, buffer_size=128, seed=7)
    t2.fit(
        ld2,
        val_loader=val_batches,
        resume="auto",
        on_batch_callback=lambda b: resume_ids.extend(b.sample_ids),
    )

    # 严格精确一次：零漏样、零重复
    assert len(cont_ids) == len(set(cont_ids))
    assert len(resume_ids) == len(set(resume_ids))
    assert set(resume_ids) == set(cont_ids)
    assert t2.completed_chunk_cursor == (0, 2)
    assert (save_dir / "best.pt").exists()
    assert (save_dir / "latest.pt").exists()
    assert list(log_dir.glob("events.out.tfevents.*"))


def test_mid_chunk_stop_keeps_latest_at_boundary_and_writes_final(tmp_path: Path) -> None:
    """停在微块内部时，latest.pt 必须停留在上一完整微块边界，仅单独写入 final.pt。"""
    shard = tmp_path / "mid.parquet"
    _make_parquet(shard, [10, 11, 12, 13])

    save_dir = tmp_path / "mid_ckpt"
    log_dir = tmp_path / "mid_tb"
    # 先跑完第 1 个微块（游标 0->1），再在第 2 个微块内仅跑 1 步（total_steps = chunk1_steps + 1）
    m1 = RiichiResNet(_tiny_model_cfg())
    t1 = Trainer(
        m1,
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="mid-v1",
    )
    ds1 = MahjongChunkIterableDataset([shard], chunk_size_games=2, start_chunk=(0, 0))
    ld1 = RingShuffleDataLoader(ds1, batch_size=32, buffer_size=128, seed=7)
    seen_chunk1: list[tuple[str, int]] = []
    t1.fit(
        ld1,
        resume="none",
        on_batch_callback=lambda b: seen_chunk1.extend(b.sample_ids),
        stop_after_chunks=1,
    )
    assert t1.completed_chunk_cursor == (0, 1)
    steps_after_chunk1 = t1.global_step

    mid_cfg = TrainConfig(
        tier="test",
        batch_size=32,
        lr=1e-3,
        total_steps=steps_after_chunk1 + 1,
        chunk_size_games=2,
        ring_buffer_size=128,
        num_workers=0,
        precision="fp32",
        val_interval_steps=99999,
    )
    m2 = RiichiResNet(_tiny_model_cfg())
    t2 = Trainer(
        m2, mid_cfg, save_dir=save_dir, log_dir=log_dir, device="cpu", manifest_id="mid-v1"
    )
    cur = t2.restore_if_available("auto")
    assert cur == (0, 1)
    ds2 = MahjongChunkIterableDataset([shard], chunk_size_games=2, start_chunk=cur)
    ld2 = RingShuffleDataLoader(ds2, batch_size=32, buffer_size=128, seed=7)
    t2.fit(ld2, resume="auto")

    # 断言 latest.pt 仍精确停在微块边界（step == steps_after_chunk1, cursor == (0, 1)）
    latest_ckpt = load_checkpoint(save_dir / "latest.pt")
    assert latest_ckpt["global_step"] == steps_after_chunk1
    assert tuple(latest_ckpt["completed_chunk_cursor"]) == (0, 1)
    # final.pt 单独保存了停机前最新一步权重
    final_ckpt = load_checkpoint(save_dir / "final.pt")
    assert final_ckpt["global_step"] == steps_after_chunk1 + 1

    # 断言 manifest_id 不一致时拒绝续训
    m_bad = RiichiResNet(_tiny_model_cfg())
    t_bad = Trainer(
        m_bad,
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="different-split",
    )
    with pytest.raises(ValueError, match="manifest_id"):
        t_bad.restore_if_available("auto")

    # 从 latest.pt 恢复跑完第 2 个微块：与全量原始 sample_id 严格零重复零遗漏
    ds_all = MahjongChunkIterableDataset([shard], chunk_size_games=2)
    ld_all = RingShuffleDataLoader(ds_all, batch_size=32, buffer_size=128, seed=7)
    expected_ids = {sid for b in ld_all for sid in b.sample_ids}

    m3 = RiichiResNet(_tiny_model_cfg())
    t3 = Trainer(
        m3,
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="mid-v1",
    )
    cur3 = t3.restore_if_available("auto")
    assert cur3 == (0, 1)
    ds3 = MahjongChunkIterableDataset([shard], chunk_size_games=2, start_chunk=cur3)
    ld3 = RingShuffleDataLoader(ds3, batch_size=32, buffer_size=128, seed=7)
    seen_chunk2: list[tuple[str, int]] = []
    t3.fit(ld3, resume="auto", on_batch_callback=lambda b: seen_chunk2.extend(b.sample_ids))

    combined = seen_chunk1 + seen_chunk2
    assert len(combined) == len(set(combined)) == len(expected_ids)
    assert set(combined) == expected_ids


def test_trainer_checkpoint_keys_have_no_compile_prefix(tmp_path: Path) -> None:
    """确认 Trainer 始终通过 _raw_model 保存权重，键名不含 _orig_mod. 前缀。"""
    model = RiichiResNet(_tiny_model_cfg())
    trainer = Trainer(
        model,
        _tiny_train_cfg(),
        save_dir=tmp_path / "ckpt",
        log_dir=tmp_path / "tb",
        device="cpu",
        compile_model=False,
    )
    payload = trainer._build_checkpoint_payload()
    assert payload["model_state"]
    assert all(not k.startswith("_orig_mod.") for k in payload["model_state"])
    assert trainer._raw_model is model


def test_resume_rejects_mismatched_shard_sequence_and_allows_legacy_ckpt(tmp_path: Path) -> None:
    """续训时若训练分片集合或顺序变化必须报错拦截；兼容无该字段的旧存档。"""
    save_dir = tmp_path / "seq_ckpt"
    log_dir = tmp_path / "seq_tb"
    model = RiichiResNet(_tiny_model_cfg())
    t_orig = Trainer(
        model,
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-1",
        shard_sequence=["tenhou-00015.parquet", "tenhou-00014.parquet"],
    )
    t_orig.completed_chunk_cursor = (0, 3)
    save_checkpoint_atomic(save_dir / "latest.pt", t_orig._build_checkpoint_payload())

    # 顺序互换 -> 拒绝
    t_reordered = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-1",
        shard_sequence=["tenhou-00014.parquet", "tenhou-00015.parquet"],
    )
    with pytest.raises(ValueError, match="分片顺序"):
        t_reordered.restore_if_available("auto")

    # 增减分片 -> 拒绝
    t_extra = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-1",
        shard_sequence=["tenhou-00015.parquet", "tenhou-00014.parquet", "tenhou-00000.parquet"],
    )
    with pytest.raises(ValueError, match="分片顺序"):
        t_extra.restore_if_available("auto")

    # 集合与顺序完全一致 -> 正常恢复
    t_ok = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-1",
        shard_sequence=["tenhou-00015.parquet", "tenhou-00014.parquet"],
    )
    assert t_ok.restore_if_available("auto") == (0, 3)

    # 兼容缺少 shard_sequence 字段的旧存档
    legacy_payload = t_orig._build_checkpoint_payload()
    legacy_payload.pop("shard_sequence", None)
    save_checkpoint_atomic(save_dir / "latest.pt", legacy_payload)
    t_legacy = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-1",
        shard_sequence=["tenhou-00015.parquet", "tenhou-00014.parquet"],
    )
    assert t_legacy.restore_if_available("auto") == (0, 3)


def test_resume_rejects_mismatched_chunk_size_and_allows_legacy_ckpt(tmp_path: Path) -> None:
    """续训时若 chunk_size_games 变化必须报错拦截；兼容无该字段的旧存档。"""
    save_dir = tmp_path / "chunk_ckpt"
    log_dir = tmp_path / "chunk_tb"
    base_cfg = _tiny_train_cfg()  # chunk_size_games=2
    t_orig = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        base_cfg,
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-chunk",
        shard_sequence=["tenhou-00000.parquet"],
    )
    t_orig.completed_chunk_cursor = (0, 3)
    save_checkpoint_atomic(save_dir / "latest.pt", t_orig._build_checkpoint_payload())

    diff_cfg = TrainConfig(
        tier="test",
        batch_size=32,
        lr=1e-3,
        total_steps=2000,
        chunk_size_games=4,
        ring_buffer_size=128,
        num_workers=0,
        precision="fp32",
        val_interval_steps=99999,
    )
    # chunk_size_games 不一致 -> 拒绝
    t_bad = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        diff_cfg,
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-chunk",
        shard_sequence=["tenhou-00000.parquet"],
    )
    with pytest.raises(ValueError, match="chunk_size_games"):
        t_bad.restore_if_available("auto")

    # chunk_size_games 一致 -> 正常恢复
    t_ok = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        base_cfg,
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-chunk",
        shard_sequence=["tenhou-00000.parquet"],
    )
    assert t_ok.restore_if_available("auto") == (0, 3)

    # 兼容缺少 chunk_size_games 字段的旧存档
    legacy_payload = t_orig._build_checkpoint_payload()
    legacy_payload.pop("chunk_size_games", None)
    save_checkpoint_atomic(save_dir / "latest.pt", legacy_payload)
    t_legacy = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        diff_cfg,
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-chunk",
        shard_sequence=["tenhou-00000.parquet"],
    )
    assert t_legacy.restore_if_available("auto") == (0, 3)


def test_resume_preserves_better_best_pt_after_mid_chunk_crash(tmp_path: Path) -> None:
    """微块中断前已写入更优 best.pt 时，恢复后不得将 best_val_policy_loss 回滚为较差值。"""
    save_dir = tmp_path / "best_guard_ckpt"
    log_dir = tmp_path / "best_guard_tb"
    t_orig = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-best",
    )
    t_orig.completed_chunk_cursor = (0, 1)
    t_orig.best_val_policy_loss = 0.85
    save_checkpoint_atomic(save_dir / "latest.pt", t_orig._build_checkpoint_payload())

    # 模拟微块中途刷出的更优 best.pt（尚未到微块结束写入 latest.pt）
    t_orig.best_val_policy_loss = 0.52
    save_checkpoint_atomic(save_dir / "best.pt", t_orig._build_checkpoint_payload())

    t_resume = Trainer(
        RiichiResNet(_tiny_model_cfg()),
        _tiny_train_cfg(),
        save_dir=save_dir,
        log_dir=log_dir,
        device="cpu",
        manifest_id="m-best",
    )
    assert t_resume.restore_if_available("auto") == (0, 1)
    assert t_resume.best_val_policy_loss == pytest.approx(0.52)


def test_ema_adamw_groups_and_load_init_weights(tmp_path: Path) -> None:
    """验证 AdamW 参数分组（Norm/bias/pos_emb 零衰减）、EMA 持久化导出与热启动加载。"""
    import torch

    from nonoka_bot.training.trainer import ModelEMA

    cfg = TrainConfig(
        tier="ema_test",
        batch_size=32,
        lr=1e-3,
        weight_decay=1e-3,
        ema_decay=0.999,
        ema_warmup=True,
        total_steps=2000,
        chunk_size_games=2,
        ring_buffer_size=128,
        num_workers=0,
        precision="fp32",
        val_interval_steps=99999,
    )
    shard = tmp_path / "ema.parquet"
    _make_parquet(shard, [201, 202, 203, 204])
    val_shard = tmp_path / "ema_val.parquet"
    _make_parquet(val_shard, [205])
    val_batches = list(
        RingShuffleDataLoader(
            MahjongChunkIterableDataset([val_shard], chunk_size_games=1),
            batch_size=32,
            buffer_size=64,
            seed=1,
        )
    )

    save_dir = tmp_path / "ema_ckpt"
    log_dir = tmp_path / "ema_tb"
    m1 = RiichiResNet(_tiny_model_cfg())
    t1 = Trainer(m1, cfg, save_dir=save_dir, log_dir=log_dir, device="cpu", manifest_id="m-ema")
    # 断言 AdamW 已拆分为带衰减与零衰减两组
    assert len(t1.optimizer.param_groups) == 2
    wds = sorted(g["weight_decay"] for g in t1.optimizer.param_groups)
    assert wds == [0.0, pytest.approx(1e-3)]
    assert t1.ema is not None
    assert isinstance(t1.ema, ModelEMA)
    assert t1.ema.effective_decay() < 0.999  # warmup 期衰减系数远小于目标值

    ld1 = RingShuffleDataLoader(
        MahjongChunkIterableDataset([shard], chunk_size_games=2),
        batch_size=32,
        buffer_size=128,
        seed=5,
    )
    t1.fit(ld1, val_loader=val_batches, resume="none", stop_after_chunks=1)
    assert t1.ema.num_updates == t1.global_step > 0

    latest_ckpt = load_checkpoint(save_dir / "latest.pt")
    assert latest_ckpt["is_ema"] is False
    assert "ema_state" in latest_ckpt
    assert latest_ckpt["ema_state"]["num_updates"] == t1.global_step

    best_ckpt = load_checkpoint(save_dir / "best.pt")
    assert best_ckpt["is_ema"] is True

    # 恢复训练后 ema.num_updates 必须无缝续接而非清零
    m2 = RiichiResNet(_tiny_model_cfg())
    t2 = Trainer(m2, cfg, save_dir=save_dir, log_dir=log_dir, device="cpu", manifest_id="m-ema")
    assert t2.restore_if_available("auto") == (0, 1)
    assert t2.ema is not None and t2.ema.num_updates == t1.global_step

    # 热启动 load_init_weights：加载权重但保持 global_step=0 且拒绝特征版本错配
    m3 = RiichiResNet(_tiny_model_cfg())
    t3 = Trainer(
        m3, cfg, save_dir=tmp_path / "cd_ckpt", log_dir=tmp_path / "cd_tb", device="cpu"
    )
    t3.load_init_weights(save_dir / "best.pt")
    assert t3.global_step == 0
    assert t3.ema is not None and t3.ema.num_updates == 0
    sample_k = next(iter(best_ckpt["model_state"].keys()))
    assert torch.allclose(t3._raw_model.state_dict()[sample_k], best_ckpt["model_state"][sample_k])

    cfg_v2_m = ModelConfig(
        preset="tiny_v2",
        feature_version="v2",
        in_channels=174,
        channels=32,
        num_blocks=2,
        num_attn_layers=1,
        attn_heads=4,
    )
    t_mismatch = Trainer(
        RiichiResNet(cfg_v2_m),
        cfg,
        save_dir=tmp_path / "mm_ckpt",
        log_dir=tmp_path / "mm_tb",
        device="cpu",
    )
    with pytest.raises(ValueError, match="特征版本"):
        t_mismatch.load_init_weights(save_dir / "best.pt")
