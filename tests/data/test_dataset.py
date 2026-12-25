"""纯内存回放桥接、歧义 PASS 过滤、微块环形缓冲区与绝对吞吐基准测试。"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from riichienv import ActionType, GameRule, RiichiEnv

from nonoka_bot.benchmark import run_throughput_benchmark
from nonoka_bot.data.compact_cache import CompactZstdIterableDataset, write_compact_zstd_shard
from nonoka_bot.data.dataset import MahjongChunkIterableDataset, RingShuffleDataLoader
from nonoka_bot.data.dedup import compute_deal_fingerprint
from nonoka_bot.data.replay_bridge import (
    DesyncCircuitBreakerError,
    iter_game_samples,
)
from nonoka_bot.env.encoder import SpatialFeatureEncoder


def _record_hanchan_events(seed: int) -> list[dict]:
    rng = random.Random(seed)
    env = RiichiEnv(
        game_mode="4p-red-half",
        rule=GameRule.default_tenhou(),
        seed=seed,
        validate_actions=True,
    )
    od = env.reset()
    while not env.done():
        acts = {}
        for pid, obs in od.items():
            legal = obs.legal_actions()
            wins = [a for a in legal if a.action_type in (ActionType.TSUMO, ActionType.RON)]
            riis = [a for a in legal if a.action_type == ActionType.RIICHI]
            if wins:
                acts[pid] = wins[0]
            elif riis:
                acts[pid] = riis[0]
            else:
                acts[pid] = rng.choice(legal)
        od = env.step(acts)
    return list(env.mjai_log)


def _write_games_parquet(path: Path, logs: list[tuple[str, list[dict]]]) -> None:
    rows = [
        {
            "game_id": gid,
            "source": "nanfeng",
            "kyoku_first": 0,
            "aka_flag": True,
            "events": "\n".join(json.dumps(e) for e in evs),
        }
        for gid, evs in logs
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_forced_single_action_steps_filtered_and_legal_target() -> None:
    ev_str = "\n".join(json.dumps(e) for e in _record_hanchan_events(seed=1))
    enc = SpatialFeatureEncoder()
    samples = list(iter_game_samples(ev_str, enc, game_id="g1"))
    assert len(samples) > 20
    for idx, s in enumerate(samples):
        assert s.features.shape == (146, 34)
        assert s.features.dtype == np.float16
        assert s.legal_mask.shape == (84,)
        assert s.legal_mask.dtype == np.bool_
        assert int(s.legal_mask.sum()) > 1
        assert bool(s.legal_mask[s.target_action]) is True
        assert 0 <= s.final_rank <= 3
        assert s.sample_id == ("g1", idx)


def test_censored_pass_excluded_when_pon_overrides_chi_while_clear_pass_kept() -> None:
    """当 seat 1 可吃但被 seat 2 碰压过时，绝不为 seat 1 生成有歧义的 PASS 标签；
    无人鸣牌正常进入下一摸时，为可吃/可碰玩家生成明确的 PASS 标签。
    """
    base_tehais = [
        ["5m", "1m", "2m", "3m", "4m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
        ["4m", "6m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s"],
        ["5m", "5m", "1s", "2s", "3s", "4s", "6s", "7s", "8s", "9s", "E", "S", "W"],
        ["1m", "2m", "3m", "7p", "8p", "9p", "1z", "2z", "3z", "4z", "5z", "6z", "7z"],
    ]
    # 修正 seat 3 合法字牌表示
    base_tehais[3] = ["1m", "2m", "3m", "7p", "8p", "9p", "E", "E", "S", "S", "W", "W", "N"]

    # 场景 A：seat 0 打 5m，seat 1 可嵌吃 5m，但被 seat 2 碰 5m 压过
    events_overridden = [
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
            "tehais": base_tehais,
        },
        {"type": "tsumo", "actor": 0, "pai": "N"},
        {"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": False},
        {"type": "pon", "actor": 2, "target": 0, "pai": "5m", "consumed": ["5m", "5m"]},
        {"type": "dahai", "actor": 2, "pai": "W", "tsumogiri": False},
        {"type": "hora", "actor": 2, "target": 2, "deltas": [-2000, -2000, 6000, -2000]},
        {"type": "end_game"},
    ]
    enc = SpatialFeatureEncoder()
    s_over = list(
        iter_game_samples("\n".join(json.dumps(e) for e in events_overridden), enc, game_id="over")
    )
    # 仅允许出现 seat 0 切牌与 seat 2 的 pon（动作 ID=44），绝不允许出现任何 PASS(83)
    assert all(s.target_action != 83 for s in s_over)
    assert any(s.target_action == 44 for s in s_over)

    # 场景 B：无人碰，seat 0 打 5m 后正常进入 seat 1 摸牌 -> 为 seat 1 产生明确 PASS(83)
    tehais_clear = [list(h) for h in base_tehais]
    tehais_clear[2] = ["7m", "8m", "1s", "2s", "3s", "4s", "6s", "7s", "8s", "9s", "E", "S", "W"]
    events_clear = [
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
            "tehais": tehais_clear,
        },
        {"type": "tsumo", "actor": 0, "pai": "N"},
        {"type": "dahai", "actor": 0, "pai": "5m", "tsumogiri": False},
        {"type": "tsumo", "actor": 1, "pai": "C"},
        {"type": "dahai", "actor": 1, "pai": "C", "tsumogiri": True},
        {"type": "hora", "actor": 1, "target": 1, "deltas": [-2000, 6000, -2000, -2000]},
        {"type": "end_game"},
    ]
    s_clear = list(
        iter_game_samples("\n".join(json.dumps(e) for e in events_clear), enc, game_id="clear")
    )
    assert any(s.target_action == 83 for s in s_clear)


def test_fingerprint_exclusion_blocks_differing_game_id_duplicate(tmp_path: Path) -> None:
    log0 = _record_hanchan_events(seed=2)
    log1 = _record_hanchan_events(seed=3)
    shard = tmp_path / "s.parquet"
    _write_games_parquet(shard, [("g0_dup_hash", log0), ("g1_keep", log1)])

    fp0 = compute_deal_fingerprint("\n".join(json.dumps(e) for e in log0))
    ds = MahjongChunkIterableDataset(
        parquet_paths=[shard],
        exclude_game_ids={"some_other_game_id"},
        exclude_fingerprints={fp0},
        chunk_size_games=10,
    )
    chunks = list(ds.iter_chunks())
    assert len(chunks) == 1
    _, _, sample_iter = chunks[0]
    samples = list(sample_iter)
    assert samples
    assert all(s.sample_id[0] == "g1_keep" for s in samples)


def test_desync_circuit_breaker_triggers_above_one_percent(tmp_path: Path) -> None:
    shard = tmp_path / "bad.parquet"
    bad_rows = [
        {
            "game_id": f"bad_{i}",
            "source": "nanfeng",
            "kyoku_first": 0,
            "aka_flag": True,
            # 包含合法的 start_kyoku 但缺少 end_game，触发 ReplayDesyncError 失步统计
            "events": "\n".join(
                [
                    json.dumps({"type": "start_game"}),
                    json.dumps(
                        {
                            "type": "start_kyoku",
                            "bakaze": "E",
                            "kyoku": 1,
                            "honba": 0,
                            "kyotaku": 0,
                            "oya": 0,
                            "scores": [25000, 25000, 25000, 25000],
                            "dora_marker": "1m",
                            "tehais": [
                                [
                                    f"{(i % 9) + 1}m",
                                    f"{(i // 9) + 1}p",
                                ]
                                + ["2m"] * 11,
                                ["1p"] * 13,
                                ["1s"] * 13,
                                ["E"] * 13,
                            ],
                        }
                    ),
                ]
            ),
        }
        for i in range(15)
    ]
    pq.write_table(pa.Table.from_pylist(bad_rows), shard)
    ds = MahjongChunkIterableDataset(
        parquet_paths=[shard],
        chunk_size_games=20,
        desync_abort_ratio=0.01,
        min_games_for_abort=10,
    )
    with pytest.raises(DesyncCircuitBreakerError):
        for _, _, sample_iter in ds.iter_chunks():
            list(sample_iter)


def test_micro_chunk_ring_shuffle_exact_once_across_resume(tmp_path: Path) -> None:
    logs = [(f"g_{s}", _record_hanchan_events(seed=10 + s)) for s in range(4)]
    shard = tmp_path / "s.parquet"
    _write_games_parquet(shard, logs)

    # 先直接从原始回放桥接收集真实全量 sample_id，作为零漏样真值基准
    enc = SpatialFeatureEncoder()
    expected_ids: set[tuple[str, int]] = set()
    for gid, evs in logs:
        ev_str = "\n".join(json.dumps(e) for e in evs)
        for s in iter_game_samples(ev_str, enc, game_id=gid):
            expected_ids.add(s.sample_id)

    # 连续跑完 2 个微块（每块 2 局，按小批次懒解码）
    ds_cont = MahjongChunkIterableDataset([shard], chunk_size_games=2, decode_batch_games=1)
    loader_cont = RingShuffleDataLoader(ds_cont, batch_size=32, buffer_size=128, seed=7)
    cont_ids: list[tuple[str, int]] = []
    for batch in loader_cont:
        cont_ids.extend(batch.sample_ids)
    assert len(cont_ids) == len(set(cont_ids)) == len(expected_ids)
    assert set(cont_ids) == expected_ids
    assert loader_cont.completed_chunk_cursor() == (0, 2)

    # 模拟第 1 个微块完成后中断，再从 completed_chunk_cursor 恢复跑完第 2 个微块
    ds_part1 = MahjongChunkIterableDataset(
        [shard], chunk_size_games=2, start_chunk=(0, 0), decode_batch_games=1
    )
    loader_part1 = RingShuffleDataLoader(ds_part1, batch_size=32, buffer_size=128, seed=7)
    resume_ids: list[tuple[str, int]] = []
    saved_cursor = (0, 0)
    for batch in loader_part1:
        resume_ids.extend(batch.sample_ids)
        if batch.chunk_complete:
            saved_cursor = batch.completed_chunk_cursor
            break
    assert saved_cursor == (0, 1)

    ds_part2 = MahjongChunkIterableDataset(
        [shard], chunk_size_games=2, start_chunk=saved_cursor, decode_batch_games=1
    )
    loader_part2 = RingShuffleDataLoader(ds_part2, batch_size=32, buffer_size=128, seed=7)
    for batch in loader_part2:
        resume_ids.extend(batch.sample_ids)

    # 精确一次校验：相对原始 sample_id 真值零漏样、零重复
    assert len(resume_ids) == len(set(resume_ids)) == len(expected_ids)
    assert set(resume_ids) == expected_ids


def test_ring_shuffle_no_tail_sample_drop_across_sizes(tmp_path: Path) -> None:
    """复现并回归测试旧版环形缓冲在微块末尾漏掉 1 条样本的缺陷。"""
    logs = [(f"tail_{s}", _record_hanchan_events(seed=30 + s)) for s in range(2)]
    shard = tmp_path / "tail.parquet"
    _write_games_parquet(shard, logs)

    enc = SpatialFeatureEncoder()
    expected_ids = {
        s.sample_id
        for gid, evs in logs
        for s in iter_game_samples("\n".join(json.dumps(e) for e in evs), enc, game_id=gid)
    }
    assert len(expected_ids) > 17

    ds = MahjongChunkIterableDataset([shard], chunk_size_games=2, decode_batch_games=1)
    loader = RingShuffleDataLoader(ds, batch_size=8, buffer_size=17, seed=11)
    got_ids: list[tuple[str, int]] = []
    for batch in loader:
        got_ids.extend(batch.sample_ids)
    assert len(got_ids) == len(set(got_ids)) == len(expected_ids)
    assert set(got_ids) == expected_ids


def test_zstd_compact_cache_bit_exact_roundtrip(tmp_path: Path) -> None:
    ev_str = "\n".join(json.dumps(e) for e in _record_hanchan_events(seed=4))
    samples = list(iter_game_samples(ev_str, SpatialFeatureEncoder(), game_id="g4"))[:20]
    cache_path = tmp_path / "cache.zst"
    n_written = write_compact_zstd_shard(samples, cache_path)
    assert n_written == len(samples)

    loaded = list(CompactZstdIterableDataset([cache_path]))
    assert len(loaded) == len(samples)
    for orig, got in zip(samples, loaded, strict=True):
        assert np.array_equal(orig.features, got.features)
        assert np.array_equal(orig.legal_mask, got.legal_mask)
        assert orig.target_action == got.target_action
        assert orig.final_rank == got.final_rank
        assert orig.sample_id == got.sample_id

    # 验证通过 RingShuffleDataLoader 多态读取缓存分片且零漏样
    loader = RingShuffleDataLoader(
        CompactZstdIterableDataset([cache_path]), batch_size=6, buffer_size=9, seed=3
    )
    got_ids = [sid for batch in loader for sid in batch.sample_ids]
    assert set(got_ids) == {s.sample_id for s in samples}
    assert len(got_ids) == len(samples)


def test_throughput_benchmark_returns_absolute_and_ratio_metrics(tmp_path: Path) -> None:
    logs = [(f"g_{s}", _record_hanchan_events(seed=20 + s)) for s in range(2)]
    shard = tmp_path / "b.parquet"
    _write_games_parquet(shard, logs)
    ds = MahjongChunkIterableDataset([shard], chunk_size_games=2)
    loader = RingShuffleDataLoader(ds, batch_size=16, buffer_size=64, seed=1)

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv1d(146, 8, kernel_size=1)
            self.policy = torch.nn.Linear(8 * 34, 84)
            self.value = torch.nn.Linear(8 * 34, 4)

        def forward(
            self, x: torch.Tensor, legal_mask: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.conv(x).flatten(1)
            return self.policy(h), self.value(h)

    model = TinyModel()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    metrics = run_throughput_benchmark(
        loader, model, opt, torch.device("cpu"), duration_sec=0.5, target_samples=1_000_000
    )
    assert metrics["data_samples_per_sec"] > 0
    assert metrics["effective_train_samples_per_sec"] > 0
    assert metrics["data_to_gpu_ratio"] > 0
    assert metrics["projected_hours_for_target"] > 0


def test_process_pool_matches_sequential_sample_ids(tmp_path: Path) -> None:
    """多进程解码（num_workers=2）必须与单进程产出完全一致的 sample_id 集合。"""
    logs = [(f"mp_{s}", _record_hanchan_events(seed=40 + s)) for s in range(4)]
    shard = tmp_path / "mp.parquet"
    _write_games_parquet(shard, logs)

    ds_seq = MahjongChunkIterableDataset([shard], chunk_size_games=2, num_workers=0)
    ds_mp = MahjongChunkIterableDataset([shard], chunk_size_games=2, num_workers=2)
    ids_seq = [s.sample_id for _, _, it in ds_seq.iter_chunks() for s in it]
    ids_mp = [s.sample_id for _, _, it in ds_mp.iter_chunks() for s in it]
    assert len(ids_seq) == len(set(ids_seq))
    assert len(ids_mp) == len(set(ids_mp))
    assert set(ids_mp) == set(ids_seq)


def test_ring_shuffle_prefetch_matches_sync_and_clean_early_exit(tmp_path: Path) -> None:
    """后台异步预取必须与同步模式产出完全一致，且提前中断时不阻塞退出。"""
    logs = [(f"pf_{s}", _record_hanchan_events(seed=50 + s)) for s in range(4)]
    shard = tmp_path / "pf.parquet"
    _write_games_parquet(shard, logs)

    ds_sync = MahjongChunkIterableDataset([shard], chunk_size_games=2, num_workers=0)
    ld_sync = RingShuffleDataLoader(
        ds_sync, batch_size=32, buffer_size=128, seed=9, prefetch_batches=0
    )
    sync_ids = [sid for b in ld_sync for sid in b.sample_ids]

    ds_pf = MahjongChunkIterableDataset([shard], chunk_size_games=2, num_workers=0)
    ld_pf = RingShuffleDataLoader(
        ds_pf, batch_size=32, buffer_size=128, seed=9, prefetch_batches=3
    )
    pf_ids = [sid for b in ld_pf for sid in b.sample_ids]
    assert pf_ids == sync_ids
    assert ld_pf.completed_chunk_cursor() == ld_sync.completed_chunk_cursor() == (0, 2)

    # 模拟提前在首个微块边界 break，确认生产者线程能迅速干净退出
    ds_early = MahjongChunkIterableDataset([shard], chunk_size_games=2, num_workers=0)
    ld_early = RingShuffleDataLoader(
        ds_early, batch_size=32, buffer_size=128, seed=9, prefetch_batches=3
    )
    early_cursor = (0, 0)
    for b in ld_early:
        if b.chunk_complete:
            early_cursor = b.completed_chunk_cursor
            break
    assert early_cursor == (0, 1)


def test_cross_shard_resume_preserves_dedup_and_chunk_alignment(tmp_path: Path) -> None:
    """跨分片续训时必须预热前置分片指纹，确保跨分片重复局不重复训练且块游标精确对齐。"""
    logs = [_record_hanchan_events(seed=60 + i) for i in range(5)]
    log0, log1, log2, log3, log4 = logs

    shard0 = tmp_path / "shard0.parquet"
    shard1 = tmp_path / "shard1.parquet"
    _write_games_parquet(shard0, [("g0", log0), ("g1", log1)])
    # 在微块 (1, 1) 边界前后均埋入跨分片同局异 ID 重复牌谱
    _write_games_parquet(
        shard1,
        [
            ("g0_dup", log0),
            ("g2", log2),
            ("g3", log3),
            ("g1_dup", log1),
            ("g4", log4),
        ],
    )

    ds_cont = MahjongChunkIterableDataset([shard0, shard1], chunk_size_games=2, start_chunk=(0, 0))
    cont_chunks: dict[tuple[int, int], set[tuple[str, int]]] = {}
    all_cont_gids: set[str] = set()
    for shard_idx, chunk_idx, sample_iter in ds_cont.iter_chunks():
        sids = {s.sample_id for s in sample_iter}
        cont_chunks[(shard_idx, chunk_idx)] = sids
        all_cont_gids.update(gid for gid, _ in sids)

    assert sorted(cont_chunks.keys()) == [(0, 0), (1, 0), (1, 1)]
    assert all_cont_gids == {"g0", "g1", "g2", "g3", "g4"}
    assert {gid for gid, _ in cont_chunks[(1, 1)]} == {"g4"}

    ds_resumed = MahjongChunkIterableDataset(
        [shard0, shard1], chunk_size_games=2, start_chunk=(1, 1)
    )
    resumed_chunks = {
        (shard_idx, chunk_idx): {s.sample_id for s in sample_iter}
        for shard_idx, chunk_idx, sample_iter in ds_resumed.iter_chunks()
    }
    assert sorted(resumed_chunks.keys()) == [(1, 1)]
    assert resumed_chunks[(1, 1)] == cont_chunks[(1, 1)]
    assert {gid for gid, _ in resumed_chunks[(1, 1)]} == {"g4"}


def test_v2_zstd_cache_and_multiprocess_parity(tmp_path: Path) -> None:
    """验证 174 通道 v2 特征在 zstd 缓存动态反推及多进程解码下完全一致。"""
    logs = [(f"v2mp_{s}", _record_hanchan_events(seed=80 + s)) for s in range(2)]
    shard = tmp_path / "v2.parquet"
    _write_games_parquet(shard, logs)

    ds_seq = MahjongChunkIterableDataset(
        [shard], chunk_size_games=2, num_workers=0, feature_version="v2"
    )
    samples_seq = [s for _, _, it in ds_seq.iter_chunks() for s in it]
    assert samples_seq
    assert all(s.features.shape == (174, 34) for s in samples_seq)

    ds_mp = MahjongChunkIterableDataset(
        [shard], chunk_size_games=2, num_workers=2, feature_version="v2"
    )
    ids_mp = {s.sample_id for _, _, it in ds_mp.iter_chunks() for s in it}
    assert ids_mp == {s.sample_id for s in samples_seq}

    cache_path = tmp_path / "v2_cache.zst"
    n_written = write_compact_zstd_shard(samples_seq[:16], cache_path)
    assert n_written == 16
    loaded = list(CompactZstdIterableDataset([cache_path]))
    assert len(loaded) == 16
    for orig, got in zip(samples_seq[:16], loaded, strict=True):
        assert got.features.shape == (174, 34)
        assert np.array_equal(orig.features, got.features)
        assert np.array_equal(orig.legal_mask, got.legal_mask)
        assert orig.sample_id == got.sample_id
