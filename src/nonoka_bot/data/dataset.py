"""微块（Micro-Chunk）流式数据集与主进程单一环形随机缓冲区。

设计要点：
1. 按互不重叠的固定微块（默认 2,000 局/块）切分每个 Parquet 分片。
2. 仅在主进程内维护单个紧凑 float16 环形缓冲区（避免多 worker 开辟数 GB 内存 OOM）。
3. 仅当一个微块的所有样本完全排出环形缓冲区并用于梯度更新后，才推进
   completed_chunk_cursor，配合原子存档实现严格精确一次（Exact-Once）断点恢复。
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from nonoka_bot.data.dedup import compute_deal_fingerprint, is_valid_game_record
from nonoka_bot.data.replay_bridge import (
    DesyncCircuitBreakerError,
    ReplayDesyncError,
    TrainingSample,
    iter_game_samples,
)
from nonoka_bot.env.encoder import SpatialFeatureEncoder


@dataclass(frozen=True)
class MiniBatch:
    """供给 Trainer 与 Benchmark 的标准批次对象。"""

    features: torch.Tensor
    legal_mask: torch.Tensor
    target_action: torch.Tensor
    final_rank: torch.Tensor
    sample_ids: list[tuple[str, int]]
    chunk_complete: bool
    completed_chunk_cursor: tuple[int, int]


def _decode_game_task(args: tuple[str, str]) -> tuple[list[TrainingSample], bool]:
    """在线程或进程内解码单局样本（Rust 释放 GIL，多线程可高效并发）。"""
    game_id, events_str = args
    enc = SpatialFeatureEncoder()
    try:
        return list(iter_game_samples(events_str, enc, game_id=game_id)), False
    except ReplayDesyncError:
        return [], True


class MahjongChunkIterableDataset:
    """按 (shard_idx, chunk_idx) 顺序产出互不重叠微块样本的流式数据集。"""

    def __init__(
        self,
        parquet_paths: Sequence[Path],
        exclude_game_ids: set[str] | None = None,
        exclude_fingerprints: set[str] | None = None,
        include_fingerprints: set[str] | None = None,
        max_games: int | None = None,
        chunk_size_games: int = 2000,
        start_chunk: tuple[int, int] = (0, 0),
        desync_abort_ratio: float = 0.01,
        min_games_for_abort: int = 10,
        num_workers: int = 0,
    ) -> None:
        self.parquet_paths = [Path(p) for p in parquet_paths]
        self.exclude_game_ids = set(exclude_game_ids or ())
        self.exclude_fingerprints = set(exclude_fingerprints or ())
        self.include_fingerprints = (
            set(include_fingerprints) if include_fingerprints is not None else None
        )
        self.max_games = int(max_games) if max_games is not None else None
        self.chunk_size_games = int(chunk_size_games)
        self.start_chunk = (int(start_chunk[0]), int(start_chunk[1]))
        self.desync_abort_ratio = float(desync_abort_ratio)
        self.min_games_for_abort = int(min_games_for_abort)
        self.num_workers = int(num_workers)

        self.total_games_seen = 0
        self.total_desync_games = 0

    def _check_circuit_breaker(self) -> None:
        if self.total_games_seen < self.min_games_for_abort:
            return
        ratio = self.total_desync_games / max(self.total_games_seen, 1)
        if ratio > self.desync_abort_ratio:
            raise DesyncCircuitBreakerError(
                f"回放失步率 {ratio:.2%} 超过熔断阈值 {self.desync_abort_ratio:.2%} "
                f"({self.total_desync_games}/{self.total_games_seen})"
            )

    def _decode_chunk(self, games: list[tuple[str, str]]) -> list[TrainingSample]:
        samples: list[TrainingSample] = []
        if self.num_workers > 0 and len(games) > 1:
            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                for game_samples, failed in ex.map(_decode_game_task, games):
                    self.total_games_seen += 1
                    if failed:
                        self.total_desync_games += 1
                    else:
                        samples.extend(game_samples)
        else:
            enc = SpatialFeatureEncoder()
            for gid, ev_str in games:
                self.total_games_seen += 1
                try:
                    samples.extend(iter_game_samples(ev_str, enc, game_id=gid))
                except ReplayDesyncError:
                    self.total_desync_games += 1
        self._check_circuit_breaker()
        return samples

    def iter_chunks(self) -> Iterator[tuple[int, int, list[TrainingSample]]]:
        """依次产出 (shard_idx, chunk_idx, samples)。"""
        seen_fps: set[str] = set(self.exclude_fingerprints)
        start_shard, start_chunk_idx = self.start_chunk
        accepted_games = 0

        for shard_idx, pq_path in enumerate(self.parquet_paths):
            if shard_idx < start_shard:
                continue
            pf = pq.ParquetFile(pq_path)
            chunk_idx = 0
            buffer_games: list[tuple[str, str]] = []

            for batch in pf.iter_batches(
                batch_size=512,
                columns=["game_id", "source", "kyoku_first", "aka_flag", "events"],
            ):
                gids = batch.column("game_id").to_pylist()
                srcs = batch.column("source").to_pylist()
                kfs = batch.column("kyoku_first").to_pylist()
                akas = batch.column("aka_flag").to_pylist()
                evs = batch.column("events").to_pylist()

                for gid, src, kf, aka, ev_str in zip(gids, srcs, kfs, akas, evs, strict=True):
                    gid_s = str(gid)
                    if gid_s in self.exclude_game_ids:
                        continue
                    rec = {"source": src, "kyoku_first": kf, "aka_flag": aka}
                    if not is_valid_game_record(rec):
                        continue
                    try:
                        fp = compute_deal_fingerprint(ev_str)
                    except ValueError:
                        # 无法解析东一局发牌的损坏记录也计入失步熔断统计
                        self.total_games_seen += 1
                        self.total_desync_games += 1
                        self._check_circuit_breaker()
                        continue
                    if fp in seen_fps:
                        continue
                    if (
                        self.include_fingerprints is not None
                        and fp not in self.include_fingerprints
                    ):
                        continue
                    seen_fps.add(fp)
                    buffer_games.append((gid_s, ev_str))
                    accepted_games += 1

                    if len(buffer_games) >= self.chunk_size_games:
                        if shard_idx == start_shard and chunk_idx < start_chunk_idx:
                            buffer_games.clear()
                            chunk_idx += 1
                            continue
                        samples = self._decode_chunk(buffer_games)
                        buffer_games.clear()
                        yield shard_idx, chunk_idx, samples
                        chunk_idx += 1

                    if self.max_games is not None and accepted_games >= self.max_games:
                        if buffer_games and not (
                            shard_idx == start_shard and chunk_idx < start_chunk_idx
                        ):
                            samples = self._decode_chunk(buffer_games)
                            buffer_games.clear()
                            yield shard_idx, chunk_idx, samples
                        return

            if buffer_games:
                if not (shard_idx == start_shard and chunk_idx < start_chunk_idx):
                    samples = self._decode_chunk(buffer_games)
                    yield shard_idx, chunk_idx, samples


class RingShuffleDataLoader:
    """主进程单一紧凑 float16 环形缓冲区加载器（按微块精确一次排空）。"""

    def __init__(
        self,
        dataset: MahjongChunkIterableDataset,
        batch_size: int,
        buffer_size: int = 16384,
        seed: int = 2026,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.seed = int(seed)
        self._completed_cursor: tuple[int, int] = dataset.start_chunk

    def completed_chunk_cursor(self) -> tuple[int, int]:
        """返回已完成并完全排空的下一个微块游标 (shard_idx, next_chunk_idx)。"""
        return self._completed_cursor

    def _pack_batch(
        self,
        items: list[TrainingSample],
        *,
        chunk_complete: bool,
        cursor: tuple[int, int],
    ) -> MiniBatch:
        feats = np.stack([it.features for it in items], axis=0)
        masks = np.stack([it.legal_mask for it in items], axis=0)
        actions = np.asarray([it.target_action for it in items], dtype=np.int64)
        ranks = np.asarray([it.final_rank for it in items], dtype=np.int64)
        sids = [it.sample_id for it in items]
        return MiniBatch(
            features=torch.from_numpy(feats),
            legal_mask=torch.from_numpy(masks),
            target_action=torch.from_numpy(actions),
            final_rank=torch.from_numpy(ranks),
            sample_ids=sids,
            chunk_complete=chunk_complete,
            completed_chunk_cursor=cursor,
        )

    def __iter__(self) -> Iterator[MiniBatch]:
        for shard_idx, chunk_idx, samples in self.dataset.iter_chunks():
            next_cursor = (shard_idx, chunk_idx + 1)
            if not samples:
                self._completed_cursor = next_cursor
                continue

            rng = random.Random(self.seed + shard_idx * 100003 + chunk_idx)
            # 先填满单一环形缓冲区，再随机抽换产出批次；微块尾端全部排空后再标记完成
            ring: list[TrainingSample] = []
            idx = 0
            n_total = len(samples)

            while idx < n_total and len(ring) < self.buffer_size:
                ring.append(samples[idx])
                idx += 1

            while idx < n_total:
                if len(ring) < self.batch_size:
                    ring.append(samples[idx])
                    idx += 1
                    continue
                chosen_items: list[TrainingSample] = []
                for _ in range(self.batch_size):
                    pos = rng.randrange(len(ring))
                    chosen_items.append(ring[pos])
                    ring[pos] = samples[idx]
                    idx += 1
                    if idx >= n_total:
                        # 数据源耗尽，将末尾元素换入空位缩减缓冲区
                        ring[pos] = ring[-1]
                        ring.pop()
                        break
                if chosen_items:
                    # 只有当缓冲区同时完全清空时才标记 chunk_complete
                    is_done = idx >= n_total and len(ring) == 0
                    if is_done:
                        self._completed_cursor = next_cursor
                    yield self._pack_batch(
                        chosen_items,
                        chunk_complete=is_done,
                        cursor=next_cursor if is_done else self._completed_cursor,
                    )

            # 排空环形缓冲区内所有剩余样本（保证零漏样）
            rng.shuffle(ring)
            while ring:
                take = min(self.batch_size, len(ring))
                batch_items = ring[:take]
                ring = ring[take:]
                is_done = len(ring) == 0
                if is_done:
                    self._completed_cursor = next_cursor
                yield self._pack_batch(
                    batch_items,
                    chunk_complete=is_done,
                    cursor=next_cursor if is_done else self._completed_cursor,
                )
