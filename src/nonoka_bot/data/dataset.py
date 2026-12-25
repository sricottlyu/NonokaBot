"""微块（Micro-Chunk）流式数据集与主进程单一环形随机缓冲区。

设计要点：
1. 按互不重叠的固定微块（默认 2,000 局/块）切分每个 Parquet 分片。
2. 仅在主进程内维护单个紧凑 float16 环形缓冲区（避免多 worker 开辟数 GB 内存 OOM）。
3. 仅当一个微块的所有样本完全排出环形缓冲区并用于梯度更新后，才推进
   completed_chunk_cursor，配合原子存档实现严格精确一次（Exact-Once）断点恢复。
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import random
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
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


def _decode_game_task(args: tuple[str, str, str]) -> tuple[list[TrainingSample], bool]:
    """在子进程内解码单局样本，按指定特征版本构建编码器。"""
    game_id, events_str, feature_version = args
    enc = SpatialFeatureEncoder(feature_version=feature_version)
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
        decode_batch_games: int = 32,
        feature_version: str = "v1",
    ) -> None:
        self.parquet_paths = [Path(p) for p in parquet_paths]
        self.feature_version = str(feature_version)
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
        # 多进程模式下适度放大单批任务量，保持所有子进程满载且峰值内存可控
        base_batch = max(1, int(decode_batch_games))
        self.decode_batch_games = (
            max(base_batch, self.num_workers * 8) if self.num_workers > 0 else base_batch
        )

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

    def _decode_chunk(
        self,
        games: list[tuple[str, str]],
        executor: ProcessPoolExecutor | None = None,
    ) -> list[TrainingSample]:
        samples: list[TrainingSample] = []
        if executor is not None and len(games) > 1:
            tasks = [(gid, ev_str, self.feature_version) for gid, ev_str in games]
            for game_samples, failed in executor.map(_decode_game_task, tasks, chunksize=4):
                self.total_games_seen += 1
                if failed:
                    self.total_desync_games += 1
                else:
                    samples.extend(game_samples)
        else:
            enc = SpatialFeatureEncoder(feature_version=self.feature_version)
            for gid, ev_str in games:
                self.total_games_seen += 1
                try:
                    samples.extend(iter_game_samples(ev_str, enc, game_id=gid))
                except ReplayDesyncError:
                    self.total_desync_games += 1
        self._check_circuit_breaker()
        return samples

    def _iter_decoded_chunk(
        self,
        games: list[tuple[str, str]],
        executor: ProcessPoolExecutor | None = None,
    ) -> Iterator[TrainingSample]:
        """按小批次懒解码微块内的对局，避免把整个微块（数 GB）同时驻留内存。"""
        step = self.decode_batch_games
        for start in range(0, len(games), step):
            sub_games = games[start : start + step]
            yield from self._decode_chunk(sub_games, executor=executor)

    def _warmup_seen_fingerprints(self, pq_path: Path, seen_fps: set[str]) -> None:
        """跨分片续训时轻量扫描前置分片的发牌指纹，防止跨分片重复局在恢复后被再次训练。"""
        pf = pq.ParquetFile(pq_path)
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
                if str(gid) in self.exclude_game_ids:
                    continue
                rec = {"source": src, "kyoku_first": kf, "aka_flag": aka}
                if not is_valid_game_record(rec):
                    continue
                try:
                    fp = compute_deal_fingerprint(ev_str)
                except ValueError:
                    continue
                if (
                    self.include_fingerprints is not None
                    and fp not in self.include_fingerprints
                ):
                    continue
                seen_fps.add(fp)

    def iter_chunks(self) -> Iterator[tuple[int, int, Iterator[TrainingSample]]]:
        """依次产出 (shard_idx, chunk_idx, sample_iter)，跨微块复用持久进程池。"""
        seen_fps: set[str] = set(self.exclude_fingerprints)
        start_shard, start_chunk_idx = self.start_chunk
        accepted_games = 0

        with ExitStack() as stack:
            executor: ProcessPoolExecutor | None = None
            if self.num_workers > 0:
                # 强制 spawn 上下文，避免 Linux Colab 在 CUDA / PyArrow 初始化后 fork 死锁
                executor = stack.enter_context(
                    ProcessPoolExecutor(
                        max_workers=self.num_workers,
                        mp_context=mp.get_context("spawn"),
                    )
                )

            for shard_idx, pq_path in enumerate(self.parquet_paths):
                if shard_idx < start_shard:
                    self._warmup_seen_fingerprints(pq_path, seen_fps)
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
                            chunk_games = list(buffer_games)
                            buffer_games.clear()
                            yield (
                                shard_idx,
                                chunk_idx,
                                self._iter_decoded_chunk(chunk_games, executor=executor),
                            )
                            chunk_idx += 1

                        if self.max_games is not None and accepted_games >= self.max_games:
                            if buffer_games and not (
                                shard_idx == start_shard and chunk_idx < start_chunk_idx
                            ):
                                chunk_games = list(buffer_games)
                                buffer_games.clear()
                                yield (
                                    shard_idx,
                                    chunk_idx,
                                    self._iter_decoded_chunk(chunk_games, executor=executor),
                                )
                            return

                if buffer_games:
                    if not (shard_idx == start_shard and chunk_idx < start_chunk_idx):
                        chunk_games = list(buffer_games)
                        buffer_games.clear()
                        yield (
                            shard_idx,
                            chunk_idx,
                            self._iter_decoded_chunk(chunk_games, executor=executor),
                        )


class RingShuffleDataLoader:
    """主进程单一紧凑 float16 环形缓冲区加载器（按微块精确一次排空）。"""

    def __init__(
        self,
        dataset: MahjongChunkIterableDataset,
        batch_size: int,
        buffer_size: int = 16384,
        seed: int = 2026,
        prefetch_batches: int = 0,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.seed = int(seed)
        self.prefetch_batches = max(0, int(prefetch_batches))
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

    def _iter_batches_sync(self) -> Iterator[MiniBatch]:
        buf_cap = max(self.buffer_size, 1)
        for shard_idx, chunk_idx, sample_iter in self.dataset.iter_chunks():
            next_cursor = (shard_idx, chunk_idx + 1)
            rng = random.Random(self.seed + shard_idx * 100003 + chunk_idx)
            ring: list[TrainingSample] = []
            chosen_items: list[TrainingSample] = []

            # 流式消耗样本：每放入一条新样本前先随机弹出旧样本，绝不覆写丢弃末尾样本
            for sample in sample_iter:
                if len(ring) < buf_cap:
                    ring.append(sample)
                    continue
                pos = rng.randrange(len(ring))
                chosen_items.append(ring[pos])
                ring[pos] = sample
                if len(chosen_items) >= self.batch_size:
                    yield self._pack_batch(
                        chosen_items,
                        chunk_complete=False,
                        cursor=self._completed_cursor,
                    )
                    chosen_items = []

            # 微块无有效样本时直接推进游标
            if not chosen_items and not ring:
                self._completed_cursor = next_cursor
                continue

            # 流耗尽后将已选缓冲与剩余环形缓冲区完整合并排空，最后一批才标记 chunk_complete
            rng.shuffle(ring)
            pending = chosen_items + ring
            chosen_items = []
            ring.clear()
            n_pending = len(pending)
            for start in range(0, n_pending, self.batch_size):
                end = min(start + self.batch_size, n_pending)
                is_done = end == n_pending
                if is_done:
                    self._completed_cursor = next_cursor
                yield self._pack_batch(
                    pending[start:end],
                    chunk_complete=is_done,
                    cursor=next_cursor if is_done else self._completed_cursor,
                )

    def __iter__(self) -> Iterator[MiniBatch]:
        if self.prefetch_batches <= 0:
            yield from self._iter_batches_sync()
            return

        # 后台单线程有界预取队列，让 CPU 解码与 GPU 前/反向完全重叠，同时保持批次顺序不变
        sentinel = object()
        buf_q: queue.Queue[object] = queue.Queue(maxsize=self.prefetch_batches)
        stop_event = threading.Event()
        err_holder: list[BaseException] = []

        def _producer() -> None:
            try:
                for batch in self._iter_batches_sync():
                    while not stop_event.is_set():
                        try:
                            buf_q.put(batch, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if stop_event.is_set():
                        break
            except BaseException as exc:  # noqa: BLE001
                err_holder.append(exc)
            finally:
                while True:
                    try:
                        buf_q.put(sentinel, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_event.is_set():
                            try:
                                buf_q.get_nowait()
                            except queue.Empty:
                                pass

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        try:
            while True:
                item = buf_q.get()
                if item is sentinel:
                    break
                yield item  # type: ignore[misc]
            if err_holder:
                raise err_holder[0]
        finally:
            stop_event.set()
            while thread.is_alive():
                try:
                    buf_q.get_nowait()
                except queue.Empty:
                    thread.join(timeout=0.05)
