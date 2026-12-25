"""zstd 压缩离线分片缓存（当 CPU 解码成为 A100 瓶颈时的兜底加速方案）。"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

from nonoka_bot.data.replay_bridge import TrainingSample

CACHE_META_FILENAME = "cache_manifest.json"
_TILE_COLS = 34
_MASK_SHAPE = (84,)
_HEADER_FMT = "<II"  # (num_samples, meta_json_len)


def write_cache_metadata(
    out_dir: Path,
    *,
    manifest_id: str,
    source_shards: Sequence[str],
    cache_shards: Sequence[str],
    chunk_size_games: int,
    total_samples: int,
    feature_version: str = "v1",
    in_channels: int = 146,
) -> Path:
    """向 zstd 缓存目录写入元数据清单（含冻结划分 manifest_id 与特征版本），供训练前校验。"""
    meta_path = Path(out_dir) / CACHE_META_FILENAME
    payload = {
        "manifest_id": str(manifest_id),
        "feature_version": str(feature_version),
        "in_channels": int(in_channels),
        "source_shards": [str(s) for s in source_shards],
        "cache_shards": [str(s) for s in cache_shards],
        "chunk_size_games": int(chunk_size_games),
        "total_samples": int(total_samples),
    }
    meta_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return meta_path


def load_cache_metadata(cache_dir: Path) -> dict[str, Any] | None:
    """读取 zstd 缓存目录下的元数据清单；若不存在则返回 None。"""
    meta_path = Path(cache_dir) / CACHE_META_FILENAME
    if not meta_path.exists():
        return None
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"缓存元数据格式非法: {meta_path}")
    return data


def write_compact_zstd_shard(
    samples: Iterable[TrainingSample],
    out_path: Path,
    compression_level: int = 3,
) -> int:
    """将 TrainingSample 序列打包并通过 zstd 压缩写入单一紧凑二进制分片。"""
    sample_list = list(samples)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not sample_list:
        out_path.write_bytes(b"")
        return 0

    feats = np.stack([s.features.astype(np.float16, copy=False) for s in sample_list], axis=0)
    masks = np.packbits(
        np.stack([s.legal_mask.astype(np.uint8, copy=False) for s in sample_list], axis=0),
        axis=1,
    )
    actions = np.asarray([s.target_action for s in sample_list], dtype=np.uint8)
    ranks = np.asarray([s.final_rank for s in sample_list], dtype=np.uint8)
    meta = json.dumps([list(s.sample_id) for s in sample_list], separators=(",", ":")).encode(
        "utf-8"
    )

    cctx = zstd.ZstdCompressor(level=compression_level)
    with out_path.open("wb") as raw_fh, cctx.stream_writer(raw_fh) as fh:
        fh.write(struct.pack(_HEADER_FMT, len(sample_list), len(meta)))
        fh.write(meta)
        fh.write(feats.tobytes())
        fh.write(masks.tobytes())
        fh.write(actions.tobytes())
        fh.write(ranks.tobytes())
    return len(sample_list)


class CompactZstdIterableDataset:
    """流式读取 zstd 压缩离线缓存分片（支持与 RingShuffleDataLoader 对接及按分片续读）。"""

    def __init__(
        self,
        shard_paths: Sequence[Path],
        start_chunk: tuple[int, int] = (0, 0),
    ) -> None:
        self.shard_paths = [Path(p) for p in shard_paths]
        self.start_chunk = (int(start_chunk[0]), int(start_chunk[1]))

    def _iter_shard(self, path: Path) -> Iterator[TrainingSample]:
        if path.stat().st_size == 0:
            return
        dctx = zstd.ZstdDecompressor()
        packed_mask_cols = (_MASK_SHAPE[0] + 7) // 8

        with path.open("rb") as raw_fh, dctx.stream_reader(raw_fh) as fh:
            payload = fh.read()
        hdr_size = struct.calcsize(_HEADER_FMT)
        n_samples, meta_len = struct.unpack(_HEADER_FMT, payload[:hdr_size])
        off = hdr_size
        sample_ids = json.loads(payload[off : off + meta_len].decode("utf-8"))
        off += meta_len

        # 按二进制载荷剩余字节动态反推特征通道数，同时兼容 v1(146) 与 v2(174)
        tail_bytes = n_samples * (packed_mask_cols + 2)
        feats_len = len(payload) - off - tail_bytes
        bytes_per_sample = feats_len // max(n_samples, 1)
        if feats_len <= 0 or feats_len % max(n_samples * _TILE_COLS * 2, 1) != 0:
            raise ValueError(f"zstd 缓存分片特征字节长度非法: {path}")
        in_channels = bytes_per_sample // (_TILE_COLS * 2)
        feats = np.frombuffer(payload[off : off + feats_len], dtype=np.float16).reshape(
            (n_samples, in_channels, _TILE_COLS)
        )
        off += feats_len

        masks_len = n_samples * packed_mask_cols
        packed_masks = np.frombuffer(payload[off : off + masks_len], dtype=np.uint8).reshape(
            (n_samples, packed_mask_cols)
        )
        masks = np.unpackbits(packed_masks, axis=1)[:, : _MASK_SHAPE[0]].astype(bool)
        off += masks_len

        actions = np.frombuffer(payload[off : off + n_samples], dtype=np.uint8)
        off += n_samples
        ranks = np.frombuffer(payload[off : off + n_samples], dtype=np.uint8)

        for i in range(n_samples):
            gid, step_idx = sample_ids[i]
            yield TrainingSample(
                features=feats[i].copy(),
                legal_mask=masks[i].copy(),
                target_action=int(actions[i]),
                final_rank=int(ranks[i]),
                sample_id=(str(gid), int(step_idx)),
            )

    def iter_chunks(self) -> Iterator[tuple[int, int, Iterator[TrainingSample]]]:
        """以单个压缩分片为一个微块产出 (shard_idx, 0, sample_iter)。"""
        start_shard, start_chunk_idx = self.start_chunk
        for shard_idx, path in enumerate(self.shard_paths):
            if shard_idx < start_shard:
                continue
            if shard_idx == start_shard and start_chunk_idx > 0:
                continue
            yield shard_idx, 0, self._iter_shard(path)

    def __iter__(self) -> Iterator[TrainingSample]:
        for path in self.shard_paths:
            yield from self._iter_shard(path)
