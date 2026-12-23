"""zstd 压缩离线分片缓存（当 CPU 解码成为 A100 瓶颈时的兜底加速方案）。"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
import zstandard as zstd

from nonoka_bot.data.replay_bridge import TrainingSample

_FEAT_SHAPE = (146, 34)
_MASK_SHAPE = (84,)
_HEADER_FMT = "<II"  # (num_samples, meta_json_len)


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
        feat_bytes_per = _FEAT_SHAPE[0] * _FEAT_SHAPE[1] * 2

        with path.open("rb") as raw_fh, dctx.stream_reader(raw_fh) as fh:
            payload = fh.read()
        hdr_size = struct.calcsize(_HEADER_FMT)
        n_samples, meta_len = struct.unpack(_HEADER_FMT, payload[:hdr_size])
        off = hdr_size
        sample_ids = json.loads(payload[off : off + meta_len].decode("utf-8"))
        off += meta_len

        feats_len = n_samples * feat_bytes_per
        feats = np.frombuffer(payload[off : off + feats_len], dtype=np.float16).reshape(
            (n_samples, *_FEAT_SHAPE)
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
