"""Hugging Face 天凤凤凰桌 Parquet 分片按需下载器。

注意：仓库本身绝不包含原始天凤牌谱，仅提供脚本供用户在个人研究环境中按需下载至本地/云盘。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_REPO_ID = "hhim8826/tenhou-houou-mjai"


def download_parquet_shards(
    shard_indices: Sequence[int],
    dest_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
) -> list[Path]:
    """按分片索引下载 Parquet 文件到指定目录（已存在则跳过）。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for idx in shard_indices:
        filename = f"data/tenhou-{idx:05d}.parquet"
        local_flat = dest_dir / f"tenhou-{idx:05d}.parquet"
        local_nested = dest_dir / filename
        if local_nested.exists() and local_nested.stat().st_size > 0:
            downloaded.append(local_nested)
            continue
        if local_flat.exists() and local_flat.stat().st_size > 0:
            downloaded.append(local_flat)
            continue
        cached = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=str(dest_dir),
        )
        downloaded.append(Path(cached))
    return downloaded
