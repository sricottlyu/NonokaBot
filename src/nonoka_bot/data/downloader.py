"""Hugging Face 天凤凤凰桌全量 24 分片按需下载器与命名分片解析器。

注意：仓库本身绝不包含原始天凤牌谱，仅提供脚本供用户在个人研究环境中按需下载至本地/云盘。
数据集实际分片结构（hhim8826/tenhou-houou-mjai）：
- base    : data/tenhou-00000.parquet .. data/tenhou-00015.parquet (16 分片)
- new     : data/tenhou-new-00000.parquet .. data/tenhou-new-00001.parquet (2 分片)
- release : data/tenhou-release-00000.parquet .. data/tenhou-release-00005.parquet (6 分片)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_REPO_ID = "hhim8826/tenhou-houou-mjai"

_FAMILY_CONFIG: dict[str, tuple[str, int, int]] = {
    "base": ("tenhou", 0, 15),
    "new": ("tenhou-new", 0, 1),
    "release": ("tenhou-release", 0, 5),
}

_ALIASES: dict[str, str] = {
    "modern": "new:1-0,release:5-0",
    "all": "new:1-0,release:5-0,base:15-0",
}


def _expand_int_range(start_s: str, end_s: str, family: str) -> list[str]:
    prefix, lo, hi = _FAMILY_CONFIG[family]
    start, end = int(start_s), int(end_s)
    if not (lo <= start <= hi and lo <= end <= hi):
        raise ValueError(
            f"分片族 '{family}' 的索引越界: [{start}, {end}]，有效范围为 {lo}..{hi}"
        )
    step = 1 if end >= start else -1
    return [f"{prefix}-{idx:05d}.parquet" for idx in range(start, end + step, step)]


def parse_shard_spec(spec: str) -> list[str]:
    """解析有序且去重的 Parquet 分片文件名列表。

    支持语法（严格保持调用方指定的先后顺序）：
    - 旧版整数索引/区间：'0-0'、'0,1,12-15'、倒序 '15-12'
    - 命名族索引/区间：'new:1-0'、'release:5-0'、'base:15-8'
    - 快捷别名：'modern' (= new:1-0,release:5-0)、'all' (= new:1-0,release:5-0,base:15-0)
    - 显式文件名：'tenhou-new-00001.parquet'
    """
    ordered: list[str] = []
    seen: set[str] = set()

    def _push(name: str) -> None:
        if name not in seen:
            seen.add(name)
            ordered.append(name)

    def _consume_token(raw_token: str) -> None:
        token = raw_token.strip()
        if not token:
            return
        if token in _ALIASES:
            for sub in _ALIASES[token].split(","):
                _consume_token(sub)
            return
        if token.endswith(".parquet"):
            _push(Path(token).name)
            return
        if ":" in token:
            family, rng = token.split(":", maxsplit=1)
            family = family.strip().lower()
            if family not in _FAMILY_CONFIG:
                raise ValueError(
                    f"未知分片族 '{family}'（仅支持 {tuple(_FAMILY_CONFIG)}）"
                )
            rng = rng.strip()
            if "-" in rng:
                s_str, e_str = rng.split("-", maxsplit=1)
                for name in _expand_int_range(s_str, e_str, family):
                    _push(name)
            else:
                for name in _expand_int_range(rng, rng, family):
                    _push(name)
            return
        if "-" in token:
            s_str, e_str = token.split("-", maxsplit=1)
            for name in _expand_int_range(s_str, e_str, "base"):
                _push(name)
            return
        for name in _expand_int_range(token, token, "base"):
            _push(name)

    for part in str(spec).split(","):
        _consume_token(part)
    if not ordered:
        raise ValueError(f"未能从分片描述中解析出任何分片: {spec!r}")
    return ordered


def resolve_local_shard_file(data_dir: Path, shard_name: str) -> Path | None:
    """在目录根目录或 data/ 子目录下定位指定名称的 Parquet 分片。"""
    clean_name = Path(shard_name).name
    for cand in (data_dir / clean_name, data_dir / "data" / clean_name):
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def download_parquet_shards(
    shard_specs: Sequence[int | str],
    dest_dir: Path,
    repo_id: str = DEFAULT_REPO_ID,
) -> list[Path]:
    """按顺序下载 Parquet 分片到指定目录（已存在非空文件则跳过）。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for item in shard_specs:
        if isinstance(item, int):
            shard_name = f"tenhou-{item:05d}.parquet"
        else:
            raw = str(item).strip()
            shard_name = raw if raw.endswith(".parquet") else parse_shard_spec(raw)[0]
        existing = resolve_local_shard_file(dest_dir, shard_name)
        if existing is not None:
            downloaded.append(existing)
            continue
        cached = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=f"data/{shard_name}",
            local_dir=str(dest_dir),
        )
        downloaded.append(Path(cached))
    return downloaded
