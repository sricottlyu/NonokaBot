"""数据集过滤、按 deal_fingerprint 归组去重与冻结全局划分清单。

关键不变量：
- 剔除 source == "dataset" 以消除跨源重复（48,196 局不同 BLAKE2b game_id 的同局牌谱）。
- 严格仅按 deal_fingerprint 归组去重与切分（绝不使用 (game_id, deal_fingerprint) 复合键）。
- val / test / train 的指纹集合两两严格无交集。
- 支持分层跨年代抽样（stratified=True）及独立导出 val_games.parquet / test_games.parquet，
  保证所有实验无论本地训练分片如何增减都能在完全一致的冻结验证集上对比。
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

ALLOWED_SOURCES: frozenset[str] = frozenset({"nanfeng", "tenhou_to_mjai", "tenhou_new"})
_EXPORT_COLUMNS = ["game_id", "source", "kyoku_first", "aka_flag", "events"]


def is_valid_game_record(row: Mapping[str, Any]) -> bool:
    """判定一条 Parquet 记录是否符合天凤四麻半庄喰赤训练规则且不在黑名单源中。"""
    if int(row.get("kyoku_first", -1)) != 0:
        return False
    if not bool(row.get("aka_flag", False)):
        return False
    return str(row.get("source", "")) in ALLOWED_SOURCES


def compute_deal_fingerprint(events_str: str) -> str:
    """根据东一局（首个 start_kyoku）的起手牌、宝牌指示牌与场况计算唯一指纹。

    不依赖 game_id 或后续转换器序列化细节，可彻底捕获跨源同局重复；
    采用增量按行扫描，避免为整局数百条事件创建临时行列表。
    """
    first_start: dict[str, Any] | None = None
    pos = 0
    n = len(events_str)
    while pos < n:
        nl = events_str.find("\n", pos)
        if nl == -1:
            raw_line = events_str[pos:]
            pos = n
        else:
            raw_line = events_str[pos:nl]
            pos = nl + 1
        line = raw_line.strip()
        if not line:
            continue
        ev = json.loads(line)
        if ev.get("type") == "start_kyoku":
            first_start = ev
            break
    if first_start is None:
        raise ValueError("牌谱缺少 start_kyoku 事件，无法计算发牌指纹")

    payload = {
        "bakaze": first_start.get("bakaze"),
        "kyoku": first_start.get("kyoku"),
        "oya": first_start.get("oya"),
        "dora_marker": first_start.get("dora_marker"),
        "tehais": first_start.get("tehais"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=16).hexdigest()


def compute_manifest_id(val_fps: Sequence[str], test_fps: Sequence[str]) -> str:
    """根据验证集与测试集指纹集合计算稳定的清单标识（用于续训一致性校验）。"""
    payload = {
        "val": sorted(str(fp) for fp in val_fps),
        "test": sorted(str(fp) for fp in test_fps),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=8).hexdigest()


def load_manifest_id(manifest_dir: Path) -> str:
    """读取冻结划分目录的 manifest_id；若旧清单缺少该字段则按指纹现场计算。"""
    val_path = manifest_dir / "val_manifest.json"
    test_path = manifest_dir / "test_manifest.json"
    if not val_path.exists() or not test_path.exists():
        return ""
    val_data = json.loads(val_path.read_text(encoding="utf-8"))
    test_data = json.loads(test_path.read_text(encoding="utf-8"))
    existing = str(val_data.get("manifest_id", ""))
    if existing and existing == str(test_data.get("manifest_id", "")):
        return existing
    return compute_manifest_id(
        val_data.get("fingerprints", []),
        test_data.get("fingerprints", []),
    )


def _allocate_stratified_quotas(capacities: dict[int, int], target: int) -> dict[int, int]:
    """在多个分片间尽量均衡地分配抽样配额，容量不足的分片全部取走后余量均分给剩余分片。"""
    quotas = {k: 0 for k in capacities}
    remaining = target
    active = [k for k, cap in sorted(capacities.items()) if cap > 0]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        progressed = False
        next_active: list[int] = []
        for k in active:
            if remaining <= 0:
                next_active.append(k)
                continue
            avail = capacities[k] - quotas[k]
            take = min(avail, share, remaining)
            if take > 0:
                quotas[k] += take
                remaining -= take
                progressed = True
            if capacities[k] - quotas[k] > 0:
                next_active.append(k)
        active = next_active
        if not progressed:
            break
    if remaining != 0:
        raise ValueError(f"分层抽样容量不足，仍差 {remaining} 局")
    return quotas


def _export_manifest_parquets(
    parquet_paths: Sequence[Path],
    val_fps: set[str],
    test_fps: set[str],
    val_out: Path,
    test_out: Path,
) -> tuple[int, int]:
    """流式二次扫描并将冻结 val/test 对应原始牌局行独立导出为小体量 Parquet 文件。"""
    val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    seen_val: set[str] = set()
    seen_test: set[str] = set()

    for pq_path in parquet_paths:
        if len(seen_val) >= len(val_fps) and len(seen_test) >= len(test_fps):
            break
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=512, columns=_EXPORT_COLUMNS):
            gids = batch.column("game_id").to_pylist()
            srcs = batch.column("source").to_pylist()
            kfs = batch.column("kyoku_first").to_pylist()
            akas = batch.column("aka_flag").to_pylist()
            evs = batch.column("events").to_pylist()
            for gid, src, kf, aka, ev_str in zip(gids, srcs, kfs, akas, evs, strict=True):
                row = {
                    "game_id": str(gid),
                    "source": src,
                    "kyoku_first": kf,
                    "aka_flag": aka,
                    "events": ev_str,
                }
                if not is_valid_game_record(row):
                    continue
                try:
                    fp = compute_deal_fingerprint(ev_str)
                except (ValueError, json.JSONDecodeError):
                    continue
                if fp in val_fps and fp not in seen_val:
                    seen_val.add(fp)
                    val_rows.append(row)
                elif fp in test_fps and fp not in seen_test:
                    seen_test.add(fp)
                    test_rows.append(row)

    schema = pa.schema(
        [
            ("game_id", pa.string()),
            ("source", pa.string()),
            ("kyoku_first", pa.int64()),
            ("aka_flag", pa.bool_()),
            ("events", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(val_rows, schema=schema), val_out)
    pq.write_table(pa.Table.from_pylist(test_rows, schema=schema), test_out)
    return len(val_rows), len(test_rows)


def build_split_manifests(
    parquet_paths: Sequence[Path],
    output_dir: Path,
    val_count: int = 3000,
    test_count: int = 3000,
    seed: int = 2026,
    overwrite: bool = False,
    stratified: bool = False,
    export_parquets: bool = False,
) -> dict[str, Path]:
    """流式扫描 Parquet 分片，严格按 deal_fingerprint 分组去重并冻结 val/test 清单。

    默认 overwrite=False：若目标目录已存在有效的冻结划分清单，直接校验并复用，
    避免扩充训练分片时意外重抽并覆盖验证/测试集；若同时请求 export_parquets 且导出文件缺失，
    则在不改变 manifest_id 的前提下补导出 val_games.parquet / test_games.parquet。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    val_path = output_dir / "val_manifest.json"
    test_path = output_dir / "test_manifest.json"
    summary_path = output_dir / "manifest_summary.json"
    val_pq_path = output_dir / "val_games.parquet"
    test_pq_path = output_dir / "test_games.parquet"

    if not overwrite and val_path.exists() and test_path.exists():
        val_data = json.loads(val_path.read_text(encoding="utf-8"))
        test_data = json.loads(test_path.read_text(encoding="utf-8"))
        val_set = {str(fp) for fp in val_data.get("fingerprints", [])}
        test_set = {str(fp) for fp in test_data.get("fingerprints", [])}
        if not val_set.isdisjoint(test_set):
            raise ValueError("已存在的验证集与测试集清单指纹存在交集，请检查或强制重建")
        _ = load_manifest_id(output_dir)
        out: dict[str, Path] = {"val": val_path, "test": test_path, "summary": summary_path}
        if export_parquets and (not val_pq_path.exists() or not test_pq_path.exists()):
            _export_manifest_parquets(parquet_paths, val_set, test_set, val_pq_path, test_pq_path)
        if val_pq_path.exists() and test_pq_path.exists():
            out["val_parquet"] = val_pq_path
            out["test_parquet"] = test_pq_path
        return out

    # Pass 1: 映射 fingerprint -> (首个保留 game_id, 所属分片序号)，绝不在内存留存 events 文本
    fp_to_meta: dict[str, tuple[str, int]] = {}
    all_rows = 0
    invalid_rows = 0
    duplicate_rows = 0

    for shard_idx, pq_path in enumerate(parquet_paths):
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=512, columns=_EXPORT_COLUMNS):
            game_ids = batch.column("game_id").to_pylist()
            sources = batch.column("source").to_pylist()
            kyoku_firsts = batch.column("kyoku_first").to_pylist()
            aka_flags = batch.column("aka_flag").to_pylist()
            events_col = batch.column("events").to_pylist()

            for gid, src, kf, aka, ev_str in zip(
                game_ids, sources, kyoku_firsts, aka_flags, events_col, strict=True
            ):
                all_rows += 1
                row = {"source": src, "kyoku_first": kf, "aka_flag": aka}
                if not is_valid_game_record(row):
                    invalid_rows += 1
                    continue
                try:
                    fp = compute_deal_fingerprint(ev_str)
                except (ValueError, json.JSONDecodeError):
                    invalid_rows += 1
                    continue
                if fp in fp_to_meta:
                    duplicate_rows += 1
                    continue
                fp_to_meta[fp] = (str(gid), shard_idx)

    total_unique = len(fp_to_meta)
    if total_unique < val_count + test_count:
        raise ValueError(
            f"去重后指纹组数不足: {total_unique} < val({val_count}) + test({test_count})"
        )

    rng = random.Random(seed)
    if stratified and len(parquet_paths) > 1:
        by_shard: dict[int, list[str]] = defaultdict(list)
        for fp, (_gid, s_idx) in fp_to_meta.items():
            by_shard[s_idx].append(fp)
        for s_idx in sorted(by_shard):
            by_shard[s_idx].sort()
            rng.shuffle(by_shard[s_idx])

        capacities = {s_idx: len(fps) for s_idx, fps in sorted(by_shard.items())}
        val_quotas = _allocate_stratified_quotas(capacities, val_count)
        rem_caps = {s_idx: capacities[s_idx] - val_quotas[s_idx] for s_idx in capacities}
        test_quotas = _allocate_stratified_quotas(rem_caps, test_count)

        val_picked: list[str] = []
        test_picked: list[str] = []
        for s_idx in sorted(by_shard):
            fps = by_shard[s_idx]
            vq = val_quotas[s_idx]
            tq = test_quotas[s_idx]
            val_picked.extend(fps[:vq])
            test_picked.extend(fps[vq : vq + tq])
        val_fps = sorted(val_picked)
        test_fps = sorted(test_picked)
    else:
        unique_fps = sorted(fp_to_meta.keys())
        rng.shuffle(unique_fps)
        val_fps = sorted(unique_fps[:val_count])
        test_fps = sorted(unique_fps[val_count : val_count + test_count])

    val_set = set(val_fps)
    test_set = set(test_fps)
    train_fps = set(fp_to_meta.keys()) - val_set - test_set
    assert val_set.isdisjoint(test_set)
    assert train_fps.isdisjoint(val_set)
    assert train_fps.isdisjoint(test_set)

    manifest_id = compute_manifest_id(val_fps, test_fps)
    val_path.write_text(
        json.dumps(
            {
                "split": "val",
                "manifest_id": manifest_id,
                "seed": seed,
                "stratified": bool(stratified),
                "fingerprints": val_fps,
                "game_ids": [fp_to_meta[fp][0] for fp in val_fps],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    test_path.write_text(
        json.dumps(
            {
                "split": "test",
                "manifest_id": manifest_id,
                "seed": seed,
                "stratified": bool(stratified),
                "fingerprints": test_fps,
                "game_ids": [fp_to_meta[fp][0] for fp in test_fps],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary_payload: dict[str, Any] = {
        "manifest_id": manifest_id,
        "total_rows_scanned": all_rows,
        "invalid_rows_dropped": invalid_rows,
        "duplicate_rows_dropped": duplicate_rows,
        "unique_fingerprints": total_unique,
        "val_count": len(val_fps),
        "test_count": len(test_fps),
        "train_count": len(train_fps),
        "seed": seed,
        "stratified": bool(stratified),
        "source_shards": [p.name for p in parquet_paths],
        "has_exported_parquets": False,
    }
    result: dict[str, Path] = {"val": val_path, "test": test_path, "summary": summary_path}
    if export_parquets:
        v_n, t_n = _export_manifest_parquets(
            parquet_paths, val_set, test_set, val_pq_path, test_pq_path
        )
        summary_payload["has_exported_parquets"] = True
        summary_payload["val_parquet"] = val_pq_path.name
        summary_payload["test_parquet"] = test_pq_path.name
        summary_payload["val_exported_rows"] = v_n
        summary_payload["test_exported_rows"] = t_n
        result["val_parquet"] = val_pq_path
        result["test_parquet"] = test_pq_path

    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return result


def load_split_exclusions(manifest_paths: Sequence[Path]) -> tuple[set[str], set[str]]:
    """从 val/test 清单文件读取需要排除的 game_id 与 deal_fingerprint 集合。"""
    excluded_ids: set[str] = set()
    excluded_fps: set[str] = set()
    for path in manifest_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for gid in data.get("game_ids", []):
            excluded_ids.add(str(gid))
        for fp in data.get("fingerprints", []):
            excluded_fps.add(str(fp))
    return excluded_ids, excluded_fps
