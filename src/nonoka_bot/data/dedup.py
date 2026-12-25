"""数据集过滤、按 deal_fingerprint 归组去重与冻结全局划分清单。

关键不变量：
- 剔除 source == "dataset" 以消除跨源重复（48,196 局不同 BLAKE2b game_id 的同局牌谱）。
- 严格仅按 deal_fingerprint 归组去重与切分（绝不使用 (game_id, deal_fingerprint) 复合键）。
- val / test / train 的指纹集合两两严格无交集。
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ALLOWED_SOURCES: frozenset[str] = frozenset({"nanfeng", "tenhou_to_mjai", "tenhou_new"})


def is_valid_game_record(row: Mapping[str, Any]) -> bool:
    """判定一条 Parquet 记录是否符合天凤四麻半庄喰赤训练规则且不在黑名单源中。"""
    if int(row.get("kyoku_first", -1)) != 0:
        return False
    if not bool(row.get("aka_flag", False)):
        return False
    return str(row.get("source", "")) in ALLOWED_SOURCES


def compute_deal_fingerprint(events_str: str) -> str:
    """根据东一局（首个 start_kyoku）的起手牌、宝牌指示牌与场况计算唯一指纹。

    不依赖 game_id 或后续转换器序列化细节，可彻底捕获跨源同局重复。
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


def build_split_manifests(
    parquet_paths: Sequence[Path],
    output_dir: Path,
    val_count: int = 3000,
    test_count: int = 3000,
    seed: int = 2026,
    overwrite: bool = False,
) -> dict[str, Path]:
    """流式扫描 Parquet 分片，严格按 deal_fingerprint 分组去重并冻结 val/test 清单。

    默认 overwrite=False：若目标目录已存在有效的冻结划分清单，直接校验并复用，
    避免扩充训练分片时意外重抽并覆盖验证/测试集。
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    val_path = output_dir / "val_manifest.json"
    test_path = output_dir / "test_manifest.json"
    summary_path = output_dir / "manifest_summary.json"

    if not overwrite and val_path.exists() and test_path.exists():
        val_data = json.loads(val_path.read_text(encoding="utf-8"))
        test_data = json.loads(test_path.read_text(encoding="utf-8"))
        val_set = set(str(fp) for fp in val_data.get("fingerprints", []))
        test_set = set(str(fp) for fp in test_data.get("fingerprints", []))
        if not val_set.isdisjoint(test_set):
            raise ValueError("已存在的验证集与测试集清单指纹存在交集，请检查或强制重建")
        _ = load_manifest_id(output_dir)
        return {"val": val_path, "test": test_path, "summary": summary_path}
    # 映射: fingerprint -> 首个保留的 game_id（代表该指纹组）
    fp_to_game_id: dict[str, str] = {}
    all_rows = 0
    invalid_rows = 0
    duplicate_rows = 0

    for pq_path in parquet_paths:
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(
            batch_size=512,
            columns=["game_id", "source", "kyoku_first", "aka_flag", "events"],
        ):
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
                if fp in fp_to_game_id:
                    duplicate_rows += 1
                    continue
                fp_to_game_id[fp] = str(gid)

    unique_fps = sorted(fp_to_game_id.keys())
    if len(unique_fps) < val_count + test_count:
        raise ValueError(
            f"去重后指纹组数不足: {len(unique_fps)} < val({val_count}) + test({test_count})"
        )

    rng = random.Random(seed)
    rng.shuffle(unique_fps)
    val_fps = sorted(unique_fps[:val_count])
    test_fps = sorted(unique_fps[val_count : val_count + test_count])
    train_fps = set(unique_fps[val_count + test_count :])

    # 强制断言三者指纹集合两两无交集
    val_set = set(val_fps)
    test_set = set(test_fps)
    assert val_set.isdisjoint(test_set)
    assert train_fps.isdisjoint(val_set)
    assert train_fps.isdisjoint(test_set)

    val_path = output_dir / "val_manifest.json"
    test_path = output_dir / "test_manifest.json"
    summary_path = output_dir / "manifest_summary.json"
    manifest_id = compute_manifest_id(val_fps, test_fps)

    val_path.write_text(
        json.dumps(
            {
                "split": "val",
                "manifest_id": manifest_id,
                "seed": seed,
                "fingerprints": val_fps,
                "game_ids": [fp_to_game_id[fp] for fp in val_fps],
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
                "fingerprints": test_fps,
                "game_ids": [fp_to_game_id[fp] for fp in test_fps],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(
            {
                "manifest_id": manifest_id,
                "total_rows_scanned": all_rows,
                "invalid_rows_dropped": invalid_rows,
                "duplicate_rows_dropped": duplicate_rows,
                "unique_fingerprints": len(unique_fps),
                "val_count": len(val_fps),
                "test_count": len(test_fps),
                "train_count": len(train_fps),
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"val": val_path, "test": test_path, "summary": summary_path}


def load_split_exclusions(manifest_paths: Sequence[Path]) -> tuple[set[str], set[str]]:
    """读取冻结划分清单，同时返回需在训练集中排除的 game_id 与 deal_fingerprint 集合。"""
    exclude_game_ids: set[str] = set()
    exclude_fingerprints: set[str] = set()
    for path in manifest_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        exclude_game_ids.update(str(gid) for gid in data.get("game_ids", []))
        exclude_fingerprints.update(str(fp) for fp in data.get("fingerprints", []))
    return exclude_game_ids, exclude_fingerprints
