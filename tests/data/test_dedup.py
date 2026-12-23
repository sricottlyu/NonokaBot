"""跨源指纹分组去重与冻结全局划分清单单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from nonoka_bot.data.dedup import (
    ALLOWED_SOURCES,
    build_split_manifests,
    compute_deal_fingerprint,
    is_valid_game_record,
    load_manifest_id,
    load_split_exclusions,
)


def _make_events_str(seed_tile: str, dora: str = "1m") -> str:
    events = [
        {"type": "start_game"},
        {
            "type": "start_kyoku",
            "bakaze": "E",
            "kyoku": 1,
            "honba": 0,
            "kyotaku": 0,
            "oya": 0,
            "scores": [25000, 25000, 25000, 25000],
            "dora_marker": dora,
            "tehais": [
                [seed_tile, "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p"],
                ["1p"] * 13,
                ["1s"] * 13,
                ["E"] * 13,
            ],
        },
        {"type": "end_game"},
    ]
    return "\n".join(json.dumps(ev) for ev in events)


def _write_synth_parquet(path: Path, rows: list[dict]) -> None:
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, path)


def test_filter_excludes_dataset_source_tonpuu_and_no_aka() -> None:
    assert ALLOWED_SOURCES == frozenset({"nanfeng", "tenhou_to_mjai", "tenhou_new"})
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": True, "source": "nanfeng"}) is True
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": True, "source": "dataset"}) is False
    assert is_valid_game_record({"kyoku_first": 4, "aka_flag": True, "source": "nanfeng"}) is False
    assert (
        is_valid_game_record({"kyoku_first": 0, "aka_flag": False, "source": "tenhou_to_mjai"})
        is False
    )


def test_deal_fingerprint_groups_and_dedups_different_game_ids(tmp_path: Path) -> None:
    tiles = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p"]
    rows = []
    for i, t in enumerate(tiles):
        rows.append(
            {
                "game_id": f"id_{i}",
                "source": "nanfeng",
                "kyoku_first": 0,
                "aka_flag": True,
                "events": _make_events_str(t, dora="1m"),
            }
        )
    # 插入一条 game_id 不同但东一局起手与宝牌完全相同的重复记录
    dup_events = _make_events_str("1m", dora="1m")
    rows.append(
        {
            "game_id": "id_dup_different_hash",
            "source": "tenhou_new",
            "kyoku_first": 0,
            "aka_flag": True,
            "events": dup_events,
        }
    )
    shard = tmp_path / "tenhou-00000.parquet"
    _write_synth_parquet(shard, rows)

    out_dir = tmp_path / "manifests"
    paths = build_split_manifests([shard], out_dir, val_count=3, test_count=3, seed=42)

    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert summary["unique_fingerprints"] == 12
    assert summary["duplicate_rows_dropped"] == 1

    val_data = json.loads(paths["val"].read_text(encoding="utf-8"))
    test_data = json.loads(paths["test"].read_text(encoding="utf-8"))
    val_fps = set(val_data["fingerprints"])
    test_fps = set(test_data["fingerprints"])
    assert len(val_fps) == 3
    assert len(test_fps) == 3
    assert val_fps.isdisjoint(test_fps)

    # 排除集必须包含所有重复记录共享的指纹
    ex_ids, ex_fps = load_split_exclusions([paths["val"], paths["test"]])
    assert ex_fps == val_fps | test_fps
    assert len(ex_ids) == 6
    assert compute_deal_fingerprint(dup_events) == compute_deal_fingerprint(rows[0]["events"])


def test_split_manifests_are_deterministic(tmp_path: Path) -> None:
    rows = [
        {
            "game_id": f"g_{i}",
            "source": "nanfeng",
            "kyoku_first": 0,
            "aka_flag": True,
            "events": _make_events_str(
                "1m",
                dora=f"{(i % 9) + 1}m" if i < 9 else f"{(i % 9) + 1}p",
            ),
        }
        for i in range(12)
    ]
    shard = tmp_path / "s.parquet"
    _write_synth_parquet(shard, rows)

    p1 = build_split_manifests([shard], tmp_path / "m1", val_count=3, test_count=3, seed=2026)
    p2 = build_split_manifests([shard], tmp_path / "m2", val_count=3, test_count=3, seed=2026)
    assert p1["val"].read_text(encoding="utf-8") == p2["val"].read_text(encoding="utf-8")
    assert p1["test"].read_text(encoding="utf-8") == p2["test"].read_text(encoding="utf-8")


def test_build_split_manifests_reuses_frozen_by_default_until_overwrite(tmp_path: Path) -> None:
    rows1 = [
        {
            "game_id": f"g_{i}",
            "source": "nanfeng",
            "kyoku_first": 0,
            "aka_flag": True,
            "events": _make_events_str("1m", dora=f"{(i % 9) + 1}m"),
        }
        for i in range(9)
    ]
    shard1 = tmp_path / "s1.parquet"
    _write_synth_parquet(shard1, rows1)
    out_dir = tmp_path / "frozen"
    p_init = build_split_manifests([shard1], out_dir, val_count=2, test_count=2, seed=1)
    init_val = p_init["val"].read_text(encoding="utf-8")
    init_test = p_init["test"].read_text(encoding="utf-8")
    init_mid = load_manifest_id(out_dir)
    assert init_mid

    # 扩充新分片后默认调用：必须原样复用冻结清单，绝不覆盖
    rows2 = [
        {
            "game_id": f"g2_{i}",
            "source": "nanfeng",
            "kyoku_first": 0,
            "aka_flag": True,
            "events": _make_events_str("2m", dora=f"{(i % 9) + 1}p"),
        }
        for i in range(9)
    ]
    shard2 = tmp_path / "s2.parquet"
    _write_synth_parquet(shard2, rows2)
    p_reuse = build_split_manifests([shard1, shard2], out_dir, val_count=2, test_count=2, seed=99)
    assert p_reuse["val"].read_text(encoding="utf-8") == init_val
    assert p_reuse["test"].read_text(encoding="utf-8") == init_test
    assert load_manifest_id(out_dir) == init_mid

    # 显式 overwrite=True 才允许重新划分并更新 manifest_id
    p_over = build_split_manifests(
        [shard1, shard2], out_dir, val_count=3, test_count=3, seed=99, overwrite=True
    )
    assert p_over["val"].read_text(encoding="utf-8") != init_val
    assert load_manifest_id(out_dir) != init_mid
