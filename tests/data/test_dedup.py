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


def test_parse_shard_spec_and_stratified_export_parquets(tmp_path: Path) -> None:
    """验证命名 24 分片解析器（含倒序与别名）及跨分片分层导出独立 val/test Parquet。"""
    import pyarrow.parquet as pq
    import pytest

    from nonoka_bot.data.downloader import parse_shard_spec

    assert parse_shard_spec("0-1") == ["tenhou-00000.parquet", "tenhou-00001.parquet"]
    assert parse_shard_spec("15-13") == [
        "tenhou-00015.parquet",
        "tenhou-00014.parquet",
        "tenhou-00013.parquet",
    ]
    assert parse_shard_spec("new:1-0,release:5-4") == [
        "tenhou-new-00001.parquet",
        "tenhou-new-00000.parquet",
        "tenhou-release-00005.parquet",
        "tenhou-release-00004.parquet",
    ]
    assert len(parse_shard_spec("modern")) == 8
    assert len(parse_shard_spec("all")) == 24
    with pytest.raises(ValueError, match="越界"):
        parse_shard_spec("new:2")
    with pytest.raises(ValueError, match="未知分片族"):
        parse_shard_spec("bogus:0")

    rows1 = [
        {
            "game_id": f"a_{i}",
            "source": "nanfeng",
            "kyoku_first": 0,
            "aka_flag": True,
            "events": _make_events_str("1m", dora=f"{(i % 9) + 1}m"),
        }
        for i in range(6)
    ]
    rows2 = [
        {
            "game_id": f"b_{i}",
            "source": "tenhou_new",
            "kyoku_first": 0,
            "aka_flag": True,
            "events": _make_events_str("2p", dora=f"{(i % 9) + 1}s"),
        }
        for i in range(6)
    ]
    s1 = tmp_path / "tenhou-00000.parquet"
    s2 = tmp_path / "tenhou-new-00000.parquet"
    _write_synth_parquet(s1, rows1)
    _write_synth_parquet(s2, rows2)

    out_dir = tmp_path / "manifests_v2"
    res = build_split_manifests(
        [s1, s2],
        out_dir,
        val_count=4,
        test_count=4,
        seed=2026,
        stratified=True,
        export_parquets=True,
    )
    val_tbl = pq.read_table(res["val_parquet"])
    test_tbl = pq.read_table(res["test_parquet"])
    assert val_tbl.num_rows == 4
    assert test_tbl.num_rows == 4
    # 分层抽样下，两个来源在验证集与测试集中各自均衡占 2 局
    assert val_tbl.column("source").to_pylist().count("nanfeng") == 2
    assert val_tbl.column("source").to_pylist().count("tenhou_new") == 2
    assert test_tbl.column("source").to_pylist().count("nanfeng") == 2
    assert test_tbl.column("source").to_pylist().count("tenhou_new") == 2
    val_ids = set(val_tbl.column("game_id").to_pylist())
    test_ids = set(test_tbl.column("game_id").to_pylist())
    assert val_ids.isdisjoint(test_ids)
