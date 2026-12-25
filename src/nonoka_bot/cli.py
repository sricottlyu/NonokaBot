"""NonokaBot 统一命令行入口（nonoka）。

子命令：
- download : 下载天凤凤凰桌 Parquet 分片并可选构建全局冻结去重划分清单
- benchmark: 实测端到端数据解码与 GPU 训练绝对吞吐量（含 CU 耗时预测）
- train    : 运行微块精确一次恢复的监督学习训练循环
- eval     : 运行同牌山四座位轮换竞技场
- analyze  : 对 MJAI .jsonl（或兼容雀魂预设）牌谱执行逐打客观分层复盘
- mjai-bot : 启动本地标准 MJAI v1 stdin/stdout Bot
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from nonoka_bot.agents import NeuralAgent, RandomBaselineAgent, ShantenHeuristicAgent
from nonoka_bot.agents import mjai_adapter as mjai_adapter_mod
from nonoka_bot.benchmark import run_throughput_benchmark
from nonoka_bot.config import TrainConfig, load_model_config, load_train_config
from nonoka_bot.data.compact_cache import (
    CompactZstdIterableDataset,
    load_cache_metadata,
    write_cache_metadata,
    write_compact_zstd_shard,
)
from nonoka_bot.data.dataset import MahjongChunkIterableDataset, RingShuffleDataLoader
from nonoka_bot.data.dedup import build_split_manifests, load_manifest_id, load_split_exclusions
from nonoka_bot.data.downloader import download_parquet_shards
from nonoka_bot.eval import (
    analyze_replay,
    export_report_json,
    export_report_markdown,
    run_duplicate_wall_arena,
)
from nonoka_bot.models.riichi_resnet import RiichiResNet
from nonoka_bot.training.trainer import Trainer


def _parse_shard_spec(spec: str) -> list[int]:
    """解析分片范围字符串，例如 '0-0'、'0,2,5' 或 '0-3,6'。"""
    indices: list[int] = []
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", maxsplit=1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"非法的分片区间: {token}")
            indices.extend(range(start, end + 1))
        else:
            indices.append(int(token))
    return sorted(set(indices))


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _find_parquets(data_dir: Path) -> list[Path]:
    files = sorted(data_dir.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"在目录中未找到任何 .parquet 文件: {data_dir}")
    return files


def _resolve_training_shard_paths(
    data_dir: Path,
    train_cfg: TrainConfig,
    *,
    reverse_shards: bool = False,
) -> list[Path]:
    """解析有序的训练分片文件列表，作为数据集构建与断点校验的唯一真值。"""
    if train_cfg.use_compact_cache:
        zst_files = sorted(data_dir.rglob("*.zst"))
        if not zst_files:
            raise FileNotFoundError(
                f"已启用 use_compact_cache=true，但在 {data_dir} 未找到 *.zst 缓存分片；"
                "请先运行 `nonoka cache --data-dir <parquet_dir> --out-dir <cache_dir>`"
            )
        return zst_files
    parquet_paths = _find_parquets(data_dir)
    if reverse_shards:
        # 倒序读取分片，优先使用较新的凤凰桌牌谱；验证集仍单独从默认顺序分片加载
        parquet_paths = list(reversed(parquet_paths))
    return parquet_paths


def _build_training_dataset(
    data_dir: Path,
    train_cfg: TrainConfig,
    *,
    exclude_game_ids: set[str] | None = None,
    exclude_fingerprints: set[str] | None = None,
    start_chunk: tuple[int, int] = (0, 0),
    num_workers: int | None = None,
    reverse_shards: bool = False,
    shard_paths: list[Path] | None = None,
) -> MahjongChunkIterableDataset | CompactZstdIterableDataset:
    """按 train_cfg.use_compact_cache 统一选择 zstd 缓存分片或在线 Parquet 流式解码。"""
    resolved_paths = (
        shard_paths
        if shard_paths is not None
        else _resolve_training_shard_paths(
            data_dir,
            train_cfg,
            reverse_shards=reverse_shards,
        )
    )
    if train_cfg.use_compact_cache:
        return CompactZstdIterableDataset(resolved_paths, start_chunk=start_chunk)
    effective_workers = train_cfg.num_workers if num_workers is None else int(num_workers)
    return MahjongChunkIterableDataset(
        parquet_paths=resolved_paths,
        exclude_game_ids=exclude_game_ids,
        exclude_fingerprints=exclude_fingerprints,
        chunk_size_games=train_cfg.chunk_size_games,
        start_chunk=start_chunk,
        desync_abort_ratio=train_cfg.desync_abort_ratio,
        num_workers=effective_workers,
    )


def _cmd_download(args: argparse.Namespace) -> int:
    indices = _parse_shard_spec(args.shards)
    dest_dir = Path(args.dest)
    paths = download_parquet_shards(indices, dest_dir=dest_dir)
    print(f"已准备 {len(paths)} 个 Parquet 分片 -> {dest_dir}")
    if args.build_manifest:
        mdir = Path(args.manifest_dir)
        out = build_split_manifests(
            paths,
            output_dir=mdir,
            val_count=args.val_count,
            test_count=args.test_count,
            seed=args.seed,
            overwrite=args.force_rebuild_manifest,
        )
        mid = load_manifest_id(mdir)
        action = "已强制重建" if args.force_rebuild_manifest else "已准备（默认复用已有）"
        print(f"{action}冻结划分清单 (manifest_id={mid}): {out}")
    return 0


def _cmd_cache(args: argparse.Namespace) -> int:
    parquets = _find_parquets(Path(args.data_dir))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exclude_game_ids: set[str] = set()
    exclude_fps: set[str] = set()
    manifest_id = ""
    if args.manifest_dir:
        mdir = Path(args.manifest_dir)
        val_m = mdir / "val_manifest.json"
        test_m = mdir / "test_manifest.json"
        if not (val_m.exists() and test_m.exists()):
            raise FileNotFoundError(
                f"指定的 --manifest-dir 缺少 val_manifest.json 或 test_manifest.json: {mdir}"
            )
        exclude_game_ids, exclude_fps = load_split_exclusions([val_m, test_m])
        manifest_id = load_manifest_id(mdir)
    else:
        print(
            "[警告] 未传入 --manifest-dir，本次 zstd 缓存不会排除验证/测试集，"
            "后续不可直接用于 `nonoka train --manifest-dir`。",
            flush=True,
        )
    ds = MahjongChunkIterableDataset(
        parquet_paths=parquets,
        exclude_game_ids=exclude_game_ids,
        exclude_fingerprints=exclude_fps,
        chunk_size_games=args.chunk_size_games,
        num_workers=args.num_workers,
    )
    total_samples = 0
    cache_shard_names: list[str] = []
    for shard_idx, chunk_idx, sample_iter in ds.iter_chunks():
        out_path = out_dir / f"cache-{shard_idx:05d}-{chunk_idx:05d}.zst"
        n_written = write_compact_zstd_shard(
            sample_iter, out_path, compression_level=args.compression_level
        )
        total_samples += n_written
        cache_shard_names.append(out_path.name)
    write_cache_metadata(
        out_dir,
        manifest_id=manifest_id,
        source_shards=[p.name for p in parquets],
        cache_shards=cache_shard_names,
        chunk_size_games=args.chunk_size_games,
        total_samples=total_samples,
    )
    print(
        f"已生成 {len(cache_shard_names)} 个 zstd 缓存分片（共 {total_samples} 条样本，"
        f"manifest_id={manifest_id or 'none'}）-> {out_dir}"
    )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    model_cfg = load_model_config(Path(args.model_config))
    train_cfg = load_train_config(Path(args.train_config))
    device = _resolve_device(args.device)

    ds = _build_training_dataset(
        Path(args.data_dir),
        train_cfg,
        num_workers=args.num_workers,
        reverse_shards=args.reverse_shards,
    )
    loader = RingShuffleDataLoader(
        ds,
        batch_size=train_cfg.batch_size,
        buffer_size=train_cfg.ring_buffer_size,
        prefetch_batches=args.prefetch_batches,
    )
    model = RiichiResNet(model_cfg)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    report = run_throughput_benchmark(
        loader=loader,
        model=model,
        optimizer=optimizer,
        device=device,
        duration_sec=args.duration,
        target_samples=args.target_samples,
        max_grad_norm=train_cfg.max_grad_norm,
        precision=train_cfg.precision,
        value_weight=train_cfg.value_weight,
        compile_model=args.compile,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["data_to_gpu_ratio"] < 0.9:
        print(
            "[提示] data_to_gpu_ratio < 0.9，数据解码可能拖慢 GPU，"
            "建议启用 compact_cache 或增加 worker。"
        )
    if report["effective_train_samples_per_sec"] < train_cfg.target_samples_per_sec_min:
        print(
            "[提示] 端到端有效吞吐低于配置下限 "
            f"{train_cfg.target_samples_per_sec_min:.1f} samples/s，建议评估显卡档位或样本规模。"
        )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    model_cfg = load_model_config(Path(args.model_config))
    train_cfg = load_train_config(Path(args.train_config))
    if args.total_steps is not None:
        train_cfg = dataclasses.replace(train_cfg, total_steps=args.total_steps)

    exclude_game_ids: set[str] = set()
    exclude_fps: set[str] = set()
    val_fps: set[str] = set()
    manifest_id = ""
    if args.manifest_dir:
        mdir = Path(args.manifest_dir)
        val_manifest = mdir / "val_manifest.json"
        test_manifest = mdir / "test_manifest.json"
        manifest_files = [p for p in (val_manifest, test_manifest) if p.exists()]
        if manifest_files:
            exclude_game_ids, exclude_fps = load_split_exclusions(manifest_files)
            manifest_id = load_manifest_id(mdir)
        if val_manifest.exists():
            val_data = json.loads(val_manifest.read_text(encoding="utf-8"))
            val_fps = {str(fp) for fp in val_data.get("fingerprints", [])}

    if train_cfg.use_compact_cache:
        cache_meta = load_cache_metadata(data_dir)
        cache_mid = str(cache_meta.get("manifest_id", "")) if cache_meta else ""
        if manifest_id:
            if cache_meta is None:
                raise ValueError(
                    f"使用 zstd 缓存训练且指定了 --manifest-dir (manifest_id={manifest_id})，"
                    f"但 {data_dir} 缺少 cache_manifest.json，无法确认已排除验证/测试集；"
                    "请携带 --manifest-dir 重新运行 `nonoka cache`"
                )
            if not cache_mid:
                raise ValueError(
                    "该 zstd 缓存构建时未传入冻结划分清单（manifest_id 为空），"
                    "可能混入验证/测试对局，拒绝用于训练；"
                    "请携带 --manifest-dir 重新运行 `nonoka cache`"
                )
            if cache_mid != manifest_id:
                raise ValueError(
                    f"zstd 缓存的 manifest_id ({cache_mid}) 与当前划分清单 ({manifest_id}) "
                    "不一致，拒绝训练以防验证/测试集泄漏"
                )
        elif cache_mid:
            manifest_id = cache_mid

    train_shard_paths = _resolve_training_shard_paths(
        data_dir,
        train_cfg,
        reverse_shards=args.reverse_shards,
    )
    model = RiichiResNet(model_cfg)
    trainer = Trainer(
        model=model,
        train_cfg=train_cfg,
        save_dir=Path(args.save_dir),
        log_dir=Path(args.log_dir),
        device=args.device,
        manifest_id=manifest_id,
        shard_sequence=[p.name for p in train_shard_paths],
        compile_model=args.compile,
    )
    start_cursor = trainer.restore_if_available(resume=args.resume)
    if start_cursor != (0, 0):
        print(f"已从断点恢复，继续微块游标: {start_cursor}")

    effective_workers = (
        train_cfg.num_workers if args.num_workers is None else int(args.num_workers)
    )
    ds = _build_training_dataset(
        data_dir,
        train_cfg,
        exclude_game_ids=exclude_game_ids,
        exclude_fingerprints=exclude_fps,
        start_chunk=start_cursor,
        num_workers=effective_workers,
        reverse_shards=args.reverse_shards,
        shard_paths=train_shard_paths,
    )
    loader = RingShuffleDataLoader(
        ds,
        batch_size=train_cfg.batch_size,
        buffer_size=train_cfg.ring_buffer_size,
        prefetch_batches=args.prefetch_batches,
    )

    val_batches: list | None = None
    if val_fps and args.val_max_games > 0 and not train_cfg.use_compact_cache:
        val_ds = MahjongChunkIterableDataset(
            parquet_paths=_find_parquets(data_dir),
            include_fingerprints=val_fps,
            max_games=args.val_max_games,
            chunk_size_games=min(train_cfg.chunk_size_games, args.val_max_games),
            desync_abort_ratio=train_cfg.desync_abort_ratio,
            num_workers=effective_workers,
        )
        val_loader = RingShuffleDataLoader(
            val_ds,
            batch_size=train_cfg.batch_size,
            buffer_size=train_cfg.batch_size,
            prefetch_batches=0,
        )
        # 一次性预加载验证集批次到内存，避免每次验证重复从头扫描并解码 Parquet
        val_batches = list(val_loader)
        print(f"已预加载验证集: {len(val_batches)} 批次", flush=True)

    best_path = trainer.fit(
        train_loader=loader,
        val_loader=val_batches,
        resume=args.resume,
        stop_after_chunks=args.stop_after_chunks,
    )
    print(f"训练结束，存档路径: {best_path}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        # 仅加载一次模型权重，但为每个席位克隆独立状态实例，避免 2v2 牌桌状态串扰
        shared_agent = NeuralAgent.from_checkpoint(ckpt_path, device=args.device)

        def cand_factory(seed: int) -> NeuralAgent:
            return shared_agent.clone(seed=seed)
    else:

        def cand_factory(seed: int) -> ShantenHeuristicAgent:
            return ShantenHeuristicAgent(seed=seed)

    if args.opponent_checkpoint:
        opp_shared = NeuralAgent.from_checkpoint(
            Path(args.opponent_checkpoint), device=args.device
        )

        def opp_factory(seed: int) -> NeuralAgent:
            return opp_shared.clone(seed=seed)
    elif args.opponent == "random":

        def opp_factory(seed: int) -> RandomBaselineAgent:
            return RandomBaselineAgent(seed=seed)
    else:

        def opp_factory(seed: int) -> ShantenHeuristicAgent:
            return ShantenHeuristicAgent(seed=seed)

    report = run_duplicate_wall_arena(
        candidate_factory=cand_factory,
        opponent_factory=opp_factory,
        num_seeds=args.seeds,
        mode=args.mode,
        base_seed=args.base_seed,
        save_sample_log_path=args.save_sample_log,
    )
    print(
        json.dumps(
            {
                "mode": report.mode,
                "num_seeds": report.num_seeds,
                "num_games": report.num_games,
                "avg_rank": report.avg_rank,
                "rank_ci95": list(report.rank_ci95),
                "rank_rates": list(report.rank_rates),
                "win_rate": report.win_rate,
                "deal_in_rate": report.deal_in_rate,
                "call_rate": report.call_rate,
                "riichi_rate": report.riichi_rate,
                "sample_log_path": report.sample_log_path,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    agent = NeuralAgent.from_checkpoint(Path(args.checkpoint), device=args.device)
    report = analyze_replay(
        replay_path=Path(args.replay),
        seat=args.seat,
        agent=agent,
        input_format=args.format,
        rule_preset=args.rule,
    )
    md_text = export_report_markdown(report, path=args.output_md)
    if args.output_json:
        export_report_json(report, path=args.output_json)
    if not args.output_md:
        print(md_text)
    else:
        print(f"复盘报告已写入: {args.output_md}（有效决策 {report.total_decisions} 步）")
    return 0


def _cmd_mjai_bot(args: argparse.Namespace) -> int:
    forward_argv = ["--seat", str(args.seat), "--device", args.device, "--seed", str(args.seed)]
    if args.checkpoint:
        forward_argv.extend(["--checkpoint", args.checkpoint])
    else:
        forward_argv.extend(["--baseline", args.baseline])
    return mjai_adapter_mod.main(forward_argv)


def build_parser() -> argparse.ArgumentParser:
    """构建 nonoka 根命令行解析器与 6 个子命令。"""
    parser = argparse.ArgumentParser(
        prog="nonoka",
        description="NonokaBot 四人立直麻将 AI 训练、评测与复盘统一 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. download
    p_dl = sub.add_parser("download", help="下载天凤凤凰桌 Parquet 分片并可选构建去重划分清单")
    p_dl.add_argument("--shards", type=str, default="0-0", help="分片索引，如 0-0 / 0,1,2 / 0-23")
    p_dl.add_argument("--dest", type=str, default="data/raw", help="分片保存目录")
    p_dl.add_argument("--build-manifest", action="store_true", help="下载后构建冻结划分清单")
    p_dl.add_argument("--manifest-dir", type=str, default="data/manifests", help="清单目录")
    p_dl.add_argument("--val-count", type=int, default=3000, help="验证集指纹组数")
    p_dl.add_argument("--test-count", type=int, default=3000, help="测试集指纹组数")
    p_dl.add_argument("--seed", type=int, default=2026, help="划分随机种子")
    p_dl.add_argument(
        "--force-rebuild-manifest",
        action="store_true",
        help="强制覆盖并重建已有冻结划分清单（默认复用）",
    )
    p_dl.set_defaults(func=_cmd_download)

    # 1.5 cache
    p_ca = sub.add_parser("cache", help="将训练集 Parquet 预解码为紧凑 zstd 缓存分片")
    p_ca.add_argument("--data-dir", type=str, required=True, help="Parquet 分片所在目录")
    p_ca.add_argument("--out-dir", type=str, required=True, help="zstd 缓存输出目录")
    p_ca.add_argument(
        "--manifest-dir", type=str, default="", help="冻结划分清单目录（排除 val/test）"
    )
    p_ca.add_argument("--chunk-size-games", type=int, default=500, help="每个缓存分片包含的对局数")
    p_ca.add_argument("--compression-level", type=int, default=3, help="zstd 压缩等级")
    p_ca.add_argument("--num-workers", type=int, default=2, help="解码线程数")
    p_ca.set_defaults(func=_cmd_cache)

    # 2. benchmark
    p_bm = sub.add_parser("benchmark", help="实测端到端解码与 GPU 训练绝对吞吐量")
    p_bm.add_argument("--data-dir", type=str, required=True, help="Parquet 分片所在目录")
    p_bm.add_argument(
        "--model-config", type=str, default="configs/model_small.yaml", help="模型配置"
    )
    p_bm.add_argument(
        "--train-config", type=str, default="configs/train_tier0.yaml", help="训练配置"
    )
    p_bm.add_argument("--duration", type=float, default=60.0, help="基准时长（秒）")
    p_bm.add_argument("--target-samples", type=int, default=100_000_000, help="目标样本总数")
    p_bm.add_argument("--device", type=str, default="auto", help="计算设备 cpu/cuda/auto")
    p_bm.add_argument(
        "--num-workers", type=int, default=None, help="覆盖配置中的多进程解码 worker 数"
    )
    p_bm.add_argument("--prefetch-batches", type=int, default=4, help="后台异步预取批次数")
    p_bm.add_argument(
        "--compile", action="store_true", help="CUDA 下启用 torch.compile(dynamic=True)"
    )
    p_bm.add_argument("--reverse-shards", action="store_true", help="倒序读取 Parquet 分片")
    p_bm.set_defaults(func=_cmd_benchmark)

    # 3. train
    p_tr = sub.add_parser("train", help="执行微块精确一次恢复的监督学习训练")
    p_tr.add_argument("--data-dir", type=str, required=True, help="Parquet 分片所在目录")
    p_tr.add_argument("--model-config", type=str, required=True, help="模型 YAML 配置")
    p_tr.add_argument("--train-config", type=str, required=True, help="训练 YAML 配置")
    p_tr.add_argument("--save-dir", type=str, default="checkpoints", help="存档目录")
    p_tr.add_argument("--log-dir", type=str, default="runs", help="TensorBoard 日志目录")
    p_tr.add_argument("--manifest-dir", type=str, default="", help="冻结划分清单目录（防泄漏）")
    p_tr.add_argument("--resume", type=str, default="auto", help="恢复策略 auto/none/路径")
    p_tr.add_argument("--device", type=str, default="auto", help="计算设备 cpu/cuda/auto")
    p_tr.add_argument("--stop-after-chunks", type=int, default=None, help="最多训练 N 个微块后停止")
    p_tr.add_argument("--val-max-games", type=int, default=150, help="验证集抽样局数上限")
    p_tr.add_argument(
        "--num-workers", type=int, default=None, help="覆盖配置中的多进程解码 worker 数"
    )
    p_tr.add_argument("--prefetch-batches", type=int, default=4, help="后台异步预取批次数")
    p_tr.add_argument(
        "--compile", action="store_true", help="CUDA 下启用 torch.compile(dynamic=True)"
    )
    p_tr.add_argument("--reverse-shards", action="store_true", help="倒序读取 Parquet 分片")
    p_tr.add_argument("--total-steps", type=int, default=None, help="覆盖配置中的 total_steps")
    p_tr.set_defaults(func=_cmd_train)

    # 4. eval
    p_ev = sub.add_parser("eval", help="运行同牌山四座位轮换竞技场")
    p_ev.add_argument("--checkpoint", type=str, default="", help="候选模型存档（留空则测向听基线）")
    p_ev.add_argument(
        "--opponent", choices=["random", "shanten"], default="shanten", help="对手基线"
    )
    p_ev.add_argument(
        "--opponent-checkpoint",
        type=str,
        default="",
        help="对手模型存档路径（指定后覆盖 --opponent 基线，支持模型间 2v2/1v3 对决）",
    )
    p_ev.add_argument("--seeds", type=int, default=100, help="牌山种子数")
    p_ev.add_argument("--mode", choices=["1v3", "2v2"], default="1v3", help="对阵模式")
    p_ev.add_argument("--base-seed", type=int, default=2026, help="起始随机种子")
    p_ev.add_argument("--device", type=str, default="auto", help="计算设备 cpu/cuda/auto")
    p_ev.add_argument("--save-sample-log", type=str, default=None, help="保存首局 MJAI .jsonl 路径")
    p_ev.set_defaults(func=_cmd_eval)

    # 5. analyze
    p_an = sub.add_parser("analyze", help="对单场牌谱执行客观分层逐打复盘")
    p_an.add_argument("--replay", type=str, required=True, help="牌谱文件路径")
    p_an.add_argument("--seat", type=int, required=True, choices=[0, 1, 2, 3], help="分析席位")
    p_an.add_argument("--checkpoint", type=str, required=True, help="模型存档路径")
    p_an.add_argument(
        "--format", choices=["auto", "mjai", "mjsoul"], default="auto", help="牌谱格式"
    )
    p_an.add_argument("--rule", choices=["tenhou", "mjsoul"], default="tenhou", help="规则预设")
    p_an.add_argument("--output-md", type=str, default=None, help="导出 Markdown 报告路径")
    p_an.add_argument("--output-json", type=str, default=None, help="导出 JSON 报告路径")
    p_an.add_argument("--device", type=str, default="auto", help="计算设备 cpu/cuda/auto")
    p_an.set_defaults(func=_cmd_analyze)

    # 6. mjai-bot
    p_mb = sub.add_parser("mjai-bot", help="启动本地标准 MJAI v1 stdin/stdout Bot")
    p_mb.add_argument("--seat", type=int, required=True, choices=[0, 1, 2, 3], help="席位编号")
    group = p_mb.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=str, help="模型存档路径")
    group.add_argument("--baseline", choices=["random", "shanten"], help="内置基线智能体")
    p_mb.add_argument("--device", type=str, default="auto", help="计算设备 cpu/cuda/auto")
    p_mb.add_argument("--seed", type=int, default=0, help="基线随机种子")
    p_mb.set_defaults(func=_cmd_mjai_bot)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
