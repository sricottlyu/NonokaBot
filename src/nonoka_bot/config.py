"""项目配置数据类与 YAML 加载工具。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModelConfig:
    """RiichiResNet 模型结构超参数。"""

    preset: str = "base"
    in_channels: int = 146
    num_actions: int = 84
    channels: int = 256
    num_blocks: int = 16
    num_attn_layers: int = 2
    attn_heads: int = 8
    dropout: float = 0.05
    feature_version: str = "v1"
    value_dropout: float = 0.0


@dataclass(frozen=True)
class TrainConfig:
    """训练循环、微块断点与吞吐门禁配置。"""

    tier: str = "tier1"
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    min_lr: float = 1e-5
    max_grad_norm: float = 1.0
    value_weight: float = 0.25
    ema_decay: float = 0.0
    ema_warmup: bool = True
    total_steps: int = 24000
    chunk_size_games: int = 2000
    ring_buffer_size: int = 16384
    num_workers: int = 4
    precision: str = "bf16"
    val_interval_steps: int = 1000
    desync_abort_ratio: float = 0.01
    use_compact_cache: bool = False
    target_samples_per_sec_min: float = 1500.0


@dataclass(frozen=True)
class EvalConfig:
    """同牌山轮换竞技场与逐打牌谱分析配置。"""

    num_seeds: int = 100
    mode: str = "1v3"
    base_seed: int = 2026
    temperature: float = 0.0
    rank_points: tuple[float, float, float, float] = (90.0, 45.0, 0.0, -135.0)


def load_yaml_config(path: Path) -> dict[str, Any]:
    """从 YAML 文件读取配置字典并校验根节点类型。"""
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件根节点必须是映射对象: {path}")
    return data


def load_model_config(path: Path) -> ModelConfig:
    """从 YAML 文件加载 ModelConfig。"""
    raw = load_yaml_config(path)
    return ModelConfig(**raw)


def load_train_config(path: Path) -> TrainConfig:
    """从 YAML 文件加载 TrainConfig。"""
    raw = load_yaml_config(path)
    return TrainConfig(**raw)


def load_eval_config(path: Path | None = None) -> EvalConfig:
    """加载 EvalConfig；未指定路径时返回默认天凤七段评测参数。"""
    if path is None:
        return EvalConfig()
    raw = load_yaml_config(path)
    if "rank_points" in raw:
        raw["rank_points"] = tuple(float(v) for v in raw["rank_points"])
    return EvalConfig(**raw)
