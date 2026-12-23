"""原子断点存档与安全加载工具（防 Colab 突然断连写坏权重）。"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    """使用同目录临时文件 + flush + fsync + os.replace 原子写入存档。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as fh:
        torch.save(payload, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def load_checkpoint(
    path: Path,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """安全加载存档（关闭 weights_only 限制以读取 optimizer / RNG / 游标元数据）。"""
    return torch.load(path, map_location=device, weights_only=False)
