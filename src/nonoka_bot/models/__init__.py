"""神经网络模型定义模块。"""

from __future__ import annotations

from nonoka_bot.models.riichi_resnet import (
    RiichiResNet,
    SqueezeExcitation1d,
    SuitAwareConv1d,
    SuitAwareResBlock,
)

__all__ = [
    "RiichiResNet",
    "SqueezeExcitation1d",
    "SuitAwareConv1d",
    "SuitAwareResBlock",
]
