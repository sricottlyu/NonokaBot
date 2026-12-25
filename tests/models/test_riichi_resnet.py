"""RiichiResNet 双头网络与 SuitAwareConv1d 边界隔离/置换等变测试。"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from nonoka_bot.config import load_model_config
from nonoka_bot.models.riichi_resnet import RiichiResNet, SuitAwareConv1d, SuitAwareResBlock


def test_no_batchnorm_anywhere() -> None:
    cfg = load_model_config(Path("configs/model_small.yaml"))
    model = RiichiResNet(cfg)
    for mod in model.modules():
        assert not isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))


def test_suit_conv_boundary_isolation_and_block_equivariance() -> None:
    torch.manual_seed(42)
    conv = SuitAwareConv1d(16, 16)
    conv.eval()
    x1 = torch.randn(2, 16, 34)
    x2 = x1.clone()
    # 扰动 1p（index=9），确认 9m（index=8）在 SuitAwareConv1d 内输出绝对零变化
    x2[:, :, 9] += 5.0
    with torch.no_grad():
        y1 = conv(x1)
        y2 = conv(x2)
    assert torch.all(y1[:, :, 0:9] == y2[:, :, 0:9])
    assert not torch.allclose(y1[:, :, 9], y2[:, :, 9])

    # 对完整 SuitAwareResBlock 互换万子 [0:9] 与筒子 [9:18]，断言输出严格置换等变
    block = SuitAwareResBlock(channels=16, num_groups=4, dropout=0.0)
    block.eval()
    x_swapped = x1.clone()
    x_swapped[:, :, 0:9] = x1[:, :, 9:18]
    x_swapped[:, :, 9:18] = x1[:, :, 0:9]
    with torch.no_grad():
        out_orig = block(x1)
        out_swap = block(x_swapped)
    assert torch.allclose(out_orig[:, :, 0:9], out_swap[:, :, 9:18], atol=1e-5)
    assert torch.allclose(out_orig[:, :, 9:18], out_swap[:, :, 0:9], atol=1e-5)
    assert torch.allclose(out_orig[:, :, 18:34], out_swap[:, :, 18:34], atol=1e-5)


def test_model_preset_shapes_and_param_counts() -> None:
    x = torch.randn(2, 146, 34)
    mask = torch.ones(2, 84, dtype=torch.bool)
    mask[:, 10:20] = False

    bounds = {
        "configs/model_small.yaml": (1_000_000, 3_500_000),
        "configs/model_base.yaml": (7_000_000, 16_000_000),
        "configs/model_large.yaml": (18_000_000, 40_000_000),
    }
    for path_str, (lo, hi) in bounds.items():
        cfg = load_model_config(Path(path_str))
        model = RiichiResNet(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        assert lo <= n_params <= hi, f"{path_str}: params={n_params} not in [{lo}, {hi}]"
        if "small" in path_str:
            p_logits, v_logits = model(x, mask)
            assert p_logits.shape == (2, 84)
            assert v_logits.shape == (2, 4)
            assert torch.all(p_logits[:, 10:20] <= -1e8)


def test_v2_model_presets_and_v1_state_dict_compatibility() -> None:
    """验证 v2 模型预设（174 通道、零 BatchNorm）以及 v1 权重对 value_dropout 的键名兼容。"""
    x_v2 = torch.randn(2, 174, 34)
    mask = torch.ones(2, 84, dtype=torch.bool)
    mask[:, 5:10] = False

    v2_bounds = {
        "configs/model_v2_base.yaml": (7_000_000, 16_000_000),
        "configs/model_v2_flagship.yaml": (28_000_000, 50_000_000),
    }
    for path_str, (lo, hi) in v2_bounds.items():
        cfg = load_model_config(Path(path_str))
        assert cfg.feature_version == "v2"
        assert cfg.in_channels == 174
        assert cfg.value_dropout > 0.0
        model = RiichiResNet(cfg)
        for mod in model.modules():
            assert not isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
        n_params = sum(p.numel() for p in model.parameters())
        assert lo <= n_params <= hi, f"{path_str}: params={n_params} not in [{lo}, {hi}]"
        if "v2_base" in path_str:
            p_logits, v_logits = model(x_v2, mask)
            assert p_logits.shape == (2, 84)
            assert v_logits.shape == (2, 4)
            assert torch.all(p_logits[:, 5:10] <= -1e8)

    # 验证旧 v1 权重（value_dropout=0.0）可直接 load_state_dict 到开启 value_dropout=0.2 的模型
    from nonoka_bot.config import ModelConfig

    cfg_v1 = ModelConfig(preset="tiny", channels=32, num_blocks=2, num_attn_layers=1, attn_heads=4)
    cfg_drop = ModelConfig(
        preset="tiny",
        channels=32,
        num_blocks=2,
        num_attn_layers=1,
        attn_heads=4,
        value_dropout=0.2,
    )
    m_v1 = RiichiResNet(cfg_v1)
    m_drop = RiichiResNet(cfg_drop)
    m_drop.load_state_dict(m_v1.state_dict())
    m_v1.eval()
    m_drop.eval()
    x_v1 = torch.randn(2, 146, 34)
    p1, v1 = m_v1(x_v1, mask)
    p2, v2 = m_drop(x_v1, mask)
    assert torch.allclose(p1, p2)
    assert torch.allclose(v1, v2)
