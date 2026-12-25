"""RiichiResNet：花色感知权重共享残差卷积 + 轻量 Transformer + 双头输出。

核心设计要点：
1. SuitAwareConv1d 物理切分万子 [0:9]、筒子 [9:18]、索子 [18:27] 并共享同一组 k=3 卷积权重，
   既守住花色边界条件（绝不让 9m 和 1p 混卷），又充分利用万筒索置换对称性；
   字牌 [27:34] 使用独立 k=1 卷积。
2. 全程使用 GroupNorm 与 Pre-LN LayerNorm，禁用 BatchNorm，保障流式训练与第二阶段 PPO 微调稳定性。
3. 顶层轻量 Transformer 在 34 个牌位 token 上做自注意力，捕捉跨花色长程关系。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nonoka_bot.config import ModelConfig
from nonoka_bot.env.action_codec import NUM_ACTIONS
from nonoka_bot.env.encoder import NUM_TILE_TYPES


class SuitAwareConv1d(nn.Module):
    """按花色物理切分并共享权重的 1D 卷积层。"""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.suit_conv = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.honor_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 形状: [B, C, 34]
        manzu = self.suit_conv(x[:, :, 0:9])
        pinzu = self.suit_conv(x[:, :, 9:18])
        souzu = self.suit_conv(x[:, :, 18:27])
        honors = self.honor_conv(x[:, :, 27:34])
        return torch.cat([manzu, pinzu, souzu, honors], dim=-1)


class SqueezeExcitation1d(nn.Module):
    """SE 全局通道注意力模块（对牌位维度全局平均池化后重加权各通道）。"""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.mean(dim=-1)  # [B, C]
        scale = F.silu(self.fc1(scale))
        scale = torch.sigmoid(self.fc2(scale)).unsqueeze(-1)
        return x * scale


class SuitAwareResBlock(nn.Module):
    """花色感知残差块（GroupNorm + SiLU + SE 注意力，零 BatchNorm）。"""

    def __init__(self, channels: int, num_groups: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        groups = num_groups if channels % num_groups == 0 else 1
        self.conv1 = SuitAwareConv1d(channels, channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = SuitAwareConv1d(channels, channels)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.se = SqueezeExcitation1d(channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.dropout(h)
        h = self.norm2(self.conv2(h))
        h = self.se(h)
        return F.silu(x + h)


class RiichiResNet(nn.Module):
    """四人立直麻将双头策略-价值网络。"""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.channels
        groups = 8 if d % 8 == 0 else 1

        # Stem：将 146 维输入通道投影到主干宽度 D
        self.stem = nn.Sequential(
            nn.Conv1d(cfg.in_channels, d, kernel_size=1, bias=False),
            nn.GroupNorm(groups, d),
            nn.SiLU(),
        )

        # 花色感知残差主干
        self.blocks = nn.ModuleList(
            [
                SuitAwareResBlock(d, num_groups=groups, dropout=cfg.dropout)
                for _ in range(cfg.num_blocks)
            ]
        )

        # 顶层轻量 Pre-LN Transformer（仅 34x34 注意力矩阵）
        self.pos_emb = nn.Parameter(torch.zeros(1, NUM_TILE_TYPES, d))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        if cfg.num_attn_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.attn_heads,
                dim_feedforward=d * 2,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=cfg.num_attn_layers, enable_nested_tensor=False
            )
        else:
            self.transformer = nn.Identity()
        self.final_norm = nn.LayerNorm(d)

        # 策略头空间分支：为 0..33 普通切牌与 47..80 暗/加杠输出空间对齐 logits
        self.policy_spatial = nn.Sequential(
            nn.Conv1d(d, d // 2, kernel_size=1, bias=False),
            nn.GroupNorm(8 if (d // 2) % 8 == 0 else 1, d // 2),
            nn.SiLU(),
            nn.Conv1d(d // 2, 2, kernel_size=1),
        )
        # 策略头全局分支：输出 34..46（赤 5 切牌、立直、吃碰大明杠）与 81..83（和/九种/过）共 16 维
        self.policy_global = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, 16),
        )

        # 价值头：预测本场半庄终局 4 顺位概率分布
        self.value_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.SiLU(),
            nn.Linear(d, 4),
        )

    def forward(
        self,
        x: torch.Tensor,
        legal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """前向传播。

        参数：
            x: 形状 [B, 146, 34]
            legal_mask: 可选布尔张量 [B, 84]；传入时在 float32 精度下将非法动作置为 -1e9
        返回：
            (policy_logits [B, 84], value_logits [B, 4])
        """
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)

        # 转为 [B, 34, D] 进入 Pre-LN Transformer
        tokens = h.transpose(1, 2) + self.pos_emb
        tokens = self.final_norm(self.transformer(tokens))
        h = tokens.transpose(1, 2)  # [B, D, 34]

        # 全局均值 + 最大池化特征 [B, 2D]
        g_mean = h.mean(dim=-1)
        g_max = h.amax(dim=-1)
        g = torch.cat([g_mean, g_max], dim=-1)

        # 组装精确顺序的 84 维策略 logits
        sp = self.policy_spatial(h)  # [B, 2, 34]
        discard_logits = sp[:, 0, :]  # 0..33
        kan_logits = sp[:, 1, :]      # 47..80
        gl = self.policy_global(g)    # [B, 16] -> 13 维 (34..46) + 3 维 (81..83)

        policy_logits = torch.cat(
            [discard_logits, gl[:, :13], kan_logits, gl[:, 13:16]],
            dim=-1,
        )
        assert policy_logits.shape[-1] == NUM_ACTIONS

        if legal_mask is not None:
            policy_logits = policy_logits.float().masked_fill(~legal_mask, -1e9)

        if self.cfg.value_dropout > 0.0:
            # 保持与 v1 完全相同的 value_head.0 / value_head.2 权重键名
            g_v = F.dropout(g, p=self.cfg.value_dropout, training=self.training)
            hv = self.value_head[1](self.value_head[0](g_v))
            hv = F.dropout(hv, p=self.cfg.value_dropout, training=self.training)
            value_logits = self.value_head[2](hv)
        else:
            value_logits = self.value_head(g)
        return policy_logits, value_logits
