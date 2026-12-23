"""掩码联合损失函数（float32 数值安全）与 6 大动作类别指标追踪器。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nonoka_bot.env.action_codec import ACTION_CATEGORIES, NUM_ACTIONS, action_id_to_category

# 预构建 0..83 到类别索引的查表张量
_CATEGORY_TO_IDX = {name: i for i, name in enumerate(ACTION_CATEGORIES)}
_ACTION_TO_CAT_IDX = [_CATEGORY_TO_IDX[action_id_to_category(i)] for i in range(NUM_ACTIONS)]


@dataclass(frozen=True)
class LossBreakdown:
    """单批次损失拆分。"""

    total: torch.Tensor
    policy_loss: torch.Tensor
    value_loss: torch.Tensor


def compute_joint_loss(
    policy_logits: torch.Tensor,
    value_logits: torch.Tensor,
    target_actions: torch.Tensor,
    target_ranks: torch.Tensor,
    legal_mask: torch.Tensor,
    value_weight: float = 0.25,
) -> LossBreakdown:
    """在 float32 精度下计算合法掩码策略交叉熵 + 终局顺位价值交叉熵。

    注意：即便外层开启了 bfloat16/float16 autocast，也强制转为 float32 做掩码与
    cross_entropy，杜绝非法槽位梯度泄漏或溢出 NaN。
    """
    masked_logits = policy_logits.float().masked_fill(~legal_mask.bool(), -1e9)
    policy_loss = F.cross_entropy(masked_logits, target_actions.long())
    value_loss = F.cross_entropy(value_logits.float(), target_ranks.long())
    total = policy_loss + float(value_weight) * value_loss
    return LossBreakdown(total=total, policy_loss=policy_loss, value_loss=value_loss)


class CategoryAccuracyTracker:
    """追踪整体 Top-1 / Top-3、6 大动作类别准确率以及 Value Head Brier 分数。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0
        self.top1_correct = 0
        self.top3_correct = 0
        self.brier_sum = 0.0
        self.cat_total = [0] * len(ACTION_CATEGORIES)
        self.cat_correct = [0] * len(ACTION_CATEGORIES)

    @torch.no_grad()
    def update(
        self,
        policy_logits: torch.Tensor,
        legal_mask: torch.Tensor,
        target_actions: torch.Tensor,
        value_logits: torch.Tensor,
        target_ranks: torch.Tensor,
    ) -> None:
        masked = policy_logits.detach().float().masked_fill(~legal_mask.bool(), -1e9)
        targets = target_actions.detach().long()
        bsz = int(targets.shape[0])
        if bsz == 0:
            return

        top3 = masked.topk(k=min(3, NUM_ACTIONS), dim=-1).indices
        preds = top3[:, 0]

        self.total += bsz
        self.top1_correct += int((preds == targets).sum().item())
        self.top3_correct += int((top3 == targets.unsqueeze(-1)).any(dim=-1).sum().item())

        # 计算 4 类顺位概率的 Brier 分数（越小越准）
        rank_probs = torch.softmax(value_logits.detach().float(), dim=-1)
        one_hot = F.one_hot(target_ranks.detach().long(), num_classes=4).float()
        self.brier_sum += float(((rank_probs - one_hot) ** 2).sum(dim=-1).sum().item())

        cat_lut = torch.tensor(_ACTION_TO_CAT_IDX, device=targets.device, dtype=torch.long)
        target_cats = cat_lut[targets]
        correct_flags = (preds == targets)
        for ci in range(len(ACTION_CATEGORIES)):
            c_mask = target_cats == ci
            c_count = int(c_mask.sum().item())
            if c_count > 0:
                self.cat_total[ci] += c_count
                self.cat_correct[ci] += int((correct_flags & c_mask).sum().item())

    def compute(self) -> dict[str, float]:
        denom = max(self.total, 1)
        out: dict[str, float] = {
            "top1": self.top1_correct / denom,
            "top3": self.top3_correct / denom,
            "val_brier": self.brier_sum / denom,
        }
        for ci, name in enumerate(ACTION_CATEGORIES):
            out[f"acc_{name}"] = (
                self.cat_correct[ci] / self.cat_total[ci] if self.cat_total[ci] > 0 else 0.0
            )
        return out
