"""掩码联合损失数值稳定性（BF16/FP16）、非法梯度零化与极小批次过拟合测试。"""

from __future__ import annotations

from pathlib import Path

import torch

from nonoka_bot.config import load_model_config
from nonoka_bot.models.riichi_resnet import RiichiResNet
from nonoka_bot.training.loss import CategoryAccuracyTracker, compute_joint_loss


def test_masked_joint_loss_fp32_safe_and_zero_illegal_grad() -> None:
    torch.manual_seed(0)
    raw_policy = torch.randn(8, 84, requires_grad=True)
    raw_value = torch.randn(8, 4, requires_grad=True)
    mask = torch.zeros(8, 84, dtype=torch.bool)
    mask[:, :12] = True
    target_actions = torch.arange(8) % 12
    target_ranks = torch.arange(8) % 4

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        breakdown = compute_joint_loss(
            raw_policy, raw_value, target_actions, target_ranks, mask, value_weight=0.25
        )
    assert torch.isfinite(breakdown.total)
    assert torch.isfinite(breakdown.policy_loss)
    assert torch.isfinite(breakdown.value_loss)
    breakdown.total.backward()
    assert raw_policy.grad is not None
    assert torch.all(raw_policy.grad[:, 12:] == 0.0)


def test_category_accuracy_tracker() -> None:
    logits = torch.full((4, 84), -10.0)
    mask = torch.ones(4, 84, dtype=torch.bool)
    targets = torch.tensor([0, 38, 44, 83], dtype=torch.long)  # discard, chi, pon, pass
    logits[0, 0] = 5.0
    logits[1, 38] = 5.0
    logits[2, 44] = 5.0
    logits[3, 0] = 5.0  # 故意判错 pass
    value_logits = torch.zeros(4, 4)
    target_ranks = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    tracker = CategoryAccuracyTracker()
    tracker.update(logits, mask, targets, value_logits, target_ranks)
    metrics = tracker.compute()
    assert metrics["top1"] == 0.75
    assert metrics["acc_discard"] == 1.0
    assert metrics["acc_chi"] == 1.0
    assert metrics["acc_pon"] == 1.0
    assert metrics["acc_pass"] == 0.0
    assert 0.0 <= metrics["val_brier"] <= 2.0


def test_tiny_batch_overfit_sanity() -> None:
    torch.manual_seed(123)
    cfg = load_model_config(Path("configs/model_small.yaml"))
    model = RiichiResNet(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    x = torch.randn(32, 146, 34)
    mask = torch.zeros(32, 84, dtype=torch.bool)
    mask[:, :14] = True
    y_act = torch.randint(0, 14, (32,))
    y_rank = torch.randint(0, 4, (32,))

    first_loss = None
    last_loss = None
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        p_logits, v_logits = model(x, mask)
        lb = compute_joint_loss(p_logits, v_logits, y_act, y_rank, mask)
        if first_loss is None:
            first_loss = float(lb.total.item())
        last_loss = float(lb.total.item())
        lb.total.backward()
        opt.step()

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss * 0.1
    with torch.no_grad():
        p_logits, _ = model(x, mask)
        preds = p_logits.argmax(dim=-1)
        assert float((preds == y_act).float().mean().item()) == 1.0
