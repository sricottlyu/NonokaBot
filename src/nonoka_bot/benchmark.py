"""起飞前数据 I/O 与端到端 GPU 训练吞吐基准探针。

不仅衡量 data_samples_per_sec / gpu_samples_per_sec 匹配比（避免 GPU 干等），
还实测包含前向、反向、梯度裁剪与优化器更新的绝对吞吐量
effective_train_samples_per_sec，据此反推实际训练耗时与 Colab CU 预算。
"""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn.functional as F


def run_throughput_benchmark(
    loader: Any,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    duration_sec: float = 60.0,
    target_samples: int = 100_000_000,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """运行限时端到端基准测试并返回吞吐与预计耗时指标。"""
    model.to(device)
    model.train()

    data_time = 0.0
    train_time = 0.0
    total_samples = 0
    steps = 0

    t_start = time.perf_counter()
    it = iter(loader)

    while (time.perf_counter() - t_start) < duration_sec:
        td0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            try:
                batch = next(it)
            except StopIteration:
                break
        td1 = time.perf_counter()
        data_time += td1 - td0

        x = batch.features.to(device=device, dtype=torch.float32, non_blocking=True)
        mask = batch.legal_mask.to(device=device, non_blocking=True)
        y_act = batch.target_action.to(device=device, non_blocking=True)
        y_rank = batch.final_rank.to(device=device, non_blocking=True)

        tg0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        policy_logits, value_logits = model(x, mask)
        masked = policy_logits.float().masked_fill(~mask, -1e9)
        loss = F.cross_entropy(masked, y_act) + 0.25 * F.cross_entropy(value_logits.float(), y_rank)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        tg1 = time.perf_counter()
        train_time += tg1 - tg0

        total_samples += int(x.shape[0])
        steps += 1

    wall = max(data_time + train_time, 1e-6)
    data_sps = total_samples / max(data_time, 1e-6)
    gpu_sps = total_samples / max(train_time, 1e-6)
    effective_sps = total_samples / wall
    ratio = data_sps / max(gpu_sps, 1e-6)
    projected_hours = (target_samples / max(effective_sps, 1e-6)) / 3600.0

    return {
        "steps": float(steps),
        "total_samples": float(total_samples),
        "data_samples_per_sec": float(data_sps),
        "gpu_samples_per_sec": float(gpu_sps),
        "effective_train_samples_per_sec": float(effective_sps),
        "data_to_gpu_ratio": float(ratio),
        "projected_hours_for_target": float(projected_hours),
    }
