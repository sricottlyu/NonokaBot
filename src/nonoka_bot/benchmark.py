"""起飞前数据 I/O 与端到端 GPU 训练吞吐基准探针。

不仅衡量 data_samples_per_sec / gpu_samples_per_sec 匹配比（避免 GPU 干等），
还实测包含前向、反向、梯度裁剪与优化器更新的绝对吞吐量
effective_train_samples_per_sec，据此反推实际训练耗时与 Colab CU 预算。
"""

from __future__ import annotations

import time
from typing import Any

import torch

from nonoka_bot.training.trainer import configure_amp, enable_cuda_fast_math, train_single_step


def run_throughput_benchmark(
    loader: Any,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    duration_sec: float = 60.0,
    target_samples: int = 100_000_000,
    max_grad_norm: float = 1.0,
    precision: str = "fp32",
    value_weight: float = 0.25,
    compile_model: bool = False,
    warmup_steps: int = 3,
) -> dict[str, float]:
    """运行限时端到端基准测试（复用正式训练 AMP/TF32 单步更新）并返回吞吐指标。"""
    enable_cuda_fast_math(device)
    model.to(device)
    model.train()
    if compile_model and device.type == "cuda":
        model = torch.compile(model, dynamic=True)
    amp_enabled, amp_dtype, scaler = configure_amp(device, precision)

    it = iter(loader)

    # CUDA 预热（含 Triton 编译与显存池初始化），避免污染正式 60 秒稳态吞吐窗口
    if device.type == "cuda" and warmup_steps > 0:
        for _ in range(warmup_steps):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                try:
                    batch = next(it)
                except StopIteration:
                    break
            train_single_step(
                model,
                optimizer,
                batch,
                device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                scaler=scaler,
                value_weight=value_weight,
                max_grad_norm=max_grad_norm,
            )
            torch.cuda.synchronize()

    data_time = 0.0
    train_time = 0.0
    total_samples = 0
    steps = 0

    t_start = time.perf_counter()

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

        tg0 = time.perf_counter()
        train_single_step(
            model,
            optimizer,
            batch,
            device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            scaler=scaler,
            value_weight=value_weight,
            max_grad_norm=max_grad_norm,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        tg1 = time.perf_counter()
        train_time += tg1 - tg0

        total_samples += int(batch.features.shape[0])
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
