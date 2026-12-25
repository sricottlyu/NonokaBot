"""AMP + EMA + TensorBoard + 微块精确一次恢复训练器。

设计特点：
1. 仅在微块完全排空环形缓冲区且完成梯度更新后推进 completed_chunk_cursor
   并原子写入 latest.pt，严格做到零漏样、零重复。
2. L4/A100 自动选用 bfloat16，T4 自动选用 float16 + GradScaler，CPU 自动回退 fp32。
3. 支持 AdamW 参数分组（Norm / bias / pos_emb 零权重衰减）以及带 warmup 的
   持久化 ModelEMA（latest.pt 存实时权重 + ema_state，best.pt/final.pt 直接导出 EMA 权重）。
4. 验证集策略交叉熵刷新最优时自动保存 best.pt，并向 TensorBoard 输出 6 类动作准确率。
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from nonoka_bot.config import TrainConfig
from nonoka_bot.models.riichi_resnet import RiichiResNet
from nonoka_bot.training.checkpoint import load_checkpoint, save_checkpoint_atomic
from nonoka_bot.training.loss import CategoryAccuracyTracker, LossBreakdown, compute_joint_loss


def enable_cuda_fast_math(device: torch.device) -> None:
    """在 CUDA 设备上开启 TF32 与 cuDNN Benchmark，提升现代 GPU（L4 / A100）训练吞吐。"""
    if device.type != "cuda":
        return
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def configure_amp(
    device: torch.device,
    precision: str,
) -> tuple[bool, torch.dtype, torch.amp.GradScaler | None]:
    """根据设备与精度配置统一返回 (amp_enabled, amp_dtype, scaler)。"""
    if device.type == "cuda" and precision == "bf16":
        return True, torch.bfloat16, None
    if device.type == "cuda" and precision == "fp16":
        return True, torch.float16, torch.amp.GradScaler("cuda")
    return False, torch.float32, None


def _build_adamw_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """构造 AdamW 参数分组：对 Norm、bias 及位置编码禁用 weight_decay。"""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        low = name.lower()
        if param.ndim < 2 or "pos_emb" in low or "norm" in low or low.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


class ModelEMA:
    """FP32 影子权重指数移动平均（支持动态 warmup、断线持久化与 compile 安全临时切换）。"""

    def __init__(
        self,
        model: torch.nn.Module,
        decay: float = 0.9995,
        warmup: bool = True,
    ) -> None:
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates: int = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone().to(dtype=torch.float32)
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def effective_decay(self) -> float:
        """返回当前步的实际衰减系数（启用 warmup 时避免前期残留随机初始化权重）。"""
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    def reset_from_model(self, model: torch.nn.Module) -> None:
        """用当前模型权重重置影子权重与更新计数（用于热启动精调）。"""
        self.num_updates = 0
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].copy_(param.detach().to(dtype=torch.float32))

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        """在优化器步进后原位更新影子权重。"""
        self.num_updates += 1
        d = self.effective_decay()
        one_minus_d = 1.0 - d
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(
                    param.detach().to(dtype=torch.float32), alpha=one_minus_d
                )

    @contextmanager
    def apply_to(self, model: torch.nn.Module) -> Iterator[None]:
        """在上下文内原位换入 EMA 权重并在退出时还原（不破坏 torch.compile 图结构）。"""
        backups: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backups[name] = param.data.detach().clone()
                    param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backups:
                        param.data.copy_(backups[name])

    def export_model_state(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """导出融合 EMA 权重后的完整 model_state（不含额外键名，下游推理零改动）。"""
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for name, shadow_t in self.shadow.items():
            if name in state:
                state[name] = (
                    shadow_t.detach()
                    .to(device=state[name].device, dtype=state[name].dtype)
                    .clone()
                )
        return state

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "warmup": self.warmup,
            "num_updates": self.num_updates,
            "shadow": {k: v.detach().cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.warmup = bool(state.get("warmup", self.warmup))
        self.num_updates = int(state.get("num_updates", 0))
        saved_shadow = state.get("shadow", {})
        for name, dst in self.shadow.items():
            if name in saved_shadow:
                dst.copy_(saved_shadow[name].to(device=dst.device, dtype=torch.float32))


def train_single_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Any,
    device: torch.device,
    *,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    scaler: torch.amp.GradScaler | None,
    value_weight: float,
    max_grad_norm: float,
) -> LossBreakdown:
    """执行单步前向、掩码联合损失、反向传播、梯度裁剪与优化器更新。

    供正式训练器与吞吐基准共用，确保测速精度与正式训练严格一致。
    """
    x = batch.features.to(device=device, dtype=torch.float32, non_blocking=True)
    mask = batch.legal_mask.to(device=device, non_blocking=True)
    y_act = batch.target_action.to(device=device, non_blocking=True)
    y_rank = batch.final_rank.to(device=device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=amp_enabled,
    ):
        p_logits, v_logits = model(x, mask)
    lb = compute_joint_loss(
        p_logits,
        v_logits,
        y_act,
        y_rank,
        mask,
        value_weight=value_weight,
    )

    if scaler is not None:
        scaler.scale(lb.total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        lb.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    return lb


@torch.no_grad()
def evaluate_model_on_loader(
    model: torch.nn.Module,
    val_loader: Any,
    device: torch.device,
    *,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    value_weight: float,
    return_sample_count: bool = False,
) -> dict[str, float] | tuple[dict[str, float], int]:
    """在验证集加载器上统一评估策略/价值损失、Top-1/Top-3、6 类准确率与 Brier 分数。"""
    was_training = model.training
    model.eval()
    tracker = CategoryAccuracyTracker()
    p_loss_sum = 0.0
    v_loss_sum = 0.0
    sample_sum = 0

    for batch in val_loader:
        x = batch.features.to(device=device, dtype=torch.float32, non_blocking=True)
        mask = batch.legal_mask.to(device=device, non_blocking=True)
        y_act = batch.target_action.to(device=device, non_blocking=True)
        y_rank = batch.final_rank.to(device=device, non_blocking=True)
        bsz = int(x.shape[0])

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=amp_enabled,
        ):
            p_logits, v_logits = model(x, mask)
        lb = compute_joint_loss(
            p_logits,
            v_logits,
            y_act,
            y_rank,
            mask,
            value_weight=value_weight,
        )
        p_loss_sum += float(lb.policy_loss.item()) * bsz
        v_loss_sum += float(lb.value_loss.item()) * bsz
        sample_sum += bsz
        tracker.update(p_logits, mask, y_act, v_logits, y_rank)

    metrics = tracker.compute()
    denom = max(sample_sum, 1)
    metrics["val_policy_loss"] = p_loss_sum / denom
    metrics["val_value_loss"] = v_loss_sum / denom
    if was_training:
        model.train()
    if return_sample_count:
        return metrics, sample_sum
    return metrics


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


class Trainer:
    """NonokaBot 监督学习训练器（支持微块精确一次恢复与持久化 EMA）。"""

    def __init__(
        self,
        model: RiichiResNet,
        train_cfg: TrainConfig,
        save_dir: Path,
        log_dir: Path,
        device: str | torch.device = "auto",
        manifest_id: str = "",
        shard_sequence: Sequence[str] | None = None,
        compile_model: bool = False,
    ) -> None:
        self.cfg = train_cfg
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.device = _resolve_device(device)
        self.manifest_id = str(manifest_id)
        self.shard_sequence: tuple[str, ...] = tuple(str(s) for s in (shard_sequence or ()))
        enable_cuda_fast_math(self.device)

        # 始终保留未包装的原始模型引用，确保存档键名不含 _orig_mod. 前缀
        self._raw_model = model.to(self.device)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        param_groups = _build_adamw_param_groups(self._raw_model, self.cfg.weight_decay)
        self.optimizer = torch.optim.AdamW(param_groups, lr=self.cfg.lr)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self._lr_lambda,
        )
        self.ema: ModelEMA | None = (
            ModelEMA(self._raw_model, decay=self.cfg.ema_decay, warmup=self.cfg.ema_warmup)
            if self.cfg.ema_decay > 0.0
            else None
        )

        if compile_model and self.device.type == "cuda":
            self.model: torch.nn.Module = torch.compile(self._raw_model, dynamic=True)
        else:
            self.model = self._raw_model

        # 按设备与配置启用混合精度（与 benchmark 共用同一套配置函数）
        self.amp_enabled, self.amp_dtype, self.scaler = configure_amp(
            self.device, self.cfg.precision
        )

        self.global_step = 0
        self.best_val_policy_loss = float("inf")
        self.completed_chunk_cursor: tuple[int, int] = (0, 0)

    def _lr_lambda(self, step: int) -> float:
        total = max(self.cfg.total_steps, 1)
        warmup = max(1, int(total * self.cfg.warmup_ratio))
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(1.0, float(step - warmup) / float(max(total - warmup, 1)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = self.cfg.min_lr / max(self.cfg.lr, 1e-12)
        return min_ratio + (1.0 - min_ratio) * cosine

    def _build_checkpoint_payload(self, *, use_ema_weights: bool = False) -> dict[str, Any]:
        use_ema = bool(use_ema_weights and self.ema is not None)
        model_state = (
            self.ema.export_model_state(self._raw_model)
            if use_ema and self.ema is not None
            else self._raw_model.state_dict()
        )
        payload: dict[str, Any] = {
            "model_state": model_state,
            "model_cfg": self._raw_model.cfg.__dict__,
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "best_val_policy_loss": self.best_val_policy_loss,
            "completed_chunk_cursor": self.completed_chunk_cursor,
            "manifest_id": self.manifest_id,
            "shard_sequence": list(self.shard_sequence),
            "chunk_size_games": int(self.cfg.chunk_size_games),
            "is_ema": use_ema,
            "rng_state": _capture_rng_state(),
        }
        if self.ema is not None:
            payload["ema_state"] = self.ema.state_dict()
        return payload

    def load_init_weights(self, ckpt_path: Path) -> None:
        """从已有存档仅热启动模型权重（用于两段式精调，保留新优化器与步数 0）。"""
        ckpt = load_checkpoint(Path(ckpt_path), device=self.device)
        src_cfg = ckpt.get("model_cfg", {})
        src_fv = str(src_cfg.get("feature_version", "v1"))
        dst_fv = str(getattr(self._raw_model.cfg, "feature_version", "v1"))
        if src_fv != dst_fv:
            raise ValueError(
                f"初始权重特征版本 ({src_fv}) 与当前模型 ({dst_fv}) 不一致，拒绝热启动"
            )
        src_ch = int(src_cfg.get("in_channels", self._raw_model.cfg.in_channels))
        if src_ch != int(self._raw_model.cfg.in_channels):
            raise ValueError(
                f"初始权重输入通道 ({src_ch}) 与当前模型 ({self._raw_model.cfg.in_channels}) "
                "不一致，拒绝热启动"
            )
        self._raw_model.load_state_dict(ckpt["model_state"])
        if self.ema is not None:
            self.ema.reset_from_model(self._raw_model)

    def restore_if_available(self, resume: str = "auto") -> tuple[int, int]:
        """按 resume 策略尝试加载 latest.pt 并校验清单、分片、块大小及 EMA 状态。"""
        if resume == "none":
            return (0, 0)
        latest_path = self.save_dir / "latest.pt"
        target_path = latest_path if resume == "auto" else Path(resume)
        if not target_path.exists():
            return (0, 0)
        ckpt = load_checkpoint(target_path, device=self.device)
        ckpt_manifest_id = str(ckpt.get("manifest_id", ""))
        if ckpt_manifest_id and self.manifest_id and ckpt_manifest_id != self.manifest_id:
            raise ValueError(
                f"断点存档的 manifest_id ({ckpt_manifest_id}) 与当前划分清单 "
                f"({self.manifest_id}) 不一致，拒绝续训以防验证/测试集泄漏"
            )
        ckpt_shards = tuple(str(s) for s in ckpt.get("shard_sequence", ()))
        if ckpt_shards and self.shard_sequence and ckpt_shards != self.shard_sequence:
            raise ValueError(
                f"断点存档的训练分片顺序 ({ckpt_shards}) 与当前分片顺序 "
                f"({self.shard_sequence}) 不一致，拒绝续训以防漏训或重复训练"
            )
        ckpt_chunk_size = ckpt.get("chunk_size_games")
        if (
            not self.cfg.use_compact_cache
            and ckpt_chunk_size is not None
            and int(ckpt_chunk_size) != int(self.cfg.chunk_size_games)
        ):
            raise ValueError(
                f"断点存档的微块大小 chunk_size_games ({int(ckpt_chunk_size)}) 与当前配置 "
                f"({int(self.cfg.chunk_size_games)}) 不一致，拒绝续训以防漏训或重复训练"
            )
        self._raw_model.load_state_dict(ckpt["model_state"])
        opt_state = ckpt.get("optimizer_state")
        if opt_state is not None:
            saved_groups = len(opt_state.get("param_groups", []))
            if saved_groups == len(self.optimizer.param_groups):
                self.optimizer.load_state_dict(opt_state)
            else:
                print(
                    f"[警告] 旧存档优化器参数组数 ({saved_groups}) 与当前分组 "
                    f"({len(self.optimizer.param_groups)}) 不同，已重新初始化优化器状态",
                    flush=True,
                )
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
        if self.ema is not None:
            if "ema_state" in ckpt:
                self.ema.load_state_dict(ckpt["ema_state"])
            else:
                self.ema.reset_from_model(self._raw_model)

        self.global_step = int(ckpt["global_step"])
        self.best_val_policy_loss = float(ckpt["best_val_policy_loss"])
        # 若微块中断前已写出更优的 best.pt，恢复时对齐其最优损失防止被次优结果覆盖
        best_path = self.save_dir / "best.pt"
        if best_path.exists() and best_path.resolve() != target_path.resolve():
            best_ckpt = load_checkpoint(best_path, device="cpu")
            best_mid = str(best_ckpt.get("manifest_id", ""))
            if not (best_mid and self.manifest_id and best_mid != self.manifest_id):
                if "best_val_policy_loss" in best_ckpt:
                    self.best_val_policy_loss = min(
                        self.best_val_policy_loss,
                        float(best_ckpt["best_val_policy_loss"]),
                    )
        cur = ckpt.get("completed_chunk_cursor", (0, 0))
        self.completed_chunk_cursor = (int(cur[0]), int(cur[1]))
        if "rng_state" in ckpt:
            _restore_rng_state(ckpt["rng_state"])
        return self.completed_chunk_cursor

    def evaluate_loader(self, val_loader: Any) -> dict[str, float]:
        """在验证集上评估（启用 EMA 时自动原位切换至 EMA 权重评估后还原）。"""
        ctx = self.ema.apply_to(self._raw_model) if self.ema is not None else nullcontext()
        with ctx:
            result = evaluate_model_on_loader(
                self.model,
                val_loader,
                self.device,
                amp_enabled=self.amp_enabled,
                amp_dtype=self.amp_dtype,
                value_weight=self.cfg.value_weight,
            )
        assert isinstance(result, dict)
        return result

    def fit(
        self,
        train_loader: Any,
        val_loader: Any | None = None,
        resume: str = "auto",
        on_batch_callback: Callable[[Any], None] | None = None,
        stop_after_chunks: int | None = None,
    ) -> Path:
        """执行训练主循环；仅在微块完全排空边界写入可恢复的 latest.pt。"""
        writer = SummaryWriter(log_dir=str(self.log_dir))
        chunks_finished_this_call = 0
        samples_this_call = 0
        t_fit_start = time.perf_counter()
        last_batch_chunk_complete = False
        best_path = self.save_dir / "best.pt"
        latest_path = self.save_dir / "latest.pt"
        final_path = self.save_dir / "final.pt"

        try:
            self.model.train()
            for batch in train_loader:
                lb = train_single_step(
                    self.model,
                    self.optimizer,
                    batch,
                    self.device,
                    amp_enabled=self.amp_enabled,
                    amp_dtype=self.amp_dtype,
                    scaler=self.scaler,
                    value_weight=self.cfg.value_weight,
                    max_grad_norm=self.cfg.max_grad_norm,
                )
                if self.ema is not None:
                    self.ema.update(self._raw_model)

                self.scheduler.step()
                self.global_step += 1
                samples_this_call += int(batch.features.shape[0])
                last_batch_chunk_complete = bool(batch.chunk_complete)

                if on_batch_callback is not None:
                    on_batch_callback(batch)

                writer.add_scalar("train/total_loss", float(lb.total.item()), self.global_step)
                writer.add_scalar(
                    "train/policy_loss", float(lb.policy_loss.item()), self.global_step
                )
                writer.add_scalar("train/value_loss", float(lb.value_loss.item()), self.global_step)
                writer.add_scalar(
                    "train/lr", float(self.scheduler.get_last_lr()[0]), self.global_step
                )

                # 严格只在微块边界推进游标并原子保存 latest.pt（保存实时权重 + ema_state）
                if batch.chunk_complete:
                    self.completed_chunk_cursor = tuple(batch.completed_chunk_cursor)
                    save_checkpoint_atomic(
                        latest_path,
                        self._build_checkpoint_payload(use_ema_weights=False),
                    )
                    chunks_finished_this_call += 1
                    sps = samples_this_call / max(time.perf_counter() - t_fit_start, 1e-6)
                    print(
                        f"[chunk] step={self.global_step} sps={sps:.1f} "
                        f"saved latest.pt cursor={self.completed_chunk_cursor}",
                        flush=True,
                    )
                    if (
                        stop_after_chunks is not None
                        and chunks_finished_this_call >= stop_after_chunks
                    ):
                        break

                if val_loader is not None and self.global_step % self.cfg.val_interval_steps == 0:
                    metrics = self.evaluate_loader(val_loader)
                    for k, v in metrics.items():
                        writer.add_scalar(f"val/{k}", v, self.global_step)
                    sps = samples_this_call / max(time.perf_counter() - t_fit_start, 1e-6)
                    print(
                        f"[val] step={self.global_step} sps={sps:.1f} "
                        f"train_loss={float(lb.total.item()):.4f} "
                        f"val_p_loss={metrics['val_policy_loss']:.4f} "
                        f"top1={metrics['top1']:.4f} "
                        f"top3={metrics['top3']:.4f} "
                        f"brier={metrics['val_brier']:.4f}",
                        flush=True,
                    )
                    if metrics["val_policy_loss"] < self.best_val_policy_loss:
                        self.best_val_policy_loss = metrics["val_policy_loss"]
                        save_checkpoint_atomic(
                            best_path,
                            self._build_checkpoint_payload(use_ema_weights=self.ema is not None),
                        )

                if self.global_step >= self.cfg.total_steps:
                    break

            # 收尾评估并保存 best.pt（EMA 权重）；若停在微块内部仅单独导出 final.pt
            if val_loader is not None:
                metrics = self.evaluate_loader(val_loader)
                for k, v in metrics.items():
                    writer.add_scalar(f"val/{k}", v, self.global_step)
                print(
                    f"[val-final] step={self.global_step} "
                    f"val_p_loss={metrics['val_policy_loss']:.4f} "
                    f"top1={metrics['top1']:.4f} "
                    f"top3={metrics['top3']:.4f} "
                    f"brier={metrics['val_brier']:.4f}",
                    flush=True,
                )
                if metrics["val_policy_loss"] < self.best_val_policy_loss or not best_path.exists():
                    self.best_val_policy_loss = min(
                        self.best_val_policy_loss, metrics["val_policy_loss"]
                    )
                    save_checkpoint_atomic(
                        best_path,
                        self._build_checkpoint_payload(use_ema_weights=self.ema is not None),
                    )
            if not last_batch_chunk_complete and self.global_step > 0:
                save_checkpoint_atomic(
                    final_path,
                    self._build_checkpoint_payload(use_ema_weights=self.ema is not None),
                )
        finally:
            writer.flush()
            writer.close()

        if best_path.exists():
            return best_path
        if final_path.exists():
            return final_path
        return latest_path
