"""基于 RiichiResNet 的神经推理智能体。

严格复用离线训练同一套 IncrementalBoardState + SpatialFeatureEncoder + action_codec，
杜绝训练与实战推理之间的特征或动作映射偏差。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from riichienv import Action, Observation

from nonoka_bot.agents.base import ActionPrediction
from nonoka_bot.config import ModelConfig
from nonoka_bot.env.action_codec import build_legal_mask, decode_action
from nonoka_bot.env.board_state import IncrementalBoardState
from nonoka_bot.env.encoder import SpatialFeatureEncoder
from nonoka_bot.models.riichi_resnet import RiichiResNet
from nonoka_bot.training.checkpoint import load_checkpoint


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class NeuralAgent:
    """封装 RiichiResNet 推理、合法掩码与摸切保真解码的智能体。"""

    def __init__(
        self,
        model: RiichiResNet,
        device: str | torch.device = "cpu",
        temperature: float = 0.0,
        rank_points: tuple[float, float, float, float] = (90.0, 45.0, 0.0, -135.0),
        seed: int = 0,
    ) -> None:
        self.device = _resolve_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.temperature = float(temperature)
        self.rank_points = tuple(float(v) for v in rank_points)
        fv = str(getattr(model.cfg, "feature_version", "v1"))
        self._encoder = SpatialFeatureEncoder(feature_version=fv)
        self._state = IncrementalBoardState()
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """重置内部增量牌桌状态，开始新半庄。"""
        self._state = IncrementalBoardState()

    def clone(self, seed: int | None = None) -> NeuralAgent:
        """创建共享同一只读模型权重但拥有独立牌桌状态与随机种子的新席位实例。"""
        return NeuralAgent(
            model=self.model,
            device=self.device,
            temperature=self.temperature,
            rank_points=self.rank_points,
            seed=0 if seed is None else int(seed),
        )

    def expected_rank_score(self, rank_probs: np.ndarray) -> float:
        """根据四顺位预测概率计算期望顺位分。"""
        return float(np.dot(rank_probs, np.asarray(self.rank_points, dtype=np.float32)))

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: Path | str,
        device: str | torch.device = "auto",
        temperature: float = 0.0,
        rank_points: tuple[float, float, float, float] = (90.0, 45.0, 0.0, -135.0),
        seed: int = 0,
    ) -> NeuralAgent:
        """从训练存档（best.pt / latest.pt）重建推理智能体。"""
        resolved = _resolve_device(device)
        ckpt = load_checkpoint(Path(ckpt_path), device=resolved)
        model_cfg = ModelConfig(**ckpt["model_cfg"])
        model = RiichiResNet(model_cfg)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        return cls(
            model=model,
            device=resolved,
            temperature=temperature,
            rank_points=rank_points,
            seed=seed,
        )

    def predict_with_state(
        self,
        state: IncrementalBoardState,
        obs: Observation,
        *,
        is_riichi_discard_stage: bool | None = None,
    ) -> ActionPrediction:
        """使用调用方维护的外部 IncrementalBoardState 执行单步推理。"""
        legal_mask = build_legal_mask(obs)
        if not legal_mask.any():
            raise ValueError("当前局面没有合法动作")

        feat = self._encoder.encode(
            state,
            obs,
            is_riichi_discard_stage=is_riichi_discard_stage,
            dtype=np.float32,
        )
        x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(legal_mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            policy_logits, value_logits = self.model(x, mask_t)
            logits_f = policy_logits[0].float()
            mask_f = mask_t[0]
            if self.temperature > 0.0:
                scaled = (logits_f / self.temperature).masked_fill(~mask_f, float("-inf"))
                probs_t = torch.softmax(scaled, dim=-1)
                probs = probs_t.cpu().numpy().astype(np.float32)
                # 防止极端浮点误差导致概率和不等于 1
                probs = np.where(legal_mask, probs, 0.0).astype(np.float32)
                total_p = float(probs.sum())
                if total_p <= 0.0:
                    legal_ids = np.flatnonzero(legal_mask)
                    action_id = int(legal_ids[0])
                else:
                    probs /= total_p
                    action_id = int(self._rng.choice(len(probs), p=probs))
            else:
                masked_inf = logits_f.masked_fill(~mask_f, float("-inf"))
                probs = torch.softmax(masked_inf, dim=-1).cpu().numpy().astype(np.float32)
                probs = np.where(legal_mask, probs, 0.0).astype(np.float32)
                action_id = int(torch.argmax(masked_inf).item())

            rank_probs = torch.softmax(value_logits[0].float(), dim=-1).cpu().numpy().astype(
                np.float32
            )

        action = decode_action(action_id, obs)
        return ActionPrediction(
            action=action,
            action_id=action_id,
            probs=probs,
            rank_probs=rank_probs,
            legal_mask=legal_mask,
        )

    def predict(self, obs: Observation) -> ActionPrediction:
        """从在线 Observation.new_events() 增量同步状态并执行单步推理。"""
        for ev in obs.new_events():
            self._state.apply_event(ev)
        return self.predict_with_state(self._state, obs)

    def act(self, obs: Observation) -> Action:
        """执行在线推理并返回合法 Action。"""
        return self.predict(obs).action
