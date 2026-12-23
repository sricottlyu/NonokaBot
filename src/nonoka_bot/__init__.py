"""NonokaBot：基于 PyTorch 与 riichienv 的四人立直麻将 AI。"""

from __future__ import annotations

__version__ = "0.1.0"

# 经 Task 1 契约探针实测，riichienv==0.4.12 的 env.ranks() 返回 1..4（一位=1）
# 模型 Value Head 类别索引仍使用 0..3（一位=0），转换处需减 RANK_INDEX_BASE
RANK_INDEX_BASE = 1

__all__ = ["RANK_INDEX_BASE", "__version__"]
