"""Colab 笔记本结构、语法与隐私路径校验测试。"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

NOTEBOOK_PATHS = [
    Path("notebooks/01_colab_quickstart_train.ipynb"),
    Path("notebooks/02_colab_eval_and_review.ipynb"),
]


def _strip_notebook_magics(source: str) -> str:
    """移除 % / ! 魔法行，保留纯 Python 语句以便 ast.parse 校验语法。"""
    cleaned_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            indent = line[: len(line) - len(stripped)]
            cleaned_lines.append(f"{indent}pass")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def test_colab_notebooks_valid_and_clean() -> None:
    for nb_path in NOTEBOOK_PATHS:
        assert nb_path.exists(), f"缺少笔记本文件: {nb_path}"
        raw = nb_path.read_text(encoding="utf-8")
        nb = json.loads(raw)

        assert nb.get("nbformat") == 4
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) > 0

        # 严禁硬编码个人 Windows 盘符路径（例如 C:\ 或 D:\）或敏感 Token
        full_text = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
        assert re.search(r"\b[A-Za-z]:\\", full_text) is None, f"检测到个人 Windows 路径: {nb_path}"
        for bad_token in ("hf_", "ghp_", "AIza"):
            assert bad_token not in raw, f"检测到疑似硬编码凭据前缀 {bad_token}: {nb_path}"

        for idx, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            py_src = _strip_notebook_magics(src)
            ast.parse(py_src, filename=f"{nb_path}#cell{idx}")
