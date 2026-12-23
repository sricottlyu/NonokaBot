[简体中文](#简体中文) | [English](#english)

# 简体中文

# NonokaBot

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/sricottlyu/NonokaBot/blob/main/LICENSE)

基于开源 Rust 规则引擎 [`riichienv`](https://github.com/smly/RiichiEnv) 与从零编写的 PyTorch 双头神经网络（`RiichiResNet`）构建的四人立直麻将 AI。项目采用“本地轻量开发 + GitHub 同步 + Google Colab 云端训练与复盘”工作流。

## 主要特性
- **纯空间无泄露特征编码器**：`(146, 34)` 相对座位空间对齐特征，无标量牌 ID 广播，严格通过离线/在线双路径一致性与防泄露测试。
- **84 维两步立直动作编解码**：区分赤宝牌切牌/吃/碰，反向解码优先选择 `obs.drawn_tile` 以保真真实摸切（`tsumogiri`）。
- **花色感知双头网络 `RiichiResNet`**：万/筒/索共享 `Conv1d(k=3)` 卷积核 + 全局 `GroupNorm` / SE 注意力 + 顶层 Pre-LN Transformer，兼顾流式训练稳定与后续强化学习微调。
- **可靠训练与评测**：指纹分组去重、纯内存 `RiichiEnv.apply_event` 回放桥接、主进程单一 `float16` 环形缓冲区、微块精确一次断点续训、100 种子 × 4 座位轮换竞技场、逐打牌谱分析与本地 MJAI v1 适配器。

## 合规与牌谱条款说明
本仓库**不包含也不再分发任何原始天凤牌谱**。天凤（Tenhou）对其原始牌谱再分发及脱离天凤的服务用途设有限制。第一阶段默认用于个人学习与实验研究；在公开发布训练权重或搭建对外服务前，请自行确认天凤及目标平台条款并取得必要授权。

## 快速开始（本地）
```bash
uv sync --extra dev
uv run --no-sync pytest -v
```

## 常用 CLI 与 Colab 笔记本
- CLI：`nonoka download`、`nonoka benchmark`、`nonoka train`、`nonoka eval`、`nonoka analyze`、`nonoka mjai-bot`
- [Colab 训练与续训笔记本](notebooks/01_colab_quickstart_train.ipynb)
- [Colab 竞技场评测与复盘笔记本](notebooks/02_colab_eval_and_review.ipynb)

## 文档索引
- [设计规格书](docs/superpowers/specs/2026-12-23-mahjong-ai-design.md)
- [第一阶段分步实施计划](docs/superpowers/plans/2026-12-23-nonokabot-phase1-implementation-plan.md)

## 许可证
本项目采用 [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（SPDX: `LicenseRef-MITNC-1.0`）。

---

# English

# NonokaBot

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/sricottlyu/NonokaBot/blob/main/LICENSE)

A 4-player Riichi Mahjong AI combining the open-source Rust rules engine [`riichienv`](https://github.com/smly/RiichiEnv) with a from-scratch PyTorch dual-head neural network (`RiichiResNet`). Designed for lightweight local development synced via GitHub and GPU training/review on Google Colab.

## Key Features
- **Purely Spatial Leak-Free Encoder**: `(146, 34)` relative-seat tensor with zero scalar tile IDs, verified by dual-path offline/online parity and anti-leakage invariance tests.
- **84-Dim 2-Step Riichi Action Codec**: Red-5-aware discards/chi/pon with deterministic `obs.drawn_tile` preference to preserve authentic `tsumogiri`.
- **Suit-Aware `RiichiResNet`**: Weight-shared `Conv1d(k=3)` across Manzu/Pinzu/Souzu with `GroupNorm`, SE attention, and Pre-LN Transformer layers for stable streaming training and future RL transfer.
- **Reliable Pipeline & Evaluation**: Fingerprint-grouped deduplication, pure-memory `RiichiEnv.apply_event` replay bridge, single main-process `float16` ring buffer, exact-once micro-chunk resume, 100-seed x 4-seat duplicate-wall Arena, move-by-move replay analyzer, and local MJAI v1 adapter.

## Data Terms Notice
This repository **never commits or redistributes raw Tenhou game logs**. Tenhou restricts redistribution and applications unrelated to play on Tenhou. Phase 1 defaults to personal learning and research experiments; verify applicable terms and authorization before publicly releasing trained weights or operating external services.

## Quick Start (Local)
```bash
uv sync --extra dev
uv run --no-sync pytest -v
```

## CLI & Colab Notebooks
- CLI: `nonoka download`, `nonoka benchmark`, `nonoka train`, `nonoka eval`, `nonoka analyze`, `nonoka mjai-bot`
- [Colab Training & Resume Notebook](notebooks/01_colab_quickstart_train.ipynb)
- [Colab Arena Evaluation & Review Notebook](notebooks/02_colab_eval_and_review.ipynb)

## Documentation
- [Design Specification](docs/superpowers/specs/2026-12-23-mahjong-ai-design.md)
- [Phase 1 Implementation Plan](docs/superpowers/plans/2026-12-23-nonokabot-phase1-implementation-plan.md)

## License
Licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (SPDX: `LicenseRef-MITNC-1.0`).
