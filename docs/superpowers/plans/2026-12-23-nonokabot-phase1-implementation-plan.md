[简体中文](#简体中文) | [English](#english)

# 简体中文

# NonokaBot 第一阶段分步实施计划

> **给执行 Agent 的说明：** 执行本计划时，请使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans` 逐任务推进。每个步骤使用复选框（`- [ ]`）跟踪进度。

**目标（Goal）：** 从零搭建并测试完备的 `nonoka_bot` 第一阶段工程包——涵盖 `(146, 34)` 纯空间无泄露特征编码器、84 维两步立直动作编解码器、去重与流式数据管线、`RiichiResNet` 双头神经网络、原子断点续训器、双向 MJAI v1 协议适配器、同牌山四座位轮换竞技场、逐打牌谱分析器，以及开箱即用的 Google Colab 训练与复盘笔记本。

**架构（Architecture）：** 规则判定、回放步进与高速模拟完全交给开源 Rust 引擎 `riichienv`；所有 AI 核心模块（增量牌桌状态、特征编码、动作编解码、数据流、网络结构、训练循环、评测竞技场与牌谱分析）均以低耦合 Python 模块实现在 `src/nonoka_bot/` 下，本地用 `uv` + `pytest` 完成契约测试与轻量单测，通过 GitHub 同步到 Google Colab 进行 GPU 训练与 3D 牌谱回放。

**技术栈（Tech Stack）：** Python `>=3.10`、`uv`、`PyTorch`、`riichienv`、`numpy`、`pyarrow`、`datasets`/`huggingface_hub`、`zstandard`、`tensorboard`、`pyyaml`、`matplotlib`、`pytest`、`ruff`。

**设计规格书（Spec）：** [docs/superpowers/specs/2026-12-23-mahjong-ai-design.md](../specs/2026-12-23-mahjong-ai-design.md)

## 全局硬约束（Global Constraints）

- **仓库与许可证**：GitHub 仓库 `https://github.com/sricottlyu/NonokaBot`（本地目录 `d:\Projects\MahjongBot`），Python 包名 `nonoka_bot`（源码位于 `src/nonoka_bot/`），许可证为 `MIT + NO CLAUDE License (MITNC-1.0)`（`SPDX: LicenseRef-MITNC-1.0`）。
- **环境与依赖版本**：Python `>=3.10`，本地使用 `uv` 管理，Colab 使用 `pip install -e .`；`riichienv` 须锁定到包含上游修复 #265（`drawn_tile` 隔离）、#270（抢杠过牌与振听）、#271（多响与杠宝牌）、#283（食替与九种九牌）、#284（三响步骤输出）的最低版本（在 Task 1 契约探针中实测核验）。
- **标准规则**：训练、竞技场与主力牌谱分析统一锁定 `RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())`（同时与天凤凤凰桌训练语料和 RiichiLab 四人排位规则 100% 对齐）。
- **特征张量契约**：固定为 `(146, 34)`（`NUM_FEATURE_CHANNELS = 146`、`NUM_TILE_TYPES = 34`），严格按相对座位顺序 `[self, shimo, toimen, kami]` 排布，禁止任何标量牌 ID 广播。
- **动作空间契约**：固定为 `NUM_ACTIONS = 84`（两步立直，区分赤 5 切牌/吃/碰，34 槽位暗/加杠），普通切牌反向解码必须优先选择 `obs.drawn_tile` 以保真 `tsumogiri`。
- **归一化约束**：`RiichiResNet` 全程仅使用 `GroupNorm` 与 Pre-LN `LayerNorm`，严禁出现任何 `BatchNorm` 模块。
- **数据过滤与去重**：仅保留 `kyoku_first == 0`、`aka_flag is True` 且 `source in {"nanfeng", "tenhou_to_mjai", "tenhou_new"}`（剔除 `source == "dataset"`）；**严格仅按 `deal_fingerprint` 归组去重并切分**（绝不使用 `(game_id, deal_fingerprint)` 复合键），训练加载器同时排除 `exclude_game_ids` 与 `exclude_fingerprints`，并断言三者指纹集合两两无交集；冻结全局 `val_manifest`（3,000 局）与 `test_manifest`（3,000 局）。
- **统一决策过滤与歧义 `PASS` 剔除**：训练、验证、测试与牌谱分析共用 `is_decision_step(obs)`（`int(build_legal_mask(obs).sum()) > 1`，而非 `len(obs.legal_actions()) > 1`），严禁依赖 `kyoku.steps(seat=None, skip_single_action=True)`；训练数据须剔除被他家碰/杠/荣和压制的歧义 `PASS`。
- **内存、微块精确恢复与合规**：仅在主进程维护单个紧凑 `float16` 环形缓冲区（T4：`16,384`；L4/A100：`65,536`）；每个分片切分为互不重叠微块（如 `2,000` 局/块），排空缓冲区并更新完梯度后才推进 `completed_chunk_id` 并以 `.tmp` + `fsync` + `os.replace` 原子存档；失步率超 `1%` 时熔断终止；仓库不含任何原始天凤牌谱，公开发布权重或对外服务前须确认天凤条款授权。
- **协作与安全规则**：仓库内所有 Markdown 文件与 commit 信息采用严格简体中文/英文双语结构（`.md` 顶部附跳转链接）；`.gitignore` 必须排除 `GEMINI.md`、`.agents_progress.md`、`data/`、`checkpoints/`、`*.pt`、`*.pth`、`runs/` 与任何凭据/令牌；代码附带清晰简体中文注释；未经用户明确指示不得执行 `git push`。

## 重点审查风险（Review Focus）

以下 6 类边界情况或失败模式最容易咬人，已分别在对应任务中写入强制回归测试：

1. **两步立直第二步隐身状态与双路径一致性（`is_riichi_discard_stage`）**：离线回放第二步立直切牌时 `obs.events` 尚未追加 `reach`（`riichienv-core/src/replay/mod.rs` L488–505），因此 `SpatialFeatureEncoder.encode(...)` 须显式接收 `is_riichi_discard_stage: bool`；同时强制通过离线/在线双路径逐位一致测试与篡改未来牌/暗牌防泄露测试。（由 **Task 3** 测试锁定）
2. **重复物理 136-TID 的摸切保真、排序后吃牌分类与 `legal_mask.sum() > 1`**：`decode_action` 必须优先选中 `obs.drawn_tile` 避免泄露假手切；低/嵌/高吃必须依据 `tile // 4` 相对 `consume_tiles` 大小判定；`is_decision_step(obs)` 必须用 `int(build_legal_mask(obs).sum()) > 1` 而非 `len(obs.legal_actions()) > 1`。（由 **Task 2** 测试锁定）
3. **仅按 `deal_fingerprint` 分组去重与终局未归属供托棒（`kyoutaku`）**：绝不用 `(game_id, deal_fingerprint)` 复合键，训练加载器同时排除 `exclude_game_ids` 与 `exclude_fingerprints`；终局流局时桌上未领走的立直棒必须加给**当前第一位**（例如 `30,000` 对 `29,000` + 2 棒 -> `32,000` 对 `29,000`，同分按起家座位 `0 > 1 > 2 > 3`），缺少 `end_game` 的截断对局必须抛出 `IncompleteGameError`。（由 **Task 4 与 Task 5** 测试锁定）
4. **`seat=None` 下 `skip_single_action=True` 失效、歧义 `PASS` 与静默失步污染**：Python 侧统一过滤 `legal_mask.sum() <= 1`，剔除被他家碰/杠/荣和压制的歧义 `PASS`，失步率超过 `1%` 时抛出 `DesyncCircuitBreakerError` 强行熔断。（由 **Task 6** 测试锁定）
5. **混合精度（BF16/FP16）掩码损失 NaN 与微块精确一次恢复**：非法动作在 `float32` 下以 `-1e9` 掩码后再做交叉熵；模拟写入崩溃时旧 `latest.pt` 必须完好可读；对比连续跑两微块与中断恢复后跑完两微块的 `(game_id, step_idx)` 样本集合必须零漏样、零重复。（由 **Task 7 与 Task 8** 测试锁定）
6. **上游 `Action.to_mjai()` 字段缺失与抢杠 `target`**：独立本地 MJAI v1 Bot 必须使用自定义序列化器显式输出 `dahai` 的 `tsumogiri`，普通荣和 `target` 指向出牌者、**抢杠荣和 `target` 指向开杠者**；安全忽略未知字段并按需回显 `request_id`。（由 **Task 10** 测试锁定）

---

## 文件职责总览

- **根配置**：`.gitignore`、`pyproject.toml`、`README.md`（注：`LICENSE` 已创建，本计划不重复创建）
- **配置层**：`src/nonoka_bot/config.py`、`configs/model_{small,base,large}.yaml`、`configs/train_tier{0,1,2}.yaml`
- **环境与编码层**：`src/nonoka_bot/env/{decision_filter,action_codec,board_state,encoder}.py`
- **数据管线层**：`src/nonoka_bot/data/{rank_target,dedup,downloader,replay_bridge,dataset,compact_cache}.py`、`src/nonoka_bot/benchmark.py`
- **模型与训练层**：`src/nonoka_bot/models/riichi_resnet.py`、`src/nonoka_bot/training/{loss,checkpoint,trainer}.py`
- **智能体与协议层**：`src/nonoka_bot/agents/{base,baselines,neural_agent,mjai_adapter}.py`
- **评测与复盘层**：`src/nonoka_bot/eval/{arena,analyzer}.py`
- **入口与云端笔记本**：`src/nonoka_bot/cli.py`、`notebooks/{01_colab_quickstart_train,02_colab_eval_and_review}.ipynb`
- **测试套件**：`tests/` 下镜像对应各模块

---

### Task 1: 仓库初始化、`riichienv` 契约探针与配置系统

**文件：**
- 创建：`.gitignore`、`pyproject.toml`、`README.md`、`src/nonoka_bot/__init__.py`、`src/nonoka_bot/config.py`
- 创建：`configs/model_small.yaml`、`configs/model_base.yaml`、`configs/model_large.yaml`、`configs/train_tier0.yaml`、`configs/train_tier1.yaml`、`configs/train_tier2.yaml`
- 测试：`tests/test_riichienv_contract.py`、`tests/test_config.py`

**接口：**
- 依赖：无（首个任务）
- 产出：
  - `ModelConfig`（dataclass：`preset`, `in_channels=146`, `num_actions=84`, `channels`, `num_blocks`, `num_attn_layers`, `attn_heads`, `dropout=0.05`）
  - `TrainConfig`（dataclass：`tier`, `batch_size`, `lr=1e-3`, `weight_decay=1e-4`, `warmup_ratio=0.05`, `min_lr=1e-5`, `max_grad_norm=1.0`, `value_weight=0.25`, `total_steps`, `ring_buffer_size`, `num_workers`, `precision`, `checkpoint_interval_sec=1200`, `val_interval_steps`, `desync_abort_ratio=0.01`, `use_compact_cache=False`）
  - `EvalConfig`（dataclass：`num_seeds=100`, `mode="1v3"`, `base_seed=2026`, `temperature=0.0`, `rank_points=(90.0, 45.0, 0.0, -135.0)`）
  - `load_yaml_config(path: Path) -> dict[str, Any]`、`load_model_config(path: Path) -> ModelConfig`、`load_train_config(path: Path) -> TrainConfig`

- [ ] **Step 1: 初始化 Git 仓库与基础元数据文件（不执行 push）**

在 `d:\Projects\MahjongBot` 运行 `git init -b main` 与 `git remote add origin https://github.com/sricottlyu/NonokaBot.git`。创建 `.gitignore`（包含 `GEMINI.md`、`.agents_progress.md`、`data/`、`checkpoints/`、`*.pt`、`*.pth`、`runs/`、`.venv/`、`.env`、`*.key`、`__pycache__/`、`*.pyc`、`.pytest_cache/`），创建 `pyproject.toml`（声明 `name = "nonoka-bot"`、`license = "LicenseRef-MITNC-1.0"`、`license-files = ["LICENSE"]`、`requires-python = ">=3.10"`、依赖 `riichienv`、`torch`、`numpy`、`pyarrow`、`huggingface-hub`、`zstandard`、`tensorboard`、`pyyaml`、`matplotlib`，以及入口脚本 `nonoka = "nonoka_bot.cli:main"`），并创建双语 `README.md`（顶部含 `[简体中文](#简体中文) | [English](#english)`，附 `MITNC-1.0` 徽章与项目概览）。

- [ ] **Step 2: 编写失败的契约探针与配置测试**

```python
# tests/test_riichienv_contract.py
def test_riichienv_tenhou_contract():
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), validate_actions=True)
    obs_dict = env.reset()
    assert set(obs_dict.keys()) == {0}
    # 断言非行动席位 drawn_tile 为 None（回归 #265）
    assert env.get_observation(1).drawn_tile is None
    # 验证 MjaiReplay.from_jsonl 与 Kyoku.steps(seat=None, skip_single_action=False) 可用并检查返回元祖结构
    # 实测 2 步 RIICHI（ActionType.RIICHI 的 tile 为 None，紧接着仅开放保持听牌的切牌）
    # 实测 env.ranks() 返回按 seat 索引的 0..3 或 1..4 顺序并记录契约常量 RANK_INDEX_BASE

# tests/test_config.py
def test_load_model_presets():
    assert load_model_config(Path("configs/model_small.yaml")).channels == 128
    assert load_model_config(Path("configs/model_base.yaml")).channels == 256
    assert load_model_config(Path("configs/model_large.yaml")).channels == 384
```

- [ ] **Step 3: 同步依赖并运行测试确认失败**

运行：`uv sync --dev; uv run pytest tests/test_config.py tests/test_riichienv_contract.py -v`
预期：`test_config.py` 因 `nonoka_bot.config` 尚未创建而 FAIL；同时核验 `riichienv` 真实版本号并将其下限写入 `pyproject.toml`。

- [ ] **Step 4: 实现 `src/nonoka_bot/__init__.py`、`src/nonoka_bot/config.py` 与全部 6 份 YAML 配置**

`configs/model_small.yaml`（`D=128, N=8, M=1, attn_heads=4`）、`model_base.yaml`（`D=256, N=16, M=2, attn_heads=8`）、`model_large.yaml`（`D=384, N=24, M=2, attn_heads=8`）；`train_tier0.yaml`（`batch_size=256, ring_buffer_size=4096, precision=fp16`）、`train_tier1.yaml`（`batch_size=1024, ring_buffer_size=16384, precision=bf16`）、`train_tier2.yaml`（`batch_size=1024, ring_buffer_size=65536, precision=bf16`）。

- [ ] **Step 5: 运行测试确认通过并提交**

运行：`uv run pytest tests/test_riichienv_contract.py tests/test_config.py -v`
预期：PASS。
```bash
git add LICENSE .gitignore pyproject.toml README.md configs src/nonoka_bot/__init__.py src/nonoka_bot/config.py tests/test_riichienv_contract.py tests/test_config.py
git commit -m "chore: 初始化 NonokaBot 仓库、契约探针与配置系统"
```

---

### Task 2: 84 维动作编解码器与统一决策过滤器

**文件：**
- 创建：`src/nonoka_bot/env/__init__.py`、`src/nonoka_bot/env/decision_filter.py`、`src/nonoka_bot/env/action_codec.py`
- 测试：`tests/env/test_action_codec.py`

**接口：**
- 依赖：`riichienv`（`Action`, `ActionType`, `Observation`）
- 产出：
  - `NUM_ACTIONS: int = 84`
  - `RED_FIVE_TIDS: tuple[int, int, int] = (16, 52, 88)`
  - `ACTION_CATEGORIES: tuple[str, ...] = ("discard", "chi", "pon", "kan", "riichi", "pass")`
  - `is_decision_step(obs: Observation) -> bool`（返回 `int(build_legal_mask(obs).sum()) > 1`）
  - `encode_action(action: Action) -> int`
  - `build_legal_mask(obs: Observation) -> np.ndarray`（形状 `(84,)`, `dtype=bool`）
  - `decode_action(action_id: int, obs: Observation) -> Action`
  - `action_id_to_category(action_id: int) -> str`（将 `AGARI`/`KYUSHU_KYUHAI` 等并入明确统计口径）
  - `format_action_id(action_id: int) -> str`

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #2）**

```python
def test_red_five_and_normal_discard_ids():
    assert encode_action(Action(type=ActionType.DISCARD, tile=16)) == 34  # 5mr
    assert encode_action(Action(type=ActionType.DISCARD, tile=17)) == 4   # 5m
    assert encode_action(Action(type=ActionType.DISCARD, tile=52)) == 35  # 5pr
    assert encode_action(Action(type=ActionType.DISCARD, tile=88)) == 36  # 5sr

def test_chi_position_independent_of_consume_tiles_order():
    # 吃 4m(12)，consume_tiles 刻意倒序与正序输入，必须都映射到同一个 chi_mid (39)
    a_sorted = Action(type=ActionType.CHI, tile=12, consume_tiles=[8, 17])
    a_rev = Action(type=ActionType.CHI, tile=12, consume_tiles=[17, 8])
    assert encode_action(a_sorted) == encode_action(a_rev) == 39

def test_decode_normal_discard_prefers_drawn_tile_for_tsumogiri():
    # 构造手牌含两张 1m（tid=0 与 tid=1），obs.drawn_tile=1；解码 action_id=0 必须返回 tile==1
    ...
    assert decode_action(0, obs).tile == obs.drawn_tile

def test_is_decision_step_uses_encoded_legal_mask_not_raw_len():
    # 当唯一合法选择是两张物理编号不同但同种的 1m 时，len(obs.legal_actions())==2 但 legal_mask.sum()==1，必须返回 False
    ...
    assert is_decision_step(obs) is False

def test_multi_game_legal_action_roundtrip():
    # 跑 20 局 RiichiEnv(validate_actions=True)，每一步校验 build_legal_mask、encode 与 decode 后均可被环境合法接受
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/env/test_action_codec.py -v`
预期：FAIL（模块不存在）。

- [ ] **Step 3: 实现 `decision_filter.py` 与 `action_codec.py`**

按规格书第 5 节映射表实现 `0..83`：`0..33` 普通切牌、`34..36` 赤 5 切牌、`37` `RIICHI`、`38..40` 无赤低/嵌/高吃、`41..43` 带赤低/嵌/高吃、`44` 无赤碰、`45` 带赤碰、`46` 大明杠、`47..80` 暗/加杠（`47 + tile // 4`）、`81` `TSUMO`/`RON`、`82` `KYUSHU_KYUHAI`、`83` `PASS`。吃牌低/嵌/高通过比较 `tile // 4` 与 `sorted(c // 4 for c in consume_tiles)` 确定；`decode_action` 对普通切牌优先匹配 `obs.drawn_tile`，对等价吃/碰选字典序最小的 `consume_tiles`。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/env/test_action_codec.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/env/__init__.py src/nonoka_bot/env/decision_filter.py src/nonoka_bot/env/action_codec.py tests/env/test_action_codec.py
git commit -m "feat: 实现 84 维动作编解码器与摸切保真解码"
```

---

### Task 3: 增量牌桌状态与 `(146, 34)` 纯空间特征编码器

**文件：**
- 创建：`src/nonoka_bot/env/board_state.py`、`src/nonoka_bot/env/encoder.py`
- 测试：`tests/env/test_encoder.py`

**接口：**
- 依赖：`action_codec.build_legal_mask`、`riichienv`（`Observation`, `calculate_shanten`, `convert`）
- 产出：
  - `NUM_FEATURE_CHANNELS: int = 146`
  - `NUM_TILE_TYPES: int = 34`
  - `CHANNEL_SPECS: tuple[tuple[str, int, int], ...]`（通道切片清单，供可视化与单测引用）
  - `IncrementalBoardState`：
    - `reset_kyoku(start_kyoku_event: dict[str, Any]) -> None`
    - `apply_event(event: dict[str, Any]) -> None`
    - `sync_from_events(events: Sequence[dict[str, Any]]) -> None`
    - 属性含 `is_riichi_discard_stage: list[bool]`、`rivers`、`tedashi_flags`、`riichi_sutehai`、`last_tedashi`、`genbutsu`、`melds`、`ankans`、`dora_indicators`、`scores`、`honba`、`kyotaku`、`bakaze`、`kyoku`、`oya`、`remaining_draws`、`last_discard_tile`、`last_discard_actor`、`furiten`
  - `SpatialFeatureEncoder`：
    - `encode(self, state: IncrementalBoardState, obs: Observation, *, is_riichi_discard_stage: bool = False, dtype: np.dtype = np.float16) -> np.ndarray`（返回形状 `(146, 34)`）

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #1）**

```python
def test_channel_specs_sum_to_146():
    assert sum(end - start for _, start, end in CHANNEL_SPECS) == 146
    # 5 自家手牌 + 6 宝牌余量 + 32 牌河防守 + 12 立直读牌 + 48 副露暗杠 + 18 决策上下文 + 25 全局状态

def test_riichi_step2_sets_explicit_discard_stage_flag():
    # 显式传入 is_riichi_discard_stage=True 时对应通道全为 1.0；False 时为 0.0；reach_accepted 后 riichi_declared 置 1.0
    ...

def test_relative_seat_order_rotation():
    # 同一副牌面从 seat 0 与 seat 1 观察时，下家/对家/上家的牌河与立直通道精确平移一位
    ...

def test_encoder_matches_live_obs_across_10_games():
    # 跑 10 局 RiichiEnv，逐帧断言 board_state 与 obs.hand/obs.dora_indicators 一致，无 NaN/Inf，形状 (146, 34)
    ...

def test_offline_replay_matches_online_inference_bit_exact():
    # 同一牌谱分别走离线 MjaiReplay 与在线 observe_event，逐决策断言 (146,34) 特征与 (84,) 掩码逐位相等
    ...

def test_anti_leakage_mutating_future_wall_and_opponent_hands():
    # 篡改当前决策步之后的牌山事件与对手暗牌起始手牌，重新编码断言特征与掩码逐位不变
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/env/test_encoder.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `board_state.py` 与 `encoder.py`**

严格按规格书第 4 节 146 通道分配表实现：`5 + 6 + 32 + 12 + 48 + 18 + 25 = 146`。绝对禁止将 `tile_type / 33.0` 广播为标量；向听通道仅对自家手牌调用一次 `riichienv.calculate_shanten`；所有对手相关通道按 `(abs_seat - obs.player_id) % 4` 映射为 `[self, shimo, toimen, kami]`。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/env/test_encoder.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/env/board_state.py src/nonoka_bot/env/encoder.py tests/env/test_encoder.py
git commit -m "feat: 实现增量牌桌状态与 146x34 纯空间特征编码器"
```

---

### Task 4: 天凤终局点数与顺位真值提取器

**文件：**
- 创建：`src/nonoka_bot/data/__init__.py`、`src/nonoka_bot/data/rank_target.py`
- 测试：`tests/data/test_rank_target.py`

**接口：**
- 依赖：仅标准库
- 产出：
  - `IncompleteGameError(ValueError)`
  - `compute_hanchan_final_scores(events: Sequence[dict[str, Any]]) -> list[int]`（长度 4，含终局未归属供托棒加给一位）
  - `scores_to_ranks(final_scores: Sequence[int]) -> list[int]`（长度 4，值域 `0..3` 表示一位..四位，同分按起家座位 `0 > 1 > 2 > 3` 决胜）
  - `compute_hanchan_final_ranks(events: Sequence[dict[str, Any]]) -> list[int]`

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #3b）**

```python
def test_terminal_draw_awards_unclaimed_kyoutaku_to_first():
    # 最终局流局后桌上剩 2 根立直棒，当前第一名 30000、第二名 29000 -> 最终 [32000, 29000, ...]（不会由第二名反超）
    # 同分情况 [29000, 29000, ...] + 2 根棒 -> 起家顺位靠前者得棒 [31000, 29000, ...]
    ...

def test_tie_break_uses_starting_seat_order():
    assert scores_to_ranks([25000, 25000, 25000, 25000]) == [0, 1, 2, 3]

def test_truncated_game_raises_incomplete_error():
    # 缺少 end_game 事件时必须抛出 IncompleteGameError
    ...

def test_matches_riichienv_scores_and_ranks_on_30_games():
    # 对比 30 局 RiichiEnv 真实终局 scores() 与 ranks()（包括击飞、双响、西入场景），100% 精确一致
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/data/test_rank_target.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `src/nonoka_bot/data/rank_target.py`**

直接解析原始 MJAI 事件流：校验首尾含 `start_game` 与 `end_game`，追踪最终局 `start_kyoku.scores`、场上 `kyotaku`、`reach_accepted`（扣除 1000 点并增加 `kyotaku`）、`hora` / `ryukyoku` 的 `deltas`；在 `end_game` 前若 `kyotaku > 0`，按天凤规则全额加给当前最高分（同分起家优先）玩家，最后返回四家终局点数与顺位。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/data/test_rank_target.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/data/__init__.py src/nonoka_bot/data/rank_target.py tests/data/test_rank_target.py
git commit -m "feat: 实现含终局供托结算的顺位真值提取器"
```

---

### Task 5: 数据集下载、跨源去重与冻结全局划分清单

**文件：**
- 创建：`src/nonoka_bot/data/dedup.py`、`src/nonoka_bot/data/downloader.py`
- 测试：`tests/data/test_dedup.py`

**接口：**
- 依赖：`pyarrow`、`huggingface_hub`
- 产出：
  - `ALLOWED_SOURCES: frozenset[str] = frozenset({"nanfeng", "tenhou_to_mjai", "tenhou_new"})`
  - `is_valid_game_record(row: Mapping[str, Any]) -> bool`
  - `compute_deal_fingerprint(events_str: str) -> str`（基于首个 `start_kyoku` 的 `tehais` 与 `dora_marker` 计算 BLAKE2b 摘要）
  - `build_split_manifests(parquet_paths: Sequence[Path], output_dir: Path, val_count: int = 3000, test_count: int = 3000, seed: int = 2026) -> dict[str, Path]`（输出 `val_manifest.json`、`test_manifest.json`、`manifest_summary.json`）
  - `download_parquet_shards(shard_indices: Sequence[int], dest_dir: Path, repo_id: str = "hhim8826/tenhou-houou-mjai") -> list[Path]`

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #3a）**

```python
def test_filter_excludes_dataset_source_tonpuu_and_no_aka():
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": True, "source": "nanfeng"}) is True
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": True, "source": "dataset"}) is False
    assert is_valid_game_record({"kyoku_first": 4, "aka_flag": True, "source": "nanfeng"}) is False
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": False, "source": "tenhou_to_mjai"}) is False

def test_deal_fingerprint_dedups_different_game_ids():
    # 构造两个 game_id 不同但东一局起手与宝牌完全相同的合成 parquet 分片，断言清单严格去重且 train/val/test 两两互斥
    ...

def test_split_manifests_are_deterministic():
    # 相同 seed 运行两次输出完全一致的 val/test 局 ID 集合
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/data/test_dedup.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `dedup.py` 与 `downloader.py`**

`build_split_manifests` 流式扫描 `pyarrow.parquet.ParquetFile`（低内存占用），先过滤合法记录再**严格仅按 `deal_fingerprint` 归组去重**（绝不使用 `(game_id, deal_fingerprint)` 复合键），最后按指纹组确定性切分并冻结 `val_manifest.json`（同时保存 `game_ids` 与 `fingerprints`）与 `test_manifest.json`，并断言 train/val/test 指纹集合两两无交集。`downloader.py` 使用 `huggingface_hub.hf_hub_download` 支持断点续传与已存在文件跳过。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/data/test_dedup.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/data/dedup.py src/nonoka_bot/data/downloader.py tests/data/test_dedup.py
git commit -m "feat: 实现跨源去重、全局冻结划分清单与分片下载器"
```

---

### Task 6: 纯内存 `RiichiEnv.apply_event` 回放桥接、单缓冲区流式数据集、`zstd` 压缩兜底与吞吐基准探针

**文件：**
- 创建：`src/nonoka_bot/data/replay_bridge.py`、`src/nonoka_bot/data/dataset.py`、`src/nonoka_bot/data/compact_cache.py`、`src/nonoka_bot/benchmark.py`
- 测试：`tests/data/test_dataset.py`

**接口：**
- 依赖：`env.encoder.SpatialFeatureEncoder`、`env.action_codec.{encode_action, build_legal_mask}`、`env.decision_filter.is_decision_step`、`data.rank_target.compute_hanchan_final_ranks`、`data.dedup.{is_valid_game_record, compute_deal_fingerprint}`
- 产出：
  - `TrainingSample`（dataclass：`features: np.ndarray (146,34) float16`, `legal_mask: np.ndarray (84,) bool`, `target_action: int`, `final_rank: int`, `sample_id: tuple[str, int]`）
  - `ReplayDesyncError(RuntimeError)`、`DesyncCircuitBreakerError(RuntimeError)`
  - `get_worker_tmpfs_path() -> Path`（Linux 优先 `/dev/shm/nonoka_worker_{pid}.jsonl`，Windows 回退 `tempfile.gettempdir()`）
  - `iter_game_samples(events_str: str, encoder: SpatialFeatureEncoder, tmp_path: Path, rule: GameRule | None = None, game_id: str = "") -> Iterator[TrainingSample]`（显式过滤被压制的歧义 `PASS`，并在立直第二步传 `is_riichi_discard_stage=True`）
  - `MahjongShardIterableDataset(parquet_paths, exclude_game_ids, exclude_fingerprints, chunk_size_games=2000, start_chunk=(0, 0), desync_abort_ratio=0.01)`
  - `RingShuffleDataLoader(dataset, batch_size, buffer_size, num_workers=0, seed=2026)`（按微块完全排空缓冲区后推进 `completed_chunk_cursor() -> tuple[int, int]`）
  - `write_compact_zstd_shard(samples, out_path: Path) -> int` 与 `CompactZstdIterableDataset(shard_paths)`
  - `run_throughput_benchmark(loader, model, optimizer, device, duration_sec=60.0) -> dict[str, float]`（同时汇报 `data_samples_per_sec`、`effective_train_samples_per_sec`、比值及预计 1 亿样本耗时/CU）

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #4）**

```python
def test_forced_single_action_steps_are_filtered_out():
    # 使用真实合成/录制 MJAI 局，断言产出样本均满足 legal_mask.sum() > 1 且 legal_mask[target_action] 为 True
    ...

def test_desync_circuit_breaker_triggers_above_one_percent():
    # 注入失步率 > 1% 的坏分片，断言抛出 DesyncCircuitBreakerError
    ...

def test_ring_shuffle_loader_cursor_resume_and_zstd_roundtrip():
    # 校验游标续读跳过已读取局、单主进程环形缓冲区打散顺序、以及 zstd 压缩解压后张量逐位相等
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/data/test_dataset.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `replay_bridge.py`、`dataset.py`、`compact_cache.py` 与 `benchmark.py`**

`replay_bridge.py` 复用 `get_worker_tmpfs_path()`，每局调用一次 `kyoku.steps(seat=None, rule=GameRule.default_tenhou(), skip_single_action=False)` 并在 Python 侧用 `is_decision_step(obs)` 统一过滤；`dataset.py` 保证**绝不**在 worker 内部开辟多 GB 缓冲区，仅在主进程 `RingShuffleDataLoader` 持有单个 `float16` 环形缓冲数组；`benchmark.py` 输出 `data_samples_per_sec`、`gpu_samples_per_sec` 与比值（目标 `>= 0.9`）。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/data/test_dataset.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/data/replay_bridge.py src/nonoka_bot/data/dataset.py src/nonoka_bot/data/compact_cache.py src/nonoka_bot/benchmark.py tests/data/test_dataset.py
git commit -m "feat: 实现 tmpfs 回放桥接、单缓冲区流式数据集与吞吐基准探针"
```

---

### Task 7: `RiichiResNet` 网络结构、掩码联合损失与 6 类指标追踪

**文件：**
- 创建：`src/nonoka_bot/models/__init__.py`、`src/nonoka_bot/models/riichi_resnet.py`、`src/nonoka_bot/training/__init__.py`、`src/nonoka_bot/training/loss.py`
- 测试：`tests/models/test_riichi_resnet.py`、`tests/training/test_loss.py`

**接口：**
- 依赖：`config.ModelConfig`、`env.action_codec.{NUM_ACTIONS, ACTION_CATEGORIES, action_id_to_category}`、`env.encoder.{NUM_FEATURE_CHANNELS, NUM_TILE_TYPES}`
- 产出：
  - `SuitAwareResBlock(channels: int, num_groups: int = 8, dropout: float = 0.05)`
  - `RiichiResNet(cfg: ModelConfig)`（`forward(self, x: Tensor, legal_mask: Tensor | None = None) -> tuple[Tensor, Tensor]`，返回 `(policy_logits [B,84], value_logits [B,4])`）
  - `LossBreakdown`（dataclass：`total`, `policy_loss`, `value_loss`）
  - `compute_joint_loss(policy_logits, value_logits, target_actions, target_ranks, legal_mask, value_weight: float = 0.25) -> LossBreakdown`
  - `CategoryAccuracyTracker`（`update(policy_logits, legal_mask, target_actions, value_logits, target_ranks)`、`compute() -> dict[str, float]`，含 overall Top-1/Top-3、6 类准确率与 Value Brier score）

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #5a）**

```python
def test_no_batchnorm_and_suit_boundary_isolation():
    model = RiichiResNet(small_cfg)
    assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) for m in model.modules())
    # 仅在 SuitAwareConv1d 子模块中扰动 1p(index=9)，断言 9m(index=8) 输出绝对不变（整块含全局 GroupNorm/SE 不做此断言）
    # 对整个 SuitAwareResBlock 互换万子 [0:9] 与筒子 [9:18] 输入，断言输出严格等变
    ...

def test_masked_joint_loss_fp32_safe_and_zero_illegal_grad():
    # 在 float16/bfloat16 autocast 下验证非法槽位梯度恒为 0 且损失无 NaN/Inf
    ...

def test_tiny_batch_overfit_sanity():
    # 固定 32 条随机合法样本训练 80 步，断言 policy Top-1 达到 1.0 且总损失下降 > 90%
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/models/test_riichi_resnet.py tests/training/test_loss.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `riichi_resnet.py` 与 `loss.py`**

`RiichiResNet`：Stem `Conv1d(146->D, k=1) + GroupNorm(8, D) + SiLU` -> `N` 个 `SuitAwareResBlock`（万/筒/索共享 `Conv1d(k=3, p=1)`，字牌独立 `Conv1d(k=1)`，接 `GroupNorm` + SE 通道注意力 + 残差）-> 34 牌位可学习位置编码 + `M` 层 Pre-LN `TransformerEncoderLayer` -> 双头（Policy 空间分支 `[B, 2, 34]` 对齐 `0..33` 与 `47..80` + 全局均值/最大池化分支输出其余 16 维；Value 全局池化输出 4 维终局顺位）。`compute_joint_loss` 在 `float32` 中执行 `masked_fill(~legal_mask, -1e9)`。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/models/test_riichi_resnet.py tests/training/test_loss.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/models/__init__.py src/nonoka_bot/models/riichi_resnet.py src/nonoka_bot/training/__init__.py src/nonoka_bot/training/loss.py tests/models/test_riichi_resnet.py tests/training/test_loss.py
git commit -m "feat: 实现 RiichiResNet 双头网络与掩码联合损失"
```

---

### Task 8: 原子断点存档与 AMP / TensorBoard 训练器

**文件：**
- 创建：`src/nonoka_bot/training/checkpoint.py`、`src/nonoka_bot/training/trainer.py`
- 测试：`tests/training/test_trainer.py`

**接口：**
- 依赖：`models.riichi_resnet.RiichiResNet`、`training.loss.{compute_joint_loss, CategoryAccuracyTracker}`、`config.TrainConfig`
- 产出：
  - `save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None`（先写同目录 `.tmp`、`flush` + `fsync`，再 `os.replace`）
  - `load_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict[str, Any]`
  - `Trainer(model, train_cfg, save_dir, log_dir, device="auto")`
    - `fit(train_loader, val_loader, resume: str = "auto") -> Path`
    - `evaluate_loader(val_loader) -> dict[str, float]`

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #5b）**

```python
def test_atomic_save_preserves_previous_checkpoint_on_crash(tmp_path, monkeypatch):
    # 先保存 step=10，再 monkeypatch os.replace 抛出 RuntimeError 模拟写盘崩溃
    # 断言旧 latest.pt 依然可加载且 global_step == 10
    ...

def test_resume_auto_exact_once_sample_ids_and_tensorboard(tmp_path):
    # 连续跑完 2 个微块记录所有参与梯度更新的 (game_id, step_idx) 样本集合 S_cont
    # 另起运行在微块 0 排空存档后中断，再用 resume="auto" 跑完微块 1，断言样本集合 S_resume == S_cont（零漏样、零重复）且 TensorBoard 事件文件生成
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/training/test_trainer.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `checkpoint.py` 与 `trainer.py`**

`Trainer` 集成 `AdamW`、5% 线性预热 + 余弦退火、梯度裁剪 `max_norm=1.0`、按硬件自动选择 `bfloat16`（L4/A100）或 `float16 + GradScaler`（T4）、每 20 分钟/固定步数原子写入 `latest.pt`、验证集策略 CE 刷新最优时写入 `best.pt`，并把损失与 6 类准确率写入 TensorBoard。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/training/test_trainer.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/training/checkpoint.py src/nonoka_bot/training/trainer.py tests/training/test_trainer.py
git commit -m "feat: 实现原子断点存档与 AMP TensorBoard 训练器"
```

---

### Task 9: 神经推理智能体与内置基线对手

**文件：**
- 创建：`src/nonoka_bot/agents/__init__.py`、`src/nonoka_bot/agents/base.py`、`src/nonoka_bot/agents/baselines.py`、`src/nonoka_bot/agents/neural_agent.py`
- 测试：`tests/agents/test_agents.py`

**接口：**
- 依赖：`env.board_state.IncrementalBoardState`、`env.encoder.SpatialFeatureEncoder`、`env.action_codec.{build_legal_mask, decode_action}`、`models.riichi_resnet.RiichiResNet`
- 产出：
  - `ActionPrediction`（dataclass：`action: Action`, `action_id: int`, `probs: np.ndarray (84,)`, `rank_probs: np.ndarray (4,)`, `legal_mask: np.ndarray (84,)`）
  - `BaseAgent`（协议：`reset() -> None`、`act(obs: Observation) -> Action`）
  - `RandomBaselineAgent(seed: int = 0)`
  - `ShantenHeuristicAgent(seed: int = 0)`（使用 `calculate_shanten` 与最大进张牌效规则，能和必和、听牌默认立直）
  - `NeuralAgent(model, device="cpu", temperature: float = 0.0, rank_points=(90.0, 45.0, 0.0, -135.0))`（维护自身增量 `IncrementalBoardState`，通过 `obs.new_events()` 增量同步，暴露 `predict(obs: Observation) -> ActionPrediction` 与 `from_checkpoint(ckpt_path, device)`）

- [ ] **Step 1: 编写失败的单元测试**

```python
def test_neural_agent_plays_5_full_hanchans_with_zero_illegal_actions():
    # 使用随机权重 small 模型在 RiichiEnv(..., validate_actions=True) 下跑完 5 局完整半庄
    ...

def test_shanten_heuristic_beats_random_baseline():
    # 20 局 1v3 快速验证：ShantenHeuristicAgent 平均顺位 < 2.0
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/agents/test_agents.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `base.py`、`baselines.py` 与 `neural_agent.py`**

`NeuralAgent.predict()` 在 `torch.no_grad()` 下计算合法掩码概率与终局顺位概率；`temperature == 0.0` 时执行确定性 `argmax`，`> 0` 时按温度采样，最后经 `decode_action` 保持真实 `tsumogiri`。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/agents/test_agents.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/agents/__init__.py src/nonoka_bot/agents/base.py src/nonoka_bot/agents/baselines.py src/nonoka_bot/agents/neural_agent.py tests/agents/test_agents.py
git commit -m "feat: 实现神经推理智能体与随机/向听牌效基线"
```

---

### Task 10: 双向 MJAI v1 协议适配器

**文件：**
- 创建：`src/nonoka_bot/agents/mjai_adapter.py`
- 测试：`tests/agents/test_mjai_adapter.py`

**接口：**
- 依赖：`agents.base.BaseAgent`、`riichienv`（`RiichiEnv`, `GameRule`, `Observation`, `Action`, `ActionType`）
- 产出：
  - `serialize_action_to_mjai(action: Action, obs: Observation, actor: int, last_target_actor: int | None) -> dict[str, Any]`（普通荣和 `target` 为出牌者，抢杠荣和 `target` 为开杠者）
  - `MjaiStdioBot(agent: BaseAgent, seat: int)`（本地标准 MJAI v1 `stdin/stdout` JSON 行循环；安全忽略未知事件与未知字段；可选回显 `request_id`，但一期不宣称直连 RiichiLab WebSocket/`action_ack` 协议）
  - `ExternalMjaiSubprocessAgent(cmd: Sequence[str], seat: int, timeout_sec: float = 10.0)`（实现 `BaseAgent`，可将外部 Mortal 或自身 `MjaiStdioBot` 作为竞技场对手接入）

- [ ] **Step 1: 编写失败的单元测试（覆盖 Review Focus #6）**

```python
def test_serializer_emits_tsumogiri_and_call_target():
    # dahai 必须显式包含 bool 型 tsumogiri；chi/pon/daiminkan/普通 ron 的 target 指向出牌者；抢杠 ron 的 target 指向开杠者
    ...

def test_stdio_bot_ignores_unknown_fields_and_echoes_request_id():
    # 输入含未知字段与 request_id="req-1" 的事件，断言无崩溃且回复回显 request_id
    ...

def test_loopback_full_hanchan_between_stdio_bot_and_subprocess_wrapper():
    # 用 ExternalMjaiSubprocessAgent 启动运行 RandomBaselineAgent 的 MjaiStdioBot，在 RiichiEnv(validate_actions=True) 下完整打完 1 局半庄
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/agents/test_mjai_adapter.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `src/nonoka_bot/agents/mjai_adapter.py`**

自定义 `serialize_action_to_mjai` 不直接依赖不完整的 `Action.to_mjai()`：通过 `riichienv.convert.tid_to_mjai` 输出规范牌名，切牌通过 `action.tile == obs.drawn_tile` 写入 `tsumogiri`，鸣牌与荣和写入 `target=last_discard_actor`；`ExternalMjaiSubprocessAgent` 通过 `subprocess.Popen` 管理子进程并在 `close()` / 析构时可靠回收。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/agents/test_mjai_adapter.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/agents/mjai_adapter.py tests/agents/test_mjai_adapter.py
git commit -m "feat: 实现双向 MJAI v1 协议适配器与自定义序列化器"
```

---

### Task 11: 同牌山四座位轮换竞技场与逐打牌谱分析器

**文件：**
- 创建：`src/nonoka_bot/eval/__init__.py`、`src/nonoka_bot/eval/arena.py`、`src/nonoka_bot/eval/analyzer.py`
- 测试：`tests/eval/test_arena.py`、`tests/eval/test_analyzer.py`

**接口：**
- 依赖：`agents.base.BaseAgent`、`agents.neural_agent.NeuralAgent`、`env.decision_filter.is_decision_step`、`env.action_codec.{encode_action, format_action_id}`、`riichienv`（`RiichiEnv`, `MjaiReplay`, `MjSoulReplay`, `GameRule`）
- 产出：
  - `ArenaReport`（dataclass：`num_seeds`, `num_games`, `avg_rank`, `rank_ci95`, `rank_rates`, `win_rate`, `deal_in_rate`, `call_rate`, `riichi_rate`, `per_seed_avg_ranks`）
  - `run_duplicate_wall_arena(candidate_factory, opponent_factory, num_seeds: int = 100, mode: str = "1v3", base_seed: int = 2026) -> ArenaReport`
  - `MoveReview`（dataclass：`kyoku_label`, `turn_index`, `phase`, `actual_action_id`, `actual_label`, `best_action_id`, `best_label`, `p_actual`, `p_best`, `ratio`, `grade`, `top_k`, `expected_rank_score`）
  - `ReplayAnalysisReport`（dataclass：`source_path`, `rule_preset`, `seat`, `total_decisions`, `match_rate`, `grade_counts`, `moves`, `score_curve`）
  - `analyze_replay(replay_path: Path, seat: int, agent: NeuralAgent, input_format: str = "auto", rule_preset: str = "tenhou", rank_points: tuple[float, float, float, float] = (90.0, 45.0, 0.0, -135.0), top_k: int = 3) -> ReplayAnalysisReport`
  - `export_report_markdown(report: ReplayAnalysisReport, out_path: Path) -> Path`
  - `export_report_json(report: ReplayAnalysisReport, out_path: Path) -> Path`

- [ ] **Step 1: 编写失败的单元测试**

```python
def test_duplicate_wall_arena_rotates_all_4_seats_deterministically():
    # 2 个种子 × 4 座位轮换 = 8 局，断言 rank_rates 之和为 1.0，相同 base_seed 重跑结果完全一致
    ...

def test_analyze_mjai_replay_grades_moves_and_splits_riichi_steps():
    # 分析 1 局真实生成的 MJAI .jsonl 牌谱，断言过滤掉单动作强制步、立直两步分别评级、grade 仅取 Match/Reasonable/Inaccuracy/Blunder、生成预期顺位分曲线与 Markdown/JSON 导出
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/eval/test_arena.py tests/eval/test_analyzer.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `arena.py` 与 `analyzer.py`**

`arena.py` 按配对控制实验计算平均顺位及种子间配对 `95%` 置信区间；`analyzer.py` 优先打磨天凤/RiichiLab 标准 MJAI `.jsonl` 路径（并输出可直接喂给 `riichienv.visualizer.GameViewer` 的兼容信息），同时支持 `MjSoulReplay`（gzip JSON / 已解码字典）及 `rule_preset="mjsoul"`；分级规则严格遵循 `ratio = P(actual) / P(best)`，使用客观偏好偏离标签：Top-1 为 `Match`（与模型一致），`>= 0.2` 为 `Close`（合理备选），`0.05 <= ratio < 0.2` 为 `Divergent`（明显偏离），`< 0.05` 为 `Review`（高度偏离模型偏好，建议复查）。

- [ ] **Step 4: 运行测试确认通过并提交**

运行：`uv run pytest tests/eval/test_arena.py tests/eval/test_analyzer.py -v`
预期：PASS。
```bash
git add src/nonoka_bot/eval/__init__.py src/nonoka_bot/eval/arena.py src/nonoka_bot/eval/analyzer.py tests/eval/test_arena.py tests/eval/test_analyzer.py
git commit -m "feat: 实现同牌山轮换竞技场与逐打牌谱分析器"
```

---

### Task 12: 统一命令行入口 `nonoka` 与 Google Colab 开箱笔记本

**文件：**
- 创建：`src/nonoka_bot/cli.py`、`notebooks/01_colab_quickstart_train.ipynb`、`notebooks/02_colab_eval_and_review.ipynb`
- 测试：`tests/test_cli.py`、`tests/test_notebooks.py`

**接口：**
- 依赖：Task 1–11 全部模块
- 产出：
  - `nonoka` CLI 子命令：`download`、`benchmark`、`train`、`eval`、`analyze`、`mjai-bot`
  - `notebooks/01_colab_quickstart_train.ipynb`（挂载 Google Drive -> `git clone/pull https://github.com/sricottlyu/NonokaBot` -> `pip install -e .` -> 复制分片至 `/content/data/` -> 60 秒 `benchmark` 体检 -> Tier 0/1/2 `--resume auto` 训练 -> 启动 TensorBoard）
  - `notebooks/02_colab_eval_and_review.ipynb`（加载 `best.pt` -> 400 局同牌山轮换竞技场评测 -> 上传/选择 MJAI `.jsonl` 牌谱做逐打分析与预期顺位分曲线绘图 -> 启动 `riichienv` 3D `GameViewer`）

- [ ] **Step 1: 编写失败的单元测试**

```python
def test_cli_subcommands_help_and_mini_smoke(tmp_path):
    # 校验 download/benchmark/train/eval/analyze/mjai-bot --help 均返回 0，并用合成小权重跑通 eval 与 analyze 子命令
    ...

def test_colab_notebooks_valid_json_ast_and_no_secrets():
    # 校验两份 .ipynb 均为合法 nbformat v4，剥离 % / ! 魔法命令后所有 Python code cell 可通过 ast.parse，且不含任何硬编码 token 或个人本地盘符路径
    ...
```

- [ ] **Step 2: 运行测试确认失败**

运行：`uv run pytest tests/test_cli.py tests/test_notebooks.py -v`
预期：FAIL。

- [ ] **Step 3: 实现 `cli.py` 与两份 Colab 笔记本**

所有笔记本单元格附简洁简体中文说明，明确标注哪些步骤需要在 Colab 中选择 T4 / L4 / A100 运行时，以及如何通过 Google Drive 保存与恢复训练存档。

- [ ] **Step 4: 运行全量测试与静态检查并提交**

运行：`uv run pytest -v; uv run ruff check src tests`
预期：全部测试 PASS，代码风格检查零错误。
```bash
git add src/nonoka_bot/cli.py notebooks/01_colab_quickstart_train.ipynb notebooks/02_colab_eval_and_review.ipynb tests/test_cli.py tests/test_notebooks.py
git commit -m "feat: 实现 nonoka 命令行入口与 Colab 训练复盘笔记本"
```

---

## 自检核对表

1. **规格覆盖度**：Task 1 覆盖仓库/依赖/配置，Task 2 覆盖 84 维动作编解码与摸切保真，Task 3 覆盖 `(146, 34)` 编码器与立直第二步标志，Task 4 覆盖终局供托与顺位真值，Task 5 覆盖去重与全局冻结清单，Task 6 覆盖 tmpfs 桥接/单环形缓冲区/`zstd` 兜底/基准探针，Task 7 覆盖 `RiichiResNet` 与掩码损失/6 类指标，Task 8 覆盖原子存档/断点续训/AMP/TensorBoard，Task 9 覆盖神经推理与基线，Task 10 覆盖双向 MJAI v1 适配器，Task 11 覆盖同牌山轮换竞技场与逐打分析，Task 12 覆盖 CLI 与 Colab 笔记本。无遗漏。
2. **契约一致性**：所有跨任务接口名称、维度（`146×34`、`84`、`4`）、规则预设（`4p-red-half` + `GameRule.default_tenhou()`）与数据源过滤条件在 12 个任务中完全统一。
3. **重点风险闭环**：Review Focus 的 6 项边界情况已分别绑定到 Task 2、3、4、5、6、7、8、10 的测试步骤。

---

# English

# NonokaBot Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and thoroughly test the complete Phase 1 `nonoka_bot` package from scratch — covering the `(146, 34)` leak-free spatial feature encoder, 84-dim 2-step Riichi action codec, deduplicated streaming data pipeline, dual-head `RiichiResNet`, atomic resume trainer, bidirectional MJAI v1 protocol adapter, duplicate-wall 4-seat rotation arena, move-by-move replay analyzer, and turnkey Google Colab notebooks.

**Architecture:** Delegate rules adjudication, replay stepping, and fast simulation to the open-source Rust engine `riichienv`, while implementing all AI core components (incremental board state, feature encoding, action codec, data streaming, neural architecture, training loop, arena, and analyzer) as cleanly decoupled Python modules under `src/nonoka_bot/`. Develop and run contract/unit tests locally with `uv` + `pytest`, sync via GitHub, and run GPU training and 3D replay visualization on Google Colab.

**Tech Stack:** Python `>=3.10`, `uv`, `PyTorch`, `riichienv`, `numpy`, `pyarrow`, `datasets`/`huggingface_hub`, `zstandard`, `tensorboard`, `pyyaml`, `matplotlib`, `pytest`, `ruff`.

**Spec:** [docs/superpowers/specs/2026-12-23-mahjong-ai-design.md](../specs/2026-12-23-mahjong-ai-design.md)

## Global Constraints

- **Repository & License**: GitHub repo `https://github.com/sricottlyu/NonokaBot` (local path `d:\Projects\MahjongBot`), Python package `nonoka_bot` (`src/nonoka_bot/`), licensed under `MIT + NO CLAUDE License (MITNC-1.0)` (`SPDX: LicenseRef-MITNC-1.0`).
- **Environment & Dependency Pinning**: Python `>=3.10`, managed via `uv` locally and `pip install -e .` on Colab; pin `riichienv` to the minimum release containing upstream fixes #265 (`drawn_tile` isolation), #270 (chankan pass/furiten), #271 (multi-ron/kan dora), #283 (kuikae/kyuushu), and #284 (triple-ron steps), verified in Task 1's contract probe.
- **Canonical Rules**: Standardize training, arena, and primary replay review on `RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())` (100% aligned with both the Tenhou Houou corpus and RiichiLab 4-player ranked matches).
- **Feature Tensor Contract**: Fixed shape `(146, 34)` (`NUM_FEATURE_CHANNELS = 146`, `NUM_TILE_TYPES = 34`), relative seat order `[self, shimo, toimen, kami]`, zero scalar tile IDs.
- **Action Space Contract**: Fixed `NUM_ACTIONS = 84` (2-step `RIICHI`, red-5-aware discards/chi/pon, 34-slot ankan/kakan), deterministic `obs.drawn_tile` preference on normal discard decoding to preserve `tsumogiri`.
- **Normalization Constraint**: Exclusively use `GroupNorm` and Pre-LN `LayerNorm` inside `RiichiResNet` (zero `BatchNorm` modules anywhere).
- **Dataset Filtering & Deduplication**: Keep only `kyoku_first == 0`, `aka_flag is True`, and `source in {"nanfeng", "tenhou_to_mjai", "tenhou_new"}` (exclude `source == "dataset"`); **group, deduplicate, and split strictly by `deal_fingerprint` alone** (NEVER a composite `(game_id, deal_fingerprint)` key); training loaders exclude BOTH `exclude_game_ids` AND `exclude_fingerprints`, asserting pairwise disjoint fingerprint sets across train/val/test; freeze global 3,000-game `val_manifest` and 3,000-game `test_manifest`.
- **Unified Decision Filter & Censored `PASS` Exclusion**: Share `is_decision_step(obs)` (`int(build_legal_mask(obs).sum()) > 1`, NOT `len(obs.legal_actions()) > 1`) across train, val, test, and replay review; never rely on `kyoku.steps(seat=None, skip_single_action=True)`; exclude censored/ambiguous synthetic `PASS` labels overridden by another player's `pon`/`daiminkan`/`hora`.
- **Memory, Exact-Once Micro-Chunk Resume & Terms**: Single main-process compact `float16` Ring Shuffle Buffer (`16,384` on T4 / `65,536` on L4/A100); partition each shard into non-overlapping micro-chunks (e.g., `2,000` games/chunk), advancing `completed_chunk_id` and atomically saving (`.tmp` + `fsync` + `os.replace`) only after draining the buffer and applying gradients; hard-abort above `1%` desync rate; never commit raw Tenhou logs and confirm Tenhou terms before public weight releases or services.
- **Collaboration & Security Rules**: All repository Markdown files and commit messages are strictly bilingual (Simplified Chinese top half, independent English bottom half, top jump links for `.md`); `.gitignore` MUST exclude `GEMINI.md`, `.agents_progress.md`, `data/`, `checkpoints/`, `*.pt`, `*.pth`, `runs/`, and credentials/tokens; write clear Simplified Chinese comments in code; never run `git push` without explicit user confirmation.

## Review Focus

The 6 highest-risk edge cases implied by the spec are pinned directly to owning task tests:

1. **Invisible Step-2 state during 2-step Riichi & Dual-Path Parity (`is_riichi_discard_stage`)**: During replay Step-2 Riichi discard, `obs.events` has not yet appended `reach` (`riichienv-core/src/replay/mod.rs` L488–505), so `SpatialFeatureEncoder.encode(...)` takes an explicit `is_riichi_discard_stage: bool`; enforce both Dual-Path Parity (offline replay vs online `observe_event` bit-exact equality) and Anti-Leakage Invariance (mutating future wall/opponent hands). (Pinned in **Task 3**)
2. **Duplicate physical 136-TID `tsumogiri` fidelity, sorted `consume_tiles` chi classification & `legal_mask.sum() > 1`**: `decode_action` must prefer `obs.drawn_tile` to avoid broadcasting fake `tedashi`, derive chi low/mid/high from `tile // 4` vs `consume_tiles`, and define `is_decision_step(obs)` via `int(build_legal_mask(obs).sum()) > 1`. (Pinned in **Task 2**)
3. **Fingerprint-only grouped deduplication & unclaimed terminal `kyoutaku` sticks**: Never use a composite `(game_id, deal_fingerprint)` key; exclude BOTH `exclude_game_ids` AND `exclude_fingerprints`; terminal draws award unclaimed `kyoutaku * 1000` to **current 1st place** (`30,000` vs `29,000` + 2 sticks -> `32,000` vs `29,000`, tie-break seat `0 > 1 > 2 > 3`), and missing `end_game` raises `IncompleteGameError`. (Pinned in **Task 4 & Task 5**)
4. **Upstream `skip_single_action=True` ignored when `seat=None`, censored `PASS` & silent desyncs**: Filter `legal_mask.sum() <= 1` in Python across all splits, exclude ambiguous `PASS` labels overridden by another player's claim, and raise `DesyncCircuitBreakerError` above `1%` desyncs. (Pinned in **Task 6**)
5. **Mixed-precision (BF16/FP16) masked loss NaNs & exact-once micro-chunk resume**: Mask illegal logits in `float32` (`-1e9`) before CE; simulated mid-write crash preserves previous `latest.pt`; exact `(game_id, step_idx)` sample-ID set trained across 2 continuous chunks equals interrupted-after-chunk-0 + `--resume auto` chunk-1 (zero dropped, zero duplicated). (Pinned in **Task 7 & Task 8**)
6. **Incomplete `Action.to_mjai()` fields & chankan `target`**: Local standalone MJAI v1 Bot uses a custom serializer outputting explicit `tsumogiri` on `dahai`, discarder as `target` on normal ron, and **kan declarer as `target` on chankan ron**; safely ignore unknown fields and echo optional `request_id`. (Pinned in **Task 10**)

---

## File Map

- **Root metadata**: `.gitignore`, `pyproject.toml`, `README.md` (`LICENSE` already exists)
- **Configs**: `src/nonoka_bot/config.py`, `configs/model_{small,base,large}.yaml`, `configs/train_tier{0,1,2}.yaml`
- **Env & encoding**: `src/nonoka_bot/env/{decision_filter,action_codec,board_state,encoder}.py`
- **Data pipeline**: `src/nonoka_bot/data/{rank_target,dedup,downloader,replay_bridge,dataset,compact_cache}.py`, `src/nonoka_bot/benchmark.py`
- **Model & training**: `src/nonoka_bot/models/riichi_resnet.py`, `src/nonoka_bot/training/{loss,checkpoint,trainer}.py`
- **Agents & protocol**: `src/nonoka_bot/agents/{base,baselines,neural_agent,mjai_adapter}.py`
- **Evaluation & review**: `src/nonoka_bot/eval/{arena,analyzer}.py`
- **CLI & Colab notebooks**: `src/nonoka_bot/cli.py`, `notebooks/{01_colab_quickstart_train,02_colab_eval_and_review}.ipynb`
- **Test suite**: Mirrored unit and contract tests under `tests/`

---

### Task 1: Repository Bootstrap, `riichienv` Contract Probe & Config System

**Files:**
- Create: `.gitignore`, `pyproject.toml`, `README.md`, `src/nonoka_bot/__init__.py`, `src/nonoka_bot/config.py`
- Create: `configs/model_small.yaml`, `configs/model_base.yaml`, `configs/model_large.yaml`, `configs/train_tier0.yaml`, `configs/train_tier1.yaml`, `configs/train_tier2.yaml`
- Test: `tests/test_riichienv_contract.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: none (first task)
- Produces:
  - `ModelConfig` (`preset`, `in_channels=146`, `num_actions=84`, `channels`, `num_blocks`, `num_attn_layers`, `attn_heads`, `dropout=0.05`)
  - `TrainConfig` (`tier`, `batch_size`, `lr=1e-3`, `weight_decay=1e-4`, `warmup_ratio=0.05`, `min_lr=1e-5`, `max_grad_norm=1.0`, `value_weight=0.25`, `total_steps`, `ring_buffer_size`, `num_workers`, `precision`, `checkpoint_interval_sec=1200`, `val_interval_steps`, `desync_abort_ratio=0.01`, `use_compact_cache=False`)
  - `EvalConfig` (`num_seeds=100`, `mode="1v3"`, `base_seed=2026`, `temperature=0.0`, `rank_points=(90.0, 45.0, 0.0, -135.0)`)
  - `load_yaml_config(path: Path) -> dict[str, Any]`, `load_model_config(path: Path) -> ModelConfig`, `load_train_config(path: Path) -> TrainConfig`

- [ ] **Step 1: Initialize Git repo & root metadata files (do NOT push)**

Run `git init -b main` and `git remote add origin https://github.com/sricottlyu/NonokaBot.git` in `d:\Projects\MahjongBot`. Create `.gitignore` (excluding `GEMINI.md`, `.agents_progress.md`, `data/`, `checkpoints/`, `*.pt`, `*.pth`, `runs/`, `.venv/`, `.env`, `*.key`, `__pycache__/`, `*.pyc`, `.pytest_cache/`), `pyproject.toml` (`name = "nonoka-bot"`, `license = "LicenseRef-MITNC-1.0"`, `license-files = ["LICENSE"]`, `requires-python = ">=3.10"`, dependencies `riichienv`, `torch`, `numpy`, `pyarrow`, `huggingface-hub`, `zstandard`, `tensorboard`, `pyyaml`, `matplotlib`, script `nonoka = "nonoka_bot.cli:main"`), and bilingual `README.md` (with top jump links and MITNC-1.0 badge).

- [ ] **Step 2: Write failing contract probe and config tests**

```python
# tests/test_riichienv_contract.py
def test_riichienv_tenhou_contract():
    env = RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou(), validate_actions=True)
    obs_dict = env.reset()
    assert set(obs_dict.keys()) == {0}
    # Assert non-acting seat drawn_tile is None (Issue #265 regression)
    assert env.get_observation(1).drawn_tile is None
    # Verify MjaiReplay.from_jsonl + Kyoku.steps(seat=None, skip_single_action=False) yield format
    # Verify 2-step RIICHI (ActionType.RIICHI has tile=None followed by tenpai-only discard)
    # Verify env.ranks() index convention and record RANK_INDEX_BASE

# tests/test_config.py
def test_load_model_presets():
    assert load_model_config(Path("configs/model_small.yaml")).channels == 128
    assert load_model_config(Path("configs/model_base.yaml")).channels == 256
    assert load_model_config(Path("configs/model_large.yaml")).channels == 384
```

- [ ] **Step 3: Sync dependencies and run tests to confirm failure**

Run: `uv sync --dev; uv run pytest tests/test_config.py tests/test_riichienv_contract.py -v`
Expected: FAIL on missing `nonoka_bot.config`; inspect installed `riichienv` version and record the verified floor in `pyproject.toml`.

- [ ] **Step 4: Implement `src/nonoka_bot/__init__.py`, `src/nonoka_bot/config.py`, and all 6 YAML configs**

Define `model_small.yaml` (`D=128, N=8, M=1, attn_heads=4`), `model_base.yaml` (`D=256, N=16, M=2, attn_heads=8`), `model_large.yaml` (`D=384, N=24, M=2, attn_heads=8`); `train_tier0.yaml` (`batch_size=256, ring_buffer_size=4096, precision=fp16`), `train_tier1.yaml` (`batch_size=1024, ring_buffer_size=16384, precision=bf16`), and `train_tier2.yaml` (`batch_size=1024, ring_buffer_size=65536, precision=bf16`).

- [ ] **Step 5: Run tests to verify pass and commit**

Run: `uv run pytest tests/test_riichienv_contract.py tests/test_config.py -v`
Expected: PASS.
```bash
git add LICENSE .gitignore pyproject.toml README.md configs src/nonoka_bot/__init__.py src/nonoka_bot/config.py tests/test_riichienv_contract.py tests/test_config.py
git commit -m "chore: bootstrap NonokaBot repo, riichienv contract probes, and YAML configs"
```

---

### Task 2: 84-Dim Action Codec & Shared Decision Filter

**Files:**
- Create: `src/nonoka_bot/env/__init__.py`, `src/nonoka_bot/env/decision_filter.py`, `src/nonoka_bot/env/action_codec.py`
- Test: `tests/env/test_action_codec.py`

**Interfaces:**
- Consumes: `riichienv` (`Action`, `ActionType`, `Observation`)
- Produces:
  - `NUM_ACTIONS: int = 84`
  - `RED_FIVE_TIDS: tuple[int, int, int] = (16, 52, 88)`
  - `ACTION_CATEGORIES: tuple[str, ...] = ("discard", "chi", "pon", "kan", "riichi", "pass")`
  - `is_decision_step(obs: Observation) -> bool` (`int(build_legal_mask(obs).sum()) > 1`)
  - `encode_action(action: Action) -> int`
  - `build_legal_mask(obs: Observation) -> np.ndarray` (shape `(84,)`, `dtype=bool`)
  - `decode_action(action_id: int, obs: Observation) -> Action`
  - `action_id_to_category(action_id: int) -> str`
  - `format_action_id(action_id: int) -> str`

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #2)**

```python
def test_red_five_and_normal_discard_ids():
    assert encode_action(Action(type=ActionType.DISCARD, tile=16)) == 34  # 5mr
    assert encode_action(Action(type=ActionType.DISCARD, tile=17)) == 4   # 5m
    assert encode_action(Action(type=ActionType.DISCARD, tile=52)) == 35  # 5pr
    assert encode_action(Action(type=ActionType.DISCARD, tile=88)) == 36  # 5sr

def test_chi_position_independent_of_consume_tiles_order():
    a_sorted = Action(type=ActionType.CHI, tile=12, consume_tiles=[8, 17])
    a_rev = Action(type=ActionType.CHI, tile=12, consume_tiles=[17, 8])
    assert encode_action(a_sorted) == encode_action(a_rev) == 39

def test_decode_normal_discard_prefers_drawn_tile_for_tsumogiri():
    # Hand holds two 1m tiles (tid=0 and tid=1) with obs.drawn_tile=1; decoding id=0 must pick tile==1
    ...
    assert decode_action(0, obs).tile == obs.drawn_tile

def test_is_decision_step_uses_encoded_legal_mask_not_raw_len():
    # Two physical copies of 1m only -> len(legal_actions)==2, legal_mask.sum()==1 -> False
    ...
    assert is_decision_step(obs) is False

def test_multi_game_legal_action_roundtrip():
    # Play 20 full Hanchans in RiichiEnv(validate_actions=True) verifying encode/mask/decode round-trip
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/env/test_action_codec.py -v`
Expected: FAIL (module not found).

- [ ] **Step 3: Implement `decision_filter.py` and `action_codec.py`**

Implement the exact `0..83` table from Spec Section 5: `0..33` normal discards, `34..36` red-5 discards, `37` `RIICHI`, `38..40` non-red chi low/mid/high, `41..43` red-5 chi low/mid/high, `44` non-red pon, `45` red-5 pon, `46` `DAIMINKAN`, `47..80` `ANKAN`/`KAKAN` (`47 + tile // 4`), `81` `TSUMO`/`RON`, `82` `KYUSHU_KYUHAI`, `83` `PASS`. Compute chi position strictly from `tile // 4` vs `sorted(c // 4 for c in consume_tiles)`. Prefer `obs.drawn_tile` on normal discard decode and lexicographically smallest `consume_tiles` on tied chi/pon options.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/env/test_action_codec.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/env/__init__.py src/nonoka_bot/env/decision_filter.py src/nonoka_bot/env/action_codec.py tests/env/test_action_codec.py
git commit -m "feat: add 84-dim action codec with tsumogiri fidelity and shared decision filter"
```

---

### Task 3: Incremental Board State & `(146, 34)` Spatial Feature Encoder

**Files:**
- Create: `src/nonoka_bot/env/board_state.py`, `src/nonoka_bot/env/encoder.py`
- Test: `tests/env/test_encoder.py`

**Interfaces:**
- Consumes: `action_codec.build_legal_mask`, `riichienv` (`Observation`, `calculate_shanten`, `convert`)
- Produces:
  - `NUM_FEATURE_CHANNELS: int = 146`
  - `NUM_TILE_TYPES: int = 34`
  - `CHANNEL_SPECS: tuple[tuple[str, int, int], ...]`
  - `IncrementalBoardState` (`reset_kyoku`, `apply_event`, `sync_from_events`; tracks `is_riichi_discard_stage`, `rivers`, `tedashi_flags`, `riichi_sutehai`, `last_tedashi`, `genbutsu`, `melds`, `ankans`, `dora_indicators`, `scores`, `honba`, `kyotaku`, `bakaze`, `kyoku`, `oya`, `remaining_draws`, `last_discard_tile`, `last_discard_actor`, `furiten`)
  - `SpatialFeatureEncoder.encode(self, state: IncrementalBoardState, obs: Observation, *, is_riichi_discard_stage: bool = False, dtype: np.dtype = np.float16) -> np.ndarray` (shape `(146, 34)`)

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #1)**

```python
def test_channel_specs_sum_to_146():
    assert sum(end - start for _, start, end in CHANNEL_SPECS) == 146

def test_riichi_step2_sets_explicit_discard_stage_flag():
    # Explicit is_riichi_discard_stage=True sets plane == 1.0; False sets 0.0; reach_accepted sets riichi_declared == 1.0
    ...

def test_relative_seat_order_rotation():
    # Same board seen from seat 0 vs seat 1 rotates opponent channels cleanly by 1 slot
    ...

def test_encoder_matches_live_obs_across_10_games():
    # 10 Hanchans verifying frame-by-frame agreement with obs.hand/obs.dora_indicators, finite values, shape (146, 34)
    ...

def test_offline_replay_matches_online_inference_bit_exact():
    # Same log via offline MjaiReplay vs online observe_event: bit-exact features & legal mask at every decision step
    ...

def test_anti_leakage_mutating_future_wall_and_opponent_hands():
    # Mutating future events and concealed opponent hands leaves current features & mask bit-exact unchanged
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/env/test_encoder.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `board_state.py` and `encoder.py`**

Implement the exact `5 + 6 + 32 + 12 + 48 + 18 + 25 = 146` channel layout from Spec Section 4. Zero scalar `tile_type / 33.0` channels; single `riichienv.calculate_shanten` call for own hand only; relative seat mapping `(abs_seat - obs.player_id) % 4`.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/env/test_encoder.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/env/board_state.py src/nonoka_bot/env/encoder.py tests/env/test_encoder.py
git commit -m "feat: add incremental board state and 146x34 purely spatial feature encoder"
```

---

### Task 4: Ground-Truth Tenhou Final Scores & Rank Extractor

**Files:**
- Create: `src/nonoka_bot/data/__init__.py`, `src/nonoka_bot/data/rank_target.py`
- Test: `tests/data/test_rank_target.py`

**Interfaces:**
- Consumes: standard library only
- Produces:
  - `IncompleteGameError(ValueError)`
  - `compute_hanchan_final_scores(events: Sequence[dict[str, Any]]) -> list[int]`
  - `scores_to_ranks(final_scores: Sequence[int]) -> list[int]` (values `0..3`, tie-break `0 > 1 > 2 > 3`)
  - `compute_hanchan_final_ranks(events: Sequence[dict[str, Any]]) -> list[int]`

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #3b)**

```python
def test_terminal_draw_awards_unclaimed_kyoutaku_to_first():
    # Terminal draw with 2 unclaimed riichi sticks awards +2000 to current 1st place: 30000 vs 29000 -> 32000 vs 29000
    # Tie [29000, 29000, ...] + 2 sticks -> [31000, 29000, ...] (seat 0 tie-break)
    ...

def test_tie_break_uses_starting_seat_order():
    assert scores_to_ranks([25000, 25000, 25000, 25000]) == [0, 1, 2, 3]

def test_truncated_game_raises_incomplete_error():
    # Missing end_game must raise IncompleteGameError
    ...

def test_matches_riichienv_scores_and_ranks_on_30_games():
    # 30 live RiichiEnv Hanchans verifying 100% agreement with env.scores() and env.ranks()
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/data/test_rank_target.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/nonoka_bot/data/rank_target.py`**

Validate `start_game..end_game`, track final round `start_kyoku.scores`, `kyotaku`, `reach_accepted`, and `hora`/`ryukyoku` `deltas`, and award any remaining `kyoutaku * 1000` to 1st place (starting seat tie-break `0 > 1 > 2 > 3`).

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/data/test_rank_target.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/data/__init__.py src/nonoka_bot/data/rank_target.py tests/data/test_rank_target.py
git commit -m "feat: add ground-truth Tenhou final score and rank extractor with kyoutaku handling"
```

---

### Task 5: Dataset Downloader, Cross-Source Deduplication & Frozen Split Manifest

**Files:**
- Create: `src/nonoka_bot/data/dedup.py`, `src/nonoka_bot/data/downloader.py`
- Test: `tests/data/test_dedup.py`

**Interfaces:**
- Consumes: `pyarrow`, `huggingface_hub`
- Produces:
  - `ALLOWED_SOURCES: frozenset[str] = frozenset({"nanfeng", "tenhou_to_mjai", "tenhou_new"})`
  - `is_valid_game_record(row: Mapping[str, Any]) -> bool`
  - `compute_deal_fingerprint(events_str: str) -> str`
  - `build_split_manifests(parquet_paths: Sequence[Path], output_dir: Path, val_count: int = 3000, test_count: int = 3000, seed: int = 2026) -> dict[str, Path]`
  - `download_parquet_shards(shard_indices: Sequence[int], dest_dir: Path, repo_id: str = "hhim8826/tenhou-houou-mjai") -> list[Path]`

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #3a)**

```python
def test_filter_excludes_dataset_source_tonpuu_and_no_aka():
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": True, "source": "nanfeng"}) is True
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": True, "source": "dataset"}) is False
    assert is_valid_game_record({"kyoku_first": 4, "aka_flag": True, "source": "nanfeng"}) is False
    assert is_valid_game_record({"kyoku_first": 0, "aka_flag": False, "source": "tenhou_to_mjai"}) is False

def test_deal_fingerprint_dedups_different_game_ids():
    # Two rows with differing game_id hashes but identical round-1 hands/dora must deduplicate cleanly
    ...

def test_split_manifests_are_deterministic():
    # Repeated calls with same seed emit identical disjoint val/test manifests
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/data/test_dedup.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `dedup.py` and `downloader.py`**

Stream Parquet rows via `pyarrow.parquet.ParquetFile`, enforce `ALLOWED_SOURCES`, **group and deduplicate strictly by `deal_fingerprint` alone** (NEVER a composite `(game_id, deal_fingerprint)` key), split by fingerprint group, write `val_manifest.json` (storing both `game_ids` and `fingerprints`) and `test_manifest.json` + `manifest_summary.json`, and assert pairwise disjoint fingerprint sets. Implement resumable Hugging Face shard downloads in `downloader.py`.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/data/test_dedup.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/data/dedup.py src/nonoka_bot/data/downloader.py tests/data/test_dedup.py
git commit -m "feat: add cross-source deduplication, frozen split manifests, and shard downloader"
```

---

### Task 6: Pure-Memory `RiichiEnv.apply_event` Replay Bridge, Single-Buffer Streaming Dataset, `zstd` Fallback & Benchmark Probe

**Files:**
- Create: `src/nonoka_bot/data/replay_bridge.py`, `src/nonoka_bot/data/dataset.py`, `src/nonoka_bot/data/compact_cache.py`, `src/nonoka_bot/benchmark.py`
- Test: `tests/data/test_dataset.py`

**Interfaces:**
- Consumes: `SpatialFeatureEncoder`, `encode_action`, `build_legal_mask`, `is_decision_step`, `compute_hanchan_final_ranks`, `is_valid_game_record`, `compute_deal_fingerprint`
- Produces:
  - `TrainingSample` (`features: np.ndarray (146,34) float16`, `legal_mask: np.ndarray (84,) bool`, `target_action: int`, `final_rank: int`, `sample_id: tuple[str, int]`)
  - `ReplayDesyncError(RuntimeError)`, `DesyncCircuitBreakerError(RuntimeError)`
  - `get_worker_tmpfs_path() -> Path`
  - `iter_game_samples(events_str, encoder, tmp_path, rule=None, game_id="") -> Iterator[TrainingSample]` (excludes censored `PASS` labels; passes explicit `is_riichi_discard_stage=True` on Step-2 Riichi)
  - `MahjongShardIterableDataset(parquet_paths, exclude_game_ids, exclude_fingerprints, chunk_size_games=2000, start_chunk=(0, 0), desync_abort_ratio=0.01)`
  - `RingShuffleDataLoader(dataset, batch_size, buffer_size, num_workers=0, seed=2026)` (advances `completed_chunk_cursor() -> tuple[int, int]` only after fully draining each chunk)
  - `write_compact_zstd_shard`, `CompactZstdIterableDataset`, `run_throughput_benchmark(loader, model, optimizer, device, duration_sec=60.0)` (reports `data_samples_per_sec`, `effective_train_samples_per_sec`, ratio, and projected 100M-sample hours/CU)

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #4)**

```python
def test_forced_single_action_steps_are_filtered_out():
    # Every emitted sample must satisfy legal_mask.sum() > 1 and legal_mask[target_action] is True
    ...

def test_desync_circuit_breaker_triggers_above_one_percent():
    # Corrupt shard with >1% desync rate raises DesyncCircuitBreakerError
    ...

def test_ring_shuffle_loader_cursor_resume_and_zstd_roundtrip():
    # Cursor resume skips already-seen games; RingShuffleDataLoader mixes samples; zstd round-trip is bit-exact
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/data/test_dataset.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `replay_bridge.py`, `dataset.py`, `compact_cache.py`, and `benchmark.py`**

Reuse `/dev/shm/nonoka_worker_{pid}.jsonl` (falling back to `tempfile.gettempdir()` on Windows); call `kyoku.steps(seat=None, rule=GameRule.default_tenhou(), skip_single_action=False)` once per kyoku and filter via `is_decision_step(obs)`; hold a single `float16` ring shuffle buffer in the main process only; report DataLoader vs GPU throughput ratio in `benchmark.py`.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/data/test_dataset.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/data/replay_bridge.py src/nonoka_bot/data/dataset.py src/nonoka_bot/data/compact_cache.py src/nonoka_bot/benchmark.py tests/data/test_dataset.py
git commit -m "feat: add tmpfs replay bridge, single-buffer streaming dataset, zstd cache, and benchmark"
```

---

### Task 7: `RiichiResNet` Dual-Head Network, Masked Joint Loss & 6-Category Metrics

**Files:**
- Create: `src/nonoka_bot/models/__init__.py`, `src/nonoka_bot/models/riichi_resnet.py`, `src/nonoka_bot/training/__init__.py`, `src/nonoka_bot/training/loss.py`
- Test: `tests/models/test_riichi_resnet.py`, `tests/training/test_loss.py`

**Interfaces:**
- Consumes: `ModelConfig`, `NUM_ACTIONS`, `ACTION_CATEGORIES`, `action_id_to_category`, `NUM_FEATURE_CHANNELS`, `NUM_TILE_TYPES`
- Produces:
  - `SuitAwareResBlock(channels: int, num_groups: int = 8, dropout: float = 0.05)`
  - `RiichiResNet(cfg: ModelConfig)` (`forward(x, legal_mask=None) -> tuple[Tensor, Tensor]`)
  - `LossBreakdown(total, policy_loss, value_loss)`
  - `compute_joint_loss(..., value_weight: float = 0.25) -> LossBreakdown`
  - `CategoryAccuracyTracker` (`update`, `compute`)

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #5a)**

```python
def test_no_batchnorm_and_suit_boundary_isolation():
    model = RiichiResNet(small_cfg)
    assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) for m in model.modules())
    # Perturbing 1p (index 9) leaves 9m (index 8) strictly untouched inside SuitAwareConv1d (not full block w/ global GroupNorm+SE)
    # Swapping Manzu [0:9] and Pinzu [9:18] on full SuitAwareResBlock is strictly equivariant
    ...

def test_masked_joint_loss_fp32_safe_and_zero_illegal_grad():
    # Under bf16/fp16 autocast, illegal logits get zero gradient and loss contains no NaN/Inf
    ...

def test_tiny_batch_overfit_sanity():
    # 32 fixed samples over 80 steps reach Top-1 == 1.0 and >90% loss reduction
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/models/test_riichi_resnet.py tests/training/test_loss.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `riichi_resnet.py` and `loss.py`**

Build Stem -> `N` `SuitAwareResBlock`s (weight-shared `Conv1d(k=3, p=1)` on Manzu/Pinzu/Souzu, independent `Conv1d(k=1)` on Honors, `GroupNorm(8, D)`, SE attention) -> learnable 34-tile positional embedding + `M` Pre-LN `TransformerEncoderLayer`s -> Policy Head (spatial `[B, 2, 34]` + pooled 16 logits) and Value Head (4 rank logits). Mask illegal logits with `-1e9` in `float32`.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/models/test_riichi_resnet.py tests/training/test_loss.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/models/__init__.py src/nonoka_bot/models/riichi_resnet.py src/nonoka_bot/training/__init__.py src/nonoka_bot/training/loss.py tests/models/test_riichi_resnet.py tests/training/test_loss.py
git commit -m "feat: add SuitAwareResBlock RiichiResNet, masked joint loss, and 6-category metrics"
```

---

### Task 8: Atomic Checkpointing & AMP / TensorBoard Trainer

**Files:**
- Create: `src/nonoka_bot/training/checkpoint.py`, `src/nonoka_bot/training/trainer.py`
- Test: `tests/training/test_trainer.py`

**Interfaces:**
- Consumes: `RiichiResNet`, `compute_joint_loss`, `CategoryAccuracyTracker`, `TrainConfig`
- Produces:
  - `save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None`
  - `load_checkpoint(path: Path, device: str | torch.device = "cpu") -> dict[str, Any]`
  - `Trainer(model, train_cfg, save_dir, log_dir, device="auto")` (`fit(train_loader, val_loader, resume="auto") -> Path`, `evaluate_loader(val_loader) -> dict[str, float]`)

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #5b)**

```python
def test_atomic_save_preserves_previous_checkpoint_on_crash(tmp_path, monkeypatch):
    # Save step=10, fail os.replace with RuntimeError, assert previous latest.pt stays readable at step=10
    ...

def test_resume_auto_exact_once_sample_ids_and_tensorboard(tmp_path):
    # Compare exact (game_id, step_idx) sample-ID sets trained across 2 continuous chunks vs interrupted-after-chunk-0 + resume="auto" chunk-1 (zero dropped, zero duplicated) + TB events
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/training/test_trainer.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `checkpoint.py` and `trainer.py`**

Implement `.tmp` + `flush` + `fsync` + `os.replace` atomic writes; `AdamW` with 5% linear warmup + cosine decay, gradient clipping `1.0`, automatic `bf16` / `fp16 + GradScaler`, Drive-safe periodic `latest.pt`, validation-gated `best.pt`, and TensorBoard logging for losses and 6-category accuracies.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/training/test_trainer.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/training/checkpoint.py src/nonoka_bot/training/trainer.py tests/training/test_trainer.py
git commit -m "feat: add atomic Drive-safe checkpointing and AMP/TensorBoard trainer"
```

---

### Task 9: Neural Inference Agent & Built-in Baselines

**Files:**
- Create: `src/nonoka_bot/agents/__init__.py`, `src/nonoka_bot/agents/base.py`, `src/nonoka_bot/agents/baselines.py`, `src/nonoka_bot/agents/neural_agent.py`
- Test: `tests/agents/test_agents.py`

**Interfaces:**
- Consumes: `IncrementalBoardState`, `SpatialFeatureEncoder`, `build_legal_mask`, `decode_action`, `RiichiResNet`
- Produces:
  - `ActionPrediction(action, action_id, probs, rank_probs, legal_mask)`
  - `BaseAgent` (`reset()`, `act(obs) -> Action`)
  - `RandomBaselineAgent(seed=0)`
  - `ShantenHeuristicAgent(seed=0)`
  - `NeuralAgent(model, device="cpu", temperature=0.0, rank_points=(90.0, 45.0, 0.0, -135.0))` (`predict(obs) -> ActionPrediction`, `from_checkpoint(ckpt_path, device)`)

- [ ] **Step 1: Write failing unit tests**

```python
def test_neural_agent_plays_5_full_hanchans_with_zero_illegal_actions():
    # 5 full Hanchans in RiichiEnv(validate_actions=True) with untrained small NeuralAgent
    ...

def test_shanten_heuristic_beats_random_baseline():
    # 20-game 1v3 check: ShantenHeuristicAgent average rank < 2.0
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/agents/test_agents.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `base.py`, `baselines.py`, and `neural_agent.py`**

`NeuralAgent` maintains incremental board state via `obs.new_events()`, performs greedy `argmax` when `temperature == 0.0` (temperature sampling when `> 0`), and decodes via `decode_action` to preserve `tsumogiri`.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/agents/test_agents.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/agents/__init__.py src/nonoka_bot/agents/base.py src/nonoka_bot/agents/baselines.py src/nonoka_bot/agents/neural_agent.py tests/agents/test_agents.py
git commit -m "feat: add NeuralAgent, RandomBaselineAgent, and ShantenHeuristicAgent"
```

---

### Task 10: Bidirectional MJAI v1 Protocol Adapter

**Files:**
- Create: `src/nonoka_bot/agents/mjai_adapter.py`
- Test: `tests/agents/test_mjai_adapter.py`

**Interfaces:**
- Consumes: `BaseAgent`, `riichienv` (`RiichiEnv`, `GameRule`, `Observation`, `Action`, `ActionType`)
- Produces:
  - `serialize_action_to_mjai(action: Action, obs: Observation, actor: int, last_target_actor: int | None) -> dict[str, Any]` (discarder on normal ron; kan declarer on chankan ron)
  - `MjaiStdioBot(agent: BaseAgent, seat: int)` (local standard MJAI v1 `stdin/stdout` only; ignores unknown fields and echoes optional `request_id`; Phase 1 does NOT claim live RiichiLab WebSocket/`action_ack` compatibility)
  - `ExternalMjaiSubprocessAgent(cmd: Sequence[str], seat: int, timeout_sec: float = 10.0)`

- [ ] **Step 1: Write failing unit tests (pinning Review Focus #6)**

```python
def test_serializer_emits_tsumogiri_and_call_target():
    # dahai includes explicit bool tsumogiri; chi/pon/daiminkan/normal ron target discarder; chankan ron targets kan declarer
    ...

def test_stdio_bot_ignores_unknown_fields_and_echoes_request_id():
    # Unknown event/fields do not crash; optional request_id="req-1" is echoed back
    ...

def test_loopback_full_hanchan_between_stdio_bot_and_subprocess_wrapper():
    # ExternalMjaiSubprocessAgent launches MjaiStdioBot wrapping RandomBaselineAgent for 1 full Hanchan
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/agents/test_mjai_adapter.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/nonoka_bot/agents/mjai_adapter.py`**

Custom MJAI serializer bypassing incomplete `Action.to_mjai()`; explicit `tsumogiri` via `action.tile == obs.drawn_tile`, explicit `target=last_discard_actor`; safe subprocess lifecycle cleanup in `ExternalMjaiSubprocessAgent`.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/agents/test_mjai_adapter.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/agents/mjai_adapter.py tests/agents/test_mjai_adapter.py
git commit -m "feat: add bidirectional MJAI v1 bot adapter and custom serializer"
```

---

### Task 11: Duplicate-Wall 4-Seat Rotation Arena & Move-by-Move Replay Analyzer

**Files:**
- Create: `src/nonoka_bot/eval/__init__.py`, `src/nonoka_bot/eval/arena.py`, `src/nonoka_bot/eval/analyzer.py`
- Test: `tests/eval/test_arena.py`, `tests/eval/test_analyzer.py`

**Interfaces:**
- Consumes: `BaseAgent`, `NeuralAgent`, `is_decision_step`, `encode_action`, `format_action_id`, `riichienv` (`RiichiEnv`, `MjaiReplay`, `MjSoulReplay`, `GameRule`)
- Produces:
  - `ArenaReport` (`num_seeds`, `num_games`, `avg_rank`, `rank_ci95`, `rank_rates`, `win_rate`, `deal_in_rate`, `call_rate`, `riichi_rate`, `per_seed_avg_ranks`)
  - `run_duplicate_wall_arena(candidate_factory, opponent_factory, num_seeds=100, mode="1v3", base_seed=2026) -> ArenaReport`
  - `MoveReview`, `ReplayAnalysisReport`
  - `analyze_replay(replay_path, seat, agent, input_format="auto", rule_preset="tenhou", rank_points=(90.0, 45.0, 0.0, -135.0), top_k=3) -> ReplayAnalysisReport`
  - `export_report_markdown(report, out_path) -> Path`, `export_report_json(report, out_path) -> Path`

- [ ] **Step 1: Write failing unit tests**

```python
def test_duplicate_wall_arena_rotates_all_4_seats_deterministically():
    # 2 seeds x 4 rotations = 8 games; rank_rates sum to 1.0; deterministic across repeated base_seed
    ...

def test_analyze_mjai_replay_grades_moves_and_splits_riichi_steps():
    # Filters forced single-action moves, reviews Step-1/Step-2 Riichi separately, classifies Match/Reasonable/Inaccuracy/Blunder, exports MD/JSON
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/eval/test_arena.py tests/eval/test_analyzer.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `arena.py` and `analyzer.py`**

Compute paired per-seed 95% confidence interval in `arena.py`. Prioritize Tenhou/RiichiLab MJAI `.jsonl` + 3D `GameViewer` linkage in `analyzer.py`, while supporting `MjSoulReplay` + `rule_preset="mjsoul"`. Grade objectively via `ratio = P(actual) / P(best)`: Top-1 `Match`, `>= 0.2` `Close`, `0.05..0.2` `Divergent`, `< 0.05` `Review`.

- [ ] **Step 4: Run test to verify pass and commit**

Run: `uv run pytest tests/eval/test_arena.py tests/eval/test_analyzer.py -v`
Expected: PASS.
```bash
git add src/nonoka_bot/eval/__init__.py src/nonoka_bot/eval/arena.py src/nonoka_bot/eval/analyzer.py tests/eval/test_arena.py tests/eval/test_analyzer.py
git commit -m "feat: add duplicate-wall 4-seat rotation arena and move-by-move replay analyzer"
```

---

### Task 12: Unified `nonoka` CLI & Turnkey Google Colab Notebooks

**Files:**
- Create: `src/nonoka_bot/cli.py`, `notebooks/01_colab_quickstart_train.ipynb`, `notebooks/02_colab_eval_and_review.ipynb`
- Test: `tests/test_cli.py`, `tests/test_notebooks.py`

**Interfaces:**
- Consumes: all modules from Tasks 1–11
- Produces:
  - `nonoka` CLI (`download`, `benchmark`, `train`, `eval`, `analyze`, `mjai-bot`)
  - `notebooks/01_colab_quickstart_train.ipynb` (Mount Drive -> clone/pull `NonokaBot` -> `pip install -e .` -> stage shards to `/content/data/` -> 60s `benchmark` -> Tier 0/1/2 `--resume auto` training -> TensorBoard)
  - `notebooks/02_colab_eval_and_review.ipynb` (Load `best.pt` -> 400-game duplicate-wall Arena -> MJAI `.jsonl` replay review & expected rank-score curve -> 3D `GameViewer`)

- [ ] **Step 1: Write failing unit tests**

```python
def test_cli_subcommands_help_and_mini_smoke(tmp_path):
    # Verify --help exits 0 for all 6 subcommands and smoke-test eval + analyze with a tiny checkpoint
    ...

def test_colab_notebooks_valid_json_ast_and_no_secrets():
    # Validate nbformat v4 JSON, parse every code cell AST after stripping % / ! magics, reject hardcoded tokens/local paths
    ...
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_cli.py tests/test_notebooks.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `cli.py` and both Colab notebooks**

Document each Colab cell concisely in Simplified Chinese, highlighting GPU selection (T4 / L4 / A100) and Google Drive persistence.

- [ ] **Step 4: Run full verification suite and commit**

Run: `uv run pytest -v; uv run ruff check src tests`
Expected: all tests PASS and lint check clean.
```bash
git add src/nonoka_bot/cli.py notebooks/01_colab_quickstart_train.ipynb notebooks/02_colab_eval_and_review.ipynb tests/test_cli.py tests/test_notebooks.py
git commit -m "feat: add unified nonoka CLI and turnkey Colab training/review notebooks"
```

---

## Self-Review Checklist

1. **Spec Coverage**: Task 1 covers repo/deps/configs; Task 2 covers 84-dim codec & `tsumogiri`; Task 3 covers `(146, 34)` encoder & Step-2 Riichi flag; Task 4 covers ground-truth rank/`kyoutaku` extraction; Task 5 covers deduplication & frozen manifests; Task 6 covers tmpfs bridge, single ring buffer, `zstd` cache, and benchmark; Task 7 covers `RiichiResNet` & masked loss/6-category metrics; Task 8 covers atomic checkpoints & AMP/TB trainer; Task 9 covers inference agent & baselines; Task 10 covers bidirectional MJAI v1; Task 11 covers duplicate-wall arena & replay analyzer; Task 12 covers CLI & Colab notebooks.
2. **Type & Contract Consistency**: Shapes (`(146, 34)`, `(84,)`, `(4,)`), canonical rule preset (`4p-red-half` + `GameRule.default_tenhou()`), and dataset filter constants match across all 12 tasks.
3. **Review Focus Closure**: All 6 high-risk failure modes map explicitly to failing-first tests in Tasks 2, 3, 4, 5, 6, 7, 8, and 10.
