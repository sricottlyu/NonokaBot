[简体中文](#简体中文) | [English](#english)

# 简体中文

# NonokaBot 设计规格书（第一阶段：监督学习 + 实战对战评测 + 逐打牌谱分析）

- **日期**：2026-12-23
- **状态**：已批准
- **GitHub 仓库**：`https://github.com/sricottlyu/NonokaBot`
- **许可证**：`MIT + NO CLAUDE License (MITNC-1.0)`（SPDX：`LicenseRef-MITNC-1.0`）
- **仓库本地路径**：`d:\Projects\MahjongBot`
- **Python 包名**：`nonoka_bot`

---

## 1. 项目意图、目标、非目标与红线

### 项目意图
利用 Google Colab 云端算力（Google AI Pro 套餐：每月约 200 Colab 算力单元，可使用 L4 / A100 显卡及 TB 级 Google Drive 云盘）与 GitHub 版本管理，构建一个**真正具备实战棋力**的四人立直麻将 AI。底层规则判定与高速对局模拟交由成熟的开源 Rust 引擎 `riichienv` 完成（充当“雀庄”），而特征工程、神经网络模型、训练管线、评测框架和牌谱分析器全部由我们用 PyTorch 从零编写（充当“打牌的大脑”）。

### 核心目标
1. **实战棋力达标**：在标准四人半庄（天凤凤凰桌规则）下压倒性击败随机与牌效启发式基线，并具备面向高水平对局的泛化能力。
2. **逐打牌谱分析**：输入真实对局牌谱后，对每一步非强制决策给出 AI Top-K 推荐打法、吻合率、与模型偏好偏离度的客观复查标记，以及整场对局的预期顺位得分走势图。
3. **代码透明、便于学习与维护**：保持低耦合、模块化的现代 PyTorch 工程结构并附带简体中文注释，让初学者能完整吃透数据处理、网络架构设计与训练调优全流程，同时把本地环境折腾降到最低。

### 牌谱使用与合规边界
- 天凤（Tenhou）对原始牌谱再分发及脱离天凤的对局/服务用途设有限制。本项目仓库**绝不包含或再分发任何原始天凤牌谱**。
- 第一阶段默认定位为个人学习与实验研究；若后续计划公开发布训练权重、搭建公开复盘/排行榜服务或接入外部平台，须事先核实天凤及目标平台条款并取得必要授权。

### 分阶段路线图
- **第一阶段（本文档范围）**：监督学习（行为克隆策略头 + 终局顺位价值头）、控制变量式对战评测、MJAI v1 协议适配器、逐打牌谱分析器，以及一键运行的 Colab 笔记本。
- **第二阶段（后续扩展，第一阶段预先做好架构兼容）**：以第一阶段策略与价值权重为初始值，在 `RiichiEnv` 中进行自博弈强化学习微调（PPO / Actor-Critic）。

### 非目标（本阶段不做）
- 不包含三人麻将（三麻）。
- 不做面向商业对局客户端的自动化挂机脚本或屏幕识别外挂。
- 不从零手写麻将规则、算番与振听引擎。

### 绝对红线（Anti-Goals）
- **零数据泄露**：绝不把对手暗手牌、未摸牌山或未来信息喂给模型；彻底清除跨数据源重复对局；训练/验证/测试集严格按整局划分，严禁按巡目切分。
- **不烧冤枉算力**：避免在 Google Drive FUSE 挂载盘上做随机小文件 I/O，也避免用低效纯 Python 解析把 GPU 晾在原地空等。
- **绝不输出非法动作**：所有推理与训练损失计算均施加严格的合法动作掩码（Legal Action Masking），并保持真实的摸切（`tsumogiri`）语义。

---

## 2. 备选方案对比与最终选型

| 方案 | 思路 | 优点 | 缺点与取舍 | 结论 |
| :--- | :--- | :--- | :--- | :--- |
| **方案 A** | 现成 Rust 引擎 `riichienv` + 从零手写 PyTorch 网络（`RiichiResNet`）与训练/评测/分析全流程 | 兼顾高实战上限与完全透明的代码结构；`pip` 即可安装引擎，Colab 零编译负担；最适合系统学习深度学习工程 | 需要自行设计无泄露特征编码器、高效流式数据管线与动作编解码器 | **已选定** |
| **方案 B** | 直接拉取开源最强项目 `Mortal`（`libriichi`）二次开发或微调 | 起步快，现成配套分析工具丰富 | Rust/Python 耦合极深，高度追求底层极限优化，更像黑盒调参，且 Colab 上维护 Rust 编译较繁琐，不利于理解网络与数据流本质 | 未采用 |
| **方案 C** | 纯 Python 极简教学原型 | 代码最简短，无需任何外部环境 | 解析百万级牌谱 CPU 瓶颈极为严重，会浪费大量 Colab GPU 算力单元，且难以支撑大样本实战评测与后续强化学习 | 未采用 |

### 端到端系统工作流

```mermaid
flowchart LR
    HF["Hugging Face 数据集 (212万+局凤凰桌牌谱)"] -->|"按需下载与去重"| GD["Google Drive 云盘 (缓存分片与模型存档)"]
    Local["本地工作区与 Antigravity (编写代码与轻量单测)"] -->|"git push"| GH["GitHub 仓库 (代码与配置中枢)"]
    GH -->|"git pull"| Colab["Google Colab GPU (T4调试 L4/A100训练)"]
    GD -->|"启动时复制到本地 SSD /content/data/"| Colab
    Colab -->|"原子保存 latest.pt 与 best.pt"| GD
    GD -->|"导出最优权重"| Eval["实战评测与逐打牌谱分析 (同牌山轮换对战与报告)"]
```

---

## 3. 对局规则与无泄露数据管线

### 标准训练规则
统一锁定 `RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())`，即天凤凤凰桌标准规则：
- 四人半庄（东南战），原点 25,000 点，返点 30,000 点，3 枚赤宝牌（`5mr`、`5pr`、`5sr`）。
- 有食断、有西入（南四局结束无人达到 30,000 点时进入西场加时）、有击飞（负分结束）、无头跳（允许双响）、有流局满贯。
- 五大中途流局：九种九牌、四风连打、四家立直、四杠散了、三家和了（三响）。
- **与雀魂规则差异及 RiichiLab 对齐说明**：雀魂三响不流局，且部分役满倍数、抢暗杠国士等细节不同。经核实，开源 AI 竞技平台 **RiichiLab（`riichi.dev`）四人排位同样运行在 `RiichiEnv`（`4p-red-half`，天凤规则 + MJAI 协议）** 上。因此第一阶段训练、标准评测与主力牌谱分析体验均优先对齐天凤规则与 MJAI 格式；同时牌谱分析器也保留切换到 `GameRule.default_mjsoul()` 与 `MjSoulReplay` 的次级支持。

### 数据集与严格去重
- **数据源**：Hugging Face `hhim8826/tenhou-houou-mjai`（2015–2026 年共 24 个 Parquet 分片，总计约 6.29 GB，超过 212 万局天凤凤凰桌四麻牌谱）。
- **基础过滤**：仅保留 `kyoku_first == 0`（半庄）且 `aka_flag == True`（有赤宝牌）。
- **消除跨源重复与按指纹分组划分（关键修正）**：上游数据集中，`source == "nanfeng"` 与 `source == "dataset"` 之间存在 **48,196 局完全相同的对局**，但因转换器在开杠宝牌时机与加杠赤 5 的 `consumed` 顺序上不同，导致它们的 BLAKE2b `game_id` 哈希值不同。因此我们**直接剔除 `source == "dataset"`**，仅保留 `source in {"nanfeng", "tenhou_to_mjai", "tenhou_new"}`（已无缝覆盖 2015-01-01 至 2026-09-10，超过 204 万局）。
- **指纹分组去重与防泄露切分**：基于“东一局各家起手牌 + 宝牌指示牌”计算 `deal_fingerprint`，**严格仅按 `deal_fingerprint` 归组去重**（绝不使用 `(game_id, deal_fingerprint)` 复合键，避免同局异 ID 漏网）。训练/验证/测试按指纹组整体切分，训练加载器同时排除 `exclude_game_ids` 与 `exclude_fingerprints`，并断言三者指纹集合两两无交集。
- **冻结全局验证/测试清单**：从去重后的全局语料中确定性地冻结一份 `val_manifest`（3,000 局）和一份 `test_manifest`（3,000 局）。后续 Tier 0 / Tier 1 / Tier 2 所有实验均在同一份干净的验证集与测试集上对比，严禁随分片变动。

### Parquet 到 `riichienv` 的回放桥接与决策筛选
- **版本锁定**：在 `pyproject.toml` 中锁定包含关键上游修复的最低 `riichienv` 版本（包括抢杠过牌与振听 #270、多响与杠宝牌 #271、食替与九种九牌 #283、三响步骤输出 #284、以及 `obs.drawn_tile` 跨席位隔离 #265）。
- **纯内存事件流回放桥接（替代 `MjaiReplay` tmpfs）**：经 `riichienv==0.4.12` 实测，`MjaiReplay` 的 `obs.events` 存在截断/清空/重复 `start_kyoku` 的缺陷，而直接使用 `RiichiEnv.apply_event(ev)` + `IncrementalBoardState.apply_event(ev)` 在纯内存中即可达到 17.8 ms/半庄且与在线推理 **100% 逐位一致**，彻底省去 `/dev/shm` 临时文件与跨平台差异。`MjSoulReplay` 仅在牌谱分析器中作为雀魂次级格式保留。
- **统一决策点过滤与歧义 `PASS` 剔除**：核实源码发现，`riichienv` 中 `kyoku.steps(seat=None, skip_single_action=True)` 在 `seat=None` 分支下会**静默忽略** `skip_single_action=True` 参数；且多个物理 136-TID 可能映射到同一编码动作 ID，因此 `len(obs.legal_actions()) > 1` 与 `legal_mask.sum() > 1` 不等价。我们每局仅调用一次 `kyoku.steps(seat=None, rule=GameRule.default_tenhou(), skip_single_action=False)`，并在 Python 侧统一用 `is_decision_step(obs)`（即 `int(build_legal_mask(obs).sum()) > 1`）筛选真实决策点。此外，若某玩家可吃但被另一家的碰/杠/荣和压过（`riichienv-core/src/replay/mod.rs`），牌谱无法证明其主动选择了 `PASS`，因此训练数据须剔除此类**被压制的歧义 `PASS`**，仅保留无人鸣牌、正常进入下一摸的明确 `PASS`。
- **异常熔断机制**：对回放引擎抛出的 `InvalidState` 等同步偏差进行计数并跳过单局；一旦异常比例超过 **1%** 立即熔断终止任务，防止脏数据悄悄污染训练。

### 存储、内存与吞吐策略
- **为何不直接落盘稠密张量**：3,000 万决策步若按 `(215, 34)` float32 保存需约 876 GB，远远超出 Colab 本地磁盘容量。
- **默认路径（在线多进程解码 + 主进程单一紧凑环形缓冲区 + 微块精确续读）**：
  - 每次 Colab 会话开始时，仅将当前要用的 Parquet 分片（约 300 MB–6 GB）从 Google Drive 复制到 Colab 本地 SSD `/content/data/`。
  - 将每个 Parquet 分片切分为互不重叠的固定**微块（Micro-Chunk，如 2,000 局/块）**。PyTorch `IterableDataset` 开启 `num_workers=4~8`、`prefetch_factor=2`，实时将牌局解码为紧凑的 **`float16` 空间特征张量**（`146 × 34 × 2 字节 ≈ 9.9 KB/样本`）。
  - 在**主进程内维护单个环形随机缓冲区（Ring Shuffle Buffer）**打散同局时间相关性（T4 12 GB 内存环境设为 `16,384` 样本 ≈ 180 MB；L4/A100 50 GB+ 内存环境设为 `65,536` 样本 ≈ 750 MB），坚决不在每个 worker 内各自开几个 GB 缓冲区，避免 Colab 内存爆掉（OOM）。每个微块完全解码并排空缓冲区更新完梯度后，才推进 `completed_chunk_id` 并原子保存存档，消除预取/缓冲造成的漏样。
- **起飞前绝对吞吐基准与离线压缩兜底**：
  - 在任何付费 A100 长跑前，必须先跑 60 秒 `benchmark.py`：**同时考核** DataLoader/GPU 匹配比（`>= 0.9`）以及**包含前向、反向、梯度裁剪与优化器更新的绝对吞吐量 `effective_train_samples_per_sec`**（例如 10 小时内跑完 1 亿样本至少需要约 `2,778`–`3,000` 样本/秒，且需留出验证与存档开销），按实测吞吐与实际 CU 消耗反推确定 Tier 1/2 训练规模。
  - 若发现 CPU 解码成为 A100 瓶颈，则通过配置开关切换到**离线 `zstd` 压缩分片缓存**（单样本压缩后约 1.2 KB，3,000 万步约 35 GB）：在便宜的 CPU/T4 运行时中一次性预处理完毕存入 Drive，再拖进 A100 `/content/` 拉满显卡利用率。

---

## 4. 自定义无泄露空间特征编码器（`SpatialFeatureEncoder`）

### 为何不直接照搬 `obs.encode_extended()`
经源码审查，上游 `riichienv-core` 的 `obs.encode_extended()`（215 通道）存在 5 个会严重拖累棋力与训练效率的问题：
1. **相对座位顺序错乱**：`last_tedashis` 与 `riichi_sutehais` 按绝对座位 `0..4` 遍历跳过自己，而非相对座位顺序（自家、下家、对家、上家），导致网络分不清信号来自哪一家。
2. **死通道**：`can_chi_high` 检查的 `consume_tiles` 已被内部排序，导致该通道恒为 `0`。
3. **标量牌 ID 破坏花色对称性**：`pass_ctx`（鸣牌/荣和时唯一描述被切牌的通道）、`last_tedashis` 和 `riichi_sutehais` 把 `tile_type / 33.0` 作为标量广播到整行 34 列，直接破坏万/筒/索的花色置换对称性，且缺失“谁切了这张牌”的相对座位信息。
4. **立直第二步隐身**：`riichienv` 采用两步立直（先选 `RIICHI`，再选立直宣言牌），但 `Observation` 未暴露 `riichi_stage`，第二步时 `riichi_declared` 仍为 `False`，网络缺少显式标志区分普通切牌与立直宣言切牌。
5. **不必要的 CPU 开销**：即使在只需判断吃碰荣的回合，它也会在 Rust 中反复执行 14 张逐一试切的向听数循环，而对手向听相关 16 个通道里有 12 个只是写死的 `0.5` 占位值。

### 我们的设计方案：`(146, 34)` 纯空间对齐特征张量
在回放与在线推理时维护一个与 MJAI 事件实时同步、单步复杂度为 $O(1)$ 的 `IncrementalBoardState`（通过单元测试与 `obs.hand`、`obs.dora_indicators` 做逐帧 100% 一致性校验），按相对座位 `[自家, 下家, 对家, 上家]` 输出完全空间对齐、**不含任何标量牌 ID** 的 `146 × 34` 张量。

**离线回放与在线推理严格一致原则**：经核实 `riichienv-core/src/replay/mod.rs`（L488–505），离线回放在两步立直第二步切牌时，`obs.events` 尚未追加 `reach` 事件。因此 `SpatialFeatureEncoder.encode(...)` 显式接收布尔参数 `is_riichi_discard_stage: bool`（由回放桥接器在 `RIICHI` 动作后传入，在线 `NeuralAgent` 在选出 `RIICHI` 或见到未确认 `reach` 后传入），彻底杜绝 train-serve skew。单元测试必须覆盖：（1）**双路径一致性测试**（同一牌谱分别走离线回放与在线 `observe_event`，断言特征张量与合法掩码逐位相等）；（2）**防泄露不变性测试**（篡改未来牌山与对手暗牌后，当前决策步特征与掩码逐位不变）。

| 特征分组 | 通道数 | 详细内容 |
| :--- | :---: | :--- |
| **自家手牌** | 5 | 4 层二值数量平面（`>=1`, `>=2`, `>=3`, `==4`）+ 1 层赤 5 持有标记 |
| **宝牌与可见余量** | 6 | 4 层宝牌指示牌数量平面 + 1 层实际宝牌位置标记 + 1 层归一化未见剩余牌数 |
| **四家牌河与防守** | 32（4×8） | 每家：4 层弃牌数量平面 + 1 层指数时间衰减弃牌平面 + 1 层手切（`tedashi`）平面 + 1 层赤 5 弃牌平面 + 1 层现物（100% 安全牌）平面 |
| **四家立直与读牌** | 12（4×3） | 每家：立直已宣言广播 + 立直宣言牌独热（1-hot）+ 最近一次手切牌独热 |
| **四家副露与暗杠** | 48（4×12） | 每家：副露牌面数量与赤 5 标记平面、副露组数广播、暗杠（`ankan`）独热平面 |
| **当前决策上下文与合法提示** | 18 | 副露/荣和目标牌独热（1）+ 切牌者相对座位广播（3：下/对/上）+ 目标牌是否赤 5/宝牌（2）+ `is_riichi_discard_stage` 立直第二步广播（1）+ 自家振听广播（1）+ 自家当前手牌向听数归一化广播（1，仅调用一次超快 Rust `calculate_shanten`）+ 合法普通切牌掩码 `[34]`（1）+ 合法赤 5 切牌掩码 `[34]`（1）+ 合法暗/加杠掩码 `[34]`（1）+ 6 个动作可用性标量广播（可立直、可吃、可碰、可大明杠、可和/九种、可过） |
| **全局对局状态广播** | 25 | 场风独热（4）+ 自风独热（4）+ 庄家相对座位独热（4）+ 局数进度（1）+ 本场棒（1）+ 供托立直棒（1）+ 牌山剩余比例（1）+ 四家相对点数归一化（4）+ 与一位/四位分差归一化（4）+ 是否西入加时（1） |
| **合计** | **146** | **形状 `(146, 34)`，`float16` 约 9.9 KB/样本（比原版 `(215, 34)` float32 小约 3 倍）** |

---

## 5. 动作空间编解码器（`ActionCodec`：84 维 + 真实摸切保持）

与 `riichienv` 的两步立直机制严格对齐，构建统一的 **84 维离散动作空间**：

| 动作 ID 范围 | 数量 | 含义说明 |
| :--- | :---: | :--- |
| `0..33` | 34 | 切出非赤宝牌（索引 `tile // 4`） |
| `34..36` | 3 | 切出赤 5（`5mr` tid=16、`5pr` tid=52、`5sr` tid=88） |
| `37` | 1 | `RIICHI`（第一步：声明立直，`tile=None`；第二步从 `0..36` 中仅开放听牌保持切牌，同时输入特征 `is_riichi_discard_stage=1`） |
| `38..40` | 3 | 不含赤 5 的吃（低吃 / 嵌吃 / 高吃；严格通过目标牌 `tile` 相对 `consume_tiles` 数值计算，不依赖列表顺序） |
| `41..43` | 3 | 消耗赤 5 的吃（低吃 / 嵌吃 / 高吃） |
| `44` | 1 | 不含赤 5 的碰 |
| `45` | 1 | 消耗赤 5 的碰 |
| `46` | 1 | 大明杠（`DAIMINKAN`） |
| `47..80` | 34 | 暗杠（`ANKAN`）或加杠（`KAKAN`），索引 `47 + (tile // 4)`（同一巡目下同牌种暗杠与加杠互斥，无歧义） |
| `81` | 1 | 和牌（`TSUMO` 自摸 或 `RON` 荣和） |
| `82` | 1 | 九种九牌（`KYUSHU_KYUHAI`） |
| `83` | 1 | 跳过/过（`PASS`） |

### 确定性反向解码与 `tsumogiri` 保真
在 `riichienv` 中，`obs.legal_actions()` 会为手牌中同种牌的不同物理编号（136-TID）生成多个 `Action` 对象，因此 84 维编解码属于“多对一”。最关键的是，引擎通过判断 `act.tile == self.drawn_tile` 来判定这步是不是摸切。因此反向解码 `decode_action(action_id, obs)` 必须遵循严格规则：
- 对普通切牌（`0..33`）：若匹配该 `action_id` 的合法动作中包含 `obs.drawn_tile`，**一律优先选用 `obs.drawn_tile`**，保证 AI 真实执行摸切，避免向对手泄露虚假的“空切/手切”情报。
- 对等价的非赤吃/碰组合：确定性选择字典序最小的 `consume_tiles`，保证行为完全可复现。

---

## 6. 神经网络架构（`RiichiResNet`）

```mermaid
flowchart TD
    In["输入张量 (146, 34)"] --> Stem["Stem: Conv1d(146->D, k=1) + GroupNorm(8) + SiLU"]
    Stem --> Split["按花色物理切分 (尊重边界条件)"]
    Split --> M["万子 [0:9] (共享 Conv1d k=3)"]
    Split --> P["筒子 [9:18] (共享 Conv1d k=3)"]
    Split --> S["索子 [18:27] (共享 Conv1d k=3)"]
    Split --> Z["字牌 [27:34] (独立 Conv1d k=1)"]
    M --> Cat["拼接回 (B, D, 34) + GroupNorm + SiLU + 第二层"]
    P --> Cat
    S --> Cat
    Z --> Cat
    Cat --> SE["SE 全局通道注意力 + 残差相加 (重复 N 个块)"]
    SE --> Trans["Pre-LN Transformer Encoder (M 层, 34 牌位自注意力)"]
    Trans --> Policy["Policy Head (空间对齐 68 维 + 全局池化 16 维 -> 84 维合法掩码 Logits)"]
    Trans --> Value["Value Head (全局池化 -> 4 类终局顺位 Logits)"]
```

### 核心设计理由（为什么这样搭）
- **花色感知与权重共享（物理里的边界条件与对称性）**：如果直接对长度为 34 的序列做普通一维卷积，卷积核会在边界处把“9 万”和“1 筒”错误地卷在一起（它们根本不能组成顺子）。把万、筒、索拆开分别卷积并**共享同一组权重**，既严格守住了花色边界条件，又天然利用了“万筒索规则完全对称”的先验，参数更省、样本效率更高；而字牌没有顺子概念，只用 `k=1` 卷积处理自身。
- **全部使用 `GroupNorm` / `LayerNorm`，禁用 `BatchNorm`**：`BatchNorm` 依赖批统计量均值与方差，在流式数据和未来第二阶段 PPO 强化学习微调中极易因分布偏移而震荡崩溃。改用 `GroupNorm` + Pre-LN `LayerNorm` 后，小批次训练更稳，也能无缝衔接到 RL 微调。
- **顶层轻量 Transformer 自注意力**：虽然只是一张 `34 × 34` 的极小注意力矩阵（计算代价几乎可忽略），但它能直接建立跨花色的远距离联系（例如做混一色、对家弃牌防守关联），弥补局部 `k=3` 卷积视野有限的短板。
- **双头结构**：
  - **策略头（Policy Head）**：空间分支直接把 `[B, D, 34]` 映射为 `[B, 2, 34]`，一一对应普通切牌（`0..33`）与暗/加杠（`47..80`），保留完整的空间对齐归纳偏置；全局池化（平均 + 最大）分支输出赤 5 切牌（`34..36`）、立直（`37`）、副露（`38..46`）与和/九种/过（`81..83`）共 16 维。拼接后在 `float32` 精度下把非法动作置为 `-1e9`。
  - **价值头（Value Head）**：基于全局池化特征预测玩家在本场半庄的**终局顺位概率分布**（`[一位, 二位, 三位, 四位]`），可按任意规则顺位点（默认天凤七段 `[+90, +45, 0, -135]`）换算成当前局面的预期顺位分。

### 模型规模档位

| 档位 | 通道数 `D` | 残差块 `N` | 注意力层 `M` | 参数量估算 | 用途 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `small` | 128 | 8 | 1 | ~2M | T4 冒烟测试与快速验证 |
| `base` | 256 | 16 | 2 | ~11M | **主力实战模型（L4 / A100）** |
| `large` | 384 | 24 | 2 | ~28M | 进阶冲高扩展档 |

### 终局顺位真值提取（绕开上游缺陷）
经核实，`MjaiReplay` 不会填充 `kyoku.game_end_scores`，且最终局流局时不会自动把桌上未领走的供托立直棒算给一位。因此我们独立编写并单测 `compute_hanchan_final_ranks(events)`，直接解析原始 MJAI 事件流：校验完整的 `start_game..end_game`，追踪最终局 `start_kyoku.scores`、`reach_accepted`、`hora`/`ryukyoku` 的 `deltas`，按天凤规则将终局未归属的供托棒全部划归一位，同分时按起家座位顺位 `0 > 1 > 2 > 3` 决出精确名次。

---

## 7. 训练工程、Colab 算力预算与断点续训

- **联合损失函数**：
  $$L = \text{MaskedCrossEntropy}(\text{policy\_logits},\ y_{\text{action}}) + 0.25 \cdot \text{CrossEntropy}(\text{value\_logits},\ y_{\text{rank}})$$
- **优化器与混合精度**：`AdamW(lr=1e-3, weight_decay=1e-4)`，前 5% 步数线性预热（Warmup），随后余弦退火（Cosine Decay）至 `1e-5`，梯度裁剪 `max_norm=1.0`。L4 / A100 上启用 `bfloat16` 自动混合精度，T4 上启用 `float16` + `GradScaler`。

### 阶梯式训练计划与算力预算（按 Google AI Pro 每月约 200 CU 规划）

| 阶段 | 数据规模 | 模型档位 | Batch Size / 硬件 | 预计耗时与消耗 | 目标 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Tier 0（冒烟测试）** | 100 局 | `small` | 256 / T4 | 5–10 分钟（<1 CU） | 验证端到端流水线无报错、损失正常下降、极小样本可过拟合 |
| **Tier 1（基线与调参）** | 1 分片（约 8 万半庄，约 2,400 万步） | `base` | 1024 / L4 或 A100 | 约 2–3 小时（约 15–30 CU） | 得到首个强实战版本，完成学习率/特征对比调优并跑通牌谱分析 |
| **Tier 2（主力正式模型）** | 4–6 分片（约 35–50 万半庄，约 1–1.5 亿步） | `base` | 1024–2048 / A100 BF16 | 约 6–10 小时（约 75–120 CU） | 月度 200 CU 额度内从容完成，留足评测与二次迭代余量 |

### 原子存档与微块精确一次恢复（`--resume auto`）
- 每完成一个互不重叠的微块（或触发安全间隔）且**主进程环形缓冲区完全排空、完成对应梯度更新后**，向 Google Drive 原子写入 `latest.pt`（先写 `.tmp`、`flush` + `fsync` 再用 `os.replace` 覆盖，防止 Colab 突然断连写坏存档）；每当全局验证集策略交叉熵刷新最优记录时，同步保存 `best.pt`（单文件约 150 MB）。
- 存档内容包含：模型权重、优化器状态、学习率调度器状态、`global_step`、`best_val_loss`、随机数状态（RNG），以及精确的 `(shard_idx, completed_chunk_id)` 微块游标。
- 因为仅在微块完全消费并排空缓冲区后推进游标，恢复训练时直接从下一微块开始，既无需把几百 MB 缓冲区序列化到 Drive，又能严格做到**零漏样、零重复**。

### 训练监控（TensorBoard）
日志实时写入 Google Drive，监控：总损失、策略交叉熵、价值交叉熵与 Brier 分数、整体 Top-1 / Top-3 准确率，以及 **6 大动作类别独立准确率**（切牌 / 吃 / 碰 / 杠 / 立直 / 过），避免“只靠高频切牌刷高总准确率、鸣牌和立直全错”的盲区。

---

## 8. 实战评测、MJAI 协议与逐打牌谱分析

### 第一层评测：全局离线测试集
在冻结的 3,000 局 `test_manifest` 上计算 `best.pt` 的整体与 6 类动作 Top-1 / Top-3 准确率、策略交叉熵，以及价值头的 Brier 分数与顺位预测校准度。

### 第二层评测：同牌山轮换对战竞技场（降低运气息差）
纯随机开 200–400 局半庄的 95% 置信区间高达 ±0.11~0.16 顺位，很难可靠区分棋力相近的模型版本。我们借鉴物理实验里的**控制变量法**，采用 **同牌山四座位轮换（Duplicate-Wall Seat Rotation）**：
- 使用 100 个固定随机种子，每个种子让同一副牌山轮换 4 个座位各打一次，合计 **400 局半庄**。
- 采用 **1v3 对阵**（1 个待测 AI 对战 3 个基线对手），推理默认使用贪心 `argmax`（支持配置温度系数用于调试）。
- 内置基线：`RandomAgent`（随机合法动作）与 `ShantenHeuristicAgent`（基于 `calculate_shanten` 与最大进张牌效规则）。
- 统计指标：平均顺位、一位/二位/三位/四位率、和牌率、放铳率、副露率、立直率。
- **验收与选优分工**：训练过程中用全局验证集 Policy CE 筛选 `best.pt`；最终实战上线验收以 400 局同牌山轮换竞技场平均顺位为准。

### 双向本地 MJAI v1 协议集成（第一阶段范围）
1. **独立本地 MJAI v1 Bot 适配器**：将 `NeuralAgent` 封装为标准 `stdin/stdout` JSON 行交互程序，使用**自定义 MJAI 序列化器**（显式补全 `dahai` 的 `tsumogiri` 字段；普通荣和 `target` 指向出牌者，**抢杠荣和 `target` 指向开杠者**，绕开 `riichienv` 自带 `Action.to_mjai()` 字段不全的问题）。安全忽略未知事件与未知字段，并支持按需回显可选 `request_id`。（**范围说明**：第一阶段仅交付并验证本地标准 MJAI v1 `stdin/stdout` 协议，不宣称已直连 RiichiLab 的 WebSocket / `action_ack` 线上协议。）
2. **外部 MJAI Bot 对手封装器**：允许在竞技场中接入外部 MJAI 子进程（例如用户后续若在确认许可后自行在 Colab 中下载 Mortal 权重，即可将其作为高强度标杆对手一起跑对比评测）。

### 逐打牌谱分析器
- **输入格式**：
  - **主力格式（优先打磨）**：标准 MJAI `.jsonl` 牌谱（与天凤语料及 RiichiLab 4P 排位规则完全一致，支持完整逐打分析 + 直接调用 `riichienv.visualizer.GameViewer` 在 Colab 中交互式 3D 回放）。
  - **次级扩展格式**：支持 `riichienv` 原生 `MjSoulReplay` 接口接受的 gzip JSON 或已解码 `Record*` 字典，并允许切换 `GameRule.default_tenhou()` / `default_mjsoul()` 规则预设（注：`GameViewer` 原生仅渲染 MJAI；雀魂原始格式转 MJAI 导出视后续需求迭代）。
- **两步立直独立打分**：分析时分别呈现第一步“是否宣言立直（vs 默听/续打）”与第二步“立直宣言牌选择”的概率分布，更贴近人类复盘习惯。
- **客观偏好偏离分级（而非直接定性为“恶手”）**：监督学习（行为克隆）输出的动作概率反映的是**高段位样本中该选择有多常见**，并不直接等于损失了多少期望顺位分。因此对每一步真实决策计算 `ratio = P_model(实际选择) / P_model(最佳选择)`，展示 Top-K 选项与概率比，并使用客观标签：
  - `与模型一致`（Top-1 推荐）
  - `合理备选`（`ratio >= 0.2`）
  - `明显偏离`（`0.05 <= ratio < 0.2`）
  - `高度偏离模型偏好，建议复查`（`ratio < 0.05`）
- **走势图与导出**：绘制 Value Head 计算的全场预期顺位分曲线（默认权重 `[+90, +45, 0, -135]`，可在配置中按雀魂等房间规则自定义），并导出可读性强的 Markdown 与结构化 JSON 报告。

---

## 9. 仓库目录结构与 GitHub / Colab 协同流

```text
NonokaBot/                                     # 本地目录为 d:\Projects\MahjongBot
├── LICENSE                                    # MIT + NO CLAUDE License (MITNC-1.0)
├── pyproject.toml
├── .gitignore
├── README.md                                  # 双语说明文档
├── configs/
│   ├── model_small.yaml                       # T4 冒烟配置
│   ├── model_base.yaml                        # 主力模型配置
│   └── train_tier1.yaml                       # 分阶段训练配置
├── docs/
│   └── superpowers/specs/
│       └── 2026-12-23-mahjong-ai-design.md    # 本文档
├── src/nonoka_bot/
│   ├── env/
│   │   ├── board_state.py                     # O(1) 增量牌桌状态追踪
│   │   ├── encoder.py                         # (146, 34) 空间特征编码器
│   │   └── action_codec.py                    # 84 维动作编解码与摸切保真
│   ├── data/
│   │   ├── dedup.py                           # 去重与全局冻结划分清单
│   │   ├── rank_target.py                     # 终局点数与顺位真值计算
│   │   ├── replay_bridge.py                   # Parquet -> tmpfs -> riichienv 桥接
│   │   └── dataset.py                         # IterableDataset + 单主进程环形缓冲区
│   ├── models/
│   │   └── riichi_resnet.py                   # SuitAwareResBlock + Transformer + 双头
│   ├── training/
│   │   ├── loss.py                            # 掩码策略损失 + 顺位价值损失
│   │   ├── checkpoint.py                      # 原子存档与游标断点续训
│   │   └── trainer.py                         # 训练主循环、AMP 与 TensorBoard
│   ├── agents/
│   │   ├── baselines.py                       # Random 与 ShantenHeuristic 基线
│   │   ├── neural_agent.py                    # PyTorch 推理封装
│   │   └── mjai_adapter.py                    # 双向 MJAI v1 适配器与自定义序列化
│   ├── eval/
│   │   ├── arena.py                           # 同牌山四座位轮换竞技场
│   │   └── analyzer.py                        # 逐打牌谱分析器与报告生成
│   ├── benchmark.py                           # 60 秒 I/O 与 GPU 吞吐基准探针
│   └── cli.py                                 # 统一命令行入口
├── notebooks/
│   ├── 01_colab_quickstart_train.ipynb        # 挂云盘、拉代码、拷分片、训练续训
│   └── 02_colab_eval_and_review.ipynb         # 竞技场评测、牌谱分析与 3D 回放
└── tests/                                     # 特征对齐、编解码、顺位与去重单测
```

### `.gitignore` 规则
必须忽略：`GEMINI.md`、`.agents_progress.md`、`data/`、`checkpoints/`、`*.pt`、`*.pth`、`runs/` 以及任何本地凭据或令牌文件，保证仓库轻量且无隐私泄露。

### 少折腾本地的开发流
本地主要负责写代码、审阅和跑轻量级逻辑单测，然后 `git push` 到 GitHub；所有数据下载、GPU 训练、基准探针、大样本竞技场评测和 3D 牌谱回放全部在 Colab 笔记本里完成（必要时还可在 Colab 终端直接敲 `agy` 唤醒内置的 Antigravity CLI 协助线上排错）。

---

## 10. 本次替你做出的关键工程决策汇总（请核对）

以下细节是我基于调研与独立架构审查为你敲定的推荐方案，如有任何想调整的地方直接告诉我：
1. **自定义 `(146, 34)` 空间特征编码器**，取代存在座位错乱、死通道与对称性破坏问题的上游 `obs.encode_extended()`。
2. **剔除 `source == "dataset"`** 以彻底清除已核实的 48,196 局跨源重复对局，并冻结全局 3,000 + 3,000 局验证/测试清单。
3. **84 维两步立直动作编码**，并在反向解码时强制优先选择 `obs.drawn_tile`，防止泄露假手切信息。
4. **全程使用 `GroupNorm` / `LayerNorm` 禁用 `BatchNorm`**，兼顾流式训练稳定性和第二阶段 PPO 强化学习无缝迁移。
5. **主进程单一 `float16` 环形缓冲区 + `benchmark.py` 吞吐校验**，防止多 worker 爆内存并保留离线 `zstd` 压缩兜底路径。
6. **100 种子 × 4 座位轮换（400 局 1v3）竞技场** + **直接从原始 MJAI 事件计算终局顺位与供托**，消除评测高方差与上游终局分数缺失缺陷。

---

# English

# NonokaBot Design Specification (Phase 1: Supervised Learning + Practical Arena + Move-by-Move Replay Analyzer)

- **Date**: 2026-12-23
- **Status**: Approved
- **GitHub Repository**: `https://github.com/sricottlyu/NonokaBot`
- **License**: `MIT + NO CLAUDE License (MITNC-1.0)` (SPDX: `LicenseRef-MITNC-1.0`)
- **Local Workspace Path**: `d:\Projects\MahjongBot`
- **Python Package Name**: `nonoka_bot`

---

## 1. Intent, Goals, Non-Goals, and Anti-Goals

### Intent
Build a practical, high-performing 4-player Riichi Mahjong AI trained on Google Colab (Google AI Pro plan: ~200 Colab Compute Units/month, L4/A100 GPUs, TB-scale Google Drive) and managed through GitHub. The mature, Rust-based `riichienv` library acts as the high-speed rules engine and match simulator, while the feature encoder, neural network, training pipeline, evaluation arena, and replay analyzer are built cleanly from scratch in PyTorch.

### Primary Goals
1. **Practical Playing Strength**: Under standard 4-player Hanchan rules (Tenhou Houou preset), decisively outperform random and tile-efficiency heuristic baselines and build a foundation for strong high-rank play.
2. **Move-by-Move Replay Analyzer**: Ingest real game replays and produce Top-K AI recommendations, match rate, objective divergence-from-model flags for human review, and an expected rank-score curve across the game.
3. **Pedagogical Clarity & Maintainability**: Provide modular, low-coupling PyTorch code with Simplified Chinese comments so the user can learn data engineering, neural network architecture, and training optimization end-to-end while minimizing local environment setup.

### Tenhou Log Terms Boundary
- Tenhou restricts redistribution of raw game logs and applications unrelated to play on Tenhou. This repository **never commits or redistributes raw Tenhou logs**.
- Phase 1 defaults to personal learning and research experiments; before publicly releasing trained weights or operating public review/leaderboard services, confirm Tenhou and target-platform terms and obtain any required authorization.

### Phased Roadmap
- **Phase 1 (Scope of this document)**: Supervised Learning (behavior cloning policy head + final-rank value head), variance-reduced Arena evaluation, bidirectional MJAI v1 protocol integration, move-by-move Replay Analyzer, and turnkey Colab notebooks.
- **Phase 2 (Future Extension, Prepared in Phase 1)**: Self-play reinforcement learning fine-tuning (PPO / Actor-Critic) initialized from Phase 1 Policy and Value weights inside `RiichiEnv`.

### Non-Goals
- No 3-player Mahjong (sanma) in Phase 1.
- No live game client automation, botting, or screen-scraping tools.
- No hand-written Mahjong rules, scoring, or furiten engine from scratch.

### Anti-Goals
- **Zero Data Leakage**: Never expose hidden opponent hands, undrawn wall tiles, or future state; eliminate cross-source duplicate games; split strictly by complete game rather than by turn.
- **No Wasted Compute Units**: Avoid random small-file I/O on Google Drive FUSE mounts and avoid leaving cloud GPUs idle behind slow Python parsing.
- **Zero Illegal Actions**: Apply strict legal-action masking during both training loss computation and inference, and preserve authentic `tsumogiri` (draw-discard) semantics.

---

## 2. Approaches Considered & Selected Approach

| Approach | Summary | Pros | Trade-offs | Decision |
| :--- | :--- | :--- | :--- | :--- |
| **Approach A** | Pre-built Rust engine `riichienv` + from-scratch PyTorch `RiichiResNet`, encoder, training, arena, and analyzer | Balances practical playing ceiling with full transparency; installs via `pip` with zero Rust build burden on Colab; ideal for learning DL engineering | Requires carefully authoring a leak-free encoder, fast streaming data pipeline, and action codec | **Selected** |
| **Approach B** | Fork and fine-tune `Mortal` (`libriichi`) | Fastest path to top ceiling with bundled analysis tooling | Tightly coupled performance-first Rust/Python codebase feels like a black box for learning, and maintaining Rust builds on Colab adds friction | Rejected |
| **Approach C** | Pure Python prototype from scratch | Simplest textbook-style code | Severe CPU bottleneck when parsing millions of games wastes Colab GPU units and blocks large-scale evaluation or future RL | Rejected |

### End-to-End System Workflow

```mermaid
flowchart LR
    HF["Hugging Face Dataset (2.12M+ Houou Games)"] -->|"Download and Deduplicate"| GD["Google Drive Storage (Shards and Checkpoints)"]
    Local["Local Workspace and Antigravity (Code and Unit Tests)"] -->|"git push"| GH["GitHub Repository (Code and Configs)"]
    GH -->|"git pull"| Colab["Google Colab GPU (T4 Debug L4/A100 Train)"]
    GD -->|"Copy Active Shards to /content/data/"| Colab
    Colab -->|"Atomic Save latest.pt and best.pt"| GD
    GD -->|"Export Best Weights"| Eval["Arena Evaluation and Replay Analyzer (Duplicate-Wall Matches)"]
```

---

## 3. Rules & Leak-Free Data Pipeline

### Canonical Training Rules
Standardized on `RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())` (Tenhou Houou rules):
- 4-player Hanchan (East-South), 25,000 start / 30,000 return, 3 red fives (`5mr`, `5pr`, `5sr`).
- Open tanyao (kuitan), West round sudden death when no player reaches 30,000 after South 4, tobi (bust), double ron allowed (no head bump), and nagashi mangan.
- All 5 abortive draws: nine terminals (`kyuushu kyuuhai`), four identical winds (`suufon renda`), four riichi (`suucha riichi`), four kans (`suukaikan`), and triple ron (`sanchaho`).
- **Comparison with Mahjong Soul & RiichiLab Alignment**: Mahjong Soul does not abort on triple ron and differs on several yakuman/chankan flags. Verified documentation confirms that **RiichiLab (`riichi.dev`) 4-player ranked matches also run on `RiichiEnv` (`4p-red-half`, Tenhou rules + MJAI protocol)**. Therefore Phase 1 training, standard evaluation, and primary replay review prioritize Tenhou rules and MJAI format, while keeping `GameRule.default_mjsoul()` and `MjSoulReplay` as secondary support.

### Dataset & Strict Deduplication
- **Source**: Hugging Face `hhim8826/tenhou-houou-mjai` (24 Parquet shards spanning 2015–2026, ~6.29 GB total, 2.12M+ 4-player Tenhou Houou games).
- **Primary Filter**: Keep only `kyoku_first == 0` (Hanchan) and `aka_flag == True` (red fives enabled).
- **Cross-Source Duplicate Removal & Fingerprint-Grouped Splits (Verified Fix)**: Per the dataset card, **48,196 identical games** appear twice under *different* BLAKE2b `game_id` hashes across `source == "nanfeng"` and `source == "dataset"` due to differing serialization of open-kan dora timing and kakan red-5 `consumed` order. We **exclude `source == "dataset"` completely**, keeping only `source in {"nanfeng", "tenhou_to_mjai", "tenhou_new"}` (covering 2015-01-01 through 2026-09-10 continuously with >2.04M games).
- **Fingerprint-Grouped Deduplication**: Compute `deal_fingerprint` from round-1 starting hands plus dora indicator, and **deduplicate/group strictly by `deal_fingerprint` alone** (NEVER a composite `(game_id, deal_fingerprint)` key, which would let differing-hash duplicates leak). Split train/val/test by fingerprint group, exclude BOTH `exclude_game_ids` AND `exclude_fingerprints` in training loaders, and assert pairwise disjoint fingerprint sets across train/val/test.
- **Frozen Global Split Manifest**: Deterministically freeze a global `val_manifest` (3,000 games) and `test_manifest` (3,000 games) from the deduplicated pool. All Tier 0, Tier 1, and Tier 2 runs evaluate on this exact same leak-free split for apples-to-apples comparison.

### Parquet -> `riichienv` Replay Bridge & Decision Filtering
- **Version Pinning**: Pin a minimum `riichienv` version that includes critical upstream replay fixes (#270 chankan pass/furiten, #271 multi-ron/kan dora, #283 kuikae/kyuushu, #284 triple-ron steps, and #265 `obs.drawn_tile` isolation).
- **Pure In-Memory Event-Stream Replay Bridge (Replacing `MjaiReplay` tmpfs)**: Live probes on `riichienv==0.4.12` showed that `MjaiReplay`'s `obs.events` is truncated/empty/corrupted, whereas `RiichiEnv.apply_event(ev)` + `IncrementalBoardState.apply_event(ev)` runs purely in memory at ~17.8 ms/Hanchan with **100% bit-exact parity** against live play and online `observe_event`. This removes `/dev/shm` temp files completely. `MjSoulReplay` stays solely as the secondary Majsoul format in the Replay Analyzer.
- **Unified Decision Filtering & Censored `PASS` Exclusion**: Source inspection confirmed that `kyoku.steps(seat=None, skip_single_action=True)` silently ignores `skip_single_action=True` when `seat=None`, and multiple physical 136-TIDs can map to one encoded action ID so `len(obs.legal_actions()) > 1` is NOT equivalent to `legal_mask.sum() > 1`. We iterate once with `kyoku.steps(seat=None, rule=GameRule.default_tenhou(), skip_single_action=False)` and apply a single shared Python filter `is_decision_step(obs)` (`int(build_legal_mask(obs).sum()) > 1`). Additionally, when a player's `chi` opportunity is overridden by another player's `pon`/`daiminkan`/`hora` (`riichienv-core/src/replay/mod.rs`), the log cannot prove the overridden player chose `PASS`; such **censored `PASS` labels are excluded**, keeping only unambiguous `PASS` decisions where no claim interrupted play.
- **Desync Circuit Breaker**: Log and skip occasional `InvalidState` replay desyncs, but hard-abort the job if the error rate exceeds **1%**.

### Storage, Memory & Throughput Strategy
- **Why Not Materialize Dense Float32 Tensors**: 30M steps stored as `(215, 34)` float32 tensors would consume ~876 GB, exceeding Colab local SSD limits.
- **Default Path (Online Multi-Process Decoding + Single Main-Process Ring Shuffle Buffer + Micro-Chunk Exact-Once Resume)**:
  - Copy only active Parquet shards (~300 MB–6 GB) from Google Drive to Colab local SSD (`/content/data/`) at session startup.
  - Partition each Parquet shard into fixed, non-overlapping **Micro-Chunks** (e.g., 2,000 games/chunk). A PyTorch `IterableDataset` (`num_workers=4~8`, `prefetch_factor=2`) decodes games on the fly into compact **`float16` spatial tensors** (`146 × 34 × 2 bytes ≈ 9.9 KB/sample`).
  - A **single main-process Ring Shuffle Buffer** breaks within-game temporal correlation (T4 12 GB RAM: `16,384` samples ≈ 180 MB; L4/A100 50 GB+ RAM: `65,536` samples ≈ 750 MB), strictly avoiding per-worker multi-GB RAM OOM crashes. `completed_chunk_id` advances and checkpoints only after a chunk is fully drained through the buffer and gradient updates finish, guaranteeing zero dropped or duplicated samples on resume.
- **Pre-Flight Absolute Throughput Benchmark & Offline Fallback**:
  - Run a 60-second `benchmark.py` probe before any paid A100 job checking BOTH DataLoader/GPU ratio (`>= 0.9`) AND **end-to-end training throughput `effective_train_samples_per_sec`** (forward + backward + grad clip + optimizer step; e.g., 100M samples in 10h requires `>= 2,778`–`3,000 samples/sec` before validation/checkpoint overhead). Size Tier 1/2 horizons from measured throughput and actual CU burn.
  - If CPU decoding bottlenecks A100, toggle via config to an offline `zstd`-compressed shard cache (~1.2 KB/sample, ~35 GB for 30M steps), preprocessed once on a cheap CPU/T4 runtime and loaded locally onto `/content/` to saturate A100 utilization.

---

## 4. Custom Spatial Feature Encoder (`SpatialFeatureEncoder`)

### Why We Do NOT Use `obs.encode_extended()` Verbatim
Direct inspection of `riichienv-core` revealed 5 verified issues in `obs.encode_extended()` (215 channels):
1. **Corrupted Relative Seat Order**: `last_tedashis` and `riichi_sutehais` loop over absolute seat IDs `0..4` skipping self instead of relative order `[self, shimo, toimen, kami]`.
2. **Dead Channel**: `can_chi_high` checks `t0 < t1` on `consume_tiles` that `Action::new` always sorts, leaving the channel permanently `0`.
3. **Symmetry-Breaking Scalar Tile IDs**: `pass_ctx` (the sole offered-tile channel during call/ron turns), `last_tedashis`, and `riichi_sutehais` broadcast scalar `tile_type / 33.0` across all 34 columns, breaking suit-permutation symmetry and omitting who discarded the offered tile.
4. **Missing 2-Step Riichi Signal**: `riichienv` uses 2-step Riichi (`RIICHI` then a tenpai-only `Discard`), yet `Observation` hides `riichi_stage` and keeps `riichi_declared=False` during Step 2, leaving no explicit flag distinguishing normal discards from riichi declaration discards.
5. **Heavy CPU Overhead**: Runs a 14-discard shanten loop on every step including passive call/pass windows, while 12 of 16 opponent shanten channels are hardcoded `0.5` placeholders.

### Our Design: Purely Spatial `(146, 34)` Tensor
Maintain an $O(1)$ per-event `IncrementalBoardState` synchronized with MJAI events (unit-tested for frame-by-frame agreement against `obs.hand` and `obs.dora_indicators`), emitting a relative-seat-ordered `[self, shimo, toimen, kami]`, **zero-scalar-tile-ID** tensor of shape `(146, 34)`.

**Offline Replay vs Online Inference Parity**: Direct inspection of `riichienv-core/src/replay/mod.rs` (L488–505) confirmed that during replay Step-2 Riichi discard, `obs.events` has not yet appended `reach`. Therefore `SpatialFeatureEncoder.encode(...)` takes an explicit `is_riichi_discard_stage: bool` parameter (passed by the replay bridge after a `RIICHI` step and by `NeuralAgent` after choosing `RIICHI` or observing an unaccepted `reach`), eliminating train-serve skew. Unit tests must verify both (1) **Dual-Path Parity** (bit-exact equality of features and legal mask across offline replay vs online `observe_event`) and (2) **Anti-Leakage Invariance** (mutating future wall events and concealed opponent hands leaves current features and mask bit-exact unchanged).

| Feature Group | Channels | Contents |
| :--- | :---: | :--- |
| **Own Hand** | 5 | 4 binary count planes (`>=1`, `>=2`, `>=3`, `==4`) + 1 red-five held plane |
| **Dora & Remaining Tiles** | 6 | 4 binary dora-indicator count planes + 1 actual-dora plane + 1 normalized remaining visible tile count plane |
| **4-Player Rivers & Defense** | 32 (4x8) | Per relative seat: 4 discard count planes + 1 exponential time-decay plane + 1 tedashi plane + 1 red-five discarded plane + 1 genbutsu (100% safe tile) plane |
| **4-Player Riichi & Read Signals** | 12 (4x3) | Per relative seat: riichi declared broadcast + riichi declaration tile 1-hot + last tedashi tile 1-hot |
| **4-Player Melds & Ankans** | 48 (4x12) | Per relative seat: open meld tile counts & red-five flags, meld count broadcast, and closed-kan (`ankan`) 1-hot plane |
| **Decision Context & Legal Hints** | 18 | Offered tile 1-hot (1) + discarder relative seat broadcast (3: shimo/toimen/kami) + is_aka/is_dora flags (2) + `is_riichi_discard_stage` broadcast (1) + own furiten broadcast (1) + own normalized shanten via single fast Rust `calculate_shanten` call (1) + legal normal discards `[34]` (1) + legal red-5 discards `[34]` (1) + legal ankan/kakan `[34]` (1) + 6 action-availability broadcast flags (`can_riichi`, `can_chi`, `can_pon`, `can_daiminkan`, `can_agari/kyushu`, `can_pass`) |
| **Global Game State Broadcast** | 25 | Round wind 1-hot (4) + seat wind 1-hot (4) + dealer relative seat 1-hot (4) + kyoku progress (1) + honba (1) + kyoutaku riichi sticks (1) + remaining wall ratio (1) + 4 normalized relative-seat scores (4) + 4 score deltas vs 1st/4th (4) + West round flag (1) |
| **Total** | **146** | **Shape `(146, 34)`, ~9.9 KB/sample in `float16` (~3x smaller than `(215, 34)` `float32`)** |

---

## 5. Action Space Codec (`ActionCodec`: 84-dim + `tsumogiri` Fidelity)

Aligned with `riichienv`'s verified 2-step `RIICHI` flow, defining a unified **84-dim discrete action space**:

| Action ID Range | Count | Description |
| :--- | :---: | :--- |
| `0..33` | 34 | Discard non-red tile (`tile // 4`) |
| `34..36` | 3 | Discard red 5 (`5mr` tid=16, `5pr` tid=52, `5sr` tid=88) |
| `37` | 1 | `RIICHI` (Step 1: declares riichi with `tile=None`; Step 2 uses `0..36` masked to tenpai-preserving discards, with `is_riichi_discard_stage=1` in input features) |
| `38..40` | 3 | `CHI` without red 5 (low / mid / high — computed strictly from `tile` relative to `consume_tiles`, never assuming list order) |
| `41..43` | 3 | `CHI` consuming a red 5 (low / mid / high) |
| `44` | 1 | `PON` without red 5 |
| `45` | 1 | `PON` consuming a red 5 |
| `46` | 1 | `DAIMINKAN` |
| `47..80` | 34 | `ANKAN` or `KAKAN` indexed by `47 + (tile // 4)` (mutually exclusive per tile type on any turn) |
| `81` | 1 | `AGARI` (`TSUMO` or `RON`) |
| `82` | 1 | `KYUSHU_KYUHAI` |
| `83` | 1 | `PASS` |

### Deterministic Reverse Decoding & `tsumogiri` Preservation
Because `obs.legal_actions()` returns separate `Action` objects for each physical 136-TID copy, the 84-dim mapping is many-to-one. Crucially, `RiichiEnv.step()` checks `act.tile == self.drawn_tile` to record `tsumogiri`. Therefore `decode_action(action_id, obs)` enforces deterministic selection:
- For normal discards (`0..33`), whenever `obs.drawn_tile` is among the legal actions matching `action_id`, **always prefer `act.tile == obs.drawn_tile`** so the agent performs real `tsumogiri` instead of leaking false `tedashi` tells to opponents.
- For equivalent non-red `CHI`/`PON` TID tuples, deterministically pick the lexicographically smallest `consume_tiles`.

---

## 6. Neural Network Architecture (`RiichiResNet`)

```mermaid
flowchart TD
    In["Input Tensor (146, 34)"] --> Stem["Stem: Conv1d(146->D, k=1) + GroupNorm(8) + SiLU"]
    Stem --> Split["Split by Suit (Respecting Boundary Conditions)"]
    Split --> M["Manzu [0:9] (Shared Conv1d k=3)"]
    Split --> P["Pinzu [9:18] (Shared Conv1d k=3)"]
    Split --> S["Souzu [18:27] (Shared Conv1d k=3)"]
    Split --> Z["Honors [27:34] (Independent Conv1d k=1)"]
    M --> Cat["Concat (B, D, 34) + GroupNorm + SiLU + Second Layer"]
    P --> Cat
    S --> Cat
    Z --> Cat
    Cat --> SE["SE Global Channel Attention + Residual (N Blocks)"]
    SE --> Trans["Pre-LN Transformer Encoder (M Layers, 34 Tile Tokens)"]
    Trans --> Policy["Policy Head (68 Spatial + 16 Global -> 84 Masked Logits)"]
    Trans --> Value["Value Head (Global Pool -> 4 Final-Rank Logits)"]
```

### Design Rationale
- **Suit-Aware Weight Sharing**: Convolving flatly across 34 tiles would wrongly mix `9m` with `1p` across suit boundaries. Splitting Manzu, Pinzu, and Souzu with a **weight-shared** `Conv1d(k=3)` honors suit boundaries while exploiting exact suit-permutation symmetry, improving parameter and sample efficiency. Honors (`[27:34]`) have no sequences and use `Conv1d(k=1)`.
- **`GroupNorm` / `LayerNorm` Only (No `BatchNorm`)**: `BatchNorm` running statistics drift under streaming batches and notoriously destabilize Phase 2 PPO RL fine-tuning. Using `GroupNorm` and Pre-LN `LayerNorm` keeps Phase 1 stable across batch sizes and directly transferable to RL.
- **Top Transformer Encoder**: Self-attention over only 34 tile tokens (`34 × 34` matrix) adds negligible compute while capturing long-range cross-suit interactions (e.g., honitsu planning and cross-suit defensive reading).
- **Dual Heads**:
  - **Policy Head**: A spatial branch maps `[B, D, 34]` directly to `[B, 2, 34]` for normal discards (`0..33`) and `ANKAN`/`KAKAN` (`47..80`); a global average+max pooled branch supplies logits for red-5 discards (`34..36`), `RIICHI` (`37`), calls (`38..46`), and terminal/pass actions (`81..83`). Illegal actions are masked to `-1e9` in float32.
  - **Value Head**: Predicts 4-class **final Hanchan placement** probabilities (`[1st, 2nd, 3rd, 4th]`), convertible to expected rank points (default Tenhou 7-dan `[+90, +45, 0, -135]`).

### Model Scales

| Preset | Channels `D` | ResBlocks `N` | Attn Layers `M` | Est. Params | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `small` | 128 | 8 | 1 | ~2M | T4 smoke tests & rapid verification |
| `base` | 256 | 16 | 2 | ~11M | **Main production model (L4 / A100)** |
| `large` | 384 | 24 | 2 | ~28M | Stretch goal |

### Ground-Truth Final Rank Extraction
Because `MjaiReplay` leaves `kyoku.game_end_scores = None` and omits awarding unclaimed end-of-game `kyoutaku` riichi sticks to 1st place on terminal draws, we implement and unit-test a dedicated `compute_hanchan_final_ranks(events)` parser directly over raw MJAI events: verifying complete `start_game..end_game`, tracking final round `start_kyoku.scores`, `reach_accepted`, `hora`/`ryukyoku` `deltas`, awarding remaining `kyoutaku` sticks to 1st place per Tenhou rules, and breaking ties by starting seat priority `0 > 1 > 2 > 3`.

---

## 7. Training Engineering, Colab Budget & Checkpointing

- **Joint Loss**:
  $$L = \text{MaskedCrossEntropy}(\text{policy\_logits},\ y_{\text{action}}) + 0.25 \cdot \text{CrossEntropy}(\text{value\_logits},\ y_{\text{rank}})$$
- **Optimizer & Precision**: `AdamW(lr=1e-3, weight_decay=1e-4)`, 5% linear warmup + cosine decay to `1e-5`, gradient clipping (`max_norm=1.0`), `bfloat16` autocast on L4/A100 (`float16` + `GradScaler` on T4).

### Ladder Scaling & Monthly Compute Budget (~200 Colab Compute Units)

| Tier | Dataset Size | Model | Batch / Hardware | Est. Time & Cost | Goal |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Tier 0 (Smoke Test)** | 100 games | `small` | 256 / T4 | 5–10 min (<1 CU) | Verify end-to-end pipeline, loss decrease, tiny-set overfit sanity |
| **Tier 1 (Baseline & Tuning)** | 1 shard (~80k Hanchans, ~24M steps) | `base` | 1024 / L4 or A100 | ~2–3 h (~15–30 CU) | First playable checkpoint, LR/feature tuning, replay analysis check |
| **Tier 2 (Main Production)** | 4–6 shards (~350k–500k Hanchans, ~100M–150M steps) | `base` | 1024–2048 / A100 BF16 | ~6–10 h (~75–120 CU) | Fits comfortably within 200 CU/month with evaluation headroom |

### Atomic Checkpointing & Micro-Chunk Exact-Once Resume (`--resume auto`)
- After each non-overlapping micro-chunk is **completely drained through the main-process ring buffer and applied to model weights** (or on a safe boundary), atomically write `latest.pt` (`.tmp`, `flush` + `fsync`, then `os.replace`) to Google Drive; save `best.pt` whenever global validation Policy Cross-Entropy improves (~150 MB each).
- Payload includes model, optimizer, scheduler, `global_step`, `best_val_loss`, RNG states, and exact `(shard_idx, completed_chunk_id)` micro-chunk cursor.
- Because the cursor advances only after the buffer is fully drained, resuming restarts cleanly at the next micro-chunk with **zero dropped and zero duplicated samples** and without serializing the buffer to Drive.

### TensorBoard Monitoring
Write logs directly to Google Drive tracking total loss, policy CE, value CE / Brier score, overall Top-1 / Top-3 accuracy, and **6-category action accuracy** (Discard / Chi / Pon / Kan / Riichi / Pass) so rare high-impact decisions are never masked by frequent discards.

---

## 8. Practical Evaluation, MJAI Protocol & Replay Analyzer

### Level 1: Offline Global Test Set
Evaluate `best.pt` on the frozen 3,000-game `test_manifest`, reporting overall and 6-category Top-1 / Top-3 accuracy, Policy CE, Value Brier score, and placement calibration.

### Level 2: Variance-Reduced Arena Evaluation
Standard 200–400 random Hanchans carry a ±0.11–0.16 average-rank 95% confidence interval. To separate closely matched checkpoints cleanly, the Arena uses **Duplicate-Wall Seat Rotation**:
- 100 fixed random seeds × 4 seat rotations = **400 Hanchans** in `RiichiEnv(game_mode="4p-red-half", rule=GameRule.default_tenhou())`.
- **1v3** setup (1 candidate AI vs 3 baseline opponents), greedy `argmax` policy by default (configurable temperature for debugging).
- Built-in baselines: `RandomAgent` and `ShantenHeuristicAgent` (`calculate_shanten` + tile acceptance efficiency).
- Metrics: Average rank, 1st/2nd/3rd/4th placement rates, win rate, deal-in rate, call rate, and riichi rate.
- **Gating Policy**: Global validation Policy CE gates `best.pt` during training; the 400-game duplicate-wall Arena match is the final practical acceptance gate.

### Bidirectional Local MJAI v1 Protocol Integration (Phase 1 Scope)
1. **Standalone Local MJAI v1 Bot Adapter**: Reads MJAI JSON lines from `stdin` and writes fully compliant MJAI v1 responses to `stdout` using a **custom serializer** (explicitly populating `tsumogiri` on `dahai`, `target` as discarder on normal ron, and **`target` as kan declarer on chankan ron**, fixing `riichienv`'s incomplete `Action.to_mjai()`). Safely ignores unknown events/fields and echoes optional `request_id`. (**Scope note**: Phase 1 covers and verifies local standard MJAI v1 `stdin/stdout` only — NOT RiichiLab's live WebSocket / `action_ack` protocol.)
2. **External MJAI Bot Opponent Wrapper**: Plugs an external MJAI subprocess (e.g., Mortal if the user later confirms license/terms and downloads its weights in Colab) into our `RiichiEnv` Arena as a strong benchmark opponent.

### Move-by-Move Replay Analyzer
- **Input Formats**:
  - **Primary (Prioritized)**: Standard MJAI `.jsonl` (100% aligned with the Tenhou training corpus and RiichiLab 4-player ranked matches; full move analysis + native `riichienv.visualizer.GameViewer` interactive 3D replay inside Colab).
  - **Secondary**: `riichienv`'s native `MjSoulReplay` inputs (gzipped JSON or decoded `Record*` dict) with selectable `GameRule.default_tenhou()` / `default_mjsoul()` rule presets. (Note: `GameViewer` natively renders MJAI; raw Majsoul-to-MJAI export can be added later if needed.)
- **2-Step Riichi Review**: Grades Step 1 (`RIICHI` vs damaten/continue) and Step 2 (riichi declaration discard) separately for intuitive human review.
- **Objective Divergence Labels (Not Calling Low-P Moves "Blunders")**: Behavior-cloning probabilities reflect how common a move is among high-rank human players, not exact expected-rank-point loss. Per non-forced decision, report Top-K probabilities and `ratio = P_model(actual) / P_model(best)` with objective labels:
  - `Match` (Top-1)
  - `Close` (`ratio >= 0.2`)
  - `Divergent` (`0.05 <= ratio < 0.2`)
  - `Review` (`ratio < 0.05`, strongly diverges from model preference — recommended for review)
- **Expected Rank-Score Curve & Exports**: Plots Value Head expected rank score across the match using configurable placement weights (default Tenhou 7-dan `[+90, +45, 0, -135]`, configurable for Majsoul rooms), exporting Markdown and JSON reports.

---

## 9. Repository Structure & GitHub / Colab Workflow

```text
NonokaBot/                                     # Local folder: d:\Projects\MahjongBot
├── LICENSE                                    # MIT + NO CLAUDE License (MITNC-1.0)
├── pyproject.toml
├── .gitignore
├── README.md                                  # Bilingual documentation
├── configs/
│   ├── model_small.yaml                       # T4 smoke-test config
│   ├── model_base.yaml                        # Main model config
│   └── train_tier1.yaml                       # Tiered training config
├── docs/
│   └── superpowers/specs/
│       └── 2026-12-23-mahjong-ai-design.md    # This specification
├── src/nonoka_bot/
│   ├── env/
│   │   ├── board_state.py                     # O(1) incremental board state
│   │   ├── encoder.py                         # (146, 34) spatial feature encoder
│   │   └── action_codec.py                    # 84-dim action codec & tsumogiri fidelity
│   ├── data/
│   │   ├── dedup.py                           # Deduplication & frozen split manifest
│   │   ├── rank_target.py                     # Final scores & rank extraction
│   │   ├── replay_bridge.py                   # Parquet -> tmpfs -> riichienv bridge
│   │   └── dataset.py                         # IterableDataset + single ring buffer
│   ├── models/
│   │   └── riichi_resnet.py                   # SuitAwareResBlock + Transformer + dual heads
│   ├── training/
│   │   ├── loss.py                            # Masked policy loss + rank value loss
│   │   ├── checkpoint.py                      # Atomic saves & cursor resume
│   │   └── trainer.py                         # Training loop, AMP & TensorBoard
│   ├── agents/
│   │   ├── baselines.py                       # Random & ShantenHeuristic agents
│   │   ├── neural_agent.py                    # PyTorch inference wrapper
│   │   └── mjai_adapter.py                    # Bidirectional MJAI v1 adapter & serializer
│   ├── eval/
│   │   ├── arena.py                           # Duplicate-wall 4-seat rotation arena
│   │   └── analyzer.py                        # Move-by-move replay analyzer & reports
│   ├── benchmark.py                           # 60s I/O vs GPU throughput probe
│   └── cli.py                                 # Unified CLI entry point
├── notebooks/
│   ├── 01_colab_quickstart_train.ipynb        # Mount Drive, pull repo, copy shards, train
│   └── 02_colab_eval_and_review.ipynb         # Arena eval, replay review & 3D GameViewer
└── tests/                                     # Unit tests for encoder, codec, ranks & dedup
```

### `.gitignore` Policy
Exclude `GEMINI.md`, `.agents_progress.md`, `data/`, `checkpoints/`, `*.pt`, `*.pth`, `runs/`, and any local credentials or tokens to keep the repository lean and private-data-free.

### Minimal-Local-Setup Workflow
Author and unit-test lightweight Python modules locally and `git push` to GitHub; run dataset downloads, GPU training, throughput benchmarking, 400-game Arena evaluation, and 3D replay visualization inside Colab notebooks (optionally using Colab's built-in `agy` CLI terminal for live cloud debugging).

---

## 10. Summary of Key Engineering Calls Made

The following decisions were resolved during architecture review and are listed here for easy confirmation or override:
1. **Custom `(146, 34)` `SpatialFeatureEncoder`** replacing `obs.encode_extended()` due to verified seat-order, dead-channel, symmetry-breaking, and CPU-overhead issues.
2. **Excluding `source == "dataset"`** to eliminate the 48,196 verified cross-source duplicate games, paired with a frozen 3,000 + 3,000 global val/test manifest.
3. **84-dim 2-step `ActionCodec`** with deterministic `obs.drawn_tile` preference on discards to prevent leaking false `tedashi` tells.
4. **Exclusively `GroupNorm` / `LayerNorm` (no `BatchNorm`)** for streaming stability and clean transfer into Phase 2 PPO RL fine-tuning.
5. **Single main-process `float16` Ring Shuffle Buffer + `benchmark.py` pre-flight check**, with an offline `zstd`-compressed shard cache fallback if CPU decoding bottlenecks A100.
6. **100-seed × 4-seat duplicate-wall Arena (400 Hanchans, 1v3)** and **raw-MJAI final-rank computation** (including unclaimed end-of-game `kyoutaku` sticks) to eliminate high eval variance and missing replay metadata.
