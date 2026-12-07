# SKINNY R3 固定异或实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 比较四位软值固定异或桥与保存的 SKINNY 三轮线性桥成绩。

**Architecture:** 独立 `skinny_r3_xor` 插件复用 Routed64 的数据、优化器、回读和工件阶段。候选模型只读明文，计分器引用已经核验的旧模型计数，私有标签仍由原钥档的数据所有者生成。

**Tech Stack:** Python 3.12/3.13, PyTorch FP32, RunStore, pytest/Ruff/mypy, Windows PowerShell 5.1。

**Spec:** [已确认的设计](../specs/2026-12-07-skinny-r3-fixed-xor-design.md)。

## Global Constraints

- 基于 `5bda89d41929ebca16c21bb5ffb79f7ab4c1ea68` 的隔离工作树。旧插件行为和旧运行工件保留，主索引与工作树保护。
- ID `innovation2-skinny-r3-fixed-xor-20261207`，方法 `direct-block-skinny-r3-fixed-xor-v1`。两槽 `skinny-r3-k01`、`skinny-r3-k02`。原钥原面板，524,288 TRAIN / 65,536 TEST 每槽，100 epoch，batch 250，RMSprop 同旧，init 73，order 20261201。
- 419,600 更新、104,857,600 TRAIN 行次、131,072 TEST 前向、1,179,649 标签块含一个公开 KAT，0 DEV、0 正式重试，逐槽严格回读 e100 和提交证据。
- 原始合成钥只在远端旧 R4 私有文件，由标签侧只读打开。`run.json`、配置和报告只记录非秘密证据。旧 TEST 已见，比较为探索性。
- 编码代理仅本地合成夹具与验证，不调用真实密码、远端、GPU、Git 发布或安装，不派下级代理。主控负责发布与一次远端训练。

## Review Focus

| 条件 | 测试归属 |
| --- | --- |
| 公开列取数错位、乘积与位表示不符 | A，位置敏感合成张量与一列全枚举 |
| 把随机初始化差异误当结构收益 | A，逐参数比较三个主干块和读出头 |
| 带错误钥档、面板或标签身份启动或计分 | B，坏身份失败和零相应前向 |
| 区间判定错用分母或单钥提升被误作双钥结论 | B，合成评分与门槛分支测试 |
| 第二槽失败使第一槽分数消失，或源漂移后报告误发布 | C，注入故障的合成原生闭环 |

### Task A — 模型

**Files:** `cipher-lab/plugins/cipher_lab_plugins/direct_block/skinny_r3_xor/{__init__,model,observe}.py`，`cipher-lab/tests/test_skinny_r3_xor_model.py`。

**Interfaces:** `model.build(cipher: str, rounds: int, seed: int) -> nn.Module`，`model.wiring_sha(cipher: str) -> str`。`observe.instrument(model: nn.Module, arm: dict[str, object], *, last_step: int) -> None` 可通过模型或参数钩子保存首、末 TRAIN 更新中两桥软值幅度与梯度证据到 `arm['soft_xor']`，只聚合无秘密数值。每座桥不增加前向或反向次数。由 C 在创建引擎前安装，`eval`/`no_grad` 推理不采样。

- [ ] 先写并运行 RED 夹具。列混合四路及四位位置精确；二、三元软乘积梯度可核；两座桥独立；主干与读出初值逐参数与旧版一致；CPU FP32 参数数是 4,003,872；不接受其他算法或轮次。诊断仅在选定 TRAIN 更新生成，合成例验证形状、有限聚合和评估无采样。
- [ ] 复用旧版三块 LSTM、末项旁路和形状检查。两个新桥由旧版原样初始化后的 `300→4→tanh→ShiftRows→固定逐位乘积→4→300` 替换形成，端点精确。接线摘要和旧版可区分。运行 GREEN、Ruff、mypy。

### Task B — 配方、同钥数据和评分

**Files:** 同一插件 `config.py`、`data.py`、`score.py`，新增 `configs/direct-block-skinny-r3-fixed-xor.json`，可复用并精确扩展旧 `routed64_frontier/data.py` 的 `production`/`gate` 及 `score.py` 的 `measure`。专用 `test_skinny_r3_xor_{data,score}.py`。

**Interfaces:** `config` 提供旧模块供生命周期使用的 `SLOTS`, `CELLS`, `INIT_SEED`, `TRAIN_ROWS`, `TEST_ROWS`, `WIDTH`, `BATCH_SIZE`, `EPOCHS`, `ORDER_SEED`, `CHECKPOINT_BYTES`, `GPU_DEVICE`, `PARAMETERS`, `METHOD`, `RUN_ID`, `WALL_SECONDS`, `CPU_SECONDS`, `RSS_BYTES`, `OUTPUT_BYTES`, `CAPS`, `steps_per_epoch()`, `counts(...)`, `work_summary(...)`, `recipe()`。`data.production(meter)->Panels`，`data.gate(meter)->None`。保留训练所有者输入兼容。`score.measure_slot(slot, cipher, train, logits, test)->dict[str,object]` 复用旧评分结构且额外保存 `comparison`，由 C 在评分阶段传入槽号。`score.aggregate(keys)->dict[str,object]` 返回 `{'decision': 'IMPROVED'|'NEAR_RANDOM'|'INCONCLUSIVE'}`。

- [ ] RED 夹具断言摘要不匹配、旧标签身份不符、非 SKINNY 或重复面板的拒绝，KAT 计量为 1。两钥模型和常数的区间半径约 0.0064663712，差值半径约 0.0129327424。聚合门槛依设计，缺槽拒绝。比较保存原命中、整块命中、BCE 和新减旧差及区间端点。
- [ ] 用旧 `run.json` SHA `59330c45caa6a1b18f03cab126d2beed75db7c663484a94240adf3812ad3de46` 绑定对照，其两槽都验证钥和 TRAIN/TEST 标签摘要。旧参考指标只提取简短固定聚合量，原文件不纳入 Git，也不在计算节点读取。保留原数据层唯一私钥所有者，KAT 只跑公开 SKINNY 向量。生成独立配方并运行 GREEN、Ruff、mypy。

### Task C — 原生执行、工件与报告

**Files:** 同一插件 `cli.py`、`training.py`、`report.py`；旧 `routed64_frontier/training.py`、`runtime.py` 可做兼容扩展。`tests/test_skinny_r3_xor_{cycle,report}.py` 及必要测试隔离表。

**Interfaces:** `cli.main(argv: list[str])->int`，`cli.source_identity()->dict[str,str]`，`report.report_files(saved: dict[str,object])->dict[str,bytes]`。复用旧 owner、source drift guard 与 `RoutedEngine`。将两槽配置经显式参数传给旧循环，旧默认保留。旧循环可接收新的带 slot 评分函数，并按阶段调用，旧调用协议保留。

- [ ] RED 测两臂凭据、末轮回读失败拒绝 TEST、第二槽评分中断仍可读首分数，所有检查点复核后才提交完整判定。验证 clean `-B -S` 的 `check` 不加载 Torch/NumPy。
- [ ] 生成只读报告三件，包含流程与固定异或示意、两槽与旧线性桥的 TEST 对照、baseline、BCE、整块和四行、训练图和软值诊断、计量与探索限制。旧报告行为保持原状。聚合只在成功终态显示。持久记录不依赖运行以外的本地文件。
- [ ] 用合成生命周期通过 GREEN、Ruff、mypy，主控核旧 Routed64 回归和源身份约束。

### Task D — 发布、执行、验收

**Files:** 隔离区 `start.ps1`、`progress.md`、取回脚本与日志。最终产物 `runs/received/innovation2-skinny-r3-fixed-xor-20261207/` 与 `/workspace/result/innovation2-skinny-r3-fixed-xor-20261207/`。

- [ ] 用现有 R3 PowerShell 启动器调整 ID、配置、插件和 4 小时截止。保留原只读钥档句柄和 ACL、Git 固定提交、GPU1 即时检查、原生退出捕获。主控从发布提交逐文件核源码摘要并固定整个摘要清单的 SHA-256，启动器传给原生运行入口；入口在打开实验所有者前验证。单独核查 Windows 语法和身份。
- [ ] 主控查 diff、运行相关组合与独立只读审查；冻结提交后发布新 release，并记录配置/启动器 SHA。
- [ ] 唯一原生启动，唯一负责人监控到终态。SFTP 只取本批工件，验证远端哈希、终态、计量、标签身份和报告绑定。不额外前向或重新评分。发布报告后核仅回环的 HTTP 200 与字节一致。
