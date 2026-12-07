# PRESENT-80 三轮预测窗口区分实施计划

> **For agentic workers:** Use superpowers:subagent-driven-development, with synthetic RED/GREEN and independent review.

**Goal** 验证同一把合成钥下，三轮绝对密文预测窗口保留多少同轮单对分类信息。用户已确认 A 练真考真、B 练猜考猜、C 练真考猜的方案并要求推进。

**Architecture** 新插件 `cipher_lab_plugins.direct_block.present_r3_predicted_window` 从既有 R3 存档严格回读固定预测器。数据层生成一套配对面板及真实两端窗口，调用层把预测器产生的同位置硬位整理成平行面板。复用 RunStore、Meter、末轮拟合、严格回读和报告门禁。

**Tech Stack** Python 3.12+、NumPy、PyTorch FP32、已验收原生 `cipher_lab check/run`。

**Spec** 本文“实验协议”为用户已理解的三轮配对方案及拟执行数字。设计依据见[方法图解](/workspace/result/present-r3-predicted-window-explained/index.html)及[同钥历史](/workspace/result/innovation2-present80-r3-residual-stability-20261202/report.md:58)。

## 实验协议

- 固定一把既有合成 PRESENT-80 K01。使用 `k01-s73-residual` 的完整三轮绝对密文预测模型，`present_r45_transfer.config` 已保存其路径后缀、摘要和 checkpoint 身份。LABEL 只读使用原 `PRESENT_R3_KEY_BATCH` 共用合法私有存档。复用 `present_r3_key_control.data._plaintext` 核准历史预测器的明文划分。源检查点 e100 冻结，模型只读明文位。原预测器拟合消耗另列。本批预测器更新为零。
- 窗口为 R3 含末白化的 MSB0 第 0–15 位。固定每端 16 位，按左端、右端拼成 32 维 float32 的 0/1 输入，真值和预测行完全同序。预测 logit≥0 判 1。每端独立前向，预测器不接收成对信息或正负标签。分类器输入限于两段窗口。不可把置信度作为输入。
- TRAIN/DEV/TEST 分别 32,768/8,192/65,536 对，正负平衡。正类沿用 `innovation1.prefix_bridge.config.DIFFERENCE`，负类两个独立均匀样本按排除条件拒采。三份面板内所有端点唯一，跨面板端点互斥，排除旧预测器的 TRAIN/TEST 端点。新独立公开 SHAKE 分域、固定种子 20261207、确定性打乱，顺序跨臂共享。端点去重会对独立采样引入有限的无放回条件，统计区间标为条件于单钥、该采样和已拟合模型的探索性区间。
- 两次独立拟合，同一个 `32→128→128→1` MLP（ReLU，20,865 参数），初始化 73，FP32 RMSprop 使用旧 matched 选项，batch256，20 epoch，批序 20261201。A 真窗、B 预测窗。每臂 e20 保存和严格回读，DEV 各评一次，只记诊断；TEST 须两臂均通过后才生成标签与窗口。C 复用 A 的激活权重读预测窗。三次 TEST 同一 65,536 对。无空标签、选模、正式重试。
- 保存 A/B/C 的按对正确数、准确率、BCE、正负召回和混淆计数。保存 B−A 和 C−A 的逐对配对差。六项同时 95% Hoeffding–Bonferroni 区间包括 3 项准确率、2 项配对差、1 项双端窗口完全相同的比例。绝对统计单位区间宽度 1，配对差宽度 2。保存预测窗的逐位命中、单端全对、双端全对及对应分母，另报正负分组错误。相同真／预测输入上的 A/C 判定必须相同，逐对差的非零项最多为窗口不同的对数。主要判据为 A 区间下界>50% 时，B−A 和 C−A 区间各是否完整进入 ±2 个百分点。否则保留原始分数和区间。50% 是平衡标签的参照。此批只测合成单钥同轮窗口的关系保留。
- 正式拟议上限为 2 次分类拟合、5,120 次更新、1,310,720 TRAIN 对次、16,384 DEV 对次、196,608 TEST 对次、212,992 冻结预测端点前向、总前向计量 1,736,704（同时记录端点与分类对的单位）、213,008 标签块（含旧门禁 16 个 KAT）。环境拟用既有 Windows A6000 GPU1 单次原生启动，协作时限 60 分钟，正式重试 0。用户已确认本批一次 Git 发布、SSH 同步、合成标签生成与 GPU1 正式运行、SFTP 取回范围。

## Global Constraints

- 隔离父提交 `dcbf2c2f755ea20d01d8fa116d7d00f68927394a`。独立运行 `innovation2-present-r3-predicted-window-20261207`，方法 `direct-block-present80-r3-predicted-window-v1`，两模型保存槽 `true`、`predicted`。保留主索引和已有工件。发布到本批独立 release 引用，SSH 只同步和启动本批。
- 只对生成的公开缩减轮数模拟数据进行研究。开发验证使用人工值与假密码提供者，不读钥、历史模型内容或调用正式科学路径，代理不派下级。
- 数据负责抽样、标签与身份，运行时仅负责受检的权重和模型装配，训练负责阶段和计量，评分与报告只接收相应阶段输入。

## Review Focus

| 风险 | 验收 |
|---|---|
| 同一明文从旁路进入另一个划分或泄漏标签 | A 的唯一性、历史排除、端点交换、窗口截取 fixture |
| 预测器拿到正负标签、真窗或成对特征 | A/C 的单端假预测调用及精确计量 |
| A 和 C 在相同输入上出现非确定性判定 | B 的配对一致性测试 |
| TEST 在未完全回读时先生成 | C 的第二臂恢复失败 fixture |
| 源身份与已保存部分结果漂移 | C 的外部 pin、失败证据及终态 fixture |

### A — 配对数据与窗口

**Files** 新插件 `data.py`、`windows.py` 与 `tests/test_present_r3_predicted_window_data.py`。先写 RED，后补实现。

- [ ] `data.production(meter: Meter) -> Panels` 只读绑定历史钥档与旧明文，`Panels.audit` 是公共元数据，`Panels.panel(split: str) -> EndpointPairs` 只使用一次；定义 `EndpointPairs(points: uint64 [N,2], labels: uint8 [N,1], true: uint8 [N,32])`，全部只读。`data.gate(meter)` 复用已保存 PRESENT 公开 KAT，生产域与尺寸从 `config.SPLIT_ROWS/SPLIT_SEED` 读取。构造 `true` 只返回硬窗口，不返回完整真值、密钥甚至中间状态。供 C 在训练/DEV/TEST 不同时刻调用。
- [ ] `windows.materialize(pairs, predict, meter) -> (Panel, Panel)` 切分端点、给 `predict` `[n,64]` FP32 明文并校验 `[n,64]` FP32 logits，按 cap 块计量，每端一次。输出 `Panel` 有 `.features` FP32 `[N,32]`、`.labels` uint8 `[N,1]`、`.batch(indices)`。版本顺序真、预测。合成 fixture 钉形状、MSB、边界和顺序；核计量及 RED/GREEN。

### B — 评分与报告

**Files** 新插件 `score.py`、`report.py` 与 `tests/test_present_r3_predicted_window_score.py`。先写 RED，后补实现。

- [ ] `score.measure(labels, logits) -> dict[str,object]` 给单臂按对指标。`score.test(labels, a, b, c, real_windows, predicted_windows) -> dict[str,object]` 只读取输入，返回 `arms`（A/B/C）、`paired`、`window`、`decision`。输入标签/logit `[N,1]`，窗口均 `[N,32]`。内容按协议。人工数据检验计数、稳定 BCE、显著区间条数、跨窗不一致可达上界、失败时拒绝 NaN 和无效形状。区间及差异保存，无需取回时重算。
- [ ] `report.report_files(saved: dict[str,object])->dict[str,bytes]` 读 `summary.test` 的已提交成绩、训练 `arms` 与配方/计量，生成结果和方法图、绑定源 SHA。保存证据缺失时呈现状态和已有信息。运行 GREEN 和静态检查。

### C — 配方、模型和原生闭环

**Files** 新插件 `__init__.py`、`config.py`、`model.py`、`runtime.py`、`training.py`、`cli.py`、专用 JSON、`tests/test_present_r3_predicted_window_cycle.py`。先用假 provider 写 RED。

- [ ] 配方固定 `SPLIT_ROWS={'train':32768,'dev':8192,'test':65536}`、`SPLIT_SEED=20261207`、上述 caps；`recipe` 和 `check` 只用 stdlib。源身份复用覆盖完整预测源闭包的 R45 `source_identity()`、添加新模块及实际新增导入，正式 `run` 要求由启动器传外部源清单 pin，复用上一批验证模式。
- [ ] 运行时按已有 R45 私有路径、文件 identity、摘要和 weights-only 严格回读冻结完整 R3 网络到设备；无预测优化器，不读钥或标签。分类模型固定构造双隐藏层并一模一样初始化，复用既有 checkpoint/fit/reload。配置上启用同一软限、失败态输出保存。
- [ ] 训练顺序 `KAT→源预测器→TRAIN→A/B fit/reload→DEV→TEST→保存完整终态`。TEST 未完成的分数与聚合不得伪造；保先前已提交信息。检查所有成功计量、只对 A/B 拟合、C 只对 A 调用一次预测分支并让两用输入严格对应。
- [ ] 新旧相关工程测试、Ruff、mypy、干净 `-B -S check`、主索引核验与全量 diff 独审。现场核对启动器、Git 固定提交、唯一原生启动和 GPU1 门禁。接收只核文件摘要、身份、退出与一致性。
