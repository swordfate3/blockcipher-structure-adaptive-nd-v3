# AES‑128 既有接线残差 LSTM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. 本次只做本地实现／验收，不提交、不发布、不SSH、不GPU、不正式科学标签或拟合。测试驱动；代理不再委派。

**Goal:** 在新插件接入此前成功的三块接线残差 LSTM，适配128位AES公开结构，不再使用MLP主干。

**Architecture:** 新几何模块只构造无秘密的ShiftRows/MixColumns位依赖桥；新模型直接复用旧LSTM构造器及三块前向、末token残差。数据、计量、fit、late TEST及保存报告通过最小显式参数复用现有AES后端；旧MLP代码身份和报告默认行为保持。

**Tech Stack:** Python、NumPy、PyTorch，现有 Cipher Lab CLI 与 RunStore；使用已有Python环境，不安装。

**Spec:** `/workspace/blockcipher-structure-adaptive-nd-v3/docs/superpowers/specs/2026-12-09-aes128-routed-lstm-design.md`，用户已回复“是”确认实现与本地验收。

## Global Constraints

- 三个独立LSTM块，每块两层、hidden=300、单向、dropout=0、FP32；首块input4，其余input300；32个4-bit tokens。
- 轮间为完整hidden序列；终端 `head(hidden[-1] + final_inputs[:, -1, :])`。无新增中间残差、embedding、attention、ByteGraph或GELU/MLP主干。
- 新预测器三块深度固定，各目标轮数独立从头初始化；不称神经块与真实轮一一对应、不加载PRESENT权重。
- 两处桥使用公开位依赖矩阵的按行归一化实数求和，不冒称GF(2) XOR或真实状态；保持128位置的结构满秩。
- 模型不依赖ciphers/data/training/CLI，不读钥、真实状态、额外标签或历史产物。私档只在标签侧。
- 基线 `f2b29baea374e3763f00619b6c5fbcf610958207`；新隔离树 `.superpowers/sdd/2026-12-09-aes128-routed-lstm/repo`；保护主索引、历史结果、其他refs和无关改动。
- 全部正式运行权限未授权。候选配置是待批准配方，不代表8fits/3h旧许可续期。本次只用人工tensor/公开fixture工程验证，CPU优化器最多人工两步，无正式采样。
- 不复制CLI/训练/报告执行器，不引入registry/通用workflow；复用接口必须显式传参，不用模块全局monkeypatch。

## Review Focus

1. ShiftRows方向、MSB0 xtime的0x1B归约与重复异或项：用独立公开定义逐列核对128个单位置输入及依赖计数。
2. 非连续LSTM输出、FP32 shape和梯度：桥支持reshape、输入不改、有限反传；明确浮点求和非真实AES。
3. 固定桥tensor篡改与旧MLP/PRESENT检查点：严格恢复先验全验证，拒坏档不改参数或tensor版本。
4. 新配置虽同数据/e20但run/method/source/模型身份不同：旧入口行为和历史报告字节不变，新报告不出现MLP流程，也不将缺TEST填50%。
5. 源码来源和late TEST：stdlib check不导入numpy/torch，实际加载的新旧共享模块来源均受pin绑定，TEST仍在durable restore＋DEV＋再次SHA之后。

---

### Task 1: 公开几何、旧LSTM主干和严格runtime

**Files:** 新建 `cipher-lab/plugins/cipher_lab_plugins/direct_block/aes128_routed_lstm/{__init__,geometry,model,runtime}.py`；新建 `cipher-lab/tests/test_aes128_routed_lstm_{geometry,model,runtime}.py`。

**Interfaces:** `geometry.dependency_rows() -> tuple[tuple[int,...], ...]` 为128个dest对应的source位置，`geometry.wiring_sha256() -> str`；`model.AesRoute(nn.Module)` 输入输出 `[N,32,300]`，`model.build(seed:int)->nn.Module` 输出 `[N,128]`；`runtime.make_engine(device,slot,arm)->fit.Engine`，接受旧八槽名字但使用新方法身份。

- [ ] 写RED测试：按公开多项式独立核对全部128个单位置影响、行依赖数5/7、GF2满秩；torch桥同矩阵归一化求和、非连续输入/反传/无参数；主干三块六层300、input4/300/300、32token、head128、末token残差和参数量4,017,728。
- [ ] 运行测试见缺模块或断言FAIL，保存最小red证据，再实现。复用 `routed_lstm.model._lstm`，不触碰旧模型。以32×4×75解释hidden通道；MixColumns比特表用对称差合并贡献，规范位序明确。
- [ ] runtime用现有 `_MatchedEngine`，新 `direct-block-aes128-routed-lstm-v1/{slot}/e20` 身份；独立init73、FP32 RMSprop与原参数；checkpoint上限32MiB。固定bridge buffers需持久验证，拒绝任一变动／跨slot／MLP/PRESENT档，拒绝时原模型逐tensor值和版本不变。
- [ ] guarded pytest＋Ruff＋strict mypy通过，人工输入两次更新及严格回读在有界单线程CPU子进程执行，无密码或正式标签；旧PRESENT构造器/残差不变。
- [ ] 写任务报告并停在审查门，不commit。

### Task 2: 新插件入口与已有AES数据、训练、报告的窄参数复用

**Files:** 新建 `aes128_routed_lstm/{config,cli,report}.py`、`configs/direct-block-aes128-routed-lstm.json`、`tests/test_aes128_routed_lstm_{cycle,report}.py`；必要修改原 `aes128_prediction_frontier/{cli,training,report}.py` 的窄显式接口；不复制整个执行器，不更改原config/data/score/AES算法。

**Interfaces:** 新RUN_ID=`innovation2-aes128-routed-lstm-20261209`；METHOD=`direct-block-aes128-routed-lstm-v1`；source env=`AES128_ROUTED_LSTM_SOURCE_SHA256`。新增配置默认仍列两钥R1–R4及原样本/e20，仅是未授权配方，32MiB checkpoint。共享owner接受新身份及execute/report/validate callbacks；共享training接收显式checkpoint上限而不改其它采样/标签/计量；共享report接受显式标题、架构流程/说明及checkpoint上限，旧默认不变。

- [ ] RED测试新stdlib `python -B -S -m cipher_lab check --plugin cipher_lab_plugins.direct_block.aes128_routed_lstm.cli --config configs/direct-block-aes128-routed-lstm.json` 为VALID且零numpy/torch；新run/method/架构/wiring身份正确，旧原件报告逐字节相同。
- [ ] 只参数化原私有owner／training／report必要接口，旧入口调用旧默认；新入口复用全部预算/RunStore/失败封存/late TEST，新source清单包含新geometry/model/runtime及旧_lstm模块并绑定实际导入路径。
- [ ] fixture生命周期：假两槽两epoch无密码/优化器，durable恢复→DEV→SHA→TEST→cell commit；生产完整成功要求八槽、e20和精确计数；新checkpoint身份和bridge SHA在saved-only校验，坏档拒绝，部分失败只报已保存项。
- [ ] 新报告明确三块六层、32token、300宽、4,017,728参数、两处公开hidden桥、终端残差、非真实GF2运算、不加载PRESENT权重；沿用位/块分母和保存聚合，不造新成绩。
- [ ] 跑新旧AES相关pytest、Ruff、strict mypy；独立审查接口和范围；写报告，无训练或发布。

### Task 3: 主控独立验收与交付

**Files:** 只更新本计划进度及`docs/archive/guides/INNOVATION2-CURRENT-STATE.md`中的工程状态；不修改旧结果。

- [ ] 核实际diff和依赖方向、参数和残差、旧模型来源及任务报告；独立审查，修确认缺陷后复验。
- [ ] 主控单线程运行相关pytest、Ruff、strict mypy，新旧CLI check；干净源码副本中用人工fixture跑最小生命周期，并比较source inventory摘要。必要公开AES KAT仅现有工程测试，不生成新合成科学标签。
- [ ] 通过旧保存MLP run重渲染检查默认报告字节保持，仅saved-only整理，不加载权重或前向；保护主索引摘要和历史产物。
- [ ] 交付实际范围、路径、测试证据，明确未训练、未SSH、未安装、未提交发布；正式GPU矩阵／预算待集中确认。
