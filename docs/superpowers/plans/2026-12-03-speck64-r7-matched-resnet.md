# SPECK64七轮匹配ResNet诊断 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在现有创新1 check/run 内实现固定M/ResNet scratch双fit，同TRAIN/DEV/行序/优化/选模，并在两best加载后评分同一新TEST。

**Architecture:** core新增纯bit→logits的字对齐ResNet；插件专属 `speck_compare/` 负责严格配方、装配、双fit时序与saved-only报告。复用SpeckReplay、TorchRuntime.update/predict、train_stage、score和RunStore；旧模型/旧实验行为不变，不复制trainer或增加通用registry。

**Tech Stack:** 已有Python>=3.12、PyTorch、NumPy；不安装依赖或TensorFlow。

**Spec:** `docs/superpowers/specs/2026-12-03-speck64-r7-matched-resnet-design.md`（本会话用户已整体批准，网络/科学语义/权限以上述设计为准）。

## Global Constraints

- 基线746a70e7c3fcdc5004912fb0ed9405946a32e367；复用当前隔离worktree，不碰主目录无关工作，不reset/clean/stash，不建副本/证明目录。
- 新method=`innovation1-speck64-r7-matched-resnet-v1`；run_id=`innovation1-speck64-r7-matched-resnet-20261203-01`；namespace=`innovation1-speck64-r7-matched-resnet-v1-20261203`；root=`G:\lxy\shared-m-cipher-nd-runs\20261203-speck64-r7-matched-resnet-01`。
- 固定顺序M、ResNet，各10epoch/18,000updates/1seed；9M TRAIN+1M DEV旧池同批次，batch5000；唯一新TEST262144 pair；36,000updates/200,524,288forwards/524,288新加密块，retry0。
- 单pair/Δ=(0x80,0x80000000)/pair独立128bit key、对内共key、两类真加密不变；不读旧TEST/weights/私有状态。
- 两模型统一mean-BCEWithLogits、新Adam(.9,.999,eps1e-8,amsgrad=False,wd0)、逐update cosine .001→.0001、clip1、FP32；无AMP/TF32/benchmark/L2/预训练。
- native全局wall28800秒、每fit活动10800秒，协作检查不是硬时限。原GPU0 UUID=GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7；不换卡/安装/自动重试。
- 编码代理仅安全工程测试，无真实模型forward/backward/optimizer/cipher/privateRNG/GPU/SSH/Git写；唯一数值门禁由主模型验收执行：人工bits/标签，两模型各1step、8TRAIN+8DEV+8reload后人工TEST，总48forward行，step2；之后不重复。
- 最多一个必要启动脚本，Git同步代码，后台experiment代理监控，现有SCP/SFTP取回；不创建取回脚本/watchdog/重复receipt/manifest/seal/source-copy/audit框架。
- 本轮计划作为唯一简短进度记录；不再建SDD ledger/brief/report副本。报告保留在会话及原生产物；仅一次整合独立审查，必要修复后局部复查，不重复无变化全套。

## Review Focus

1. ResNet的four-word layout和channels-last flatten、实际单Dense图/BN参数不能被实现者顺手改写（Task1静态/假层检查）。
2. 两fit相同epoch必须读到相同batch digest；TEST不能在任一fit未完整/任一best未strict加载时访问（Task2顺序与failure-injection假runtime测试）。
3. BN running buffers属学习状态必须保存/重载，不能当固定geometry；不允许DEV/TEST改变buffers（Task2人工codec测试；末端唯一数值门禁）。
4. stdlib check必须零science import/输出文件且预算不漏双TEST forward；旧CLI/配置保持精确接受与拒绝（Task2/3 subprocess fake环境测试）。
5. partial、预算耗尽、存储/重载失败不得回退末权重、访问TEST或标COMPLETE（Task2故障测试；Task3只读退出核对）。

## 文件与职责

路径下文相对`cipher-lab/`。

- 新`src/cipher_lab/models/dedicated/speck_resnet.py`：纯模型与初始化，不依赖插件/recipe/数据/训练。
- 新`plugins/cipher_lab_plugins/innovation1/speck_compare/{__init__,config,runtime,data,training,report}.py`：分别为空包、严格科学配方/估算、模型/optimizer/checkpoint装配、共享TEST序列化、固定2fit owner、saved-only渲染。可按实际职责合并仅空转发文件，禁止通用平台化。
- 窄改`innovation1/{config,cli,application,source}.py`与`four_single/config.py`：只分派新方法、slots、预算/起始时钟、报告及既有显式源码清单加入新包；共享更新循环不复制，最多必要类型/协议适配。
- 测试`tests/test_speck_resnet.py`、`innovation1/tests/test_speck_compare{,_config,_runtime,_cli}.py`；测试临时目录自动清理。
- `docs/provenance.json`记录固定上游MIT来源及新模型所需通知；`tests/test_shared_m.py`只修已确认的stdlib白名单缺项，非性能修复。
- 一份正式`configs/innovation1-speck64-r7-matched-resnet.json`及README必要入口说明。

## Task1：纯字对齐ResNet（编码代理1，已实现并完成整合验收）

**Files:** 仅新core模型、`tests/test_speck_resnet.py`、`tests/test_shared_m.py`、`docs/provenance.json`及必要MIT通知；不改其他文件。

**Interfaces:** `SpeckResNet()` 接收FP32 `[N,1,2,64]`并输出`[N,1]`logits；`word_channels(bits: Tensor)->Tensor`返回`[N,4,32]`；`reset_parameters()`执行设计规定Glorot/BN初始化。插件在CPU fork_rng(devices=[])、固定26111741内构造它。类不接受cipher/key/public/task/recipe。

- [ ] 先写RED：用人工indices检查word顺序；用inert layer记录拓扑/shape、channels-last flatten、一Dense、bias与BN eps=.001/momentum=.01；无forward的参数inventory=85025；输出无sigmoid；不依赖training/data/ciphers；上游许可保留。
- [ ] 执行安全pytest确认缺实现失败，然后最小实现设计§3B；任何网络前向用假层，禁止真实NN forward/grad/step。代码内不要测试开关。
- [ ] GREEN与scoped Ruff/mypy；已有AST白名单只允许新增hashlib/struct，不放宽模块依赖方向。
- [ ] 会话报告实际文件、测试命令/exit、风险；不commit/push，不写额外任务报告文件。

## Task2：严格双fit接入及saved报告（编码代理2，已实现并通过局部修复复查）

**Interfaces:**

- `CompareRecipe(FourSingleRecipe)`、常量`COMPARE`/`SLOTS=('M-best','ResNet-best')`；`to_dict()`完整声明两模型/训练/数据/TEST；`official(recipe,run_id)`精确核对；`estimate(recipe)`给出Global Constraints的计数和输出上界；`validate_launch`核新root/指定GPU及与源root不重叠。
- `fit_recipe(recipe, arm: str)->SpeckRecipe`给TRAIN/DEV-only视图，保持源namespace/shuffle与原训练几何。外层source/test身份与fit视图区分，不将新namespace误传给历史面板校验。
- `CompareRuntime(recipe, arm, check)`复用TorchRuntime更新/预测，按arm从零构造M或Task1模型，固定SLOT='M-best'供train_stage使用、外部保存slot独立。`checkpoint_identity(source,pools,epoch,score)`含arm/spec与原数据来源；`reload_live(raw,metadata)`严格copy回现有module，含BN学习buffers，固定M表仍严格相等。
- `execute(recipe, store,res,*,launch)`固定两次train_stage；`render(saved)->dict[str,bytes]`输出原三报告；`encode_test`只存一份ciphertext/labels和两logits与best身份。

- [ ] 先写RED：正式配置精确roundtrip/拒绝篡改，static估算=2/36000/200524288/524288；check零Torch/NumPy/cipher；两reader相同digest/cycle0；假runtime10+10 DEV/strict earliest best；失败/partial/reload失败不访问TEST；仅末端一个provider和2次score；全局+fit超时、实际attempt计数；BN buffer codec保存/严格keyset/dtype/finite加载、不同arm拒绝。
- [ ] 最小配置/小runtime/controller实现，复用现有`SpeckReplay`、`train_stage`、`score`、`TorchRuntime.update/predict`、`decode_state/encode`、RunStore。禁止复制优化器循环或旧tuning的源权重/7fit controller；不引入更泛化框架。
- [ ] 临时ledger的batch digest按arm分别保存，直接复用现有pending/flush；证据足够证明同batch，不增加对照证书。每fit完整10轮、各best两槽、最后共享TEST；保留失败前缀。
- [ ] 两个runtime在训练结束后保留小型模型对象；不保留计算图，每次update的finally仍清梯度。两fit完成后在各对象上strict原位加载best，含BN buffers，不重新初始化；必要时仅释放不再使用的optimizer。以此避免新增reload构造/fit计数歧义；加载失败无fallback。
- [ ] 窄接现有load_config/four_single official/estimate/CLI静态check、launch校验、model_slots、deadline和报告分派，旧路径不变。
- [ ] saved报告画20个DEV点、两TEST数值和流程图；明确单seed、固定池、容量/计算不匹配、非论文复现；partial不补0。源owner只存正常RunStore，不建新外部审计物。
- [ ] GREEN、scoped Ruff/mypy，人工fake CLI小闭环，旧SPECK/current tuning受影响回归；不运行真实数值门禁。会话报告修改文件和实际命令/exit。

## Task3：主控验收、一次发布与唯一运行

- [ ] 主控核实际diff/模块依赖/许可与旧行为；执行受影响安全pytest/scoped Ruff/mypy，一次必要安全回归；只读检查源树CLI，临时副本只在确有必要时使用并当场清理，不留副本。
- [ ] 独立code-review审实际diff、两fit协议、失败/BN/TEST边界，不修改代码、不重跑相同suite。必要修复委派原编码者，用局部fresh测试验证；不增无变化全套循环。
- [ ] 末端唯一人工CPU数值门禁：仅新构造模型/人工bits/标签，总2step和48forward行；forward行预算先计TRAIN/DEV/reload人工TEST；严格保存/加载含BN；任何失败报告并停止门禁，不复跑或消耗正式训练排错。
- [ ] 仅审查范围path做一次本地commit（用既有命令级automation身份，不改global），通过现有origin SSH push创建本轮release分支；不改旧release/main。保存最基本stdout/exit，不新建封存/验收框架。
- [ ] 读远端/Git相关skill后，后台experiment代理做Git exact同步、一次现场GPU/身份检查、原生CLI启动/监控/取回。只原GPU0、G:\lxy新root、已有C:\Python313\python.exe、不安装；基本stdout/stderr/native.exit，PowerShell用$global:LASTEXITCODE。
- [ ] 主控只核保存JSON/必要字节hash/exit/计数，不打开旧权重或本地重新前向、评价；原报告三文件交付到/workspace/result/独立目录、验证仅result本地HTTP链接。关闭本轮许可；任何新增fit/重试另获批准。

## 进度（本文件即唯一记录）

- 2026-12-03：用户整体批准设计和固定运行窗口。已验证现有隔离worktree HEAD=746a70e；主目录保留不动。本计划只安排两个实现任务和一次整合审查，不创建SDD辅助目录。
- Task1编码代理01a23be2-c6e8-74b9-92ba-20a90cc01f85返回：新ResNet/测试、stdlib白名单、provenance四路径；安全RED17失败→GREEN17通过，相关45通过/17deselected，末次接线局部1通过，scoped Ruff/mypy exit0。主控fresh同一17项安全测试exit0（0.14s）；整合/独立审查待执行。未commit、未消耗2step/48行数值门禁。
- Task2编码代理01a23bf3-6d87-74b9-92ba-20ab4b8f2ee2返回：新增61项安全测试通过；受影响回归342pass/1fail，旧r7-40epoch测试写死source闭包138条而本次新增1core+6plugin后为145。主控fresh唯一节点复现exit1/145≠138，同代理仅改精确145断言，局部3pass；保留source/SHA保障。
- 主控整合fresh安全回归388pass/17science deselected（38.52s/exit0），scoped Ruff19文件/strict mypy19文件/diff--check均exit0。临时干净源码CLI/inert小闭环2pass/exit0，当场删除副本。
- 独立review01a23c2c-a9a4-74b9-92ba-20bb885d393e发现P1训练证据/新TEST的真实字节验签晚于TEST/成功封存，P2存储失败裁剪遗失fit曲线且report误称未启动；父核源码后接受，原Task2代理一波定点修复，仅training/report/相关测试，复用既有opaque字节校验和128KiB failure字段，不新框架。修复RED6fail→GREEN6pass；父fresh受影响35pass/7.48s/exit0、Ruff4/mypy4 exit0。同review局部复查关闭P1/P2，未发现可证实新回归。验签仅时点检查，不承诺任意并发跨文件事务；未重复388项全套。
- 唯一人工CPU数值门禁已执行并关闭：exit0，M/ResNet各1step及8TRAIN+8DEV+8strict reload后人工TEST，共2attempt/2complete updates、48forward行。参数1087509/85025；64/34个有梯度tensor均有限，DEV与reload后logits逐元素相同，ResNet8组BN counters=1且buffers保存/恢复和eval不变；临时人工checkpoint当场删除。无密码/私有熵/历史产物/GPU。CPU适配仅进程内device/synchronize，无产品修改；此门禁不可重跑。
- Task1/Task2完成；当前待一次reviewed commit/push和后台代理唯一远端运行。正式科学预算尚未消耗。
