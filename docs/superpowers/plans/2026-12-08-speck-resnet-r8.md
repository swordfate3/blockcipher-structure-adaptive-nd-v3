# SPECK r8 ResNet Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 一次10epoch SPECK64/128r8原始单对ResNet，复用旧面板不重训M。
**Architecture:** 既有arx_pairs配置/CLI/训练和SpnSavedPanels有限扩展，原WordResNet/Adam/train_step/checkpoint生命周期不改。报告复用现有函数；唯一远端owner执行已批准周期。
**Tech Stack:** Python≥3.12、NumPy、PyTorch、pytest/Ruff/mypy；远端已有Windows/Python3.13。
**Spec:** `docs/superpowers/specs/2026-12-08-speck-resnet-r8-design.md`（本轮用户批准A与执行权限后的短设计记录）。

## Global Constraints
- 唯一fit/10epochs/retry0；9M/1M/262144、batch5000/eval512、18000updates/100262144forward rows/real0/null0，init26111741/sample26111742/shuffle26111743。
- same WordResNet2/85025、全raw64MSB0、无秘密/XOR/backstep/旧权重，严格原对象全state重载/freeze后lateTEST，最低DEV BCE/earliest tie。
- 工程仅具名fake/static，禁止真实NN/cipher/私有熵/GPU/RSS/历史binary解码、裸pytest/旧sciencegate；不改旧测试或mark；不安装。
- 不新增Config字段、readerclass/executor/registry；共享decode_panel，不复制网络/训练/renderer；旧method/TASKS不变。
- 仅既有linked worktree，保存dirty/HEAD/index；parent独占commit-tree/push/SSH/native/取回。代理不得派子代理、不得Git改写。

## Review Focus
- 源schema1 TEST含opaque logits，不能误解码或用于新评分；数据摘要/shape/标签均衡/DEV时序必须验证（Task1人工archive测试）。
- 旧SPECKr7/r8/差分/namespace易混淆：固定JSON+panelpins、任务轮数/差分、metadata全等（Task1负例）。
- 源目的父子/相等/ID alias及Windows reparse必须claim前拒绝，不牵入无关A/M/K（Task1fake路径/访问追踪）。
- method漏派发会生成密码数据或构造4word模型：assert原85025/4channels/domain0/real0/source closure（Task1fake CLI）。
- 新报告不能把M当ResNet或把DBitNet最佳DEV当TEST；源缺项UNKNOWN（Task1saved renderer测试）。

### Task 1: 有限SPECKr8接入及可移植测试（唯一实现任务）
**Files:** Modify `cipher-lab/plugins/cipher_lab_plugins/arx_pairs/{config,application,training,saved_spn}.py`、`cipher-lab/plugins/cipher_lab_plugins/innovation1/report.py`、`cipher-lab/README.md`; Create `cipher-lab/configs/resnet-speck-r8-matched.json`、`cipher-lab/tests/test_speck_resnet_pairs.py`。
**Interfaces:** `Config/parse/modes/tasks/to_dict`增加SPECK_RESNET_METHOD，无字段；`SpnSavedPanels.bind(...)/panel(split)`继续相同签名/输出，新增窄SPECK路径复用schema1 decoder；application dispatch/source closure、training构造/graph/domain、render_spn_resnet_pairs条件分支；原公共接口不变。
- [ ] RED：新method静态解析、仅SPECKr8固定Δ、非目标字段/非法组合拒绝，旧methods不变。
- [ ] RED：人工schema1源JSON/NPZ绑定/三split/ref/digest/opaque logits；sourcepin/任务/metadata/shape/不平衡/DEV顺序/tamper/alias/reparse负例；只打开所需JSON且TEST延迟。
- [ ] 最小实现以上支持。源真实公开JSON可以读/复制到workspace作为parent核查，但永久测试须自给人工fixture、无历史绝对路径或ignored evidence依赖。
- [ ] fake NN/CLI证明单模型/optimizer、2epoch人工缩放4updates/完整计数、真实控制流DEV选模strict originalreload freeze lateTEST、零采样和历史权重读取；报告测试方法/M基线/曲线/UNKNOWN与旧分支。
- [ ] GREEN：具名safe suites（plugin_isolation/-m not science）、Ruff、strict mypy，保存RED/GREEN及命令日志，自审范围/diff；无commit/push，报告给parent。

### Task 2: Parent审查与fresh工程验收
- [ ] 精确opening→actualdiff/snapshot；task reviewer Spec+Quality，再whole-delta reviewer；必要fix走原实现代理。
- [ ] parent具名safe suites、Ruff/strictmypy，干净555±源码文件字节闭包/静态CLI/fake闭环；实际pinned源公开JSON bind只读验收（不binarydecode）。
- [ ] 核对参数图与职责方向，确认数值路径未变所以不新增CPU训练gate；冻结精确releasepaths与configSHA。

### Task 3: Parent发布、单owner执行、saved-only交付
- [ ] 独立index以d1b9a3a1907302814aefe6430bc4a2ea861d2616为base提交精确本轮paths，保留actualHEAD/双index；新release ref，最多4push。
- [ ] 单experiment owner复用既有成功控制模板，最多4fetch；远端只读源JSON/3panel SHA与新root，freshGPU0准入、保存初始PID父链；一次前台nativeCLI，立即actualLASTEXITCODE。
- [ ] native终态/完整manifest COUNT/hash等值取回原始件，parent JSON/Git/SHA验收；owned processes absent；原输入不重解码/不evaluate。
- [ ] 保存结果报告/流程图/曲线及同条件边界，HTTP200/字节一致后交付；更新ledger/terminal并关闭全部权限。不自动发布终态文档。

## Parent self-review
Task1提供所有产品行为；Task2消费同一actualdiff/报告，不重复数值；Task3消费已审精确release及唯一sourcepins。无相互写冲突。研究权限来自用户当轮“是”，不是计划自授。平台native未知即停，不为补证据重训。项目规则覆盖通用skill的裸suite、自动安装/commit/清理指示。
