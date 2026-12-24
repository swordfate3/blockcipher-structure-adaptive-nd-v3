# SPECK64 七轮40 epoch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking. Parent alone commits/publishes reviewed paths; workers never commit, connect, install, run science or delegate.

**Goal:** 为一次已授权七轮40-epoch从零拟合接入精确旧TRAIN/DEV重放，交付新TEST及10vs40对照。
**Architecture:** base2e19c1b上只扩展SpeckRecipe精确配方，最小适配已有SpeckReplay为七轮只读数据源。复用原训练循环和runtime；报告及控制文件在本周期archive中，旧产物只读。
**Tech Stack:** Python≥3.12、stdlib静态配置/验收、原PyTorch/NumPy运行；本地仅guarded假数据测试。
**Spec:** `docs/superpowers/specs/2026-12-01-innovation1-speck64-r7-40epoch-design.md`

## Global Constraints

- SPECK64/128 7轮、Δ`0x0000008080000000`、one-pair，模型1087509、表和fixed .5/.5不变。
- 旧9M TRAIN/1M DEV按spec精确pin复用；随机新M/fresh Adam，绝不读旧TEST/weights/optimizer。
- 40epochs/72000updates/400262144forwards/524288newblocks/null0；新262144TEST在持久best重载后。
- native28800s/full32400s，GPU0 exact UUID，fit1/retry0。不得本地科学、安装、额外拟合。
- 主分支、旧worktree/archives/papers和全部无关改动保留；不reset/clean/stash；纯边界接线，不隐改方法。

## Review Focus

1. 非canonical/corrupt owner、pin/metadata或任务不符必须在更新前fail closed（Task1坏源矩阵）。
2. reader不能触达旧TEST/模型，坏源不能fallback采样；新TEST不能越过持久重载（Task1 allowlist+fake生命周期）。
3. epochs40不是10epoch余弦后恒定，也不能继承旧Adam/模型；旧CLI与报告字节不变（Task1 endpoints+运行接线+parity）。
4. 本地控制丢失时，不把missing写0，不阻断已完成结果的saved-only接收，不改window（Task2 synthetic缺证）。
5. 报告缺值/失败不得补成功；既存输出不覆盖、postcommit故障不重试（Task3原publisher回归）。

## 文件职责

Task1仅可修改 `cipher-lab/plugins/cipher_lab_plugins/innovation1/{four_single/{speck_config.py,speck_replay.py,config.py,training.py,report.py},source.py,tests/{test_speck64_r7_40epoch.py,test_four_single_replay.py,test_speck64_single_pair.py}}` 和新config。其中speck_replay.py为新增最小数据模块；source.py仅加一个明确模块；training.py仅选择数据接口/类型，不改变算法。已有cipher/model/runtime/checkpoint/采样文件不可改。
Task2仅archive `{run_control.py,launch_arm.py,retrieve_saved.py,test_helpers.py,helper-report.md}`；复用旧reviewed控制文件，更新40ep身份/估算/数据复用验收，不另造调度器。生产输入pin由父发布后写入。
Task3仅archive `{publish_report.py,test_report.py,renderer-report.md}`；复用原saved-only图/publisher，以新owner+receipt和旧saved owner作明确输入。
父拥有spec/plan/progress/验收记录，三个任务文件不重叠。

### Task 1: 精确40epoch配方和数据重放（一个TDD单元）

**Consumes:** spec固定pin；原 `Pools.bind/activate/train/release_train/test`、`_fit`、`SpeckRuntime`。只读参考warm6的 `speck_replay.py`，不得引入其权重接线。
**Produces:** `SPECK_R7_40EPOCH: SpeckRecipe`、`SpeckPoolSource`、`SpeckReplay`/`SpeckPools` 原reader接口；完整新config通过原CLI check。无 `initialization` 字段。

- [ ] 先运行base guarded聚焦测试。新测试：官方load/check精确40/72000/400262144/524288，资源28800，pin与namespace吻合；近似配置/错run/错root/epochs41/初始化字段拒绝。
- [ ] 观察上述新测试RED。实现新 `SpeckRecipe.pool_source: SpeckPoolSource|None`（默认None）；to_dict仅新配方显示source/shuffle历史namespace、新TESTnamespace。旧to_dict保持逐字节。
- [ ] 增加小人工owner/TRAIN/DEV fixture：reader仅打开这三条路径；owner/raw SHA、元数据、split/round/key协议、旧模型JSON记录、READY及digest验证；验证空/损坏/错误namespace失败且不生成fallback。
- [ ] 观察reader测试RED；实现 `SpeckReplay(recipe,check)`，重放用历史streams/namespace；`SpeckPools`继承既有freshTEST path，只在 `pool_source is not None`选择它。estimate fresh_pool0、test524288、panels仅新TEST；source加入reader，runtime不改。
- [ ] 增加fake端到端生命周期：无旧weights/TEST访问、freshAdam接线仍原样、40DEV最低BCE earliest tie、strict reload再freshTEST；故障不生成TEST；学习率首.001末.0001且10epoch位置未衰减到末值。测试仅人工尺寸与fake runtime/entropy/cipher/optimizer。
- [ ] 报告对新run写复用9M/1M+新M新Adam40轮/新TEST；旧run所有静态check和保存fixture报告byte parity不变。
- [ ] GREEN：完整innovation1 guarded `-m 'not science'`，Ruff、strictmypy、静态零科学CLI/source closure以及7份旧check/报告parity。记录实际命令/RED/GREEN在archive implement-report.md，git diff --check。父独立重测、review后提交。

### Task 2: 最小Git启动与saved-only交付助手

**Consumes:** Task1冻结的release config/source/static+父commit/readback，旧r7owner只读来源；原nativeCLI。
**Produces:** 原 `release_bindings(here)`、`commands(commit,limit)`、`launch()`、retrieve `verify()`接口及单次入口，适配epoch40/重放和新TEST；import绝不联网。

- [ ] 先复制旧reviewed三helpers+tests到本archive，添加synthetic RED：旧owner/panels是reused不是fresh、登记322/ledger320、新块524288、40DEV唯一最低、一致性错漏拒绝。source闭包数量/path hash以Task1实际计算，不猜127。
- [ ] 最小适配身份和语义、保留config exactGitrawbytes/marker-windowSHA/同一validatedwindow snapshot/futurecompletion拒绝/退出分层。基本日志与nativeexit仍原实现，不加scheduler/watchdog/retry/kill/card-switch。
- [ ] 加缺completion模拟：严格原receipt不得制造成功；给父明确saved-only恢复入口复用纯checks（不改原window），接收与及时性分别报告。不追加协议框架。
- [ ] GREEN stdlib unittest/Ruff/commandlength<7600/import只读/完整PYTHONPATH报告import。父测并独立审查；无真实SSH/网络/训练/数据解码。

### Task 3: 保存值对照报告

**Consumes:** 经Task2或显式saved-recovery验收的新owner/receipt、旧r7savedowner，以及本release raw pins；不读NPZ/PT。
**Produces:** `publish_report.py` saved-only deterministic renderer与无覆盖原子发布，新result目录的report.md/index.html/source.json。

- [ ] 先synthetic RED：新旧TRAIN/DEV pins必须相等，新TEST不得是旧digest/ref来源；新40轮/原10轮与独立TEST/非paired限制、所有缺exit必须保持UNKNOWN，不用old10epochaccuracy补新结果。
- [ ] 复用reviewed纯Document/图及publish_atomic，不另写staging算法。输入固定boundedTEXT，不跟随路径；输出含流程图、40DEV曲线、TEST对照图、参数/差分/预算/旧文献不完全对齐限制。
- [ ] 保留publisher既存路径拒绝、stagingownership、目录fsync失败exit2、stdoutNone/双方流None exit3、published retryfalse语义回归；GREEN synthetic tests+纯stdlib实际saved dry render，独立review。

### Task 4: 父验收、唯一发布/正式执行和交付

- [ ] 父核diff/依赖/范围，fresh guarded/Ruff/mypy/干净源码静态check、旧byte parity；独立代码审查无P1/P2后提交唯一新ref、push和exact readback，冻结raw/source每个Gitblob。
- [ ] 启动前才创建新正式window32400s和一次marker；现场host/root/GPU0≥24000MiB/≤30%。Git sync exactcommit→唯一原生CLI；fit1/retry0，不继承历史许可。
- [ ] 启动后actualexperiment agent只读监控≥300s，终态汇报。控制证据消失则如实UNKNOWN；不宣称原因修复，不重启。正常路径自动saved取回，必要时当前交付授权下saved-only恢复。
- [ ] 验收322payload bytes/hash、NPYheaders/metadata、新TEST/持久reload、72000JSONrows/40DEV/计数和各exit；无local scientific decode/evaluate。
- [ ] 新目录原子报告发布，验证HTTP磁盘字节；关闭本fit许可，交付10vs40对照及全部限制。

## Task1 完成记录（发布前父验收）

- 新reader及精确配方已完成；新增source128=原127+speck_replay，原runtime/cipher/model/checkpoint/sampling文件未改。
- 父fresh guarded Innovation1 471passed；Ruff clean；strictmypy100sourcefiles clean。
- 父独立核对34旧CLI输出/270旧保存报告文件逐字节一致。干净src/plugins/tests/configs副本静态check一致，68个fake lifecycle/CLI接线用例通过；无正式本地科学执行。
- 独立code-review 01a23083-5a33-71be-b396-0aab3fa4a803: RELEASE_REVIEW_PASS，无P1/P2。原清单测试只更新6→7，不删/skip原测试。
- 静态峰值产物249102978bytes，panel7602176、ledger73728642。实际nativeCUDA/收敛/科学指标仍待正式单次运行。
- Task2 parent75synthetic tests通过且HELPER_REVIEW_PASS。Task3时钟容差P2已按真实30s验收边界测试修复，独立复审/发布仍在archive记录；不是新科学改动。

## 执行方法与计划自审

用户已确认完整单次方案；按项目指定代理编码/独立审查连续执行，不为方案内部机械小步骤反复请求批准。Task1输出source/static被Task2消费；Task3仅依赖明确saved schema，允许并行prepare，等待实际输入后freeze。Task4由父执行。各任务没有并行可写文件重叠；主源码base与旧产物分离。权限只覆盖本方案Git新ref/SSH/GPU单fit及取回，不授权安装或新科学矩阵。
