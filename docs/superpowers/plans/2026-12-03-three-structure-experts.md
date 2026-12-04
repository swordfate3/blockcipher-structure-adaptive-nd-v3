# Three-structure Experts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在SPECK7/SIMON13/PRESENT7三任务实现3套完整专家、冻结后public13 Top1路由及固定对照，完成一次有界探索。
**Architecture:** 核心表示/模型与专属 `innovation1/structure_experts` 方法分离；复用既有train_stage、update/predict、固定replay、RunStore和CLI。3multitask专家fit后1router fit；所有选择保存后才构造新TEST。
**Tech Stack:** 现有Python≥3.12、PyTorch/NumPy；不安装。原A6000 GPU0/Windows Python313，仅Git源码同步。
**Spec:** `docs/superpowers/specs/2026-12-03-three-structure-experts-design.md`（用户2026-12-04已批准设计及完整周期）。

## Global Constraints
- Worktree `T=/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning`；基线 `03292ebced107e018afcda4bd8a426bb0ca4a269`；保留上一实验计划及主仓无关改动；不新建worktree/过程辅助目录。
- 任务固定SPECK64/128r7Δ0x0000008080000000、SIMON64/128r13Δ0x40、PRESENT64/80r7Δ0xD00000；单pair、对内同key/逐对独立key，MSB0 `[N,1,2,64]`→`[N,1]`。
- 3expert各一次初始化/10epoch/48000更新；router一次初始化/200更新；总更新144200、forward821359899、新real_blocks1572864、null0、retry0。原生wall28800/CPU115200，expert活动各7200/后处理7200，均协作限额。
- 每task旧9M TRAIN按每类原始行前4M为fit、余.5M为router，共8M/1M互斥；旧1M DEV；新TEST262144/task，late gate。旧weights/TEST/其他task二进制不读，不复制旧pool。
- public13是router唯一输入；labels只用于训练层目标；冻结含BN/eval；checkpoint严格原位copy，不第二构造/strict=False/random fallback。
- 参数/优化/对照/成本/权限以Spec为准。人工门禁仅一次4step/78rows，其余测试inert，禁止真实cipher/RNG/KAT/NN更新/GPU；门禁由主控执行。
- 只有主控在最终审查/验证后可一次commit/create-only push；实现代理不Git写/不再派子代理。远端只exact checkout/run；单dispatch，失败/UNKNOWN停报；监控交experiment后台代理。
- 只保留真实源码/配置/测试/本设计/本计划/必要结果；本计划兼进度账本；代理报告留会话，不额外brief/report/manifest/receipt/renderer框架。

## Review Focus
1. 旧池含其他任务/TEST：只核源JSON元数据并读3task TRAIN/DEV；来源改变/压缩炸弹/路径重解析拒绝。
2. 校准TRAIN混进专家或DEV：无重叠原行索引、身份/类平衡、每expert重放完全一致，尾batch保留。
3. 三任务LR与共享BN：u为全局每次更新0..47999，不是每task-cycle重复；冻结后predict不回train或更新BN。
4. 部分fit/保存封存：partial不得TEST，bounded失败记录保留实际曲线/attempted，artifact字节核验在TEST前和成功前。
5. Top1不可导/偷看TEST：soft expected-calibration-BCE训练、最终argmax，所有对照预先保存；TEST策略复用列无重复forward。

## Files and interfaces
令 `C=cipher-lab/src/cipher_lab`，`P=cipher-lab/plugins/cipher_lab_plugins/innovation1`，`X=P/structure_experts`。
- Task1 create `C/representations/experts.py`、`C/models/structure_experts.py`，tests `cipher-lab/tests/test_structure_experts.py`；只窄增已有 `cipher-lab/docs/provenance.json` 条目。
- Task2 create `X/{__init__,config,data}.py`，tests `P/tests/test_structure_experts_{config,data}.py`；不接公共CLI以免未完成package进入closure。
- Task3 create `X/{runtime,routing,training,report}.py`，tests `P/tests/test_structure_experts{,_runtime,_cli}.py`；一个完整 `cipher-lab/configs/innovation1-three-structure-experts.json`；窄改P/{config,application,cli,source}.py、必要slot允许集合与README；旧source计数测试只准确更新闭包数量/必要断言。
- Task4不新增产品源码；主控验收、一次人工门禁、一次发布、后台远端周期及保存结果交付。

### Task 1: 纯公开单pair表示与完整专家/Top1
**Interfaces:** `rotation_channels(bits: Tensor, public: Tensor)->Tensor [N,8,32]`、`nibble_channels(bits,public)->Tensor [N,24,16]`；`WordExpert/RotationExpert/NibbleExpert.forward(bits,public)->[N,1]`；`StructureRouter.forward(public:[13])->scores:[3]`，`probabilities(public)`与稳定`select(public)->int`；`dispatch(experts, index, bits, public)`只调用选中专家，不隐式调用router。W包装复用SpeckResNet；R/S独立全网。
- [ ] 写RED：人工word/onehot对照标量rotation、P(i)参考全64位映射、raw位保留、错误shape/dtype/card；inert graphtrace核stem/head/residual/flatten/rawlogit，W/R/S参数85025/85153/52897；router275参数与stable ties；fakecallcounter证明单专家。
- [ ] 运行 `pytest -q tests/test_structure_experts.py -p no:cacheprovider` 记录预期RED；不得执行真实层/forward/backward/Adam，容许人工表示/CPU构造。
- [ ] 最小实现上述文件，Spec§3公式/BN/Glorot；复用旧图而不改变旧模型；source MIT留原位，提取数学/本地来源记provenance。
- [ ] GREEN同命令、scoped Ruff/mypy；自审import边界，报告准确命令/结果与任何限制，无commit。
- [ ] 主控fresh相关安全测试+独立task-review后标记完成。

### Task 2: 固定配置、静态成本与三池无重叠视图
**Interfaces:** `ExpertsRecipe`（独立窄typed方法，不强行继承四任务固定合法性）、`EXPERIMENT`、`METHOD`、`EXPERTS=('W','R','S')`、`SLOTS=('W-best','R-best','S-best','router-final')`；`official/estimate/learning_rate/validate_launch`纯stdlib；`fit_recipe(recipe,expert)`提供train_stage所需streams/tasks/training(1600×5000×10,dev1M)/optimizer/resources。`ExpertPools(recipe,check).bind()->(dev,pool_evidence)`、`.fit_reader()->replay`，replay `.activate/.train(task,cycle)/release_train`；`.calibration(task)->PairBatch`；TEST用独立迟构造gate，不放源reader。
- [ ] RED测试精确roundtrip/未知/重复/近似字段拒绝、Spec总数，LR endpoints及每task位置不同，路径/GPU/输出拒绝；样例人工源NPZ与小typed seam测试前每类fit、余类校准互斥/总覆盖/索引SHA/digest/三个reader序列相同/任意顺序/尾64；禁止旧weights/TEST/其他task路径打开。
- [ ] 执行 `pytest -q plugins/cipher_lab_plugins/innovation1/tests/test_structure_experts_config.py plugins/cipher_lab_plugins/innovation1/tests/test_structure_experts_data.py -p no:cacheprovider` 观察预期RED。
- [ ] 实现config/data，复用 `_pinned/_array`、PairBatch、FixedPairReplay，不复制旧reader/旧trainer；source pins逐项按Spec；原读取验证实际语义/成员/长度，极限资源不误称OS硬限。
- [ ] GREEN同命令，scoped Ruff/mypy；stdio纯check测试可先直读config，公共CLI留Task3；无科学/旧binary访问/commit。
- [ ] 主控核diff/复用接口与task-review通过。

### Task 3: 生命周期、校准路由、晚TEST及原生CLI/报告
**Execution split:** 在同一任务需求内顺序派3a、3b两位新implementer，各自TDD/审查；不并行写。
- **3a runtime/routing**只写`X/runtime.py`、`X/routing.py`、`P/tests/test_structure_experts_runtime.py`。完成专家构造/优化器/严格原位reload/freeze与router常量目标/一次update/最终reload的可组合接口、纯策略函数。仅inert/手写state与EmptyAdam测试，不跑200真实步。输出明确接口供3b消费，不负责数据生成/源owner/报告/CLI。
- **3b owner/CLI/report**负责Task3剩余文件：`X/training.py`、`X/report.py`、两份owner/CLI测试、正式配置、公共窄接入、README及必要common task-LR callback；可窄扩`X/data.py`增加独立`FreshTests`迟门禁与`encode_test`，不改变已验源reader。消费3a已验收接口；fake闭环检查每阶段调用与计数，禁止绕过runtime独立再写优化器/加载器。输出下述全部时序/保存/失败规则。
**Interfaces:** `ExpertRuntime(recipe, expert, check, *, construction=None)`复用TorchRuntime+prepare/update/predict，三任务，内部SLOT=M-best与外部slot显式映射；`checkpoint_identity(source,pools,*,epoch,score)`、`checkpoint(SLOT,metadata)`、`reload_live(raw,metadata)`、`freeze()->dict`、`assert_frozen()->None`、`optimizer_evidence()/observation()`。绑定全部3源/view与明确spec；freeze状态为checkpoint-loaded参数/BN全部byte digest。
`RouterRuntime(recipe,check,*,construction=None)`仅MLP/optimizer；`update(costs,resources)->float`正好3卡forward，caller扣optimizer_updates；`checkpoint_identity(source,pools,experts,calibration,*,step)`、`checkpoint(metadata)`、`reload_live(raw,metadata)->dict`严格最终身份/原位copy；`choices(resources)->dict[str,int]`在reload之后消费3次forward，只调一次并缓存供owner保存；`release()`。继承/复用codec/绑定工具，不复制解码器。
`routing.py`：`calibration_objective(scores:[3,3],costs:[3,3])->scalar Tensor`常量成本显式detach/finite；`choose_policies(dev_scores,learned)->dict[str,dict[str,int]]`（always_W/R/S、best_single、fixed、dev_lookup、learned；稳定ties）；`summarize_policies(matrix,policies)->dict`仅聚合保存metrics，无前向/标签生成/报告。
`execute(recipe,store,resources)`唯一owner；`report.render(saved)`返回原3文件，失败也只读有证据前缀。
- [ ] RED fake闭环：3fits×3tasks、各最早best/完整10epoch、原位3reload/freeze→3×3校准→router200/finalreload→冻结选择保存→新TEST每task三列一次；计数144200/821359899/1572864与缩小seam对应；发生错源/模型/预算/部分fit/坏reload/坏字节/写失败/非有限值时TEST不得构造、owner不得误SUCCEEDED。inert BN/optimizer参数签名和freeze state不变。
- [ ] RED subprocess静态check拒绝science/RNG/机器/网络/写；fake native CLI含wall起点/单method/source closure/4slots/report/exit；saved-only HTML方法图＋曲线＋3×3矩阵、转义、缺数据不填0；所有命令只新入口实装后文档化。
- [ ] 实现runtime/routing/training，复用train_stage：加最小向后兼容可选`lr_at_task: Callable[[int,int],float] | None = None`，循环按任务序号计算真实LR与ledger，`u=cycle*3+task_index`；旧`lr_at`及未传新callback的旧路径保持不变，不复制更新/遍历。共享SLOT的类型duck视图不绕过静态严格解析。
- [ ] 数据TEST gate只在所有best/源/opaque artifacts/router/选择验证并snapshot后创建；真实oracles和private token只在该factory import/调用。来源dataset与本轮namespace区分；3TEST包含FP64三列logits并identity绑定选择。freeze/buffers不变在calibration及TEST后核。
- [ ] calibration评分的BCE只在owner通过校准labels汇总，router正好200次3cardforward+一次reload后3cardforward，禁止额外前向诊断；策略从已有DEV/TEST列汇总。report保存actual矩阵/阈值判据/互补不足与限界，不把偏好判据写显著性。
- [ ] 接现有load_config/official/estimate/应用/CLI/RunStore slot/source closure，仅明确新method/4slots；旧路径行为不变。必要修改common train_stage的callback独立回归旧调用不变。完整配置与README、关闭窗口/科学flag语义准确。
- [ ] GREEN聚焦新tests+旧speck_compare安全tests、scoped Ruff/mypy；主控fresh目标回归+独立task-review与whole-branch审查。代理不执行人工门禁。

### Task 4: 验证、发布、单次远端周期及交付
- [ ] 主控核实际diff/依赖/范围外修改，fresh相关安全pytest、scoped Ruff/mypy与diffcheck；临时纯源码copy一次check/假native闭环（测试结束精确清理）。不重复已有scientific tests，不访问旧PT/NPZ。
- [ ] 准备并由主控**仅一次**运行Spec§7人工CPU门禁：3experts×(8TRAIN+8DEV+8reloadTEST)=72rows/3steps，router3TRAIN+3reload=6rows/1step，共78rows/4steps；失败停报不追加。权重临时bytes/文件立即清理。
- [ ] 独立whole-branch审查后主控一次stage精确文件、command-scoped身份commit、origin SSH create-only新ref `release/innovation1-three-structure-experts-20261203` push；保护上一计划现有改动不混commit，不merge主仓。
- [ ] 后台experiment代理：Git exact同步到Spec新root，不sourceSCP；查固定host/GPU/池可用、stdout/stderr/native.exit。最多1启动脚本/1dispatch，失败或UNKNOWN不补派发。native monitor~4分钟仅只读，无perquery文件/额外probe，必要取消仅本任务PID；用`$global:LASTEXITCODE`保存原生exit。
- [ ] 正常结束或失败取回本次实际data/models/result+必要日志，主控核saved JSON/源码身份/不透明bytes SHA/计数/exit；不读PT/NPZ，不前向/重算。保留partial；missingexit=UNKNOWN。
- [ ] 原生3报告原字节交付到`/workspace/result/<run>/`，HTTP200/exactbyte；browserQA有则实际验证，否则标明未做；更新本计划结果/消耗/偏差/关闭窗口。

## Execution environment and verification commands
从 `T/cipher-lab`，所有代理设置：
`PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`。
`PY=/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12`；`SITE=/workspace/blockcipher-structure-adaptive-nd-v3/.venv/lib/python3.12/site-packages`；`PYTHONPATH=$SITE:src:plugins:tests`。
Tests: `$PY -m pytest -q <具名files> -p plugin_isolation -m 'not science' -p no:cacheprovider`，不bare全库collect（会触发未授权旧science/子进程）。
Ruff: `RAYON_NUM_THREADS=1 /workspace/blockcipher-structure-adaptive-nd-v3/.venv/bin/ruff check <files>`。
Mypy: `$PY -m mypy --strict --follow-imports=silent --cache-dir=<仅临时目录> <files>`，结束移除自己cache；不得安装或改环境。测试临时产物自动清理；命令/失败/修复回会话和本计划，不额外永久日志树。

## Preflight / progress ledger
- Authorization: 用户已批准设计及本完整固定周期；2026-12-04开始实施。原先SPECK两fit窗口仍关闭。
- Isolation: 已核Git dir≠common dir、无superproject，当前既有linked worktree detached `03292eb...`；不新建隔离区。
- Ruling: 用户完整周期批准覆盖按本计划逐task委派；不在每个工程阶段重复询问。使用唯一计划记录进度，不建SDD workspace/brief/report；代理不commit，最终主控仅一次发布——服从用户轻量文件与一次发布限制。

|检查|产出→消费/内部一致性|发现/裁决|
|---|---|---|
|Task1内部|纯表示/三个完整模型/router→inert测试|公式/参数/接口一致；只允许CPU构造/人工表示，无数值训练|
|Task2内部|独立recipe+源reader→view/replay|新recipe不借旧90/10校验；固定8M/1M校准，源9M保持身份|
|Task3内部|3a runtime/routing→3b owner/report/CLI|顺序独立验收；3a不碰3b文件，3b不复刻codec/优化器；ledger LR为全局u LR|
|3a↔3b|严格checkpoint/freeze/calibration/router接口→owner|3a完成后将实际签名补本计划；C为冻结常量，owner记forward/updates费用|
|Task4内部|验收→发布→单次dispatch→取回|只主控执行78row门禁；失败不以剩余额度补跑|
|1↔3|forward(bits,public)/router scores/select→runtime|3single-card调用=3rows；dispatch消费已算index避免重复routerforward|
|2↔3|recipe/fit_recipe/pools→train_stage|分离源namespace与新TESTnamespace；fits顺序/游标独立|
|1↔2|结构参数/source→纯stdlibconfig|config不import Torch表示模块；model_spec用静态小字典|
|3↔4|4slots/native3报告/counts→验证/远端|无新增remote框架；原生source闭包实际扩展计数，旧测试只更新expected|
|2↔4|源pins/路径/GPU→远端预检|缺池即停，不自动新采样；不前置SSH到工程验证中|

### 实际进度
- [x] Design批准；builder check：nothing important left。
- [x] 计划自审与preflight；授权/文件最小性裁决已记。
- 基线主控fresh：`tests/test_speck_resnet.py`＋四份`test_speck_compare*`安全测试，82项，exit0；默认`not science`与plugin_isolation保持启用，未执行数值门禁。
- Task1 implementer：`01a23e6a-06aa-74b9-92ba-20f1f94efe7d`；3核心新文件＋provenance。主控fresh160安全测试exit0；reviewer `01a23e75-c27c-74b9-92ba-20f234a1dd2b`静态spec符合，发现P2：训练态N=1先修改卷积BN再在Dense BN失败。
- Task1 fix round1/5进行中：主控从BN源码确认计数在验证前递增；不改变旧SpeckResNet，在新expert入口提前拒绝train N<2，eval N=1保留。覆盖inert/毒化leaf测试，不运行真实NN。
- Task1: fix round1/5（1 addressed, 0 open）：前置singleton训练拒绝；主控fresh166passed/0.40s，scoped Ruff/mypy3files通过；reviewer复审ADDRESSED/spec符合/quality无回归。Task1 complete（基线03292eb工作树diff，未commit；review clean）。
- [x] Task1实现/审查。
- Task2 implementer `01a23e84-ead0-74b9-92ba-20f8c6a4816a`交付；主控fresh73passed/4.17s，Ruff/mypy5files通过，门禁消耗0。reviewer `01a23e9d-f811-74b9-92ba-20fac1c8599f`发现两P2：全尺寸fixture JSON可进formal parse、tasks可变list可破坏namespace重放绑定。主控纯stdlib复现两项True/list，无science。
- Task2 fix round1/5进行中：fixture至少一项行数严格缩小＋恢复后严格同类型默认dataclass相等，保留canonical拒bool等逻辑；只改config与config测试。
- Task2: fix round1/5（2 addressed, 0 open）；主控fresh75passed/4.21s，改动2files Ruff/mypy通过，reviewer两项ADDRESSED/spec+quality通过。Task2 complete（基线03292eb工作树diff，未commit；review clean）。
- [x] Task2实现/审查。
- Ruling: Task3拆成顺序3a runtime/routing与3b owner/CLI/report独立工程门禁——职责可独立否决，降低一次大diff风险；不改变方法/预算/文件集合，代价是一份额外task审查，过程仍仅本计划。
- Task3a implementer `01a23ea7-cf1d-74b9-92ba-20fd9955fc67`交付runtime/routing+inert tests。主控fresh108passed/1.37s，Ruff/mypy3files通过；reviewer `01a23ec1-161b-74b9-92ba-20febb340628`审查中；门禁0。实际API按Task3 Interfaces，freeze proof含完整identity及checkpoint/state SHA；router costs推荐同一个FP64 Tensor用于update和checkpoint identity。
- Task3a reviewer发现P2：校准detach别名/可降精度、reload后freeze前可update；从代码确认入口允许两路径。fix round1/5仅定点修复为FP64独立snapshot、reload即关闭update。
- Ruling: 审查所称“CPU固定seed构造消耗RNG违反inert权限”不成立——委派明确允许CPU构造，禁的是私有熵/真实NN计算；可把重复seed覆盖改无随机spy减少冗余，真实inventory已有Task1。此裁决不扩大门禁或正式初始化许可。
- Task3a: fix round1/5（2 addressed, 0 open），CPU构造权限误判已由reviewer更正；重复inventory改spy。主控fresh118passed/1.44s，3a原scoped静态检查通过，implementer改后Ruff/mypy3files通过；reviewer规格/质量通过。Task3a complete（未commit；review clean）。成本Tensor入口现强制FP64[3,3]独立snapshot，checkpoint列表可构造成FP64；owner应复用同一FP64成本数值。
- [x] Task3a runtime/routing实现/审查。
- Task3b implementer `01a23ece-be88-74b9-92ba-2101dcde83d6`交付owner/晚TEST/CLI/saved-only报告/task-LR callback；原报告611safe不含four_single_replay。主控fresh532pass/1fail（旧配置清单缺上轮compare和本new），原代理仅补两names保留exactset，focused48pass。
- 主控fresh16具名file扩大回归655passed/79.40s；20sourcefiles Ruff/strictmypy通过（排除config.py、test_four_single_replay.py两既有I001，全范围未称clean；新增片段不引入科学依赖）。一次临时干净源码507files：静态拒science/entropy/probe/network/write check＋fake native CLI共2passed/1.74s，副本已移除，无science。
- Task3b reviewer `01a23efc-e245-74b9-92ba-210242e28123`首审4项P2：失败仍带TEST趋势、末次fit快照/冻结后factory/成功封存前预算检查空档、历史成本未列、坏artifact使已封存失败JSON报告不可达。主控读实际调用链确认；fix round1/5修复同四项，覆盖假时钟/损坏bytes/去重历史JSON，仍无science。
- Ruling: 失败报告只可由已验owner的终态失败JSON前缀渲染，显式标artifact FAILED、无TEST结论、非零退出；不放宽成功路径字节核验、不恢复坏数据读取——满足partial证据交付且不假装完整性通过，代价是需单独回归新method特例。
- Task3b fix round1/5（3 addressed, 1 open；基线03292eb工作树diff）：主控fresh345passed/68.72s，7files Ruff/mypy通过；复审TEST封存/预算/历史成本ADDRESSED，失败报告尚缺RunStore.read_model先封存HASH_MISMATCH路径。主控核artifacts.py/read_model与owner调用链确认，round2仅cli失败prefix＋native假损坏checkpoint回归，不改RunStore/runtime。
- Task3b fix round2/5（1 addressed, 0 open；未commit）：checkpoint首次读取HASH_MISMATCH/READ_FAILED/SIZE_LIMIT仅在新method sealed FAILED及两个精确reload位置保留JSONprefix报告。实现者RED1/10→GREEN1/51，四CLI128pass；reviewer原P2 ADDRESSED/spec+quality通过。主控fresh20具名file829passed/114.29s、diffcheck通过。Task3b complete（review clean）。
- [x] Task3b owner/CLI/report实现/审查。
- Task4开始整体验收，whole-branch reviewer `01a23f41-5974-74b9-92ba-210ebae2bc49`（`subopenai/sol:high`）审查基线03292eb至当前全部diff；人工78-row门禁脚本仅prepared＋AST语法验证，无执行；发布/SSH/GPU尚未执行。
- 主控fresh最终20files Ruff、22files strictmypy通过；38份既有innovation1配置逐字节同HEAD，仅本轮1newconfig。上一实验计划SHA保持`3df63bbb746cf3657d1f9eaa9bfb6063906cbcbb29a563c9c0e517f512ab75a5`。主仓index仍为历史`b941d4d6...`，未写主仓/任务Gitindex。
- Whole-branch reviewer首审：P1 TEST factory前未回读run.json选择快照；P2 router同步后末次检查可少记completed；P2 fixture TEST尺寸不符合Provider整块约定。主控沿snapshot/_stream、Meter.complete不检查时间、Provider.panel原循环确认，统一单次修复wave，之后一次scoped复审。
- Ruling: 保持router optimizer费用由owner扣账，调整同步后检查位置/明确完成证据，不把科学更新重复计账；TEST选择核验归专属owner，复用既有流式byte/schema工具，不从CLI反向依赖或新增验证框架——修复跨接口缺口而不改正式方法，代价是补相邻生命周期回归。
- Whole-review single fix-wave完成：reviewer三项ADDRESSED，规格/质量在限定复审通过，无新增P0–P2；主控fresh20具名files841passed/117.61s、7files Ruff/strictmypy、diffcheck通过。无第二修复wave/parked项。
- Whole-review未核现场池/Windows/CUDA/时耗/RSS与78row/科学效果/发布交付；这些按Task4实际证据核，非静态科学通过。
- 人工CPU门禁先登记ATTEMPTED、后唯一命令exit0/PASSED并CLOSED：attempted=completed=4step/78rows，无剩余额度复用。W/R/S各34参数张量有有限非零梯度、8组BN各仅更新1次；三个checkpoint严格原位copy/优化器身份和值不回退，eval输出逐值相同，全部冻结state SHA通过。参数85025/85153/52897，router275及4梯度张量通过。
- 门禁3expert复用真实runtime的CPU transport；router为独立单step人工数值/codec验证，正式200步设置未改。仅人工bits/label/C，无实际cipher/私有熵/旧binary；权重均内存bytes，临时权重文件0；进程结束即释放。此门禁不证明CUDA/密码正确性或科学效果。
- 发布前source/ref检查：新ref本地不存在；首次`show-ref --verify`无`--quiet`返回128（无修改），已用`--quiet --verify`确认absent1。继续一次精确stage/commit/create-onlypush；旧plan不stage。
- [ ] Task4验收/门禁/发布/远端/取回/关闭。
