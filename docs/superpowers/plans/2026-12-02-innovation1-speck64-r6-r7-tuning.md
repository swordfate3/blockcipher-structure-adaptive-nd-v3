# SPECK64 r6→r7 微调筛选 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从同一个已训练r6 best出发，以3LR→3优化器/衰减→1最终fit回答7轮微调配方能否改善，完成唯一新TEST和保存交付。

**Architecture:** 新增有限typed配方、r6身份/权重加载、fit局部数据与runtime、固定科学控制器和只读报告。复用原train_stage和FP32 update，唯一公共训练改动为可选纯LR回调；CLI仅分派。远程只有Git同步、一次native CLI、取回，不承载科学决策。

**Tech Stack:** 现有Python≥3.12 / PyTorch / NumPy；stdlib静态check与报告；现有pytest/Ruff/strict mypy，无安装。

**Spec:** `docs/superpowers/specs/2026-12-02-innovation1-speck64-r6-r7-tuning-design.md`（258行批准设计）；用户在完整范围后回复“允许”。设计原始SHA `2fb2938663b28e9fb0be0e52e161dd44666faf7d32db2f708fa15244e5ecf41b` 保留，不改历史待确认措辞；本plan及authorization记录后续批准。

## Global Constraints

- 基线 `fcbedff95eec608d25c470a9569fdf24e9dc1536`；仅新隔离worktree开发；dirty main/index/其他refs/旧产物不变。不reset/clean/stash或删除历史。
- 公开缩减轮SPECK64/128，目标严格7轮；唯一固定Δ `(0x80,0x80000000)`，packed `0x0000008080000000`；单密文对一个decision；不多pair、不多差分。
- 原M，1,087,509参数，C0/C1/XOR，公开表及所有前向不变，word/nibble固定0.5/0.5。没有key/轮key/真实状态/教师注入。
- 同一已接受7轮9M TRAIN+1M DEV固定池；每pair独立私有128-bit key、pair内共key；两类都真实加密。源pins精确取spec§4，不生成新TRAIN/DEV。
- batch5000，1800updates/epoch，accumulation1；FP32、mean BCEWithLogits，AMP/TF32/cudnn_benchmark=false；clip norm1.0；betas(.9,.999)，eps1e-8；其余正则0。
- 固定3LR `1e-4/3e-4/1e-3` 各6ep，再按所选LR做AMSGrad/AdamW-mild/strong各6ep；剂量表按spec§5.2，不动态改canonical JSON。普通Adam对照复用已有同LR筛选结果。
- 在全部6筛选中按最低完整DEV BCE strict `<`选配方；fit内精确tie保留最早，跨fit精确tie按固定顺序。最终从原r6best+新optimizer重fit16ep，不继承筛选权重或moments。
- `lr(u)=peak*[0.1+0.45*(1+cos(pi*u/28799))]`；筛选u0..10799，最终0..28799。同一16ep日程前缀，局部shuffle从epoch0重置；无warmup/early-stop/restart/plateau。
- 源是schema2 / family `speck64-curriculum-M` / slot `M-r6-best`，不是schema1 warm6；源owner146598B/SHA `41a0419892287c5257f998d48308a83446b8164cd39e099ace6a516a5863e2bc`，checkpoint4421741B/SHA `8b04ae0dcc9af2ec51c69a9051c98a47aeb2d625d7e3c8c2c9187a06651159bd`。
- 每fit严格源核验→一个CPU模型schema→完整strict state load→device→fresh optimizer(empty state/step0)→首次forward。最多7模型/7源load/7optimizer；最终best原位reload，不额外构造模型。
- 参数组：requires_grad且ndim>=2的组使用对应wd；ndim<=1组wd0；冻结参数排除；所有候选同名同序覆盖且互斥。grad=None由PyTorch原语处理。记录实际class/defaults/groups/foreach/fused/torch版本。
- 六筛选无TEST生成/读取/评分；只有配方冻结、最终16ep完成、persisted best strict live reload后一次新262144pair TEST。尝试前消耗全局TEST gate，失败无新面板。
- 全局一个Meter/RunStore，7fit/52ep/93600updates/468000000TRAIN/52000000DEV/262144TEST/520262144forwards/524288新加密块/null0，retry0；预计416ledger+7best+1TEST=424payload，不冒充实际库存。
- native全局28800s；单筛选3300s；最终9600s含TEST/save；每screen前remaining≥13200s，final前≥9900s。不足STOPPED/INSUFFICIENT_REMAINING；单项/总检查协作式非OS硬杀；拟定远程完整window32400s。
- 仅host DESKTOP-BBLPACJ / alias lxy-a6000 / `C:\Python313\python.exe` / GPU0 `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`；free≥24000MiB/util≤30%，无换卡/驱逐/安装。
- 本地工程仅人工fixtures；真实cipher/私有熵/NN forward/backward/optimizer/CUDA/RSS科学调用均0；使用plugin_isolation守卫。无独立evaluate/KAT/benchmark/额外seed/fit。
- 编码者不派子agent、不commit/push/SSH/network/安装；父做验收及唯一最终release。本地临时测试可写本任务scratch；不得写其他任务/历史位置。
- 取回只做raw SHA、JSON、ZIP/NPY headers/metadata及来源/退出核验；禁止load实际权重/数组、rescore、重生标签或前向。缺exit=UNKNOWN，各层exit独立。
- 不复用有已知race的旧backup recovery sealer。native报告只读saved；新发布保留原子提交后fsync/receipt失败非重试语义。报告保留本ledger全部Ruling原顺序及cost。

## Review Focus

1. r6来源内部metadata与r7新身份混淆：Task2测试不同slot/family/task/upstream/source/dtype/table拒绝，且optimizer/forward从未发生。
2. 多fit共享reader/RNG导致顺序漂移：Task2测试新reader局部cycle0、相同batch digest与DEV，异常不进入TEST。
3. best文件替换成功但owner登记失败：Task3测试先清空best持久化、确认registration后才公开候选；保留已付counts与未知best。
4. 半个DEV、NaN/pending位置使失败owner不可序列化：Task3测试完整DEV audit后发布，失败恢复整个last committed summary，不清除实际Meter损耗。
5. transport/receipt校验后字节变化或postcommit异常：Task4使用同一不可变验证快照贯穿publication； mutation不出成功receipt，已提交后不删除/重试。

## File map / shared interfaces

所有新增科学模块位于 `cipher-lab/plugins/cipher_lab_plugins/innovation1/four_single/`：
- `speck_tuning_config.py`：stdlib有限typed配方、来源pins、静态估算、fit视图、LR函数、launch校验；不IO/训练/授权。
- `speck_tuning_weights.py`：只读验证r6 owner/raw checkpoint、重建原精确metadata，返回source证据；使用既有strict codec；不训练/TEST。
- `speck_tuning_data.py`：只读r7 replay、每fit reset、唯一fresh TEST provider与编码；不选模。
- `speck_tuning_runtime.py`：一fit CPU strict load后device/fresh optimizer、参数分组、实际optimizer证据与原位best reload；复用update/forward，不读owner/配置文件。
- `speck_tuning.py`：固定3+3+1科学顺序、完整DEV选模、计数、deadline、best注册、唯一TEST。
- `speck_tuning_report.py`：只读saved summary→MD/HTML/JSON与内联SVG，不load科学binary。
- 既有 `four_single/training.py`：仅给`train_stage(..., lr_at: Callable[[int], float] | None=None)`窄seam；默认旧learning_rate完全不变。
- 既有config/CLI/application/source：精确分派/claim slots/source闭包，不放入专属算法。
- archive交付工具由Task4拥有，不能改旧archive。

### Typed config contract

`FitSpec` frozen dataclass：`key: str`, `optimizer: Optimizer`, `epochs: int`, `horizon_epochs: int=16`；`checkpoint_slot`属性为`M-<key>-best`；`to_dict()->dict[str,Any]`。
`SpeckTuningRecipe(FourSingleRecipe)`：总training.epochs=16、资源28800s、r7 tasks、skinny_source=None、r7 pool_source、r6 weight_source、正式method/run_id/root/namespace按spec§9.1。
`TUNING`唯一正式配方；`LR_CANDIDATES: tuple[FitSpec,...]`固定前三项；`optimizer_candidates(peak: float)->tuple[FitSpec,...]`固定后三项；`final_fit(winner: FitSpec)->FitSpec`只改key/epochs；`fit_recipe(recipe, fit)->TuningFitRecipe` private SpeckRecipe视图（历史r7 namespace、实际optimizer、6/16epochs）；其streams.optimizer必须真实匹配fit。
`learning_rate(fit: FitSpec, cycle: int, *, batches_per_epoch: int=1800)->float`同16ep日程，严格cycle合法。
`official(recipe, run_id)`/`validate_launch(root,gpu_uuid,*,recipe=TUNING)`精确白名单；`estimate(recipe)->dict[str,int]`按实际epoch flush。
Task2接口可在保持职责下选择方法签名，但必须在其report记录准确接口给Task3；不得由Task3猜接口。控制器不得依赖data/weights私有字段。

## Validation environment

令B=`/workspace/blockcipher-structure-adaptive-nd-v3`，T=`/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning`，A=`/workspace/git-archives/blockcipher-structure-adaptive-nd-v3/speck64-r6-r7-tuning-20261202`。
PY=`B/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12`；site=`B/.venv/lib/python3.12/site-packages`；Ruff=`B/.venv/bin/ruff`。无安装/依赖同步。
所有pytest cwd=T/cipher-lab，`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=T/cipher-lab/src:T/cipher-lab/plugins:T/cipher-lab/tests:site`，OMP/OPENBLAS/MKL/NUMEXPR/RAYON线程1，`taskset -c 0,1`。
Focused/full命令：`PY -B -m pytest -q -o addopts= -p plugin_isolation -m 'not science' -p no:cacheprovider <test path>`；full仅`plugins/cipher_lab_plugins/innovation1/tests`，不扩展到未授权core science。
Ruff：`ruff check --no-cache --isolated --no-respect-gitignore --target-version py312 --select E,F,I,UP --ignore E501 <owned files>`；strict mypy `PY -B -m mypy --strict --follow-imports=silent --cache-dir=/dev/null <owned files>`，同PYTHONPATH。
首个baseline协作tool120s超时，仅已输出70%不能称PASS；未见exit。独立第二次baseline在后台完成：513passed/139.52s/exit0，日志A/baseline-guarded2.{log,exit}，无科学。

---

### Task 1: 有限配方与唯一LR公共seam

**Files:** Create `four_single/speck_tuning_config.py`、`configs/innovation1-speck64-r6-r7-tuning.json`、`tests/test_speck64_tuning_config.py`；Modify `four_single/training.py`的train_stage签名与一处lr选择；`innovation1/config.py`仅import TUNING并加exact tuple；`tests/test_four_single_replay.py`仅精确inventory加新JSON。路径前缀见file map。公共loader精确注册移入本task使全套测试可绿，CLI/application仍Task3。

**Interfaces:** produces上述typed config contract及train_stage `lr_at`；consumes现有Optimizer/Training/Resources、SpeckRecipe/ARCHITECTURE、train_stage。

- [ ] Step1 RED：测试有限12个身份及3+3+1顺序、错误peak/epoch/bool/NaN拒绝；assert streams.optimizer与实际JSON的amsgrad/wd/LR一致；literal u0=peak，u28799=.1peak，u10799≈.722peak；逐点验证6ep消耗为16ep前缀、每fit重置。人工train_stage验证callback给runtime/ledger相同LR、默认旧LR未变。新estimate断言93600/520262144/524288/416/424。canonical配置变更不能成为隐式默认。
- [ ] Step2 Run focused guarded pytest，保存预期缺功能失败与退出；不得先写实现。
- [ ] Step3 实现typed配置、有限剂量表/源pin、actual optimizer streams；pure LR seam默认不变；生成完整JSON。foreach/fused固定None且显式序列化，非搜索开关。拒绝未登记fit身份；fixture只允许直接缩geometry，official始终exact。
- [ ] Step4 Run focused、Ruff、strict mypy和一次完整guarded innovation1 suite；TDD日志落本task scratch，报告所有非PASS。
- [ ] Step5 自审所有owned diff，写task report与接口；不commit，父保存diff/review后再继续。

### Task 2: 严格r6来源、fit局部replay与fresh optimizer

**Files:** Create `four_single/speck_tuning_weights.py`、`speck_tuning_data.py`、`speck_tuning_runtime.py`；tests `test_speck64_tuning_weights.py`、`test_speck64_tuning_data.py`、`test_speck64_tuning_runtime.py`。不得改Task1或既有runtime/model/codec；必要接口问题先报告给父。

**Interfaces:** consumes Task1 FitSpec/TUNING/fit_recipe与既有SpeckReplay/load_state/load_live_state/TorchRuntime.update；produces source验证结果（raw bytes+精确metadata+compact evidence）、每fit新reader协议（bind/activate/train/release_train）、全局TEST gate与新schema2编码、`TuningRuntime`训练兼容协议（metadata/prepare/update/predict/routes/read_tables/checkpoint/reload_live/release）及actual optimizer证据。runtime构造参数必须显式接收source raw/metadata，不在runtime读owner或secret。

- [ ] Step1 RED：人工完整curriculum源owner/schema2 checkpoint，验证r6minimum epoch6/10800/46800及stage-end72000、登记和persisted proof；mutate upstream/source/metadata/geometry/dtype/keys/nonfinite/fixed buffer逐一拒绝，load全部通过前无copy/optimizer/forward。拒绝错误r6 schema1/M-best，绝不读取历史TEST或其他binary。支持人工路径与pins仅直接fixture，不放宽official。
- [ ] Step2 RED：两个新fit reader都从cycle0开始、相同输入生成相同digest，局部shuffle不跨fit；read allowlist只有r7 owner/TRAIN/DEV及r6 owner/best。screens poison freshTEST，唯一gate consume-before-attempt，失败也不可再次调用。
- [ ] Step3 RED：人工model/optimizer证明全部state覆盖后device再constructor；同名组覆盖互斥、ndim<=1 wd0、frozen排除；实际Adam/AMSGrad/AdamW constructor和kwargs不fallback。state初始空；reload使用同模型不重构。测试真实模块边界，不断言fake自身存在。
- [ ] Step4 实现以上3专属模块，复用原TorchRuntime更新，不复制trainer；final TEST复用原Provider面板构造与私有key协议，新metadata family为speck64-tuning-M。读取源JSON不`read_saved()`遍历历史binary。每fit原始source pin重核，source bytes不混作新identity。
- [ ] Step5 focused+Ruff+strict mypy+一次完整guarded suite；报告准确公共接口/参数、source证据与optimizer evidence schema给Task3；不commit。

### Task 3: 固定3+3+1控制器、保存契约和窄CLI接入

**Files:** Create `four_single/speck_tuning.py`、`speck_tuning_report.py`；tests `test_speck64_tuning.py`、`test_speck64_tuning_cli.py`、`test_speck64_tuning_report.py`。Modify `innovation1/{application,cli,source}.py`、`four_single/config.py`（Task1已完成load_config精确注册，不再重复）；仅更新`tests/test_speck64_r7_40epoch.py`的真实source-count closure expectation；README只新增准确入口简短说明。不改Task1/2文件未经父裁定。

**Interfaces:** consumes Task1/2准确public接口；`execute(recipe,store,res,*,launch)->None`；`render(saved:dict[str,Any])->dict[str,bytes]`；复用train_stage(lr_at=...)、StageHooks、score、RunStore、Meter。

**Saved contract:** top summary `tuning_schema=1,method,backend_identity,synthetic=false,scientific_validation=false,launch,location,models,pools,pending,batch_refs,fits,selections,final_recipe,final_reload,test,test_protocol,progress,reason`。`fits`仅已启动项、固定顺序，每项`id,recipe,status,updates,completed_dev_epochs,curves,best,persisted_reload,construction,optimizer,start_counts,end_counts,budget`；模型metadata只一份相同geometry，fit记引用。selection事件两项（LR与final），记录全部eligible best、固定tie rule、winner。checkpoint schema2/family speck64-tuning-M绑定总recipe/current source/backend/run/fit id+actual recipe/r6 SHA/r7pool refs/geometry/epoch/score；不重复嵌入整份源owner。最终TEST唯一、无筛选TEST字段伪0结果。consumer contract在report列准确实际key集。

- [ ] Step1 RED：人工完整3+3+1微型闭环（fake runtime/sampler/clocks/IO，不真实科学），顺序/6筛选选择/strict最低与精确tie、final从原r6而非screen best、每fitcycle0、state fresh。验证最大52DEV、全局93600/520262144计数公式；只最后strict final reload后TEST，poison任何early TEST。
- [ ] Step2 RED：partial DEV不公开；NaN/异常/单项或总deadline/remaining13200和9900边界/最终失败/源改变立即停，不下一fit、无fallback/重试。单项budget覆盖source load/训练/DEV/save，最终含TEST；总Meter不reset，所有工时计入。
- [ ] Step3 RED：best写前clear并snapshot，write成功但registration/owner失败不能保留旧best；pending含不可序列化NaN时整个已提交summary恢复，实际counts另保留；缺失/未知attempt和construction不补0。完整DEV通过audit后才写曲线/选模。
- [ ] Step4 实现固定控制器。screen完成后释放runtime/reader；final末释放TRAIN，保留同live model reload后一次TEST。CLI check仅stdlib零claim/设备/科学import；run root与两个source root全部不重叠、gpuUUID精确，slots七个明确，资源从native入口开始；source closure含全部新增模块。
- [ ] Step5 RED/GREEN只读saved renderer：完整/partial/failed/unknown、转义和非finite拒绝、6+16曲线和选择树/actualoptimizer/counts/限制；无binary/load/science导入。旧canonical/check/report fixture字节除source closure外不变。
- [ ] Step6 focused+Ruff+strict mypy+完整guarded suite；干净源码副本CLI check和人工run闭环（禁止真实科学）；写准确saved/checkpoint/TEST契约供交付消费者，不commit。

### Task 4: 单次发布运行、opaque保存验收与报告工具

**Files:** 新archive内 `run_control.py`（仅固定同步/启动/退出，不科学调度）、`retrieve_saved.py`（raw/JSON/headers验收）、`publish_report.py`（atomic只读发布）、`test_delivery.py`（人工fixtures）；只允许这些新文件及本任务scratch/report，禁止写旧archive。父最终执行发布/SSH，worker无权限。

**Interfaces:** Task3 consumer contract；父填写最终release/config/source raw pins。工具不改变科学matrix，不动态改JSON、不自动重试/续接、无backup recovery sealer。source closure从实际Git blob独立核验后才放行。

- [ ] Step1 RED：人工7fit/52DEV/416ledger/424payload metadata；验证namespace/fit cycles/LR/frozenselection/strictreload/source counts/TEST construction；所有registered payload实际raw hash核验，NPY只header/metadata，不np.load/torch.load。native、CLI-requested、controller、sync/launchSSH/SFTP exits分开，缺失UNKNOWN。
- [ ] Step2 RED：错误source/pin/ref/缺payload/partial ledger/late mutation/非zero exit拒绝成功receipt；不网络、不实际science。失败/partial也可只读交付但不得SUCCEEDED投射。用同一验证snapshot生成receipt和seal，避免旧verifier→snapshot race。
- [ ] Step3 实现窄工具，固定新host/root/ref/gpu；一次exactfetch/checkout→nativeCLI，full32400s起点只在父正式launch前定；不新增额外remote watchdog/预检层；monitor只本地只读指定进程/owner/exit。
- [ ] Step4 publisher只读saved metrics，报告6screens/final52点、选择、历史描述性参照、全部Rulings与cost；保留report.md/index.html/source.json。atomic提交后fsync失败exit2/PUBLISHED_DURABILITY_UNCONFIRMED、receipt输出失败exit3/PUBLISHED_RECEIPT_OUTPUT_FAILED，retry_permitted=false不删除。
- [ ] Step5 人工unittest、Ruff/strict mypy（适用文件）及cross-consumer构造，独立review后父亲自重跑。不准worker真实SSH/commit/push/模型decode。

## Parent final gates / authorized one release

- [ ] 所有task独立spec+quality review，父核实际diff/职责/测试证据；任务无commit时review package用exact baseline+untracked diff快照，不误用HEAD~1。
- [ ] 最终whole-change independent review；只一次有界fix wave，未关闭问题必须记录不冒充FINAL_REVIEW_PASS。load-bearing错误不得用于正式运行。
- [ ] fresh guarded suite/Ruff/strict mypy/clean source fakeCLI与old canonical parity，核main HEAD/index不变。只stage审核通过的明确新路径，唯一新release commit；不stage scratch/产物/backups。
- [ ] 独立Git blob→source/config/static paths和helper raw pins审核；本地push唯一新ref。失败停，不自动更改网络/重试/新增release。
- [ ] 正式32400s交付window、28800s native、指定host/GPU0现场门禁；remote仅Git检出已发布代码+一次既有Python CLI，实际torch版本记证据不安装。
- [ ] 只读monitor、取回实际所有registered payload/ledger/头文件；raw/JSON/header验收，不科学重算；独立各层exit。发布并HTTP200/raw bytes核验，非浏览器视觉QA。
- [ ] 终态关闭本周期许可；partial/failed/unknown如实交付，剩余额度不复用。不继续修历史backup recovery race。
