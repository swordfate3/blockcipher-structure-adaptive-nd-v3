# Local Structural SPN Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 实现同一局部＋逐层有序结构网络，并完成已批准 PRESENT7/SKINNY8 的六fit能力保持探索。
**Architecture:** 纯公开描述→确定view/两张64×9表→同一1103841参数网络。同期L复用原StructureCardM，B/C只固定结构表不同，所有拟合复用原CLI/reader/train_step/optimizer/codec/DEV/reload/lateTEST路径。
**Tech Stack:** 既有Python3.12+/PyTorch/NumPy，纯stdlib配置/编译，pytest人工隔离、Ruff、strict mypy；不安装。
**Spec:** `docs/superpowers/specs/2026-12-09-local-structural-spn-design.md`（2026-12-09用户“是”批准全部设计与执行包）。

## Global Constraints

- 固定PRESENT64/80 r7 Δ0xD00000 / SKINNY64/64 r8 Δ0x2000，single-pair，0新cipher/null，六fit20epochs/train9M/dev1M/test262144/batch5000/eval512。
- 总216000updates/1080000000 TRAIN呈现/120完整DEV/1201572864 root rows/453552 derived root calls/6 TEST评分，retry0；原Adam/cosine .001→.0001/FP32/TF32off，seed26111741/42/43。
- 旧M1087509参数，新B/C1103841参数，同构初始化/同batch序；新图无router/秘密/旧权重/历史logit；PRESENT identity、SKINNY一次public backstep后XOR，64anchors全部读出。
- 新图5blocks k3/5/7/9/11，96channels，structure两张有序9slot→32→96，GN8，各层独立，concatlocal/structure→192→96无bias→残差ReLU；head6144→64→1。B/C训练结构支路non-reentrant checkpoint，eval不checkpoint。
- C只错structure非self有效sources：d=(j−i)%64,d'=1+((d−1+31)%63),j'=(i+d')%64；self/sentinel/word表不动。
- worker只开发具名fake/static、禁止真实NN构造/forward/Adam/cipher/实际NPZ/GPU/SSH/install/Git提交发布；sole parent执行唯一6updates/18calls/72rows CPUgate，worker仅写gate不调用。
- 保留两real indices/实际HEAD/无关dirtyfiles/旧refs；无reset/clean/stash/newworktree/全stage/cleanup。parent精确提交一次，逻辑父32c124b51b62da05dc15f85abf526365c99173ce，不移动实际HEAD7282d511d26b2d2abb92422c02e579bd533869d9。
- 每实施task一次review+一次汇总fix+一次scoped re-review；whole同样一次，重要缺陷仍在则停报，不自批额外wave/gate。
- 禁fullpytest和修改guard/mark。T源根下操作，workspace证据持久保留不删；所有children不得再派代理。
- rootcalls由recipe/曲线派生，重算estimated，不造生产perbatch仪表；取回saved-only，不load权重/再标注/forward/evaluate。

## Review Focus

1. descriptor bit/nibble单位、MSB0置换方向、SKINNY只变换一次；Task1纯表逐项oracle+人工gate旧函数对照。
2. 新方法复用面板却意外生成数据或提早读取TEST；Task2 fake split/open顺序及exact源码身份测试。
3. checkpoint被篡改公开buffer或重载错误臂/旧BN，早期partial误报历史分数；Task1+2 fixednames/identity/reload/UNKNOWN回归。
4. checkpoint重算提前退出导致计数虚假、训练被关梯度；Task1 gate hooks首尾两路梯度，Task2计数derived标签。
5. 6fit矩阵/包容容差浮点边界/停止门槛互相冲突；Task2Decimal equality/justoutside与fixedmatrix+executionfailure tests。

## Workspace / local environment

T=/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning；C=T/cipher-lab；B=/workspace/blockcipher-structure-adaptive-nd-v3。本plan workspace W=B/.superpowers/sdd/2026-12-09-local-structural-spn（由sdd-workspace在B解析，本地开发所有证据在W）。
PY=B/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12；SITE=B/.venv/lib/python3.12/site-packages；RUFF=B/.venv/bin/ruff。
统一环境PYTHONDONTWRITEBYTECODE=1/PYTEST_DISABLE_PLUGIN_AUTOLOAD=1/CUDA_VISIBLE_DEVICES空/OMP_NUM_THREADS=1/OPENBLAS_NUM_THREADS=1/OPENBLAS_MAIN_FREE=1/MKL_NUM_THREADS=1/RAYON_NUM_THREADS=1/GIT_OPTIONAL_LOCKS=0；PYTHONPATH=C/src:C/plugins:C/tests:SITE；taskset -c0。
Fake pytest：`$PY -B -m pytest -q -o addopts= -p plugin_isolation -p no:cacheprovider -m 'not science' --basetemp=W/<unique> <named files>`；strict mypy `--no-native-parser --follow-imports=silent --cache-dir W/<unique>`；Ruff `--no-cache`。不要把旧tests/test_shared_m.py整文件当safe。

### Task 1: Public layout/view, repeated hidden-gather model and unexecuted gate

**Files (relative C unless docs):**
- Create `src/cipher_lab/representations/structural_layout.py`：immutable纯公开描述及两张表编译。
- Create `src/cipher_lab/representations/public_views.py`：stateless Torch view evaluator，旧backstep必要共用提取。
- Modify `src/cipher_lab/representations/input.py`：仅旧backstep委托共用数学/保API、校验顺序、dtype/device和结果；不改旧_input_channel/representation/routing。
- Create `src/cipher_lab/models/local_structural.py`：唯一新模型；初始化/hidden gather/structure checkpoint。
- Create `tests/test_structural_layout.py`, `tests/test_local_structural.py`：纯/fake/AST tests，不NN。
- Create `tests/test_local_structural_gate.py`：单一science gate，仅parent后调用。

**Interfaces:**
- Pure `PublicView` immutable dataclass: `mix_sources:tuple[tuple[int,...],...]`（16rows,each1..3有序cell0..15），`permutation:tuple[int,...]`（destination→source16permutation），`constants:tuple[int,...]`（16nibbles），`substitution_mask:tuple[bool,...]`（16bool），`sbox:tuple[int,...]`（16permutation）。
- Pure `StructuralLayout`: `view:PublicView,word:tuple[tuple[int,...],...],structure:tuple[tuple[int,...],...],miswired:bool`。不含cipher-name作为模型分派键。
- Pure `identity_view() -> PublicView`, `skinny_view(rounds:int) -> PublicView`, `present_layout(*,miswired:bool=False)->StructuralLayout`, `skinny_layout(rounds:int=8,*,miswired:bool=False)->StructuralLayout`, `validate_layout(layout)->None`, `layout_identity(layout)->dict[str,object]`。
- `public_views.apply_public_view(bits:Tensor,view:PublicView,*,pair_count:int=1)->Tensor`；复用的tensor helper允许以已编译buffer作为参数，但公共apply路径与model必须同数学实现，不复制cipher/view函数。
- `LocalStructural(layout:StructuralLayout)` forward(bits:Tensor)->Tensor接受[N,1,2,64]。固定buffers `word_indices,structure_indices,view_mix_sources,view_mix_masks,view_permutation,view_constants,view_substitution_mask,view_sbox`，命名/identity给Task2。固定mix-source三槽用cell sentinel16+mask，不允许实际tensor哨兵越界；参数精确1103841。
- `initialized_local_structural(layout, *, seed:int)`使用既有fork_rng初始化范式，或Task2用既有initialized_network外部seed；不为此加通用工厂。
- Gate精确入口 `tests/test_local_structural_gate.py::test_local_structural_numeric_gate` env `LOCAL_STRUCTURAL_GATE=parent-attempt-1`；零cipher/secret/evaluate，6root1update各4train+4dev+4postload。

- [ ] Step1 保存旧public_backstep原始源码到W/task-1-legacy-view.py（只测试基准，不发布），写RED纯表/oracle/call序/构造AST测试，安全运行并保存期望fail。
- [ ] Step2 实现纯layout/view严格校验（rejectboolasint/float/非法形状/重复perm/非法sentinel），与既有表所有576项比较、PRESENT方向字面oracle、SKcolumn跨列边界；fixedCself/padding/repeats不变且nonselfchanged。
- [ ] Step3 完成公开view共用提取/模型；oldAPI数值留gate，fakeAST证旧调用者其他函数没改；新模型只接layout不讀配置结果。实现exactblock/orderedgather/zeroanchor/noavg/nohalfmerge，B/Ccheckpoint一致；copy不共享learnedparameter。
- [ ] Step4 定义唯一gate而不执行：真实既有StructureCardM×2，LocalStructuralB/C×2，原Adam/train_step/codec原对象strictreload，参数检查/B-C同learnedinit、首尾分支非零梯度、fixedtamper拒绝、root18calls/72rows计数、checkpoint重入testhooks。静态test期不import数值路径。
- [ ] Step5 gate view上限128calls/1024pairs：pair1/4×r1/8/16/32×bool/u8/f32各batch2原/新人工逐值对照（48 comparisons=96calls共480pairs），r8descriptor额外比较与hiddenliteral使用余量；不能扩rootbudget。
- [ ] Step6 audit封口复用已审gate设计：bootstrap合法technicalimports在seal前，seal后禁止全部auditedFSopen/list/mmap/FDtransfer/accelerator discovery，permission以privateBaseException sentinel不可decoder吞。Gate输入身份由parent独立源冻结/claim，不测试自授权。
- [ ] Step7 namedfake测试GREEN+Ruff/mypy本task文件+自查，写W/task-1-report.md（RED/GREEN命令/退出/范围/未数值验证）。不commit。parent打openingdelta diff后task review/fix/re-review；父fresh再标Task1complete。

### Task 2: Six-fit finite integration and saved capability report

**Files:**
- Modify `plugins/cipher_lab_plugins/arx_pairs/{config,application,training,saved_spn}.py`：有限method识别/原循环装配/来源及strictreload/3arm保存；旧方法不变。
- Create `plugins/cipher_lab_plugins/arx_pairs/local_structural.py`：有限L/B/C模型装配/graph/view/tableidentity，旧StructureCardM直接引用，不复制forward。
- Create `plugins/cipher_lab_plugins/arx_pairs/structural_report.py`：saved-only新方法报告/Decimalscreen/历史锚点；不再把大段新报告堆innovation1/report.py。
- Create `configs/local-structural-present-r7.json`, `configs/local-structural-skinny-r8.json` 完整配置。
- Create `tests/test_local_structural_pairs.py`；Modify C/README.md 新入口说明，仅新增本方法节。

**Interfaces:**
- method/namespace `local-structural-spn-src-v1`，modes严格 `('legacy','structural','miswired')`，一个cipher一配置；任务/图/源码/panelidentity逐项严格验证。
- Task1 `LocalStructural/layout_identity/present_layout/skinny_layout`；L原`StructureCardM`+原`construct/ARCHITECTURE`，不是Card-M raw输入分支。`assemble(mode:str,task)->(nn.Module, Callable[[Tensor],Tensor], dict[str,Any])`由现有initseedcontext外包。
- fixedstate用同一trusted CPU clone/decode_state原实例strictload，L全部固定buffers集合，B/C八固定buffers；所有模型eval+requires_gradFalse后TEST。
- summary.fits含id/mode/graph identity/curves/best_epoch/best_bce/ref/sha256/persisted_reload，summary.test[CIPHER].modes legacy/structural/miswired、paired B-L/B-C；沿用score_logits/paired_scores结果结构不发明指标重算。
- new `render_local_structural(saved:dict[str,Any])->Mapping[str,str|bytes]`符合RunStore报告现有约定；历史reference与同期L并列，earlypartial UNKNOWN/不按路径偷猜完成。

- [ ] Step1 RED具名fake config/staticcheck/任务来源bind/lateTEST/correctboundforward/trustedbuffer/reload/finalfreeze与未知partial/Decimalboundary tests，旧文件具名safe回归记录。
- [ ] Step2 新method两个config完整固定20ep/预算，原policy计数不变的旧分支；使用SpnSavedPanels既有M/A/K，claim前只公JSON，DEV/TRsplit按原schema，TEST只全三臂reloadfreeze后开；原数据/logit不读值。
- [ ] Step3 有限assembly加载L原网络（参数1087509），两task固定L/B/C顺序共6fit；B/C sameinit/shuffle/taskdomain（PRESENT1/SKINNY3）。不复制loop；通过现有forward适配调用旧Lbits/public/rounds，B/C直接bits。
- [ ] Step4 保存fixed metadata/shapes/dtypes+view/tableSHA，best+reloadSHA/mutablefields完整。新增fitactive8h/CPU16h合作guard起点不含deferredTEST，task24h/48CPU；不加线程/调度/源IOperbatch。
- [ ] Step5 savedreport显示历史强ref(P56.0287475586、SK56.1752319336且joint55.7827)、同期L/B/C和全部曲线selectedacc/bce；B历史TESTfloor P55.5287475586 SK55.6752319336；selectedDEV B-L ACC≥-.005 BCE≤+.005用Decimal(str)。该筛查不控制矩阵继续；仅executionfailure停。
- [ ] Step6 公JSON白名单provenance/新方法graph/sourceclosure纳入独立新helperrenderer；已有v1/v2数据/API报告结果不变；不开放runtimefactory/registry。
- [ ] Step7 fake全scopeGREEN/Ruff/mypy/taskstaticCLI2/干净源码fake闭环/实际JSONonlybind2（不decodeNPZ）后写W/task-2-report.md。不commit。parentopeningdelta review +wave +scopedreview +fresh验收。

### Parent-only acceptance and execution phases

**Owned files:** 本plan/spec加Task1/2生产路径（最终release-paths清单冻结，不全stage）；W所有helper/evidence、B/runs/received新id、/workspace/result新目录不发布。

- [ ] 开始前建立W/execution-authorization.json（用户“是”、确切scope/caps/cycleNEW）；W/opening.json捕获两HEAD/两indexsha/全部oldrefs、T源码configtestdocs相关文件map，owned17?按实际清单不硬编码数；未owned全保护；保存baseline原byte以便生成actualdelta，不用gitHEAD总diff代替。
- [ ] baseline只原具名safe `test_typed_relations_pairs.py test_public_relations_v2.py test_public_relations_pairs.py test_public_relations.py`；全部exit记证据。前置pids上限256，一线程CPU0；EAGAIN保留失败不偷偷kill。
- [ ] 全量review范围仅本轮openingdelta和W控制/报告helper，非全部历史dirtyHEAD；所有重要问题最多一wave和一scopedreview，残留暂停。封存fresh具名safe/Ruff/mypy/干净源码CLI/JSONonly/保护map核对。
- [ ] parent创建engineerreceipt：production/sourceclosure（含共享renderer依赖）及两个pytest启动文件C/tests/conftest.py、plugins/cipher_lab_plugins/prediction_common/tests/guards.py绑定clean/livebytes，在claim前核hash/keyset/digest；claim原子独占，attempt1，timeout89sec kill-after0.5s外部90s。numericalgate唯一授权node、env、seal；nativeeffectsUNKNOWN/RSS未测标明。
- [ ] gatePASS和freshpreservation之后才commit-tree独立index精确ownedpaths，以logicalrelease32c124...父，release新ref`release/local-structural-spn-20261209`。readycredential须postpreservation/sourceGitblob核对之后写，最多1push；诊断凭证不当ready。
- [ ] soleexperimentowner经SSH：exactGit同步1HTTPSfetch/本机clone两个checkout，两个新G:\lxy roots，cmd.exe /d /c调用git与nvidia-smi/实际Python原CLI，basiclogs/nativeexit/rawGPU>=24000MiB,util<=30,UUIDpin/UTC/host/storage验证；RUNNING证据独立持久，noextraorchestrator/watchdog/jobs/install/fallback。先P再SK，第二项必须parent完整savedPASS绑定release/runid/runsha。
- [ ] 每task保存验收完整COUNT/DIR/SHA/sourceGitblob/recipe/6artifacts/full20pointcurves/3selectedreload/testpaired/native0/counts后parentPASS，不binarytensorload/forward/metricsreplay；partial保字节和UNKNOWN不放行。
- [ ] 报告helper读已存run，/workspace/result/local-structural-spn-20261209/{report.md,index.html,source.json,method.svg,dev.svg,test.svg}，120DEV/6TEST、历史锚点，来源JSONpointers/inputoutputhash；仅resultHTTP200bytecheck，视觉QA未知。
- [ ] 关闭授权CLOSED_COMPLETE_EXPLORATORY或实际FAILED/STOPPED/UNKNOWN，预算actual+unusedexpired，保护所有历史与本次失败日志。不删workspace/merge/PR/checkout/移动HEAD。

## Plan self-review / execution ruling

本计划按用户已批准整包执行，无需为既定单步骤反复确认；项目默认内置general-purpose实施、code-review审查，主模型只计划/控制/验收，不包办科学代码。通用skill自动commit/fullpytest/install/workspace删除要求由项目更窄权限覆盖。
2implementationtasks接口衔接明确；Task1提供纯layout/model/fixedstate，Task2消费不改Task1文件；numericalgate在Task1定义未调用，最终parent sourceclosure冻结后唯一调用。所有5 ReviewFocus分配到Task1/Task2具名tests，6fit/时间/权限/保存回路独立parentphase，不添加第二科学runner。
