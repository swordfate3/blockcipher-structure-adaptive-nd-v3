# ARX Public Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 同一种网络骨架，通过不同公开接线适配 SPECK、LEA、CHAM，各自独立训练；以普通接线对照检验收益。

**Architecture:** 只新增缺失的密码算法、公开接线、网络和四个 ARX 实验模块；复用现有保存、资源、checkpoint、评分和报告入口。不复制旧执行器全集，不新建远程/验收框架。

**Tech Stack:** 现有 Python >=3.12、NumPy、PyTorch、pytest、Ruff、strict mypy；不安装依赖。

**Spec:** `docs/superpowers/specs/2026-12-04-arx-public-adapter-design.md`。科学设计不变；用户“推进这个精简后”批准本地实现与人工工程验证，未授权数值门禁或正式实验。

## Global Constraints

- 状态：**ENGINEERING_IMPLEMENTED_AND_REVIEWED / NUMERICAL_GATE_PASSED_CLOSED / FORMAL_FREEZE_AUTHORIZED_IN_PROGRESS / ONE_RELEASE_AND_REMOTE_CYCLE_AUTHORIZED_NOT_STARTED**。只维护本计划兼进度账本，设计文档保留；不再写 brief、代理报告、证明/回执目录、监控/取回/验收脚本、通用 registry/workflow、永久源码副本或新工作树。
- 工作树 `T=/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning`，代码 `C=T/cipher-lab`，以下产品路径相对 C，`I=plugins/cipher_lab_plugins/innovation1`。工程BASE=`d952cf3ed8922c658f7482e862cbceba93f1e5c7`。保留全部无关改动/历史结果，Git只读用`GIT_OPTIONAL_LOCKS=0`；当前仅C节所列一次限定提交/新ref发布获准，不改主分支或历史refs。
- 原工程阶段只准精简计划本地编码与人工替身验证，已结束。当前“正式训练”及“那推进实验”要求推进固定矩阵及必要有界前置：只准备并在B保护审查合格后执行既定一次CPU门禁，不扩大额度；B以外真实采样/私有熵/NN、GPU/SSH、安装和Git发布尚未执行/授予，不继承旧额度。
- 一条样本是一个密文 pair；模型输入`FP32[N,2,4,32]`、MSB0、sentinel128；SPECK/LEA/CHAM真实`s,w`分别`2,32 / 4,32 / 4,16`。全部原始位保留，精确七槽和逐层mask照spec§4，不按32位模拟CHAM。
- 网络照spec§5：3→32 stem、三双层残差块、224→32混合、token LN eps1e-5、4096→64→1 raw-logit head，共306,049参数。无BN、router、混训、跨fit共享参数或历史权重。
- SPECK r7 Δ=(0x00000080,0x80000000)；LEA r10 Δ=(0x80000000,0x80000000,0x80000000,0x80000004)。用户现批准CHAM原始80轮版本的本地r25/Δ=(0x8000,0x4000,0,0)文献启发适配，i=0..24/X0..3/MSB0/每字大端；全文key抽样/起轮/Δ列映射仍未证成精确复现，不再将此适配说成任务缺失。
- 六fit/单初始化/retry0/dispatch1；每任务新TRAIN1,048,576、DEV131,072、晚TEST262,144，共同panel/行序；batch2048/eval4096/10epoch。Adam(.9,.999),eps1e-8,wd0,clip1；LR与init/sample/shuffle seeds精确照spec§6。公开seed不派生key，两类均加密两块明文、pair内同key、逐pair独立key。
- 当前获准的正式上限30,720updates /72,351,744forwards /8,650,752blocks；wall28,800s/CPU57,600s/fit3,600s；GPU allocator20GiB/RSS8GiB/产物含tmp2GiB；一次dispatch/retry0，以C节为当前许可，旧工程/B额度不可复用。
- 完整DEV严格`<`选最早best，保存后提交；所有六best strict加载到原模型实例、optimizer不回退、固定图buffer核对并冻结，持久RUNNING/selection/source再次核实后才创建TEST私有能力。失败不退款/重试，UNKNOWN不补零。
- check仍纯stdlib、零设备探针/claim/科学导入；入口仍`python -m cipher_lab check/run --plugin cipher_lab_plugins.innovation1.cli`。旧配置/接口/checkpoint/evaluate语义不变。结果仍data/models/result；取回只验保存证据，不load历史binary或重算指标。

## Review Focus

1. padding的NaN/Inf及LN/偏置回流：Task1坐标/拓扑，延迟数值门禁核实际输出隔离。
2. LEA字节序、CHAM16位与奇偶轮错配：Task1/2的边界、KAT与逐轮验证。
3. 同shape不同cipher/mode/图checkpoint误载：Task4严格身份与固定buffer拒绝测试。
4. step完成后异常漏记、提前开放TEST：Task4同步完成快照、持久门控故障注入。
5. CHAM未定、DEV并列、保存损坏被当成功：Task3/4配方阻塞、最早tie、失败终态测试。

## 文件收敛：8个源码 + 5个测试；正式配置以后1个

原计划23个新增文件（含将来的正式配置）收敛为**14个**。现在实施8源码+5测试；正式配置必须等CHAM/现场合同冻结，不提前创建。

|新增源码（相对C）|不可混并的职责|
|---|---|
|`src/cipher_lab/ciphers/lea.py`、`cham.py`|各自纯算法与key schedule，不依赖模型/训练|
|`src/cipher_lab/representations/arx.py`|stdlib公开图/真实字宽/mask/图身份，不接秘密|
|`src/cipher_lab/models/arx.py`|同构masked网络，只读公开图，不读配置或标签|
|`I/arx_config.py`|stdlib配方校验、LR与计数估算，不执行实验|
|`I/arx_data.py`|私有采样、规范字节panel、编码/replay；秘密不外传|
|`I/arx_runtime.py`|构造/数值更新/严格原位reload/冻结，不选模|
|`I/arx_training.py`|唯一六fit owner、预算、DEV与迟TEST，不推导特征/渲染报告|

不再建立`I/arx/`包及空`__init__.py`，不另建metrics/report模块。只增加五个测试文件：
- `tests/test_arx.py`：公开图、网络拓扑和标记science的模型数值门禁。
- `tests/test_arx_ciphers.py`：算法契约和标记science的KAT/逐轮门禁。
- `I/tests/test_arx_config_data.py`：配置/计数/panel/配对行序。
- `I/tests/test_arx_training.py`：runtime、checkpoint、owner生命周期。
- `I/tests/test_arx_cli.py`：评分、报告、CLI与干净源码假闭环。

**复用及最小修改**：
- `ciphers/speck64.py`补word-row入口，旧`encrypt_many`不变；来源写既有`docs/provenance.json`。
- `I/checkpoint.py::encode`、`I/single_train/weights.py::decode_state`直接复用；RunStore/Meter/Resources/设备准入沿用，不新建checkpoint/资源/产物工具。
- `I/scoring.py`保留现有`bce/tensor_digest`，只新增纯`score_logits/paired_scores`，不改旧评分阈值/结果；不能复用旧四组bootstrap冒充本次SE。
- `I/report.py`新增独立`render_arx(saved)`；CLI按已保存method选择它。它只渲染已保存指标/曲线/接线图；旧`render`输出不变，不抽renderer框架。
- `I/{config,cli,application,source}.py`只加新方法分派、完整source closure和装配，README只补真实入口。已有`I/tests/conftest.py`/`tests/plugin_isolation.py`只作具名fixture/新入口guard增量；测试替身优先留在所属测试文件，无新fixture包/child脚本。新增LayerNorm/ArxNet/word-row入口及child也要fail-closed，不继承历史guard允许CPU初始化的宽限。

**不能假称整套复用**：旧`single_train.training.train_pair`绑定旧PairBatch并release/reconstruct模型，旧owner有任务混训/池/router语义；`TorchRuntime`构造绑定cuda:0、旧recipe及模型。强塞会改科学协议。只补上述ARX runtime/owner，复用底层能力，不泛化整个旧训练器。也不为少写几十行建立新Protocol/转发层；评分遍历按新panel契约直接写在owner。

---

### Task 1: 公开接线与网络（2源码、1测试）

**Files:** 新增`representations/arx.py`、`models/arx.py`、`tests/test_arx.py`，必要时窄改既有测试guard。
**Interfaces:** `build_wiring(cipher:Literal['SPECK','LEA','CHAM'],rounds:int,mode:Literal['generic','wired'])->ArxWiring`；`ArxWiring`冻结字段`schema,s,w,rounds,mode,valid[4,32],indices[6,128,7],edge_valid[6,128,7]`，nested tuple；`wiring_identity(wiring)->dict[str,object]`含规范JSON SHA。`ArxNet(wiring)`、`forward(bits:Tensor)->Tensor[N,1]`，固定buffer名`valid/indices/edge_valid`，clone构造，验证字段一致性与索引范围，不接受伪造图。

- [x] **1.1 RED。** 写并运行`test_shapes_counts_and_sentinel`（valid节点64/128/64）、`test_rotation_less_and_cham_phase`（逐槽比对spec，真实width边界，r1/r2六层）、`test_inert_topology`（替换Linear/LN构造，不初始化或forward）。新接口缺失是预期失败，不把guard报错当RED。
- [x] **1.2 实现。** 精确spec§4/5，不调用cipher生成图；无效输入先where再XOR，每层清零；有效位非有限或非bit拒绝。参数量、raw-logit、图buffer/无秘密依赖不变。
- [x] **1.3 GREEN/评审。** 运行上述非science测试及本任务Ruff/strict mypy。`test_arx_model_numeric_gate`同文件标science且导入/构造在函数内，保留真实mask/行独立/梯度/参数量验证但不执行；静态通过不能声称实际数值通过。

### Task 2: 三密码word-row算法（2源码、1测试）

**Files:** 新增`ciphers/lea.py`、`cham.py`、`tests/test_arx_ciphers.py`；修改`speck64.py`和既有来源账本。
**Interfaces:** 三模块`encrypt_word_rows(state:NDArray[Any],keys:NDArray[Any],rounds:int)->NDArray[Any]`；连续native unsigned，1<=N<=65536，每行key、不广播/别名/修改输入；SPECK state[N,2]/keys[N,4]uint32（key低字优先），LEA[N,4]/[N,4]uint32，CHAM[N,4]/[N,8]uint16；轮范围1..27/24/80。

- [x] **2.1 RED。** `test_import_and_wordrow_contract`静态核签名、无顶层KAT/熵/训练依赖、来源URL/版本/SHA与许可，运行应缺接口失败。scalar参考只在测试函数内，不能import时执行。
- [x] **2.2 实现。** 按公开公式及允许参考实现算法、真实模加/旋转与schedule；旧SPECK API/错误边界保持。AutoND只作字序参考、不复制未冻结许可代码；公开向量byte/word转换明确记录。
- [x] **2.3 GREEN/评审。** 静态测试/Ruff/mypy。`test_arx_cipher_numeric_gate`同文件标science：SPECK27轮、LEA24轮、原始CHAM80轮KAT，逐轮scalar/batch、4row不同key/反序/单行、非法dtype/stride/round/shape与不变输入；未获许可不运行、不称算法验收通过。

KAT约定保留：SPECK state=(3b726574,7475432d)，key=(03020100,0b0a0908,13121110,1b1a1918)，out=(8c6fa548,454e028b)；LEA Crypto++8.9第一ECB原byte key=07AB6305B025D83F79ADDAA63AC8AD00、pt=F28AE3256AAD23B415E028063B610C60、ct=64D908FCB7EBFEF90FD670106DE7C7C5，连续每4bytes little-endian解字；CHAM同版第一80轮数值字state=(1100,3322,5544,7766)，key=(0100,0302,0504,0706,0908,0b0a,0d0c,0f0e)，out=(453c,63bc,dcfa,bf4e)。来源仍须锁SHA。

### Task 3: 配方、panel与同序数据（2源码、1测试）

**Files:** 新增`I/arx_config.py`、`arx_data.py`、`I/tests/test_arx_config_data.py`。
**Interfaces:** 冻结`ArxTask(cipher,variant,rounds,difference:tuple[int,...])`与独立`ArxRecipe`；`parse_config(content:bytes|str)->ArxRecipe`、`official(recipe,run_id)->ArxRecipe`、`estimate(recipe)->dict[str,int]`、`learning_rate(recipe,update:int)->float`。`FORMAL_RECIPE=None`直至CHAM/现场身份冻结，生产解析报`ARX_PROTOCOL_NOT_FROZEN`，不是审批服务/运行开关。
`ArxBatch(ciphertext:uint8[N,2,block_bytes],labels:uint8[N,1],task,split,namespace)`自有只读数组；`groups`、`slice(start,stop)->ArxBatch`、`bits()->float32[N,2,4,32]`、身份digest。`ArxProvider(recipe,oracles,private_bytes,resources).panel(task,split,rows)->ArxBatch`只负责TRAIN/DEV；`FreshTests(...).panel(task)`晚建。`ArxReplay(panel,seed).epoch(epoch,batch_size)`给有序batch/摘要。`encode_panel(batch,metadata)->bytes`与`decode_panel(raw,expected)->ArxBatch`只收ciphertext/labels/metadata，拒绝object/重复/压缩/额外member及越界header。

- [x] **3.1 RED。** `test_protocol_counts_and_blocked_config`核6fit、30720updates、62914560TR/7864320DEV/1572864TEST forward、8650752blocks与LR端点.001/.0001；重复JSON/bool代int/未知字段拒绝，缺CHAM在设备/claim前拒绝。
- [x] **3.2 实现。** 规范算术字MSB0的8/16bytes panel，不套旧N%4。y0/1平衡；P0/负类P1由公开seed域分离子流，key独立私有16bytes/row；两类两次oracle，先reserve2N、每次完成记N、失败不退款且停止。chunk<=32768pairs；绝不保存key/明文。key每w/8bytes big-endian解字并按API word顺序排列，与KAT外部序列规则分开。
- [x] **3.3 GREEN/评审。** `test_pair_sampling_with_spy_oracle`使用人工输入序列及预写输出，不真加密/RNG；核正负类与同row key/标签不泄露。`test_panel_roundtrip_and_paired_replay`核N2/N6、两模式完全相同行序/digest、8/16byte往返/畸形拒绝；跑本文件及静态检查。正式config不创建，不能猜CHAM降级两任务。

### Task 4: 最小runtime/owner、复用评分报告与CLI（2源码、2测试）

**Files:** 新增`I/arx_runtime.py`、`arx_training.py`、`I/tests/test_arx_training.py`、`test_arx_cli.py`；修改仅限上方复用清单。此任务不授权扩大文件清单；若真的无法容纳，先说明职责缺口，不顺手拆分或堆入公共训练循环。
**Interfaces:** `ArxRuntime(recipe,task,mode,device,check)`每fit一次model/Adam；`prepare(batch)->(Tensor,Tensor)`、`update(x,y,lr,resources)->float`、`predict(x)->float64[N,1]`、`checkpoint(metadata)->bytes`、`reload_live(raw,metadata)->dict`、`freeze()->dict`、`assert_frozen()->None`。`last_completed_update:(int,float|None)`在同步step成功、清理前提交，只由owner扣更新；TRAIN forward由runtime记账，DEV/TEST由owner记账，不双计。
`execute(recipe,store:RunStore,res:Resources,*,launch:dict[str,str])->dict`是唯一owner；`_test_gate(recipe,res,*,selection)->FreshTests`晚建私有能力。既有`scoring.py`新增`score_logits(logits,labels)->dict`、`paired_scores(generic,wired,labels)->dict`；既有`report.py`新增`render_arx(saved:dict)->dict[str,bytes]`。

- [x] **4.1 RED生命周期。** `test_strict_live_reload_and_completion`用人工model/optimizer/codec核同shape不同mode/图/epoch/recipe/source拒绝、缺多key/nonfinite/dtype/固定buffer损坏、原对象/moments不变；同步完成后清理故障仍记step，未同步不记完成。所有loss/backward/clip/step替身，不真NN。
- [x] **4.2 实现runtime与owner。** 只实现新几何需要的数值适配和六fit时序，复用codec/ledger/storage。metadata绑定run/namespace/recipe/source/task/mode/graph/panel/epoch/BCE；模型/optimizer各保留原实例，固定buffer参照构造期批准值；保存后提交best。全DEV、平局最早、相同面板/顺序/LR；六项完成/reload/freeze/持久RUNNING与selection/source复核后才TEST。phase=min(3600,剩余global)，失败/取消停止，留partial/pending，最终一次seal，不复制旧router/pool框架。
- [x] **4.3 GREEN故障矩阵。** `test_six_fit_fake_lifecycle_and_late_test`假数据保留六fit/DEV/行序规则；`test_failure_never_opens_test_or_refunds`注入best1/6坏SHA、图/owner/source被改、保存/DEV失败、seal/预算/KeyboardInterrupt及TEST半途失败。无重试、无伪成功，已完成量不丢失。
- [x] **4.4 评分/报告RED→GREEN。** `test_arx_scores_and_saved_report`用人工logit核logit>=0、FP64 BCE、TPR/TNR、Wilson95%（z=1.959963984540054）、正确性四格、BCE差n/sum/sumsq与稳定M2/条件SE（n<2为null），不使用bootstrap。报告只显示这些已保存值、实际曲线/接线图/成本/限制及spec§7三项晋级判断，失败缺项不补0；禁止binary/科学入口，旧render字节不变。
- [x] **4.5 CLI与源码闭环。** `test_arx_cli_zero_science_and_fake_run`覆盖stdlib check、精确分派/source closure、早拒CHAM、fake六fit→保存→reload→晚TEST→报告/非零错误。child在该测试字符串内自行装现有guards，不另建脚本。一次临时干净源码副本仅作同测试的copy/执行/清理，不保留副本。现在没有正式config；以后A冻结后才新增唯一`configs/innovation1-arx-public-adapter.json`。
- [x] **4.6 独立验收。** 内置code-review只读全diff；主控fresh运行具名测试/Ruff/strict mypy及旧CLI回归，核依赖、全部旧config字节、scope及实际输出。必要集中修复一次再复审，记录在本计划，不新增审查文档或自动提交。

## 验证命令与权限分账

每任务按TDD跑RED→最小实现→GREEN。默认具名`-m 'not science'`，science函数内部才导入/构造，测试collection也不能跑cipher/NN。复用现有fixture/child guards，不因复用而放宽保护。

```bash
cd /workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning/cipher-lab
PY=/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12
SITE=/workspace/blockcipher-structure-adaptive-nd-v3/.venv/lib/python3.12/site-packages
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/plugins:$PWD/tests:$SITE"
TMP=$(mktemp -d /tmp/arx-check-XXXXXXXX)
# TESTS只取本计划五个具名文件，不裸收集tests目录；CHANGED为本任务实际源码/测试。
"$PY" -B -m pytest -o addopts= -p plugin_isolation -p no:cacheprovider -m 'not science' --basetemp="$TMP/pytest" $TESTS
/workspace/blockcipher-structure-adaptive-nd-v3/.venv/bin/ruff check --no-cache $CHANGED
"$PY" -B -m mypy --strict --cache-dir "$TMP/mypy" $CHANGED
```

完整工程验收加具名旧`tests/test_plugin_layout.py`、`I/tests/test_structure_experts_cli.py`、`I/tests/test_speck_compare_cli.py`。读取实际退出/输出后才勾选；只清本次自有TMP。默认不调用真实参数初始化/前向/Adam/cipher/entropy/RSS。

**A — 未解除阻塞：** CHAM可读原文的variant/r/Δ/round起点/单pair/rowkey/负类及可比baseline，须用户确认；现场run_id/namespace/root/device/GPU/准入/取消合同未冻结。只读参考不是算法实测；不无界检索、不自行挑容易任务。

**B — 当前推进请求内准备的一次CPU数值门禁（尚未执行，保护审查未过不得启动）：** 两个science gate测试共一个独立进程/retry0；六模型/optimizer各构造一次、batch2各更新一次，上限6updates/72forward rows（每模型七次调用：2+2+1+1+2+2+2）。公开KAT/scalar-batch/前缀/4row/反序/单行预计316blocks，上限384；wall/CPU180s、RSS2GiB、临时16MiB，无GPU/私有熵。保留原预算，不因删文件扩大额度，不新增永久driver。批准前先核guards能精确允许这两个节点并计数；不能关掉保护去跑任意science套件。失败无自动第二次。

**C — 正式运行另授权：** A完成/B通过/工程审查后，仍需用户明确允许Git发布、SSH/GPU和六fit。背景experiment代理负责启动/监控/取消/取回，主控不SSH轮询；沿用Git结果skill，不新造远控。原生报告三文件交付`/workspace/result/<id>/`并复用8765服务验HTTP；只saved-only验收，单seed/缩减轮/本机合成数据边界及绝对历史差距照spec，未达晋级不补实验。

## 正式训练请求（当前用户新指令）

用户在工程交付后明确提出“正式训练”，并在澄清算法已实现、前置工作应由主控完成后再次要求“那推进实验”。记录为本周期固定六fit及必要有界前置验证的推进请求，不再询问是否需要训练；数值B仍须先完成精确放行与计数审查，正式A仍缺CHAM缩减r/Δ证据与冻结，Git提交/发布不从训练意图自动推定。尚未开始science/SSH/GPU/Git发布，不能从推进请求推定允许猜CHAM、追加fit或扩大既定B/C预算。有限只读补核找到KAIST公开原文入口`https://library.kaist.ac.kr/thesis03/2020/2020M020184327_S1.pdf`，其正常返回为ezPDF HTML viewer而非可解析PDF；fetch PDF抽取报Invalid PDF structure。未取得CHAM任务表，不绕过viewer复制/下载限制、不改fetch配置、不把入口存在视作轮数/差分证据。最新分工：只读CHAM证据调查 `01a241ea-c1ac-74b9-92ba-216679c40de5`（最多12新源/15分钟），只读数值B精确放行设计 `01a241eb-84a1-74b9-92ba-21693afb1ada`；两代理无科学执行/远端/Git写权限，不重复已完成工程任务。正常browser阅读尝试报连接timeout30s，不安装或修浏览器。

### B执行准备增量（用户要求推进后的必要前置，不重做Task1–4）

归属仅测试保护层：输入是固定两个node与公开数值fixture，输出为预扣/完成账及原测试结果；不依赖正式owner，不新增产品开关/driver。采用现有guard集中一次性放行，而非全science解除poison或另建执行框架。允许改`tests/plugin_isolation.py`、`tests/test_arx.py`、`tests/test_arx_ciphers.py`三文件；无新文件、无产品算法/训练语义改变。先人工guard行为RED→GREEN及独立静态审查，实际B只能在主控确认资源执行边界后一次运行，代理不得消耗B。

- [x] B1：实现代理`01a24205-c9b3-74b9-92ba-216ea6737cac`已启动，仅工程准备/三文件写权限，真实数值预算0；完成后独立审查及主控fresh验收。三个既有文件实现固定`--arx-cpu-gate-once`及具名fixture。原始collection恰model→cipher两个完整node，其他/重复/并发/retry拒；无开关仍全部poison。每次真实动作前预扣，失败不退款，同进程第二次claim拒，证据flush到现有stdout。
- [x] B2：模型六项各一次CPU seed26120411/Net/Adam/step/backward/zero_grad，42次成功forward/72rows，顺序每fit2/2/2/2/1/1/2。只登记原model所属Linear/LN及其functional嵌套和init；CPU Adam固定非foreach/fused，无closure。不得放开全局CUDA探针、采样、其他模型/optimizer/extra tensor计算。这里只验Net，不冒充runtime验收；有效区坏bit拒绝未覆盖保留披露，不偷加forward。
- [x] B3：cipher固定成功316单位+非法66预留=382<=384；SPECK/LEA/CHAM各94/88/200，包括scalar32/29/85与batch40/37/93。生产入口及helper只在正确阶段栈内，非法22/family验证必须在helper前拒；scalar reference在局部预扣，不双算旧SPECK。未知调用即拒，剩余2单位不是重试许可。
- [x] B4：人工spy验证无optin/错误选择/重复claim/超额均在真实call前拒，Ruff/strict mypy/具名工程回归与独立审查。实现代理已交付，baseline=`/tmp/arx-b-delta-baseline-zy36RrXT`、reviewdiff=`/tmp/arx-b-review-t4ui_x7f.diff`；独立review `01a24226-a58f-74b9-92ba-2173e77a7f1e`进行中。主控fresh五ARX+旧public **95 passed/3 deselected，63.02s**、三文件Ruff/strict mypy/diffcheck全exit0。实际B仍UNRUN。仅此后准备一次wall/CPU180s/RSS2GiB/tmp16MiB的launch；任何不能保证的OS边界明确记UNKNOWN，不伪称monkeypatch是sandbox、不为探路先import真实模型。
  Ruling: 本机cgroup为只读，现有`timeout`/`prlimit`能硬限wall/CPU，RSS/本次tmp只能外部短间隔采样超限即停 — 不安装或创建sandbox/driver以追求未承诺的内核隔离 — 如检查间隔内超出限额，必须披露实际峰值和超限，不能声称严格内核硬限。`RLIMIT_RSS`/地址空间上限不是RSS保证。科学key/私有采样API仍零调用；依赖库native bootstrap是否读OS熵尚未核实，不以Python poison声称整个进程OS entropy为零，此项是明确验证边界，不扩大科学数据或RNG许可。
- [x] B5：一次实际B及保存结果。fix round2/5同reviewer确认第二P1 ADDRESSED、规格/质量Approved，无新P0–P3；主控fresh **97 passed/3 deselected，66.02s**、Ruff/strict mypy三文件/diffcheck exit0。现登记**唯一一次B即将启动 / retry0**，命名临时`/tmp/arx-b-once-20261204/`，精确model→cipher两node、-s保留flush输出，180s wall/CPU、RSS2GiB/tmp16MiB采样超限终止。依赖bootstrap native熵UNKNOWN，科学key/采样API0。无论此次通过/失败/缺exit均不得重启B。原始数值断言不削弱、容差不改；任何失败/限制/cancel停止，不warmup/补跑/换参数。

**B实际关闭：PASSED_CLOSED / retry0 / 不得重跑或复用余额。** 唯一进程PID235102（timeout包装），pytest **2 passed/1.79s**，包装实际exit0，全链3.434919891995378s；无stopreason。实际6seed/Net/Adam/step/backward，42forward/72rows，参数量306049/fit、mask/LN隔离/行独立/有限梯度/原实例内存reload断言通过。cipher成功316单位+非法66预留=382（不是382真实block），各预扣账均等于完成账；三KAT、所有prefix、独立scalar/batch、多行key/顺序/单行及非法输入断言通过。helper完成0_round994/0_ror1100/0_rol2200/1_ror936/1_rol3276/2_rol9688。无正式样本/标签/TEST/GPU/SSH/Git调用；Net gate不是runtime完整数值验收。采样进程组RSS峰746770432B、tmp峰51159B，0.05s采样非内核硬峰值保证；native依赖bootstrap熵UNKNOWN，未伪称OS entropy0。
保存原始证据移入既有C/data分区：`data/arx-cpu-gate-20261204/{launch.json,stdout.log,exit.json}`，不入Git，不留新driver。stdout50360B/SHA256 `643f434af7cd914e29b67d23b1a47f25cecec6f26aaa2a66b61cb852d44c8c21`；exit285B/`3c4ab4f78a945e92e15e0f170ceb0ff212072671b9e6d3ed826645052eb89578`；launch799B/`eb7c2def9c8c267d7ab9e89ba9eb20123fcbb6490e797241046f15a09206ba04`。launch记原自有tmp路径属于实际执行事实，归档后不重写。主控saved-only解析两次totals并核reserved==completed与316/66，未再forward/加密/重算指标。`docs/provenance.json`原NOT_EXECUTED为先前工程快照尚未回填，不据此否认此节实际结果，正式freeze增量应同步状态与测试。

只读plan代理`01a241eb-84a1-74b9-92ba-21693afb1ada`已完成：指出Torch Linear默认Kaiming再Xavier、Adam lazy accelerator probe及native entropy路径需单独辨认；这些是启动审查项，不是数值通过证据。模型初始化显式公开seed仅对六模型；数据私有熵与科学采样仍0。
B独立review `01a24226-a58f-74b9-92ba-2173e77a7f1e`提出1项P1：cold Adam lazy Dynamo导入规则把不同Torch API的共同forbidden对象登记为冲突规则，不能消耗B硬闯。fix round1/5实现已返回：独立拒绝wrapper身份+人工实际规则注册RED→GREEN（代理14 passed/3 deselected，Ruff/mypy/diff0），同reviewer进行范围复审。零数值cold Dynamo导入另被既有TeacherImportBlocker拒其skiplist `find_spec`探测，未解除guard继续；这不是科学失败，B仍UNRUN。fix round1/5复审：共享poison对象P1 **ADDRESSED**、该fix规格/质量Approved；新确认cold skiplist查询P1仍open。fix round2/5仅在精确B admission后、seed前以短生命周期`importlib.util.find_spec`包装，将实际`trace_rules.add`直接调用的精确顶层tensorflow查找视为不存在；TeacherImportBlocker不改、实际import仍拒、其余查询原delegate、finally恢复、不写sys.modules sentinel。原实现代理执行零数值RED/GREEN，不用warmup/unwrap绕过真实Adam。

### CHAM公开表补核（主控已目视原图，尚未冒充完整论文复现）

KAIST书目926980直接列出原论文图片，非搜索摘要：`https://library.kaist.ac.kr/etcImg/thesis/2020/2020M020184327_A1/`。
- `2020M020184327_A1_30_t0001.png`：完整80轮、16bit word、原显示Δ=`8000 4000 0000 0000`（代理与主控均目视核）；98348 bytes/SHA256 `e089ffbd3417e41c904ab3747f6b6004f2f2ee8cee1feff934821e19c327033f`，不把80当缩减r。
- `2020M020184327_A1_32_05_Table.jpg`：双密文cIUF类28轮；差分dIUF类29轮；mIUF*13轮属不同游戏。85835 bytes/SHA256 `6dd27971db798b471686965e623de27c989e0ad2439f6b0039aa4c0a25f512de`。
- `2020M020184327_A1_35_01_Picture.jpg`：CHAM不同游戏accuracy随r的图，不能从图估读精确accuracy充当本项目baseline。160539 bytes/SHA256 `3ece667414a37feadf8a84414116ad996f38db0d8544eb48558e7028e36f1812`。
- `2020M020184327_A1_15_f0001.png`：Z0..Z3从左到右，轮偶α1/β8、奇α8/β1，与实现公开轮公式对应；图片没有证明具体实验起始轮。118801 bytes/SHA256 `fa8f32c219314f4998b1ce363c2296b8e613c43251d685440b13012ace61d4dd`。
- `2020M020184327_A1_23_05_Table.jpg`：cIUF*正类为`Enc_k(p)||Enc_k(p xor Δ)`、负类为`R||R2`，不同于mIUF*共同随机mask。84611 bytes/SHA256 `4f2a6a640526f287ba5113a6866b33f12a7126c624076311c0108f464334ce4c`。

Ruling: 推荐CHAM r28及按项目X0..X3顺序的Δ=(0x8000,0x4000,0,0)，从round0开始，保留既定逐pair独立key/单pair协议 — r28取已发表双密文游戏端点而非本项目试跑择优，r29属不同输入游戏不替换 — 原文Δ到实现列序、key抽样与起始轮的全文说明仍未完全核实，故这是有明确本地协议的文献启发适配，不声称逐项复现或匹配文献accuracy；正式冻结须明确披露而非伪造证据。负类两次独立均匀明文在同key置换下给两独立均匀密文，条件于key亦成立；这是分布等价论证，不是论文采用该生成实现的事实。图片filename数字不当印刷页/表号。原图正常公开读取，无viewer/下载限制绕过。

补充方法核对（只读代理`01a2420e-cfcc-74b9-92ba-2170a18ea662`已完成，零科学执行）：上段r28是已发表端点的暂建议，不是已冻结任务。最终推荐**r25**，其cIUF*公开曲线仍处下降过渡区；r28已近随机，第一轮可能主要检验是否能测出弱信号，而非接线效应。采用r25与LEA选r10而非r11的原则一致，但不同密码难度/训练成本不因此相等；不从曲线估读精确accuracy。r25选择依据和本地字序/起轮/key约定均在任何本地science前提出，不能称无难度选择偏差、完整论文复现或逐项匹配baseline。**r25推荐取代r28暂建议**；只候选这一组，不进行真实轮数/差分扫描，不为弱结果补救。具体本地定义：CHAM64/128-80，i=0..24，16-bit状态列X0..X3按轮图从左至右，Δ=(0x8000,0x4000,0,0)，规范大端每字/MSB0，与既定perpair私有key及负类协议不变；正式冻结仍需把此适配边界和现场执行/发布缺项一次交付确认。

### C集中执行合同（用户已回复“是”批准，尚未启动）

**当前授权覆盖下列原提案全部范围。** 用户对主控集中确认“冻结CHAM r25本地适配、限定本地Git提交/发布、SSH至训练机、准入GPU0并执行6fit及saved-only取回”明确回复“是”。这不新增fit、retry、warmup、安装、备用卡或B门禁额度。旧段落中的未授权/未冻结表述保留为阶段历史，以本节和当前顶层状态为准。保留受保护设计原字节，适配和权限变化只记本账本/既有来源记录。

- [x] C1：最小正式freeze（配置/启动身份/既有来源及必要测试），独立范围审查和主控fresh非science验证。主控fresh **104 passed/3 deselected，65.81s**，22Python Ruff/strict mypy/diffcheck均exit0，actual -S-B stdlib正式check在import/process/device/write审计下exit0；旧具名回归83通过/原同名基线1失败13.75s。独立review`01a243fe-554c-74b9-92ba-217d47424e07`静态freeze主体Approved，确认C4报告披露P2尚open：native三文件未承载CHAM本地适配/非复现声明。Ruling：最小扩大范围到已有report.py与test_arx_cli.py，按saved正式身份补方法限制，不更改训练/指标或旧render — 交付三文件必须独立说明已批准适配，不能只指向README — 若错误会误标人工fixture，因此加正式/人工两类纯渲染断言并复审。
- [ ] C2：一次限定路径本地commit/push至下列新ref，复核实际发布SHA/源码闭包，保留无关dirty文件与主库index。
- [ ] C3：一个background experiment代理完成现场准入→Git-only同步→一次nativeCLI→只读监控/取消→saved-only取回；不重启失败/未知任务。
- [ ] C4：主控核原生exit、保存JSON/SHA/身份/计数并交付native三文件与8765链接，不触发科学重算。

C1实现代理`01a243ed-5ab8-74b9-92ba-2179cf9a7443`交付后正在同步一项旧测试前提，仅既有配方/CLI/application/source/三测试/README/provenance及唯一新正式config的写权限，无science/SSH/Git权限。初验103通过/1失败/3science未选：`test_manual_recipe_is_not_official`仍预期未冻结错误，但当前应为精确身份拒绝，生产拒绝行为正确。Ruling：允许仅更新此具名测试的错误码断言，保留人工配方合法/official拒绝和独立None路径覆盖 — 正式freeze使旧测试前提过时，不修改训练算法/owner或放宽拒绝 — 若判断错误，独立review与fresh覆盖需拦截。独立review与parent验收尚未完成。
C1已完成：实现代理同会话修复P2，`report.py`仅render_arx按saved run/method/namespace/tasks身份披露CHAM本地r25适配/非论文复现，不误标人工r1/r3，不读当前全局FORMAL_RECIPE；旧render保持。fix round1/5（1 addressed/0 open），独立review`01a243fe-554c-74b9-92ba-217d47424e07`规格/质量Approved，fix无新P0–P3。主控final fresh六具名文件 **113 passed/3 deselected，67.45s**，fix两文件Ruff/strict mypy/diff0；此前22Python全statics0。77保护source/docs、58旧configs、主库和工作树index均保持；B归档三文件SHA仍正确。没有重跑数值门禁。唯一新增正式config已在限定发布清单，共27路径（22Python+README/provenance/config+本计划/受保护设计）。

C3唯一执行代理`01a243ef-d161-74b9-92ba-217ba492f59f`已完成首阶段只读现场准备，**READY_WAITING_RELEASE**：SSH/hostname/G盘路径通过、目标root不存在、G盘free3416.55GiB、原生Python3.13.3/torch2.7.1+cu118/numpy2.4.0元数据可见、Git2.47.0可用，未import科学包或查GPU。当前只等正式发布SHA后续同会话；现场GPU0 UUID/阈值和实际依赖健康尚未核实，不以元数据替代启动验收。没有远端写入、同步或训练。

以下保留原提案的精确值，现由此次“是”授权：

- 任务固定SPECK r7/既定Δ、LEA r10/既定Δ、CHAM64/128-80 r25/Δ=(8000,4000,0000,0000)，后者为上述文献启发的明确本地协议，不声称全文逐项复现。三任务×generic/wired=6fit、10epoch、单init、retry0/dispatch1，预算向量不变，弱结果不追加。
- 仅必要本地freeze增量：已有config/source/provenance/tests及唯一`configs/innovation1-arx-public-adapter.json`；独立审查与非science回归，不再次运行已关闭B。最终源码闭包随freeze重核，不把旧B数据改作新前向/训练。
- 提议run_id=`innovation1-arx-public-adapter-20261204-01`；namespace=`innovation1-arx-public-adapter-v1-20261204`；output_root=`G:\lxy\shared-m-cipher-nd-runs\20261204-arx-public-adapter-01`。本地接收B/runs/received/<run-id>/；native三文件交付`/workspace/result/<run-id>/`，只读SHA/JSON，不evaluate/loadbinary。
- 请求一次本地限定commit+push到新release ref=`refs/heads/release/innovation1-arx-public-adapter-20261204`，不改历史release/主分支/无关dirty文档/全局Git配置；Windows仅fetch exact commit和checkout。无SSH源码传包、远端commit/push、安装或自动retry。
- 请求SSH至已配置alias=`lxy-a6000`、expectedhost=`DESKTOP-BBLPACJ`，只在G:\lxy下生成文件。GPU拟固定physical0/UUID=`GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`（仅历史身份提案，须新现场核对）；free>=24000MiB/util<=30%、no-wait/no-fallback，不符即停。现有Python/CUDA依赖现场核可用，不现场安装/升级。
- 一名background experiment代理负责exact Git同步→一次nativeCLI→只读监控/用户取消本任务→saved-only取回。PowerShell直接native调用并记录`$global:LASTEXITCODE`，不继承旧wrapper偏差；缺exit为UNKNOWN，不续跑。取消只作用本run拥有PID及其子进程，先停新工作后核实际终态，不碰其他任务。main不SSH轮询，不造永久remote runner/monitor/retrieve框架。原生wall28800/CPU57600/fit3600为协作上限，不称硬deadline。

## 自审、进度与Rulings（唯一账本）

- 覆盖：spec§3/9→Task2/A/B，§4/5→Task1，§6.1→Task3，§6.2/6.3/7→Task4，§8入口/产物→Task4/C。Task1/2/3/4工程验收完成；无数值/正式运行验收，已知旧布局失败保留。
- 类型链：公开`ArxWiring→ArxNet→ArxRuntime`；私有`ArxTask/Batch/Replay→owner`；scoring只收logit/label，report只收保存JSON。没有为了少文件把秘密/指标/报告塞进模型或训练循环。
- 实现按既定内置general-purpose委派，任务串行避免共享guard改动冲突；审查/验收证据留对话，简短结论回填本账本。

Task1: complete（working diff，未提交）。实现Agent `01a24106-8e68-74b9-92ba-21466d92a90e`，独立审查 `01a24117-ae79-74b9-92ba-214ca2bd5129`：规格/质量均Approved，无P0–P3。主控fresh具名pytest **6 passed/1 deselected**，Ruff与strict mypy四文件、diffcheck均exit0；五项保护SHA保持。三新文件+一guard窄改。静态参数量只是声明算术；真实数值/seed/optimizer/checkpoint规范buffer与精确gate放行归Task4/B，不冒充已验。审查无法核验的工作树/执行范围已由主控status与实际命令核对；RED为代理报告证据，不重放已实现接口。

Task2: 实现Agent `01a2411e-1bcc-74b9-92ba-214e5c111be7`；主控fresh **8 passed/2 deselected**、Ruff/strict mypy五文件/diffcheck均exit0，旧SPECK两函数逐字、旧provenance全部记录和58配置字节保持。独立审查 `01a2412a-8071-74b9-92ba-2150b1f03774` 发现两项P2：新增全局SPECK poison漏分旧invalid参数测试；CHAM来源误写little-endian，应为Crypto++字节接口big-endian，numeric words不改。fix round 1/5完成（2 addressed/0 open），同一审查代理规格/质量Approved；主控fresh **9 passed/3 deselected**（含旧public坐标）、Ruff/strict mypy两个修复py/diffcheck均exit0。不解除保护、不执行科学。Task2: complete（working diff，未提交）。一次主控parity断言误把新来源记录视作追加尾部，实际插在头部；按真实结构修正断言后通过，未改产品。

Ruling: Task3过早发出后立即收束为只读接口准备 — Task2共享guard修复尚待复审，不能并行写 — Task3代理已确认零写入/零测试；Task2验收后恢复同会话，不重复实现。若调度错误会造成共享文件冲突，故不得重叠。

Task3: 实现Agent `01a24136-94cc-74b9-92ba-2157baec810f`，三新文件+I/tests/conftest.py具名ARX guard。主控fresh **27 passed/2 deselected**、Ruff/strict mypy四文件/diffcheck均exit0；独立审查 `01a2414e-ef2e-74b9-92ba-2158acf73273`发现三P2：可信资源Stopped分类被吞、KeyboardInterrupt未永久关provider、实际metadataJSON在np.load后才验；fix round1/5完成（3 addressed/0 open），同代理规格/质量Approved，主控fresh **38 passed/2 deselected**、Ruff/strict mypy两修复文件/diffcheck均exit0。Task3: complete（working diff，未提交）。生产FORMAL_RECIPE仍None；真实采样/RNG/模型计算0。下游API为batch.digest()、ArxEpoch及精确六fit selection；Task4不得猜结构。下游必须补ArxResources线程字段/未冻结device_kind验证衔接，当前不作设备故障结论。

Task4: 实现Agent `01a2416b-be0a-74b9-92ba-2161be0e9374`已交付，独立审查 `01a241a4-62e3-74b9-92ba-216227a1ff8f`规格/质量Approved，无P0–P3；全变更独立审查与最终验收尚待完成（两者显式subopenai/gpt-6.1-sol:high）。主控fresh五具名ARX **90 passed/2 deselected**（含clean-source真实CLI/owner假闭环），Ruff/strict mypy十二文件/diffcheck exit0。具名旧布局+CLI回归 **83 passed/1 failed**，唯一仍为已记录duplicate-name基线（现155个名/154唯一），不称全绿。4个新增文件和既定窄改列表；data的精确六项selection/ArxEpoch/metadata已交接，加入可信Stopped、取消关闭、pre-load JSON约束。只准人工替身，无数值/正式/远端/发布授权。Task3验收后主控再次核五保护SHA、58旧配置、全部旧来源与SPECK两函数均保持；临时Task3审查diff已清理。配置闭包比较使用新的带路径与NUL分隔编码，SHA不同于旧编码不是配置变更。

最终工程核对（全变更审查 `01a241b2-6e49-74b9-92ba-2164caf327f4`规格/质量Approved，无本次引入P0–P3，无fix wave）：主控Ruff/strict mypy **全部22个改动Python文件**和diffcheck均exit0。旧SPECK2函数/scoring5函数/render body逐字相同；人工成功/失败savedJSON的旧render三文件输出字节相同。58旧配置/旧来源记录/五保护SHA/HEAD保持；新增恰8源码+5测试。原生 `python -S -B -m cipher_lab check/run --plugin cipher_lab_plugins.innovation1.cli` 对临时人工配方均exit2、`ARX_PROTOCOL_NOT_FROZEN`，root不存在；无科学包可用环境也可早拒，人工CHAM r3不构成正式任务。主控临时目录已清理。最终审查不独立背书执行结果/原SHA的事项，已由本节主控fresh测试、全部22文件statics、字节parity和来源pin证据闭环；数值/真实设备/正式合同依然明确未验，不伪装结案。Task4: complete（working diff，未提交）。审查后最终fresh具名回归含旧public坐标 **91 passed/3 deselected，76.21s**，pytest/diffcheck exit0；科学case未执行，临时review diff与验证目录已清理。Ready范围仅本地工程实现，不进入merge/push菜单：完整旧布局并非绿，且无Git发布授权；工作树与唯一ledger保留。

### 实施前接口/冲突核对

|范围|生产/消费与结论|
|---|---|
|Task1自身|纯公开图与Torch模型分离；inert拓扑不替代mask/梯度数值，science保留不运行|
|Task2自身|同word-row接口、各算法真实字宽；静态通过不称KAT通过|
|Task3自身|独立ArxTask/Batch而非旧64bit类型；生产配方缺CHAM保持拒绝，fixture才可人工实例|
|Task4自身|runtime/owner与共享scoring/report职责分离；不复用旧release/reconstruct路径|
|1↔2|共享guard文件按任务串行更新；无算法→模型依赖|
|1↔3|s/w/MSB0/padding一致；data从规范8/16bytes生成固定FP32输入|
|1↔4|ArxWiring/Net固定buffer集合与严格checkpoint身份一致|
|2↔3|三算法word-row被data oracle消费；key每row、pair内共享、计数data负责|
|2↔4|owner不直接调用密码；真实入口只能经晚factory与source closure|
|3↔4|provider/replay/task/recipe由owner显式接收；缺正式配方仍可替身验证，无生产绕过|

基线实测：具名布局+旧expert/compare CLI共84项，83通过，1个既存失败`test_no_duplicate_owner_test_module_names`：旧`tests/test_structure_experts.py`和`I/tests/test_structure_experts.py`同名。发生在新增产品文件前；不为本轮顺手改名/放宽测试，后续报告单列。临时基线目录已删除。

Ruling: 继续实施但保留已证实的既存同名基线失败 — 不属于新ARX语义且用户限制无关改动 — 若它影响具名ARX测试收集须重新处理，不能宣称全套测试干净。
Ruling: 使用既有linked detached工作树与本计划作为唯一ledger；任务要求直接进Agent提示，审查只用一次性/tmp diff — 用户明确不再建立SDD/brief/report树，不commit — 错误代价是少一套可持久恢复包装，以本账本和实际diff补足。

**Ruling 1 — 设计认可不等于执行许可。** 保留原记录：用户“是”认可设计，先复核计划；解释错误的代价是多一次确认，不是擅用算力。
**Ruling 2 — CHAM未定不创建正式配方。** 保留三任务和fail-closed；错误代价是实现暂时不能正式运行，不是猜值污染科学协议。
**Ruling 3 — 数值验收另批。** 替身测试不证明密码/mask/梯度正确；预算不足就停，不能自动重试。
**Ruling 4 — 减重复，不硬凑单文件。** 用户要求精简后，删除独立metrics/report/fixture包及按步骤拆开的测试文件，采用8源码+5测试、以后1配置；沿用既有职责入口。若实际职责容不下，先报告具体原因，不能偷偷增文件或把逻辑堆成巨型owner。
