# 薄插件复用 src：实现计划与唯一进度账本

> **For agentic workers:** 使用 subagent-driven-development，逐项 TDD、独立审查；不提交 Git。

**Goal:** 插件直接使用 src 数据与更新能力，只补当前必需缺口，撤掉重复执行器。
**Architecture:** src 负责采样、输入编码和单步更新；新 `cipher_lab_plugins.arx_pairs` 仅配置、组装独立 fit、DEV/TEST 时序和调用现有产物/评分函数。不恢复旧 ARX Provider/Batch/Replay/Runtime/Owner。
**Tech Stack:** 现有 Python/NumPy/PyTorch，无新增依赖。
**Spec:** 本文“已批准设计”（用户于本次回复“可以”批准本地实现）；旧科学方法见 2026-12-04-arx-public-adapter-design.md，仅沿用模型及采样/选模含义，不继承其执行器和运行许可。

## 已批准设计

- 选择薄插件直接复用 src；拒绝继续精修旧执行器、整套搬到 src、另建框架三种做法。
- 单 pair 采样返回普通密文数组和标签；每份数据编码一次、紧凑 uint8 bit 缓存，batch 才转换 FP32/搬设备。无每批 digest、不可变包装/重复完整复制。
- `train_step` 支持显式 CUDA 路径，复用初始化/Adam/更新/BestSelection；必要数值、预算、完成计数保留，批内不扫描源码、不哈希整个 run.json、不写完整快照。
- 插件只组装三任务×两模式，完整检查及保存限定启动、epoch末、best保存/加载和终态。批内进度在内存，故进程硬崩溃的未落盘进度未知；不为零丢失保证引入每批耐久记录。
- 新入口沿用 src/plugin_cli.py 的 `--plugin` 调度；新配置不能指向已关闭运行的身份/目录，不自动读取旧权重或旧数据。

## Global Constraints

- T=/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning；全部产品修改在 T/cipher-lab；保留当前四份 dirty 文档、旧源码/结果/配置，不 reset/clean/stash/delete，不 commit/push。
- 模型/公开接线/现有 SPECK、LEA、CHAM 算法不改；不复制算法。
- SPECK64/128 r7 Δ=(0x80,0x80000000)；LEA128/128 r10 Δ=(0x80000000,0x80000000,0x80000000,0x80000004)；CHAM64/128-80 r25 Δ=(0x8000,0x4000,0,0)，后者是文献启发本地适配。
- 每行一个 pair、独立私有128bit key、pair两侧共用key；正类固定非零Δ、负类独立均匀明文，两类均加密两侧；每份面板正负各N/2、N为正偶数。key不返回/不进入模型，公开seed不派生key。新实现的数据序列不冒充旧数据的逐字节复现。
- 每 task generic/wired共享同面板及同序batch，但模型/optimizer/DEV-best各自独立；保留原 FP32/BCE/Adam(.9,.999)/eps1e-8/wd0/clip1/不AMSGrad及逐fit cosine LR，DEV严格更小BCE、平局早轮；六fit完成并各自加载best后才生成/访问TEST。
- src不得依赖插件；不新增workflow/registry/provider/runtime/owner状态机、后台线程/预取器或公共转发层；不将旧大型执行器迁入src。
- 此次仅本地工程：人工数组、注入假cipher/private-RNG/训练依赖；禁止真实cipher/RNG/NN前向或optimizer更新/GPU/SSH/安装/发布/新数据实验。旧数值门禁永久关闭。CUDA只验调用及同步顺序，不冒充硬件实测。
- 只运行具名pytest文件/节点，默认隔离guard不放宽；不得裸pytest/全目录收集。测试替身不声称沙箱。Ruff/strict mypy/diff检查；最后干净临时源码CLI假闭环。
- 不复用旧 TrainingRecord 的每批guard/snapshot。RunStore/Meter保留原实现，改变的是新调用位置，不取消其fsync/身份约束。

## Review Focus

- word16/32、MSB0/实际字宽和padding正确，LEA128bit输入不截断。
- 单pair标签规则及私有key不泄露；oracle失败不退款、不悄悄重试。
- CUDA同步成功后才记完成；更新已完成后的检查失败不抹掉事实，不更改旧CPU默认行为。
- 无batch级源码/整run哈希/耐久快照；编码次数、同序复用可以用spy核实。
- 六独立fit与晚TEST；checkpoint读回复用已有codec、严格state/fixedbuffer加载，不兼容时小适配、不复制现有codec。

## Task 1：src 的单pair采样及紧凑输入

**Files:** 新 `src/cipher_lab/data/single_pair.py`、`src/cipher_lab/representations/arx_input.py`、`tests/test_single_pair_data.py`。如需guard仅可最小增加新测试模块的既有隔离接入，不放宽science保护。
**Interfaces:**
- `sample_pairs(rows: int, difference: tuple[int,...], word_bits: int, rounds: int, *, oracle, private_bytes, rng, meter) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]`。ciphertext `[N,2,s*w/8]` 每字大端，labels `[N,1]`；接收外部已建公开 NumPy Generator，cipher/private/Meter均注入。
- `encode_pairs(ciphertext, *, words: int, word_bits: int) -> NDArray[np.uint8]`，输出 `[N,2,4,32]` MSB0零padding；该函数无模型、I/O、插件依赖。
- 仅基本参数/shape/dtype边界检查；chunk≤32768pair，面板标签各N/2并一次shuffle，使用向量化公开明文生成，不逐行构造JSON/SHA或Random对象。16bytes/pair私有请求保持精确；2N先reserve，分两侧成功后complete；key用后局部释放。无数据身份包装、哈希、文件存储。
- [ ] RED：人工rng/private字节序列与spy oracle核正负类、两侧key相同/行间独立、2N记账、失败不退款；人工字节核16/32字宽、MSB0/补零/LEA128bit与非法shape拒绝。
- [ ] 最小实现；GREEN运行 `tests/test_single_pair_data.py`（具名guard环境），Ruff/strict mypy三文件。
- [ ] 独立任务审查、主控fresh验证并回填；不commit。

## Task 2：复用 src 单步更新，保留CPU默认

**Files:** 修改 `src/cipher_lab/training/steps.py`，新 `tests/test_train_step_device.py`；现有训练回归只跑无真实更新的具名节点。
**Interface:** 保留 `train_step` 既有位置参数和 `forward`；新增可选 `device` 指定路径，默认CPU原行为不变。支持同deviceFP32输入/标签和模型；显式CUDA时前向和optimizer完成位置做必要同步，原Meter记账不重复。优化器等保持由调用方构造。
- [ ] RED：假tensor/forward/optimizer/Meter验证CPU兼容、显式CUDA device约束、同步在complete之前、同步失败不虚报完成；无真实NN/optimizer。
- [ ] 最小实现，无源码/存储依赖；复用已有BCE/backward/clip/step，不复制一份函数。
- [ ] GREEN具名 `tests/test_train_step_device.py`；Ruff/strict mypy两文件；独立审查及主控fresh；不commit。

## Task 3：新薄插件装配与验收

**Files:** 新 `plugins/cipher_lab_plugins/arx_pairs/config.py`、`application.py`、`training.py`、`tests/test_arx_pairs_plugin.py`；一个完整静态 `configs/arx-pairs.json` 和README简短入口说明。namespace package不加空__init__；不改旧ARX执行器。仅允许在已有 `innovation1/report.py::render_arx` 增加新saved-method的方法/CHAM说明分支，旧输出逐字保持，相关断言放新测试，不新建report/codec模块。
**Interfaces:** `application.main(argv)->int` 沿用 `python -m cipher_lab check/run --plugin cipher_lab_plugins.arx_pairs.application`；`training.run(config,store,meter,*,device,oracles,private_bytes)->dict` 只显式装配/循环，无新Runtime/Owner对象。
- 配置纯stdlib解析基本字段/范围：三固定task与两mode；TRAIN/DEV/TEST量、batch/epoch、seed、输出预算和device；不写主机/GPU UUID到科学配方，不重造审批。模型和oracle按三项明确接线，不加registry。新method/namespace=`arx-pairs-src-v1`，root/id显式CLI参数不沿用旧ID；完整JSON仅静态未来配方，无新运行授权。TRAIN需整batch且各split正偶数；init/sample/shuffle默认26120411/26120421/26120431，TRAIN1048576/DEV131072/TEST262144、epoch10/batch2048/eval4096。资源限额配置显式给出，仅能力非许可。
- 配置不重复旧巨型dataclass树；三任务常量公开字段足够，不import旧ArxRecipe/官方冻结执行身份。基本解析只启动一次，LR表一次算好，不每batch重新validate配方。
- 新配置方法/namespace/runID与旧已关闭周期不同；新入口只具有工程能力，不把静态配置视为正式训练授权。不重新冻结旧时间预算为“已批准新周期”。
- 复用Task1/2和src `initialized_network/make_optimizer/BestSelection/ArxNet/build_wiring/Meter/RunStore`；CPU单次初始化后移device。每task的TRAIN/DEV数据只生成和编码一次，两mode共享；每epoch顺序用同shuffle seed+epoch域，避免逐行hash/打包，batch仅索引/astype/设备拷贝。
- Adam/评估阈值logit>=0/FP64指标沿用方法；直接import现有 `innovation1.scoring.score_logits/paired_scores`、`checkpoint.encode`、`single_train.weights.decode_state`及适配的纯report，不复制codec/指标。已有report若依赖旧owner结构，可用小映射适配，不大规模重写。
- 边界处保存checkpoint并通过RunStore已注册SHA读回，decode_state核metadata/state/fixedbuffer并load原model，保留原model/optimizer对象，无重建/回退/恢复optimizer；冻结只需边界核对，不每批hash模型。固定buffer参照只在构造时独立clone，模板learned参数只核shape/dtype；不把当前可能改坏的buffer作为可信参照。
- 复用已有innovation1.source.source_identity作为共享依赖闭包，在其返回映射上加入本插件三个py文件（启动/边界调用），不再造source模块/通用registry。跨平台RSS复用innovation1.resources.production_rss_bytes，Meter及RunStore不改。
- 轻量batch预算/计数/已完成事实在内存；epoch末保存曲线与进度，best变更保存权重；启动/best读写/终态核身份。失败保留部分完成数及UNKNOWN标记，不自动retry或TEST；六fit全部完成才能生成TEST，TEST同task两mode共享。
- [ ] RED：假采样/模型/更新依赖核真实组装路径确实调用src、六独立fit、输入只编码一次/同序、选模/lateTEST；断言hotpath无源码扫描/run哈希/快照。checkpoint错identity/fixedbuffer拒绝；check无科学import/设备探针/写盘。
- [ ] 最小实现及GREEN；具名新测试与Task1/2回归，全部改动Ruff/strict mypy；干净源码副本真实CLI→假依赖小闭环，独立审查；科学执行/GPU/SSH/发布均0。

## 进度、冲突预检与Rulings

| 范围 | 生产/消费与决定 |
|---|---|
|Task1自身|数组采样/编码独立；所有科学依赖注入，测试只人工fixture。|
|Task2自身|扩展同一train_step，不新增更新器；保留旧CPU默认；同步顺序人工验证不证明GPU性能。|
|Task3自身|装配/时序/已有存储与codec调用，禁止重复执行器与身份框架。|
|1→3|普通uint8密文/标签→一次编码缓存→batchFP32；无需Batch/Replay。|
|2→3|原train_step+显式device；核心不依赖插件；两个任务串行避免接口漂移。|
|1↔2|无共享产品文件；验收统一科学零调用guard。|

Ruling: 当前用户“可以”已批准三项边界和本地实现，不再问逐项是否继续；使用本文一个设计/计划/进度文件，委派直接带任务，不增brief/report目录；临时diff和日志仅用一个临时目录 — 用户要求简洁且原隔离工作树已存在 — 如接口实际缺口超本范围，先报告而非扩框架。
Ruling: 本文写入是已批准方案的落盘，旧设计/账本/四份dirty文档逐字保留；无Git提交/发布 — 不覆盖历史 — 最后报告实际新增行数/文件数和未实测设备。

Task1 implementer: `01a244e5-7d3d-74b9-92ba-218bea194c4d`，仅三个具名文件；人工fixture/TDD，临时日志 `/tmp/arx-src-reuse-tOPC7581/`。基线具名配置+BestSelection **243 passed/0.80s**；原677个tracked文件SHA已留临时baseline，四份dirty文档不改。
Ruling: Task1首稿54人工测试通过但parent发现Bernoulli标签会改变原精确N/2平衡；审查前已退回同agent补回整面板平衡标签及odd/empty/nonzeroΔ约束 — 保持已批准科学语义，不是增加新校验体系 — 三文件范围不扩大。

- [x] Task1 implemented/reviewed/parent-verified：三新文件，产品约101行；balanced修复RED12failed/50passed→GREEN62passed。独立review `01a244f4-861f-74b9-92ba-218c7295456b` SpecCompliance/TaskQuality Approved，无P0–P3；parent fresh具名62通过、三文件Ruff/strict mypy通过。无科学执行、无guard修改。
Task2 implementer: `01a244f9-b5b7-74b9-92ba-218ef8f20669`，仅steps.py及新具名测试，已启动。
Task2首稿parent fresh与Task1合并 **136 passed**，Ruff/mypy两文件通过；独立review `01a24501-d820-74b9-92ba-2191d68e61ac` P2：浮点buffer未限FP32（整数/bool允许），已退回原agent最小条件修正与人工dtype回归；fix round1进行中。旧science未运行。
- [x] Task2 implemented/reviewed/parent-verified：fix round1/5，1 addressed/0 open；RED8failed/78passed→GREEN90passed；同reviewer复审双Approved，无修复新P0–P3。parent fresh Task1+Task2+旧safeSelection **152 passed**、Ruff/strict mypy两文件通过、diffcheck通过。CUDA仅假调用顺序。
Task3 implementer: `01a2450c-5281-74b9-92ba-2193339a495b`；已开始新三py薄插件、一个新测试/配置及README、已有report最小newmethod分支。不改Task1/2或旧ARX执行器，不新增codec/Source/Runtime等模块。
Ruling: parent检查Task3首稿发现按epoch衰减到0的LR不符合原逐update cosine到0.0001，已要求原agent在交付前改回精确公式并补人工更新序列断言 — 工程简化不改变优化科学语义 — 不扩大文件范围，不开始新数值试验。
Task3首稿：32新人工测试/combined184/cleanCLI4，5py statics通过；parent fresh加旧配置共 **423 passed/2.86s**、10py Ruff/strict mypy通过，clean-source真实CLI→假依赖闭环 **4 passed/0.89s**。原677tracked中仅批准README/report/steps三文件变化，四dirty文档保持。
独立review `01a24525-4994-74b9-92ba-21948da38936` 双Needsfixes，2P2：source查询ArtifactError不封store却直抛丢终态完成记录；全局defaultdtype/device可能影响CPU/FP32初始化。fix round1已退回同agent，仅training/newtest边界最小修复，不扩检查体系。
- [x] Task3 implemented/reviewed/parent-verified：fix round1/5，2 addressed/0 open，RED3failed→GREEN35passed；同reviewer复审双Approved，无新P0–P3。parent fresh三新测试+旧config/selection **426 passed**、全部10py Ruff/strict mypy通过、diffcheck通过。全变更review `01a24537-41dd-74b9-92ba-2196c6b8f6cf` 已启动；未commit/科学/远端。
- [x] 全变更独立审查与fresh工程验收：review `01a24537-41dd-74b9-92ba-2196c6b8f6cf` 双Approved，未发现本次P0–P3，无最终fix wave。parent最终具名新测试/旧config+safeSelection/旧ARX CLI+report合并 **461 passed/18.18s**；全部10py Ruff/strict mypy通过，diffcheck通过。干净临时源码真实CLI→假依赖成功/STOPPED/FAILED及静态导入审计 **4 passed/0.89s**。

**交付范围：** 新src采样76行/编码27行，既有steps同一train_step约+25行；新薄插件三个py合计391行（config74/application94/training223），现有report增加16行，三个新测试、一个静态JSON、README短说明。一个计划兼设计/ledger，不增报告树。新方法`arx-pairs-src-v1`；旧执行器废弃未重启未删除。缺失codec/评分直接复用既有小函数，无新Provider/Runtime/Owner/Replay/registry。

**保留与边界：** parent与开工677tracked字节比对，仅README/report/steps三个批准tracked文件变化，其余674保持（含四份dirty文档）；原HEAD `3bd074ee9c673ed73349496eb1b38e1c62055ba0`、index未变，无commit/push。科学cipher/NN/optimizer/GPU/SSH执行0；人工fixture/静态CUDA顺序不是数值/设备/性能证明。旧已知重复测试owner名失败不在本次具名选择，未修也不宣称全目录pytest绿。所有研究运行许可仍关闭。

**决定汇总：** 沿用现有隔离工作树和本单一账本（不创建工作树/提交/文档树）；补回原平衡标签及精确逐updateLR（不改科学语义）；普通数组缓存替代包装，完整检查移到明确边界（硬崩溃未落盘进度UNKNOWN）。错误代价分别是未提交工作需保留、接口需后续授权数值实测、无法恢复未保存的batch进度；不以此承诺速度或重训成功。

本地工程状态：COMPLETE_REVIEWED / FAKE_ENGINEERING_ONLY；以下为之后新增的明确运行授权，不改写前述历史许可状态。

## 新周期执行授权（2026-12-05，当前用户“现在开始训练”及“是”）

用户已要求训练，并明确同意一次限定本地commit及推送新release分支，随后同一后台agent同步/启动/监控/取回。不再重复询问训练意图。

- 新run_id=`arx-pairs-src-v1-20261205-01`；新root=`G:\lxy\shared-m-cipher-nd-runs\20261205-arx-pairs-src-01`；新release=`refs/heads/release/arx-pairs-src-20261205`。不读旧面板/权重、不续旧周期。
- 精确使用`configs/arx-pairs.json`：三密码×generic/wired六独立fit、每项10epoch/5120updates，合计30720updates；每task TRAIN1048576/DEV131072/lateTEST262144，batch2048/eval4096；总forward上限72351744、realblocks8650752、null0，retry0/dispatch1。
- 全局协作墙钟28800s/CPU57600s/RSS8GiB/产物2GiB/CUDA allocator20GiB；本配置无单fit3600s门禁，不继承旧周期单fit限制；不保证8小时内完成，无自动延长。
- 主机`lxy-a6000`/`DESKTOP-BBLPACJ`，仅GPU0（UUID由一次现场查卡确认）→逻辑cuda:0；阈值free>=24000MiB/util<=30%，no-wait/不换卡。除必要已有软件可用性检查，不安装、跑benchmark、warmup或重开旧数值门禁。
- 本地仅提交本轮13个批准路径（产品/配置/测试/README/本账本），保留四份dirty旧文档，推送一个新release ref；远端Git检出这个确切commit到新root/repo，不改运行中的检出。源码不经SCP传递。
- 一名background experiment agent负责SSH/Git同步→直接native CLI→基本日志/实际LASTEXITCODE→只读监控→saved-only取回；主控不另SSH轮询。远端只留最小启动PS/PID/日志/exit，非新调度框架。未知不重跑，不自动停无关进程，用户取消只终止本任务PID树。
- 取回B/runs/received/<id>/，保留原data/models/result及基本日志；不evaluate、不load权重/数组、不重算指标；原三报告交付/workspace/result/<id>/并复用8765校验HTTP。结束即关闭余量，STOPPED/FAILED/UNKNOWN不当科学阴性。

执行状态：PUBLISHED / REMOTE_SYNC_LAUNCH_IN_PROGRESS。本地一次限定13路径commit `0b41bbf8ed8616d646d1610441e6b207a3f0c08a`（parent `3bd074ee9c673ed73349496eb1b38e1c62055ba0`），一次push新ref `refs/heads/release/arx-pairs-src-20261205`，ls-remote核对exactSHA；无合并/历史改写。四份dirty文档及main index保持，own index提交后为空。configSHA=`4baeb00c4bcfb60e270070ca216d8a6cacaafb6ea13414ff7ca62682edbf74b6`。发布前fresh具名461测试/10py Ruff/mypy/diffcheck通过。

唯一后台owner `01a24589-60e2-74b9-92ba-21998cb28845` 已获exactSHA，负责同步→启动→监控→取回。09:30Z只读readiness SSH/host/G-root/新root不存在/Python3.13.3(user-site可见)/Torch2.7.1+cu118及NumPy2.4.0 metadata/Git2.47.0通过。随后exactHEAD/configSHA/clean checkout确认；09:34:14Z一次GPU0准入free46184MiB/util4%通过。09:34:56Z提交分离PowerShell启动请求，SSH exit0仅输出CLIXML，无launcher PID或native启动证据；09:35Z起TCP连接超时。主控13:25Z与14:05Z直接SSH同样exit255/连接超时，远端查询未执行。不把监控进程存活或SSH命令返回0当训练启动。本段为提交之后的本地进度更新，不再次commit/push。

### 本周期终态（17:16Z恢复后的只读证据）

后台owner于17:16:23Z重新连通，回报root只含repo及launch.ps1；launcher PID文件/native.log/native.exit/本任务进程均未见，未保存data/models/result。记录位于B/runs/received/arx-pairs-src-v1-20261205-01/{status.json,launch.json,terminate_evidence.txt}；parent已逐份读本地记录。Git源码同步成功，但本轮没有可用训练结果，native exit仍UNKNOWN；无报告可交付，不造空报告。

证据强度修正：agent用“native从未启动”概括，但缺失日志、事后无进程只能确认当前未运行、未取得成功启动或科学执行证据，不能证明历史上进程绝未短暂创建。saved_counts中的0仅为保存产物计数，不伪称实测updates/科学调用0；无训练数值/准确率结论。网络失联的根因尚未查明，不等同GPU故障或训练报错。

分类：CLOSED_UNKNOWN_LAUNCH_UNCONFIRMED / NO_SAVED_TRAINING_RESULTS。启动请求仅一次，未重发/重试/换卡/修改远端配置，未动无关训练；本周期及未用时间/fit余量关闭。旧CPU gate保持关闭。此终态仅本地账本更新，不commit/push。

### 第二次启动：用户新授权“现在重新跑”（2026-12-05T18:31Z之后）

此为新一次有界启动，不复用前轮余额：同一已发布源码 `0b41bbf8ed8616d646d1610441e6b207a3f0c08a`、同一 `configs/arx-pairs.json` 和六fit/10epoch/总墙钟28800s等预算，retry0，不改模型/配方、不新增发布/安装/诊断训练。新run=`arx-pairs-src-v1-20261205-02`，新root=`G:\lxy\shared-m-cipher-nd-runs\20261205-arx-pairs-src-02`；复用第一轮已Git检出的只读exact repo，不改动任何历史产物。

启动使用保持连接的直接SSH/native Python调用，不使用先前未确认的远端Start-Process分离方式。先核旧任务未运行、源码HEAD/配置未变、新root空缺，再一次GPU0现场准入free>=24000MiB/util<=30%，不等待/换卡。必须取得该run的Python进程以及新run.json或明确native退出证据后才报告启动结果；连接失败仍未知，不再启动第二个进程。只由一名实验agent负责启动和后续只读监控/取回，主控核本地证据。

第二次启动18:34Z首次SSH请求被Windows直接拒绝“命令行太长”，本地stdout为空；远端PowerShell脚本/就绪检查/native均未取得执行证据，不能把它当训练失败或成功。agent `01a2477b-82a3-74b9-92ba-21a7e8d574b5` 已停，原stderr及命令留02接收记录。

Ruling: 修正本次控制命令的传输长度后继续用户刚批准的一次native启动；Windows在解析前拒绝的请求不消耗训练fit/update额度，不是第二次科学训练。将就绪读取与实际native调用分开，EncodedCommand整串长度预先限制<6000字符；查不到远端状态或发现已有本任务时绝不再调用。只用现成SSH/PowerShell，不新增调度器或科学源码传输；记录失败请求及修正，native开始后retry仍0 — 避免再次把工程包装阻塞当训练已执行 — 若执行状态有任何歧义即停。

第二次状态：LAUNCHED_CONFIRMED / RUNNING（尚无终态）。同一agent修短控制命令至4094字符，先独立短只读核查source/config、新root不存在和无旧owned进程，再一次freshGPU0 free45741MiB/util1%/UUID精确匹配后启动。UTC2026-12-05T18:38:11Z直接nativeCLI实际PythonPID11336、PowerShellPID36368、本地持续SSH PID395165；18:38:48Z通过SSH确认commandline同时含02ID/root，fresh `data/<id>/run.json` 为RUNNING且SPECK TRAIN/DEV产物已登记。native实际调用仅一次，非先前过长控制请求。

parent已读B/runs/received/arx-pairs-src-v1-20261205-02/{launch.json,status.json,run.confirmed.json}核对PID/ID/RUNNING/产物，启动snapshot counts0是epoch前快照，不当实时零更新。原长命令错误保留；无程序代码或配方变更。agent `01a2477b-82a3-74b9-92ba-21a7e8d574b5` 是唯一只读监控/取回owner，主控未另SSH轮询。

### 第二次终态与parent保存结果验收

**CLOSED_SUCCEEDED / NATIVE_EXIT_0 / PARENT_SAVED_ONLY_ACCEPTED / ALLOWANCE_CLOSED**。实际native调用一次，native.exit为0且持续SSH stdout有NATIVE_EXIT=0；19:16:04Z终态核本任务进程及localSSH均不存在。run.json为SUCCEEDED，六fit各10epoch×512updates全部完成，总30720updates/72351744forwardrows/8650752realblocks/null0，attempted=completed。保存墙钟2257.098485799972s（37分37秒）/CPU2248.265625s/RSS末次972759040B；不把末次RSS当峰值，不声称测得单项瓶颈或因果加速比。

直接读取保存TEST（每task262144，未重算）：SPECK generic ACC0.5/BCE0.6931472155594809，wired0.6756095886230469/0.5962556409016128；LEA generic0.584503173828125/0.6701033493035115，wired0.5693702697753906/0.6761720062289844；CHAM generic0.5/0.6931471810090761，wired0.6660957336425781/0.5966294765004705。SPECK/CHAM wired优于generic，LEA负向，不满足原全task BCE改善的晋级条件。SPECK generic保存TPR1/TNR0、CHAM genericTPR0/TNR1，50%对应单类预测，不当作强基线。单初始化/缩减轮/合成数据及CHAM本地适配限制保留，不由一次结果证明普适结构收益。

结果已取回B/runs/received/arx-pairs-src-v1-20261205-02/；parent fresh仅JSON解析/字节哈希核native0、saved终态/全部60epoch、exact发布config、167项source对发布Git blobs、15登记产物（9dataset+6checkpoint）的长度及SHA全部一致。未np.load/torch.load/evaluate/cipher/模型前向/指标重算。终态runSHA `7e381571a5a02ff9cd92911634d2e5e51d8242fbd77efe3a2abc2481cb57369a`。

原三报告received=delivery=/workspace/result/arx-pairs-src-v1-20261205-02/=HTTP200字节一致：report.md1591882B/`0cd9a54968bbbeea5687cb6d899dd409768314e0870ca8e7650cbd49da3c3502`，index.html1627392B/`ca07eca8c8b29a744f89403a17e4723903df6f132afd7f28c4e7a3d8b6501e34`，source.json194B/`5c5ffc39d9fca72f982eb5034e1f27d7a457a5f8ec5353cd431c8411cea07d4c`且runSHA匹配。复用8765；未浏览器视觉QA。报告URL http://127.0.0.1:8765/arx-pairs-src-v1-20261205-02/index.html 。

所有未用时间/fit余额关闭，不自动追加seed、调参、重训或evaluate；本地终态ledger不再次commit/push。

## SPECK 1000万总池周期（2026-12-06，用户“先运行上面实验再和你讨论”）

**Goal/已批准方案：** 仅SPECK64/128 r7、Δ=(0x80,0x80000000)，generic/wired两fit从零，TRAIN9000000+DEV1000000（合计1000万，不是1000万TRAIN）、新TEST262144；epoch10/batch5000/eval4096，每fit18000updates，总36000updates/TR呈现180000000/DEV20000000/TEST524288，forward上限200524288，realblocks20524288/null0。其余接线/模型、FP32/Adam/clip1、逐updatefitcosine、init26120411/sample26120421/shuffle26120431及选模/晚TEST不变。与百万轮相比同时增加数据量、更新数并改变batch，属于扩大预算试验，不称纯数据量因果消融；历史ResNet71.13%只作非同面板参考，不把generic当ResNet或M。

**Architecture/最小变更：** 已有三py插件仅补可选cipher选择（默认三任务行为不变），复用src采样/编码/更新与原执行循环、存储/codec/评分；新完整配置`configs/arx-pairs-speck-10m.json`。policy/modelslots/TEST模型索引跟随选择的task数量；报告按保存task集合呈现，不把SPECK-only标成六fit/缺失LEA-CHAM或晋级失败。源采样域沿用全TASKS中的稳定task索引。无新runner/状态机/每batch身份校验，src算法/模型/接线不改，原配置/旧结果不改。

**权限与有限预算：** 用户此句承接前述方案及一次限定commit+新release推送的集中执行询问，允许最小本地开发/人工测试/独立审查→一次限定Git发布→同一background owner SSH同步启动GPU0→只读监控/取回。新run=`arx-pairs-src-v1-speck-10m-20261206-01`，新root=`G:\lxy\shared-m-cipher-nd-runs\20261206-arx-pairs-speck-10m-01`，新release=`refs/heads/release/arx-pairs-speck-10m-20261206`；新鲜数据/权重，不load历史。最多2fits/一次native/重试0，协作wall28800s/CPU57600s/RSS8GiB/产物2GiB/allocator20GiB；no-wait GPU0 free>=24000MiB/util<=30%，不换卡/安装/warmup/benchmark/重开旧科学gate/新增seed或结构。若不符合准入或运行失败即停，未用余量关闭，不救跑。CPU工程验证仅假依赖。

### 单项实现任务与验收

**Files:** 现有`arx_pairs/{config,application,training}.py`、`innovation1/report.py`及`tests/test_arx_pairs_plugin.py`；新完整JSON一个；本段为唯一设计/计划/进度，不新建文档。公共src/core不改。

- [ ] TDD RED：单SPECK解析/选择/非法空重复未知选择；默认三task兼容；两model/两optimizer/三split、同序与晚TEST；policy精确计数/slots，无LEA-CHAM调用；报告只列保存任务且不贴三taskgate；旧report输出保持。人工依赖不训练。
- [ ] 最小实现cipher选择及动态循环/计数、配置与报告，保持stabletaskindex、热路径无新I/O；GREEN具名新测试及相关旧ARX/report回归，Ruff/strict mypy精确路径，干净副本CLI假闭环。
- [ ] 独立diff审查、parent fresh验收；只发布上述六产品/配置/测试路径加本账本（保留其他四dirty旧文档）一次commit/newreleasepush。
- [ ] 唯一experiment owner远端Git新独立检出→一次准入→短命令持久在线SSH直接native调用、实际PID+新run.json确认→监控→native实际exit+saved-only取回；主控不重复SSH。仅基本log/PID/exit，无分离StartProcess/过长EncodedCommand。报告原字节/workspace/result/<id>/、复用8765HTTP。

Review focus：selection与policy/TEST索引一致；SPECK-only不预生成其他数据；默认旧选择行为与purecheck兼容；不改变LR/初始化/标签；不借扩量重造执行/检查体系。

本地最小接入已验收：实现agent `01a249b9-1d69-74b9-92ba-21bda8f9e4fd`，六文件范围；RED10failed/45passed→GREEN57passed，相关人工回归229/cleanCLI7；独立review `01a249c7-d296-74b9-92ba-21c0fdf33de2` 双Approved，无P0–P3。parent fresh具名新测试+旧配置/selection/报告回归 **483 passed/18.94s**、5py Ruff/strict mypy/diffcheck通过；parent干净源码CLI核查初次误写节点名未运行测试，改为现有`test_cli_selected_policy_slots_and_fake_assembly`后通过，不修改产品或弱化断言。产品净增约34行加21行新配置，测试净增244行；无新执行器/core变更。

唯一远端owner `01a249ba-27dc-74b9-92ba-21be9b0ee7ff` 完成只读ready：host/storage/新root不存在/ARX进程0/Python3.13.3 user-site及Torch2.7.1+cu118 NumPy2.4.0 metadata通过。一次本地stderr解码错误已改bytes捕获后只读重查，原错误保留；GPU查询0/native0，等发布SHA。

当前状态：LOCAL_VERIFIED / RELEASE_PENDING；未生成科学数据或启动本轮。
