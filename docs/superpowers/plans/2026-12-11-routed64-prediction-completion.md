# 五算法完整状态预测补齐 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL superpowers:subagent-driven-development；每任务TDD、独立spec/quality审查，代理不再派代理；主控负责定范围发布和正式启动。

**Goal:** 补28槽完整状态预测，保留同钥与全部e100权重可无训练加载，为随后r+d区分研究交接。

**Architecture:** 新routed64_completion包适配模型/数据/评分与窄CLI；旧三算法R2直接复用原build，训练复用现有Routed64逐slot时序和fit，密码层只做prefix64；私档独立于公开产物。新算法公共接线与训练/报告隔离。

**Tech Stack:** Python3.12本地验证／3.13Windows，既有NumPy、PyTorch、Ruff、mypy、pytest，不安装依赖。

**Spec:** docs/superpowers/specs/2026-12-11-routed64-prediction-completion-design.md（用户已确认28fit方案及后续保钥/权重要求）。

## 当前进度（2026-12-11，正式训练前）

T1/T2/T3工程实现与分项独审完成；整分支最终复审F2/F3和末计量修复通过，坏工件仍全清单失败封闭（见spec末段）。主控最终组合570passed/101.76s、Ruff和strictmypy28文件通过；最新干净源码副本stdlibcheckVALID且不加载NumPy/Torch，CLI/人工28槽生命周期2passed/26.97s。仅受控人工tensor/fakeengine，开发真实optimizer更新/生产科学面板/新生产钥/GPU/SSH均0，170公开KAT只在T1单独计量一次，未重跑。正式批须固定Git和四pins后现场准入，当前结果不能当正式预测成绩。

## Global Constraints

- task `.superpowers/sdd/2026-12-11-routed64-prediction-completion/`，detachedrepo基于f827ec325cab18b9d4efae6efc3fab4b92a8fd4c；保护主索引/无关文件/backup/history，不reset/clean/stash。
- CIPHERS=(simon,skinny,speck,simeck,cham)，旧三算法新轮R1/R2，新两算法R1..R4；按cipher→round→key01/02排序28槽；METHOD=`direct-block-routed64-completion-v1`，RUN_ID=`innovation2-routed64-prediction-completion-20261211`。
- LSTM双层hidden300/FP32/dropout0，不换MLP；原三算法R2结构初值前向不变，R1无不等维原token残差；不注入key/state/teacher。不训练classifier。
- 两固定合成钥/算法，TRAIN524288、TEST65536、e100、batch250/tail38、init73/order20261201、RMSprop(.001,.9,1e-7,wd0,momentum0,clipNone)，严格e100回读lateTEST，DEVselection0/retry0。
- 新增更新5874400、TRAIN呈现1468006400、TEST前向1835008、总forward1469841408、科学labels16515072＋公开KAT170＝realblocks16515242、null0。
- 原80bytekey档SHA9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6原地复用；新simeck/cham64byte档独占持久化，跨进程读取，训练结束均不删除/取回/公开/入Git。权重全部保留，身份绑定keySHA/cipher/round/encoding/wiring/source。
- 原domain/seed/shared有序明文SHA TRAIN e2fc03fa9bd4dfb5cbf0572977c039f52e9ae5ce376236491e9d23afd03255d8；TEST f7f7390e1d8ae7716575f855ec8459f42f428d26f81d373da6266a022979dc1e。不保存新labelSHA或TRAIN正例/majority/frequency数组。
- GPU1 UUID固定GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5，48hwall/cpu、RSS8GiB、output2GiB、model64MiB；无额外seed/轮数/fit/retry/安装/killMCP或无关进程。只唯一remoteowner执行，fixedGit同步。
- 工程零真实optimizerupdate；公开fixture/人工tensor前向/梯度与dump/restore可在guard子进程测试，禁止生产钥/科学面板；真实公开KAT计170独立验证。旧AES人工两步fixture关闭不复用。
- 验收只读保存JSON/工件bytesSHA；不得evaluate/重生标签/模型前向。中文原件report/index/source到/workspace/result并HTTP字节核验。

## Review Focus

1. R1没有300维残差输入，R2必须不改旧tensor/RNG序列，不能“开放白名单”冒充完整接线。
2. CHAM四字同位与SKINNY连续nibble不同、桥轮index=j+1与16位carry不跨字，SIMECK旋转5/0/1不可误用SIMON。
3. 私档读写拒非法路径/链接/size/重复key/错pin且错误脱敏；旧档不能复制更新、新档不删；checkpoint错key/round/cipher拒绝前不改tensor。
4. 全28槽score+perbit证据不得超128KiB失败上限；lateTEST与source所有实际导入origin绑定，部分失败不补数字，不继承未知旧R2TEST。
5. r_usable双钥block>=98%与NEAR_RANDOM判据分开；旧R3/R4仅保存引用，CIfamily原样，不伪装本批重测/共同56项族。

### Task 1: 无秘密模型与五算法前缀接口

**Files:** create `cipher-lab/plugins/cipher_lab_plugins/direct_block/routed64_completion/{__init__,geometry,model}.py`；create `cipher-lab/src/cipher_lab/ciphers/prefix64.py`；tests `test_routed64_completion_{geometry,model,prefix}.py`。不得改旧model/geometry。

**Interfaces:**
- `geometry.wiring_sha(cipher:str)->str`，包含完整新版本route/R1规则/CHAM parity定义；`geometry.parameter_count(cipher:str,rounds:int)->int`解析公式；`geometry.ENCODING`和MODEL_IDENTITY公开文字；依赖仅stdlib，配置可以导入，不导入torch。
- `model.build(cipher:str,rounds:int,seed:int)->nn.Module`支持五算法R1..4，old3R2/R3/R4直接return旧build、不包裹或重构；这不新增旧R3/R4fit。R1只有_lstm(input_lanes)→head(hidden[-1])，无300维捷径/补零/embedding/投影；模型不读config。geometry参数公式first+(r−1)×(1444800+bridge)+19264，first2lane1087200/4lane1089600，bridge simon/simeck67650/skinny630900/speck203100/cham39600。
- `prefix64.encrypt(cipher:str,points:NDArray[uint64],key:bytes,rounds:int)->NDArray[uint64]`1..65536/Fresh/strict，rounds接受算法公开max44/32/27/44/80（生产config只R1..4）；`prefix64.verify_public(cipher)->int`34公开blocks, `KAT_BLOCKS_PER_CIPHER=34`，只公开literal。prefix走公开encrypt_many/CHAM encrypt_word_rows，对照走_crypt_batch(0,r)，不能同路径自比较；CHAM共享轮core，称双封装一致性非独立实现。34=两完整KAT＋4点×4轮×两路径，五算法170realblocks，科学面板0。
- [ ] 写RED：R1无维度错，旧3algoR2/R3/R4旧buildstate/forward一致、5algo×R1..4参数/shape/seed隔离，geometrybit索引basis/CHAM四字输入token[j,lane]=input[16*lane+j]与odd/even/parity16carry、route无secret、invalidcipher/round拒绝。SIMECK product系数4/旋转5/0/1；CHAM第j桥index=j+1，j0/1/2旋转(8,1)/(1,8)/(8,1)。
- [ ] prefixRED：公开fullKAT与独立packed对R1..4四公开点，input不变/strictsizekey，CHAM大端uint16语义；无私钥。
- [ ] 实现最小模型与prefix，保留所有旧行为，固定原RMSprop之外不触优化器。
- [ ] 单线程受控pytest、Ruff、strictmypy、公开KAT170实测需单独计量0科学；写task-1-report.md，停止并独审。

### Task 2: 固定配方、持久私档与一次性标签面板

**Files:** create `routed64_completion/{config,key_archive,data}.py`、`configs/direct-block-routed64-completion.json`、tests `test_routed64_completion_{config,keys,data}.py`。

**Interfaces:**
- config固定SLOTS/CELLS/PARAMETERS与speccaps、recipe/counts/work_summary签名兼容旧RunRecipe；参数调用T1geometry.parameter_count，stdlibcheck不能importtorch。
- `key_archive.prepare(path:Path)->str`仅新增64byte两算法私档；`read(path,expected_sha)->bytes`，旧80由旧reader独立读；不改其format。
- `data.production(meter)->Panels`，`.audit`publicarchive/key/plaintextSHA，`.panel(slot,split)->oldr45.Panel`；gate(meter)先reserve34/alg调用T1verify完成，共170；每slot/train/test一用、失败封闭，不再采TRAIN标签。
- [ ] RED矩阵顺序28/caps/tail/fixedrecipe、fakekeysprovider/fixtureposix700600、exclusive/links/size/digest/熵失败无泄漏、prepare后subprocessread重新开档相等。
- [ ] fakeoracle覆盖所有28×split同有序明文、按正确key字序传递、closed重入/重复/非法/fault；仅publicfixtures，不生产熵/密码。
- [ ] 完成data不公开labelsha/positivecounts，旧三key身份与旧档pin一致；新档使用`ROUTED64_COMPLETION_KEY_ARCHIVE`和`..._SHA256`，旧仍`ROUTED64_KEY_ARCHIVE`/pin。
- [ ] pytest/Ruff/mypy报告，交T3明确public.audit键／身份构造输入；独审后继续。

### Task 3: 可加载权重、计量时序、saved报告与CLI

**Files:** new `routed64_completion/{runtime,training,score,report,cli,reference}.py`、相关`tests/test_routed64_completion_{runtime,cycle,score,report}.py`及fakefixtures；必要小改`routed64_frontier/training.py`窄callback来禁止publiclabelSHA/添模型身份及成功封存前校验，以及`present_r45_transfer/cli.py`仅增加首业务快照前identity初始化callback；默认不变，不复制owner/循环。具体签名与调用位置见任务`task-3-interface-notes.md`文末planner核定接口。无科学决策塞公共owner。

**Interfaces:**
- runtime make_engine_factory(device,public_audit,*,source_sha256)延迟消费同一公开dict的Panels.audit逐key摘要；`load_predictor(raw,device,*,slot,key_sha256,source_sha256)->nn.Module` freshCPUbuild/严格restore→freezeeval/activation无optimizer/训练，拒跨identity。新增小stdlibidentity.py共享canonicaldescriptor绑定METHOD/MODEL_IDENTITYhash/slot/ciphervariant/round/keyID/encodingSHA/wiringSHA/keySHA/training_sourceSHA，checkpointliteral METHOD/checkpoint-v1/<descriptorSHA>。sourceSHA由可信exactcheckout验证后显式传入，loader不反向依赖CLI或training。
- training复用old.run(recipe=...,make_panels=...,make=...,measure_slot=...,aggregate=...)。旧owner`present_r45_transfer.cli._run_owned`适配execute自行finalize合同，source可直接AESsource_identity(required_modules)以闭包origin；不得借用需validatecallback另一owner造成重复finalize。oldowner initialize_summary在firstbusinesssnapshot前写实际sourcecanonicalSHA/modelidentity及compacttest种子；oldrunner audit_panel替代labelsha赋值、before_finalize在RUNNING时向新validate_complete交完整terminalupdate，返回后再核source/checkpoints/counts。新provider adapter在请求TEST前read_model复核，不加第四sharedhook。
- score schema紧凑per_bit model_correct64/constant_correct64，整体/组bitsblocks/BCE/modelCI/constantCI/gain，不TRAIN正例；完整输入校验/数值BCE错位下界。r_usable双钥blockpoint>=98%，位CI用于near-random/predictable。report只保存数据，reference旧r3/r4冻结publicliteral+runSHA。
- [ ] RED fake28slot e100小行数完整实际RunStore，opaque大档32/64MiB界、SHA/strictreload/crosskey、lateTEST、SOURCE_CHANGED/preloadedshadow、fault/partial/checkpointmutate/finalize。
- [ ] score/report任意statusidentity互拒、56族/rows/perbit/组聚合核验、BCE篡改拒绝、全28slots测试证据encode<=128KiB；不提高ceiling，不删modelperbit计数。最坏payload先测试超限则报告只model64计数、constant保持整体/组不重复64位（记Ruling，不动model统计）。
- [ ] report中文流程/TEST及onlineTRAIN图/64位置/旧新边界表、r+d规划、key/weight可续接状态，无raw/路径/labelsha。stdlibcheckVALID且禁numpy/torch。
- [ ] 定向回归/cleanCLI/fakeengine/mypy/Ruff，独审+主控验收后可发布。

### Task 4: 唯一固定发布与48h正式批

**Files:** 仅任务目录`start.ps1`及已证明最小remoteowner启动/取回组件，不创建scheduler。
- [ ] 复用已证明脚本，替换id/plugin/sourceenv/output/modelcap/deadline48h；钥读写仅远端现有Git同步module，旧档原位、新档独占创建ACL后跨进程read，确认永久保留不cleanup。无需远端源码任务包。
- [ ] 主控定范围commit/push准确release，源码config/launcher SHA和Gitblobs回读，冻结170KAT与实际参数。
- [ ] 现场host/storage/Python、PSParserSHA、GPU1准入，原生CLI一次；用户授权48h是native预算，主控工具等待超时不cancel/重启。不加classifier。
- [ ] 唯一owner观察/terminal后实际data/models/result/logs收件，不keys/labels；未知只查同run。主控独立size/SHA/nativeSSH/counts/source/keypublic/weightsidentity验收，既有严格恢复证据支撑可加载。
- [ ] 发布原件/workspace/result并HTTP200字节核验，当前状态/账本写双钥完整block与near-random分别边界及未封闭项；关闭本批。钥原档和所有weights继续保留到后续区分研究显式结束。

## 验证命令

本地PY=/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/2026-11-27-innovation1-present-card-fresh-1m/local-verify-312.k3dRJU/verify-venv/bin/python，RUFF=/workspace/blockcipher-structure-adaptive-nd-v3/.venv/bin/ruff。
统一`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:plugins:tests OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' taskset -c 0`。
pytest `-B -m pytest -o addopts= -p plugin_isolation -m 'not science' -p no:cacheprovider <namedtests>`；mypy `-B -m mypy --strict --no-native-parser --cache-dir /dev/null <scopedfiles>`；ruff `check --no-cache <scopedfiles>`；stdlibcheck `python3 -B -S -m cipher_lab check --plugin ... --config ...`。
仅主控定范围Git提交；代理不commit/push/SSH/GPU/install/生产entropy或label/嵌套代理。模型人工前向/梯度不消耗真实optimizerupdate。项目PID上限256，单线程串行，遇资源错误不kill无关进程。
