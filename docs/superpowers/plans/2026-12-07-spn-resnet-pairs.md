# PRESENT / SKINNY 原始密文 ResNet 对照实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development。单实现任务TDD→独立任务/整体审查→parent fresh→唯一新gate→限定发布→唯一owner两fit。

**Goal:** 测试同一个普通ResNet在PRESENT-80 r7和SKINNY-64/64 r8上的效果，每项1fit，复用历史M原始三面板，不重训M。
**Architecture:** 不修改任何模型/密码/src；复用已实现WordResNet(block_words=2)85025params、既有arx_pairs训练/DEV选模/checkpoint/迟TEST。新增小saved_spn.py仅适配历史SPN面板格式和provenance，复用既有安全读取函数；没有第二执行器/注册表。
**Tech Stack:** 现有Python3.12本地/Windows3.13、NumPy/Torch；无安装。
**Spec:** 用户对上一回复完整短设计与权限回答“是”：PRESENT7Δd00000、SKINNY8Δ2000，各10epochs/18kupdates、raw单pair4×32、无结构卡/XOR/P置换/SKINNYbackstep；2fit不重训M；最多1CPUgate更新、限定Git/SSH/GPU0/取回，每fit8h/retry0；连续执行。

## Global Constraints

- T=/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning，C=T/cipher-lab，B=/workspace/blockcipher-structure-adaptive-nd-v3。现有externallymanagedlinkedHEAD7282d511保持；逻辑release父6af9d39170ea3ea47b5781616bfb9095279bf591，上一LEA已发布delta不是未发布新工作。主/linkedindex、旧dirtydocs/plan/源面板与run不变，不reset/clean/stash/newworktree。
- 两个新独立fit，PRESENT-80r7Δ0xD00000（80bitkey）；SKINNY-64/64r8Δ0x2000（64bitkey）；旧合成源一pair独立key、两端同key、平衡类别，秘密不进入输入。原8byteciphertext→MSB0一pair[N,1,2,64]→WordResNet2内部[N,4,32]，32bit只是切块非天然SPN字。不用实际加密、真实中间态、oldlogits、oldweights、public13/derivedXOR/backstep/Pperm。
- 各9MTRAIN/1MDEV/262144TEST、10epochs/batch5000/eval4096、18000updates/100262144forwardrows，2fit共36000/200524288，新cipher/null均0。Adamβ(.9,.999)/eps1e-8/wd0/amsgradFalse/clip1/FP32/TF32off/updatecosine.001→.0001与LEA实现相同；DEV最低BCE/平局最早，原model/optimizer对象保留、strictreload/freeze后才decodeTEST。单独配置、单独root和进程，顺序运行，init26120711/12、shuffle26120731/32，sample_seed26111742仅身份保留不调用采样。
- 旧M baseline joint4ciphers、18epochsEARLYSTOP、30epochcosine、macroDEV选epoch10、1087509params，PRESENT56.0287475586%/BCE.6779209424627998，SKINNY55.7826995850%/BCE.6628432164971229；PRESENT原始输入，SKINNY有公开backstep。旧TEST已见过，本比较仅“同面板、非等预算、非同预处理的探索性比较”，不可叫严格纯架构/结构卡消融。新两fit不参与联合训练；不因50%追加训练。
- 旧M baseline root G:\lxy\shared-m-cipher-nd-runs\20261127-four-task-card-10m-01，idinnovation1-four-task-card-10m-20261127-01，runSHA c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7。
- A原archive root G:\lxy\shared-m-cipher-nd-runs\20261122-four-task-single-pair-01，idinnovation1-four-task-single-pair-20261122-01，runJSON77847B/SHA7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf。
- K旧SKINNY池root G:\lxy\shared-m-cipher-nd-runs\20261121-skinny-fixed-mse-01，idinnovation1-skinny-fixed-mse-20261121-01，runJSON48314B/SHA5c6c96d95ef39d941b841d051c3d3df22584bda1cc675ef74791c20e5e66c1d7。此固定历史快照RUNNING/poolREADY系既有已核输入，不称原训练SUCCEEDED；不得要求改写原JSON。
- PRESENT TRAIN A/dataset/train-PRESENT.npz153014425B/SHA01f4afe40b0a255c89b5c90fd736fd71d60d6f791e38d45dc321510129c5c550；DEV A/dev-PRESENT17014423B/SHA41169b41eaec52327c5a8158a678468213f4e776d5931e9fbde984c853d06ff4；TEST A/test-PRESENT6568698B/SHA6e8ea523326fddebf61d997e91c75c72517fbc1edcbd63621553f85e93b05143。
- SKINNY TRAIN K/train-SKINNY153012425B/SHA78e6d1a219d3a20f5c3746ae5c45bfb14f33028f09a6cd13fa4f81287739637d；DEV K/dev-SKINNY17012423B/SHAed8792908f1ddca0842e97a55153f02a1efe2467d2a588ae69feae199145441a；TEST是A/test-SKINNY6568697B/SHA3a845204b3ccf3afb77b73625219fcd78b107155a9526406fe3693935f1f3c27，不从K取TEST。
- 源NPZ uint8ciphertext[N,1,2,8]/labels[N,1]＋uint8JSONmetadata，一般3ZIPmembers；A旧TEST另有logits.npy只检查目录成员不读取/解码。Pmetadata schema1、Ktrain/devschema3，编码packed-msb0-single-pair-v1。使用既有_pinned/_array/publicJSONschema验证，复用而非复制 archive/RNG/provider；runJSON一次边界读取，binary每split一次，TEST迟读取。完整root父链no_reparse、source/destination不能alias、SHA/bytesbound，数组header分配前check、metadata/task/protocol绑定、平衡binarylabels、布局保持。
- source所有binary保持原位原字节，新run只保存实际用到3份原NPZ原bytes及newbest。旧TEST内logits虽原bytes复制但绝不作为学习/评分证据，报告说明原archive附带旧logits但未decode/使用；不导入旧权重或重评M。原metadataJSON仅公开内容。新sourceclosure显式增加saved_spn.py仅SPNmethod，旧ARX/Card/LEA行为、序列化、报告golden和闭合门禁原样。
- 本地实现仅人工fixture/fake/inert/constructor/静态与named tests -mnot science，禁止bare/fullpytest、真实cipher/entropy/RSS/CUDA/NNforward/update及历史binarydecode。最多唯一新CPUgate1update/1model/1Adam/3batch2forward6rows，原WordResNet2/85025、BN24完整codecstrict原对象roundtrip；无私有源/cipher/CUDA/RSS/网络/写文件，不复用或重跑旧LEA/Card/ARXgate。parent唯一执行一次，失败停不追加gate。
- 发布只parent独立index从6af9建新ref，准确pathlist、不自动stage旧账本/数据/权重；onlycode/config/test/doc Git，限定publicationattempt4(首次+3同身份传输恢复)；不改代理/DNS/TLS/auth/SSH/globalGit、无硬编码IP绕行。远端fetch共最多4，普通编码/传输恢复≠科学重试，不确定native状态UNKNOWN不能重发。
- 唯一experiment owner aliaslxy-a6000/hostDESKTOP-BBLPACJ/所有写G:\lxy；PythonC:\Python313\python.exe -B/user-site，PYTHONPATHsrc;plugins，TMP/TEMP Gtmp/torch和XDGcacheGcache，GPU0 UUIDGPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7 free>=24000MiB/util<=30/no fallback。直接持久native现有CLI，EncodedCommand<6000chars、bytescapture/立即actualLASTEXIT；无StartProcess/jobs/sourceSCP/newrunner/watchdog/install/warmup/profiling。
- 每fitwall28800/CPU57600/RSS8GiB/output2GiB/CUDA20GiB，合作检查不是硬限；两个fit≤16h训练合作wall，不额外benchmark/待机扩大。newremote roots G:\lxy\shared-m-cipher-nd-runs\20261207-resnet-present-r7-01及20261207-resnet-skinny-r8-01；newids spn-resnet-pairs-src-v1-present-r7-20261207-01 / spn-resnet-pairs-src-v1-skinny-r8-20261207-01；intake B/runs/received/<id>，delivery/workspace/result/<id>三文件＋流程/实际结果图。接收仅JSON/bytehash/Git/HTTP、不NPZ/PTdecode/forward/labels/evaluate/metricrecompute；HTTP不等于视觉QA。阶段证据唯一命名不覆盖RUNNING原始capture。

## Review Focus

1. 不新建或修改ResNet图；64位4channel85025、noP/backstep/XOR；word_bits32两字只transport，与PRESENT80/SKINNY64key语义不混。
2. 旧面板三来源M/A/K精确归属，K固定RUNNING/READY仅pool合法，不用终态规则误拒；MTEST baseline确来自联合M记录不是A原M、K专属模型或硬编码。
3. 边界hash/NPYheader/metadata/labels与no_reparse拒绝先于大分配/claim，旧logits不decode，TESTnpz访问只strictreload之后，没有每batch磁盘检查。
4. Config新method仅选一个PRESENT/SKINNY，原LEA/ARX/Cardto_dict/goldens兼容；保存modelidentity、sourceclosure与新metadata实际model4×32，而非旧LEA8×32。
5. 报告明确同面板非等预算/已见TEST/旧SKINNY有backstep、new无，旧M多任务选模，未知≠0；不称purearchitecture、SOTA、seed稳健或实际纯网络加速。

### Task 1: 接入两项历史SPN面板及原ResNet训练/报告

**Files:** modify C/plugins/cipher_lab_plugins/arx_pairs/{config,application,training}.py；C/plugins/cipher_lab_plugins/innovation1/report.py；C/README.md。Create C/plugins/cipher_lab_plugins/arx_pairs/saved_spn.py、C/tests/test_spn_resnet_pairs.py、C/configs/resnet-present-r7-matched.json、C/configs/resnet-skinny-r8-matched.json。不改src/旧tests/guards/oldconfigs/LEAsaved.py；实现者不Gitwrites/agents/SSH/GPU/install。
**Interfaces:** SPN_RESNET_METHOD='spn-resnet-pairs-src-v1'；Config不新增字段：SPN复用source_root/run_id/SHA绑定Mbaseline根身份，A/Kroot与id/recordpin从已SHA绑定M源JSON的source_record/pool_source明确引用中取得，并核固定A/K身份；旧asdict/config序列化测试完全不变。tasks=Task('PRESENT','PRESENT64/80',7,(0,0xD00000),32)或Task('SKINNY','SKINNY64/64',8,(0,0x2000),32)，仅exactonecipher。source/M/A/K固定ids与SHA由现有明确常量/公开pin固定(不得registry)，M路径由配置给出、A/K从绑定公开来源引用取得，单PRESENT不需要读K。
SpnSavedPanels.bind(config,destination_root,destination_id)→frozenreader，.reuse为detachedJSONbaseline/provenance、.panel(split)返回(rawbytes,ciphertext[N,2,8],labels,digest)，接口直接复用既有run saved_panels。metadata验证与.pinned/_array复用，不调用旧整套ReplayPools而误读其他cipher或预读TEST。启动只M/AJSON(+K仅SK)与6artifact metadata/bytepin不解码NPZ；完整M/A/K数据契约匹配来自owner取回3publicJSON、必要现有readerexpectedmeta复用。人工fixture可小尺寸/已知自算pin，但productionfullJSON身份不可暗放宽。
原training只最小分支resnet识别两methods、taskindexSPN('PRESENT','SKINNY')、constructblock_words=2SPN/4LEA，modelidentityarchitecture='author-resnet-connected-spn-v1'/85025/4channels/cipher/raw/no-backstep；commonloop/selection/decode/0cipherblocks不复制。application只SPNbind新reader，sourceclosure旧保持、SPN加saved_spn，policyresnet0real，nosciimportcheck。SavedPanelstypes用typeonlyunion而非新ProviderProtocol层。
新pure render_spn_resnet_pairs(saved)三文件含raw4×32流程、存curvesTESTbaseline图和明确limitations，旧renderers字节不改；fullJSON两份9M/1M/26214410epochbatch5000/eval4096/init&shuffle按global/pinsroots、lea_roundsNoneomitted。README短条说明。阅读owner source-records在本工作空间(实际落盘后)确认sourceJSONschema，不以旧summary猜字段。
- [ ] RED配置/缺入口/reader源错cipher/M/A/KSHA/status/NPZmetadtype/header/oldlogits未读/lateTEST/0cipher/fixedBNempty/modelidentity/fullbits→GREEN，实际FakeCLI使用RunStore/Meter+假model/trainstep/RSS。
- [ ] 原ARX/Card/LEA具名safe回归、新guard/inert；Ruff/mypyexactchangedpy，clean-source含已发布untracked产品fakeCLI闭环。禁止旧gateevenRED。
- [ ] 实现报告W/task-1-report.md包含实际commands/REDGREEN/文件/hash/concerns；parentactualdiff审查Spec+Quality双PASS再whole审查，parentfresh。

### Task 2: 准备唯一4×32 CPU数值gate

**Files:** Create C/tests/test_spn_resnet_gate.py及C/tests/test_spn_resnet_gate_contract.py(AST-only)。不修改Task1文件以便Task1审查和独立gate准备无文件冲突；不得修改旧gate或model/source。1实现者、报告W/task-2-report.md。
**Interfaces:** 新standalone science node tests/test_spn_resnet_gate.py::test_spn_resnet_numeric_gate；parent唯一调用，不带plugin_isolation。实际WordResNet(block_words=2)、85025、1Adam/1update，人工binary[N2,1,2,64]，3batch2forward共6rows(total训练+postupdate+postreload)。不造新门禁框架，复用已有core steps/codec/Meter及有边界test-localguards；可只读旧gate模式但不import/调用/继承旧fixture。全部24BNmutable state不fixed，原对象strictreload/fullstate投毒恢复/exactoutput/finitegrads参数实际变化；合作wall/CPU300秒、禁止cipher/privateentropy/CUDA/RSS/网络/写文件，technicalimport可fakebytes后seal。实现者只能静态/AST/fakes，不执行真实gate，parentreviewready后唯一执行。若失败停止科学不重试。
- [ ] gateAST/inventory/inert/tests RED→GREEN但数值gate未执行；Ruff/strictmypy2py。
- [ ] 独立review静态核实际PyTorch依赖无必然guard阻断；parentfakefresh并核源码绑定，solegate一次/exit真实落盘，关闭其额度。

### Task 3: 精确发布、两项顺序native及saved-only交付

**Files:** parentonlyplan/ledger/release显式pathlist；experimentowneronlyW/remote-owner/*、B/runs/received/newids及/workspace/result/newids，不改产品/Gitcommitpush。
- [ ] parentwhole任务与gate审查/364类safe及cleanCLI/staticfresh，soleCPUgate通过；snapshot与旧dirty/index核无漂移，从6af9独立index提交13类实际必要path并boundedpush。
- [ ] owner确认3源runJSON和6原NPZbytes/SHA现存，Git exactcheckout新release，freshGPU0，一次PRESENTnative和一次SKINNYnative顺序执行。任一FAILED/STOPPED/UNKNOWN停下不自动修复重跑或追加；旧数据/root不改。
- [ ] native实际PID+newRUNNING、native.exit+SUCCEEDED/counters、6origpanelSHA，取回原结果/日志/newbest，仅savedJSON/bytehash/Git/HTTPparent验收；保留initial/terminal不同capture。
- [ ] 转录PRESENT/SKINNY全候选结果与旧M限制，reportHTTP链接/关闭所有余额；不新train/evaluate或追加seed。

## Decisions / Progress

Ruling: 复用当前WordResNet2四通道而不是新nibble16通道架构 — 用户明确要求同普通ResNet测试，不把换输入布局藏进实验；代价是32位切块对SPN未必最佳，本次不作架构搜索。
Ruling: 新reader有具体旧格式职责，训练loop只装配 — LEA是7成员标量metadata，而旧SPN是3/4成员JSONmetadata、两来源，强塞LEAsaved.py会改变已验证旧路径；代价新增一个小兼容模块，不新执行器。
Ruling: 不新增source_archive_root/source_skinny_root配置字段 — 旧asdict默认golden明确约束字段，M已保存SHA绑定A/K路径引用，复用引用比新增两重复配置更小且无漂移；代价需要核对完整source_record引用，不改旧测试。
Ruling: 原M不是独立10epochbaseline，按明确批准保留原历史数字只作非等预算探索比较 — 不擅自重训M增加2fit；代价不能归因单一结构卡增益。
2026-12-07约09:15Z已加载writing-plans/subagent-driven-development并核externallymanagedlinked身份，主HEAD不移动。soleprospectiveowner01a24fca-9543-7344-b462-a3faf4a8b496仅获准readonlysourceJSON/hash核验，尚无GPU/native/新gate。
