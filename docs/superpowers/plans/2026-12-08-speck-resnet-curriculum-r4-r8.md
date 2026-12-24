# SPECK ResNet 4→8 Curriculum Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Tasks use checkbox syntax. 项目规则优先：不裸pytest、不自动commit/清理、不科学工程门禁。

**Goal:** 一个现有85025 ResNet从4→8逐级10epochs，best权重+BN迁移，fresh Adam，最后8轮TEST。
**Architecture:** 同一arx_pairs训练器最小增加有限curriculum模式；新小provider仅兼容固定r5/r6/r7面板，r8复用原binder/codec；r4调用原sample_pairs。不新建模型、executor、registry或SSH科学worker。
**Tech Stack:** Python3.12+、现PyTorch/NumPy、原CLI/RunStore/Meter、TDD fake-only。
**Spec:** docs/superpowers/specs/2026-12-08-speck-resnet-curriculum-r4-r8-design.md

## Global Constraints
- 4→5→6→7→8，每级10epochs，单初始化，5阶段fit/freshAdam，retry0；不能继承历史权重。
- TRAIN9M/DEV1M每级、batch5000/eval512；仅r8TEST262144。总90kupdates/500262144forward/20Mnewreal/null0。
- 仅r4新采样；r5/r6/r7/r8固定bytes复用，缺失或身份不符停，不回退新采样。
- 相同模型/Parameter/buffer对象，全24BN strict本stagebest加载，下一stage需要grad/train恢复；最终freeze后TEST。各级cosine.001→.0001/Adam β(.9,.999)/eps1e-8/wd0/amsgradFalse/clip1/FP32/TF32off。
- 原模型/src steps/checkpoint/weights decoder/cipher不改；无复制网络/reader codec/executor/旧runner。旧method行为和recipe不变。
- 工程only named fake/static with plugin_isolation -m 'not science'；无真实NN/cipher/RNG/Adam/RSS/GPU/SSH/install/历史binary加载。接收后saved-only不evaluate。
- 训练权限仅parent指定remoteowner正式阶段，不能从配方/brief取得即时执行权；agent不再派子agent，不Git写。
- actualHEAD7282/双index/无关work/旧refs保留，logicalbase57e9a5b1 exactpaths发布；push/fetch≤4，普通G:固定兄弟root，无任意路径安全沙箱承诺。

## Review Focus
1. stages重名覆盖/重新初始化导致非课程：fakeCLI断言1model/5optimizers/5slots、stage rows与状态继承。
2. best不是epoch末或BN漏继承：fake后epoch恶化，strictcodec错dtype/shape/identity拒绝且无后续stage/TEST，24BN都跟随选优状态，optimizerfresh。
3. r5/r6schema2误当r8schema1：人工完整JSON/NPZmetadata具名stage/task/pins一致及各自负例；不依赖历史outputs永久测试。
4. 中间TEST/旧logits/秘密或额外cipher进入模型：fake毒化入口及split观察，只有r4TRAIN/DEV新采样、r8TEST最后。
5. STOP/FAIL计数/选模/预算：fakeMeter部分失败不假complete/不启动下一阶段，90k/500262144/20M纯静态policies，报告只读实际曲线。

### Task 1: 课程最小接入与TDD
**Files:** modify arx_pairs/{config,application,training}.py、innovation1/report.py、cipher-lab/README.md；create arx_pairs/curriculum_panels.py、configs/resnet-speck-r4-r8-curriculum.json、tests/test_speck_resnet_curriculum.py。仅这8paths（若确有schema2 codec不满足优先现decode_panel expected已接受任意metadata，无需改旧codec）。
**Interfaces:** consumes原Config、Task、run/SpnSavedPanels.bind/panel、decode_panel、sample_pairs、initialized_network/make_optimizer/train_step、BestSelection、checkpointencode/decode_state、RunStore。Produces新method SPECK_CURRICULUM_METHOD='speck-resnet-curriculum-src-v1'，Config.tasks固定r4..8，slots唯一；`CurriculumPanels.bind(config,destination_root,destination_id)`和`panel(rounds,split)`仅r5..8 refs，`reuse`公开stage provenance；report saved-only。r4由现run panel采样分支保存7member简单NPZ，r5..8保存原bytes refs按SPECK-rN-split区分。r8原binder可dataclasses.replace config.method/namespace成scratch仅用于面板identity，不读取旧weights或调用旧run，reuse明确其来源。
- [ ] 测试先红：新method静态check zero科学/IO、invalid组合；完整fakeCLI5stages，人工rows4/dev2/test2、epochs2/batch2，纯fakeStep，不真实NN。1init/5Adam/5loads，所有stage完整DEV选best、晚TEST、LR重启；中间不能requiresgradFalse；savedcounts预期20updates/62forward/12real（r4train4dev2→2blocks每pair），null0。
- [ ] schema2 r5/r6及schema1 r7/r8人工archive兼容/metadata tamper/round-delta-pins/未选TEST拒绝，JSON-onlybind不访问panel/weights；report覆盖5curves序列、partialUNKNOWN和实际预算。
- [ ] 最小实施上述接口。sourceclosure加新provider。r4随机数据labels balance，seed[seed,4,split]；shuffle[seed,round,epoch]。创建5stage policy但只finalTEST一次，不使用len(tasks)*test公式。
- [ ] named fake suite GREEN，新test加既有SPECK/SPN/Feistel/CHAM20/LEA/arxplugin回归；Ruff/strictmypy仅所改py。完整报告含RED/GREEN真实命令/文件/边界。
- [ ] Agent无commit；父自己核diff/依赖/范围，taskSpec+Quality审查，有界fix后再整体10paths审查。

### Task 2: 父fresh工程核验与精确发布
**Files:** spec/plan及Task1八paths；workspace-only control证据不发布。
**Interfaces:** consumes Task1 report/diff+3个原JSONpublicpins；produces reviewedsource/ConfigSHA/release ref。
- [ ] 父跑named safe/strictstatics；公开原JSONworkspace-onlybinding（只JSON，无NPZ/PT），干净源码副本staticcheck和fakeCLI。
- [ ] 核1model/5optimizer对象/24BN/counters/lateTEST及5stage-only source scope；protectedfiles/index/HEAD不变。
- [ ] 独立task/whole审查通过或明确裁定后exact independentindex从57e9a5b1 commit-tree发布ref release/speck-resnet-r4-r8-20261208；本地push≤4不改auth网络。

### Task 3: 唯一远端链、saved-only验收与交付
**Files:** W/remote-owner/*控制证据、B/runs/received/id/、/workspace/result/独立报告，不入Git。
**Interfaces:** exact release/configSHA→固定G新root→原生CLI→nativeexit/完整manifest→JSON图。
- [ ] owner仅离线准备，parentGO后Git exactfetch≤4，无sourceSCP。核r5/r6/r7/r8已保存panelbytes；freshGPU0free≥24000/util≤30%一次，原生Python-B CLI单次foreground。
- [ ] 保留实际RUNNING/PID链/源码root证据和immediate nativeexit。训练最多28800s/90000updates/500262144rows/20Mreal；failed/stopped/unknown停，retry0。
- [ ] 保存件统一SCP取回新id，完整remote/localmanifest集合+COUNT等值，JSONrecipe/5stages/50curves/earliestbest/upstreamSHA/graph/counters/sourceGit核验；不loadbinary/evaluate。
- [ ] 只读结果图展示5stage实际DEV曲线+末8轮TESTvs已存scratch；报告额外40epochs低轮预算、TEST已观察、无因果公平/论文复现声明。HTTP200字节等值、finalownedprocessabsent、保护字节核对、关闭全部权限。
