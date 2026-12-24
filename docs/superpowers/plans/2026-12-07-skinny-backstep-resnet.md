# SKINNY 公开 backstep ResNet 单次对照实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development。TDD→独立Spec+Quality与整体审查→parent fresh→唯一新CPUgate→限定发布→唯一native→saved-only取回。

**Goal:** 只补一次SKINNY公开backstep+原ResNet，与已完成raw版50.1319885254%比较，不重训raw。
**Architecture:** 复用原public_backstep算法，仅泛化pair_count默认4/新增1；现有训练循环绑定`bits→public_backstep(pair_count=1)→原WordResNet2`闭包，无新模型/执行器。旧SPN面板读取器有限新增raw JSON证据，不读旧权重/logits。
**Tech Stack:** 已有Python3.12本地/3.13Windows、Torch/NumPy；无安装。
**Spec:** 用户对上一条完整短设计回复“是”：SKINNY64/64r8Δ2000，同数据/初始化/批序/优化器，10epoch18000updates/85025/4×32，仅公开backstep、不加XOR/列向取数，新增1fit/retry0；含必要开发审查、最多1CPU更新、Git/SSH/GPU0上限8h和取回，连续完成不逐步问。

## Global Constraints

- T=/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning,C=T/cipher-lab,B=/workspace/blockcipher-structure-adaptive-nd-v3。actuallinkedHEAD7282d511不移动，逻辑发布父b359b2395fccc4b95d58d3a71e33f07b569cb7b4。主/linkedindex、历史已发布delta/dirtydocs/旧配置/结果不变；不reset/clean/stash/newworktree。T及B ARCHITECTURE/DECISIONS本次读取ENOENT，不造备份文档；根据实际AGENTS/source/callchain确定边界。
- 只有SKINNY64/64r8Δ0x2000，positive固定差分/negative独立明文的旧真加密单pair独立key，两端同key；只读已有ciphertext/labels，不新采样/加密/秘密/RNG。9M TRAIN/1M DEV/262144 TEST；10epochs/batch5000/eval4096，init26120712/shuffle26120732/sample26111742身份保留；Adam/clip1/updatecosine.001→.0001/FP32/TF32off等完全继承raw。18000updates/100262144modelrows/newreal0/null0，先最低DEV BCE/平局最早→原对象strictbestreload/eval/freeze→迟TEST。
- 唯一科学变化：对每端64bits应用现有key-free末轮backstep（逆MC/SR/公开常数/未注钥下半逆Sbox），不是完整解密；再4×32进入原WordResNet2/85025，不加C0xorC1/public13/列向取数/P/新参数或教师。public_backstep内部必要XOR非新增pair-XOR特征。原raw/LEA/Card/ARX行为、默认4pairbackstep语义不变。
- 新method `skinny-backstep-resnet-pairs-src-v1`（constant BACKSTEP_RESNET_METHOD），只SKINNY；Config不加字段，旧asdict/configgoldens保留。source_root/id/SHA仍绑定M，A/K从M公开引用取得。新config `configs/resnet-skinny-r8-backstep-matched.json`除method/namespace外与原raw配置完全一致。
- 复用SpnSavedPanels原M/A/K固定pins与split惰性读取。Mroot G:\lxy\shared-m-cipher-nd-runs\20261127-four-task-card-10m-01/idinnovation1-four-task-card-10m-20261127-01/SHA c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7。SKTRAIN K153012425B/78e6d1a219d3a20f5c3746ae5c45bfb14f33028f09a6cd13fa4f81287739637d，DEV K17012423B/ed8792908f1ddca0842e97a55153f02a1efe2467d2a588ae69feae199145441a，TEST A6568697B/3a845204b3ccf3afb77b73625219fcd78b107155a9526406fe3693935f1f3c27。源NPZ保持原bytes，旧TESTlogits从不open/decode。源根完整no_reparse/无destinationalias，TEST迟读；无perbatch source/hash/filescan。
- 对照raw公开JSON root `G:\lxy\shared-m-cipher-nd-runs\20261207-resnet-skinny-r8-01`, id `spn-resnet-pairs-src-v1-skinny-r8-20261207-01`,28524B/SHA aee90ae5f4f832a03bcd3f6dd75aaeb1951558ab6281607c90cd66acc6e6ed08，SUCCEEDED/bestepoch5/TEST .5013198852539062/BCE .6933331943712551。只新method绑定一次此JSON，_pinned/_decode/_validate，不read_saved遍历binary；有限常量不是registry/新增Config字段。rawroot也只读/alias拒绝。核当前配方除method/namespace之外与rawrecipe一致，raw模型/6pins/计数成功，分数来自JSON不硬编码。reuse保存detached`raw_baseline`含源身份/best/curves/test/model/recipe，原M仍上下文不冒充匹配control。
- 预处理按batch计算，不能预存全FP32面板/新dataset或新runner；表示模块管算法，training仅闭包组合已有`train_step(...forward=...)`；DEV/TEST同一闭包保留原model引用，不wrapmodel/monkeypatchmodel.forward，不新建第二optimizer。24BNbuffers全部mutable，strictcodec保原对象。保存graph输入view/publicbackstep为true+rounds8/paircount1/noXOR/列取数false，网络architecture/params保持实际身份。
- 本地实现只能人工fixture/fake/inert/constructor/AST/静态，禁止实际NNforward/update/密码/私有entropy/RSS/CUDA/历史NPZ/PTdecode。named pytest plugin_isolation -m 'not science'，不bare/fullpytest/松旧guards/改旧tests。新独立CPUgate最多1update/1WordResNet/1Adam/3batch2forwards6rows，backstep3次pair1＋一次pair4等价参考（人工2row，合计14pair变换），无cipher/key/CUDA/RSS/network/write；budget300s/32MiB cooperative非硬配额。parent唯一调用一次，失败停止科学不修后再跑，旧SPN/LEA/Card/ARXgates均closed不重开。
- onlyparent限定独立index从b359建立新ref/exactpathlist发布，最多4push同身份恢复；远端fetch≤4，无proxy/DNS/TLS/auth/SSH/globalGit修改/IP绕行，无安装/sourceSCP/远端commitpush。唯一owner aliaslxy-a6000/hostDESKTOP-BBLPACJ/写G:\lxy。新root `G:\lxy\shared-m-cipher-nd-runs\20261207-resnet-skinny-r8-backstep-01`，id `skinny-backstep-resnet-pairs-src-v1-skinny-r8-20261207-01`。
- 正式只1fit/retry0，GPU0 UUIDGPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7现场一次free≥24000MiB/util≤30，无fallback/warmup/benchmark；direct持久foregroundPythonCLI actualLASTEXITCODE/uniquePID+command+RUNNING/terminal保存；EncodedCommand<6000chars/rawcapture。wall28800/CPU57600/RSS8GiB/CUDA20GiB/output2GiB为合作限不是OS硬隔离。FAILED/STOPPED/UNKNOWN停不重试。
- 接收B/runs/received/newid/，交付/workspace/result/newid/{report.md,index.html,source.json}；JSON/streamhash/Gitblob/HTTP仅saved-only，无np.load/torch.load/evaluate/模型前向/指标重算。新产物键dataset/SKINNY-train.npz等，与sourcearchive键相反须按producer验证；manifest全集合+COUNT/dup/remoteonly==0。initial/terminal唯一命名不可覆盖。
- 已观察TEST、单init探索；同配方raw对照但不同源码版本；效果仅说明本设置backstep总预处理影响，不能拆解MC/SR/Sbox或跨seed/跨key/SOTA/全轮破解。旧raw/M不重评/不重训。结果若近50也不额外搜索。

## Review Focus
1. pair_count默认4的旧backstep逐位/异常不变，新增1无重复/跨样本聚合、函数不读秘密，training只依赖公开表示。
2. 新method仅SKINNY、无新Config字段/旧golden改变；rawJSON SHA/配方/panel一致核先claim，读者不遍历rawbinary。
3. TRAINDEVTEST只各一次backstep/forward，closure所有phase同原对象，迟TEST与fullBNstrict不变，无额外数据存储/每batchIO。
4. graph/checkpoint/preprocess identity真实、rawrenderer及旧方法bytes不变，新报告来自savedraw/新test，不误比M等预算。
5. 唯一新CPUgate严格计数且人工pair1/4参考全在上限，不跑旧gate；remotecontrol按actualdatasetproducer键、nativeexit与初始证据均保留。

### Task 1: 最小接入公开backstep单pair与raw对照
**Files:** Modify C/src/cipher_lab/representations/input.py（仅public_backstep的pair_count签名/validate/reshape/文档）；C/plugins/cipher_lab_plugins/arx_pairs/{config,application,training,saved_spn}.py；C/plugins/cipher_lab_plugins/innovation1/report.py（只新pure renderer）；C/README.md。Create C/configs/resnet-skinny-r8-backstep-matched.json、C/tests/test_skinny_backstep_resnet.py。不改model/密码/coretrainstep/LEAsaved/旧tests/旧configs/gates。无agents/Gitwrite/SSH/GPU/install。
**Interfaces:** `public_backstep(bits,rounds,*,pair_count:int=4)`仅actual1/4合法默认不变；BACKSTEP_RESNET_METHOD如global，Config modes/resnet/task仅SKINNY。SpnSavedPanels.bind新method附加一次rawJSON验证含rawroot，返回原API/.reuse新增raw_baseline仅新method。_source原SPNsourceclosure复用无额外模块。training原model2+boundclosure public_backstep(pair_count1)再model；train_step仅new/card传forward，raw旧调用不变，DEV/TEST已用forward。graph`input_view='public-backstep'`,`skinny_backstep=True`,`backstep_rounds=8`,`pair_count=1`,`xor=False`,`column_gather=False`，其余85025网络不变。新pure`render_skinny_backstep_resnet(saved)`输出3文件含流程/实际curves/原rawvs新scores与limits，不调用旧renderer伪造raw/no-backstep措辞。
- [ ] RED配置/单pair签名默认兼容/惰性rawJSON、错误recipe/model/alias/reparse/oldlogits未读/once闭包lateTEST/原对象/fullBN/身份/报告→最小GREEN；只fake NN/人工NPZ，实际backstep算子数值核仅留Task2唯一gate。
- [ ] 新测试与旧具名safeSPN/LEA/ARX/sharedinput兼容，Ruff/mypyexactpy，clean源码fakeCLI；实现报告W/task-1-report.md实际命令/REDGREEN与文件SHA。独立review+parentfresh。

### Task 2: 准备唯一backstep训练CPUgate
**Files:** Create C/tests/test_skinny_backstep_gate.py、C/tests/test_skinny_backstep_gate_contract.py；不改Task1/旧gates/guards/model。W/task-2-report.md。
**Interfaces:** node `tests/test_skinny_backstep_gate.py::test_skinny_backstep_numeric_gate` parent唯一run无plugin_isolation，1WordResNet2/85025/1Adam/1update3batch2modelcalls6rows。公开人工bits2×1×2×64；每modelcall前真public_backstep pair1r8合计3次，与旧pair4只一次(人工2row×4pair)重复同输入等价参考逐位一致；totaltransform4calls/14pairs。reference在唯一gate不另跑oldhandvector/gates，不增NN。可读旧pattern不importauthority；technicalbootstrapfakebytes后seal；现有Meter/codec/full24BN原对象strict/exactstateoutput/finitegrads/参数变化；合作300s/32MiB/RSSNOTMEASURED。只准备AST/fakes/静态依赖，不执行numerics。
- [ ] AST/inventory/安全case RED→GREEN，Ruff/mypy2py；独立reviewTorch依赖/callcaps/deterministic人工backstep，parentfakefresh/source绑定后唯一门禁，失败停不重开。

### Task 3: 精确发布与唯一native及结果交付
**Files:** parentonly本plan/ledger/exactreleasepathlist；唯一experimentowner仅W/remote-owner/*、B/runs/received/newid与/workspace/result/newid。无product修改、远端Gitcommitpush。
- [ ] parentwhole审核Task1/Task2/新method与旧base delta、freshsafe/cleanCLI/statics/soleCPUgate通过；独立index限定newrelease fromb359≤4push；不stage旧已发布/dirtydocs。
- [ ] ownerminimal3步Git同步→foregroundnative→saved-only取回，新rawJSON28524B+SHA/method/baseline与3原面板pins；GPU0formal前一次snapshot；真实PID/RUNNING/newroot，actualnativeexit/status/18k/100262144/0realnull，failedunknownstop。
- [ ] parent全SHA/Git170ishsource/3dataset/newbest/选模curve/原rawidentity/pure报告HTTP200；不科学重算；rawbaseline50.13199vs新结果，M仅非等预算上下文。关闭全部余额，保留证据/externallymanagedworktree，终态plan不自动push。

## 用户新授权：门禁修复与一次重新执行

2026-12-07约14:08Z用户对“修正误拦截，重新执行一次CPU门禁，通过后继续原定唯一一次SKINNYbackstep训练”回答“是”。第一次门禁在Torch冷导入GDS编译flag检查被误拦截，未构模/变换/更新；其numeric-*、parent-terminal.json和阻断报告保持原样。此次只允许修复test-local bootstrap对精确`torch.cuda.gds.is_available`的误分类，sealed阶段所有CUDA调用及真实设备探针/C原生CUDA限制保留。只改新gate和其contract测试，不改已审查的科学实现、模型、配置/seed/预算或数据。

修复须fake-frame TDD覆盖：仅bootstrap的精确GDS编译flag函数允许；`torch.cuda.is_available`、其他子模块同名、GDS真实探针与`_cuda_` C调用仍拒绝。不得执行实际Torch/GDS/门禁作调试。独立窄审查、parent safe/static/hash绑定后，新门禁只在W/retry-02/记录一次，最多1update/3forward6rows/4transform14pairs，若再次失败停止。原第一次gate计数不得重置或覆盖，新正式fit仍仅1次/retry0/raw不重训。通过后继续原已批准限定发布/SSH/GPU0/取回，不再逐步询问；未发布/未远端启动已核实，publication≤4/fetch≤4原上限不增加。

## 用户“继续”：回到原已跑通初始化边界

两次门禁均在importTorch技术初始化阶段失败，真实模型/变换/更新0，原证据保留。用户指出过度设计后，主控说明应复用已有入口、只加预处理；用户回复“继续”。本次重新开放最多一次CPU门禁及通过后的原定单fit/retry0，不增加模型/数据/seed/epoch或重训raw。采用已成功SPN门禁的初始化模式：fake Python entropy技术导入Torch/Dynamo/所需core，完成后安装数值阶段audit/profile/hooks与原计数限制。不继续维护bootstrap白名单/探针框架，不在技术导入期宣称无原生副作用或OS隔离。已验证的sealed阶段网络/密码/私有熵/CUDA/RSS/写入拒绝与1update/3forward6row/4transform14pair上限仍保留。

新执行证据仅W/retry-03/，前两次所有numeric-*及terminal不覆盖。只改新gate和对应contract测试；科学实现/config/model/数据固定，已通过review不再重复开发。审查及主控具名safe验证后调用一次，失败即停；发布仍只exact12path独立index、push/fetch≤4，remote继续原定单fit上限8h。远端流程复用已有3步，不扩张检查体系。

## Rulings
- 不重训原始版 — 用户明确已存在，只新backstep1fit；代价两fit非同源码版本，必须记录差异。
- 复用原backstep仅pair_count默认4扩展1 — 避免复制算法或形状塞4个样本充数；代价窄核心public接口扩展须验证旧默认。
- 不新增Config字段 — 保留旧asdict golden，newmethod固定preprocess/rawbaseline；代价不能作为泛用任意预处理接口。
- 仅named safe验证不bare/fullpytest — 实验边界优先，所有旧science已关闭；代价不声称全仓science通过。
