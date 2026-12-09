# Typed Relations SPN v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax. 用户已批准按代理流程连续实现、审查、验收、发布和固定9fits，不逐任务再问继续；子代理不派子代理。

**Goal:** 统一四端口typed公开关系接口，用同一ResNet+小支路完成SPECK/PRESENT/SKINNY的固定三臂探索。

**Architecture:** stdlib公开程序stage快照编译；v1最小无状态张量复用、v2独立36维MLP及6fixed；现arx_pairs同loop/reader/checkpoint/报告有限扩展。三单cipher配置/三native，每次只保留3fits，不新多源容器/runner。

**Tech Stack:** 既有Python3.12本地/3.13Windows、Torch/NumPy、具名隔离pytest、Ruff、strictmypy；不安装。

**Spec:** `docs/superpowers/specs/2026-12-09-typed-relations-spn-design.md`，本会话用户“是”已批准完整设计/权限包。

## Global Constraints

- T=`/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning`既有linked detachedworktree；保留actualHEAD7282d511d26b2d2abb92422c02e579bd533869d9、两realindex/oldrefs/无关dirty和旧数据。无reset/clean/stash/newworktree/cleanup。
- 逻辑发布父5f11ab27841cdc3f8f008218a9d65dbaa04db151，只有父独立index精确commit-tree/push≤4；子代理不Gitmutation。
- 新method/namespace=`public-relations-resnet-src-v2`，固定raw/relation/miswired；SPECK64/128r7Δ(80,80000000)、PRESENT64/80r7Δ(0,D00000)、SKINNY64/64r8Δ(0,2000)。每算法独立重训，原bit编码以2×32传输halfblocks，不是SPN原生字宽。
- 原WordResNet85025不变；v2统一36→16→16+Pzero16→32、extra1376/total86401；6fixed关系buffers，24BN可变。v1graph/statekeys/RNG/schema/metadata/关系SHA不变，仅准最小共享函数抽取，不复制原网络/reader/executor。
- 四源端口、6opcode顺序COPY/ROT/XOR/ADD/SBOX4/PERM、16publicpayload、MSB0/sentinel64；stage快照、SBOXoutputbit在排序前绑定truthrow、C仅validsources p→63-p；无carry/key/secret/Δ/roundunroll/backstep/teacher。
- 正式9fits/3native（SPECK→PRESENT→SKINNY），每fit10epochs/18kupdates/100262144rows；总162000updates/902359296rows/90DEV/newcipher0/null0/retry0。任一FAILED/STOPPED/UNKNOWN停后续；正常50%结果不属执行失败，不因分数改矩阵。
- 同政策9M/1M/262144/batch5000/eval512/init26111741/sample26111742identity/shuffle26111743/Adam(.9,.999)eps1e-8wd0clip1/cosine.001→.0001/FP32TF32off。
- 正式sourcebinary只有native显式split读；工程actualJSON仅本地publicJSON镜像+root定位映射，0NPZ/PT opens，旧logits仅membername不读值。现场预检只ownerJSONcontent+NPZmetadata，不提前hashTEST。
- 开发只namedfake/static/plugin_isolation -m notscience；不读旧binary、不真实NN/Adam/RNG/cipher/GPU/SSH/install。唯一CPU数值gate父执行一次≤90s/7root7update50rows25calls，定义不等于授权代理执行。失败停不重试。
- PY=`/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12`；SITE=`/workspace/blockcipher-structure-adaptive-nd-v3/.venv/lib/python3.12/site-packages`；PYTHONPATH=T/cipher-lab/{src,plugins,tests}:SITE。禁bytecode/autoload/CUDA，单线程/OPENBLAS_MAIN_FREE=1，taskset-c0。
- pytest `-o addopts= -p plugin_isolation -p no:cacheprovider -m 'not science' --basetemp=<owned>`；Ruff `.venv/bin/ruff check --no-cache`，mypy strict/no-native-parser/follow-imports=silent/ownedcache；不裸fullpytest/改旧guard/弱化断言。
- 每nativewall10800/CPU21600/RSS8GiB/CUDA20GiB/output2GiB，总wall32400s；固定GPU0 UUID/freshfree24000/util30/no fallback，snapshot原值持久保存，cmd/d/c/Python-B保留user-site，encodedPS<6000；remoteowner只有父GO后可连。

## Review Focus

1. SBOXsources/targetoutputbit绑定不能被stage排序打乱；XORkind/payload同record不同programSHA应区分。
2. SKINNYShiftRows后MixColumns所有输出读同snapshot；不能把中间a^c假当已知raw值；公开constantbit34和opaque合并保持。
3. v1最小复用不能改变构造RNG/statekeys/MLP宽度/旧C定义/checkpoint字段；24BN不可误固定，6v2fixed不可遗漏。
4. v2relationmethod不能把SPN误归speck采样域或oracle fallback；M/A/K/S ownerpins/多schema/K_TESTownerA/lateTEST全3freeze后才读。
5. 部分失败/unknown数据必须保留不补0，不用macro/50%保持冒充有用区分；成功筛查固定.5pp/.005+52%仅探索而非统计证明。

## Task 1 — typed表示、模型最小复用和门禁定义

**Create:**
- `cipher-lab/src/cipher_lab/representations/public_relations_v2.py`
- `cipher-lab/src/cipher_lab/models/public_relations_resnet_v2.py`
- `cipher-lab/tests/test_public_relations_v2.py`
- `cipher-lab/tests/test_public_relations_v2_gate.py`
**Modify:** `cipher-lab/src/cipher_lab/models/public_relations_resnet.py`（仅共享函数机械抽取）。

**Consumes:** spec§3–5全部规则、原WordResNet/原v1forward、原make_optimizer/train_step/checkpointcodec。
**Produces:** stdlib immutable `PublicProgramV2`, `TypedInstruction`, `CompiledRelationsV2`（确切tuple字段由owner冻结）；`compile_relations(program, *, miswired=False)`、`speck_program()/present_program()/skinny_program()`、`relation_identity()`；`RelationResNetV2(relations)`→[N,1]，`metadata()`和6fixed集合；唯一sciencegate定义。

- [ ] 先写纯stdlib人工literalRED：SBOX16truth项/输出bit先绑定后sort；ROT方向/COPYview/ADD-XORreset；PERMtarget1←4；SKINNYcolumn0bits0/16/32/48←(0,40,52)/(0)/(28,40)/(0,40)；stage并行交换不inplace；opaque/public0records可同programSHA不同；invalidtypes/shape/duplicate/unknownopcode拒。
- [ ] 实现最小compiler+3publicdata实例，recordcounts160/192/225，C仅sources反转且payload/masks/targets/counts完全保持；stdlibrary/noI/O/noalgorithm-namebranchincompiler。
- [ ] fake/staticRED覆盖36feature顺序/6fixed/592+272+512参数声明、target均值→两half均值、zero未覆盖、注入原stem/residual/head/positionmajorflatten；fake仅tests不污染生产。
- [ ] 最小抽取原v1共同无状态tensor操作，v1constructor/metadata/statekeys/op次序不改；保存prechangeAST/hash并用人工fake回归旧v1forward/feature/aggregation/stateinterface，不执行旧v1真实模型/旧gate。
- [ ] 定义sciencegate sole node `test_public_relations_v2_numeric_gate`，父onlyattempt1。7root=A1+3(B/C)，初值/BN/主路seedpaired；shared人工2行x给A及3B初始eval=4calls8rows。每root1train_step update+DEV+TEST=21calls42rows，总7updates25calls50rows。7Adam、originalstrictreload、6fixedtamper、原定TEST兼比DEVoutput；门禁BaseException拒绝不被decoder吞，bootstrap/seal/外部90s、不fake科研、不执行。
- [ ] 覆盖tests/test_public_relations_v2.py +旧tests/test_public_relations.py fake；owned5py Ruff/mypy，通过输出和RED/GREEN/未测runtime写W/task-1-report.md，明确冻结接口/字段/6fixed名及SHA。

## Task 2 — 三单cipher配置、来源绑定和同loop接入

**Modify:** `cipher-lab/plugins/cipher_lab_plugins/arx_pairs/{config,application,training,saved_spn}.py`、`cipher-lab/plugins/cipher_lab_plugins/innovation1/report.py`、`cipher-lab/README.md`。
**Create:** `cipher-lab/configs/typed-relations-{speck-r7,present-r7,skinny-r8}.json`、`cipher-lab/tests/test_typed_relations_pairs.py`。

**Consumes:** Task1frozencompiler/model接口，SpnSavedPanels原bind/panel+_pinned/_array/decode_panel，旧loop/steps/selection/checkpoint/pairedmetrics。
**Produces:** v2同plugin静态check/run；单cipher的3arms生命周期/whitelistedprovenance/saved-onlysummary与report；旧methods unchanged。

- [ ] REDconfig新method/modes3/单cipher白名单/SPECKr7PRESENTr7SKINNYr8；统一配方及perrun54000/300786432预算，旧v1严格配方/source不变。不要新增Config字段/多tasksource容器。
- [ ] REDsourcebind 3task各自M/A/K/S exactpins/schema，所有ownerJSON在claim前、NPZ仅panel按split，TEST绝不预打开；SPECKv2接S7，不r8；SPN复用原校验但reuse去历史baseline/scores/curves，K_TEST来自A，PRESENT不打开KJSON。保留旧mode/domain/alias防御和已披露SUBST限制。
- [ ] 新methodassembly明确family和relationversion分离；公开program选择只在装配层。rawWordResNet，B/CRelationResNetV2，同factoryseed、fixed6trustedclone/meta模板、24BNmutable；原loop/optimizer/cosine/shuffle/earliestbest/strictload/freezebeforeTEST不得复制或改变。
- [ ] fakeCLI每algorithm3arms×2epoch/TR4/DEV2/TEST2/batch2→12updates42rows0cipher/null（3独立fakeinvocations共36updates126rows，全部人工输出）。断言相同行序/paired方向/all3originalreload/freezebeforeonceTEST/readfailnoTEST/fixedtamper与missingBN拒。fake小Config绕正式parse只能testhelper，不增加生产smoke开关。
- [ ] savedreport最小复用既有render_public_relations（可抽共享savedrenderer或版本参数，旧输出语义保持）：显示v2每algo3params/graph/relations/full30DEV/primaryB-A/B-C、.5pp/.005+≥52%门槛分类、TESTpaired方向、partialUNKNOWN。不能把v2写成SPECKv1method/cipher/payload12维。
- [ ] 具名safe新文件+旧tests/test_public_relations_pairs.py/test_spn_resnet_pairs.py/test_speck_resnet_pairs.py/test_speck_resnet_curriculum.py/test_arx_pairs_plugin.py，owned6py Ruff/mypy/3staticCLI；README实际入口及限制。W/task-2-report.md附真实schema/结果字段给remoteowner，独立review后父fresh验收。

## Task 3 — 父fresh验收／唯一CPUgate／精确发布／固定矩阵与报告

- [ ] 父preservation+Task1/2独立spec+qualityreview及fixloops；whole-review一次consolidatedfixwave/一次限定复审，遇实质残余不能伪PASS；假测/静态不替数值。
- [ ] 父freshnamedfake/Ruff/mypy/cleanbyteidentityfakeCLI/三taskactualpublicJSONonlybind；确认v1未改semantic，oldcipher/weights/科学入口不动。
- [ ] 唯一CPUgate父限90s，先claimattempt1再run；PASS前不publish或远端科学，FAIL即stopnoauto-retry。
- [ ] 独立index实际精确ownedpathscommit-tree父5f11ab...；sourceclosure新实际清单逐Gitblob核对/3configsSHA。真实index/HEAD/oldrefs保留，push≤4。
- [ ] 唯一remoteownerlocalprepare可与product并行，但只写W/remote-owner，不连、不读取binary，等exactrelease/configGO。3run固定root/id见下，源只Git；不scheduler/watchdog/monkeypatchscientificentry。
- [ ] 3native按SPECK→PRESENT→SKINNY（正常50%不stop，只有执行FAILED/STOP/UNKNOWN止后续）；每次freshGPU0snapshot持久化、nativeCMDforegound/exit/immutableRUNNINGproof，3selectedoriginalmodelsfreeze→TEST。fetch总≤4，science retry0。
- [ ] saved-only完整intake/countdirsha+exit/sourceblobs/3×counts/90points/9bars，失败亦取回已有证据不补跑；不np/torchload/forward/evaluate/新labels。
- [ ] /workspace/result/独立summaryreport/methodSVG/实际curves+testbars/source.json，HTTP200/byteequality；未browserQA明确，关闭许可/不用余额，保留证据/worktree。

## Fixed output identities

|cipher|G:\\lxy\\shared-m-cipher-nd-runs下root后缀|run_id|
|---|---|---|
|SPECK|20261209-typed-relations-speck-r7-01|public-relations-resnet-src-v2-speck-r7-20261209-01|
|PRESENT|20261209-typed-relations-present-r7-01|public-relations-resnet-src-v2-present-r7-20261209-01|
|SKINNY|20261209-typed-relations-skinny-r8-01|public-relations-resnet-src-v2-skinny-r8-20261209-01|

本地intake B/runs/received/<id>，summary `/workspace/result/typed-relations-spn-20261209/`。命令入口只在实现后使用：`python -B -m cipher_lab run --plugin cipher_lab_plugins.arx_pairs.application --config configs/typed-relations-<task>.json --root <newroot> --id <newid>`。

## Plan self-review

spec§3/4/5→Task1，§6/7/8→Task2，§9permission/verification→Task3；所有exactnewconsumer接口必须Task1报告冻结后才Task2。最小共享kernel属于Task1，不在Task2反改模型；source/policy/report同8文件Task2保证原loop，remoteowner不碰产品。项目保留/权限/namedfake规则覆盖通用fullpytest/install/autocommit/cleanup指令；用户已批完整执行，计划不是新增许可。
