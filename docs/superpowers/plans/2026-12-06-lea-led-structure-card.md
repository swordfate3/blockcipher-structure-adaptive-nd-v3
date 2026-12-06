# LEA／LED 旧结构卡 M 接入计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development。按任务执行 TDD、独立审查与主控 fresh 验收；不自动提交或实验。

**Goal:** 将用户指定的旧“public13 结构卡＋九邻居入口＋M 卷积主干”用于 LEA／LED 的单密文对分类；不以 ArxNet 替代。

**Architecture:** 原 src 的 SharedM／GeometryStem／Residual／SharedReadout 增加默认兼容的几何参数，单对使用 pair_count=1；公开卡／三入口表位于 representations，LED 仅实现独立密码运算。继续复用 sample_pairs、train_step、BestSelection、Meter、RunStore 和既有 checkpoint codec；现有薄插件增加显式 Card-M 分支，不复制训练执行器。

**Tech Stack:** Python≥3.12，现有 NumPy／PyTorch／pytest／Ruff／mypy；不安装。

**Spec:** 本文件以下设计为唯一设计与进度账本。用户已选旧结构卡模式，并以“推进这个任务”批准本地接入；不自动将此句扩大为未明确参数的 LED 科学训练或 Git 发布许可。

## 已确认设计与范围

- **选择已定：** 旧结构卡入口＋原 M；不选新 ArxNet，不复制 M 或旧重型远程／每批身份执行器。对比过小 adapter 组装和原 core 可选几何；前者仍重复入口／读出等，选默认兼容的窄 core 泛化。
- **模型职责：** 输入每样本一对实际密文与一个公开13卡；输出一logit。只依赖公开表示和原 M 组件，不读配置文件、数据、key、秘密状态或其他标签。
- **拓扑不改：** stem_width=channels=96、GN8、suffix kernels=(3,5,7,9,11)、head64、原 affine base＋非线性 residual 读出；原 learned stable top2 public router保留，不静默换成SPECK专用固定50/50。
- **实例：** 每 cipher 独立模型／optimizer／初始化／DEV选择，非跨cipher共享权重，不用历史权重。LEA=128bit/4×32，LED-128=64bit/16×4 nibble、128bit key。选LED-128仅为复用当前16byte私有key采样，LED-64本轮不做。
- **默认兼容：** 原 SharedM(spec) 仍64bit/4pair/legacy表示，参数名／形状／初始化顺序／固定buffer及既有checkpoint不变。显式新实例 SharedM(spec, block_bits=128或64, pair_count=1, input_view='raw', tables=...)，不把几何字段塞进原SharedMSpec序列化。
- **公开变换：** 新 LEA／LED raw 输入，仅构造C0/C1/XOR；旧Feistel relation通道在两新任务为零。不能因LED SPN+MixColumns卡而调用SKINNYpublic_backstep。路由卡是公开结构提示，不是sample标签，不加入第14字段。
- **三入口九槽：** 新 stdlib `representations/card_m.py` 产出固定public13/输入宽/三整数表，无科学依赖。local=中心±4连续位，越界sentinel=L；通用word=同字偏移(-8,-5,-2,-1,0,1,2,5)循环＋下一字同位；nibble=前/本/后一小块×位偏移(-1,0,1)，不跨小块位边界，越界sentinel。
- **LEA专属word九槽（MSB0）：** j<3时t=(b+(9,-5,-3)[j])%32；依次为 self、own b+1、own b-1、word j/t、j/t+1、j+1/t、j+1/t+1、j/t+2、j+1/t+2，t+1/+2超宽补sentinel，不wrap进位。j3公开copy分支同槽前三self邻居，后三组用word0/b及低位，其余缺失sentinel。它是9邻居入口提示，不声称模拟模加或真实轮状态。
- **LED专属nibble九槽：** 在row-major16cells下，以列扫描 order=[0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15] 的连续前/本/后cell，交叉每cell位偏移(-1,0,1)，完整取数表保持原位，不做逆MixColumns或Sbox，也不冒充完整MDS布尔依赖。后续可有消融，但本次不自动加臂。
- **public13:** LEA=(ARX1,Feistel0,SPN0,block/128=1,key/128=1,word/32=1,branches/16=.25,Sbox0,rotations9/32,5/32,3/32,permutation0,Mix0)；方向留在word表。LED128=(0,0,1,.5,1,.125,1,.5,0,0,0,1,1)。各自卡白名单／轮界按精确卡，不把所有ARX上限当27，不改原四任务声明。
- **data:** 复用single_pair全平衡、每pair独立128bit私有key、两侧同key、两类均实际加密；KEY不得保存或进模型。LED运输按4×uint16/8×uint16key，geometry仍16×4；不改采样协议。split边界编码整理成[N,1,2,L]，非四pair容器，不要求batch可被4整除。
- **执行：** 初始本地能力仅单模型Card-M；不因旧ARX有generic/wired而自动加对照臂。旧ARX所有默认与报告行为保持。按实际task数计算2N加密量，按fit数计算更新/前向。仍全部best注册/原实例strict reload/freeze完成后再生成TEST。
- **LED待原文裁定：** 原spec/官方向量或独立公开reference先核；4round=1step，加钥相位必须显式。未核不能造KAT或随选“有效轮数”，LED正式round/Δ及预算在科学运行前集中定清。

## 权限／保留

当前只允许本地开发与无科学调用的具名工程验证；不允许真实cipher/KAT、私有熵、NN前后向、optimizerstep、CUDA、RSS测量、SSH、安装、Gitcommit/push、旧gate重开或evaluate。KAT可先写静态expected及被science marker隔离的未来测试，但不得执行。本地pytest仅假依赖/poison/AST检查，真实科学数值门禁须单独新批准。用户要求连续执行，不在已定工程子步骤间反复索批；新科学周期一次集中冻结权限/预算。保留所有旧配置、源码、结果及五份dirty账本，不reset/clean/stash。

## Review Focus

1. 默认64bit/4pair旧参数／buffer／初始化／输入行为，尤其dedicated和single_pair旧消费者。
2. LEA全128位从编码到head无丢失、单对无跨样本pooling；新CARD不能误调用SKINNY回退。
3. LED运输字与nibble顺序、GF16矩阵方向、常量、128bitkey交替和4round步界；partial轮不能伪造标准定义。
4. 新method/model真实身份与source/checkpoint/template/fixed buffer一致；不套ARX七槽图或306049参数标签。
5. 不复制executor，不新增每batch源码/磁盘I/O；新单臂blocks按task不是fit数量计费，全部best冻结后lateTEST。

## Task 1：原 M 几何与公开入口（工程完成，数值未验证）

**Files:** modify src/cipher_lab/representations/{input,neighborhoods,tasks}.py、src/cipher_lab/models/shared_m/{components,system}.py；create src/cipher_lab/representations/card_m.py、tests/test_card_m.py；必要时tests/test_structure_card_compat.py（仅独立默认人工fixture，非复制同名owner tests）。

**Interfaces:** card_m.py `card_layout(cipher: str) -> CardLayout`（frozen stdlib类型，cipher/block_bits/card/tables），允许LEA/LED两个明确值；`SharedM`上述kwonly参数；默认geometry不变。新model实例仍可 `model(bits,public,rounds=...)`，新raw表示明确1pair/L，legacy入口默认不变。

- [x] RED人工九槽表/逐位MSB0/无跨pairpooling/LEA128head/禁止LEDbackstep/默认schema与初始化调用顺序的失败测试。
- [x] 最小core泛化、公开卡和表；fakeTorch或假组件验证，不真实构造/前向SharedM；不修改旧测试断言、guard、skip。
- [x] GREEN新具名测试及既有纯人工结构回归、Ruff/strictmypy精确文件、主控fresh及独立review。

## Task 2：LED-128密码模块与来源

**Files:** create src/cipher_lab/ciphers/led.py、tests/test_led.py；modify cipher-lab/docs/provenance.json。与Task1不重叠，但实现按序，研究可并行。

**Interfaces:** `encrypt_word_rows(state: NDArray[Any], keys: NDArray[Any], rounds: int)->NDArray[Any]`，nativeuint16[N,4]/[N,8]、1≤N≤65536，canonicalbigendian运输字；内部row-majornibbles，48roundLED128。仅运算不依赖模型/数据/训练。无原样复制未知许可证源码；依据公开算法独立实现并记来源。

- [x] 先核原文/官方向量/可追溯reference，记录允许round定义/末端加钥；未核项不实施猜测。
- [x] RED纯尺寸/拒绝坏dtype/无alias/原地不改等人工测试；真实KAT/前缀/双实现数值测试标science且不执行。
- [x] 最小实现与静态工程验证、独立review；未跑数值明确NOT_NUMERICALLY_VERIFIED。

## Task 3：薄执行接入与正确报告

**Files:** modify现有 plugins/cipher_lab_plugins/arx_pairs/{config,application,training}.py、plugins/cipher_lab_plugins/innovation1/report.py、tests/test_arx_pairs_plugin.py、cipher-lab/README.md；create configs/card-m-lea.json。不新runner或registry。

**Interfaces:** 新method/namespace `card-m-pairs-src-v1`，原arxmethoddefault完全不变；Card-M每task仅1fit，LEA10固定已知Δ。配置新增可选led_rounds/led_difference，只有newmethod+ciphers含LED时必须显式给1..48及非零4uint16difference；不设隐式默认、不出正式LED科学配方，人工fixture可r4/Δ(0,0,0,1)仅验证参数流。新增静态未来能力config仅LEA、百万规模，无运行授权。每task构造一次SharedM+公开card及forward绑定，TRAIN/DEV/TEST同路径；模型输入紧凑uint8[N,1,2,L]只split边界整理。固定tables继续codec/template严格加载。

Task3具体契约裁定：旧`Config()`默认与旧to_dict不变。新method须显式ciphers为LEA/LED有序非空子集，新增字段`led_rounds: int|None=None`与`led_difference: tuple[int,...]|None=None`；oldmethod或不选LED时拒绝nonNoneLED字段；旧to_dict省略新增None字段，保留旧ciphers省略规则。模式由config.modes返回，old仍('generic','wired')，Card仅('card',)。slots依task×实际modes；TEST old保留paired_scores，Card每task仅score_logits单独结果。全体selectedmodel/optimizer原对象保留、strict重载冻结后lateTEST不变。Panel运输encode_pairs对Card切每word实际宽后reshape[N,1,2,L]一次compact，不截LEA/不把pad计入LED真实位。

每fit入口绑定一次public tensor和forward闭包；共享train_step传forward，不修改src训练特判；predict同闭包，不让TRAIN/DEV/TEST走不同表示。Card构造SharedM(SPEC,block_bits=layout.block_bits,pair_count=1,input_view='raw',tables=layout.tables)，SPEC固定旧参数。`summary.models[slot]`保存实际architecture='structure-card-M-v1'/原spec/public13/blockbits/paircount/raw/tables及参数数；以canonical+SHA冻结公开identity并用于metadata，不套七槽wiring。固定buffer独立clone并用既有codec严格加载。模型需要的原card布局名/型以Task1实际CardLayout接口为准。新报告独立render_card_m_pairs：保存TEST单模式、每epochDEV/在线TRAIN曲线、public card/table示意和方法流程、单init/无秘密/缩减轮限制；无数据UNKNOWN，不能拿方法图当完成证据；old render_arx字节不变。

- [x] RED假组装：新method/Card-M真实身份、只选LEA或LED／两task独立、单臂预算、defaultARX兼容、nohotI/O、lateTEST及report缺失值UNKNOWN；check纯stdlib；clean副本CLI fake闭环。
- [x] 最小实现并保持原six/selected ARX行为，head参数和metadata使用实际model spec，不硬报旧1087509/新306049。
- [x] GREEN具名回归、Ruff/mypy、干净副本CLI、taskreview及最终whole-diffreview、主控fresh验收。
- [x] 报告本地完成范围与尚未数值实测边界；以下列出后续科学周期提案，未获新批准前不发布或训练。

## 进度与裁定

2026-12-06：用户确认旧结构卡模式后“推进这个任务”。已核现状HEAD7282d511，五dirty文档保留。read-only架构agent `01a24c59-f105-74b9-92ba-21cfec45b6ca` 完成，推荐原core可选几何；LED原文agent `01a24c62-5ef3-74b9-92ba-21d7edfcec1f` 进行中。实际ARCHITECTURE.md／DECISIONS.md在本轮工作树及B根缺失，未从backups恢复，职责以AGENTS和实际调用链为准。

Ruling: 按用户选旧模式与推进确认执行工程，不重新问采用哪套架构；learned top2保持旧一般结构卡路径，而非SPECK固定route特例。LED选128key以复用采样；正式round/Δ预算不凭“推进”默许，待工程和规格核清后集中确认一次。暂无科学调用／源码修改／发布。

LED规格已由只读研究 `01a24c62-5ef3-74b9-92ba-21d7edfcec1f` 核到2014作者reference，并由parent独立fetch raw code与原KAT文本核对（不执行）。reference pin `https://github.com/inwpu/LED-Block-Cipher/tree/225ab5ac85d91627f7ebcec426939edbecbc48af/Reference-LED-ePrint`，`led-bytes.c` LastModified2014-06-27及`LED2-byte-TestVectors.txt`；all rights reserved，仅作算法/向量参考，不copy/vend源码。不得使用2012旧led.c缺keysize常数的实现或其3131c231...向量。

Task2规范裁定：输入4×uint16最高字优先转16nibble row-majorMSB0；key8×uint16转32nibble，前16K1后16K2。Sbox=(C,5,6,B,9,0,A,D,3,E,F,8,4,7,1,2)；GF16 polynomial0x13，M=[[4,1,2,2],[8,6,5,6],[B,E,A,9],[2,2,F,B]]；每列out[i]=xor M[i,k]*in[k]；行i左移i格。初始xorK1；每轮AC→SC→SR→MC；完成t轮时仅t%4==0注入下一边界key，(t//4)偶K1奇K2。1..47定义为48轮真实前缀，不额外补非步界末轮key。AC第0列xor[8,9,2,3]，第1列第0/2行xor(rc>>3)&7，第1/3行xorrc&7；rc初0每轮先更新rc=((rc<<1)&63)|(((rc>>5)^(rc>>4)^1)&1)，首1末4，再用于当前AC。fresh无global可变轮常量／LEDkeysize。

Task2 future science KAT（不执行）：128key1c1784b5484eecdb393f6a0aca11b91d、P8588826a419d5831→C3e54e8380cf8ba7f；key1fd7eb9bce09a17d74124b4605adfc07、Pf0866b500b8dee50→Cc0de2ce83ac94500；key88544a18d8045cb3283b0a752b881b5f、P77bed9816d8d7e84→C6a1f3d54e4438fe2，均48轮，source上面原文件。zero KAT因optimizedtrace引用不作本轮必需。所有good-input密码调用一律future science节点内，非science只能import/AST/错误输入在round helper前退出。

### Preflight conflict scan

|项目|生产／消费接口|结论／裁定|
|---|---|---|
|Task1内部|默认geometry vs新128单对|新kwonly默认保持原64/4/legacy；全宽128仅显式新实例，不能扩大原TaskSpec训练范围。人工fake构造和AST不执行科学前向。|
|Task2内部|LED nibble几何 vs sampler16/32运输字|明确uint16四字块八字key，不改sample_pairs为4bit。数值KAT仅静态expected／future science不执行。|
|Task3内部|旧ARX两fit预算 vs新CardM单fit|blocks单独按2×task×split数；updates/forwards按真实fit数，不能复制fits计块。|
|Task1→Task2|CardLayout LED64 vsoracle四uint16|统一row-major MSB0，encodingsplit boundary展开全部64；无key流向model。|
|Task1→Task3|SharedMkwonly及card_layout|允许依赖src公开API，modelsource身份不冒充ArxNet；metadata新增pair_count/input_view/tables。|
|Task2→Task3|LED128round语义/KAT|原文核清后再接oracle，未知不默填科学round/Δ；先支持纯能力，正式配置另集中定清。|
|Task1、2、3写集合|core表示/模型、独立LED、既有薄plugin|Task1与Task2明确互不依赖/文件不重叠，可并行实现，分别审查；Task3等待二者接口。父不重复实现代理工作。|

复用已有linked worktree T（detached7282d511，不新建、不安装）。本轮临时证据 `/tmp/card-m-lea-led-sn3vRF1x`，opening.json记录688既有文件字节，仅保护范围不入batch路径。Task1 `01a24c6c-7a6a-74b9-92ba-21db083550ac` 完成：19新人工tests+17旧具名tests通过、1science被排除，Ruff/strictmypy7py通过（实现者报告）；Task2 `01a24c71-c7f6-74b9-92ba-21df22b132d9` 完成：RED43failed1passed→GREEN44passed4science排除，Ruff/mypy2py通过（实现者报告）。后原临时目录 `/tmp/card-m-lea-led-sn3vRF1x` 消失，原因未查明，不将已不在的RED/GREEN日志当现存证据、不重做完成任务；新的验收证据 `/tmp/card-m-continue-9S37sIL6`。

Task1 reviewer `01a24ca6-4dae-7344-b462-a3b3321d6793`、Task2 reviewer `01a24ca6-98cc-7344-b462-a3b4610e20d7` 均只读双Approved，无P0–P3；首报未取得实际HEADdiff，parent生成task1-actual.diff/task2-actual.diff后，两reviewer均已补核通过，基线归因缺口关闭。parent fresh实际执行**80passed/4science deselected /2.39s**（19新CardM+44LED+17旧纯卡／取数表），9py Ruff/strictmypy/diffcheck通过；provenance逐对象对Git7282d511核保留33旧extractions及其他字段全不变，仅append1LED。真实模型初始化数值/前后向、LED有效输入/KAT均未跑，仍NUMERIC_UNKNOWN，不把人工断言当密码数值实测。

已知旧回归 `tests/test_shared_m.py::test_model_and_representation_import_boundaries` 因未改的 `models/structure_experts.py:31 collections.abc` 失败；原命名回归256pass1fail，未弱化断言/skip或改范围外文件，最终继续披露。

Task3 `01a24ca7-7bb3-7344-b462-a3b64ab02d2b` 完成，仅薄入口5py+README+LEA静态配置，使用显式LEDround/Δ必填能力；不为赶进度随意选择LED科研轮数/差分。现存RED日志7个预期功能缺失失败；GREEN136具名tests；实现者clean fakeCLI5passed、5py Ruff/strictmypy通过。taskreview `01a24cb3-5a5e-7344-b462-a3b9fccfe55b` 双Approved，无新增P0–P3。

### 最终主控验收与保留状态

- parent实际执行具名选择 **642passed / 4science deselected /20.30s**；测试覆盖Card-M/LED人工与非法输入、薄插件fake训练装配、single_pair数据fake、train_step fake/device、配置、选择器、旧public卡/邻域、source和报告、旧ARX CLI。不是整个仓库测试绿。
- 干净源码副本535文件，主控重新执行具名静态检查／新Card-M fake CLI／旧ARX fake CLI：**10passed /1.67s**，仍不构造真实模型或加密。
- 实际对14个改动py执行Ruff与strictmypy，通过；diffcheck通过。日志位于 `/tmp/card-m-continue-9S37sIL6/parent-{combined-tests,clean-cli,final-ruff,final-mypy,final-diff-check}.log`。
- 另单独复跑已知旧boundary节点：**1failed /0.09s**，仍是未改 `structure_experts.py` 的 `collections`；不隐去、不弱化或越界修复。没有运行旧模型数值gate。
- 最终整体验证review `01a24cbd-01a8-7344-b462-a3bfc7fbe1bc` 针对17path actual diff及跨组件链路，Spec/Quality双Approved，无新增P0–P3。14py+README/provenance/newJSON共17productpaths，parent逐SHA核review后未变。
- 保留5份无关dirty文档、主仓库index不变；61份既有tracked配置逐字对HEAD相同。未commit/push/SSH/install/GPU或cleanup，外部管理detached工作树原位保留。
- **工程完成／NUMERIC_UNKNOWN**。未执行有效输入LED/helper/KAT、真实SharedM构造或前后向、optimizer更新、私有熵、CUDA、RSS/性能验证，没有LEA/LED旧结构卡M新科学结果。fake报告只存test-owned目录，不冒充科研交付。

### 后续科学周期提案（尚未授权，不执行）

先独立批准一次有限数值门禁：既有LED三KAT及science前缀/批量/所有权检查；新LEA128与LED64 Card-M真实尺寸/有限值/梯度/严格重载验证，小CPU单次各1更新、总2更新，无拟合结论、无额外seed或失败重试。确切具名节点和资源上限须在批准时冻结，不复用已关闭ARX旧gate。

如门禁通过，建议先以现有静态 `configs/card-m-lea.json` 冻结LEA10/既有Δ(0x80000000,0x80000000,0x80000000,0x80000004)，1fit/1init，TRAIN1048576/DEV131072/TEST262144，10epochs/batch2048=5120updates；eval4096；同当前保存配方FP32/Adam/update-cosine、无迁移训练/对照臂。GPU0+8h wall/16h CPU/RSS8GiB/output2GiB/CUDA20GiB仅为提案。若获同时授权，再有限Git发布→同步→唯一直接原生CLI运行→saved-only取回；原生只一次，科学失败不重试，普通有界传输恢复连续推进。

LED正式周期暂不列任意round/Δ：需先集中确定步界轮数/差分依据与同等有限预算，不能将r4/Δ1 fake fixture转成科学目标。若日后选非4倍轮数，还必须披露末端公开可逆1–3轮导致的有效难度相位。
