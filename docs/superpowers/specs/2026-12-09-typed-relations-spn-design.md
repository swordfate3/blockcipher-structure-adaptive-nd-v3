# 统一 typed 公开关系 v2：PRESENT／SKINNY 与 SPECK 对照

状态：**APPROVED／2026-12-09本会话用户在完整设计与有界执行包提问后回复“是”**。批准本文固定方法、本地实现/验证、唯一CPU门禁、9fits、精确发布/SSH/GPU/saved-only取回；不追加seed/轮数/重试/预算。下文“建议/待批准”为设计形成时的提案措辞，现均按本文固定条款获准，不表示可以自适应修改。上一轮SPECK v1已CLOSED_COMPLETE_EXPLORATORY，额度不继承。

## 1. 研究问题和已有证据

目标是**方法通用性，允许每算法独立从头重训**：同一网络形式、同一公开结构转换规则、同一训练政策。不是共享一组权重，不是按cipher-name挑骨干，也不是每个算法看到结果后改特征。用户关注“保留强性能而跨结构可用”，不能把“未提分”自动写成方法不可行。

已完成v1只支持ROT/XOR/ADD/COPY，模型限定2×32状态位，2源端口/12feature/992额外参数。SPECK64/128r7同期 A/B/C TEST ACC=71.1589813/71.1376190/71.1471558%，选中DEV BCE=.5569888600931533/.557324136808004/.557141074306144。说明该形式可训练且观察上保持基线附近，不是严格等价/不劣证明；正确接线收益尚未显示。源码release5f11ab27841cdc3f8f008218a9d65dbaa04db151、runSHA144f0792f09aab0ee201cb745dad09a21801a0fb261b594017f6acae56efcbc5保留。

PRESENT/SKINNY同为64-bit SPN但4-bit S盒和混合结构不同，适合下一次**开发性跨结构测试**。它们参与v2规则设计，因此不是未见算法盲确认。未来规则冻结后须留一个完整算法作为确认对象。

## 2. 备选方案与选择

1. 将S盒/线性层全部分解布尔门：小原语统一，但会引入门级分解选择和组合层次处理；单次消息聚合可能丢失组合。暂不选。
2. **四源端口、统一操作类型和公开真值载荷**：直接表达4-bit S盒/最多3源XOR；同MLP消费全部记录，保留原ResNet。用户已选择此路线，下面精确契约是主助手提案。
3. 继续旧public13+专属gather：不能回答公开程序规则生成关系的问题；不重建专家/router或复用旧ArxNet冒充v2。

只新增完成明确结构表达所必需的字段，不加attention、多步GNN、可学习key、隐藏状态仿真、逆S盒或backstep。

## 3. 统一公开程序和编译规则

### 3.1 边界和不可变契约

独立stdlib `representations/public_relations_v2.py`，旧v1公开接口/配置/关系SHA语义不变；模型模块仅允许§5所述最小机械函数抽取。

公开输入用固定小型tuple契约（字段名允许实现者择简，语义不变）：
- `PublicProgramV2(block_bits=64, stages=tuple[stage,...])`；stage是非空的并行赋值元组。
- 每赋值有opcode及固定目标坐标元组targets；逻辑状态坐标0..63/MSB0，stage内target不重复。只允许下面与opcode对应的字段；无关字段、重复/越界坐标、actual-bool伪int一律拒绝。非ROT源均为逻辑位坐标而非编译后的views。
- COPY/PERM：sources是与targets等长的行元组，每行恰1个源。PERM的targets与源列表均须是全块0..63排列，使用算法公开的目的→源置换，不用实验后手调邻域。COPY可局部。
- ROT：targets恰等于连续scope（SPECK为0..31或32..63），只提供direction和distance(actual-int0≤r<scopewidth)，sources必须为空；按§3.2规则机械生成。不接受另一套权威source行。
- XOR：sources行数等于targets长度，每行1..3个有序状态源，有效端口从port0连续填充，其余sentinel64/mask0。每目标有同长xor_kind元组，其值仅state/opaque/public0/public1：state要求2..3源，其余要求1源。opaque不接受key值/节点/embedding，缺端口只标记未知输入。opaque和public0的数值records可能相同，但program身份保留xor_kind区别；model metadata同时记录program_sha256和records_sha256，不能用tensor相同冒充同一程序。
- ADD：sources行数等于targets长度，每行恰2源；两个源列各为等长连续word坐标域、targets也为同长度word域，对应列位序均MSB0，只按同位2端口展开，不加carry。无另一组word字段；shape校验从sources两列得出。
- SBOX4：每条赋值targets为4个按MSB0排列的目的位（tuple第b项就是输出位b），sources为4个行，每行同一组4个有序输入坐标；sbox为16项actual-int0..15的公开置换表。编译时先绑定目标t[b]与truth row b，生成四条记录，然后才对stage记录按target排序；不得因排序改输出位身份。`x=8x0+4x1+2x2+x3`，tuple次序不是按坐标数值重排。
- 公开程序定义不得依赖模型/训练/配置/保存结果，只有算法公开常量和坐标。无真实秘密/标签/Δ/目标轮数；不展开r个真实轮。

编译输出immutable tuples：block_bits64、opcode顺序、records `(opcode,target,ports[4],masks[4],payload[16])`、schema、miswired策略。统一opcode固定为 `COPY,ROT,XOR,ADD,SBOX4,PERM`。

### 3.2 静态坐标视图与stage提交

初始views[p]=p。每个stage先保存当前views快照；所有赋值从同一快照读取。记录target始终是目标物理bit锚点。stage末一次提交，禁止循环内写回影响同stage后续输出。
- COPY/ROT/PERM：port0来自所选源的当前view，写入后的view继承该源view。ROR(r)源位置 `(b-r)%w`，ROL(r)为`(b+r)%w`。PERM的每目标源由公开置换定义，不做后置全局anchor reset。
- XOR/ADD/SBOX4：从stage前views建立有序源记录，然后只将各自目标view重置为目标锚点。
- 未写入坐标view保持。不把XOR/ADD/S盒结果替换为某个输入坐标；不计算任何真实中间值。所有消息始终从同一raw ciphertext pair读取，静态view只是坐标先验。
- 编译结果按照stage顺序、stage内目标坐标升序输出，固定端口顺序不排序；编译身份绑定程序、payload、策略和最终记录。

### 3.3 公开payload：区分真实S盒，不只是“S盒”标签

16维统一叫`op_payload`。
- SBOX4目标输出位b∈0..3的第x项为 `(S[x] >> (3-b)) & 1`。四源的顺序和这一真值行完整指明输出布尔函数；不另加输出bit onehot，也不加入算法ID。非SBOX不提供sbox字段；所有SBOX源行先绑定输出位b对应的truthrow，再进入stage目标排序，identity保留该绑定。
- XOR公开常数1：payload[0]=1、其余0；常数0/opaque-key XOR为全0。不在前向按常数翻转raw采集位。
- 其余操作payload全0，所有mask/opcode/payload都是固定buffer。
- 模型把truth row当固定输入特征；**不拿raw ciphertext nibble查S盒，不执行公开轮变换/逆变换**。规则只描述public operations，秘密key永不作为输入。

### 3.4 固定错接线C

先完整编译B（静态view不受错线影响），然后每个有效源坐标统一 `p→63-p`；target、端口顺序、mask、opcode、payload、记录顺序/数量及targetcounts不变，sentinel64不改。不是cipher有效程序，不搜索错线seed。

该规则跨3算法相同，避免只在nibble内反转成为同组源位重排序；也仍可能具有对称性或主动伤害模型，B>C不能单独证明结构因果。**v1保持原字内bit反转，v2的C与v1不是相同对照**。

## 4. 三个公开程序数据实例

### SPECK64/128（160records）

0..31为x，32..63为y，顺序五stage：`x=ROR(x,8)`；`x=ADD(x,y)`；`x=XOR(x,opaque-key)`；`y=ROL(y,3)`；`y=XOR(y,x)`。每stage32records。v2同统一payload/4ports；不是保留12维旧支路。无carry或roundunroll。

### PRESENT64/80（192records）

单轮模板 `AddRoundKey→SBoxLayer→pLayer`，不追加末尾whitening。
1. 所有64bit opaque-key XOR，64records。
2. 16nibble并行SBOX4，64records；S=(C,5,6,B,9,0,A,D,3,E,F,8,4,7,1,2)。每nibble输入/输出bit按MSB0。
3. 64bit并行PERM：目的d读源`g(d)=4d mod63`(d<63)，g(63)=63。包括恒等位。字面测试target1←source4。

### SKINNY64/64（225records）

row-major、MSnibble-first，`p=4*(4r+c)+b`。单轮模板 `SubCells→AddConstants/AddRoundTweakey topology→ShiftRows→MixColumns`：
1. 16并行SBOX4，64records；S=(C,6,9,0,1,A,2,B,3,8,5,D,4,E,7,F)。
2. 前8cells(0..31bit)opaque tweakey XOR，32records。cells0/4的轮常数位均被同位置unknown tweakey覆盖，合并为opaque-key XOR拓扑，不提供轮数或轮常数表。
3. 固定`state[8] ^= 0x2`：MSB0全块bit34做单源public1 XOR，1record。**固定与前项合并为同一个33记录并行stage**，目标0..31及34升序；不能由实现者改为另一组序后仍用同identity。
4. ShiftRows全64bit PERM：目标(r,c,b)读源(r,(c-r)mod4,b)，64records。
5. MixColumns从同一ShiftRows后view快照，逐列a,b,c,d并行产生 `XOR(a,c,d), COPY(a), XOR(b,c), XOR(a,c)`，64records。禁止把a^c临时输出锚点当第一行的真实值来源；直接3源XOR。字面列0/bit0：0←(0,40,52)，16←0，32←(28,40)，48←(0,40)。

以上程序是无秘密、单轮公开拓扑，不是逐轮真实状态；S盒表不import密码算法模块（可在纯表示模块保留公开数据常量并注明来源，KAT不在此轮工程scope）。

## 5. 同一网络，不同算法独立权重

`WordResNet(block_words=2)`原类/源码保持，输入仍FP32[N,1,2,64]，统一作为两32位传输半块，并非把SPN原生单元说成32位。

v2独立模型使用/复用原backbone并在stem输出加一次消息。每关系向量：target C0/C1(2)+4源各C0/C1(8)+4mask+6opcode+16payload=**36维**。MLP `36→16→16`、各层ReLU；按targetbit均值（无记录处零），再对anchor j和j+32取均值到32位置；无bias16→32投影P全0初始化。随后原3residual/positionmajorflatten1024/head。raw A仍85025，B/C额外592+272+512=**1376**，总**86401**，B/C相同算量，A/B非等算力。

同initseed构造原backbone在先、branch在后；B/C相同构造/seed，只有fixedsourcecoords不同。P0仅初始化eval等价，不保证训练后性能。v2固定buffers集合完整包含targets/ports/masks/opcodes/payloads/counts（6项），所有24BN可变/strictreload。旧v1模型类公开接口、statekey/5fixedschema和数值操作语义不更改（仅可按下一段机械复用）；不得复制原ResNet/训练循环/decoder。

避免整份模型复制：**允许对v1模型模块机械抽取最小无状态张量函数**，只复用源位gather、target/两半均值、stem后接原residual/head这几段共同操作；两个版本自己负责各自feature拼接、layer构造和buffer注册。保持原v1张量操作/次序、graph/statekeys、初始化RNG消耗、metadata/关系SHA/checkpoint含义；历史release字节不变，WordResNet源码不变。pre-extract源码/AST快照和人工fake输入回归验收旧v1图、状态接口、调用与归约顺序；禁止为了测试再构造/训练旧v1数值模型。新v2gate实测共享路径与v2，不声称追加了旧v1完整数值等价实验。不能先构造12维v1再替换已随机初始化layer；不造无职责转发层或通用模型registry。

表达限制：按target求均值的单次注入对同目标记录的排列不敏感，program顺序虽影响静态view编译与identity，**网络没有显式stage位置/深度特征，也不递归组合消息**。S盒truthrow在单算法训练中也是常量；即使三算法有用，也不能单凭此认定模型理解了程序或依靠truthrow。该限制是本轮固定候选，不因阴性结果补位置码/加层。

静态内存估计(batch5000)：E160/192/225的36维FP32feature约110/132/154MiB；加两层16维输出的粗和约208/249/292MiB，**非peakRSS/CUDA测量**，不含gather/concat/ReLUbackward/backbone/optimizer。关系MLP每record约832MAC，P每sample16384MAC；计算量按E变化但不是按cipher选网络。

## 6. 对照、数据和判读

### 6.1 三配置，不造九模型单次容器

建议新method/namespace `public-relations-resnet-src-v2`，3个完整单cipher配置：SPECKr7、PRESENTr7、SKINNYr8，各同一pluginCLI/task×mode循环串行3fits。**3次原生CLI、共9fits**，顺序SPECK→PRESENT→SKINNY，各新的G:root/id，前一个FAILED/STOPPED/UNKNOWN即停后续，不自动科学重试。

选择三个单cipher配置避免Config新增多源容器/9models+optimizers同时常驻，复用现`SpnSavedPanels.bind/panel(split)`，不新executor/registry。v2分派必须解耦method和cipher：现`relations→speck=True`不能直接扩大；程序选择在assembly只选择公开数据实例，模型/编译器不能cipher-name分支。旧method/config/source/checkpoint语义原样保留。

### 6.2 配方（本次用户已批准，固定）

三算法都是单差分/每decision一个密文pair，pair内同key、pair间独立合成key；公开variant决定keywidth：SPECK128bit/PRESENT80bit/SKINNY64bit。正负平衡，负类独立明文的真实加密，模型只见密文与公开结构。不是固定未知单key位预测。三算法全部相同训练政策：9M TRAIN/1M DEV/262144 TEST固定旧字节，10epochs，batch5000/eval512、FP32/TF32off、Adam(.9,.999)/eps1e-8/wd0/amsgradFalse、clip1、updatecosine .001→.0001。无课程/teacher/旧weights/backstep/XOR额外输入/labels-as-features。每algorithm3独立权重，init26111741/sample26111742(identityonly)/shuffle26111743统一；算法内3arms共享面板及epoch行序。

每fit18000updates/100262144forwardrows，**每fit10次完整DEV，三fit30次**；总9fits **162000updates/902359296forwardrows/810M TRAIN呈现/90次完整DEV**。每fit38052rootforwardcalls、9fits342468；新cipherblocks0/null0。构造seed统一不要求3算法联合训练或权重相同。

每次3arms全部原实例严格回读best/24BN、**v2六fixedbuffers**核对、eval/freeze后才读取该算法TEST，各一次预测；最低完整DEV BCE/tieearliest，沿用score_logits/paired_scores，TEST每样本只对这一算法三arm。TEST已观察，exploratory、不技术封存，不用结果改下一算法的规则/政策。正常完成但约50%的结果仍保留并按固定矩阵继续后续算法，不属于执行FAILED；不因准确率临时跳过或追加fit。

### 6.3 成功分层，不能把50%保住叫有效

主要交付是每algorithm的A/B/C fullDEV曲线、selectedDEV ACC/BCE、finalTEST与配对聚合，不跨cipher比较难度。

1. **工程可行**：退出0/预算/身份/全部回读成立，不能替代区分效果。
2. **实用保持（探索性筛查，不是统计不劣证明）**：预先建议容差B对A的selectedDEV ACC损失≤0.5个百分点且BCE增量≤.005；ACC/BCE都取每臂按最低BCE选中的同一epoch。还须B selectedDEV ACC≥52%、BCE<ln2。两部分都满足且A也≥52%，写“在本轮筛查容差内保持有用基线”；A<52但B达≥52%且BCE<ln2，写“从弱基线获得有用信号”，不贬为只保持随机。若B<52%或BCE≥ln2，纵然B≈A也只能写“保持弱基线/未过实用信号门槛”。这些不是概率/显著性声明，门槛待用户确认、不按结果修改。
3. **结构方向性与有用增益分开**：若B selectedDEV BCE同时小于A和C，仅先记“BCE方向性改善”；只有同时满足第2项有用信号，才写“本设置获得有用的探索性结构增益”。三臂都近随机时的小正向差值不升级为有效区分。finalTEST只描述，单seed/已观察TEST不称稳定/显著。B≈C不证明支路被使用，保留raw主路贡献替代解释。

按算法逐项判读，不把9fits的macro均值称全域通过。矩阵级只写完成/未完成，以及三算法中分别有多少通过上述筛查；若3算法均有用且都在容差内，可写“在本轮3算法开发集上保持有用性能”，不称未见算法泛化。任一算法未有用就明确完整3任务主张未成立，不用SPECK高分遮住SKINNY随机。

历史参考而非新同期：PRESENTraw55.5313%，SKINNYraw50.1320%、backstep51.3580%、最强B-card M56.1752%(36epochs/不同图/selectionTESTreuse)。SKINNY若B/A/C都50%左右则是“模型接口可运行，但未学到有用区分”，不借“没掉分”包装成功；不自动加backstep补救。SPECKv1三臂只背景，新v2需同期A/B/C重跑。

## 7. 固定来源与lazy读取

不新生成真实数据，只复用现savedreader。**三配置source入口冻结**：v2 SPECK用S root/id/pin；v2 PRESENT与SKINNY都用M root/id/pin作入口，PRESENT读取M/A两个ownerJSON、只验证K指针不打开K；SKINNY读取M/A/K三ownerJSON并按下表选择K的TRAIN/DEV和A的TEST。配置不指定历史rawrun作为源，不可将SPECK接到r8。复用原解析与完整校验路径；旧best/曲线/分数若为源owner一致性校验所需仅内部使用，不进入v2对外reuse。v2reuse白名单仅source_run_id/source_run_sha256/source_records/source_recipe/task/panels/test_previously_observed/comparison；source_recipe可为按owner分类的固定公开配方，不携带结果；panels只含root/run_id/ref/bytes/sha256/digest/groups/namespace/origin及必要reusedinput来源身份，不输出baseline/best/curves/TESTscores。

JSON-onlybind/源码identity可在工程阶段验证；来源NPZ/PT只在已批准正式native的显式split路径访问。预检只读取ownerJSON并核SHA，NPZ仅存在/length/reparsemetadata，不预hash/预loadTEST。native_pinned按请求split核bytes+SHA并decoder，TESTlogits仅核成员名不读值。旧模型永不加载。

SPN源链M/A/K保持：
- M root `G:\lxy\shared-m-cipher-nd-runs\20261127-four-task-card-10m-01`，id `innovation1-four-task-card-10m-20261127-01`，135468B，SHAc6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7。
- A root `G:\lxy\shared-m-cipher-nd-runs\20261122-four-task-single-pair-01`，id `innovation1-four-task-single-pair-20261122-01`，77847B，SHA7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf。
- K root `G:\lxy\shared-m-cipher-nd-runs\20261121-skinny-fixed-mse-01`，id `innovation1-skinny-fixed-mse-20261121-01`，48314B，SHA5c6c96d95ef39d941b841d051c3d3df22584bda1cc675ef74791c20e5e66c1d7。历史RUNNING+poolREADY只作固定面板来源，不代表当前进程或训练成功；PRESENT不打开KJSON。
- S root `G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01`，id `innovation1-speck64-single-pair-r7-diffalign-20261201-01`，38948B，SHA9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08。

|task/split|owner|bytes|SHA256|
|---|---|---:|---|
|PRESENT TRAIN|A|153014425|01f4afe40b0a255c89b5c90fd736fd71d60d6f791e38d45dc321510129c5c550|
|PRESENT DEV|A|17014423|41169b41eaec52327c5a8158a678468213f4e776d5931e9fbde984c853d06ff4|
|PRESENT TEST|A|6568698|6e8ea523326fddebf61d997e91c75c72517fbc1edcbd63621553f85e93b05143|
|SKINNY TRAIN|K|153012425|78e6d1a219d3a20f5c3746ae5c45bfb14f33028f09a6cd13fa4f81287739637d|
|SKINNY DEV|K|17012423|ed8792908f1ddca0842e97a55153f02a1efe2467d2a588ae69feae199145441a|
|SKINNY TEST|A|6568697|3a845204b3ccf3afb77b73625219fcd78b107155a9526406fe3693935f1f3c27|
|SPECK TRAIN|S|153017420|5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee|
|SPECK DEV|S|17017418|3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533|
|SPECK TEST|S|6571720|686fd195e533770f53daf307579f4df31a810d3cd27fa71581b8138123575252|

格式：schema1为PRESENT全split、SKINNYTEST、SPECK全split；SKINNYTRAIN/DEV是schema3，slotsA-row-best/A-prime-column-best。均C[N,1,2,8]/y[N,1]、packedMSB0singlepair，不能把K_TEST名字当ownerK。v2 reuse只输出来源/panel必要字段，不继承历史best/curves/TESTscore；内部expected.best只作schema核对，非科学输入。原r8/其他旧method的baselineprovenance不得更改。

## 8. 模块职责与实现边界

- 新表示v2小模块：不可变typedprogram→records/identity，纯stdlib；公开3实例放同模块或职责明确的data模块，不registry、不importciphers/训练。
- 新模型v2小模块：仅参数/forward/fixedbuffer声明；同一class消费3算法；不读cipher-name/config/data/result/真实key。
- `arx_pairs/config.py/application.py`：有限v2单cipher配置/assembly/sourceclosure，旧方法不变；无新Configsource容器。
- `saved_spn.py`：最小v2有限分派，复用原sourcepins/_pinned/_array/decode_panel；不复制reader。不靠newrawreport作为源，而从原M/A/K/S核原面板。
- `training.py`：有限factory/graph/fixedset/domain与三臂结果分派，保留loop/steps/optimizer/Meter/RunStore/BestSelection/checkpoint，不能塞S盒推导/统计/绘图。
- savedreport：新v2结果字段/3task汇总，原已保存指标转录，不触发实验。复用既有reporthelper而不复制整份renderer。method独立schema清楚，不改变v1checkpoint。
- 不改原5数值文件（WordResNet,train_step,checkpointencode,decode_state,speck64cipher），不削弱旧test/mark/guard，不安装。先调查/设计确认→writingplans→委派TDD→独立review/parentfreshverification。

## 9. 验证、预算和权限包（本次用户已批准）

工程只namedfake/static/TDD/plugin_isolation notscience、ownedRuff/strictmypy、cleanbyteidenticalfakeCLI、actualpinnedpublicJSONonlybind。这里actualJSONbind指**本地既有公开JSON镜像**（S/M/A/K）按真实bytes/SHA/schema全绑定：只将原生G:root定位映射到owned镜像路径，保持真实recipe/pins不改，不带NPZ/PT、不调用panel。不是绕过正式Windowsroot检查、不替代现场PS/源文件验证，不额外SSH/CPU数值调用。正式来源预检是每次获准nativeCLI启动流程的一部分，只ownerJSONcontent+NPZmetadata，不额外Python工程任务。工程允许纯stdlib对公开16项S盒表生成/核对truthrow（公开定义计算，不调用encrypt或真实数据生成）；不把它宣称为cipher KAT。固定schema与truthrow人工literalunitcases应覆盖PRESENTPERM/两S盒各4truthrow、SKINNYparallelMixColumns、Cvalidsourceonly、missingpayload、24BN/6fixed/template/earliesttie/失败阻断TEST、3配置兼容/oldv1unchanged。

新增数值路径建议一次人工CPUgate：**7个独立root**(Araw1、3算法各B/C共6)，7Adam/7updates；每root2TRAIN+2DEV+2TEST=42rows/21calls，加A及3B初始P0eval每个2rows=8rows/4calls，总**≤50rows/25rootcalls/7updates**。初始等价比较统一使用同一份人工两行FP32binary x，所以A只forward一次供3B比较；所有B/C主路与A初始state逐参数/24BN比较，同算法B/C支路参数相同。

Gate不经正式Config/CLI，不改变其≥2updates和正式配方限制：在原数值原语层，对7root分别用现make_optimizer和train_step各1update，Meter限总7updates/42regularrows；额外初始eval8rows由门禁计数一并限制到50。现checkpoint encode/decode_state用每root自身state template、独立trusted6fixedclone，逐个fixedtamper须CHECKPOINT_INVALID；gate权限拒绝用不被except Exception吞掉的专用BaseException。所有参数和24BN污染后strict回读原对象，原定TESTcall兼作DEV/reload输出等价，不另造模板或forward。固定buffers身份跟源码合同一致，不冻结BN。

人工binary、0cipher/privateentropy/RSS采样，外部wall≤90s，技术Torchbootstrap在seal前且nativeeffectsUNKNOWN；失败即停/attempt1、无自动重试，不继承v1门禁。

正式建议：3nativeCLI按顺序、9fits、retry0；每runwall10800s/CPU21600s、RSS8GiB/CUDA20GiB/output2GiB，总协作wall32400s(9h)/CPU64800s，非OS硬限。所有root/id在实现配置后冻结到新普通G:兄弟路径，旧目录不覆写；每run新freshGPU0 UUID `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`/free≥24000MiB/util≤30%、不fallback/反复轮询。每次snapshot原值须写不可变launcherproof，不再只留局部变量。

待用户一次确认权限包：本地开发+唯一CPUgate90s；精确independentindexcommit/push≤4、remoteGitfetch合计≤4(一个发布新checkout复用已同步commit)、3次上述GPU0native、savedonlySCP完整manifestCOUNT/DIR/SHA/实际生产closure清单核验（文件数按新发布实际冻结，不沿用172旧值）/exit与counts；不额外安装/认证网络修改/源码SCP/unrelatedkill/科学retry/evaluate重放。

保留T实际HEAD7282d511d26b2d2abb92422c02e579bd533869d9和两真实index/oldrefs/dirty；新逻辑发布父5f11ab27841cdc3f8f008218a9d65dbaa04db151。只精确ownedpaths发布，不reset/clean/stash/newworktree/cleanup，不自动commit本DRAFT。

结果独立`/workspace/result/`目录，report.md/index.html/source.json+方法图；**只有全矩阵完整时才有90DEVpoints/9TESTbars**，否则只画实际已保存完整点，缺失/partial/未启动明确UNKNOWN或NOT_STARTED，不补零。任一nativeFAILED/STOPPED/UNKNOWN时停止后续科学调用，但**允许只读取回该次已保存data/models/result和日志、native.exit及必要本任务process状态**，不得重启/forward/evaluate，取回失败不冒成功；是否取消活动进程只按预先合法本任务身份与用户暂停指令，不杀无关进程。报告HTTP200/byteidentity，未browserQA如实；intake原样savedonly，无np.load/torch.load/标签再生/模型前向/指标重算。周期结束关闭所有余额；出现FAILED/STOPPED/UNKNOWN停止不补跑。

## 10. 已确认范围

已确认：统一typed公开关系路线；PRESENT/SKINNY为目标并包含SPECKv2重检；同网络/规则，允许独立重训，不建专属网络；本次完整设计和以下固定权限包获准。

主助手提出待批准：36维/1376branch、6opcode/4ports/S盒truthrow、64bitC反转、SKINNYopaqueconstant合并、最小机械模型函数复用、3配置9fits含SPECKv2重检、.5pp/.005且≥52%的探索筛查（工程研究筛查约定，不是密码学或统计定理）、CPU7rootgate90s和上述9h最大窗口。预算是上限不是承诺训练耗时，不把门槛/设计或代理报告当权限。

## 11. 只读调查与builder检查记录

- 现实现与格式依据：`cipher-lab/src/cipher_lab/representations/public_relations.py`、`models/public_relations_resnet.py`、`ciphers/present.py`、`ciphers/skinny.py`，以及`plugins/cipher_lab_plugins/arx_pairs/{config,application,training,saved_spn}.py`；未调用密码或模型。
- 来源链交叉核对本地已保存公开JSON：`B/runs/received/spn-resnet-pairs-src-v1-{present-r7,skinny-r8}-20261207-01/data/<id>/run.json`的`summary.reuse`及SPECKv1保存JSON；只读metadata，未复验来源binary。
- 只读integration audit：01a25956-f441-7133-9bd9-e797e33d4334；typed方法审视：01a25957-80b9-7133-9bd9-e799127664e9。两者没有实现/运行测试/密码/NN/SSH/GPU/Git或嵌套代理。
- 独立builder检查01a2596c-61e6-7133-9bd9-e79f974e29d1给出的重要问题已由主助手在本文明确：本地publicJSON镜像定位/现场预检权限归属；各opcode输入shape与S盒输出位绑定；S/M/A/K入口及reuse白名单；弱基线/有用增益/矩阵判读；CPUgate原语路径和共享人工x/调用上限；允许最小机械共享函数以避免模型复制。没有需要用户补充的事实，余下是本文明确列出的方案与预算批准。
