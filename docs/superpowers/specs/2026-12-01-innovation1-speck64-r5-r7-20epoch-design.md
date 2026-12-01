# SPECK64/128：5→6→7，每阶段20 epoch的固定池课程实验

- 创建：2026-12-01 UTC。
- 状态：APPROVED / 用户在完整设计、12h/13h新预算、单次发布同步训练取回确认问题后回复“是”；批准本次固定范围实施，正式科学尚未启动。
- 本文记录用户当次批准的范围，本身不是可复用运行许可，也不是已实现入口或运行证据；不恢复已关闭的旧40epoch许可。

## 1. 用户已经选择什么

用户在讨论文献逐轮接续训练后要求“我们也试试5-7看看”，随后明确“每个阶段20轮就行，选A”。已选科学方向如下：

- 同一SPECK64/128单密文对模型，从随机初始化开始依次训练5、6、7轮。
- 每阶段20 epoch，采用A：保留我们的网络、固定数据池、普通Adam和BCE；不同时改成每batch新样本。
- 5、6轮分别新建固定TRAIN/DEV；7轮复用已有七轮TRAIN/DEV，不复用旧模型或旧TEST。
- 阶段间承接该阶段DEV最佳权重，并延续阶段末运行中的Adam状态；不重建Adam，也不回滚Adam至best epoch。
- 只有一个初始化、一条三阶段连续训练链；不是三个随机初始化的独立fit，不追加候选或seed。

补充决定已随本设计在后续“是”中获确认：每阶段20 epoch cosine重新计时；每阶段9M TRAIN/1M DEV；七轮TEST 262,144；native12小时/完整正式周期13小时；下文限定的发布、GPU、SSH及取回范围。批准发生在本设计提出之后，不追溯改写此前权限状态。

## 2. 问题、候选与结论边界

### 2.1 本轮问题

在保持我们的结构模型与固定池协议不变时，先学习同一固定差分的5、6轮任务，再训练7轮，能得到什么七轮DEV/TEST表现？这是一条探索性课程链，不是完整复现SKNet或AutoND。

学习单元为单密文对的二分类；输入仍为现有C0/C1/XOR公开表示。秘密只存在于采样/标签生成侧，不给模型真实key、轮key、中间状态、额外标签或旧答案权重。5、6轮是为了为目标7轮提供参数学习历史，不以低轮分数替代目标结果。

### 2.2 已比较的方案

| 方案 | 变更 | 收益与代价 | 决策 |
|---|---|---|---|
| A 固定池逐轮接续 | 只增加5→6→7学习历史及阶段衔接，保留现有模型/采样家族 | 更容易解释相对我们已有固定池实验的差别；仍与总更新量、LR重启和低轮数据供给共同变化 | 用户选择；每阶段20 epoch |
| B 课程＋持续新样本 | 同时改成每batch生成新训练数据 | 更接近所核查SKNet代码的数据生命周期，但增加新的加密/IO开销和混杂 | 本轮不做 |
| 直接7轮增加epoch/独立60 epoch对照 | 不引入低轮学习历史 | 可控制部分预算混杂，但不是用户这次指定的问题；也增加实际fit | 不追加，本轮只引用已完成10/40 epoch历史基线 |

### 2.3 解释规则

- 已完成七轮随机初始化40 epoch：best epoch8，TEST ACC 0.6854400634765625 / BCE 0.5848349614758646；10 epoch：ACC 0.6838607788085938 / BCE 0.5858425833372025。两者均为各一次初始化和各自独立TEST，不是七次初始化或“七个模型取最大”。
- 新链与旧40 epoch共享七轮TRAIN/DEV和初始化seed，但包含40 epoch低轮预训练、20 epoch目标轮训练，总60 epoch；没有等总更新的直接七轮60 epoch对照。因此只报告描述性差异，不把改进唯一归因于课程顺序。
- 七轮阶段有20次DEV选择；5/6轮各20次上游权重选择，共60个DEV观察点。不同密码轮数的DEV BCE不合并作全局最小值，不把它们当相同难度的直接排名。
- 一个seed，无初始化方差估计、无新增独立确认预留、无预设显著性检验；可能的TEST Wilson区间仅反映固定模型的面板抽样，不是训练方差。
- 若七轮改善：支持“这条完整协议在本次探索中得到更好结果”，不证明课程单独有效、结构机制已查明或达到文献水平。若未改善：只否定该条件下的预期，不否定所有逐轮课程。
- 5为用户指定探索起点；没有核实论文中所有SPECK64实验的实际起始轮，不能把SPECK32的5→6→7→8示例直接当SPECK64精确运行配置。

## 3. 固定科学协议

| 项目 | 设计 |
|---|---|
| 密码/轮数 | SPECK64/128，严格5→6→7，阶段顺序不可重排 |
| 差分 | 全程唯一固定Δ=(0x80,0x80000000)，packed 0x0000008080000000 |
| 判断单位 | 一对密文一项判断，pairs_per_group=1；不增加多pair或多差分输入 |
| key | 每pair独立私有128-bit key，pair内两个块共用key；允许偶然碰撞 |
| 正/负类 | 正类固定明文Δ；负类独立随机明文，两类都实际加密，不用raw random ciphertext替代 |
| 数据规模 | 每阶段9,000,000 TRAIN＋1,000,000 DEV，分层固定池、stage内反复使用 |
| 初始化 | 1次随机M，seed26111741；不加载历史六/七/八轮权重、教师或optimizer |
| 公共流seed | sample26111742、shuffle26111743；不是私有key生成种子 |
| 模型 | 原1,087,509参数M、公开表和输入几何不变，word/nibble固定0.5/0.5 |
| 数值 | FP32/BCEWithLogits；AMP=false、TF32=false，clip_norm=1.0 |
| 优化器 | 原普通Adam，amsgrad=false，betas=(0.9,0.999)，eps=1e-8，weight_decay/L2=0 |
| 更新 | 20 epoch/stage；1800 batch/epoch；5000 pair/batch；gradient_accumulation=1 |
| DEV | 每epoch完成后全量1M，原eval_batch_groups=512，尾64；每stage最低BCE，严格改善，tie取最早 |
| 早停/升轮 | 不早停、不以TEST或50.5%决定升轮；每stage完成20 epoch且工程门禁通过才进入下一stage |
| 最终TEST | 仅7轮，fresh262,144 pair；严格重载7轮persisted best后才生成/评分；只一次 |

public rounds继续按现有前向接口取当前stage的5/6/7；不改变representation实现，不把轮数固定为7掩盖阶段身份，也不提供stage专属额外秘密特征。路由/表仍相同；如现有公开rounds相关变换在不同stage产生变化，应如实作为既有表示行为记录，不称“输入逐bit完全相同”。

## 4. 阶段衔接与学习率（重要）

### 4.1 学习率

提议沿用原cycle-cosine函数及端点/逐batch索引语义：每stage局部cycle为0…35999，对外epoch1…20，周期20 epoch，lr_max=.001、lr_min=.0001；在stage6/7开始时重启同样20 epoch LR时钟。Adam步数继续累计，不是全60 epoch单一cosine，也不是论文每10 epoch线性周期/无调度方案。

该选择用于避免换到较难任务时只剩前一stage末小LR；它本身仍可能影响结果，必须披露，不称单因素纯课程消融。实现时保持原LR函数不改，写出新stage调用索引与fake数值边界测试。

### 4.2 5→6及6→7

每阶段训练20 epoch，分别保存本阶段最低DEV BCE的checkpoint。随后：

1. 校验源stage完整、计数合规，磁盘best路径/字节SHA/metadata/来源/配置/轮数/数据绑定齐全。
2. 严格校验keyset、shape、dtype、有限值、模型几何、固定路由和公开表，不允许strict=False/过滤不匹配层/失败后随机回退。
3. 将已校验权重载回同一个live模型的同一组Parameter对象；保留同一个Adam对象、param-group绑定及全部moment/step。
4. 标记已完成过渡，更新当前stage数据/公开rounds与LR时钟，才允许下一stage的第一次更新。

严禁为了复用现有最终restore而先release/rebuild模型或Adam；那会改变已选的优化器语义。严格live reload属于checkpoint/runtime边界，stage选择与时序归训练层；不让checkpoint模块决定选模或采样。

### 4.3 Adam与最佳权重的时间不一致

这是刻意选择且与已有代码核查相符的“best weights + stage-end live optimizer”，不是最佳完整训练状态恢复。如果best发生在第8 epoch，仍训练完20 epoch后加载第8 epoch权重，而Adam保存第20 epoch末的moment/step。不能将两者都写成“best状态”。

过渡记录至少保存：source round、best epoch/local/global completed update、stage-end local/global update、checkpoint SHA、进入目标round前总update；以及optimizer_preserved=true、optimizer_rewound=false、optimizer_rebuilt=false、parameter_bindings_preserved=true。布尔值须由实际检查支撑，不能仅常量写true。

延续旧任务moments和偏差校正步数可能影响新stage动态，效果大小和方向未确定；不能预先声称有效步长一定比标称LR小或一定受益。若无法无损证明绑定不变，这是实现阻塞，不可偷偷替换成fresh Adam。

### 4.4 最终7轮

最后一次reload用于TEST，不再优化：课程分支继续使用严格live reload，将7轮persisted best载回同一个M并切eval，再允许新TEST；不为最终评价重新初始化第二个模型。原有单阶段recipe的release→restore契约保持不变。没有5/6轮TEST生成、前向或TEST升轮；低轮best和全部DEV曲线仍需保留。任一strict reload失败均不得进入目标stage或最终TEST。

现有state codec围绕CPU预期模板校验，不能假定可直接对live CUDA模型调用旧load_state。新live入口应从现有live模型提取只读CPU schema/预期buffer映射完成全部验证，再原位copy；不另建随机初始化CPU网络、不通过替换Parameter破坏Adam绑定。这项设备边界须有fake验证及独立审查，静态设计不等于已GPU实测。

## 5. 数据身份及访问时序

- 启动新的科学工作前，先对七轮只读来源完成已有规范的owner/config/source/panel校验；身份不符即停止，不先生成5/6数据，也不fallback新建7轮池。
- stage5首次使用前生成并保存其9M/1M；stage6仅在5→6过渡通过后生成其9M/1M。两stage使用不同显式namespace/domain，不重用旧六轮数据或key。
- stage7 TRAIN/DEV只读复用以下固定来源；保留其原namespace与shuffle seed。对外局部epoch1..20、底层shuffle epoch索引0…19，重放历史shuffle流，不能传全局索引40…59而悄悄换序列。
- 新TEST使用本轮新namespace，不读取旧TEST文件、旧预测或标签。旧owner中的历史best/TEST JSON字段仅用于既有源owner一致性核验，不作本轮选择。
- 私有key只用原private entropy接口；derive_seed控制公共抽样/label/shuffle，不代表能从seed复现私有key。
- 新5/6 pool分配有界，历史7轮校验后不应同时常驻所有数值数组；阶段数据加载时序与释放由数据层管理，严格遵守既有RSS限制。

### 七轮来源pins（沿用已接受输入，不再次读数组）

root：`G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01`。
run_id：`innovation1-speck64-single-pair-r7-diffalign-20261201-01`。
namespace/shuffle namespace：`innovation1-speck64-single-pair-v1-20261201-r7-diffalign`。

| 输入 | bytes | SHA256 | panel digest |
|---|---:|---|---|
| run.json | 38948 | 9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08 | — |
| TRAIN | 153017420 | 5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee | ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7 |
| DEV | 17017418 | 3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533 | 08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8 |

word table SHA：`e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf`；nibble table SHA：`8e83f4f7e30d817d7f161c67bf85a8320477bd537097d8f241db3add56d38122`。

## 6. 科学计数、时间与停止

| 项目 | 每stage | 全链上限 |
|---|---:|---:|
| epoch | 20 | 60 |
| optimizer updates | 36,000 | 108,000 |
| TRAIN呈现 | 180,000,000 | 540,000,000 |
| DEV前向 | 20,000,000 | 60,000,000 |
| DEV点数 | 20 | 60 |
| TEST前向 | 5/6为0，7为262,144 | 262,144 |
| 总forward rows | 5/6各200,000,000，7为200,262,144 | 600,262,144 |
| 新加密块 | 5/6各20,000,000，7仅TEST524,288 | 40,524,288 |
| null_words | 0 | 0 |

记账为：一个科学候选、一条chain、三次stage fit调用、一个随机初始化、一个Adam构造、两次live best reload和一次最终best reload；不把三stage记作免费，也不误报三个独立初始化。seed26111741是种子值，不是初始化调用数。科学重试0，额外真实工程/KAT/benchmark/CPU拟合均不包含在本设计内。

数据唯一规模：5/6新TRAIN共18M、新DEV共2M、新TEST262,144；7轮复用9M/1M不是新生成。540M训练呈现不等于540M独立训练样本。stage-specific keys不跨stage共享，不为配对比较复用key。

提议资源：GPU0 UUID `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`，host `DESKTOP-BBLPACJ`，logical cuda:0。启动前free≥24,000MiB、util≤30%，无GPU fallback/驱逐其他任务/安装。保留FP32、20GiB显存配置上限、16GiB RSS、1GiB artifacts、CPU115,200s等既有资源家族设置；静态估算若超过须停报，不擅自扩大。

- native协作预算43,200秒（12h），从本次native入口计时；覆盖来源校验、5/6数据生成、全部三stage、strict reload、最终TEST及保存。
- 完整正式周期46,800秒（13h），从新窗口arm前开始，覆盖预检/Git同步、native、取回/保存证据核验；本地开发和审查不算作GPU运行时间。
- 历史七轮40 epoch约4h23m；60 epoch加新低轮池粗略预估7–9小时，只是外推而非性能保证，未做新benchmark。
- 单个stage无另设小于总预算的硬上限，但有明确36,000更新/20DEV及唯一数据量限制；总Meter/RunStore持续累计，不在stage边界清零。
- 协作预算不是OS硬停承诺。到deadline后既有原生检查应停止新的科学工作并保存实际状态；若未取得实际exit，记UNKNOWN，不以PID消失/本地wait到时当成功或失败。
- 任一身份、预算、保存、source、过渡或数值异常停止本链，不启动下一stage，不重试/从旧checkpoint续训，不新增seed、轮数、epoch或模型。没有按科学分数自动延长的分支。
- 显式取消优先停止新启动/新工作，遵守已存在的本任务取消能力；不新建远端杀进程/调度/看门狗框架，不杀无关进程。硬外部终止能力若用户要求，须单独确认而非假装已有。
- 若窗口过后才获得已完成的保存结果，仍在明确的本轮交付范围内如实取回；另记实际恢复传输时间，不改原window/marker/缺失exit，不发起新科学工作。

## 7. 模块职责与最小边界调整

实现必须复用已有CLI、RunStore/Meter、密码、采样器、FP32 Adam更新、score、LR、strict state codec和source inventory；不是复制三份训练器，更不是外层SSH串行三次完整run。

| 模块 | 本次职责/输入→输出 | 不负责 |
|---|---|---|
| typed配置 | 明确stage5/6/7、20epoch、source pins、阶段传递和预算→规范化严格配方/静态估算 | 不采样、不审批、不SSH |
| SPECK阶段数据小模块 | 当前stage/明确source pins/现有采样器→该stage固定pool与来源证据；拒绝访问其他stage TEST/旧模型 | 不选模、不持有优化决策 |
| 原training阶段seam＋小课程控制模块 | 按固定顺序调用共享单stage训练能力，保留live runtime，总Meter，stage-local选模、过渡和最终TEST | 不推导新特征、不放报告/SSH/通用workflow |
| runtime/checkpoint | 严格验证本stage已保存state、原位copy到同一Parameter，证明Adam绑定/状态未被重置；课程最终也用同一live入口，旧restore不变 | 不选择best、不生成数据、不改模型前向 |
| report | 保存owner中的stage曲线、best、transition、counts→只读MD/HTML/JSON | 不重新load模型/数组、前向、生成标签或选模 |
| source/config入口 | 新typed方法精确分派、加入实际新增源码closure | 不放科研算法或远端启动逻辑 |

候选文件名（实现计划可在相同职责内微调）：`four_single/speck_curriculum_config.py`、`speck_curriculum_data.py`、`speck_curriculum.py`及必要严格live reload小模块/现有runtime扩展；允许对`four_single/training.py`提取最小stage seam，禁止拷贝整个 `_fit`。新课程方法应有独立精确类型/方法身份，避免使旧`type(recipe) is SpeckRecipe`语义静默改变。旧配方、旧序列化字节、旧训练/TEST时序及checkpoint codec保持兼容。

运行只有一个owner/RunStore，stage数据/批ledger/best路径显式带round，最终模型保留清楚的7轮身份；禁止相同task.cipher='SPECK'造成不同stage pool/best字段覆盖。5/6各保留一个best，7保留最终best；transition纳入owner不另建通用事件框架。预计8 ledger/epoch×60=480批文件，另4新pool＋1TEST＋3best=8项；是否另有登记项由实现静态清单说明，不能用预计488宣称实际完整。

## 8. 新身份（目前仅预留）

- 代码基线：已发布干净release `f8ae8f675664a4fe0d2996f87eb6d953948fcea8`，不以dirty main或warm6分支为base。
- proposed worktree：`/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r5-r7-20epoch`。
- proposed archive：`/workspace/git-archives/blockcipher-structure-adaptive-nd-v3/speck64-r5-r7-20epoch-20261201`。
- proposed method：`innovation1-speck64-curriculum-v1`。
- proposed config：`cipher-lab/configs/innovation1-speck64-r5-r7-20epoch.json`。
- proposed run_id：`innovation1-speck64-r5-r7-20epoch-20261201-01`。
- proposed namespace：`innovation1-speck64-curriculum-v1-20261201-r5-r7-20epoch`；5/6分别显式派生r5/r6，7TRAIN/DEV使用历史namespace，TEST使用本轮新namespace。
- proposed remote root：`G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-r5-r7-20epoch-01`。
- proposed release ref：`refs/heads/release/innovation1-speck64-r5-r7-20epoch-20261201`。
- proposed交付：`/workspace/result/innovation1-speck64-r5-r7-20epoch-20261201/`。

这些路径尚未创建/运行，不能给出未实现的curriculum CLI命令。实现后仍通过现有`python -B -P -m cipher_lab check/run`，无新增公开训练命令或虚构`--dev-only`。

## 9. 开发验收门槛（无科学运行）

- 在隔离且精确base的源码环境实施TDD；子代理各自文件范围不重叠、不再委派；main已有无关工作/索引/refs不改，历史artifact只读。
- 使用fake sampler、fake private entropy、fake runtime/optimizer和人工state验证stage5→6→7；禁止真实密码、key熵、Torch更新、真实model forward、GPU/SSH/安装进入工程测试。
- RED/GREEN必须覆盖：精确配方/估算；r7 pins/source校验先于新采样；分stage命名/namespace/shuffle local epoch；stage-local最优/tie；DEV未完成不能保存best；5/6/7 best严格磁盘原位重载；同一model/Adam/Parameter绑定、step不重置；无低轮TEST；最终best reload失败不TEST；过渡失败不继续；全链资源累计、异常实际attempt/completed计数与终态。新测试须显式poison/替换speck64.encrypt_many及真实熵/forward/optimizer，不能仅依赖现有未具名speck64的全局cipher guard。
- 旧SPECK及相关四任务recipe的static check/保存report字节对照；旧snapshot/strict load/replay/计量门禁不弱化。新源码文件必须加入source closure并与Git原始blob独立绑定。
- 运行实际Ruff、strict mypy、guarded `not science` pytest；从干净源码副本验证已实现CLI的合成生命周期。报告实际命令、exit和scope，测试通过不是科学泛化证据。
- 产品/发布辅助/保存结果renderer分别独立审查；最终父核对实际diff和fresh命令证据。只有工程门槛通过且执行许可齐全才允许正式发布/同步/启动。

## 10. 权限、发布、监控与交付

### 当前权限状态

| 能力 | 现在的状态 |
|---|---|
| A方向、5→6→7、每阶段20epoch | 用户已选定 |
| 本地只读调查、设计文档和设计咨询 | 本轮设计准备范围内已进行 |
| 产品代码实现、fake工程验证与独立审查 | 已随设计确认批准；额外真实工程/KAT/CPU拟合不包含 |
| GPU0、正式标签/训练、SSH、commit/push、远端CLI、取回 | 用户后续“是”批准本次限定整链；一条三stage链/重试0，native12h/full13h；旧40epoch许可仍关闭 |
| 独立evaluate/本地重算指标 | 不包含，仍未授权 |
| 安装/升级/换卡/追加seed/重试/新实验 | 不包含，仍未授权 |

提议用户确认本文时一并许可：本地开发/fake验证与审查；父本地将审核过的限定源码/小配置/文档提交并发布一个新release ref（不改main，不stage无关文件；如需公开修正新提交必须重新说明）；远端只exact Git fetch/checkout→现有Python CLI一次原生三stage链→基本日志/native exit；一个候选/三stage、retry0、GPU0/native12h/full13h；保存文件取回和只读报告交付。不同阶段不经SSH或Git各开一次独立训练，不SCP科学源码。

正式arm时才生成新窗口，预检须核host/root/GPU和精确source/config；保留所有control exit作用域（native、sync SSH、launch SSH、controller、SFTP），缺失一律UNKNOWN。只读监控间隔≥300秒，终态汇报；不得自动重启/换卡/延长窗口。

保存接收只核raw SHA/配置源码绑定/NPY headers metadata/JSON ledger与聚合一致性，不解码模型或数值数组，不重新采样、不evaluate。过渡真实性须由运行时证据和fake绑定测试共同支持，不能由最终hash单独宣称。结果report.md/index.html/source.json含方法图、三stage实际保存曲线、7轮新结果与历史10/40epoch描述性并列、协议与缺失证据。沿用无覆盖原子发布语义、仅服务result的loopback HTML，核HTTP字节；没有浏览器视觉实测就明确说明。

## 11. 来源与调查状态

- 代码事实基线：`f8ae8f675664a4fe0d2996f87eb6d953948fcea8`的`four_single/{training.py,runtime.py,speck_runtime.py,speck_config.py,speck_replay.py}`；现有final restore会要求models/optimizers已release，不能直接用于live阶段过渡。
- 历史结果与七轮pins：已接受`/workspace/git-archives/blockcipher-structure-adaptive-nd-v3/speck64-r7-40epoch-20261201/baseline-input-pins.json`、`sync-recovery/parent-saved-audit.json`及已发布报告source.json；本轮设计只读保存文本，没有model/数组重算。
- AutoND论文§6.1：本地`papers/innovation_one/text/2023_cipher_agnostic_neural_training_pipeline.txt`，逐轮示例及每stage10/40epoch；DOI https://doi.org/10.46586/tosc.v2023.i3.184-212 。
- AutoND pinned code：https://github.com/Crypto-TII/AutoND/blob/8d66e0a43a9e6fbbb3624d68296c1b77aa2da779/train_nets.py 。
- SKNet pinned code：https://github.com/CodingHsu/SKNetND/blob/4ada48d3db3d1351ed26a157bac16f6a601e03b7/sknet_vs_resnet/train_sknet_distinguisher.py ，已读取函数：单次make/compile→train_one_round→test_one_round的load_weights→round+1；代码推断仅加载权重而不显式回滚optimizer，不是已执行Keras动态复现。
- 数据/模型/优化器/起始轮/测试面板等与论文仍不同，不把A称严格论文复现。工程是否已支持三stage、Windows是否通过、实际耗时和科学结果在本阶段全部未验证。
- main根ARCHITECTURE.md/DECISIONS.md当前不存在；以实际源码、子目录规则和既有spec调查，不伪造已读这些文件。

## 12. 设计复核及待确认

- 只读源码调查：explore `01a23246-89ca-71be-b396-0ad2d81a4f11`已完成。已纳入exact类型分派、Task键冲突、CPU state schema、stage slot及局部LR/shuffle索引约束；课程最终也live reload，避免再构造随机M。调查未执行代码/GPU，不作为实现验收。
- 科研咨询：deep-research `01a23249-9d49-71be-b396-0ad4279c0d3a`已返回；父核对预算成立，并明确best权重与stage-end Adam来自不同step。咨询中对旧基线初始化次数及Adam有效步长方向的未证实表述不采纳。
- fresh builder-check：general-purpose `01a2324f-738a-71be-b396-0ad94ada97b1`全文只读审查后返回`nothing important left`；这只是设计完整性复核，不是代码/运行验收。
- 父纯stdlib文本与算术检查通过：60epoch、108000update、540000000训练呈现、600262144前向、40524288新加密块；未导入科学模块。主仓现有全局`git diff --check`仍提示无关`training_config.py:249`尾空行，本轮不修不动；本设计文本检查通过。
- 用户已确认设计和完整限定执行授权；进入writing-plans及项目默认子代理实现，门禁通过后才单次发布/同步/正式运行。当前尚无科学调用/远端连接/发布；过程状态以本轮独立ledger为准。
