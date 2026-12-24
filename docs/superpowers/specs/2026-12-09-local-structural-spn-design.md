# 局部＋逐层结构残差网络：PRESENT / SKINNY 设计与拟议测试包

日期：2026-12-09。
状态：APPROVED — 2026-12-09用户在本文网络、固定六fit20epoch、0.5pp容差、唯一CPU门禁、本地开发/精确Git发布/SSH GPU0/native/SCP保存报告整包确认请求后回复“是”。实施仍须先工程审查/fresh验证与唯一门禁PASS，再发布和启动；本文不是跳过门槛的启动凭证。

## 1. 目标及不做什么

统一有效计算的构造规则，而不是 cipher-name → 旧骨干选择器。所有任务采用同一网络形式，公开定义只生成坐标、视图与连接，各任务可以独立重训。此次仅检查两种 SPN：PRESENT64/80 r7 Δ0xD00000、SKINNY64/64 r8 Δ0x2000。仍是单个密文对的差分分类，同 pair 同 key、pair 间独立合成 key，不是创新2位预测。

实践目标是保持旧强结构路径的可用准确率，不能把保住新的弱 raw 基线替代该目标。历史 joint-M：PRESENT 56.0287475586%、SKINNY 55.7827%；旧单任务 SKINNY B-card 56.1752319336% / BCE .6618567360832457。历史训练/选模不同，既作为能力参考，又明确非匹配预算。typed-v2 B 55.6022644043% / 50.0362396240%，不能称已经保住旧能力。

不在本轮添加 SPECK/Feistel/其他密码、课程、seed、训练轮数、额外 view 消融或自动重试；两种 SPN 成功也不证明 Feistel/ARX 通用。旧 v1/v2 周期已关闭，余额不复用。

## 2. 已选方案及替代方案

用户选择：一个局部＋结构残差网络，重复读取 learned hidden 的结构邻域，完整保留 64 个锚点，不提前半块均值。不使用专家 router、最终 logit 集成或算法名骨干分派。

比较过的路线：

| 路线 | 收益 | 本轮取舍 |
|---|---|---|
| 封装旧 M/ResNet/ArxNet，按算法选择 | 工程上最易保留旧图 | 只是接口统一，不符合研究目标 |
| 本文同一逐层 local+structure 网络 | 真正统一计算形式；原始路径和结构路径均有梯度 | 主候选，表达/优化风险需真实比较 |
| 仅复用单张结构表或 typed-v2 单次消息注入 | 参数/激活较省 | 前者删除实际强 word 路径；后者已经未保住 SKINNY，暂不新增 fit |

新网络不是旧 M 的数值等价重构。参数规模相近不保证能力相同，不能把新网络训练失败归为旧结构法失败。

## 3. 源码现状与需保留的机制

主要依据（相对于 cipher-lab）：

- `models/shared_m/components.py`：原 GeometryStem 读取 27 通道有序输入，GN/ReLU 后混合；五个双卷积 Residual；base+residual 读出。
- `plugins/cipher_lab_plugins/innovation1/single_pair/models.py`：四行 computation slots 只是 shape 容器，单 pair 独立读出，不是四 pair 判决。
- `plugins/cipher_lab_plugins/innovation1/four_single/{models,interleave_runtime,structure_cards}.py`：PRESENT P-layer / SKINNY column 只覆盖 nibble gather；word 仍默认表。
- `representations/{input,neighborhoods,card_m}.py`：MSB0、C0/C1/XOR、公开 backstep、固定九槽/零哨兵。
- `plugins/cipher_lab_plugins/arx_pairs/{training,saved_spn,config}.py`：现有有限 method 分派、原训练循环/optimizer/codec/DEV/strict reload/late TEST；读者不复制。

历史已选中 word+nibble 融合：PRESENT 约 .9900/.0100；SKINNY joint 约 .9772/.0228。融合权重不等于准确率贡献，不能据此删除小权重分支或宣称唯一因果。

当前架构/决策根文档在本次只读检查时不存在（根/T 的 ARCHITECTURE.md、DECISIONS.md 返回 ENOENT）。以当前 AGENTS、README、既有 spec 和真实调用链确定边界，不创建替代的虚假现状。

## 4. 公开描述、视图与两张表

### 4.1 边界

纯 stdlib 的公开描述和坐标编译器只接受实际整数、不可变 tuple、公开置换/分组/运算描述，不读 tensor、数据文件、训练结果或秘密。运行时公开 view 解释器只接收密文和已验证描述，不接收 key/标签/历史 logits。

模型构造只接受已编译的固定表与视图身份；`forward` 只接收已编码 tensor。不得在 forward 以 cipher-name/public13 选择不同骨干。旧 M 对照保留旧 public13 router 语义，它不是新候选的通用性声明。

### 4.2 输入视图

PRESENT：identity。

SKINNY：复用既有公开 backstep 的数学语义，且每个密文恰做一次：逆 MixColumns、逆 ShiftRows、去公开 r8 常量；仅未注入轮密钥的下半部做逆 S-box。不逆未知密钥，不称完整逆轮/解密。之后才构造 XOR。

主候选的公开 view 使用有限数据描述：16 行至多三个有序源 nibble 的 XOR（inverse MC，单位是nibble，不是64行bit）、16-cell permutation（inverse SR）、16 个公开 nibble XOR 常数、16-cell 公开 substitution mask 和一个 16-entry inverse S-box。运算后才解包64bits；identity 同样以描述表示。r8 常量由公开常量日程在构造阶段导出，描述不携带秘密。先验证置换/边界/表类型/逆 S-box 及 mask，无效描述在任何科学读取前拒绝。

不得另复制一份 SKINNY 数学实现：优先将既有 backstep 的必要 stateless 变换以机械提取方式复用在旧 wrapper 和新 view evaluator；如不能证明旧顺序/dtype/device/输出完全保持，停止并返回边界问题，不自行重写旧路径。旧 public_backstep API 与既有 checkpoint/行为必须保持。

这只证明给定公开描述可执行，不宣称能从任意密码源代码自动推导逆变换。partial inverse mask 来自公开密钥注入位置；列扫描/word 填槽也含固定建模约定，不能包装成唯一密码依赖图。

L 使用原 StructureCardM 内部旧 view；B/C 使用新的数据描述 view。工程门禁用人工 ciphertext bits 对二者逐值核验，保证 SKINNY不做两次。提取前原函数源码冻结作仅测试基准，CPU gate中对pair_count1/4、rounds1/8/16/32、bool/uint8/float32各batch2比较原函数与新路径；另查r8新descriptor与同源helper。全gate最多128次公开view调用/1024个密文对（不计作model root）。只验证这些CPU人工case，CUDA及其他round/dtype不声称数值等价已实测；只能以机械提取审查保持旧路径。三臂科学输入视图相同。

### 4.3 表定义

两张表均为 `64×9`，锚点 `i=0..63`，sentinel=64，零填充；输出始终回到 MSB0 的原锚点顺序。

1. `word32`：base=32*(i//32)，b=i%32，前八槽 base+(b+d)%32，d=(-8,-5,-2,-1,0,1,2,5)，第九槽 i XOR 32。PRESENT/SKINNY相同，不随成绩改变。
2. `structure`：三个 cell 偏移(-1,0,1) × 三个 bit 偏移(-1,0,1)，cell-then-bit槽序。越界sentinel，不循环。
   - PRESENT：默认 nibble 表中心与源均经 q(i)=63-P(63-i) 变换；P(k)=16k mod63，P(63)=63。
   - SKINNY：连续 column-major cell 扫描 (0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15)；行仍为原 row-major 锚点。12→1跨列邻接是旧建模约定，保留并披露。

坐标编译使用显式 permutation/cell scan 参数，不在编译函数中分支选 cipher。有限 PRESENT/SKINNY实例在静态构造入口选择公开描述，允许；不能选择学习骨干。全部 576 项与既有 verified 表逐项相等，再记身份 SHA；不是仅自生成自核 hash。

## 5. 主候选网络（builder 提议，待确认）

FP32 输入 `[N,1,2,64]`，view 后编码为 `[N,3,64]` C0/C1/XOR。

- stem：Conv1d(3,96,1,bias=True) → GN(8,96) → ReLU。
- 五个 block：kernel=(3,5,7,9,11)，每层参数独立，两张表全层复用。
  - local：Conv1d(96,96,k,padding=k//2,bias=True) → GN8 → ReLU。
  - structure：给当前 h 末尾补一个每次新建的零向量；按 word32/structure 表顺序、channel-then-slot 顺序 gather，每表 `[N,864,64]`，拼为 `[N,1728,64]` → Conv1d(1728,32,1,bias=True) → GN(8,32) → ReLU → Conv1d(32,96,1,bias=True) → GN(8,96) → ReLU。
  - local、structure在同一层都读取同一个 h；concat `[N,192,64]` → Conv1d(192,96,1,bias=False)；out=ReLU(h+fusion)。不作均值、top-k或分支 router。
- head：按 channel-major 展平所有 64×96 → Linear(6144,64,bias=True) → ReLU → Linear(64,1,bias=True)。输出logit；不保留旧M base bypass，这是显式架构差异。
- 初始化：Conv/Linear Xavier uniform；bias0；GN scale1/bias0。B/C从同一seed、同构造顺序初始化，可学习state逐值相同，只有预定固定structure表不同。L单独从头用旧初始化，不注入旧权重。

精确静态参数推导：stem576，五local324000，五structure293760，五fusion92160，head393345；合计 **1,103,841**（旧M1,087,509）。前向名义稠密MAC每pair **45,631,552**，不含gather/GN/ReLU/view/反向/重算。此为静态公式，须在获准数值门禁核实际numel。

### 5.1 激活策略

batch5000一份96×64 FP32约117.19MiB；拼接gather每层约2109.38MiB，五层仅相关保留量约10.30GiB。朴素版本不假定能过20GiB。

固定 **B/C训练均对structure支路使用torch checkpoint(use_reentrant=False,preserve_rng_state=False)**，gather和拼接在checkpoint边界内、GN无运行统计、无Dropout/随机操作/副作用，局部路径不checkpoint，eval不重算。不得按显存现场改变batch/宽度/数表/切精度；不足就停止，不自动fallback。门禁必须覆盖真实生产重算路径、梯度与strict reload；内部重算调用独立记述，不把额外计算藏进root前向预算。静态估算不是显存实测，原生准入失败不算阴性。

32通道瓶颈/新头/GN/融合可能损失旧信号，保持原始通道和残差路径也不保证最终准确率不降。此次无因果拆分各变化的fit预算。

## 6. 模块职责与兼容边界

- `representations`：纯数据描述/坐标编译；必要 tensor view evaluator与无秘密变换。旧公开变换提取保API和顺序，不碰cipher算法。
- `models`：单个新网络、learned hidden gather、初始化和前向。只依赖Torch与已编译的公开值，不读configs/run/labels。
- 既有 innovation1 `StructureCardM`：L对照原实现原API，不复制其网络。只在薄装配中接入当前训练循环。
- 既有 `arx_pairs`：新增有限方法与两份完整单cipher配置，reuse `SpnSavedPanels`/optimizer/train_step/BestSelection/codec/严格加载/RunStore/Meter，不能新造runner、registry或复制训练循环。
- 若接旧M需forward传public/rounds，通过现有forward适配位置传值，不把密码特征逻辑塞训练循环。
- checkpoint：新方法独立图身份/表和view身份；B/C固定表只读且独立可信模板校验，不信保存文件自报值。L保留全部旧固定buffers/旧decoder约束。
- 报告：只读保存曲线/聚合/来源，注明实际参数与重算策略、历史与同期强对照、早期partial UNKNOWN，不触发forward/evaluate/科学标签。
- 旧v1/v2配方、selected reload、BN、RNG顺序、输出格式及历史保存bytes不改变；无全局清理/重构。

## 7. 拟议正式固定矩阵（尚未启动）

每密码独立三fit，两密码共 **6fit**：

| Arm | 模型 | 接线 |
|---|---|---|
| L | 原StructureCardM，1,087,509参数，从头单任务训练 | 旧全部表/public13 router/单对头；不加载历史模型 |
| B | 新LocalStructural，1,103,841参数 | 两张正确公开表 |
| C | 同构LocalStructural，1,103,841参数 | word32不变，仅structure非self有效源错接 |

C固定规则：对每锚i及源j，self j=i与sentinel64不变；其他d=(j-i)mod64∈1..63，改为d'=1+((d-1+31)mod63)，j'=(i+d')mod64。保留槽序、每行padding、self位置、相等/重复关系；无seed搜索。C可以主动伤害传播，B>C仍不独自证明全部结构价值；B≈C允许word/local解释。

每task三臂固定L→B→C，三臂同panel和epoch行序；先PRESENT再SKINNY，前项必须native0+saved-only parent PASS，transport0不能放行。科学约50%的正常完成不改变矩阵；FAILED/STOPPED/UNKNOWN/身份异常停后续科学启动。

固定每fit：TRAIN9M / DEV1M / TEST262144；20epochs；batch5000/eval512；FP32/TF32off；Adam beta(.9,.999),eps1e-8,wd0,amsgradFalse,clip1；逐更新cosine .001→.0001（20epoch完整调度，不是10epoch后续训）。沿用init26111741、sample26111742仅身份、shuffle26111743；不追加seed。

每epoch完整DEV最低BCE选best，exact tie最早；ACC/BCE必须取同一selected checkpoint。每task三臂原实例从新run自有best严格回读全部state，然后eval/freeze，之后才开TEST。已观察TEST、单seed、历史训练不齐，结果只能探索性筛查。

来源沿用已固定M/A/K所有者JSON和原A/K面板：PRESENT三split A；SKINNY TRAIN/DEV K、TEST A。只在split边界核binary SHA/decode，不读旧model/logit值。前置绑定只公开JSON，不能借旧闭环授权重开实际面板。科学新cipher/null数量为0。

### 7.1 精确训练预算

每fit：36000更新；180M TRAIN呈现；20次完整DEV；200262144 root forward rows；75592 root calls（36000TRAIN+39080DEV+512TEST）。

六fit总：**216000更新 / 1080000000 TRAIN呈现 / 120 DEV点 / 1201572864 root forward rows / 453552 root calls / 6 TEST评分 / 0新cipher blocks / 0null / retry0**。

这些root统计不包含checkpoint内部模块重算，不声称等MAC比较。正式root行数采用原Meter的attempted/completed保存值；完整root调用数由冻结recipe和保存的completed batches/DEV曲线/TEST批划分推导并明确标derived，不新增生产per-call仪表。B/C训练structure支路预计每block每update有一次反向重算入口；非reentrant可能early-stop，不能称每次完整重跑。CPU gate用测试hook核首尾结构分支确实重新进入，正式重算次数按完整update派生并标estimated，未测的算子数写UNKNOWN，不能用root次数冒充所有NN算子调用数。

每fit活动墙钟≤8h/CPU≤16h，从该臂初始化前计至TRAIN/DEV/selected reload+freeze后；延迟TEST不算该fit活动计时，但包含在task总预算。利用原guard的合作检查与轻量时钟起点核查，不增scheduler/线程。每task native≤24h/CPU≤48h，两个task总科学native墙钟≤48h/CPU≤96h；task外部native计时包括startup/JSON绑定/训练/TEST/finalize/report写入。现有Meter在绑定后起计的内部预算不冒充native全程硬限；外部owner记录整段native时间，在控制边界发现超预算就停止后续启动并报告。阻塞native/收尾IO可能迟到，不添加自动终止看门狗或声称有OS硬时限；准备/发布/传输另记时。
RSS沿用production_rss_bytes采样每native8GiB。CUDA沿用现有每process allocator fraction上限20GiB，不新增NVML/RSS sampler，不称实际设备显存连续采样峰值；准入nvidia-smi快照另记。输出每task2GiB；合作式预算不等于OS硬限。batch5000资源可行性尚未实测。

## 8. 解释/能力门槛（提议，待用户确认）

不以raw约50%降低目标。逐任务独立判定：

1. 历史能力筛查：B TEST不比历史强reference低超过 **0.5个百分点**；PRESENT≥55.5287475586%，SKINNY≥55.6752319336%（以最强single56.1752319336为锚，并同时列joint55.7827）。这是务实容差，不是已证明统计等价，也不是宣称完全同等精度。
2. 同期控制：B相对L，在各自selected DEV上ACC损失≤0.5pp且BCE增量≤.005；报告TEST paired B−L。不因L本次掉弱而取消历史门槛。
3. 机制观察：selected DEV BCE B<C记方向性正确接线收益，B≥C/无差别如实报告。TEST paired ACC/BCE、discordance与既有区间只作探索，不能拿TEST选架构/扩预算。
4. useful阈值不能替代能力保持门槛；SKINNY50%左右直接不满足实践目标。

旧历史max来自不同selected runs，不是一模型同时达到每个max。20epoch新单训L不是旧18epoch四任务joint或36epochsingle的完整复现。单seed不能检验训练方差；观察容差通过不叫非劣效性证明。能力门槛控制最终候选能否晋级，不控制本轮是否跑SKINNY：PRESENT正常SUCCEEDED即使保分失败仍按固定矩阵做SKINNY，不能以已观察TEST改变六fit矩阵。只有执行FAILED/STOPPED/UNKNOWN/预算/身份异常才停止后续。两任务完成后凡不满足能力门槛均不晋级，不偷偷调参。

## 9. 开发、审查、CPU门禁及权限

现阶段：只读调查和本文。未运行模型、科学数据解码、训练、GPU查询、SSH、Git提交/发布。

获批后先writing-plans，再按模块委派general-purpose实现；不再派子代理。开发限具名fake/static：plugin_isolation、-m not science，禁真实NN构造/forward/Adam/密码/旧NPZ，不跑fullpytest，不改guards/marks来过关。先RED再GREEN，Ruff/mypy strict/no-native-parser、干净源码CLI、独立review、父fresh实测。旧M真实测试未标science的用例不能整文件跑。

唯一CPU数值gate提案：直接调用真实arm assembly/bound forward/原train_step/optimizer/codec/strict reload，不将正式20epoch配置改为非法one-update配方，不进入full training loop，不伪称真实完整CLI已数值小闭环；full-loop dispatch/lateTEST由具名fake测试覆盖。6独立root（L/B/C×2task），每root人工4TRAIN+4DEV+4strict reload后评分行，各1Adam更新；合计 **6Adam更新 /18 root calls /72 root forward rows**。3arm/2view人工输入、末层冻结、固定buffer篡改拒绝、same-object strict reload、B/C同learned初始化、首尾block两路非零梯度、hidden gather逐槽值、checkpoint实际反向重算均需覆盖；view旧/新人工等价可用固定tensor引用，相关非root transform计数另限并在计划列明。gate wall90s/CPU90s，CPU0单线程CUDA隐藏，attempt1/retry0；失败停且原日志保留，不自批技术重试。技术Torch bootstrap/audit封口沿用已审机制，完整production+project startup源在claim前绑定；不是OS沙箱、不声称RSS已实测。

拟议工程审查上限：两个实施任务（公开描述+模型、有限装配+配置+报告）各一次独立task review/最多一次汇总fix wave/一次scoped re-review；之后一次whole review/最多一次汇总fix wave/一次scoped re-review。task与whole额度分别计，不把whole额度倒灌task。任一限定复审仍有重要缺陷即停报，不无限审查/改动，不自动追加gate attempt。不自动用数值预算修工程问题。

拟议操作权限包：本地开发；上述唯一CPU gate；一次精确owned-path Git提交/发布/最多1push；经SSH到已有lxy-a6000，在G:\\lxy范围exact Git同步（最多1 HTTPS fetch，可本机clone成两个任务checkout）后两次native CLI、GPU0既有UUID现场预检；仅保存产物SCP取回/报告。Windows无commit/push，科学源码不经SCP，不安装、不改网络/凭据、不动无关进程、不换卡、不后台调度/看门狗、不自动evaluate或本地重算旧结果。权限仅在用户确认整包后生效，配置文件本身不授权。

GPU准入延续既有v2现场阈值：新鲜GPU0 UUID及主机身份、free≥24000MiB、util≤30%，原始读数/UTC/query退出码留存；单owner、native退出码即刻保留、RUNNING PID/parent/CommandLine/配置/源码证据与最终absence分开。若阈值不满足停止并报，不占用其他卡。

精确发布必须以逻辑release32c124b51b62da05dc15f85abf526365c99173ce为父，不移动实际T HEAD7282d511d26b2d2abb92422c02e579bd533869d9，不改两个真实index，不stage全dirtytree，保护旧文件/refs。新唯一owned-path清单/开场hash需计划建立；既有739files/136refs是旧周期记录，不假定本轮未读就已重新证明。原Windows SUBST别名隔离限制和check-then-write非OS快照继续披露。

## 10. 保存验收/交付与待确认

native完成后仅saved-only：核本地/远端COUNT/DIR/SHA、实际source Git blobs、完整recipe/DEV曲线/selected identity/registered artifacts/TEST结构/native退出/真实counts；不load模型、不再生标签、不forward/evaluate。状态UNKNOWN不可补0或启动下一项。

报告写新 `/workspace/result/local-structural-spn-20261209/`，保留report.md/index.html/source.json/方法图/实存曲线与对比图，注明历史锚点、同期L、B/C、限制和来源。复用仅服务result的本地HTTP，HTTP字节验证不冒充浏览器视觉QA。不得改写已关闭v1/v2原始结果。

需要用户一次确认：本文网络/公开描述/两任务三臂、20epoch固定六fit、0.5pp能力容差、上述唯一CPU gate及本地开发/精确发布/SSH GPU0/native/SCP保存报告权限；不批则不启动科学。用户也可缩预算，但需在运行前统一冻结，不能中途把10扩20。

独立builder check：general-purpose只读session `01a25af6-fffd-7133-9bd9-e807fd881bcc`提出权限/review计数、执行与保分停止条件冲突、时间统计区间、view单位、gate是否进full loop、root/recompute证据六项问题。本版已由主模型明确后五项及review计数：16nibble equations；固定六fit不以TEST适应性截断；原组件直接数值gate而非非法小配方；root调用derived/replayestimated，内部Meter与整段native时间分开；权限仍留给用户确认。该检查是可规划性问询，不替代实现后的Spec/Quality审查。
