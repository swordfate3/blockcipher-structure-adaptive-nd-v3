# SPECK64/128：固定6轮最佳权重的7轮微调配方筛选

- 创建：2026-12-02 UTC。
- 状态：DESIGN / 已选择方向A、已确认累计8小时GPU预算；本文具体矩阵、实现及发布运行权限待最后一次完整确认。
- 当前只做只读调查、方法咨询及设计文档；没有新训练、SSH、安装、Git提交或发布。
- 本设计不是旧实验续期。上一条5→6→7实验已经 `CLOSED_COMPLETED_VERIFIED_PUBLISHED`，其运行许可仍关闭。

## 1. 通俗版：这次究竟改什么

用户的问题是“前面的权重为什么没有让7轮明显提高”，后续要求优化学习率、优化器等超参数。用户选A：固定同一个已训练6轮best，专门优化7轮微调，不重跑5/6，不改模型。用户在累计8小时预算提议后回复“是”。

本次提出的具体矩阵：

1. 3个普通Adam学习率各跑6 epoch：`1e-4 / 3e-4 / 1e-3`，只用7轮DEV选择峰值。
2. 固定所选峰值，再跑3个6 epoch候选：AMSGrad、AdamW弱衰减、AdamW较强衰减；与步骤1同峰值Adam对照，不重复跑该对照。
3. 在全部6个短筛选中按预定DEV规则选配方；重新从同一个6轮best、全新优化器开始，跑16 epoch，按DEV选其best；最后只做1次新7轮TEST。

全程最多7个fit、总52 epoch、93,600更新；预计native约6.3—7.3小时，8小时是协作上限，不是一定完成的保证。剩余时间不够就保存已完成结果并停，不缩短某个候选冒充公平比较，也不加候选/seed或重试。

## 2. 问题、备选与结论强度

### 2.1 精确研究问题

在同一6轮已训练权重、同一7轮TRAIN/DEV与同一样本顺序下，改变微调学习率、AMSGrad或解耦权重衰减，是否能改善7轮DEV表现，并得到一个可交付的新TEST结果？

这是一轮有界、单起点的配方探索，不是“最新优化器必然更好”，不是严格复现SKNet/AutoND，也不是重新验证跨密码shared-M的全部结论。沿用同一套已经训练的参数作为共同起点，不把“相同架构”说成“共享已训练参数”。

### 2.2 已讨论的方向

| 方向 | 优点/代价 | 决策 |
|---|---|---|
| A：固定6轮best，只调7轮微调 | 直指迁移阶段，低轮计算无需重做；不能检验优化器对低轮预训练的影响 | 用户选择 |
| B：每个配方重跑整条5→6→7 | 能改变上游权重和阶段衔接，但成本更大、因素更多 | 本轮不做 |
| 只做3个LR长跑 | horizon一致、排名更易解释；不回答用户已选的AMSGrad/AdamW配方比较 | 不替换用户选择 |

### 2.3 预定解释

- 当前权重确实来自r6学习，但它本身受上游DEV选择影响；本轮排名只对该起点/池/顺序成立。
- Adam学习率阶段只改变LR幅度。优化器阶段在选出的单一LR上比较，未覆盖optimizer×LR交互；不能把两阶段筛选说成全局最优超参数。
- AdamW相对无衰减Adam的变化包含正则；不能把净收益单独叫“优化器算法优越”。两个AdamW臂之间只改变衰减强度。
- 短跑与最终训练使用同一日程前缀，但6 epoch仍可能误排需要更长适配的配方。最终重fit不是新初始化独立确认；CUDA数值漂移也可能影响同起点重复轨迹。
- 历史68.54%和68.74%只作描述性参照：本轮fresh optimizer、16 epoch日程、选择机会及新TEST均不同，不是只差一个因素的配对TEST。
- 不设未经依据的显著性阈值，不用候选之间离散度估训练方差。BCE逐样本无有界方差保证，不能由1M DEV推出`SE≤0.5/sqrt(n)`。

## 3. 不变的科学语义

| 项目 | 本轮固定 |
|---|---|
| 对象 | 公开缩减轮SPECK64/128，目标严格7轮；不扩展真实部署结论 |
| 差分 | 唯一固定Δ `(0x80,0x80000000)`，packed `0x0000008080000000` |
| 判断单位 | 单密文对一个decision；不多pair、不多差分 |
| key/负类 | 保持源池每pair独立私有128-bit key、pair内共key；两类都真实加密。没有单一固定key外推 |
| 数据 | 同一已接受7轮9M TRAIN+1M DEV固定池；不重新生成TRAIN/DEV、不改类别构造 |
| 模型 | 原M，1,087,509参数，C0/C1/XOR，公开表及所有前向不变，word/nibble固定0.5/0.5 |
| 训练 | batch5000，1800updates/epoch，accumulation1；全部可训练参数按既有梯度路径更新，不冻结新层 |
| 数值/损失 | FP32、mean BCEWithLogits，AMP/TF32/cudnn_benchmark=false；clip norm1.0；label smoothing/kernel-L2/routing penalty均0 |
| 其他优化参数 | betas(.9,.999)，eps1e-8固定；不搜索betas/eps/batch/clip |
| 采样顺序 | 原r7 namespace、shuffle seed26111743；每fit局部epoch索引0..5，最终0..15；不是延用全局epoch |
| 禁止内容 | 不读key/轮key/真实状态，不加载历史r7/r8权重或旧TEST，不新增教师、科学benchmark/KAT或独立evaluate |

clip只作用于loss的梯度，在optimizer.step前调用；不得称Adam内部coupled L2已被此前clip一起缩放。本轮Adam/AMSGrad weight_decay均0，AdamW解耦衰减在step内部处理。clip是否频繁触发、eps是否影响数值及AMSGrad有效步长方向，当前保存证据均不足，不预先断言。

## 4. 共同权重与数据输入（只读来源）

### 4.1 6轮best

- 来源release：`fcbedff95eec608d25c470a9569fdf24e9dc1536`。
- 远端源root：`G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-r5-r7-20epoch-01`。
- 源run：`innovation1-speck64-r5-r7-20epoch-20261201-01`。
- owner：146598B，SHA256 `41a0419892287c5257f998d48308a83446b8164cd39e099ace6a516a5863e2bc`。
- checkpoint：owner-ref `model/M-r6-best.pt`，实际 `models/<source-run>/M-r6-best.pt`；4421741B，SHA256 `8b04ae0dcc9af2ec51c69a9051c98a47aeb2d625d7e3c8c2c9187a06651159bd`。
- r6 best：局部epoch6、local10800/global46800、DEV BCE `0.23678025895517982`。原stage-end为local36000/global72000；它不是新的optimizer状态。
- 来源owner的r6 COMPLETE、登记项、best/curves最低值、public tables/geometry、严格metadata和源代码身份都须验证。实际源checkpoint是schema2 / family `speck64-curriculum-M`，含完整原配方/source/r6 task/stage/pools/r5 upstream SHA/geometry；不能当普通warm6的schema1 `M-best`，不能仅凭文件名/schema或最终SHA推断兼容。
- 父已只读复核本地已接受副本的raw bytes/size/SHA及owner JSON，未decode模型/数组；新训练前将在预算内对远端源重新核验。本文不授予提前模型前向/重新评价许可。

### 4.2 同一7轮TRAIN/DEV

- 源root：`G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01`。
- 源run/namespace：`innovation1-speck64-single-pair-r7-diffalign-20261201-01` / `innovation1-speck64-single-pair-v1-20261201-r7-diffalign`。
- owner38948B，SHA `9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08`。
- TRAIN153017420B，SHA `5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee`，digest `ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7`。
- DEV17017418B，SHA `3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533`，digest `08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8`。
- word/nibble表SHA：`e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf` / `8e83f4f7e30d817d7f161c67bf85a8320477bd537097d8f241db3add56d38122`。

输入身份有一项不符即停，没有新建池/随机初始化/fresh key/换权重fallback。旧owner包含历史TEST聚合字段时仅为已存在记录，不用它们参与新选择；不读旧TEST文件、预测或标签。

## 5. 具体候选矩阵与有限自适应

### 5.1 第一阶段：只改LR幅度

| 固定顺序/ID | optimizer | amsgrad | weight_decay | peak/min LR | 执行 | 日程horizon |
|---|---|---|---|---|---|---|
| 1 / adam-lr1e4 | Adam | false | 0 | `1e-4 / 1e-5` | 6ep /10800updates | 16ep /28800updates |
| 2 / adam-lr3e4 | Adam | false | 0 | `3e-4 / 3e-5` | 同上 | 同上 |
| 3 / adam-lr1e3 | Adam | false | 0 | `1e-3 / 1e-4` | 同上 | 同上 |

三fit均独立从同一r6best开始、构造全新optimizer。以各自6点最低DEV BCE排名；每fit最低点strict `<`、相等保留最早；跨fit精确数值相等按固定候选顺序。所有值必须finite，partial DEV不可成为候选。

### 5.2 第二阶段：固定第一阶段选出的LR

另做以下3fit，每项6ep，从r6best和新optimizer开始，日程完全同形：

| 顺序/ID | optimizer | amsgrad | decay选择 |
|---|---|---|---|
| 4 / amsgrad | Adam | true | 0 |
| 5 / adamw-mild | AdamW | false | 见下表 |
| 6 / adamw-strong | AdamW | false | 见下表 |

普通Adam对照直接使用第一阶段同LR的完整6ep结果；不为凑对照再付一次fit。模型/数据/seed/局部shuffle/day程全部匹配。该阶段不另搜索optimizer专属LR，也不组合AMSGrad+AdamW。

AdamW衰减采用**预先固定的有限分支表**，令`peak*wd`分别约为`1.25e-6`与`1e-5`：

| 选中peak | mild wd | strong wd |
|---|---:|---:|
| `1e-4` | `0.0125` | `0.1` |
| `3e-4` | `0.004166666666666667` | `0.03333333333333333` |
| `1e-3` | `0.00125` | `0.01` |

依据：解耦衰减每更新乘`1-lr_t*wd`，名义wd不能脱离LR总量理解；按上述分支使两个强度在三个可能LR下具有相近的名义累计衰减。对实际被更新的权重，忽略loss梯度时，16ep总乘积分别约缩小1.96%/14.65%，前6ep约1.21%/9.29%。这只是调参剂量标尺，不预测有效性，不称模型真实权重范数一定这样变化。

参数分组固定为：有梯度的卷积/线性等多维权重（`ndim>=2`）参与AdamW衰减；bias和归一化的一维参数（`ndim<=1`）不衰减；requires_grad=false不交optimizer；grad=None的项遵循PyTorch原语不更新/不衰减。所有Adam/AMSGrad候选也使用同一可训练参数集合/分组顺序，非衰减组wd始终0。记录每组参数名、数量和组配置，保证覆盖且不重复。表的累计收缩仅对实际参与对应step的decay组成立，不是全部1087509参数的实测变化。

### 5.3 最终fit

在6个筛选fit中按各自已完成6ep最低DEV BCE选1个配方（strict `<`，精确tie依候选固定顺序）；冻结其完整optimizer/LR/decay身份并保存选择事件，**随后从r6best重新开始**，不从筛选结束/筛选best继续、不继承筛选optimizer、不另换seed。

最终执行16ep /28800updates，使用与筛选一致的16ep完整日程与局部shuffle0..15。全16点最低DEV BCE、strict `<`、earliest tie选最终权重。不会因为另一个筛选fit分数更好而临时改回它，也不会在TEST后改配方。选中配方在最终fit出现NaN/来源不符/超预算时按失败/停止交付，不挑其他候选补救。

## 6. 学习率、strict load及数值实现

### 6.1 日程是前缀相同，不是“各自6ep余弦”

全候选固定无warmup，不新增plateau/early stopping/重启；本轮只搜索LR幅度与optimizer/decay。对fit本地更新`u=0..28799`：

`lr(u) = peak * [0.1 + 0.45*(1+cos(pi*u/28799))]`。

筛选仅执行`u=0..10799`，最终执行全部`u=0..28799`；每epoch1800updates，序列不依赖候选执行长度。无隐形全局cycle偏移。前6ep末约`0.722*peak`，不是`0.1*peak`；短跑仍有未观察后段的排名偏差，不能假装已消除。

选择无warmup是本轮限制因素数目的设计判断，不声称warmup无效或对候选排名不可能有影响。betas/eps/clip固定也不是“已优化”。

### 6.2 strict source到fresh optimizer

每fit：源owner/config/source/panel及checkpoint raw pin完整预校验 → 构建该fit的CPU模型schema → 使用源r6的精确metadata严格decode全部参数/buffer/表 → 所有条目key/shape/dtype/finite/geometry验证通过后加载 → 移到指定设备 → 构造该fit全新Adam/AdamW（state空、step0）→ 才能首次forward/update。

不因复用旧codec把r6源metadata伪造成新r7metadata，不`strict=False`或过滤未匹配层；新r7checkpoint按新owner/fit身份保存。允许每fit构建一个模型供schema与训练使用，完整覆盖初始化值，不声称全周期只有一次模型构造；不为校验另建随机模型，不允许残留未覆盖随机权重。最多7个fit模型构造/7次源strict load/7个新optimizer；构造期间若使用初始化RNG按既有fork隔离记账，实际科学起点一律为已训练r6权重，不称7次独立随机初始化。

最终best通过同一fit的strict live reload原位加载后才TEST；不为了评价额外初始化模型，不恢复optimizer供新更新。每fit相互隔离，完成后释放模型/optimizer，数据可只读复用；总Meter/RunStore不释放/重置。

运行时实际optimizer class、defaults/group lr、amsgrad/decay、state初始为空及每条已消费LR均须可追溯；不能只改配置JSON。保留默认后端语义（foreach/fused均显式记录，初案不另开性能搜索）；不将本地torch版本当远端版本，实际版本在正式预检/owner记录核对，不安装升级。

## 7. DEV-only筛选和唯一最终TEST

当前公开CLI没有通用DEV-only入口。本文**明确提出**只为该固定方法新增内部筛选模式：6个筛选fit只训练/DEV/保存，不生成、不读取、不评分TEST；不能用外层不打印TEST冒充隔离，也不能提前调用现有单阶段完整run再隐去其TEST。

只在6个筛选完成、配方冻结、最终16ep完成且其persisted best strict reload通过后，生成新命名空间的262144pair七轮TEST，评分一次并保存。新key仍由私有熵产生，公共seed不是key种子；新加密块524288，null0。

最多52个完整epoch DEV选择点；候选选择有适应性，最终TEST是该选定模型的新面板评价，不是独立训练seed验证。旧TEST结果已经公开，不参与新候选/门槛/预算调整。最终TEST出来后不追分/反向标签/再evaluate。

## 8. 各项计数与8小时预算

| 项目 | 每筛选fit | 筛选6fit | 最终fit | 全轮上限 |
|---|---:|---:|---:|---:|
| epoch | 6 | 36 | 16 | 52 |
| completed optimizer updates | 10800 | 64800 | 28800 | 93600 |
| TRAIN呈现 | 54000000 | 324000000 | 144000000 | 468000000 |
| DEV forward/完整点 | 6000000 /6 | 36000000 /36 | 16000000 /16 | 52000000 /52 |
| TEST forward | 0 | 0 | 262144 | 262144 |
| forward rows | 60000000 | 360000000 | 160262144 | 520262144 |
| 新加密块 | 0 | 0 | 524288 | 524288 |
| 新TEST pair/key | 0 | 0 | 262144 | 262144 |

重复呈现468M不等于新样本468M。独立TRAIN仍9M，DEV仍1M；无新TRAIN/DEV标签、无低轮调用、无null、无额外真实工程训练/KAT/benchmark、无独立evaluate。每项attempted/completed及pending损耗另记，失败未知不能归零。

### 8.1 时间口径

- **native总上限28800秒（8h）**：从本次native入口开始，覆盖源核验、模型/optimizer加载、所有筛选与最终训练、DEV/TEST、checkpoint及原生报告保存；全局单Meter，无fit间清零/暂停不计时。
- 提议完整远程交付周期最多32400秒（9h），从正式同步前开始，覆盖Git同步、native、结果取回与保存核验；额外1h仅基础设施/传输，不增加GPU/native额度。现在的设计/开发/合成测试不计GPU时间。
- 从历史直接7轮40ep native15769.35s推算，52ep训练/DEV约20500.15s；加2220s加载/校验/TEST/保存估计，约22720.15s（6.31h）。用旧课程整链均速462.59s/ep作较慢参照，约26274.91s（7.30h）。均为粗外推，不是新benchmark/完成承诺。
- 每筛选fit协作上限3300s；最终fit协作上限9600s（包含其TEST/保存）。全局8h优先，单项上限不能相加当额外额度。
- 启动每个筛选前，总剩余native须至少`3300+9600+300=13200s`，保留最终fit和结束记录余量；启动最终fit前至少9900s。不足即STOPPED/INSUFFICIENT_REMAINING，不只跑部分筛选后偷偷改变矩阵。
- 协作检查在更新/DEV分块/IO阶段执行，不承诺OS精确硬杀。长C调用或OS异常可能延后响应；没有exit记UNKNOWN，不能拿PID消失作成功。停止/失败后不新启动下一fit，科学重试0。

### 8.2 机器与资源（提议沿用但需本次确认）

host `DESKTOP-BBLPACJ`，SSH alias `lxy-a6000`，Python `C:\Python313\python.exe`；只GPU0 `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7` / logical `cuda:0`，准入free≥24000MiB/util≤30%，无换卡/驱逐进程/安装。20GiB configured GPU bytes、16GiB RSS、1GiB artifacts、native CPU115200s维持原资源家族上限，不凭时间余量扩大其他配额。

数据池只读引用不复制多份；既有train_stage每256rows分片且每epoch末flush，1800updates=7*256+8，因此每epoch8片；筛选每fit48片，最终128片，全轮416片ledger。另最多7best+1TEST=8科学payload，预计424项，不用预计数冒充实收库存。身份/metadata记录按明确消费者保留，不制造重复证书层。

## 9. 模块职责和最小接入边界

实际基线W：`/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r5-r7-20epoch`，干净release `fcbedff95eec608d25c470a9569fdf24e9dc1536`；dirty main保留不变。根ARCHITECTURE/DECISIONS不存在，依据实际调用链与子目录规则设计，不伪造已读文件。

- **CLI/application**：增加精确typed recipe分派/读取完整固定矩阵；仍通过既有`check/run`，不在CLI放候选排名、训练细节、SSH或通用调参注册表。
- **专属配置小模块**：冻结有限12种LR×optimizer/decay可接受配方（3种Adam＋每个LR下3种AMSGrad/AdamW变体）、实际3+3+1执行树、16ep日程/6ep执行上限、来源pins、总预算；输出规范化完整字典及静态估算，不采样/训练/授权远程。完整12种预登记，不在阶段1后动态改JSON绕过精确匹配。
- **数据/来源小模块**：严格验证r6来源owner与r7固定池，返回只读pool和精确源checkpoint身份；复用已有源核验能力但不借warm6的旧metadata。不给模型key/标签以外信息，不参与选择。
- **runtime/strict load**：将选定候选optimizer真正注入构造和update，严格CPU源加载先于新optimizer与forward；参数分组、optimizer设置/空state见证、fit内严格best reload。不要继续把该配方的optimizer委托给固定`ARCHITECTURE.optimizer`。
- **专属微调控制模块**：只管理3LR→3optimizer/decay→final的固定科学顺序、每fit局部shuffle、DEV选择冻结、全局记账、唯一TEST时序；复用`train_stage`，不复制梯度循环，不作通用workflow/registry或远程调度。
- **LR函数seam**：执行长度与日程长度分开；给train_stage窄可选纯LR回调，默认仍走旧learning_rate；新配方注入显式horizon/optimizer，旧recipe默认调用行为和LR字节不变，不放宽旧`cosine_epochs<=epochs`门。
- **report**：只读保存的候选曲线、最佳点、实际optimizer/source/counters及选择理由，输出MD/HTML/JSON及方法/结果图；不重新load模型/数组或重算科学指标，不反向决定训练。
- **已有共享基础设施**：Meter、RunStore、cipher、模型表示和checkpoint codec格式不变。必要精确分派/入口增加新source closure；旧config/check/report fixture保持兼容。

候选新模块名可在同职责内确定，如`four_single/speck_tuning_{config,weights,data,runtime,report}.py`和`speck_tuning.py`；其中weights独立负责源r6 owner/metadata重建及严格加载，不依赖训练器/密码/TEST。不在旧公共训练循环塞入该实验的大块专属逻辑。新方法接口/DEV-only语义按本文获准后再实现；当前没有可运行的新CLI配置或参数，不给虚构命令。

### 9.1 本轮预留身份（尚未创建/运行）

- method：`innovation1-speck64-r6-r7-tuning-v1`；run_id：`innovation1-speck64-r6-r7-tuning-20261202-01`。
- namespace：`innovation1-speck64-r6-r7-tuning-v1-20261202`，仅最终TEST用其新domain；TRAIN/DEV/shuffle仍严格复用历史namespace。
- config：`cipher-lab/configs/innovation1-speck64-r6-r7-tuning.json`。
- 新worktree：`/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning`，从fcbedff…隔离开发；不在旧课程worktree实现。
- archive：`/workspace/git-archives/blockcipher-structure-adaptive-nd-v3/speck64-r6-r7-tuning-20261202`。
- remote root：`G:\\lxy\\shared-m-cipher-nd-runs\\20261202-speck64-r6-r7-tuning-01`；release ref：`refs/heads/release/innovation1-speck64-r6-r7-tuning-20261202`。
- fit ID固定为上述6筛选ID和`final`；checkpoint slot分别`M-<fit-id>-best`，共7种owner登记路径，不把fit覆盖成同一个M-best。runtime仍可使用单fit内部SLOT，必须显式映射。
- 新checkpoint使用新方法专属schema2/family `speck64-tuning-M`，绑定完整总配方/实际fit配方、fit ID、源r6 SHA、r7 pools、epoch/BCE和geometry；精确metadata由当前owner生成，绝不冒充源r6 metadata。具体字段的无重复序列化布局由实现计划确定并形成消费者契约。
- 一个总owner保存`fits`（仅实际启动的fit及状态/计数/完整曲线/已登记best）、两个阶段选择事件、冻结的final配方及最终test，旧方法owner schema不变。不得把未启动fit伪造为已完成0更新；元数据引用避免重复嵌入整份来源。

## 10. 工程验证、发布与保存交付

实现默认委派Pi general-purpose，设计/源调查只读代理不编码，不派下级代理。委派包逐项明确所有权、模块依赖、验收命令、科学语义和权限。TDD使用人工model/runtime/optimizer/sampler/clock，不做额外密码/熵/前向/更新/GPU/SSH实测。

最低fake验收覆盖：

- 12种合法身份与无越界族，实际3+3+1且每fit独立源加载；JSON序列化/`streams`/构造/更新/ledger所见optimizer与LR完全一致，错误参数不能静默回落ARCHITECTURE默认。
- 3LR/3optimizer固定顺序、strict DEV最低/tie、partial/NaN拒绝；最后从r6重启而不是筛选checkpoint；失败不进入下一fit/TEST。
- 16ep日程前缀逐点匹配，u0/10799/28799边界及fit间从0重置；所有fit同局部shuffle顺序。
- CPU strict source全部metadata/state/table/key/dtype/finite校验、完整覆盖、失败无forward/optimizer/fallback；r6 slot不同于M-best不得过滤或重命名伪造源身份。
- 6个筛选TEST生成/读取/评分全部poison；冻结赢家后唯一最终TEST；最终strict reload失败不TEST。
- 全局Meter/RunStore持续计数，单项/总deadline及剩余门，实际pending损耗/未知保守；保存失败不伪造best或完整DEV。
- 参数组覆盖/互斥、bias/norm wd0、实际optimizer class/amsgrad/decay见证；旧recipe不受新注入影响。
- Ruff、strict mypy、guarded `not science` pytest及干净源码fake CLI闭环；来源/报告旧fixture/新方法renderer独立审查。工程PASS不是新科学证据。

发布/执行（待本文完整确认）：在新隔离worktree从精确release基线开发，父只提交审核通过的代码/小配置/测试/本文/plan，最多一个新release发布；不修改main/index/unrelated refs，不提交产物、权重、数据或凭据。远端只Git exact fetch/checkout→既有原生Python CLI一次固定矩阵→SFTP/SCP取回；不源码SCP、不新增scheduler/watchdog/多层预检/自动网络重试，原生门禁不移除。同步失败停报，不假定历史HTTP/1.1续接许可延续。

取回仅核原件raw SHA/JSON/NPY header/metadata/source/exit，禁止默认load权重/数组、重生标签、rescore或独立evaluate。保存424预期payload及所有实际登记项/ledger，缺失即明确partial。native/sync SSH/launch SSH/传输各exit分别记录，缺失UNKNOWN，不沿用旧有缺陷backup recovery sealer。

新报告独立写`/workspace/result/innovation1-speck64-r6-r7-tuning-20261202/`，保留report.md/index.html/source.json，方法图、6筛选曲线及final16点曲线、选择树、参数分组和真实用时。默认复用仅服务result的loopback8765并验证HTTP bytes，不擅自公网/改转发，不将HTTP/SVG校验说成浏览器视觉QA。所有原始产物和旧失败原位保留。

## 11. 权限状态和确认边界

| 项目 | 当前事实 | 本文请求的限定范围 |
|---|---|---|
| A方向 | 用户已选 | 不再重问A/B |
| GPU累计8h上限 | 用户已确认 | 只此新周期；native全局28800s，7fit/52ep/93600updates上限 |
| 具体矩阵/DEV-only/新配方实现 | 本文提出，尚未最终批准 | 本地实现、fake工程、独立审查，保留旧行为 |
| 指定GPU0/SSH/Git发布/远端CLI | 不继承旧许可，尚未本次完整确认 | 一个新release、指定host/GPU0、新root、一次原生矩阵、科学retry0、取回/报告；full9h内不新增GPU额度 |
| 正式新标签 | 尚未开始 | 仅最后262144pair TEST/524288块；TRAIN/DEV来源只读 |
| 独立evaluate/额外fit/seed/KAT/benchmark/安装/升级/换卡 | 未授权 | 本文不请求 |

确认后按writing-plans形成实现计划，在已批范围内连续推进，不逐步骤再问。任何身份不符、预算耗尽、流程改变或需要新候选/副作用停报；不拿“是”扩大尚未展示的科学族。

## 12. 调查证据和未验证项

- 父已读当前主规则/README/子规则、原课程spec、原config、`models.py`、`four_single/{runtime,config,speck_curriculum}.py`、原owner JSON及closed.json，核r6 raw checkpoint SHA，不decode科学数组/模型。
- 静态调查agent：`01a23662-251c-769f-aeec-0c32560b7cbc`，已返回模块调用链；父核读train_stage（epoch末flush）、r6 identity构造、load_live_state/checkpoint和learning_rate。确认3处optimizer硬编码、需新DEV-only控制器、源是schema2。此前委派列出的innovation1/AGENTS.md在W/B都不存在，实际适用W根及cipher-lab规则；不伪造已读。
- 方法咨询agent：`01a23662-98dc-769f-aeec-0c35239e0f06`，首报告的无界BCE方差、clip/L2顺序、AMSGrad单调步长、衰减有效性阈值等断言被父拒绝并要求更正；本设计不采用这些断言。第二报告的具体52ep矩阵与父纯stdlib计数一致，其warmup无排名影响的断言亦不采用。
- 父读取本地torch 2.14.1+cu130源`optim/{adam,adamw}.py`，确认AdamW解耦定义；这是本地安装版本，不证明远端版本相同。官方网页抓取失败、官方v2.9 raw抓取超时，未改变网络/第三方路由配置。
- 官方参考：<https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html>、<https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html>、AdamW <https://arxiv.org/abs/1711.05101>、AMSGrad <https://openreview.net/forum?id=ryQu7f-RZ>。不以优化器年代/名字作为性能证据。
- 纯stdlib算术：28800日程/10800前缀，prefix normalized LR和9751.34779497928，full15840；52ep计数及近似衰减已复核，不是训练或模型指标重算。第一次临时算术命令有括号语法错误，随后修正成功；最初按fit分片的379库存估计已因实际epoch末flush修正为424，未将其称运行实收。
- 当前本地设计没有新科学验证，不假称Windows/新optimizer路径/GPU已经通过；最终完整设计还需fresh builder-check后交用户确认。
