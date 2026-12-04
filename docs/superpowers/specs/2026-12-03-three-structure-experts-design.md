# 三种密码结构：完整网络专家与公开结构 Top-1 路由

状态：**用户已批准设计及完整固定周期，代码实施已进入整体验收，科学实验尚未启动**。实际验收、门禁和执行消耗以唯一实施计划为准。用户先选择“先训练完整网络专家，冻结后训练路由”，并于2026-12-04对本设计及完整周期明确答复“是”；批准范围以本文件固定预算和§8权限为限。复用现有 `speck64-r6-r7-tuning` 工作树（基线 `03292ebced107e018afcda4bd8a426bb0ca4a269`），保留已修改的上一实验计划。只新增本设计和审批后的唯一实施计划作过程记录，不另建任务包、证明目录或工作树。

## 1. 目的、方法选择与结论边界

目标是利用各密码自身公开结构，通过路由选择一套适合的完整网络；跨密码共享参数不是科研目标。本轮为固定三任务的探索性诊断，不是论文复现、全轮破解或新密码泛化证明。

已讨论两种方案：
- **选定：先专家后路由。** 三套独立完整网络分别接触三个任务，共3次专家fit；各专家内部跨任务用同一套参数，专家之间不共享参数。冻结后拟合一个小路由，能分开检查专家质量、互补性与选择错误。
- 暂不选专家/路由联合训练：路由塌缩与专家训练不足难以区分。也不选中间模块融合：会重新引入特征对齐、归一化及共享读出干扰。

这里只覆盖三张固定public13卡。路由在同一任务内恒定，不是逐样本自适应；卡也能充当任务标识。即使结果良好，仍只能支持这三项的结构条件分派，不能排除“记住三项映射”或证明路由理解了结构。固定分派是实用对照，不要求学习路由必然优于它。

## 2. 固定任务与数据身份

|顺序|密码与结构|轮数|明文差分Δ|私有key长度|
|---|---|---:|---|---:|
|1|SPECK64/128，ARX|7|`0x0000008080000000`|128bit|
|2|SIMON64/128，AND/rotate Feistel|13|`0x40`|128bit|
|3|PRESENT64/80，S盒/P层SPN|7|`0xD00000`|80bit|

每行一对密文、一个标签；正负各半。逐对独立私有key，对内两块同key；正类明文差固定，负类独立明文，两类均真实加密。模型仅见MSB0密文bits `FP32 [N,1,2,64]` 和必要公开结构，输出 `[N,1]` raw logit。密钥、明文、真实中间状态不出数据层；额外pair/差分/旧权重/旧TEST不使用。

复用已有每任务900万TRAIN、100万DEV；不复制或重新加密旧池。源记录和NPZ逐字节SHA、语义digest、任务/编码身份必须核验。只读取这三项的TRAIN/DEV二进制，旧run的其他任务、weights与TEST二进制不访问。远端实际可用性尚未核实；缺失或身份不符即停，不自动改为新采样。

- SPECK池根 `G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01`，run `innovation1-speck64-single-pair-r7-diffalign-20261201-01`，namespace `innovation1-speck64-single-pair-v1-20261201-r7-diffalign`。
  - run.json：38948B，SHA `9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08`。
  - TRAIN：153017420B，SHA `5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee`，digest `ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7`。
  - DEV：17017418B，SHA `3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533`，digest `08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8`。
- SIMON/PRESENT池根 `G:\lxy\shared-m-cipher-nd-runs\20261122-four-task-single-pair-01`，run `innovation1-four-task-single-pair-20261122-01`，namespace `innovation1-four-task-single-pair-v1-20261122`。
  - run.json：77847B，SHA `7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf`。
  - SIMON TRAIN：153014423B，SHA `e536ccaec7b8cd6a58967e29b000d1df0a18a9919e6685b2d476278e24452459`，digest `92cf07f8039bbbb4176a5f5f0a965d7494e03dd1a67602b7652aaca44cbf7907`。
  - SIMON DEV：17014421B，SHA `038c08cd6fd0a224f898df9c528ecab770b8a266cb854598e649dd024164bea3`，digest `1277f08300ff6c2c9e25d7135d80f9cf6989927101e24e9bbdee95c5e33a6578`。
  - PRESENT TRAIN：153014425B，SHA `01f4afe40b0a255c89b5c90fd736fd71d60d6f791e38d45dc321510129c5c550`，digest `3a45229252972bfe61b82b1f3c9ae3e782cb0fa5ec1d1ce785cef0524a138b9f`。
  - PRESENT DEV：17014423B，SHA `41169b41eaec52327c5a8158a678468213f4e776d5931e9fbde984c853d06ff4`，digest `ca1d897c24addf953147c69dca992d579268bafe477d72aac1063546affe9abf`。

TRAIN内部预定无重叠划分：在原始行序的每个类别中，前400万行给专家，余50万行给路由校准。因此每任务专家TRAIN=800万，router-TRAIN=100万；后者绝不参加专家拟合或专家选模。记录来源行索引SHA与view digest，不另存800万行副本。已有DEV仍为每任务100万，仅选专家best及确定对照映射，不给路由梯度。既有DEV影响过研究，本轮不能称完全独立确认。

TEST每任务新建262144对，仅在全部严格加载、路由与对照选择冻结并保存后生成。namespace=`innovation1-three-structure-experts-v1-20261203`；样本seed26120321，与私有key熵分离，不宣称伪随机明文绝不碰撞。复用数据的历史生成/训练成本另列，不计作本轮新加密。

## 3. 三套完整专家（固定，无架构搜索）

保持现有 `SpeckResNet` 和旧四pair专家不变。三个新接口统一 `forward(bits, public) -> logits`；W忽略结构卡内容，R/S只按公开操作选择变换。均不接收Task、配置文件、labels或run路径。

共同数值设置：Conv/Dense Glorot uniform、bias0；BN affine、eps=.001、momentum=.01；每专家一套跨任务BN buffers，无任务专用BN或额外校准。训练次序固定SPECK→SIMON→PRESENT，会形成共享统计量，属于本轮方法的一部分与局限。

- **W：字级网络**。复用 `SpeckResNet()` 原连接图与MSB word排列，得到 `[N,4,32]`。Conv1d(4,32,1)→BN/ReLU；3个残差块，每块两次Conv(32,32,3)/BN/ReLU后加skip，无额外post-add激活；position-major Flatten1024→Dense64/BN/ReLU→Dense1。保持85025参数。
- **R：旋转关系网络**。输入 `[N,8,32]`，依序为 `(ΔL,ΔR,L0,R0,L1,R1,A,B)`，其后与W相同的32宽/3残差块/1024→64→1完整网络。
  - SIMON：`f(x)=(ROL1(x)&ROL8(x)) XOR ROL2(x)`；`u_i=L_i XOR f(R_i)`，`A=u0 XOR u1`，`B=R0 XOR f(u0) XOR R1 XOR f(u1)`。A为同key抵消后的关系，B明确是key-omitted派生特征，不称真实两轮逆状态。
  - SPECK：`A=ROR3(ΔL XOR ΔR)`，B全0；这是公开右字关系，不把模加当XOR、不称完整退一轮。
  - PRESENT：A/B全0。原始4个word始终保留，因此不存在仅因关系不适用而丢掉输入。
- **S：4bit小块/P层网络**。raw C0/C1与其XOR按连续4bit成16个位置，位平面为12通道；另加同类12通道的公开重排视图，共 `[N,24,16]`。PRESENT视图为P层拉回：`Q(i)=63-P(63-i)`，`aligned[...,i]=raw[...,Q(i)]`，再同样分4bit；其他密码Q为恒等。只重排密文坐标，不代入未知轮值或S盒答案。Conv(24,32,1)/BN/ReLU→3个同W的残差块→position-major Flatten512→Dense64/BN/ReLU→Dense1。称小块/置换几何专家，不宣称完整差分传播或S盒求逆。

R/S是新单pair适配，不直接调用锁4pair的 `relation_words`、`component_input` 或它们的聚合head。原始完整输入始终保留；派生特征只改变表示与可学习性，不增加外部信息。

静态公式估计（未构造/前向测量）：W/R/S分别85025/85153/52897参数；Conv/Dense MAC/对分别659520/663616/340032，未计BN、激活、gather、加法、反向及开销。batch5000时一层32通道隐张量约19.5/19.5/9.8MiB，不是峰值显存。三者容量/算力不同，比较的是整套专家效用，不能据此单独归因结构。

## 4. 专家训练与冻结

顺序W→R→S，各从零初始化一次，init seed26120311，独立fork避免污染外部RNG；同seed不等于不同图参数相同。每个fit包含3任务交替更新，共10完整epoch；每任务每epoch1600个batch×5000对。三个专家对同一任务的fit行、batch序与LR完全一致，独立replay游标；shuffle seed26120331及各来源namespace进入已有seed派生，不更改源身份。

- 每expert：48000次更新、2.4亿TRAIN呈现、3000万DEV前向；总3fits、144000更新、7.2亿TRAIN呈现。
- FP32 mean BCEWithLogits；fresh Adam，betas(.9,.999)、eps1e-8、wd0、amsgradFalse、clip1；accumulation1；AMP/TF32/benchmarkFalse。
- LR按实际全局更新u：`.001*[.1+.45*(1+cos(pi*u/47999))]`，u=0..47999。不同任务不重置优化器或LR。
- 每epoch评全部三个100万DEV（chunk512，含尾64）；按等任务macro DEV BCE严格最小选唯一best，精确平局取最早，不early-stop。共30次macro选模观察/90个task-epoch点。
- 共3个模型、3个fresh optimizer构造；best含BN全部state，原实例strict加载，不另造模型或恢复优化器。每个专家best选好后不再更新；三个best全部通过身份/字节/严格加载检查后，设requires_grad=False与eval，冻结含BN。冻结前后state byte digest验证，推理不改buffers。

## 5. 路由拟合与对照

冻结专家在每个任务router-TRAIN各100万对上各预测一次，得校准BCE矩阵 `C[t,e]`（3×3；900万expert forward rows）。标签只进入训练层损失汇总，不是路由forward参数。

新Top1 router为MLP13→16/ReLU→3（275参数），输入只用既有public13。初始化seed26120312；fresh Adam lr=.01，其余betas/eps/wd/clip同上。固定200步，每步三个结构卡全batch，目标
`mean_t sum_e softmax(router(public_t))[e] * C[t,e]`。
只优化router；C是冻结常量，专家没有梯度。训练soft概率仅作可微选择目标，部署取稳定argmax；不能将单元素softmax当训练权重。无负载均衡、温度搜索、额外样本或DEV梯度。保存第200步最终router（不扫描步数选最好），strict原位reload后对三卡各forward一次，确定Top1；平局W、R、S顺序。

所有对照用同一批冻结权重和同一TEST，**不额外fit**：
1. 始终W、始终R、始终S，三条固定策略均报告；“最佳单一专家”仅由所选checkpoint的macro DEV BCE确定。
2. 预定按密码固定分派：SPECK→W，SIMON→R，PRESENT→S。
3. DEV逐任务最小BCE分派，作为可实现的查表选择参考；平局W→R→S。它使用了3次选择机会，不称TEST oracle。
4. 学习到的public13 Top1路由。

在生成TEST前一次保存全部选择。每个TEST task对三个专家各预测一次，保存三列logits与各BCE/ACC；路由/对照从既有logit列取值，不重复模型前向。实际研究评价计算了所有专家，不将它伪称Top1运行耗时；部署只执行选中网络的调用保证由人工fake call-counter测试验证，原生训练不另加benchmark。

## 6. 最坏预算、结果判定与停止

|费用|固定上限|
|---|---:|
|fits|3专家＋1router；单init各一次，retry0|
|专家optimizer更新|144000|
|router optimizer更新|200|
|专家TRAIN forward rows|720000000|
|专家DEV forward rows|90000000|
|校准expert forward rows|9000000|
|新TEST expert forward rows|2359296|
|expert forward总数|821359296|
|router forward cards|训练600＋strict reload后3＝603|
|计入同一forward meter合计|821359899|
|新TEST密文pair / real blocks|786432 / 1572864|
|null words|0|
|原生CLI全局wall / process CPU|28800s / 115200s|
|每expert活动wall / 后处理wall|7200s / 7200s；仍受全局预算约束|
|资源|原A6000 GPU0，process allocator≤20GiB，RSS≤16GiB，产物含tmp≤1GiB|

wall从原生CLI入口计，含旧池核验、训练、校准、TEST、保存；SSH/Git/SCP时间另报告，不混作GPU科学耗时。都是协作检查，不是OS硬期限；原生调用/终态IO可能迟到。最坏启动下一阶段前核剩余额度，费用不明不得记0。

先报告3×3专家DEV/TEST矩阵、每task与macro BCE/ACC、全部选择、相对最佳固定专家/固定密码分派的差值、在线TRAIN曲线和实际费用。固定专家与路由在同一task的选择相同时，其预测完全相同，应明确标注。

- 有用互补性：DEV逐任务最优至少涉及两专家，且其macro BCE相对DEV最佳单专家降低≥.001。这是本轮实用判据，不是显著性或普遍阈值。
- 路由可用性：其DEV macro BCE距DEV逐任务参考≤.0005；最终新TEST报告是否保持该趋势，以及准确率/各任务得失。不要求超过同批专家的逐任务最优查表，不以TEST再选路由。
- 若三任务同一专家占优、互补收益不足、路由选错或弱SIMON近随机，报告对应结论并结束。不改轮数、差分、seed、BN、模型、lr或追加训练。一次seed不足以估训练方差，有限任务不能识别结构因果。
- 身份/输出/GPU门禁失败、非有限值、冻结破坏、保存完整性失败、预算不足或UNKNOWN即停全局；保留partial和实际attempted/completed，未跑项不记阴性。正式重试0，启动dispatch也最多1次；启动失败或UNKNOWN需再次授权，不能换shell继续派发。
- 计划中无第二seed或独立复现实验，预留量为0。结束即关闭，不自动消耗剩余额度。

## 7. 模块归属、最小接入与验证

- `representations`新增一个窄单pair专家表示模块：统一bits/公开变换、坐标与不变量；可依赖现有public13/P层纯元数据，不依赖训练/CLI/ciphers。
- `models`新增完整专家/Top1模块：复用不变的SpeckResNet，R/S独立完整参数与head；只依赖Torch与表示层。旧shared-M/旧dedicated/checkpoint行为不变。
- `innovation1/structure_experts`作为专属方法的小包：config纯stdlib描述/静态预算，data读取三个受约束来源与无重叠view，runtime装配/strict加载，training组装和时序，routing负责校准目标/策略比较，report只读保存值。不新造通用registry/runner，也不往公共train_stage塞专属特征或报告。
- 复用 `TorchRuntime.update/predict`、`train_stage`、`FixedPairReplay`、RunStore、source闭包与现有严格流式SHA工具；旧Pools、estimate、_fit含四任务/单SPECK假设，不能硬塞三任务。对config/cli/application/source及slot允许集合仅窄接入；CLI只解析/选择入口，check不import科学包、不探设备或写文件。
- 科学源码仅Git同步；一个新完整配置、一个实施计划；必要源码/测试按职责建文件，不为“少文件”混合科学职责。最多一个启动脚本，不建监控/取回/renderer框架、receipt或manifest副本。

审批后实施遵循TDD、独立code-review、主控fresh验证：inert/fake覆盖预算、原始行不重叠、replay一致、选模、路由输入隔离、只执行选中专家、冻结含BN、严格加载、TEST迟门禁与失败封存。scoped Ruff/mypy、相关安全pytest、一次临时干净源码CLI check及假执行小闭环；副本立即清理，不恢复旧被删辅助树。

一次人工CPU数值门禁批准上限：W/R/S各batch8一次TRAIN更新、8 DEV和8 strict reload后人工TEST，共72 expert forward rows；router一次3-card更新及reload后三卡forward，共6 router rows；总4 optimizer steps/78 forward rows。仅人工bits/标签和常量C，无真实密码、私有熵、旧PT/NPZ、GPU或性能计时；额度不因测试重跑扩大，其余测试用fake。此门禁已随设计批准，执行后立即关闭，不复用余额。

## 8. 已批准执行权限与交付

**用户已明确批准设计及完整周期。** 允许上述本地开发/一次人工门禁、一次本地Git commit/create-only push、SSH exact fetch/checkout、原A6000 GPU0的固定3＋1fits与新TEST、后台experiment代理监控及只读取回。安装、其他GPU、额外科学probe/KAT/seed、evaluate、本地重新前向/重算指标、重试均不含。原生启动最多一次，任何失败/UNKNOWN不自动派发补启动。

拟议身份：method=`innovation1-three-structure-experts-v1`；run=`innovation1-three-structure-experts-20261203-01`；新远端根 `G:\lxy\shared-m-cipher-nd-runs\20261203-three-structure-experts-01`；本地取回到原主仓 `runs/received/<run>/`。GPU UUID沿用 `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`，启动前需空闲≥24000MiB、利用率≤30%，身份不合不换卡。以上不是可执行新命令；入口完成后才给出实装CLI。

原生数据/模型/报告仍为 `data/<run>/`、`models/<run>/`、`result/<run>/`；新池不复制旧TRAIN/DEV，保留3expert best＋router最终权重、必要曲线/校准3×3/选择与3个新TEST、native stdout/stderr/exit。取回只核JSON计数/身份与不透明字节SHA，不load PT/NPZ或重算。

交付复用原生 `report.md/index.html/source.json` 到 `/workspace/result/<run>/`，包含方法图、3×3结果图和实际曲线；复用仅服务result的localhost HTTP服务并验HTTP，未做浏览器检查则说明。原始结果原位保留，任何报告整理不触发新科学计算。

依据：当前AGENTS/README和实际调用链；不存在独立ARCHITECTURE.md/DECISIONS.md。历史SPECK比较支持字对齐完整网络的可用性（不是多任务W的预验证）；SIMON/PRESENT单pair旧结果分别只有弱/中等信号。既有dedicated均有4pair假设，R/S在本轮属于待检验新适配。SPECK网络上游MIT通知原样保留，表示数学依据和改动记入现有 `cipher-lab/docs/provenance.json`，不安装/执行上游库。其他架构没有声称已复现文献性能。
