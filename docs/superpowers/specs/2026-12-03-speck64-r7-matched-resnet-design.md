# SPECK64/128 七轮：当前 M 与字对齐 ResNet 的匹配诊断

状态：用户已于2026-12-03在本会话对设计与固定窗口整体答复“是”。批准本设计所列本地开发/人工验证、一次Git发布、SSH/SCP、原A6000 GPU0的固定2fit及共享新TEST采样；不包含额外fit/seed/消融、重试、安装或独立evaluate。授权上限不因实现计划或代理决定扩大。

## 1. 问题和方法选择

当前多个非配对历史结果约68.5–68.7%，论文普通ResNet报告约71.6–71.8%。只读源码和人工张量排查尚未确认可解释差距的密码、标签、跨行pooling、邻域、loss或best选择错误。不能把未发现错误等同于没有错误，也不能以协议不同替当前模型辩护。

考虑过的路径：

1. **匹配架构对照（本次方向）**：同一现有TRAIN/DEV、同一逐批行序、相同更新/优化/选模规则，从零训练当前M和字对齐ResNet。先观察当前条件下是否存在模型级性能差距；不分辨具体结构机制，不声称论文复现。
2. **直接复现论文/公开训练脚本**：同时涉及fresh TRAIN/DEV、MSE/BCE、cyclic LR、L2、batch和课程等差异，且公开脚本与论文描述不完全一致。可回答整套方法能否复现，但不能优先定位当前模型与共同协议的关系，故本轮不做。
3. **先改GN/融合/位几何之一**：缺少普通基线时方向选择依据不足；本轮不启动这些消融。

本轮仅2个模型、每模型1个初始化/1次fit，无seed搜索、调参、低轮预训练或续训。两个模型一起构成一次探索性诊断；新TEST不能使其自动成为独立科学确认。

## 2. 科学语义和数据

- 公开缩减轮数SPECK64/128，本机合成数据；七轮，Δ=(0x80,0x80000000)，packed=0x0000008080000000。
- 每个决策恰好一对密文。每pair独立128-bit私有key、pair内共key；正负类均真实加密。无真实系统、第三方数据或生产密码破解结论。
- 复用既有七轮固定池：9,000,000 TRAIN、1,000,000 DEV。复用 `SpeckPoolSource` 的owner、文件SHA、digest及namespace校验，不复制或重新切分源池。
- 两fit均从replay cycle0开始，使用相同现有shuffle seed=26111743和历史shuffle namespace；每epoch同一行序，每行一次、每batch各类一半。
- 不读取旧TEST、旧logits、任何历史模型或优化器权重。历史DEV已经被研究使用，明确为复用探索DEV。
- 两fit完整完成且两个best均持久保存后，严格加载两best，才生成一个共享的全新TEST=262,144 pair；两个模型各评分一次并保存结果。TEST不影响选模、扩预算或追加实验。
- TEST使用本次独立namespace；私有key由现有私有源提供，不由公开采样seed派生。仅新TEST需要524,288次加密块调用。
- 模型输入只含同一pair的密文bits；M照旧计算XOR/公开邻域，ResNet只做无额外信息的字对齐。无key、内部状态、标签、教师或额外pair输入。

## 3. 两个固定模型

### A：当前M不改架构

使用已审查版本746a70e7c3fcdc5004912fb0ed9405946a32e367中的 `SpeckM`：1,087,509名义参数；word/nibble固定0.5/0.5；公开表、GN、suffix、head和现有初始化规则不变。未路由分支不删、不冻结，不为对齐参数量扩缩模型。

### B：author-resnet-connected-v1

参考固定到：https://github.com/CodingHsu/SKNetND/blob/4ada48d3db3d1351ed26a157bac16f6a601e03b7/sknet_vs_resnet/train_resnet_distinguisher.py

采用该文件 `train_distinguisher` 默认depth=3、num_filters=32、ks=3及 `make_resnet` **实际连通图**，在现有PyTorch环境重实现，不新增TensorFlow依赖、不执行或原样导入上游脚本。

- bits [N,1,2,64] → [N,4,32]，四通道依次C0L/C0R/C1L/C1R，字内MSB-first；此变换不增加输入信息。
- Conv1d(4,32,1,bias=True) → BatchNorm1d → ReLU。
- 三个残差块，每块 Conv1d(32,32,3,padding=1,bias=True) → BN → ReLU → Conv1d(32,32,3,padding=1,bias=True) → BN → ReLU，与skip相加；不额外post-add ReLU。
- 参考Keras的channels-last Flatten次序：先把[N,32通道,32位置]变为[N,32位置,32通道]再展平。
- 一个实际连通的Dense(1024,64) → BN → ReLU → Dense(64,1)。公开脚本的 `for d in ds` 每次从 `flat` 接线，前一个Dense分支不连到输出；不把它静默修成两个串联Dense。此细节写入结果限制。
- 输出原始logits，以统一BCEWithLogits训练；取消参考输出sigmoid，不在runtime重复sigmoid。统一协议下不用参考默认MSE、kernel L2或cyclic LR。
- BN affine=True、eps=0.001、PyTorch momentum=0.01，对应Keras默认moving-average权重0.99；训练使用批次统计，DEV/TEST使用保存的running buffers，禁止在DEV/TEST更新这些buffers。PyTorch/Keras的方差估计细节不能宣称逐bit复现。
- Conv/Dense权重用Glorot uniform、bias=0；BN gamma=1、beta=0、running_mean=0、running_var=1。PyTorch seed固定26111741。M保留原初始化，同seed不意味着不同架构有相同初值。
- 静态trainable参数预计85,025；实现测试重算验证。模型差异包括位几何、归一化、深宽、readout、容量和初始化，不把任何结果归因为单一机制。

参数/计算只作设计估计：M每样本卷积/线性约43.31M MAC（包含执行的零relation投影），B约0.66M MAC；未计BN/ReLU/gather/加和、backward或框架开销。单个5000行主要特征图M的96×64 FP32约117.2MiB，B的32×32约19.5MiB，均不是峰值显存。等更新不等参数、FLOPs或时间，必须报告实际耗时，不能称计算匹配。

## 4. 统一训练、选择和最坏费用

助手建议的固定配方：

| 项目 | 每模型 |
|---|---|
| 初始化 | 从零；1个固定seed，无旧weights/moments |
| TRAIN | 9M固定行，batch5000，1800 updates/epoch |
| 训练长度 | 完整10epoch，18,000 updates；不早停 |
| 优化器 | 新Adam，betas=(0.9,0.999)，eps=1e-8，amsgrad=False，weight_decay=0 |
| LR | 同一逐update cosine，u=0..17999，peak=0.001，min=0.0001 |
| 公式 | 0.001*[0.1+0.45*(1+cos(pi*u/17999))] |
| loss | FP32 mean BCEWithLogits；无L2/平滑/路由惩罚 |
| 精度 | AMP/TF32/cudnn benchmark=False；accumulation=1 |
| 梯度 | 全部trainable参数同一全局norm clip1；无额外优化规则 |
| DEV | 每完整epoch评分全部1M；chunk512保留尾64 |
| best | 每模型独立按最低完整DEV BCE严格<替换；精确tie取最早 |
| TEST | 两best加载成功后，共享新262,144 pair，每模型一次 |

最大科学费用（不含既有池的历史生产成本，报告中另列其来源）：

- 2 fits /20个完整epoch/36,000 optimizer updates。
- TRAIN呈现180,000,000行；DEV呈现20,000,000行；TEST前向524,288行；总forward_rows=200,524,288。
- 新标签262,144个pair；real_blocks=524,288；null_words=0。池复用不宣称历史采集免费，也不把两模型重复前向当成额外独立样本。
- 建议正式native全局wall上限8小时（28,800秒，含本次启动后的池读取/训练/DEV/TEST/保存），每fit活动上限3小时，其余共享阶段仍受全局上限；均为现有协作检查，不是OS硬期限。开发/发布/传输耗时另记，不冒充native/GPU耗时。
- 顺序A再B，均完成十轮；未完成项记partial/未启动，不补0或50%。任一失败/UNKNOWN/身份不符/预算耗尽立即停止，不追加fit、不续跑、不复用本轮剩余额度。科学重试0。
- 没有因“更快”而多给B更新；没有因A或B到不了72%而延长。

## 5. 输出和解释规则

每模型保存完整10点TRAIN在线BCE/DEV BCE与ACC、最佳epoch、参数量、实际更新/前向/用时、严格加载后TEST ACC/BCE。TRAIN在线loss不冒充同一冻结模型上的TRAIN评估。

主观察为固定协议下两个DEV选中模型的共享TEST表现，方向B−A，同时展示DEV和学习曲线；不以该观察追加本轮实验。不预设任意百分点阈值来宣布显著；本轮不增加bootstrap/检验/统计框架。单初始化不能估计训练方差；即使差距大也仅支持在本条件下的模型级差异，不分离GN、融合、位对齐或初始化作用。

- B优于A：支持进一步定位模型侧因素，但不证明具体结构机制或必然达到论文值。
- A/B接近：共同训练协议更值得后续检验，但不排除架构×协议交互、预算不足或训练seed差异。
- 两者均较好/顺序反转：如实保留，不追溯选择有利的历史对照。
- 任一不完整：不能拿不等预算作正常最终对比。

原产物沿用RunStore的data/models/result布局，新ID，不覆盖旧结果。只保留必要两个best、共享新TEST、实际曲线/日志/exit和原生报告；源TRAIN/DEV只读复用不另存副本。完成后按用户现有规则取回runs/received/<id>，只核字节/身份/保存计数，不本地重算指标或模型前向；报告交付/workspace/result/独立目录三文件，复用本地HTML服务。

## 6. 模块边界和最小实现

- **模型core**：新增独立字对齐ResNet模块，只接受bit tensor并输出logits；不依赖recipe、数据、密码、训练、运行产物或CLI。M源码和公开表不改。
- **配置**：创新1插件增加本方法的严格双模型配方/fit视图、输入/预算及身份声明；不是通用候选registry。
- **数据**：复用SpeckReplay/FixedPairReplay与现有一次TEST provider；测试标记数据证明同行序。旧NPZ格式/labels/采样语义不改，不读旧TEST。
- **runtime/checkpoint**：专属小adapter只做模型选择/装配、模式/BN buffers、身份及strict加载；共用现有TorchRuntime.update/predict。不复制训练器，不放入结构推导或远程逻辑。
- **训练controller**：固定A、B顺序，复用train_stage和score，控制各best和末端共享TEST；不加入新调度器/runner/审批系统。
- **报告**：从保存结果纯渲染，不创建标签或调用模型。
- **CLI/application**：仅增加固定method分派和静态check，使用已实现check/run入口；新方法目前尚未实现，不把未来命令写成现在可运行。

现有源树的独立ARCHITECTURE.md/DECISIONS.md不存在；边界依据为当前AGENTS、cipher-lab/README和实际调用链。上游提取/重实现来源登记入既有cipher-lab/docs/provenance.json。已读取该固定commit的LICENSE：MIT，Copyright (c) 2025 CodingHsu；实现保留来源与要求的许可通知，不安装或执行上游代码。

## 7. 已批准的验证与执行权限

按本节有界执行：

1. 本地隔离于主目录未提交工作的代码开发，编码委派内置代理；现有父/子AGENTS和科学限制写进任务包，代理不再派代理。
2. TDD、受影响安全测试、scoped Ruff/mypy、一次必要安全回归和独立code-review；不因无关旧告警修全仓库。已有AST边界白名单问题仅在新模型所需边界测试范围修正，不搭车重构/修其他Provider。
3. 纯人工bits/人工标签的CPU数值门禁上限：两模型各一次forward/backward/optimizer step，共2个step；每模型batch8 TRAIN、8 DEV、8 strict-checkpoint-reload后的人工TEST，合计≤48前向行；无真实加密、私有熵、旧weights/NPZ、GPU或性能benchmark。BN buffers、参数覆盖、输出shape、梯度有限性与strict roundtrip按必要断言验证。失败只在该门禁预算内报告；如需追加真实数值门禁先确认，不以测试重跑暗增额度。其余工程测试使用inert/fake，临时产物随测试清理，不留新证明目录。
4. 正式唯一窗口：本地commit/push一次已审查版本→远端Git exact fetch/checkout→现有Python/native CLI；明确允许SSH/SCP和上述固定2fit真实GPU训练/新TEST加密。只用原A6000物理GPU0（GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7），就绪门槛沿用空闲显存≥24000MiB、util≤30%，不换GPU、不安装依赖。
5. 最多一个必要启动脚本，复用既有Git/SSH/SCP；监控由后台experiment子代理负责。不创建取回脚本、watchdog、源快照、重复receipt/manifest/seal、审计框架或额外审核轮次。
6. 只读取回与基于保存结果的报告包含在本轮；evaluate、旧结果重新前向/重算、额外seed/消融/重试、依赖安装均不允许。

本设计文档记录本次用户明确确认，不继承旧实验授权。实施顺序为最小开发/验证/独立审查→一次本地commit/push→远端Git同步与唯一原生启动→后台代理监控/取回。任一阻塞或科学失败按本设计停止，不自动补跑。
