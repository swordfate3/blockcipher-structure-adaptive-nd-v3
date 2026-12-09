# 统一公开关系表示：SPECK64/128 r7 首轮设计

状态：APPROVED／2026-12-09本会话用户在完整设计与权限提问后回复“是”，批准本文固定三臂与权限包。用户已选择“同网络形式＋固定公开结构转换规则，允许逐算法从头重训”，以B结构候选和A无结构基线推进，并要求先试SPECK。授权只限本文，不继承历史额度；超界或失败不自动重试。

## 1. 问题、证据与首轮边界

问题：在保持原raw WordResNet主路、输入信息和训练配方时，一条由公开运算描述统一编译的关系支路，能否改善SPECK r7的DEV BCE，并保持TEST准确率竞争力？它是机制探索，不是跨密码泛化证明。

- 当前最强r7 raw ResNet85,025参数，历史TEST71.1318969727%。它是背景，不是本轮同期对照：历史训练按类平衡batch，本插件现有循环用全池shuffle；本轮必须重新跑A，不声称同seed即可复现历史数值。
- 原ArxNet306,049参数，9M下generic63.9656%／wired68.5825%。其six-layer/seven-slot stencil由SPECK/LEA/CHAM专属条件分支产生，不是公开指令编译器，不重跑或换名。
- 三结构专家实验准确率不足，学得路由未超过固定分派；本轮不做专家或路由。
- 先选r7是已有明确信号、避免r8随机平台及课程混杂。r8、课程、其他密码、额外seed、模型搜索均不在本轮。

首轮只实现并验证公开word指令ROT/XOR/ADD/COPY的有限关系编译，数据实例只有SPECK；不声称已实现SPN/S盒/线性混合等全域表示。后续要证明方法通用性，必须补齐与冻结支持的操作规则，并在未参与设计的算法上允许从头重训、但不改网络/规则/训练策略。若根据该留出算法结果改方法，该算法不再是确认对象。

## 2. 已考虑的方案

1. 重用旧ArxNet generic/wired：工程省事，但再次检验旧stencil，不能回答统一编译机制；不选。
2. 完整运算图／多层typed message passing：表达更丰富，但更换主干、增加许多机制且预算不明；不选。
3. 原ResNet＋单层typed relation gather和共享小MLP：原强主路保留，新增机制小，可用A/B/C分解；推荐，待用户确认。

零初始化支路只保证配对主路的初始前向等价，不保证训练后不掉分。

## 3. 公开描述与编译规则

责任：`representations/`中的纯标准库小模块；只处理不可变公开定义和整数索引，不读配置文件、标签、历史产物、密钥值或真实中间状态。模型无cipher-name分支；SPECK程序只是公开数据实例，不是隐藏在builder里的特殊算法。

输入契约：字宽w、状态字列表、输出字顺序、有限有序word赋值指令。每个操作显式给出opcode、目标寄存器、输入寄存器以及ROT方向/距离；未知key只允许opaque-key标记，不生成key节点/值/可学习key embedding。公有bit坐标MSB0。

冻结规则：
- 每个状态寄存器对应当前密文的一个字槽；临时版本仍锚定所属字槽，不当作可观察的真实状态。
- 每条指令在每个目标bit产生一条记录：(opcode, destination, port0, port1, portmask)。固定有序输入端口，不把ADD/XOR端口打乱。
- ROT的源索引：ROR(r)为(b-r) mod w，ROL(r)为(b+r) mod w；COPY为b。ROT/COPY仅一个有效端口。
- 位级XOR、ADD按相应源寄存器的公开坐标视图取同位端口；ADD首轮不添加carry特征，不声称完整进位依赖。
- 连续ROT/COPY的静态坐标视图按同一规则机械组合；遇到ADD/XOR，结果恢复为目标寄存器锚点视图，不能把非线性输出替换成某个输入值。
- key参与的XOR保留公开状态端口，key端口mask=0且补零。该记录是公开拓扑提示，不计算key、不执行真实加密或逆轮。
- 不读Δ、不因目标轮数展开隐藏状态、不计算逆S盒或任何另加专属特征。轮数7只属于采样任务。

SPECK程序实例：x=ROR(x,8)；x=ADD(x,y)；x=XOR(x,opaque-key)；y=ROL(y,3)；y=XOR(y,x)。约5w条关系。它描述公开轮运算模板在当前密文字坐标上的先验，不是声称这些坐标就是同一真实轮的输入/中间量；这种锚定可能无帮助，是本轮要检验的风险。

C错接线控制：编译B后，对每个有效源端口做字内bit反转p(b)=w-1-b，目标不变；opcode、端口顺序、mask、每字源索引出现次数和总记录数不变。它不是有效密码程序，只是结构对照。原始信息主路完整保留；错线可能主动伤害，故B>C不能单独证明全部收益来自结构。

## 4. 网络与参数预算

A：原`WordResNet(block_words=2)`，不改其源码/数值图，85,025参数。

B/C：组合并复用同一WordResNet子模块，在原stem输出处加一次支路：

对每条目标bit关系e，向量z由目标C0/C1、两个源端口各自C0/C1共6个bit、2个portmask及4维opcode one-hot组成，共12维；缺失源严格补零。

m_e = Linear16(ReLU(Linear12to16(z_e)))，再ReLU；同一MLP处理全部opcode/位置。按目标bit对关系求均值，缺关系时零。得到每bit16维，按原C0L/C0R/C1L/C1R字对齐所对应的bit位置聚合到32位置（只在2个状态字维取均值，pair两端已在输入特征中，不能再增加pair样本）。

P为无bias的16→32投影，权重初始化全0。h = original_stem(raw_words) + P(mean_relation_messages)。随后复用原三残差块、position-major flatten1024、Dense64/BN/logit。

新增参数：12→16含bias 208，16→16含bias272，16→32无bias512，合计992；B/C各86,017参数，约比A多1.17%。不增加第二个分类器、attention/router、全图迭代或可学习密钥常量。B/C参数/算量相同，A/B算量不同，报告不称等算力。

主路按相同init seed构造，新增支路随后构造，不影响主路初始化；B/C支路使用相同随机种子/顺序。必须在有界数值门禁检查原主路完整参数及24个BN初值相同、P=0时eval输出与A一致。额外索引/mask/opcode是只读固定buffer，BN为可变状态；strict reload全部可变状态。

## 5. 数据、配方与预算（全部待确认）

任务：SPECK64/128 r7，Δ=(0x80,0x80000000)，每decision一个pair；pair内同key、pair间独立128-bit合成key；平衡正负类，负类为独立随机明文真实加密。没有key/明文/真实状态作为模型输入。

固定三臂A原ResNet、B正确关系、C错接线，各仅1fit，从头随机初始化，各10epochs，无课程/旧模型/teacher/蒸馏。seed init26111741/sample26111742/shuffle26111743；sample seed只是既存数据身份，不生成密钥。支路同seed按构造顺序消耗RNG，C固定反转无新随机搜索。

面板：只复用旧r7 diffalign源，TRAIN9M／DEV1M／TEST262144；三个臂共享同一字节面板和epoch行序。现插件全池shuffle，不冒充历史balanced-batch回放。batch5000/eval512，FP32、TF32off、原Adam beta(.9,.999)/eps1e-8、wd0、clip1，每臂update-cosine .001→.0001。

每臂18,000updates／100,262,144 forward rows；总54,000updates／300,786,432 forward rows／270M TRAIN呈现／30次完整DEV选择，0新增cipher blocks／0null words。三臂NN调用包括每update一次、每epoch DEV分块1954次、每臂最终TEST512次，正式forward调用总114,156次；内部关系MLP不增加样本行计数，但实际计算额外记录。

按最低完整DEV BCE、平局最早。三个原模型严格回读best/全部BN、eval/freeze完成后才读TEST并各一次预测，保存paired_scores；不再另跑evaluate。旧TEST已观察，探索性而非独立盲确认；模型/关系不得因其结果改变。历史71.1319%只背景，不作为此次A精确复现门槛。

解释：主比较B-A和B-C的DEV BCE；同一次最终TEST报告ACC/BCE及已有配对聚合。B同时优于A和C才支持继续研究；不以微小单seed差值声称稳定/显著/通用，不根据结果追加fit。B失败也不证明所有结构表示无效。

运行上限建议：一次原生CLI三臂串行，总wall10,800s／CPU21,600s、RSS8GiB、CUDA20GiB、输出2GiB；合作式检查不是OS硬限。失败/STOPPED/UNKNOWN立即停止，科学重试0；不自动进入r8或新seed。

固定源：
- root G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01
- id innovation1-speck64-single-pair-r7-diffalign-20261201-01
- owner run.json 38948B SHA 9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08
- TRAIN153017420B SHA5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee
- DEV17017418B SHA3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533
- TEST6571720B SHA686fd195e533770f53daf307579f4df31a810d3cd27fa71581b8138123575252

来源binary仅在已获准正式运行时读；旧logits可原样归档但不得作为值读取，旧模型不得加载；缺源/身份不符停止，不重新生成。最终源/目标使用普通同anchor G:兄弟路径，旧任意SUBST别名限制仍披露，不称通用路径sandbox。

## 6. 工程范围与模块边界

沿用现工作树T，不创建新worktree、不reset/clean/stash、不覆盖无关dirty文件。逻辑发布父为dc6ad511cd9e8f9ca6738f37dafe45b7fbd522f1；实际HEAD7282d511d26b2d2abb92422c02e579bd533869d9和双方真实index均保留。新独立index精确发布仅在明确授权后。

- 新公开表示模块：纯编译、不可变关系/身份；不依赖训练/密码实现。
- 新模型小模块：复用WordResNet主路子模块和小支路；不得复制原网络或改旧类默认行为。
- arx_pairs配置/装配：有限新方法与三mode、SPECKr7任务；复用原loop/steps/Meter/RunStore/BestSelection。
- saved binder：有限r7源契约，复用_pinned/_array/decode_panel和既有只读路径检查；不复制reader或牵入r5/r6/r8源。
- 报告：saved-only新方法分支，显示三臂、协议、参数、计数、完整曲线与限制；不在训练loop写大段绘图统计。
- CLI仍使用已有plugin入口。不得新runner/watchdog/scheduler/registry或重型每batch hash/fsync。

验证：具名fake/static TDD、原方法回归、Ruff、严格mypy、干净源码fake CLI；实际三个公开JSON/来源元数据的只读bind核对。禁止裸fullpytest/科学测试、真实cipher/旧NPZ/PT/工程GPU/安装。

因新增数值路径，建议另外一次闭合CPU人工工程门禁（需明确批准）：A/B/C各1模型/1Adam/1update，人工binary输入每模型2TRAIN/2DEV/2TEST，共3updates/18 forward rows；额外A与B零投影各一次2行eval，计总≤5模型/3updates/22rows/11NN调用，0真实cipher/0私有熵；外部wall≤60s。不得失败后自动重试。全BN严格加载及固定关系buffer检查需用这些有界对象完成，构造前Torch技术初始化与数值门禁边界分开，不声称OS隔离或RSS证明。

## 7. 审查、交付与权限

流程：本设计builder只读审查→用户一次确认设计/权限→writing-plans→默认委派实现/TDD→独立审查与主助手fresh验收→已批准数值门禁→精确发布/同步→现场预检→一次原生CLI→saved-only取回与报告。不能把计划/代理或旧授权当新运行批准。

本会话用户已确认的整包权限：本地开发及上面唯一CPU人工门禁；本地精确commit/push≤4；SSH到既有Windows A6000/G:现场预检与fetch≤4；固定GPU0 UUID GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7（free≥24000MiB/util≤30%）上一次三臂运行；saved-only SCP与完整manifest/源码SHA/退出/计数验收。不安装、不改网络/认证、不杀无关进程、不做科学重试。

结果独立目录/workspace/result/，report.md/index.html/source.json含方法图及保存曲线，复用仅服务result的本地HTML服务、HTTP验字节；无浏览器视觉验收则明确说明。
