# AES‑128 接入既有接线残差 LSTM（本地实现已确认）

## 用户要求与范围

用户明确要求“接之前使用的 lstm，不要使用 mlp”。AES 首批 `f2b29baea374e3763f00619b6c5fbcf610958207` 实际使用 ByteGraph MLP，成绩保留，但不得作为 LSTM 的预测边界。用户随后回复“是”，确认按本设计实现并做本地验收。本地验收完成后，用户明确要求“那启动远程训练”，授权按现有LSTM配方发布固定版本、SSH启动GPU1单次训练及收件；不恢复旧MLP批次，不覆盖旧结果。

## 唯一选定的主干

复用成功 PRESENT R3 residual 的结构及构造器事实：`present_r3_residual_stability.runtime.make_engine` → `routed_lstm.model.build('present','routed',seed,residual=True)` → `_StructuredLSTM`。

- 三个独立的 LSTM 块，每块两层、hidden=300、单向、dropout=0、FP32；第一块 input_size=4，后两块 input_size=300。
- 轮间传递完整的顶层输出序列，而非真实状态、bit 概率或跨块 cell state。
- 最终读出保留 `Linear(hidden_top + final_inputs[:, -1, :])`，残差系数固定1。不添加 transfer 版本的中间残差。
- 128位明文按现有 NIST 字节序及 MSB0 位序，重排为32个4-bit nibble tokens。这样保留第一块 input_size=4 和300=4×75的通道布局；只将token数16改为32、输出head64改为128。
- 三块结构固定，用于分别预测R1–R4；这属于复用旧三块预测器，不声称一个神经块对应一个真实AES轮。各槽从头初始化，不加载PRESENT权重。
- 无 embedding、attention、ByteGraph 或新增非线性 MLP 主干。最终线性读出沿用旧 LSTM 的必要输出层，不是改用MLP。

用户已排除MLP替代。另一种随标签轮数增加LSTM块数的方案会改变旧三块结构，暂不采用；本次优先忠实复用已核定主干，而非另开网络候选比较。预计参数4,017,728（按LSTM和head公式计算，尚未通过实例实测）。

## AES公开结构桥（必要适配，不复用PRESENT的P层）

在模型自己的无秘密表示模块中定义两个相同、无可训练参数的公开桥：

1. `[N,32,300]` → `[N,128,75]`，每个4-bit token的300通道拆为4组×75特征。
2. 使用标准ShiftRows的固定字节置换。
3. 将公开MixColumns展开为每列32×32的二进制依赖表。对每个输出位置，按依赖表收集输入位置的75维hidden特征，求和并除以该行依赖数（5或7），再恢复原形状。

这是**按AES公开依赖路由学习到的hidden特征**，不是对hidden执行真实AES，不将浮点求和说成GF(2)异或，也不把hidden说成真实中间状态。MixColumns二进制矩阵在GF(2)可逆，因此同一0/1矩阵的实数行列式为非零奇整数；逐行非零归一化和ShiftRows不改变精确实数意义下的秩。满秩不保证数值条件良好、梯度稳定或学得成功，需工程测试。

不只按四字节整体平均：那会丢失位级依赖并可能降秩。模型不得读取key、轮钥、标签生成器或真实内部状态。AddRoundKey和非线性效应仅由TRAIN监督学习，不向模型注入秘密常量。

## 模块职责与保持不变的行为

- 新LSTM模型模块负责参数、前向和无秘密桥；依赖PyTorch及旧LSTM构造器，不依赖训练、CLI或密码实现。旧模型文件和旧结果不改。
- 公开几何模块负责ShiftRows/MixColumns位依赖表、方向、规范顺序和摘要；不读取运行配置或生成科学标签。
- runtime只负责独立初始化及新checkpoint身份；明确拒绝ByteGraph和PRESENT检查点，不改变通用fit引擎。
- 数据与AES算法保持当前128位绝对输出语义、私档标签侧边界和late TEST时序。报告明确写LSTM，继续分开位命中与整块命中。
- 在新隔离工作树／新实验身份接入，不覆盖已发布MLP批、不修改主索引和无关工作。

## 验收与权限

本设计已确认，按实施计划委派编码。TDD验证32-token布局、位依赖方向、5/7依赖数、桥满秩／无参数、旧LSTM构造和残差等价、模型中确有6层LSTM且无ByteGraph/GELU主干、checkpoint严格身份、人工两步更新及回读；再跑Ruff、strict mypy、限定pytest、干净副本CLI和独立审查。工程fixture不生成新的正式科学成绩。

## 本次远程运行合同（用户要求启动现有配置）

- 运行ID `innovation2-aes128-routed-lstm-20261209`，两把固定合成钥×R1–R4，共8次拟合；每槽TRAIN131,072／DEV8,192／TEST65,536，固定e20、batch256、init73、order20261201，FP32 RMSprop沿用已验收配方。
- 总计81,920更新、20,971,520 TRAIN前向＋65,536 DEV＋524,288 TEST＝21,561,344行，标签块1,638,400，另1块公开KAT；零null、零DEV选模、零正式重试。
- A6000物理GPU1单次运行，总协作上限10,800秒；不将协作截止写成硬进程限额。准入要求空闲≥24,000MiB、利用率≤30%，不自动换卡或安装。
- 复用原AES批在训练机标签侧留存的同一32-byte私档，不新造钥、不复制或收件。批次摘要 `7bd9f2b4723d206e55b8160aac4602c1c432eeedaccc970fdef4f6950b0f5de2`。同钥同数据用于比较架构；首批TEST已见，因此属于探索性对照，不冒称全新确认面板。
- 本地仅定范围commit/push固定release ref，远端只exact Git fetch/checkout及现有CLI。唯一远程负责人执行一次原生调用、观察终态及SFTP收件；分别保留native／SSH退出，未知状态只查同run，不重发启动。
- 无信号／失败／超预算只报告实际保存结果，不追加seed／epoch／候选／钥／拟合。允许正常失败的saved-only部分报告，不绕过坏checkpoint校验。收件不运行evaluate、标签生成或模型前向。
- 后续状态配对仍以独立候选池的完整128位命中数为前提，本次不授权该阶段；不以位准确率替代整块命中。
