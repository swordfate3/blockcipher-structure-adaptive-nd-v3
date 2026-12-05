# ARX 公开接线适配器：固定槽位与同构独立网络

状态：**DESIGN_APPROVED / PLAN_REVIEW_NEXT / CHAM_TASK_BLOCKED / EXECUTION_NOT_AUTHORIZED**，2026-12-04。

批准记录：主控交付本文并询问“是否接受这份骨架和六 fit 上限的设计，并把 CHAM 精确任务补齐作为正式实验启动前的必要条件”，用户回复“是”。A 的固定槽位、mask、同构独立网络与六 fit 有界设计获认可；原文标“主控建议”的具体选择保留其提出者身份，不把认可设计等同于执行许可。下一步 writing-plans，计划交用户复核后才开始实现。CHAM 精确任务及现场启动合同仍需补齐；旧三专家周期及其门禁、发布、远端许可全部关闭。本次确认不授予数值门禁、真实采样/拟合、GPU、SSH、安装或 Git 提交发布权限。

## 1. 要回答的问题与终点

问题：相同的残差网络构造，换入各密码的公开字宽、轮运算对齐和局部依赖接线，能否在三个预定缩减轮任务上，相对同骨架的通用接线改善单 pair 差分分类？

- 方法共有，训练参数不共有：每个 cipher × 接线模式各一份模型、优化器、归一化参数及 DEV-selected checkpoint。
- 第一次研究不加 router、不混合任务、不迁移历史权重、不搜索轮数/差分/seed/lr。
- 原始密文位全部保留。接线只提供归纳偏置，不增加信息，不等于模拟轮函数或恢复实际隐藏状态。
- 不是创新2绝对 bit 预测，不是现实系统攻击，不作全轮安全或“ARX 通用破解”结论。
- 建议最终固定 **3 个任务 × 2 种接线 = 6 fit，单初始化，retry 0**。完成矩阵或首次基础设施/身份/预算失败即结束；没有自动放大、补 seed 或“直到学会”的分支。
- 一个弱模型优于另一个弱模型不构成实用成功。历史 SPECK 71.13% 仍单列作能力参照，不用内部对照胜利来掩盖绝对性能差距；新旧采样规模/骨架不同，不能作因果或公平排名。

## 2. 考虑过的方案

|方案|收益|代价/决定|
|---|---|---|
|A 固定最大 4 字 × 32 bit + mask + 公开接线表|同一骨架、固定张量，易做同骨架对照与逐槽审计|需要严格掩码；用户已选|
|B 可变节点的字图网络|天然容纳不同字数/宽度|同时改变骨架和集成方式，第一轮不采用|
|强制跨密码共用训练权重|减少模型份数|不是用户目标，混入任务干扰，排除|

本文把 A 具体化为**固定网格上的七槽 gather 残差网络**，不是可变规模 GNN，也不是把不同密文强切成旧两字接口。

## 3. 任务与文献冻结情况

### 3.1 SPECK64/128（建议冻结）

- 2 个 32-bit 状态字 `(L,R)`，128-bit key；r7，从 round index 0 开始，正好执行 7 轮。
- 明文 XOR 差分状态字 `(0x00000080, 0x80000000)`，与当前历史锚点一致。
- 公开公式：`L'=(ROR8(L)+R) xor k`，`R'=ROL3(R) xor L'`，加法模 2^32。
- 官方 Implementation Guide 1.1；已有 `ciphers/speck64.py` 保持原 API/拒绝范围不变。

### 3.2 LEA-128/128（主控建议 r10，不是 r11 前沿复现）

- 128-bit block、128-bit key，四个 32-bit 状态字，全轮 24；不包含 LEA-192/256。
- 建议固定 r10。Bellini 等的 Table 8 在此轮报告约 59.5%–60.1% 的 DEV 结果，较 r11 约 51.1% 更适合第一次接线对照。这个选择来自文献，尚未在本项目试跑，不允许见结果后改轮数。
- Table 6(b) 外部 MSB0 差分整数：`0x80000000800000008004000080`；128 位左补零：`00000080 00000080 00000080 04000080`，HW=5。
- 作者 AutoND 将外部每个 32-bit 字 byteswap 后用于算术。因此本项目算法状态字差分固定为：**`(0x80000000,0x80000000,0x80000000,0x80000004)`**。不能把外部串直接作为四个大端算术字。
- 公开轮函数（省略模 2^32 标记）：
  - `Y0=ROL9((X0 xor RK0)+(X1 xor RK1))`
  - `Y1=ROR5((X1 xor RK2)+(X2 xor RK3))`
  - `Y2=ROR3((X2 xor RK4)+(X3 xor RK5))`
  - `Y3=X0`。
- Table 6 的 r11 ACC 0.5104/0.5109 是不同训练流程的作者结果，不是本设计保证。作者 `main.py` 负类直接替换随机密文，而本项目负类仍加密随机明文 pair；均匀明文经置换得到均匀密文有分布依据，但实际采样路径不同，不能称逐字节复现作者协议。

### 3.3 CHAM64/128（任务阻塞，不能创建可运行正式配方）

- 四个 **16-bit** 状态字，128-bit key，暂建议原始 CHAM-64/128（80 全轮）版本。修订版 88 轮不能与原版全轮 KAT 混称；缩减前缀即使相同也必须记版本。
- 单轮 index `i=0..r-1`：`Y0=X1,Y1=X2,Y2=X3`，
  `Y3=ROL_beta((X0 xor i)+(ROL_alpha(X1) xor RK[i mod 16]))`（模 2^16）。
  偶数 i：`alpha=1,beta=8`；奇数 i：`alpha=8,beta=1`。
- **缩减 r 与明文差分四字值均尚未冻结。** Baek/Kim 2020 学位论文存在，但已访问摘要/索引没有足够表格信息；不由摘要猜具体轮数，也不以全轮攻击、相关 key、多 pair 或固定 key 结果代替。
- 保留三密码目标，不擅自变成 SPECK/LEA 两项。先补原文的轮数、差分、round 起点、pair/key/负类定义，写入本文并请用户确认，才能解除整个正式矩阵的启动阻塞。
- 到此即停止无界检索。可由用户提供论文/表格；若改为没有已知基线的 CHAM 探索任务，须另作明确设计决定，而非伪称文献复现。

## 4. 密文、公开表示与 mask 契约

一条样本只有一个 `(C0,C1)` pair，不是四 pair 聚合。自然输入为 `[N,2,s,w]`，分别 `(s,w)=(2,32),(4,32),(4,16)`。第二轴 2 是两块密文。

- 固定存储 `bits[N,2,4,32]`，FP32 的 0/1；`valid[4,32]` 为 bool，定义 `j<s and b<w`。
- bit 索引 MSB0：有效 `b=0..w-1` 对应算术 bit `w-1-b`。CHAM 的有效 bit 在 0..15，不放到 32-bit 字的“高半字算术”中。
- 有效原始 pair 位：SPECK/CHAM 各 128，LEA 256。缺字/缺 bit 只是填充，采样和加密从未以填充字宽运行。
- 模型先用 `where(valid,bits,0)` 清除无效槽，再构成每节点三特征 `[C0,C1,C0 xor C1]`，形状 `[N,4,32,3]`。有效区必须有限且为 bit；padding 即使被污染也不能影响有效结果。
- 公开结构对象只含版本、`s,w,r`、接线模式、七槽索引及边有效 mask。模型不接收 cipher 标签字符串、真实 key、round key、明文、标签、实际 carry、实际中间状态或运行产物。
- 输入差分只用于私有采样，不作为每行附加输入。真实标签只交给损失/评价层。

### 4.1 七槽表：精确到索引的局部公开接线

固定节点 `v(j,b)=32*j+b`，共 128；sentinel=128 指向每次 gather 显式附加的全零节点。无效中心七槽全为 sentinel。槽顺序固定：

`[self, own_less, own_more, A, A_less, B, B_less]`。

`own_less=(j,b+1)`、`own_more=(j,b-1)`；越出真实字宽就是 sentinel，不环绕。A/B 的旋转才按真实 w 环绕。局部加法低位提示只含立即下一低位，不宣称覆盖完整 carry 链。

结构接线 `wired` 对每个有效中心 `(j,b)` 定义如下；所有 `t+1` 检查发生在旋转前的加法坐标，溢出真实 w 时置 sentinel：

|密码/目标字 j|A|B|A_less/B_less|
|---|---|---|---|
|SPECK j=0|`(0,(b-8) mod 32)`|`(1,b)`|分别 `((b+1-8) mod 32)` 与 `b+1`，仅 b+1<32|
|SPECK j=1|`(0,b)`|`(1,(b+3) mod 32)`|均 sentinel（XOR/旋转路径）|
|LEA j=0,1,2|先令 `t=(b+d_j) mod 32`，`d=(9,-5,-3)`；A=`(j,t)`|`(j+1,t)`|同源字 `t+1`，仅 t+1<32|
|LEA j=3|`(0,b)`|sentinel|均 sentinel（copy）|
|CHAM j=0,1,2|`(j+1,b)`|sentinel|均 sentinel（copy）|
|CHAM j=3|`t=(b+beta) mod 16`；A=`(0,t)`|`(1,(t+alpha) mod 16)`|A=`(0,t+1)`，B=`(1,(t+1+alpha) mod 16)`，仅 t+1<16|

**这些表是公开运算位置提示，不是完整轮函数依赖图。** 例如 SPECK 的 R' 方程用的是更新后的 L'，表中把这个字位置和 L 输入位置别名到同一固定 word slot。网络隐层值没有“真实第 i 轮状态”的解释；LEA 的 key-XOR 和 SPECK 的 key-XOR 未被神奇消去；CHAM round constant 和真实 round key 不作为额外数值输入。该粗粒度局部接线是否适合密文统计学习正是待检验假设，不能宣称数学推导保证有效。

CHAM 六个 mixing 层使用 phase `i_l=(r-1-l) mod 2`（l=0..5）生成 alpha/beta；这是公开相位模板序列，**不是逆解密六轮**。SPECK/LEA 六层重复同一模板。

### 4.2 同骨架对照 `generic`

使用完全相同的原始输入、三特征、mask、层数/宽度/参数、优化与预算，只替换七槽表。每个有效 `(j,b)`：A=`((j+1) mod s,b)`、B=`(j,b)`；相应 less 在 b+1<w 时有效。self/own_less/own_more 与 wired 相同。

这个对照保留字边界与普通字间混合，不使用 cipher 旋转或 copy/加法模板。准确名称是“同骨架通用接线对照”，不是绝对无结构网络。wired 的边可用性、重复输入与对齐也会改变，结果只能归因于这套接线包，不能独立证明旋转、carry 提示或某一条边的因果贡献。

## 5. 共用网络骨架（主控建议）

- token 维度 32；同一 fit 内所有有效字/bit 共用每层权重，不在密码间共用训练参数。
- Stem：每节点 Linear(3,32,bias=True) → LayerNorm(32,eps=1e-5,affine=True) → ReLU → 中心 mask。
- 3 个残差 block，每个两层：按当前公开表 gather `[N,128,7,32]`，按“槽优先、隐藏通道次优先”拼成 224 维 → Linear(224,32,bias=True) → token 内 LayerNorm；第一层后 ReLU，第二层与 block 输入相加后 ReLU。每次 Linear/Norm/激活及残差合并后都将无效中心清零。
- 每个 gather 都从已清零的 hidden field 加 sentinel 产生；无效源不进有效消息。无效中心的偏置/LN 仿射不能传到下一层。
- **不使用 BN**，避免 padding/不同有效 bit 数污染 batch 统计，也不增加自定义 masked-BN 框架。LayerNorm 仅在单个有效节点的 32 hidden channels 内；各 fit 的仿射参数独立。
- Readout：按 `word,bit,hidden` 次序 flatten 已清零的 `[4,32,32]` → Linear(4096,64) → ReLU → Linear(64,1)，输出 raw logit `[N,1]`。不作 sigmoid 后再喂 BCE。
- 保留位置敏感读出，避免全局平均丢掉预定差分的位位置。flatten 只发生在经过六层明确接线之后，不用 reshape 本身冒充结构适配。
- 各 cipher/mode 分别构造一次模型和优化器；禁止每 epoch 重建、跨任务 BN/优化器/权重共享及历史 checkpoint 注入。

静态估计（尚无模型构造/前向实测）：

- Stem 192，6 mixing 层各 7,264，head 262,273：**总 306,049 trainable parameters/fit**。固定表/mask 是不可训练 buffer，进入 checkpoint 身份和精确校验。
- dense 128 节点实现约 **5,779,520 MAC/pair**，不含 gather、LN、ReLU、反向和序列化。为同骨架比较首版不对不同有效节点数量做稀疏裁剪。
- batch 2,048：单 hidden field 32 MiB；单七槽 gather 224 MiB。不是实测峰值，反向可能同时保留多层中间量；工程门禁须在正式许可前检查设计可行性。不能由参数相等声称有效容量相等：64-bit block 的 head 有更多永不接收有效输入的权重。
- 初始化：Linear Glorot uniform，bias=0，LN weight=1/bias=0；每个 fit 重置同一公开 init seed 26120411，以配对共同初始化，不把多个任务当多个随机种子。

## 6. 私有数据、训练、选模和 TEST（已认可设计，未授权执行）

### 6.1 数据

三任务都生成新 TRAIN/DEV，不借用旧产物/密钥/TEST。每任务：TRAIN 1,048,576；DEV 131,072；晚生成 TEST 262,144。每 split 精确平衡标签，逐 pair 独立私有随机 128-bit key，对内 C0/C1 同 key。

- y=1：P1=P0 xor 固定差分；y=0：P1 独立均匀采样。**两类均真实加密两块明文**；不按输出差分是否命中定义标签。
- 私有熵不由公开 seed 派生；密钥和明文在加密后丢弃，不进入诊断/报告/模型。
- 公共 sample/order seed=26120421，shuffle seed=26120431；只控制非秘密采样/顺序。每任务两模式严格共用相同新 ciphertext/label panel、每 epoch 行序和批边界，保存输入/panel/ordered-row digest。
- 以规范算术 word order 的 MSB0 保存每块 8/16 bytes，而不是继承 AutoND 外部 byteswap 序列；来源/转换必须记录。只保存 ciphertext/label 与必要身份，不保存 key。
- 加密 chunk 上限 65,536 blocks（32,768 pairs）。不存在 N%4 的四槽装填要求；训练 batch=2,048，DEV/TEST batch=4,096，均整除。

### 6.2 训练

固定顺序：SPECK generic→wired；LEA generic→wired；CHAM generic→wired，串行一个活动 fit。每 fit 恰好 10 epoch、每 epoch 512 updates，总 5,120 updates；不 early-stop，DEV 不触发扩预算。

FP32 mean BCEWithLogits；Adam betas(.9,.999),eps=1e-8,wd=0,amsgrad=False；clip global norm=1；accumulation=1；不 AMP/TF32/cudnn benchmark。LR 按该 fit 的 u=0..5119：

`0.001 * [0.1 + 0.45*(1+cos(pi*u/5119))]`。

每 epoch 完整 DEV，按该 fit 的 mean BCE 严格 `<` 选 best，平局保最早。在线 TRAIN loss 与 selected model 的 DEV/TEST 指标分开，不称训练过程均值为选中模型泛化表现。保存成功后才提交 best 选择。

### 6.3 生命周期与最终评分

- 六个模型/优化器实例保持身份；完成 fit 后从保存 best 的注册路径读字节、核大小/SHA/recipe/source，再 strict 完整加载进**原实例**；不恢复 optimizer、不随机 fallback、不 strict=False。
- 完整 state 含归一化参数及固定 graph/mask buffers；固定 buffers 对构造期批准值精确比较；冻结参数、eval 模式并保存 state digest。
- 六项 best 均保存、原位重载并冻结之后，owner 再次读取已提交 RUNNING 身份/selection/source，才创建 TEST 私有熵能力。任一 fit 失败不先评分其他任务 TEST 来“挽救”。
- 每任务两模式评分同一个新 TEST。只在原生 owner 内计算指标与配对聚合，保存预测列及聚合；接收验收只读 JSON/日志/字节身份，不 load binary、再生标签、前向或 evaluate。
- 固定阈值 logit>=0 判正；保存 ACC、BCE、TPR/TNR，准确率 Wilson 95% 区间。保存每行正确性配对的四格表以及 `BCE_generic-BCE_wired` 的 n/sum/sumsq，报告条件于两份已训练模型的配对均值/SE；不把这些区间当 seed 稳定性证据，不为 unbounded BCE 套用 0.5/sqrt(n) 上界。
- 无自动确认 fit。单初始化结果始终是探索，不因 fresh TEST 就改称独立方法确认。

## 7. 有界预算与报告结论

已认可的设计上限（仍未授权执行；CHAM 参数未齐则不能启动任何正式矩阵）：

|计量|每 fit / 每 task|全周期最多|
|---|---:|---:|
|fit / retry / 启动 dispatch|2 fit/task|6 / 0 / 1|
|optimizer updates|5,120/fit|30,720|
|TRAIN forward rows|10,485,760/fit|62,914,560|
|DEV forward rows|1,310,720/fit|7,864,320|
|TEST forward rows|262,144/fit|1,572,864|
|全部 forward rows|12,058,624/fit|72,351,744|
|独立 pair|1,441,792/task|4,325,376|
|真实 block 加密|2,883,584/task|8,650,752|
|DEV 选模机会|10/fit|60|
|活动 fit 协作 wall|3,600s/fit|不增加全局上限|
|原生周期 wall / CPU（含采样/保存/报告）|—|28,800s / 57,600s|
|GPU allocator / RSS|—|20 GiB / 8 GiB|
|产物与暂存合计|—|2 GiB|

不同 cipher 的轮操作次数另外原样记录；只计 block 数不等于加密计算量相同。时间上限是检查点协作停止，不是 OS 硬截止。Git/连接/传输不占原生训练 wall，但应另报告端到端时间；现场 GPU/设备/路径及取消方法尚未授权和冻结。

reserve-before/complete-after，失败 attempt 不退款；保留 partial 曲线和实际尝试/完成量。UNKNOWN 不补零。身份/产物哈希失败、超预算、用户取消均停止新工作，不覆盖/重跑原目录。未用预算关闭不可转作其他实验。

主结果是三个独立任务的配对 `TEST BCE_generic - TEST BCE_wired` 和 ACC 差值，不用宏均值掩盖任何任务失败。主控建议的**工程晋级口径**：wired 三任务均 ACC>=55%，三任务 BCE 均优于 generic 且至少两项 ACC 提升>=0.5pp，才称“值得后续独立确认”；这不是统计显著性阈值或文献定律，必须获用户认可才能冻结。未满足即本版本不晋级，不自动补实验。若 generic 本身很弱，即便达到相对门槛仍须如实报告绝对性能与历史强模型差距。

- 正向：只支持已测三个固定任务、当前训练规模下这套公开接线包有用，不证明新密码泛化或完整结构理解。
- 无改善/双双接近随机：本有限条件未支持该方案，不证明结构方法无效或密码无特征。
- STOPPED/FAILED/UNKNOWN：执行不完整，不能作为科学阴性。

## 8. 最小实现边界（计划复核与实现交接前不动代码）

实际现有入口是 `python -m cipher_lab check/run --plugin cipher_lab_plugins.innovation1.cli`；旧 skill 的 `cipher-experiments train` 不用于本实现。本文不添加不存在的 dev-only/no-test flags。正式新 config 名称建议 `configs/innovation1-arx-public-adapter.json`，未实现前不能当可运行命令交付。

|归属|负责|不负责/允许依赖|
|---|---|---|
|`src/cipher_lab/ciphers/lea.py,cham.py`，SPECK 的新增有界 word-row seam|公开纯算法、key schedule、真实字宽、per-row key 加密|不读配置/模型/标签/运行结果；可用 NumPy，保留旧 SPECK API|
|新 `representations/arx.py`|typed 固定布局、MSB0、掩码、七槽表和图身份|只接受公开参数/密文；不导入 cipher/training/CLI|
|新 `models/arx.py`|公共骨架、参数、forward、固定图 buffers|依赖公开表示；不读配置文件、标签或真实秘密|
|新 `innovation1/arx/` 的小型 config/data/runtime/owner/report 职责|冻结参数校验、采样及 panel、更新/strict load、生命周期/预算、只读报告分别归属|不复制旧执行器全集、不造 registry/workflow/远程 runner|
|现有 CLI/config/source 与 artifacts/checkpoint seams|显式识别新方法、源码闭包、原生保存|不放宽旧配方白名单、旧形状、旧 checkpoint/evaluate 行为|

新 pure cipher word-row 输入为连续 native unsigned 数组 `state[N,s]`、`keys[N,k]`，N<=65,536，每行一组独立 key，返回同 shape/dtype；SPECK/LEA uint32，CHAM uint16，所有 range/shape/rounds 显式校验。data 层负责两块输入的同-key 行配对。确切函数命名及内部向量化留给 builder；不靠旧 scalar API 静默共享所有行的 key。

可复用 mean BCE 更新、完整 DEV 遍历、LR/owner hooks、严格 weights-only 解码和 RunStore 字节/身份门禁；不强塞旧 `PairBatch[N,1,2,8]`、public13、四 pair 装填、三任务混训 Pools、router owner 或只认识旧模型的 evaluate。新模型本周期通过自身原生 owner 评价，不声称通用 `evaluate` 已支持它。

项目原生产物继续采用 cipher-lab 的 data/models/result 分区，由一个 run owner 写；最终取回镜像和 `/workspace/result/<run-id>/` 只呈现保存的 report.md/index.html/source.json，含接线图、实际训练曲线、三任务逐项对照、成本与限制。报告不得触发训练/加密/指标重算。无需新工作树、永久源码副本、证明目录或 renderer 框架；不修改历史结果和三个已有未提交文档改动。

## 9. 设计后的验证门槛与许可边界

计划阶段只制定 TDD/验收任务，不代表执行数值计算授权：

1. 先用 inert fixtures/mocks 验证 shape、错误拒绝、padding 污染隔离、接线/MSB0/旋转/less 边界、逐 pair 不混合、旧行为兼容、预算/迟 TEST/strict load 拒绝链及 CLI check 零科学执行。
2. 正式数值门禁必须另列一次性小预算：涵盖已授权的模型构造/人工 forward/update/梯度、mask/LN invariance、真实 cipher KAT 与 scalar/batch/逐轮对照；批准前实际 cipher、私有熵、NN 前向/更新均为 0。不得继承旧门禁的 4 updates/78 rows。
3. LEA 可用 Crypto++ 8.9.0 `TestVectors/lea.txt` 的 LEA-128 ECB vector；CHAM 可用同版 `TestVectors/cham.txt` 第一条原始80轮向量。必须分别记 byte/word 转换、版本、原始 URL/源码 SHA 与 provenance，未来实际执行才可声称 KAT 通过。
4. Crypto++ `lea.cpp/cham.cpp` 声明单文件 public domain，分发包 compilation 为 Boost 1.0；如借用需保留适用归属。AutoND 已作为只读字序/协议参考，其许可证未冻结，不直接复制代码。规范公开不意味着任意实现源码可无许可证搬运。
5. 验收用 scoped Ruff/strict mypy/具名 guarded pytest 和一次干净源码 fake CLI 小闭环；不裸跑可能触发旧 science/subprocess 的 full pytest。主控独立检查 diff/职责/实际输出，再做独立代码审查。
6. 设计批准后先 writing-plans，一份计划兼进度与 Ruling 账本，编码默认委派；不自动创建其他永久代理 brief/report。Git 发布、远端设备/路径/GPU 入场与取消、实际采样/训练和结果取回须另获明确许可。

## 10. 来源与尚未核实项

截至 2026-12-04，核对范围是文本/源码/公开检索；没有导入或执行外部代码、cipher、KAT、RNG、NN、GPU 或 SSH。

- SPECK 官方 guide：https://nsacyber.github.io/simon-speck/implementations/ImplementationGuide1.1.pdf 。
- Bellini et al., ToSC 2023(3):184–212，DOI https://doi.org/10.46586/tosc.v2023.i3.184-212 ，Table 6/8；本地原 PDF `papers/innovation_one/pdf/2023_cipher_agnostic_neural_training_pipeline.pdf`。r10 的数字是文献 DEV，不冒充 fresh TEST。
- AutoND 固定 commit `8d66e0a43a9e6fbbb3624d68296c1b77aa2da779`：`main.py` 的整数→MSB0 和负类路径，`ciphers/lea.py` 的 byteswap/轮公式。https://github.com/Crypto-TII/AutoND/tree/8d66e0a43a9e6fbbb3624d68296c1b77aa2da779 。只做了差分串补零/拆字/字节反序/HW 的普通整数核对，未执行其 import-time KAT。
- LEA 设计论文 DOI https://doi.org/10.1007/978-3-319-05149-9_1 ，Crypto++ https://github.com/weidai11/cryptopp/tree/CRYPTOPP_8_9_0 的 `lea.cpp/cham.cpp/TestVectors/lea.txt/TestVectors/cham.txt/License.txt`；已读相应头部/向量，不称独立算法实测。
- CHAM 存在性线索：Baek/Kim 2020，https://koasas.kaist.ac.kr/handle/10203/285179 与 https://library.kaist.ac.kr/search/detail/view.do?bibCtrlNo=926980&flag=dissertation 。精确任务原文仍未取得；索引页、摘要和不可读 figure 页不能作为轮数/差分证据。
- COMET round-2 CHAM 规范 https://csrc.nist.gov/CSRC/media/Projects/lightweight-cryptography/documents/round-2/spec-doc-rnd2/comet-spec-round2.pdf 曾有可读资料，本次重取503，不声称此次重取成功；不以其认证加密整体结果代替单 cipher ND 基线。

**批准范围与剩余阻塞**：用户已认可本文骨架和有界设计，尚无实施结果或科学执行许可。CHAM 的固定任务证据及现场设备/路径/取消合同仍需单独冻结；builder 不得自行挑 CHAM r/差分或扩大预算填空。本文的晋级口径只决定未来结果如何解释，不授权自动确认或扩大实验。
