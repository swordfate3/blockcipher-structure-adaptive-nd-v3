# 五算法完整状态预测补齐与可接续归档设计

## 用户确认与范围

用户已确认“复用旧结果，补28 fits，GPU1最多48小时，开发/Git发布/SSH/收件”，随后明确要求保存同钥及权重以直接推进区分。PRESENT和AES不在本批；本批不训练区分器，不运行任意r+d续算，不安装依赖。旧三算法SIMON64/128、SKINNY64/64、SPECK64/128补R1/R2两钥共12fits；新增SIMECK64/128、原版CHAM64/128补R1–R4两钥共16fits。旧R3/R4引用保存公共聚合，不重新评价旧模型。R4仍有信号只报告范围未封闭，不增加R5或seed。

比较过40fit全重跑与28fit补缺两方案，用户批准后者。工程在f827ec325cab18b9d4efae6efc3fab4b92a8fd4c隔离树执行，主索引/无关工作不改。只研究公开缩减轮数、本机合成数据，不作全轮/现实系统破解结论。

## 方法与职责

- 密码层：新`cipher_lab.ciphers.prefix64`提供有界完整前缀，复用五密码现有运算；不依赖模型、训练、采样或归档。`encrypt(cipher,points:uint64[N],key:bytes,rounds:int)->uint64[N]`，N=1..65536，生产准入R1..4；公开KAT可调用算法完整轮数。输入不可变、fresh contiguous输出、MSB0外部64位高字在前；SIMON/SIMECK/SPECK key打印大端转least-word-first；SKINNY原8bytes；CHAM原80轮、key为8个大端uint16调度字。
- 公开模型：新`routed64_completion`包保留旧`routed64_frontier.model`双层hidden300 LSTM、dropout0、FP32、末token残差规则。旧三算法R2/R3/R4直接返回旧build对象，不包裹不重新构造，保留tensor结构、初值和前向；支持R3/R4构造只供回归/后续加载，本批不新增其拟合。不改旧model/geometry/build白名单。R1为单个旧_lstm(input lanes)+原Linear300→64，直接head(hidden[-1])，因输入token仅2/4维，不伪造300维残差，不补零、不增embedding或投影。这是明确的单块退化，不称与R2等深。
- SIMECK新增32tokens×2字布局，hidden150+150，公开(ROL5(X)&X) XOR ROL1(X)依赖；桥结构同SIMON的product加仿射混合（乘积系数4），但旋转5/0/1，复制高半到低半。不是注入真状态或真实key。
- CHAM新增16tokens×4个16bit字同位布局，token[j,lane]=input[16*lane+j]，hidden4×75；不能把连续nibble当四字。桥读x0、ROLalpha(x1)，learned sigmoid generate/propagate与16位exclusive prefix carry(1,2,4,8)，tail仿射混合x0/rotatedx1/carry后ROLbeta，再拼x1/x2/x3/tail。桥j采用下一密码轮zero-based index=j+1（R1→R2使用index1），奇偶alpha/beta=(1,8)/(8,1)。桥是实数特征候选不是精确ARX或一块对应真实一轮的证明；不加attention/MLP替代主干/真实轮key。
- 数据层：固定旧SHAKE明文domain/seed/序列，TRAIN524288/TEST65536唯一互斥，共享各slot，旧三算法与旧记录publicplaintextSHA一致。实际key仅标签闭包；TRAIN/test每slot每split只一次；native标签oracle最多65536块一批，异常链脱敏。
- 训练层复用fit_final、严格checkpoint、现有Routed64逐slot TRAIN→durablee100→CPUrestore→activate→lateTEST→原子提交，不复制优化器或执行器，不做DEV选模。新增窄recipe参数只在必要处保持默认兼容。为了不扩大批准更新/前向，本批不新增完整TRAIN前向评价，报告onlineTRAIN与TEST明确分开。
- 评分/报告：输入显式保存计数；新score不得输出labelSHA、TRAIN正例/majority/frequency数组、原始状态/钥/私档路径。保存模型64个位置正确计数，整体bits/blocks/BCE、constant整体及分组、bce_gain。wholeblock与逐位分开。用模型与constant28×2=56项族的明文行单位Hoeffding同时95%区间；64位置计数描述性，不挑最好位。单位置不另作显著性声明。
- CLI/产物：stdlibcheck不加载numpy/torch，source绑定实际导入闭包含父包/共享engine/新旧models；成功要28slot严格e100及精确count，不靠status字符串。优先复用现有Routed64 owner/trainer窄callback，不造registry/workflow/watchdog。

geometry纯stdlib参数公式：first+(rounds−1)×(1444800+bridge)+19264，first为2lane1087200／4lane1089600；bridge为SIMON/SIMECK67650、SKINNY630900、SPECK203100、CHAM39600。R1分别1106464／1108864参数。geometry不得导入model/Torch/NumPy/config。

## 可接续保留（新增硬验收）

旧三算法80byte私档原地复用，SHA9457dbe37887472862a236a8000c8b8dc1d7136e7ad39b4cdcf7523e2a1ad6e6，禁止重新造旧三算法钥。SIMECK/CHAM独立64byte新档，layout=simeck-K01,K02,cham-K01,K02各16B，exclusivexb创建、POSIX700/600／Windowsowner+SYSTEM ACL、拒symlink/reparse/硬链接/错size/digest/重复pair，失败保留不覆写。新档跨进程read验证后才正式CLI，无重建fallback。

新档位于本任务远端root/labels/keys.bin，旧档不复制。两个私档均在训练结束后保留至后续区分研究显式结束，不自动删除、不取回、不入Git。公开只记录批次SHA、逐key SHA/ID，不记录rawkey或路径。用环境显式传档路径和digest，路径只留私有操作脚本。

每份model-onlye100 .pt都保留，不只留最高分；严格归档identity必须绑定METHOD/slot/cipher变体/round/encoding/wiringSHA/keyID及逐keySHA；RunStore再绑定weightSHA与exactsource。提供无训练的`load_predictor(raw,device,*,slot,key_sha256)`（或等价小明确API），能按可信公开metadata重建相同模型并严格加载；拒错key/round/cipher/source几何/固定buffer，拒前不改参数值及version。CPU构造恢复后可activate，不在收件时做前向。

“可直接推进区分”表示原钥可重开、权重与状态出口可无训练加载、公开明文排除集身份保留，不能声称本批已运行r+d。后续从r继续同一key schedule/轮常量，不能把预测S_r从第0轮重新加密。原ND后缀d：SIMON13、SKINNY8、SIMECK16、SPECK8（7另列）、CHAM25，只做report规划表，非当前classifier授权。

## 固定预算与判据

每槽e100/batch250/tail38/init73/order20261201、FP32 RMSprop lr.001/alpha.9/eps1e-7/momentum0/wd0/clipNone，沿旧configure；TRAIN524288/TEST65536。每槽209800updates；28槽总5874400updates、1468006400TRAIN呈现、1835008TEST前向，总1469841408forwardrows；科学标签16515072blocks。

公开gate每算法34块：通过新prefix路径完整公开KAT1块＋另一封装路径完整KAT1块＋4个公开parity点×R1..4×两路径32块；五算法共170，real_blocks总16515242。prefix用公开encrypt_many/CHAM encrypt_word_rows，对照用各模块_crypt_batch(0,rounds)，不可同一packed路径自比较。CHAM两封装共用_crypt_word_rows，仅称共享轮核心双封装一致性＋公开完整轮KAT，不称独立轮函数实现或170独立已知答案。公开KAT real_blocks=170与科学面板0分开记录。gate预reserve后完成，科学oracle按实际chunkreserve，错误不退款。null0、DEV选择0、formalretry0。

GPU1 UUID GPU-f80e8056-5b1a-a0c7-9b34-fb86b20206d5，显存空闲>=24000MiB/util<=30%/快照<=5s，CUDA_VISIBLE仅该卡，现有Python313。单次native总合作wall48h/cpu48h，RSS8GiB，输出2GiB，每档64MiB；不kill其他进程/MCP，不安装/换卡/自动重试。旧R3六fit约9.8h，28槽48h是上限非完成保证，截止保存partial/UNKNOWN按实际报告。

NEAR_RANDOM沿旧：两钥model CI都入49–51%、bce_gain均<=.005。PREDICTABLE沿旧：两钥CIlo>51%、gain>0。单独预定r_usable：两钥TEST完整块point命中率均>=98%（实用筛选门槛、非理论/跨key保证）；取已测最大r，不假设单调。旧12slot只引用既有原CI与聚合，标不同时间批次且不塞新56项区间。报告预测边界与near-random轮次并列，不把区分准确率作为预测证据。

## 交付与失败

先TDD、独审、主控freshRuff/mypy/pytest和干净副本CLI人工生命周期；工程不用真实钥、科学采样或GPU。本批开发默认零真实optimizer更新，公开KAT可独立已计量验证，不启旧AES两步fixture；fakeengine验证全时序。新正式训练须最终fixedGit发布/源码和configpins后唯一owner一次启动。native/SSH独立记录，缺exitUNKNOWN，只查同run不重发。

收件仅实际data/models/result/exitstdoutstderr；不keys/labels/source，字节SHA及身份/计量核验，无本地evaluate/label/forward/重评分。报告三件原件/workspace/result/<id>/ HTTP200字节一致；中文方法/结果图、限制、partial不补0/50。钥与weight可恢复性必须有正式启动读钥和逐slot严格restore证据，不能以文件存在冒充。

未完成/无模型/不可恢复/错钥均明确阻塞后续，不新生成key补救或从旧TRAIN低BCE冒充TEST。新的公开接线只代表本配方边界，不把阴性结果宣称密码固有不可预测。

工件损坏时保持现有 `read_saved` 全登记工件的失败封闭：即使前槽保存了完整双钥聚合，后槽权重丢失或SHA不符也不绕过检查自动生成可接续HTML。原始run/紧凑计数仍保留，取回按实际缺件/摘要不符报告，后续若需单独整理有效保存证据须显式开展saved-only整理；不重训、不重评分、不改写原件。正常deadline或其他工件完好的partial仍生成部分报告，并从已经校验的完整双钥对展示描述性轮次；缺mate为UNKNOWN。
