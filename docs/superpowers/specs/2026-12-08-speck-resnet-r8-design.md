# SPECK64/128 r8：原始单对 ResNet 一次从头训练

## 已确认的短设计
用户先要求“Resnet推进8轮看看”，在方案A（从头训练，不加载7轮权重）与B（7→8微调）中批准A，并于本轮回复“是”授权必要Git提交/发布、SSH同步、GPU0≤8小时及结果取回。此文记录已展示并批准的短设计，不追加范围。

目标：测试已实现85025参数WordResNet(block_words=2)在SPECK64/128前8轮、差分(0x80,0x80000000)、每样本一原始密文对上的学习能力。保留全64位C0/C1、MSB0→4×32，无XOR特征、倒轮、专属接线、旧权重、教师或新增网络。未选择渐进训练，因为本次先回答目标轮直接训练是否有信号；不换文献新差分。

## 配方与唯一周期
- 单模型、单初始化、一次fit、10epochs、retry0；TRAIN9000000、DEV1000000、TEST262144；batch5000、eval512（与既有7轮ResNet一致）。18000更新，100262144前向行；新增cipher blocks/null words均0。10个完整DEV BCE机会，最低BCE、并列最早。
- init26111741/sample26111742/shuffle26111743；sample仅源身份，不生成数据。Adam beta(.9,.999)、eps1e-8、weight_decay0、amsgradFalse、clip1、FP32/TF32off，原update-cosine .001→.0001；原对象/optimizer/24个mutable BN buffers持久严格重载，eval/freeze后才读取TEST。
- 复用旧8轮M源 `innovation1-speck64-single-pair-r8-diffalign-20261130-01`，远端根 `G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-diffalign-01`；run.json38954B/SHA df41369af222589eaa0305fc4a030b0a1823c6c946aab0e19d419f16addd9502。
- TRAIN dataset/train-SPECK.npz153017420B/SHA7f1384eace44ee3e83e65060f75d1011362142175b6cc6a97595dc33617f0907；DEV17017418B/SHAb749d5bede9d52a739cadf5a0c63f882d95296482502451b98f2773b7076d7aa；TEST6571720B/SHA57564b9179c812b4864384de90a314ceafda7188a1bd7c0e55f9ca5d475d9efe。source refs为dataset/{split}-SPECK.npz；output沿既有生产者为dataset/SPECK-{split}.npz。
- 源每pair同key、pair间独立key，正负均衡，负类独立明文真实加密。旧TEST logits.npy仅保留opaque bytes，绝不打开/利用；旧M权重不读取。旧M TEST50.03128051757812%/BCE.6931540623011729只抄JSON，不重训/重评。
- 新method/namespace `speck-resnet-pairs-src-v1`；新config `cipher-lab/configs/resnet-speck-r8-matched.json`；新id `speck-resnet-pairs-src-v1-speck-r8-20261208-01`；新root `G:\lxy\shared-m-cipher-nd-runs\20261208-resnet-speck-r8-01`。

## 模块边界与实现范围
沿既有arx_pairs CLI/Config/训练/RunStore路径。Config描述有限SPECKr8任务，无新增配置字段，不改原TASKS SPECKr7。saved_spn.py已有同形schema1、C[N,1,2,8]/labels[N,1]/metadata/opaque logits的有限归档读取；最小增加SPECK源绑定，复用decode_panel/_pinned/_array，不新增readerclass或registry。绑定只读固定源JSON及所选面板路径，claim前检查源目的相等/父子/ID alias、Windows reparse，面板按split延迟读取，TEST在strict reload/freeze之后。无read_saved全源扫描、无源模型打开、无额外M/A/K来源依赖。
训练层仅method派发、SPECK domain0、原模型构造参数和graph身份author-resnet-connected-speck-v1；原train_step/更新/优化/选模/codec/lateTEST不变。报告复用现有render_spn_resnet_pairs加SPECK分支，接收保存JSON；不新增executor、报告副本、通用转发层或科学算法。CLI只装配与错误呈现；源和模型不反向依赖CLI。
允许产品路径：arx_pairs/{config,application,training,saved_spn}.py、innovation1/report.py、cipher-lab/README.md；新增上述config及tests/test_speck_resnet_pairs.py。spec/plan由parent写。其他已有工作原样保留。

## 工程、发布和执行边界
仅具名人工NPZ/fake NN/static CLI测试、Ruff/strict mypy及干净源码副本闭环；TDD先RED后GREEN，独立task Spec+Quality审查和whole-delta审查，parent fresh。工程不执行真实NN/cipher/backstep、私有熵、GPU/RSS探针、历史NPZ/PT解码；不重跑旧science gates。未变数值路径无需新CPU门禁。
复用已有linked worktree；实际HEAD7282d511d26b2d2abb92422c02e579bd533869d9和两index保持。逻辑发布base=d1b9a3a1907302814aefe6430bc4a2ea861d2616，仅本轮精确路径经独立index/commit-tree发布，push/fetch各最多4次；不用旧许可余额。远端单owner，Git→持续前台直接native CLI→保存件SCP；无科学源码SCP/runner/任务调度/安装/网络认证改动。Git/Python/nvidia native通过cmd.exe /d /c调用，Python -B保留user-site。唯一fresh GPU0准入free≥24000MiB/util≤30%，UUID GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7；无换卡。合作wall28800s/CPU57600s/RSS8GiB/output2GiB/CUDA20GiB，不是OS硬限。native FAILED/STOPPED/UNKNOWN停，不自动retry；只允许有证据的native启动前有界传输控制修复，保留失败记录。

## 验收与解释
实际native.exit/状态/计数、完整远端本地manifest字典与COUNT等值、源Git blobs/配置/面板SHA、曲线与earliestmin、模型身份与严格加载记录；初始RUNNING/PID/父链/CommandLine证据和终态分开保留。接收仅JSON/流式SHA/Git，不np.load/torch.load/evaluate/前向/指标重算。
结果写独立/workspace/result目录，report.md/index.html/source.json及方法流程/保存结果图；仅result本地HTTP200字节核验。保留历史，关闭本轮全部余额。TEST已观察、单初始化、非盲确认；7/8数据不同，非逐样本配对升轮消融；旧M不同架构/执行版本，文献DBitNet/SKNet渐进/预算不同。>50%仅表示本条件信号，不称SOTA、每key保证、现实或全轮破解。
