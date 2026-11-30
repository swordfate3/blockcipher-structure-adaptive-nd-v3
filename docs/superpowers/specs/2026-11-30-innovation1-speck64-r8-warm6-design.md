# SPECK64/128 六轮权重直接推进八轮：批准合同

## 研究问题与批准
用户在比较 direct 6→8 与 6→7→8 后选择了 direct 6→8（回复“是”）。目标：现有六轮 M 的学得权重能否帮助八轮任务；不是完整 AutoND 复现。六轮差分 `(0x80,0)`，八轮差分 `(0x80,0x80000000)`，故明确为跨轮、跨差分初始化迁移。

本轮批准一个独立代码发布、一次 Windows A6000 GPU0 正式 fit、SSH Git 同步/启动/取回、一次新 TEST。禁止追加种子/七轮/低轮训练、额外评价、隐式重试、换卡、安装、SCP 科学源码。保留 main/index/无关工作与全部历史原始产物。

## 固定实验
- 从 `56096e7bd289ca3729c00b4c3dc16ac09da680a0` 建立隔离 worktree。
- 新 run `innovation1-speck64-single-pair-r8-warm6-20261130-01`；根 `G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-warm6-01`；新 namespace `innovation1-speck64-single-pair-v1-20261130-r8-warm6`。
- 目标同八轮 diffalign：SPECK64/128，r8，packed Δ `0x0000008080000000`，一个 pair/decision；正类固定 Δ，负类独立随机明文经真实加密，pair 内同 key，各 pair 独立私有 128bit key 抽样，平衡标签。无多差分样本。
- 只继承全部 M state（包括验证不变的公开 buffers），新建 Adam；不继承优化器状态/epoch/LR位置/best。FP32、BCE、batch5000、eval512、10 epochs、1800 batches/epoch、cosine .001→.0001，无早停。固定 .5/.5 路由与 SPECK word/generic nibble 表、1087509参数、架构/前向均不变。
- 八轮固定 TRAIN9000000、DEV1000000 从已完成 diffalign run 只读重放，**不复制和不重生成**；使用来源 namespace/seed 的原 shuffle，保存每 batch digest 以比对旧训练序列。新的目标 namespace 仅目标身份及新 TEST；新 TEST262144 仅在严格重载目标 persisted-best 后生成并评分一次。旧 TEST 不打开/重评。
- 18000 updates、90000000 TRAIN presentations、10000000 DEV forward rows、262144 TEST，合计100262144 forward rows；新加密524288 blocks（仅新 TEST）、null0；DEV10次。选实际最小 DEV BCE，严格小于才替换，平局最早。
- 本地开发只允许 fake/tensor 工程验证，不读取真实 model/labels/logits 内容、不前向旧权重、不真实加密/熵/更新；实际来源权重仅在授权远端正式组装中读取与加载。
- 正式 native 协作预算8400秒，完整远端操作窗口9000秒（预检前起，包含同步/训练/取回）；不称 OS 硬隔离。每项一次，retry0。现场 GPU0 满足 free>=24000MiB/util<=30%，UUID `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`，无换卡。实际 experiment 子代理只读本地记录，检查间隔至少300秒、只报告终态；不发 SSH、不停启进程。

## 输入钉扎与严格边界
六轮根 `G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-01`，ID `innovation1-speck64-single-pair-20261130-01`，release `be26f58c9256f8155ef49086eca3eca25cd6d525`。owner27277B SHA `1f34276179996501187b627f71f8c3aa655734d7fb5263536ec0057e329f9ded`；`model/M-best.pt`4419245B SHA `4fc7694596630f70982ecb2b844666076415f7802b1a59f83bc7987c272c4397`；epoch10 DEV BCE .40120887767860547。

八轮数据根 `G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-diffalign-01`，ID `innovation1-speck64-single-pair-r8-diffalign-20261130-01`；owner38954B SHA `df41369af222589eaa0305fc4a030b0a1823c6c946aab0e19d419f16addd9502`。
TRAIN153017420B SHA `7f1384eace44ee3e83e65060f75d1011362142175b6cc6a97595dc33617f0907`，digest `00f70cf76c25477e0f17dbf258179402a66ea26d467bc046d6a894d70c2b4d4a`。
DEV17017418B SHA `b749d5bede9d52a739cadf5a0c63f882d95296482502451b98f2773b7076d7aa`，digest `c9411be9bb65b9a391cb4d417d0bd2d5635dfd3f66dcfb00158fd5bf02d9a319`。

checkpoint加载继续复用原 `decode_state` / `load_state`，expected从经固定 raw SHA 验证的**六轮来源owner**重建，保留原 recipe/source/run/score/pools/geometry；不把它改成八轮、不从 checkpoint 自报 metadata 决定 expected、不 strict=False/筛 key。来源非 SUCCEEDED/COMPLETE/best!=persisted_reload、hash/shape/dtype/finite/buffers不符全部 fail closed，不能回退随机初始化。权重加载应在 Adam 创建前且仅一次；最终 persisted-best reload 不再加载六轮权重。目标 checkpoint包含独立目标与来源谱系，目标 reload 仍严格。

## 模块归属（批准的最小调整）
- `four_single/speck_config.py`：纯 stdlib exact 配方及来源 pins；旧配方字节语义不变。
- `four_single/speck_weights.py`（需要时新增）：六轮 pinned owner/model 验证及原身份构造，依赖 artifacts/config/model codec，不依赖训练器、不产生前向。
- `four_single/speck_replay.py`（需要时新增）：目标仅一个 SPECK 的 pinned TRAIN/DEV reader，复用既有 `_pinned`/NPZ/FixedPairReplay；不读旧模型/TEST/旧logits，不生成数据。
- `Runtime` 一次初始化 seam / `SpeckRuntime`：先build→严格源state→freshAdam，保留restore职责；不改前向/表。
- `four_single/training.py`：仅组装和现有 `_fit` 的 replay TRAIN/DEV+freshTEST 接入，谱系快照及准确计数；不新增训练循环或遥控编排。
- config/CLI/报告/source inventory：最小新 exact 配方接入、估算与只读展示；不得重写历史报告。
- 远程 helpers：在本地 archive 复用已审查单次 sync/run/fetch，源码只走Git、不新增调度/看门狗。报告 renderer独立只读已保存JSON并输出 `/workspace/result/innovation1-speck64-r8-warm6-20261130/` 三件套、方法图和结果图，atomic no-overwrite。

## 结论门槛与停止
主要观察完整 DEV 曲线及最低 BCE，相对旧同池随机初始化作探索性比较；新 TEST 给出 ACC/BCE及名义97.5%Wilson，49.5–50.5%为沿用实用近随机带。不同 TEST 非 paired，单seed不能因涨分证明 continuation 的唯一因果或架构优越；direct+crossΔ也不是逐轮同Δ论文协议。没有信号照实关闭；执行失败/身份错/GPU不符/预算耗尽立即停，无隐式恢复或追加fit。保存文件一致性与测试通过均非科学正确性证明。
