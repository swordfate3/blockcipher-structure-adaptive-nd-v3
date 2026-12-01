# SPECK64/128 七轮：40 epoch 单次预算对照

## 已确认的问题和范围

用户在“对齐下epoch重新训练看看”后，对明确的40-epoch方案回复“是”。检验同一七轮结构模型增加训练周期后，固定 DEV BCE 和独立 TEST 表现是否改善；不是完整复现 AutoND/SKNet。

- SPECK64/128，7轮，单固定差分 `(0x80,0x80000000)`，每次判别仅一对密文；每对独立私有128-bit key，正负样本均是真实加密。
- 复用已完成七轮实验的9,000,000 TRAIN和1,000,000 DEV；不复用旧 TEST、旧权重或 Adam 状态，不用六轮预训练。
- 从随机初始化同一1,087,509参数 M，初始化seed保持26111741，fresh Adam/BCE/FP32不变；字/小块固定0.5/0.5，取数表不变。
- 40 epoch ×1800 batch ×5000 pair，共72,000更新、360,000,000 TRAIN呈现。保持历史TRAIN/DEV namespace及shuffle seed26111743，重放顺序沿用历史流；新TEST使用新namespace。
- `.001→.0001` cosine完整伸展到40 epoch；不早停。每epoch一次 DEV，最低 BCE 选模，严格改善、并列取早；严格重载持久 best 后才生成并评分新的262,144 TEST。
- 仅一个fit，GPU0，retry0；不安装、不切卡、不自动重启。native协作预算28,800秒，完整正式周期32,400秒；预算不是OS硬停止保证。DEV额外选择机会从10增至40，应透明披露。
- 封顶400,262,144 forward、524,288新加密块、null0；复用数据不重复加密。预期320批ledger +新TEST +模型 =322个登记产物，按实际官方估算再次核对。

## 具体身份

- base: `2e19c1b6a0a9cd36af0e4da149a08d13bf089e01`（fresh r7，而不是warm6分支）。
- worktree: `/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r7-40epoch`
- archive: `/workspace/git-archives/blockcipher-structure-adaptive-nd-v3/speck64-r7-40epoch-20261201`
- config: `cipher-lab/configs/innovation1-speck64-single-pair-r7-40epoch.json`
- run_id: `innovation1-speck64-single-pair-r7-40epoch-20261201-01`
- namespace: `innovation1-speck64-single-pair-v1-20261201-r7-40epoch`
- output root: `G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-40epoch-01`
- release ref: `refs/heads/release/innovation1-speck64-r7-40epoch-20261201`
- result: `/workspace/result/innovation1-speck64-r7-40epoch-20261201/`

## 只读输入绑定

历史root `G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01`；历史run_id `innovation1-speck64-single-pair-r7-diffalign-20261201-01`。

|输入|bytes|SHA256|panel digest|
|---|---:|---|---|
|owner run.json|38948|9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08|—|
|TRAIN|153017420|5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee|ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7|
|DEV|17017418|3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533|08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8|

仅reader接收owner/TRAIN/DEV三条明确路径，验证canonical owner、旧配方/任务/来源、ready终态、panel metadata/header/digest。可复用已审查warm6的TRAIN/DEV reader做最小适配，但不得引入weight source、warm-start seam或旧TEST API。旧owner模型字段仅可作为JSON一致性检查，不打开模型文件。

## 模块边界

配置负责精确配方/输入pin和准入；数据reader负责只读绑定与重放，不训练/选模/读取旧TEST或模型。训练层仅接线已有Pools接口；原采样器、密码、模型、runtime、优化实现、checkpoint codec不改。报告只读保存JSON，不重新前向或生成标签。新增reader加入既有明确source closure，不另建trainer/workflow/registry。

## 执行及交付

父本地只提交审查过的代码/配置/文档到唯一新release ref并exact readback；远端Git fetch/checkout该commit后用现有 `python -B -P -m cipher_lab run`，基本日志/native exit；不传科学源码。GPU0 UUID `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`，host `DESKTOP-BBLPACJ`，启动前free≥24000MiB/util≤30%。只读experiment代理监控间隔≥300s，终态才汇报；PID不是开始/退出证据。保留旧controller消失原因UNKNOWN，不宣称已修复。

结果取回不受旧实验窗口机械阻断。正常或恢复取回均单列实际exit/时间，不制造原完成记录、不改原window/marker。保存文件接收只验raw SHA、source/config、NPY headers/metadata、JSON ledgers和聚合一致性；本地不load模型/数值数组、不evaluate/重算指标。原始产物不覆盖，报告无覆盖原子发布，HTTP字节核验；图仅来自实际保存值。

## 解释边界

10vs40共用TRAIN/DEV，但TEST全新、不配对，均单seed。周期/学习率轨迹及DEV选择机会改变；并非单纯增加固定lr步数。文献还有低轮分阶段、10M TRAIN+1M DEV、优化器/负样本和五TEST平均差异。结果不证明SOTA、跨seed稳定性或完整密码被破解。正式失败/超预算/身份不符停止，不再fit，不复用未消耗额度。
