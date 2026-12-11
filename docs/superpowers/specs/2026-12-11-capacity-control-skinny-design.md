# 容量对齐 / 结构移除对照（C）设计

日期：2026-12-11。状态：实现与工程验证完成，CPU 构造门禁通过；尚未训练。

## 1. 目的

上一轮 `local-structural-spn-src-v1` 在 PRESENT 上塌成常量（B 臂 14 个完整 DEV 轮全部 50.0000%，
TRAIN 平均损失自第 2 轮起锁死 ln2），机制未被检验。历史证据：同协议下旧结构卡 M 在 PRESENT
DEV 56.1373%，SKINNY 历史 M 56.18% 对 85k raw ResNet 50.13%。

但 M 有 3 个 stem、只执行 top-2，**执行参数 = 1,087,509 − 13,248 = 1,074,261**。
因此"结构表有用"与"容量有用"从未分开。本轮只回答：

> 去掉结构表、把容量对齐到 M 的执行参数，还能不能达到 M 的水平？

## 2. 两个变体（唯一差异是输入路径）

| 变体 | 方法名 | 输入 | head_hidden | 参数 | 相对 1,074,261 |
|---|---|---|---:|---:|---:|
| R0 raw | `raw-capacity-resnet-src-v1` | C0/C1/(C0⊕C1)，3 通道 | 67 | 1,076,008 | +0.163% |
| R1 window | `window-capacity-resnet-src-v1` | 密码无关固定 9 槽 i−4…i+4 × 3 = 27 通道 | 66 | 1,072,166 | −0.195% |

- 主干与读出**直接 import** 旧 M 的 `Residual`、`SharedReadout`，不重写。
- 无 router、无 `relation_projection`、无任何密码专属 word/nibble/column 表。
- 只重初始化新 stem；共享残差主干与读出保留 `SharedM` 构造时的初始化（含读出末层零初始化）。
- 容差以整数比 1/400 = 0.25% 表示，装配时强制，门禁独立复核。

为什么两臂：只跑 R0 会同时去掉"容量"和"宽输入窗口"，无法归因；R0 vs R1 隔离窗口，
R1 vs M 隔离密码专属表（并同时移除了 top-2 路由与第二个执行 stem，故结论是
"结构＋路由 vs 容量"，不是"结构单独"）。

## 3. 共享输入视图

SKINNY 的公开 backstep 由装配层包装器施加**恰好一次**（`rounds=8, pair_count=1`）后才构造
C0/C1/XOR，与旧 M 的 `InputRepresentation(legacy)` 路径一致。训练层不得重复施加。
图身份记录 `skinny_backstep=True`、`backstep_count=1`、`backstep_rounds=8`、`xor_after_backstep=True`。

## 4. 配方（两臂相同，仅方法名与 head_hidden 不同）

TASK `SKINNY64/64 r8 Δ(0,0x2000)`，单密文对判决；TRAIN 9,000,000 / DEV 1,000,000 / TEST 262,144；
20 epochs；batch 5000 / eval 512；init/sample/shuffle = 26111741/26111742/26111743；
lr .001；FP32；Adam(β .9/.999, eps 1e-8, wd 0, amgrad False, clip 1)；逐更新 cosine .001→.0001；
最低完整 DEV BCE 选模、并列取最早；全部严格回载并冻结后才开 TEST。
来源：TRAIN/DEV 用 K，TEST 用 A（沿用 `SpnSavedPanels`，不新增 reader）。
预算：每 fit 36,000 updates / 200,262,144 root rows；wall 86400 s、CPU 172800 s、RSS 8 GiB、
CUDA 20 GiB、输出 2 GiB（合作式，非 OS 硬限）。

## 5. 证据分级

- 已实测：21 个 fake/static 用例、440 个具名回归、Ruff、strict mypy、两份配置静态 check、
  1 次 CPU 构造门禁（真实张量：numel 与容差、读出末层零初始化未被破坏、共享主干未被重初始化）。
- 未实测：真实训练、真实面板解码、GPU 峰值、batch 5000 资源、TEST 分数。
- 8 个变异体证明测试能抓住：跳过主干、expand 视图、各块读同一 stem、readout 前清零、
  重复 backstep（装配层/训练层/模块别名）、共享主干被定向重置、报告与保存图不符。

## 6. 解释边界

单 seed、单初始化、缩减轮次、单差分、TEST 曾被他用观察；历史 M 参考的预算与选模协议不同。
结果不外推到全轮 SKINNY、跨 key 或真实部署。若 R0 也达到 M 水平，则说明 M 的优势主要来自容量而非
结构表；若 R0 明显更低，才支持结构表有价值的结论。
