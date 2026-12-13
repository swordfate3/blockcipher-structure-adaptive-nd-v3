# SIMECK 三轮锚点 + 后缀 d 扫描：预测前缀能否推进区分

状态：设计待实现，未运行。用户已确认“先做 SIMECK r=3 一条打通全流程”，并同意加两个对照。

## 任务

在固定合成钥下，用已经训练好的 SIMECK R3 绝对状态预测器，构造"第3轮状态相差 Δ"的对，再续算 d 轮，判定密文对是否可区分。目的：回答"预测前缀能否把区分往后推"，并量出预测错误带来的代价。

## 三个必须先钉死的口径

1. **r+d 不是 r+d 轮密码的区分。** 前 3 轮由学到的替代物承担；可声称的是"给定 R3 状态锚点后的 d 轮后缀可区分长度"。明文输入、未知钥下的 r+d 轮区分不在此结论内。
2. **同钥是硬前提。** 预测器在同钥条件下逼近 R3 置换，跨钥不成立（既有混合钥实验 50.18%/49.99%，整块0）。因此锚点钥**必须**就是预测器训练钥，不能现场采新钥。
3. **误差不隐藏。** 预测臂的锚点有约 0.13%–0.19% 整块错误（本批 SIMECK R3 双钥 65494/65409，各 65536）。错误锚点仍参与训练与计分，不做剔除、不补值。

## 数据构造（复用 PRESENT r7 模板，改为 SIMECK）

- 明文锚点：固定 SHAKE 序列（新 domain，按 split 派生），TRAIN 500,000 对 / DEV 8,192 / TEST 65,536。
- 锚点 R3 状态 `A`：
  - 真值臂：`A_true = S3(P)`，用固定钥对 P 实际加密 3 轮。
  - 预测臂：`A_pred = bits(load_predictor(logits(P)) >= 0)`，MSB0 64 位打包。
  - 两臂共享同一 P、同一 mask、同一标签；断言 `labels` 完全一致。
- 对：`states = [A, A ^ mask]`；正类 `mask == Δ`，负类 mask 随机且 `mask ∉ {0, Δ}`，正负各半，行序由固定 order seed 打乱。
- 续算：`C = S(A)` 再跑 (d) 轮，即第 4..3+d 轮。`d ∈ {2,4,6,8,10,12,14,16}`，对应总轮数 5,7,9,11,13,15,17,19。
- 分类器输入：`[C_left, C_right]` 拼成 128 位 FP32，MSB0。

## 四条臂

| 臂 | 锚点 | 用途 |
|---|---|---|
| `true` | 真 R3 状态 | 该 d 的上界 |
| `predicted` | 预测 R3 状态 | 预测代价 = true − predicted |
| `plaintext` | 明文对直接加密 (3+d) 轮 | 同总轮数的无锚点对照，用于归因 |
| `shuffled` | 锚点位按固定置换打乱后同上 | 破坏结构对应、保留边际分布 |

`plaintext` 与 `shuffled` 只在 `d ∈ {8,16}` 上跑，控制拟合数。

## 模型与训练

`WordResNet(block_words=2)`，85,025 参数，全参数可训练；e20、batch 256、FP32 RMSprop(lr .001, α .9, eps 1e-7, wd 0, momentum 0)、init seed 73、order seed 20261201。每臂独立从头拟合，不做 DEV 选模（DEV 仅记录），严格回读 e20 后才领 TEST。

## 计分

按对准确率（不是逐位）。同时区间用双侧 Hoeffding + Bonferroni。对每个 d 报 `true`/`predicted` 准确率与配对差；`plaintext`/`shuffled` 只在该 d 上单列。判据与 family 在配置里冻结，不允许看 TEST 再改。

## 钥与保留

复用新64B私档 `labels\keys.bin` 的 SIMECK K01、K02 各 16 字节；旧80B档不涉及。两档与全部权重继续保留。公开产物只含 SHA 与 ID，不含 raw key、标签数组或私档路径。

## 必须新建 / 必须修改

- 新建：`plugins/cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/`（config/data/score/training/cli/report/runtime）、`configs/direct-block-simeck-r3-predicted-pair.json`、对应测试。
- 修改：`src/cipher_lab/ciphers/suffix64.py` 的 `continue_blocks` 需要支持任意端点（当前只允许 7/10）；生产入口仍限制在本实验用到的范围，公开 KAT 路径不变。
- 复用：`fit.py` 的 `FitSettings/fit_final/reload_best/seeded_order`、`present_r3_r7_screen/data.py` 的预测打包思路、`routed64_completion.load_predictor`、`WordResNet`、RunStore/报告骨架。

## 停止条件

任一臂出现身份不符、锚点标签不一致、源 SHA 变更、回读失败即停，不重训补齐。48 小时协作上限，正式重试 0。
