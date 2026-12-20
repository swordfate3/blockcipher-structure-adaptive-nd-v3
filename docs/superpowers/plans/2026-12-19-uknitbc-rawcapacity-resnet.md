# uKNIT-BC r4 百万样本 RawCapacityResNet 对照实验

## 目标与协议

- 算法：公开 uKNIT-BC，4 轮，输入差分 `0000000000002042`（内部 `2402000000000000`），
  `W(0,4)` 差分特征代价 25，概率 `2^-25`。
- 两臂：普通输入 `raw`（3 通道，`head_hidden=67`，1,076,008 参数）与结构适配
  九槽列扫 `structure`（27 通道，`head_hidden=66`，1,072,166 参数）。
- 数据：训练 1,000,000 个平衡样本对（500,000 正例 + 500,000 负例），
  开发集 200,000 对，测试集 200,000 对；每个样本对内共用独立合成 128-bit 密钥，
  正例明文差分为上述固定差分，负例为独立随机明文对。
- 训练：20 epochs，batch 2000，Adam，lr 1e-3，按 DEV BCE 最低选模，TEST 仅在两臂
  最佳权重从 RunStore 严格重载后评分一次。
- 预算：墙钟 7200 s、CPU 14400 s、RSS 8 GiB、输出 512 MiB、CUDA 8 GiB；retry 0。

## 文件

- `cipher-lab/plugins/cipher_lab_plugins/uknitbc_experiment/{config,layout,application,cli}.py`
- `cipher-lab/configs/uknitbc-r4-nd-1m.json`
- `cipher-lab/plugins/cipher_lab_plugins/uknitbc/differential.py`（新增
  `make_c0c1_dataset_bulk`、按样本密钥向量化加密）
- `cipher-lab/tests/test_uknitbc_experiment.py`、`test_uknitbc_differential.py`

## 远程流程

本地测试与独立审查通过后，再经用户明确授权执行：Git 提交/推送精确提交 →
远端 `lxy-a6000` 新 `G:\lxy\uknitbc-r4-nd-1m-01` 检出 → GPU0 现场预检 →
启动前须设置 `CUDA_VISIBLE_DEVICES=GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`；
单次 `python -B -m cipher_lab --plugin cipher_lab_plugins.uknitbc_experiment.cli run` →
只读取回 `data/models/result`。当前未执行 SSH、Git 提交/推送或正式训练。

## 验收

- `check` 仅读取配置并校验静态计数，不导入 NumPy/Torch、不写文件。
- 本地小规模 CPU smoke 验证 `RawCapacityResNet` 两臂、RunStore 保存/重载与报告。
- Ruff、mypy strict、相关 pytest 通过；独立代码审查记录结论或拒绝范围。
