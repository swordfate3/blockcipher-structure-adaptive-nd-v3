# SIMECK R3 预测锚点后缀扫描 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development。每任务 TDD、独立审查、代理不派代理、主控负责定范围发布与启动。

**Goal:** 用已训练的 SIMECK R3 绝对状态预测器做锚点，量出 d 轮后缀的可区分长度与预测代价。

**Architecture:** 新建独立插件复用既有 fit/WordResNet/RunStore 骨架；数据层改为"固定钥 + 明文锚点 + 真值/预测双锚点"；`suffix64` 扩展任意端点续算。不改动任何既有实验插件、模型、config 或历史结果。

**Tech Stack:** Python 3.12 本地验证 / 3.13 Windows，既有 NumPy、PyTorch、Ruff、mypy、pytest，不安装依赖。

**Spec:** `docs/superpowers/specs/2026-12-13-simeck-r3-predicted-suffix-design.md`

## Global Constraints

- 任务目录 `.superpowers/sdd/2026-12-13-simeck-r3-predicted-suffix/`，detached worktree 基于已发布 commit `571bedbf23e8acf93e6c3abea0cb3bf42e9a3bba`；不 reset/clean/stash，不改主索引。
- 只研究 SIMECK64/128 缩减轮数、本机合成钥、单 key；结论不外推现实系统。
- 锚点钥固定为 SIMECK K01/K02（新64B档各16字节），**不得现场采样新钥**；两档与全部权重保留。
- 明文锚点固定 SHAKE 序列；TRAIN 500,000 / DEV 8,192 / TEST 65,536 对；正负各半。
- Δ 按结构固定，实验前写死，不搜索、不看 TEST 再调。
- `WordResNet(block_words=2)` 85,025 参数；e20、batch 256、RMSprop(.001,.9,1e-7,wd0,momentum0)；init 73、order 20261201；每臂独立 fit，DEV 不选模。
- `d ∈ {2,4,6,8,10,12,14,16}`；`true`/`predicted` 全跑，`plaintext`/`shuffled` 只跑 d∈{8,16}；共 16+4=20 fits。
- 计分按对准确率 + 双侧 Hoeffding/Bonferroni 同时区间；family 在 config 冻结。
- 工程阶段零真实 optimizer 更新、零生产钥、零 GPU、零 SSH；人工小 tensor 前向/反向仅受控 child。
- 旧 AES 人工两步额度不复用；`backups/` 只读参考。

## Review Focus

1. 预测臂与真值臂必须共享同一明文、mask、标签；标签不一致即停。
2. 预测器只读 64 logits，阈值化用 `>= 0`，MSB0 打包，不能把概率当 logits。
3. `suffix64` 扩展后必须保持既有 7/10 路径逐字节等价，公开 KAT 不变。
4. 锚点钥必须来自固定私档并按 key_sha256 校验；不得回退到随机钥。
5. `plaintext` 臂的总轮数与对应 d 一致，不能少算或多算。

---

### Task 1: suffix64 任意端点续算

**Files:**
- Modify: `cipher-lab/src/cipher_lab/ciphers/suffix64.py`
- Test: `cipher-lab/tests/test_suffix64_arbitrary_endpoint.py`

**Interfaces:**
- 现有 `continue_blocks(cipher: str, states: NDArray[np.uint64], key: bytes, rounds: int) -> NDArray[np.uint64]`，`rounds ∈ (7,10)`，内部 `_fixed(cipher, states, key, 3, rounds)`。
- 新增同签名语义：`rounds` 允许 `4..full_rounds(cipher)`，表示"累计总轮数"，仍从第 3 轮后开始（应用 `[3, rounds)`）。`rounds==3` 拒绝（零轮续算无意义）。

- [ ] **Step 1: 写失败测试**

```python
def test_arbitrary_endpoint_matches_full_encryption():
    # SIMECK：状态在第3轮后，续算到 rounds，应等于从明文直接跑 rounds 轮
    ...
def test_existing_seven_and_ten_unchanged():
    # 与扩展前实现逐位相等（用既有 verify_public 的 22 块 + 4 点）
```

- [ ] **Step 2: 跑测试确认失败**（当前只接受 7/10，应抛错）

- [ ] **Step 3: 实现**：把端点校验从 `(7,10)` 放宽到 `3 < rounds <= 算法公开max`，其余逻辑（contiguous/uint64/≤65536/返回只读新数组/key 长度）保持不变。

- [ ] **Step 4: 跑测试确认通过**，并跑既有 `verify_public` 五算法不回归。

- [ ] **Step 5: 提交**（仅本地 commit，主控统一发布）

---

### Task 2: simeck_r3_predicted_pair 插件

**Files:**
- Create: `plugins/cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/{__init__,config,data,runtime,score,training,cli,report}.py`
- Create: `configs/direct-block-simeck-r3-predicted-pair.json`
- Test: `tests/test_simeck_r3_predicted_pair_{data,score,cycle}.py` + fakes

**Interfaces:**
- `config.py`：`METHOD='direct-block-simeck-r3-predicted-pair-v1'`、`RUN_ID='innovation2-simeck-r3-predicted-suffix-20261213'`、`D_ROUNDS=(2,4,6,8,10,12,14,16)`、`CONTROL_D=(8,16)`、`ARMS=('true','predicted')`、`CONTROL_ARMS=('plaintext','shuffled')`、`DIFFERENCE`、`SLOTS`、`EPOCHS=20`、`BATCH_SIZE=256`、`TRAIN_ROWS=500_000`、`DEV_ROWS=8192`、`TEST_ROWS=65_536`、`PARAMETERS=85_025`、`CI_FAMILY`、`KEY_IDS=('k01','k02')`。
- `data.py`：`production(cipher, key_id, meter) -> Panels`；`Panels.audit`、`Panels.train(predict)` 返回 `{'true','predicted'}` 两臂共享标签；`Panels.panel(split, *, dpair=('true','predicted'))`。锚点 P 由固定 SHAKE 生成，钥由 `key_archive.read(path, digest)` 取得并校验。
- `runtime.py`：`load_predictor_from(archive, key_id, device, *, slot, source_sha256)`；`make_engine(device, slot, arm)` 复用 `WordResNet(block_words=2)`，断言 85,025 参数。
- `score.py`：`measure(labels, logits)`、`test(...)` 按对准确率 + 同时区间，`CI_FAMILY` 固定；`valid_metrics/valid_test`。
- `training.py`：`run(...)` 复用 `fit_final/reload_best/verify_models` 时序；每 `(d, arm)` 一个 fit；TEST 只在所有臂回读通过后领取。
- `cli.py`：`main(argv)`，`--plugin cipher_lab_plugins.direct_block.simeck_r3_predicted_pair.cli`，source pin 环境变量校验。
- `report.py`：`report_files(saved)` 产出 report.md/index.html/source.json，含 d 扫描曲线与四臂对照。

- [ ] **Step 1: 写 RED**：数据层（同明文/同 mask/同标签双锚点、钥不符即拒、预测只读 logits）、评分（按对、CI、篡改拒绝）、生命周期（20 fits、回读后 TEST、身份不符即停）。
- [ ] **Step 2: 跑 RED 确认失败**
- [ ] **Step 3: 实现最小版本**
- [ ] **Step 4: 跑 GREEN**，单线程受控、限命名文件
- [ ] **Step 5: Ruff / strict mypy / 提交**

---

### Task 3: 独立审查 + 主控验收

- [ ] 只读审查 diff 与调用链，确认四条臂的标签一致性、钥校验、suffix64 不回归、报告不泄漏私钥。
- [ ] 主控 fresh 跑限定 pytest、Ruff、strict mypy、干净副本 CLI `check`。
- [ ] 冻结 config/source/launcher 三个 pin，按固定 Git 提交发布。

### Task 4: 启动与收件

- [ ] 唯一远程 owner 现场核 host/storage/PS Parser/源码/config/钥档/GPU1 ≥24000MiB，通过后一次 native。
- [ ] 终态收 `data/models/result` 与日志，不取 keys/labels；主控只读核 SHA、计数、按对准确率与区间。
- [ ] 原件发布 `/workspace/result/<id>/` 并核 HTTP 200 字节一致。

## 验证命令

PY=`/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/2026-11-27-innovation1-present-card-fresh-1m/local-verify-312.k3dRJU/verify-venv/bin/python`；RUFF=`/workspace/blockcipher-structure-adaptive-nd-v3/.venv/bin/ruff`。
统一 `PYTHONPATH=src:plugins:tests PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' taskset -c 0`。
pytest `-B -m pytest -o addopts= -p plugin_isolation -m 'not science' -p no:cacheprovider <named>`；mypy `-B -m mypy --strict --no-native-parser --cache-dir /dev/null <scoped>`；ruff `check --no-cache <scoped>`。
