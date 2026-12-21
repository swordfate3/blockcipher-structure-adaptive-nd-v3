# 跨结构 × 跨输入表示统一骨干交叉实验实施计划

以同日设计文档 `docs/superpowers/specs/2026-12-21-cross-rep-matrix-design.md` 为准。基线提交 `77ba142692ccad78ff541d49f547ec60386510d5`，隔离工作树 `/workspace/blockcipher-structure-adaptive-nd-v3/.worktrees/cross-rep-matrix`。

## 1. 模块边界与新增清单（不改动历史实验与既有接口）

1. **独立实验插件（零改动核心 `src/cipher_lab/`）**：`cipher-lab/plugins/cipher_lab_plugins/cross_rep/`
   - `representations.py`：确定性纯函数编码 `encode_representation(bits, kind, *, permutation=None, rotations=None)`，支持 `R0`、`R0+`、`R1`、`R2`、`R3`，复用 `PRESENT_P_LAYER` 与 `feistel_pair.features`；
   - `model.py`：实现 `UnifiedRepResNet(channels_in, length)`，包含 `stem`、`trunk`（3 个 `GroupNorm` 残差块）、`projection`（固定 `C_proj * length == 512`）与 `readout`，提供 `trunk_readout_sha256()` 及分离初始化；
   - `config.py`：仅标准库配置解析、严格白名单与正式阶段预算锁定（`check` 零科学导入、零写盘）；
   - `oracles.py`：仅封装既有 `cipher_lab.ciphers` 公开接口为 `sample_pairs` 适配器，不新增独立密码实现；
   - `training.py`：全新独立面板生成/哈希绑定、同任务每周期一致洗牌计划、统一设备门禁（复用 `led_device`）、5 组顺序拟合与冻结重载、全两两配对统计（McNemar 与配对 95% CI）、逐样本正误位图落盘、最终身份/计数复核与可捕获失败终态持久化；
   - `report.py`：只读保存产物严格语义校验与三文件报告（`report.md`、`index.html`、`source.json`）渲染；
   - `application.py`：`python -B -m cipher_lab --plugin cipher_lab_plugins.cross_rep.application check|run` 显式入口、远端 `G:\lxy` 目录边界检查与源闭包哈希采集。
2. **静态配置文件**：`cipher-lab/configs/cross-rep/`
   - 阶段 0 预检配置：`skinny-r7-screen.json`、`skinny-r8-screen.json`；
   - 阶段 1 主矩阵 6 算法配置：`present-r7.json`、`skinny-r7.json`、`simon-r13.json`、`simeck-r16.json`、`speck-r7.json`、`cham-r25.json`。
3. **不可改范围**：`backups/`、全部核心 `src/cipher_lab/*`、既有 `arx_pairs`/`innovation1` 插件及全部历史 `configs/`、`runs/`、`result/`。

## 2. 分阶段 TDD 与验收步骤

1. **步骤 1（表示与骨干 TDD）**：先写 `cipher-lab/tests/test_cross_representations.py` 与 `cipher-lab/tests/test_unified_rep_resnet.py`（全假数据/meta-CPU 构造检查，验证位序、R0/R0+/R1/R2/R3 恒等式、参数量 108,633–109,489、`trunk+readout` 同种子哈希一致及非法输入拒收），红灯后实现核心模块并跑绿。
2. **步骤 2（插件与配置 TDD）**：先写 `cipher-lab/tests/test_cross_rep_plugin.py`（配置严格校验、`check` 零科学库/零设备检查、注入假 oracle 与假训练步的完整 `run` 闭环、故障注入含设备拒绝/初始化篡改/洗牌漂移/身份漂移、配对统计与 McNemar 数值核验、只读报告核验），红灯后实现插件与 8 份配置并跑绿。
3. **步骤 3（静态质量与干净副本验收）**：
   - `ruff check` 全部新增/变更文件；
   - `mypy --strict --no-native-parser --follow-imports=silent` 全部新增/变更文件；
   - 独立 Git 索引导出干净源码副本，对全部 8 份配置执行 `python -B -m cipher_lab --plugin cipher_lab_plugins.cross_rep.application check --config <file>`；
   - 单核限线程（`taskset -c 0`、`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`OPENBLAS_MAIN_FREE=1`）执行新测试及 `plugin_isolation -m 'not science'` 回归。
4. **步骤 4（独立代码审查与复验）**：派发独立 `code-review`（`subopenai/sol:xhigh`）会话审查工作树完整变更；修复全部有效审查意见后重跑全部检查命令，输出最终本地验收报告并请用户确认后续 Git 发布与远程 GPU 授权。
