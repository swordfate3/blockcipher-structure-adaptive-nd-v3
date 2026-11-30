# SPECK64/128 八轮差分对齐实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps are task-scoped and use TDD.

**Goal:** 固定八轮1,000万池预算和方法，准入一个论文差分的新配方并执行一次获准实验。
**Architecture:** 只在现有 speck_config.py 的精确配方集合扩展；新完整JSON与tests配套，复用全部既有运行/采样/模型/选模能力。外部已验证操作脚本只适配身份，不新增执行器。
**Tech Stack:** Git、Python3.12本地、Windows Python3.13、PyTorch、SSH/SFTP。
**Spec:** ../specs/2026-11-30-innovation1-speck64-r8-diffalign-design.md

## Global Constraints
- 改差分到 0x0000008080000000；保持八轮、1pair、9M/1M/262144、10epoch、18000更新、相同模型/种子/Adam/LR/路由/选模语义。
- 正式一次fit/retry0，GPU0，8400秒native预算/9000秒总窗口；子代理不自行发布或训练，主checkout/index/旧产物不动。
- 科学源码唯一可改 four_single/speck_config.py；其余仅新JSON、两个测试文件和已批准文档。不得改data/crypto/model/training/CLI/report。
- Same seed设置不宣称同明文/key/batch order，差分/namespace属于RNG身份。

## Review Focus
1. 错配高低32位或十进制JSON差分：静态assert高X/低Y及打包值。
2. 精确准入/身份交叉错误：新增配方只允许自己的ID/root，旧准入不宽松。
3. 规模/更新偏移：静态estimate与所有固定字段逐项一致。
4. 改坏旧配置或test inventory：旧check输出逐字节对照。
5. 旧运维常数/旧结果混用：diff脚本只改必要身份；产物名/80ledgers/窗口原生exit绑定到本轮。

## Task 1 — 新配方和受保护验证
Files: four_single/speck_config.py、configs/innovation1-speck64-single-pair-r8-diffalign.json、tests/test_speck64_single_pair.py、tests/test_four_single_replay.py（路径均在cipher-lab/plugins/cipher_lab_plugins/innovation1下，configs在cipher-lab）。
- [ ] 加测试：从SPECK_R8_10M派生新精确配方；打包/字段/独立身份/estimate/错ID-root拒绝；先red。
- [ ] 实现SPECK_R8_DIFFALIGN，替换仅tasks、namespace、run_id、output_root；与to_dict完整JSON一致；更新inventory；green。
- [ ] 人工fake生命周期覆盖对齐差分的传入和TEST在持久重载后，无真实加密/RNG/GPU/更新。
- [ ] Ruff/mypy受改文件、受保护Innovation1 suite、旧6/8/9/10M checks字节一致；保存实际命令及退出码。
- [ ] 独立code-review后主控复核实际diff和测试；仅主控可提交和新ref leased push/readback。

## Task 2 — 固定一次远端周期与交付
Files: 本计划独立archive下操作脚本/ledger及 /workspace/result/ 独立报告目录，均不入Git。
- [ ] 从前一个完成的10M周期沿用run_control/launch/retrieve，身份只改本轮；本地fake演练、独立审查后绑定源码/config/ref/window。
- [ ] 开始9000秒总窗口，验证GPU0，exact Git fetch/checkout；只启动一次正式CLI；SSH/native异常保留，不重试。
- [ ] 实验子代理低频监控，控制器自动取回保存文件；验收身份/exit/84文件/计数/数据header/报告字节；不额外前向或evaluate。
- [ ] saved-only报告TEST/DEV/BCE/区间与旧差分对照，方法图/结果图、来源和限制齐全；HTTP200字节核对。
