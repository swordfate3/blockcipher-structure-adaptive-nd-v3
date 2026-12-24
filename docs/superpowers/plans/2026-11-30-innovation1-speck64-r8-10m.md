# SPECK64/128 八轮 1,000 万对实施计划

> **For agentic workers:** Use superpowers:executing-plans and test-driven-development.

**Goal:** 配置并验收单次八轮 SPECK64/128 扩规模实验。

**Architecture:** 配置模块在已有精确配方集合加入一个独立配方，CLI、采样器和训练器复用既有路径。外部操作脚本负责 Git 同步、原生 CLI 和已保存文件验收。

**Tech Stack:** Git、Python 3.12 本地检查、Windows Python 3.13、SSH、SFTP。

**Spec:** [设计](../specs/2026-11-30-innovation1-speck64-r8-10m-design.md)

- [ ] 新增配置验收测试。覆盖规模计数、唯一 ID 和根、同一差分、持久选模策略。先运行并确认缺配方导致失败。
- [ ] 在 `speck_config.py` 注册配方，生成对应 JSON。运行 guarded 回归及静态分析，核对 6、8、9 轮旧配置的检查输出一致。
- [ ] 按固定预算演练启动与保存验收，独立审查发布差异、预算、数据和模型身份验证。
- [ ] 发布专用分支并回读 SHA。验证 GPU0，执行一次 Windows CLI。核验退出码、计数、模型与数据登记、逐批记录、源身份和报告字节。
- [ ] 从验收记录生成比较报告，验收区间、图与 HTTP 服务。
