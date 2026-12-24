# SPECK64/128 单对接入实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal** 是在现有单对模型上运行一次经授权的 SPECK64/128 六轮单任务试验。

**Architecture** 由密码适配器负责完整块运算。公开表示层提供固定表和任务卡。现有单对采样、训练、DEV 选模及严格重载负责计算和保存。

**Tech Stack** 为 Python、NumPy、PyTorch、原生 Windows CLI 和 Git。

**Spec** [单对设计](../specs/2026-11-30-innovation1-speck64-single-pair-design.md)

## 全局约束

以 `2817d32693854e760442e685b3b37df27b822017` 为父提交。只加 SPECK 单任务。现有配置、公共 API 的旧数据与训练语义、训练统计及回放行为须回归保真。新增 1,800 更新、10,262,144 前向、2,524,288 科学加密块上限，最多另外两个公开已知向量块。分支恒定 `word=0.5, nibble=0.5`。只在本地做公开已知向量和有守卫的人工样本工程验证。单次远端正式运行用配置绑定的 GPU0、ID、目录及 3,600 秒协作限额。0 次科学重试。

## 审查焦点

- 位序、旋转方向、回绕及进位补零，检查第 0、17、31、49、63 行和整表摘要。
- 分支实读的表与报告一致，SPECK 额外关系通道为零。用人工样本覆盖。
- 固定 90/10 池、独立 TEST 和验证尾批，保证计数与磁盘重载先于 TEST。
- 完整旧配置和旧报告回归。核对错误 GPU/路径拒绝在 claim、密码导入和 Adam 之前。
- 封存的 owner、产物摘要和原生返回码与发布提交一致。

## 任务 1：公开算法与取数表

- [ ] 先加公开已知向量与坐标表测试，看到预期失败。
- [ ] 实现 `cipher_lab/ciphers/speck64.py` 的 `encrypt_many(points, key_words, rounds)`，校验规范和输入。将公开规格来源写入 `cipher-lab/docs/provenance.json`。
- [ ] 在结构表示模块加 `speck_word_table()`，核验固定摘要。验证新任务卡精确可识别，归一化字段严格，SPECK 的关系通道为零。
- [ ] 运行针对性工程测试。已知向量每个最多调用一个公开块。

## 任务 2：配方与现有单对链承接

- [ ] 先以新方法配置、人工加密器及假 runtime 加 fail-first 测试，验证独立 TEST、各轮检查点、复盘读表和终态计数。
- [ ] 在现有创新1配置和 `check/run` 接线中绑定新配方、输出根、物理 GPU0 及时间上限。沿用固定池、BCE、Adam、余弦学习率、磁盘严格重载和工件格式。用现有单对 `four_single._fit`（支持一个任务时退化为单任务 DEV 平均）或 `single_train.train_pair` 复用训练循环。检查改动点只对新方法开放。复用 `BranchMixM` 的固定混合行为，由 SPECK 专属字表缓冲覆盖字分支，用原有通用小块表。
- [ ] 用同一 CLI 的静态 `check` 核配置和预算，与旧版输出逐字节对照。模拟一次成功和至少一次失败的保存路径。

## 任务 3：验证、发布和取回

- [ ] 主控独立运行守卫 pytest、Ruff 和严格 mypy，按源字节审查产物和启动链。
- [ ] 用独立代理审查待发 diff，修正问题并绑定最终 SHA。只提交审查范围内的文件，保留原有工作区与 `main`。
- [ ] 发布新的实验 ref。Windows 用 Git 检出核准提交，通过 SSH 调一次现有 `cipher-lab`。确认原生退出证据与终态记录。
- [ ] 取回已保存数据、权重及报告，核对 SHA、固定表、轮数、计数、DEV/TEST 和实际退出。发布可点击的本地结果报告。
