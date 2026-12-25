# Cipher Agent 模块协作与安全边界规则

继承仓库根目录 [AGENTS.md](../AGENTS.md)。开发前阅读 [设计规范](../docs/superpowers/specs/2026-12-25-innovation3-langchain-agent-design.md) 与 [实施计划](../docs/superpowers/plans/2026-12-25-innovation3-langchain-agent.md)。

- 独立目录与环境：源码位于 `cipher-agent/src/cipher_agent/`，测试位于 `cipher-agent/tests/`，独立虚拟环境位于 `cipher-agent/.venv`。严禁修改 `cipher-lab/` 源码或根目录 `.venv`。
- 统一入口：`python -B -m cipher_agent check/analyze/resume/report`。`check` 不导入 PyTorch、不联网、不写运行产物。
- 防幻觉与零密钥边界：
  - 所有密码代码校验（AST 白名单、子进程限额、加解密可逆性、Public KAT）、末轮位耦合实测 $\mathcal{P}(E)$、$\mathrm{Cov}_k$ 计算、预算计量与只读绘图均由确定性 Python 工具执行。
  - 运行期 CSPRNG 生成的合成主密钥、明文/密文样本与逐样本标签严禁离开数据/训练执行模块，严禁进入任何 LLM Prompt、状态机消息或公开报告（论文原文公开的 Public KAT 除外）。
- 产物不可覆盖：所有输出写入唯一 `runs/<run-id>/`，断点续跑使用追加式 `attempts/001/`、`attempts/002/` 目录，严禁覆盖既有文件。
- 报告只读：绘图与报告模块仅读取已保存的 JSON 指标与 SHA 清单，严禁重新加密、模型前向或重算指标。
- 工程门禁：每次变更须通过 `ruff check .`、`mypy` 与 `pytest`；子代理禁止调用 `git commit/push` 或启动长时正式 GPU 训练。
