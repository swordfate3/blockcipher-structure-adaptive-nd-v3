# cipher-agent

创新 3：基于 LangGraph 神经符号状态机的分组密码自动化神经差分分析 Agent。

本目录为独立 Python 3.12 项目，与 `cipher-lab/` 并列，使用独立的 `cipher-agent/.venv`。所有实验仅针对公开减轮分组密码、程序生成的合成密钥与合成数据，用于学术评估神经网络与密码结构适配机理。

## 快速开始

```bash
cd cipher-agent
.venv/bin/python -m cipher_agent --help
```

统一入口规划为 `check / analyze / resume / report` 四个子命令。其中 `check` 用于校验输入文件与预算配置，严格不导入 PyTorch、不联网、不写运行产物。

## 环境变量

LLM 接入采用 OpenAI 兼容接口，通过以下环境变量配置（`GuardedLLMClient` 强制执行 `max_llm_calls` 硬上限）：

| 环境变量 | 说明 | 默认值 |
|---|---|---|
| `CIPHER_AGENT_API_KEY` | OpenAI 兼容接口 API Key（仅从环境读取，不写入日志或运行产物） | 无 |
| `CIPHER_AGENT_BASE_URL` | OpenAI 兼容接口 Base URL | 无 |
| `CIPHER_AGENT_MODEL` | 模型名称 | `deepseek-chat` |

未配置 API Key 时仍可使用离线 `FakeStructuredLLM` 完成全部单元测试与无网 smoke。

## 预算配置

三份严格 JSON 预设位于 `configs/`，均通过 `BudgetPolicy.model_validate_json` 严格校验（`extra="forbid"`）：

| 配置 | 模式 | 设备 | 用途 |
|---|---|---|---|
| `configs/budget-smoke.json` | `demo_fast` | `cpu` | CPU 快速工程联调与小样本闭环 |
| `configs/budget-screen.json` | `screen` | `cuda` | 单机 GPU 轻量筛选（需人工批准） |
| `configs/budget-formal.json` | `formal` | `cuda` | 单机 GPU 正式规模评估（需人工批准） |

## 产物与安全边界

- **不可覆盖产物**：每次分析占用唯一 `runs/<run-id>/`，重试与断点续跑写入追加式 `attempts/001/`、`attempts/002/`，不覆写既有文件。`manifest.json` 记录每个产物的 SHA-256 与字节大小，`state_trace.jsonl` 追加带 UTC ISO 时间戳的事件。
- **零运行期秘密泄漏**：合成主密钥、明文/密文面板与逐样本标签仅存在于数据生成与训练模块内部；`AnalysisState`、事件日志、LLM Prompt 与公开报告仅包含公开密码规范、Public KAT 与聚合指标。写入运行目录前会通过 `assert_no_runtime_secrets` 检查禁止键名。
- **轻量基础层**：`schemas/`、`storage/`、`llm/` 保持零 `torch` 依赖，确保 `check` 子命令不加载 PyTorch。
- **只读报告**：绘图与报告只读取已保存 JSON 与 SHA 清单，不重新加密、不执行模型前向、不重算指标。

## 离线测试与工程门禁

```bash
/workspace/blockcipher-structure-adaptive-nd-v3/.venv/bin/ruff check .
.venv/bin/python -m mypy
.venv/bin/python -m pytest tests/unit/test_schemas_unit.py tests/unit/test_storage_unit.py tests/unit/test_llm_unit.py -v
```

测试全程零网络、零 GPU、零真实长训练。
