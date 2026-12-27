# Cipher Agent 本地交互式分析工作台设计规范

- **日期**：2026-12-27
- **分支与工作树**：`feat/innovation3-langchain-agent`（隔离工作树 `.worktrees/innovation3-agent`）
- **状态**：已批准（2026-12-27；已获用户批准本地交互式分析工作台方案、Web 依赖安装及分阶段子代理实施）
- **关联后端规范**：`docs/superpowers/specs/2026-12-25-innovation3-langchain-agent-design.md`

---

## 1. 目标与边界

### 1.1 目标（Goals）

为已有 `cipher-agent/` 提供单命令启动的本地交互式分析工作台（`python -B -m cipher_agent web`），支持论文答辩演示与日常本地实验管理：
1. **新建分析任务**：上传密码论文 PDF 或 `.py`/`.c`/`.cpp`/`.txt` 源码及可选 KAT JSON；选择预算预设（`smoke`/`screen`/`formal`）或微调关键参数（设备 `cpu`/`cuda:0`、样本量、周期、是否启用等参 MLP、是否开启双人工门禁、可选目标轮次 `--rounds` 与输入差分 `--input-diff`）；先做无副作用 `check` 预检再发起任务。
2. **实时运行监控与双门禁审批**：展示 LangGraph 8 节点状态流转图与 `state_trace.jsonl` 实时 SSE 事件流（完整呈现 KAT 失败差异与自动修复过程）；当任务停在 `approval_extraction` 或 `approval_training` 中断门禁时，展示验真摘要/预算清单并提供「放行当前门禁」「放行全部」「拒绝终止」按钮直接驱动 `resume`。
3. **只读结果与交互图表看板**：严格只读 `verified_cipher.json`、`topology_diagnosis.json`、`innovation1_result.json`、`innovation2_result.json`、`manifest.json`（绝不重跑加密、模型前向或重算指标），交互展示：
   - 密码规格与四重沙箱/KAT 核验卡片；
   - 创新 1 末轮位耦合摘要、$\mathrm{Cov}_{k1/k3/k7}/\bar d$ 对比表、各臂随 epoch 准确率/BCE 交互折线图与 TEST 准确率 Wilson CI 对比图；
   - 创新 2 逐轮近随机前沿扫描曲线（标出 $r_{\mathrm{rand}}$）、零密钥逆混合探测、剥离器探测表、冻结 vs 软门控端到端融合曲线与剥离精度漂移曲线；
   - 一键查看/下载已生成的 PNG、SVG、Markdown 与自包含 HTML 报告。
4. **历史运行管理**：启动即可直接加载 `cipher-agent/runs/` 下全部历史运行记录（包括已完成的 `live-dsflash-speck64-02`、`live-dsflash-uknit-5080-01`），支持查看多 `attempts/` 不可覆盖历史、SHA-256 清单验证状态与跨运行横向对比。

### 1.2 非目标与安全约束（Non-Goals & Security）

- **仅本地回环访问**：默认强制绑定 `127.0.0.1`（拒绝 `0.0.0.0` 除非显式传 `--allow-non-local` 警告开关，默认文档和 CLI 不开放公网）。
- **零密钥下发**：`CIPHER_AGENT_API_KEY` 与本机 Pi `subopenai/deepseek-flash` 配置（默认读取 `~/.pi/agent/models.json` 或 `CIPHER_AGENT_PI_MODELS_PATH` 的 `providers.subopenai.{apiKey,baseUrl}`，仅当表单 `use_pi_ds_flash=true` 时注入子进程环境变量；缺失时返回 `400`；未勾选时使用已有 `CIPHER_AGENT_*` 环境变量）严格留在后端内存，API 只返回布尔值 `llm_configured: true/false` 与非敏感 `model`/`base_url` 展示，且所有错误响应、日志与 SSE 输出均对已知 API Key 字符串做脱敏替换。（注：论文原文公开的 Public KAT 向量位于 `verified_cipher.json`，属于公开规范数据，与运行期合成主密钥及明文/密文样本严格隔离。）
- **隔离边界**：不修改 `cipher-lab/` 源码，不修改根目录 `.venv`；新增 Python Web 依赖仅装入 `cipher-agent/.venv`，并将 `cipher-agent` 以可编辑方式注册进 `cipher-agent/.venv`（同时子进程显式使用 `sys.executable` 并注入 `PYTHONPATH` 指向 `cipher-agent/src`）；前端源码独立放在 `cipher-agent/frontend/`，构建产物输出到 `cipher-agent/src/cipher_agent/web/static/` 由 FastAPI 单进程提供。
- **路径穿越与不可覆盖防护**：所有 `run_id` 经严格正则 `[A-Za-z0-9][A-Za-z0-9_-]{0,63}` 校验，下载接口严格校验目标文件在 `run_dir.resolve()` 范围内且后缀位于白名单；网页上传文件清洗文件名（仅取 basename 并校验后缀白名单）后暂存于 `runs_root` 之外的独立 staging 目录（默认 `runs_root.parent / ".web_staging" / "<run_id>-<nonce>"`），再通过 `analyze --input <staged_path>` 传入，确保 `RunStore.claim(runs_root, run_id)` 独占创建 `runs/<run-id>/` 无目录冲突、不覆盖历史 `attempts/<n>/`。
- **只读 SQLite 检查点查询**：只读 GET 接口严禁调用会执行 WAL/DDL 的 `open_sqlite_checkpointer`；读取 `checkpoints.sqlite` 前先检查文件存在性，以只读 URI（`file:...?mode=ro` + 短超时）查询 `__interrupt__` 挂起门禁，缺失文件或锁竞争时优雅降级不写库、不抛 500。
- **进程管理与单任务并发保护**：本地单卡 GPU 默认限制同时最多 1 个活跃运行中的分析任务（冲突返回 `409 Conflict`）；除内存锁外维护 `runs_root / ".active_job.json"` 记录活跃 PID，启动/查询时自动探活清理过期锁，并在子进程启动失败、退出及服务关闭 lifespan 钩子中可靠释放锁，防止重启残留或锁泄漏。

---

## 2. 架构方案

### 2.1 技术栈选型

- **后端 Web 层（`cipher-agent/src/cipher_agent/web/`）**：`FastAPI` + `Uvicorn` + `python-multipart`。
  - 复用 `cipher-agent` 现有全部 Pydantic v2 Schema、只读 `RunStore`、SQLite checkpoint 状态查询与 CLI 执行子进程。
  - CLI `check` 依然严守零 `torch` / 零 `fastapi` 顶层导入；`web` 子命令按需延迟导入 `uvicorn` 与 `cipher_agent.web.app`。
- **前端 SPA（`cipher-agent/frontend/`）**：`React 19` + `TypeScript` + `Vite` + `Recharts`（纯 React 矢量交互图表库，体量适中、与 SVG/科研折线/误差棒/柱状图契合度高，无 CDN 外部依赖，完全离线可用！）+ `lucide-react` 图标。
  - 界面美学：学术科研工作台风格（浅色高对比度实验室仪表盘，清晰层级、等宽数字 `tabular-nums` 呈现准确率/BCE/SHA-256、左侧固定导航与历史运行列表、右侧主工作区切换「新建分析」「实时运行与门禁」「结果与图表看板」）。
  - 生产构建产物输出到 `cipher-agent/src/cipher_agent/web/static/`，由 FastAPI 自动挂载；用户仅需运行一条命令 `cipher-agent web --root runs --port 8765` 即可直接访问 `http://127.0.0.1:8765/`。

### 2.2 HTTP API 与 SSE 契约（`/api/v1/...`）

| 方法与路径 | 职责 | 关键输入 / 输出 |
|---|---|---|
| `GET /api/v1/health` | 服务与环境状态 | `ok`, `runs_root`, `llm_configured`, `llm_model`, `cuda_available`, `gpu_name`, `active_run_id`, `presets` |
| `GET /api/v1/presets` | 获取三档预设预算 JSON | `smoke`, `screen`, `formal` 完整 `BudgetPolicy` 对象 |
| `GET /api/v1/runs` | 列出 `runs_root` 下所有运行摘要 | 按时间倒序返回 `run_id`, `status`, `cipher_name`, `attempts_count`, `has_innovation1`, `has_innovation2`, `interrupted`, `pending_gate`, `manifest_valid`, `created_at` |
| `GET /api/v1/runs/{run_id}` | 获取单次运行完整只读详情 | `run_id`, `status`, `interrupted`, `pending_interrupt`, `attempts`, `budget`, `verified_cipher`, `topology_diagnosis`, `innovation1_result`, `innovation2_result`, `manifest_valid`, `report_files`, `active_process` |
| `GET /api/v1/runs/{run_id}/events` | 历史事件列表 | 解析 `state_trace.jsonl` 返回事件数组 |
| `GET /api/v1/runs/{run_id}/stream` | **SSE 实时事件流** | 推送 `event`（新追加的 `state_trace.jsonl` 行）、`status`（状态/门禁变化）、`heartbeat`；任务进入终态或中断门禁时推送完并保持/优雅关闭 |
| `POST /api/v1/check` | 无副作用预检（仅 multipart 上传 + 预设名或预算 JSON） | 拒绝客户端服务器路径；在临时目录或内存中校验上传后缀与 `BudgetPolicy`，确保 `runs_root` 零新增且清理临时文件 |
| `POST /api/v1/runs` | 创建并启动新分析任务（multipart） | 表单接收 `input_file`（必填）、`kat_file`（可选）、`run_id`（合法且未存在，否则 400/409）、`budget_json`、`rounds`、`input_diff`、`auto_approve`、`use_pi_ds_flash`；清洗文件名写入 `runs_root` 外部 `.web_staging/` 后，以 `sys.executable -B -m cipher_agent analyze ...` 拉起独立子进程，返回 `202 Accepted` |
| `POST /api/v1/runs/{run_id}/resume` | 门禁审批恢复 | JSON `{ "action": "approve" \| "approve_all" \| "reject" }`；映射到 `cipher_agent resume`（`approve`→`--approve`、`approve_all`→`--approve-all`、`reject`→不传审批标志），返回 `202 Accepted` |
| `POST /api/v1/runs/{run_id}/report` | 只读重渲染报告与图表 | 触发 `render_report` 返回最新产物路径清单 |
| `GET /api/v1/runs/{run_id}/artifacts/{rel_path:path}` | 安全只读下载产物 | 严格限制在 `run_dir` 内且仅允许白名单后缀（`.png`, `.svg`, `.html`, `.md`, `.json`, `.jsonl`, `.py`） |

---

## 3. 子代理串行推进规划（遵守全局 AGENTS.md）

写入代理严格串行且文件边界隔离：
1. **Stage W1（后端 Web 服务 + CLI `web` + 完整单元测试）**：`general-purpose`（`subopenai/deepseek-flash:high`）
   - 独占文件：`cipher-agent/src/cipher_agent/web/`、`cipher-agent/src/cipher_agent/cli.py`（仅新增 `web` 子命令）、`cipher-agent/tests/unit/test_web_api_unit.py`。
   - 验收：`ruff check .`、`mypy --strict`、`pytest` 全绿（含 `TestClient` 覆盖所有端点、路径穿越拦截、并发 409 锁、零密钥泄漏、SSE 流、门禁恢复与 `check` 仍零 torch/fastapi 导入）。
2. **Stage W2（React + TypeScript + Vite 前端工作台与静态打包）**：`general-purpose`（`subopenai/deepseek-flash:high` / `subopencode/deepseek-flash:high`）
   - 独占文件：`cipher-agent/frontend/`（含 `package.json`, `tsconfig.json`, `vite.config.ts`, `src/**`），构建产物输出至 `cipher-agent/src/cipher_agent/web/static/`（`.gitignore` 忽略 `frontend/node_modules/`）。
   - 验收：`npm run typecheck`、`npm run build` 0 错误，构建静态包完整可被 FastAPI 托管。
3. **Stage W3（独立只读代码审查）**：`code-review`（按全局表独立新会话审查全量 Web 前后端 diff + 安全/只读/路径穿越边界），问题项回原实现子代理 `resume` 修复。
4. **Stage W4（主控现场联调与 HTTP 实测验证）**：主控实启 `127.0.0.1` 本地服务，用真实 HTTP 请求核验主页 HTML、`/api/v1/health`、`/api/v1/runs`（读取真实 `live-dsflash-speck64-02` 与 `live-dsflash-uknit-5080-01` 详情与图表下载）及 `pytest` 全量通过。
