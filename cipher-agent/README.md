# Cipher Agent 使用教程（创新 3：自动化分组密码神经差分分析系统）

`cipher-agent` 是基于 **LangGraph 神经符号状态机** 的自动化分组密码分析系统，完整贯通：
- **密码规范抽取与四重沙箱验真**（支持算法源码 `.py/.c/.cpp` 与论文 `.pdf`、AST 安全白名单、子进程限额、64 组可逆性 + Public KAT 逐比特核验 + 有界自动修复）
- **创新 1 自动化**：确定性单比特扰动追踪末轮位耦合拓扑 $\mathcal{P}(E)$ → 计算静态覆盖率 $\mathrm{Cov}_{k1}/\mathrm{Cov}_{k3}/\mathrm{Cov}_{k7}$ 与平均位距 $\bar d$ → 自动筛选表示并执行统一双骨干（`FlexibleUnifiedRepResNet` / `FlexibleUnifiedRepMLP`）受控验证
- **创新 2 自动化**：逐轮直接区分近随机边界扫描（定位 $r_{\mathrm{rand}}$）→ 零密钥公开逆混合探测 → 结构对齐逆剥离器（`ARXCarryLSTM`/`SPNGroupLSTM`/`GenericBitBiLSTM`）探测 → 同索引冻结两阶段 vs `sigmoid` 软门控端到端 1:5 差异化学习率融合
- **只读可视化与本地 Web 工作台**：单命令启动本地交互式分析工作台（FastAPI + SSE + React + Recharts），严守产物不可覆盖与零密钥泄漏边界。

> 研究范围限定：仅用于公开减轮分组密码、程序生成的合成密钥与合成数据的学术研究。

---

## 一、Windows / Linux 免环境便携安装包（下载即用）

项目已支持打包生成**独立便携安装包**（内置预构建前端页面、示例与配置，**无需预先安装 Python、pip、Conda、Node.js 或 Git**，无需管理员/root 权限）：

- **Windows 便携包**：`dist/cipher-agent-v0.1.0-windows-portable.zip`（解压后双击 `start-web.bat`）
- **Linux 便携包**：`dist/cipher-agent-v0.1.0-linux-portable.tar.gz`（解压后运行 `./start-web.sh`）
- **校验清单**：`dist/SHA256SUMS.txt`
- **本地重新打包命令**：
  ```bash
  python scripts/build_release.py
  ```

### 自动检测 CPU / GPU 与自由选择是否使用 GPU

- **安装阶段（双平台一致）**：首次运行启动脚本会自动检测本机 **CPU（型号与核数）** 与 **NVIDIA GPU（型号、显存、驱动版本）**：
  - 检测到 NVIDIA GPU 时，会交互提示选择：
    1. `[1]` **使用 GPU 加速**（安装 CUDA 版 PyTorch，默认，推荐训练）
    2. `[2]` **仅使用 CPU**（安装轻量 CPU 版 PyTorch，不使用 GPU）
    3. `[3]` **轻量浏览模式**（跳过 PyTorch，仅浏览结果与调用 LLM）
  - 未检测到 NVIDIA GPU 时，自动配置为轻量 CPU 模式。
  - 安装后随时可切换计算模式：Windows 双击 `switch-gpu-cpu.bat`（或 `.\start-web.ps1 -SwitchDevice`），Linux 执行 `./start-web.sh --switch-device`。
- **运行阶段（Web 工作台）**：在「新建分析」页面顶部直接展示本机 CPU 与 GPU 检测结果；当 GPU 可用时，可一键点击 **「使用 GPU」 / 「仅使用 CPU」** 为单次分析任务自由指定计算设备。

### 1. Windows 一键免环境安装与启动

- **最简方式（推荐）**：解压 `cipher-agent-v0.1.0-windows-portable.zip`（或在源码 `cipher-agent/` 目录中）后，直接双击 **`start-web.bat`**。
  - 首次运行自动下载独立版 `uv.exe` 至 `.tools\uv\`、检测 CPU/GPU 并按你的选择安装对应版 PyTorch、拉取独立 Python 3.12 创建 `.venv-win\`，就绪后自动在默认浏览器打开 `http://127.0.0.1:8765`。
  - 后续双击会直接复用 `.venv-win\` 秒启。
- **PowerShell / CMD 常用命令**：
  ```powershell
  .\start-web.ps1                                # 前台启动并自动打开浏览器
  .\start-web.ps1 -Mirror tuna                   # 使用清华 PyPI 镜像加速首次安装
  .\start-web.ps1 -Yes                           # 非交互自动安装（有 GPU 默认用 GPU）
  .\start-web.ps1 -SwitchDevice                  # 重新检测 CPU/GPU 并切换计算模式（或双击 switch-gpu-cpu.bat）
  .\start-web.ps1 -Bg                            # 后台启动并等待健康检查就绪
  .\start-web.ps1 -Status                        # 查看后台服务状态
  .\start-web.ps1 -Stop                          # 停止后台服务
  .\start-web.ps1 -InstallOnly                   # 仅完成免环境安装与自检，不启动服务
  .\start-web.ps1 -CpuOnly                       # 强制安装 CPU 版 PyTorch（不使用 GPU）
  .\start-web.ps1 -NoTorch                       # 轻量模式（跳过 PyTorch，仅浏览与 LLM 抽取）
  .\start-web.ps1 -TorchIndexUrl https://download.pytorch.org/whl/cu126  # 指定 CUDA 版本
  .\start-web.ps1 -Reinstall                     # 重建 .venv-win
  .\start-web.ps1 -Port 8766 -NoBrowser          # 指定端口且不自动开浏览器
  ```
  > 如需在 CMD 中传参，同样可直接执行 `start-web.bat -Mirror tuna` 或 `start-web.bat -Bg`。

### 2. Linux 一键免环境安装与启动

```bash
tar -xzf cipher-agent-v0.1.0-linux-portable.tar.gz
cd cipher-agent-linux
./start-web.sh
```

说明：
- **首次运行 `./start-web.sh` 无需本机已有 `uv` 或 Python 3.12**：若未检测到 `uv`，脚本自动下载独立版 `uv` 至 `.tools/uv/`，检测 CPU/GPU 并按你的选择创建 `.venv-host/`（在已有容器 `.venv/` 的环境中直接复用容器环境，不重复下载）。
- **常用命令**：
  ```bash
  ./start-web.sh                                 # 前台启动，Ctrl+C 退出
  ./start-web.sh --mirror tuna                   # 使用清华 PyPI 镜像加速首次安装（支持 tuna / aliyun / 自定义 URL）
  ./start-web.sh --yes                           # 非交互自动安装（有 GPU 默认用 GPU）
  ./start-web.sh --switch-device                 # 重新检测 CPU/GPU 并切换计算模式（GPU / CPU / 轻量）
  ./start-web.sh --bg --open                     # 后台启动并尝试打开默认浏览器
  ./start-web.sh --status                        # 查看后台服务状态与健康检查
  ./start-web.sh --stop                          # 停止后台服务
  ./start-web.sh --install-only                  # 仅完成免环境安装与自检
  ./start-web.sh --cpu-only                      # 强制安装 CPU 版 PyTorch（不使用 GPU）
  ./start-web.sh --no-torch                      # 轻量模式（跳过 PyTorch）
  ./start-web.sh --torch-index-url https://download.pytorch.org/whl/cu128  # 指定 PyTorch CUDA wheel 源
  ./start-web.sh --reinstall-host                # 重建 .venv-host
  ./start-web.sh --port 8766                     # 指定端口
  ```
- 若本机已有现成 Python 3.12 环境，也可通过 `CIPHER_AGENT_PYTHON=/path/to/python3.12 ./start-web.sh`（Windows 下为 `$env:CIPHER_AGENT_PYTHON="..."`）显式指定解释器。

启动后浏览器打开 **`http://127.0.0.1:8765`**。

---

## 二、LLM 模型、思考等级与上下文窗口配置

支持三种方式，完全不依赖 Pi（密钥仅留在本机浏览器或后端内存与子进程环境变量中，不写入运行产物）：

1. **方式 A：前端工作台直接自定义配置（默认，不依赖 Pi）**
   - 打开 Web「新建分析」页的 **「模型与推理配置」** 卡片，默认即为「自定义配置」模式，可直接填写：
     - **接口地址（Base URL）**（如 `https://api.deepseek.com/v1`、`https://api.openai.com/v1` 或任意 OpenAI 兼容中转地址）
     - **API Key**（支持显示/隐藏，可选保存在本机浏览器 `localStorage`）
     - **模型 ID** 与 **接口协议**（`openai-completions` / `openai-responses`）
     - **思考等级**（`默认 / off / minimal / low / medium / high / xhigh / max`）
     - **上下文窗口**（`64K / 128K / 256K / 512K / 1M` 或自定义 token 数）、**最大输出 Token**、**文档提取字符上限**、**采样温度**、**超时秒数**与**瞬时 5xx 重试次数**
   - 支持**保存/切换/删除多套自定义方案**，并提供「**测试接口连接**」按钮（`POST /api/v1/llm/test`）在启动任务前几秒内验证连通性。
2. **方式 B：标准 OpenAI 兼容环境变量**
   ```bash
   export CIPHER_AGENT_API_KEY="sk-..."
   export CIPHER_AGENT_BASE_URL="https://api.deepseek.com/v1"
   export CIPHER_AGENT_MODEL="deepseek-chat"
   export CIPHER_AGENT_API_TYPE="openai-completions" # 或 openai-responses
   export CIPHER_AGENT_THINKING_LEVEL="low"          # 可选: off/minimal/low/medium/high/xhigh/max
   export CIPHER_AGENT_CONTEXT_WINDOW="131072"       # 可选: 上下文窗口(tokens)
   export CIPHER_AGENT_MAX_TOKENS="16384"            # 可选: 最大输出 tokens
   export CIPHER_AGENT_MAX_SOURCE_CHARS="200000"     # 可选: 覆盖文档提取字符上限
   export CIPHER_AGENT_TEMPERATURE="0.0"             # 可选: 采样温度
   export CIPHER_AGENT_TIMEOUT_SEC="240"             # 可选: 单次请求超时(秒)
   export CIPHER_AGENT_MAX_RETRIES="3"               # 可选: 瞬时 429/5xx 指数退避重试次数
   ./start-web.sh
   ```
3. **方式 C：本机 Pi 配置（可选）**
   - 若本机存在 `~/.pi/agent/models.json`，也可在卡片顶部切换至「本机 Pi 配置（可选）」直接复用已有模型目录。

---

## 三、Web 工作台完整使用流程

打开 `http://127.0.0.1:8765` 后，左侧栏默认会列出 `runs/` 下已有的历史运行记录（例如已完成的 `live-dsflash-uknit-5080-01`、`live-dsflash-speck64-02`），可直接点击浏览或对比。发起一次新分析的完整步骤如下：

1. **进入「新建分析」标签页**：
   - 上传算法源码（`.py/.c/.cpp/.txt`）或论文 `.pdf`（必填）；
   - 上传 Public KAT `.json`（可选但强烈推荐，用于防幻觉逐比特验真）；
   - 选择预算预设：
     - `smoke`（CPU 快速联调，约 30–90 秒）
     - `screen`（GPU 中等筛选，默认开启双人工确认门禁，约 3–10 分钟）
     - `formal`（GPU 正式规模，默认开启双人工确认门禁）
   - 按需微调设备（`cpu` / `cuda:0`）、目标轮次（如 `5` 或 `7`）、输入差分（十六进制，如 `0000008080000000`）与是否启用双人工门禁。
2. **点击「预检配置（Check）」**：
   - 零副作用校验文件后缀、预算 JSON 与 LLM 接入状态，返回输入文件 SHA-256。
3. **点击「启动自动化分析」**：
   - 自动跳转到「实时监控」页，通过 SSE 实时刷新 LangGraph 8 节点状态进度条与 `state_trace.jsonl` 事件流（含 KAT 报错位点与自动修复过程）。
4. **双门禁人工审批（开启人工门禁或无 KAT 时触发）**：
   - 门禁 1（`approval_extraction`）：核对抽取出的密码规格与 KAT 校验状态后，点击「放行当前门禁」「放行全部门禁」或「拒绝并终止」；
   - 门禁 2（`approval_training`）：核对预计训练样本/周期/设备预算后点击放行，系统在新的 `attempts/002/`（或 `003/`）目录继续执行，旧 attempt 逐字节保留不覆盖。
5. **进入「结果看板」与「横向对比」**：
   - 切换不同 `attempts/` 查看历史记录与 SHA-256 Manifest 核验状态；
   - 交互查看创新 1 末轮 $\mathrm{Cov}_{k1/k3/k7}$ 表、DEV 准确率/BCE 曲线、TEST 准确率 Wilson CI 柱状图与 McNemar 检验；
   - 交互查看创新 2 逐轮近随机前沿图（标出 $r_{\mathrm{rand}}$）、零密钥逆混合、剥离器探测表与软门控融合动态/漂移曲线；
   - 一键查看或下载 `report.html`、`report.md` 及 PNG/SVG 图表；
   - 在「横向对比」页勾选多个历史运行，并排对比关键指标并叠加前沿折线图。

---

## 四、开箱即用的内置实战案例（直接上传即可分析）

我们在 `cipher-agent/examples/` 中准备了两套已通过逐比特验真的标准案例，打开 Web「新建分析」页直接选择对应文件即可测试：

### 案例 1：SPECK64/128（ARX 经典分组密码，强烈推荐）

- **算法源码**：`examples/speck64/speck64_128.py`（64-bit 分组、128-bit 密钥、27 轮、ARX `2 × 32`）
- **官方 KAT 文件**：`examples/speck64/speck64_kat.json`（含 NSA 官方 27 轮标准测试向量）
- **推荐页面参数**：
  - **快速体验（CPU，约 1 分钟）**：预算选 `smoke`、`device=cpu`、`rounds=5`、`input_diff=0000008080000000`
  - **完整科研演示（GPU，约 3–6 分钟）**：预算选 `screen`、`device=cuda:0`、`rounds=7`、`input_diff=0000008080000000`（建议调 `train_samples=32768`, `peel_epochs=15`, `fusion_epochs=8`, `max_scan_rounds=8`）
- **预期结果**：
  - 抽取与 27 轮 KAT 逐比特通过（`PASS`）；
  - 创新 1 自动探测 `2 × 32` 字网格，折叠后 $\mathrm{Cov}_{k3}$ 与 $\bar d$ 较 `R0+` 显著改善；
  - 创新 2 自动按 ARX 模加匹配 `ARXCarryLSTM` 剥离器，GPU 筛选预算下可观察到逐轮下降前沿与单轮逆剥离恢复曲线。

### 案例 2：TOY-SPN16（16-bit 轻量 SPN，纯 CPU 快速跑出全部三张图）

- **算法源码**：`examples/toy_spn16/toy_spn16.py`（16-bit 分组、16-bit 密钥、4 轮、S 盒 + 位级置换）
- **官方 KAT 文件**：`examples/toy_spn16/toy_spn16_kat.json`（2 组 4 轮标准向量）
- **推荐页面参数**：
  - 预算选 `smoke`、`device=cpu`、`rounds=2`（或留空）、`input_diff=8000`、适当将 `peel_epochs` 改为 `10`、`fusion_epochs` 改为 `4`
- **预期结果**：
  - 纯 CPU 约 30–60 秒跑完全部 8 个节点；
  - 同时点亮 **创新 1 双图 + 创新 2 前沿图 + 创新 2 逆剥离与软门控融合动态图**，适合无 GPU 环境快速体验全链路交互。

### 案例 3：直接上传真实密码论文 PDF

- 可直接将仓库 `papers/算法/` 中的真实学术论文 PDF（例如 `MSX Lightweight Block Ciphers.pdf` 或 `uKNIT（轻量级算法设计）.pdf`）拖入「新建分析」上传区。
- 系统会自动按页相关性筛选论文的摘要、规格定义、S 盒/线性层附录表并跳过参考文献页；若论文未在正文提供 KAT 向量，系统会自动标记 `UNVERIFIED_NO_KAT` 并在 `approval_extraction` 门禁暂停等待人工确认。

---

## 五、CLI 命令行用法

除 Web 工作台外，所有能力均可通过统一 CLI 调用（`check` 严格不导入 `torch`/`fastapi`/`uvicorn`，不联网，不写文件）：

```bash
# 1. 无副作用预检
.venv/bin/cipher-agent check \
  --input examples/speck64/speck64_128.py \
  --budget configs/budget-smoke.json

# 2. 启动完整分析（加 --auto-approve 跳过人工门禁；可按需指定模型/思考等级/上下文窗口）
OPENBLAS_NUM_THREADS=1 .venv/bin/cipher-agent analyze \
  --input examples/speck64/speck64_128.py \
  --kat-file examples/speck64/speck64_kat.json \
  --budget configs/budget-smoke.json \
  --root runs \
  --run-id demo-speck64-01 \
  --model deepseek-flash \
  --thinking-level low \
  --context-window 1048576 \
  --max-tokens 32000 \
  --rounds 5 \
  --input-diff 0000008080000000 \
  --auto-approve

# 3. 人工审批恢复（--approve 放行当前门禁，--approve-all 放行全部，不传则拒绝）
.venv/bin/cipher-agent resume --root runs --run-id demo-speck64-01 --approve

# 4. 只读重渲染离线报告与图表
.venv/bin/cipher-agent report --root runs --run-id demo-speck64-01

# 5. 启动本地 Web 服务
OPENBLAS_NUM_THREADS=1 .venv/bin/cipher-agent web --root runs --host 127.0.0.1 --port 8765
```

---

## 六、常见问题排查

| 现象 | 原因与处理 |
|---|---|
| 宿主机首次安装下载较慢或无法直连 PyPI | Linux 加 `--mirror tuna`（或 `--mirror aliyun`）；Windows 执行 `.\start-web.ps1 -Mirror tuna`；也可设置 `UV_PYTHON_INSTALL_MIRROR` 加速独立 Python 3.12 下载。 |
| Windows 双击 `start-web.bat` 提示 PowerShell 执行策略受限 | `start-web.bat` 已内置 `-ExecutionPolicy Bypass`；若直接运行 `.ps1` 被拦截，改用双击 `start-web.bat` 或执行 `powershell -ExecutionPolicy Bypass -File .\start-web.ps1`。 |
| 宿主机运行 `./start-web.sh` 报找不到 `.venv/bin/python` | 容器内 `.venv` 软链指向容器路径；在宿主机直接运行 `./start-web.sh` 会自动建 `.venv-host/`，必要时可执行 `./start-web.sh --reinstall-host` 或传 `CIPHER_AGENT_PYTHON`。 |
| 提交任务返回 `409 Conflict` | 当前已有活跃分析任务在运行（单卡并发锁保护），或 `run_id` 已存在（产物不可覆盖规则）；等待当前任务结束或更换新的 `run_id`。 |
| 容器内运行提示 `OpenBLAS pthread_create failed` | 共享容器线程上限较低；`start-web.sh` 已默认设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，手工跑 CLI/pytest 时同样加该环境变量即可。 |
| 任务停在 `approval_extraction` 门禁 | 预算开启了 `require_human_approval=true` 或论文未提供 KAT（`UNVERIFIED_NO_KAT`）；在 Web 实时监控页点击审批按钮或执行 `cipher-agent resume --approve`。 |

---

## 七、开发者质量门禁

```bash
cd cipher-agent
/workspace/blockcipher-structure-adaptive-nd-v3/.venv/bin/ruff check .
.venv/bin/python -m mypy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q
cd frontend && npm run typecheck && RAYON_NUM_THREADS=4 npm run build
```
