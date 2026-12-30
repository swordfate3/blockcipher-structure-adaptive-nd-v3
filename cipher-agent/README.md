# Cipher Agent 一键使用指南

> 免安装 Python / Conda / Node.js，解压后 **3 步直接出结果**。除填一次大模型 API 外，其余参数均已设好默认值，无需配置。

---

## 三步上手（普通用户只看这里）

### 第 1 步：一键启动

- **Windows**：解压 `cipher-agent-v0.1.0-windows-portable.zip`，直接双击 **`start-web.bat`**。
- **Linux**：解压 `cipher-agent-v0.1.0-linux-portable.tar.gz`，在目录里运行：
  ```bash
  ./start-web.sh --open
  ```
  > 国内下载慢时加镜像加速：Windows 在终端跑 `.\start-web.bat -Mirror tuna`，Linux 跑 `./start-web.sh --mirror tuna --open`。

首次启动会自动把运行环境安装到当前文件夹内（不改动系统环境），有 NVIDIA 显卡时直接按回车默认启用 GPU，完成后自动打开页面：**`http://127.0.0.1:8765`**。

### 第 2 步：配置模型（只填 3 项，自动记住）

进入页面后，在 **「模型与推理配置」** 中填写你的大模型接口：
1. **接口地址（Base URL）**：例如 `https://api.deepseek.com/v1` 或任意 OpenAI 兼容地址；
2. **API Key**：你的密钥（仅存在本机浏览器，不上传也不写入运行文件）；
3. **模型 ID**：例如 `deepseek-chat` 或你使用的模型名。

填完点一下 **「测试接口连接」**，显示成功即可，后续再打开无需重填。

### 第 3 步：上传文件，点击「启动自动化分析」

1. 把密码论文 **`.pdf`**（或算法代码 `.py/.c/.cpp`）拖进上传框；
   - 如果手头有测试向量 `.json` 可一并拖入（没有也可直接留空）；
2. **下面所有选项保持默认不动**（默认自动选结构、自动找差分、自动跑创新 1 + 创新 2）；
3. 点击 **「启动自动化分析」**，页面会自动跳转到进度页，完成后直接在「结果看板」查看选定的结构、准确率曲线与可下载报告。

---

## 1 分钟试跑（内置示例）

第一次想快速确认环境正常，直接上传解压目录里自带的示例即可：
- 算法文件：`examples/speck64/speck64_128.py`
- 测试向量（可选）：`examples/speck64/speck64_kat.json`
- 其他保持默认，直接点 **「启动自动化分析」**，约 1 分钟即可看到完整结果和图表。

---

## 常见 3 个小操作（按需查看）

- **只想跑创新 1 或只跑创新 2**：在「新建分析」页点一下对应的范围卡片即可（`创新 1 + 创新 2` / `仅运行创新 1` / `仅运行创新 2`）。
- **临时改用 CPU 或 GPU**：在「新建分析」页顶部直接点 **「使用 GPU」 / 「仅使用 CPU」** 切换；如果首次装成了 CPU 版想改装 GPU 版，Windows 双击 `switch-gpu-cpu.bat`，Linux 运行 `./start-web.sh --switch-device`。
- **更新版本后重启**：如果此前在后台启动过服务，先执行停止再启动（Linux：`./start-web.sh --stop && ./start-web.sh --bg --open`；Windows：`.\start-web.ps1 -Stop; .\start-web.ps1 -Bg`），浏览器按 `Ctrl+Shift+R` 刷新。

---

<details>
<summary><strong>进阶说明（可选：后台命令、环境变量、CLI、数据目录与排查，普通用户可不看）</strong></summary>

### 1. 启动脚本常用参数

- **Windows（PowerShell / CMD）**：
  ```powershell
  .\start-web.ps1 -Bg                # 后台启动
  .\start-web.ps1 -Status            # 查看服务状态
  .\start-web.ps1 -Stop              # 停止后台服务
  .\start-web.ps1 -Mirror tuna       # 使用清华镜像加速首次安装
  .\start-web.ps1 -CpuOnly           # 强制仅装 CPU 版 PyTorch
  .\start-web.ps1 -NoTorch           # 轻量模式（跳过 PyTorch，仅看历史结果与调 LLM）
  .\start-web.ps1 -Reinstall         # 重建本地运行环境
  .\start-web.ps1 -Port 8766         # 修改监听端口
  ```
- **Linux**：
  ```bash
  ./start-web.sh --bg --open         # 后台启动并打开浏览器
  ./start-web.sh --status            # 查看服务状态
  ./start-web.sh --stop              # 停止后台服务
  ./start-web.sh --mirror tuna       # 使用清华镜像加速首次安装
  ./start-web.sh --cpu-only          # 强制仅装 CPU 版 PyTorch
  ./start-web.sh --no-torch          # 轻量模式（跳过 PyTorch）
  ./start-web.sh --reinstall-host    # 重建本地运行环境
  ./start-web.sh --port 8766         # 修改监听端口
  ```

### 2. 高级参数与预算档位

- 预算预设：`smoke`（快速体验，默认，CPU 约 1 分钟）、`screen`（中等筛选，GPU 约 3–10 分钟）、`formal`（正式实验预设，默认 16,384 训练样本 / 20 epochs / 3 次固定密钥重复，可在高级参数继续上调样本规模）。
- 「新建分析」页的「高级参数微调」默认折叠，仅在需要手动指定轮次、固定输入差分、调整样本量/epochs、切换抽取引擎（默认 `pi_sdk`，备选 `auto`/`langchain`）或开启双人工门禁时再展开。

### 3. 内置示例清单

| 示例 | 文件路径 | 说明 |
|---|---|---|
| SPECK64/128 | `examples/speck64/speck64_128.py` + `speck64_kat.json` | 经典 ARX，带 27 轮 NSA 官方 KAT，适合快速体验与 GPU 演示 |
| TOY-SPN16 | `examples/toy_spn16/toy_spn16.py` + `toy_spn16_kat.json` | 16-bit 轻量 SPN，纯 CPU 约 1 分钟点亮创新 1 与创新 2 全部图表 |
| RoadRunneR-128 | `examples/roadrunner128_verified.py` | 冷门重型 Feistel 验证参考实现（3/3 官方附录 B KAT 通过） |

### 4. CLI 命令行与环境变量（面向脚本自动化）

> 说明：便携包首次启动后会在当前目录生成 `.venv-host`（Linux）或 `.venv-win`（Windows），下面以 Linux 便携包路径为例；Windows 下将 `.venv-host/bin/python` 替换为 `.venv-win\Scripts\python.exe` 并设置 `PYTHONPATH=src` 即可。

```bash
# 可选通过环境变量预设模型（不配则直接在网页里填）
export CIPHER_AGENT_API_KEY="sk-..."
export CIPHER_AGENT_BASE_URL="https://api.deepseek.com/v1"
export CIPHER_AGENT_MODEL="deepseek-chat"

# 预检（零副作用，不写文件）
PYTHONPATH=src .venv-host/bin/python -m cipher_agent check \
  --input examples/speck64/speck64_128.py \
  --budget configs/budget-smoke.json

# 一条命令启动分析（--scope 支持 both / innovation1 / innovation2；--extractor 默认 pi_sdk）
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src .venv-host/bin/python -m cipher_agent analyze \
  --input examples/speck64/speck64_128.py \
  --kat-file examples/speck64/speck64_kat.json \
  --budget configs/budget-smoke.json \
  --root runs \
  --run-id demo-speck64-01 \
  --scope both \
  --auto-approve

# 审批断点恢复 / 离线重渲染报告
PYTHONPATH=src .venv-host/bin/python -m cipher_agent resume --root runs --run-id demo-speck64-01 --approve
PYTHONPATH=src .venv-host/bin/python -m cipher_agent report --root runs --run-id demo-speck64-01
```

### 5. 数据存放位置与备份

所有运行记录均保存在本目录 `runs/<run_id>/` 下（含断点 `checkpoints.sqlite`、不可覆盖产物 `attempts/`、SHA-256 校验清单 `manifest.json` 与事件日志 `state_trace.jsonl`），备份或迁移直接拷贝 `runs/` 文件夹即可。API Key 仅留在浏览器 `localStorage`，不写入任何产物文件。

### 6. 常见问题排查

| 现象 | 处理方法 |
|---|---|
| 首次安装下载慢 | 加镜像参数：Linux `./start-web.sh --mirror tuna`，Windows `.\start-web.bat -Mirror tuna`。 |
| Windows 提示 PowerShell 执行策略受限 | 双击 `start-web.bat`（已内置绕过策略参数），避免直接右键运行 `.ps1`。 |
| 提交任务报 `409 Conflict` | 当前已有任务在运行（单卡互斥锁）或 `run_id` 重名，等当前任务完成或换一个运行 ID。 |
| 任务停在人工审批门禁 | 论文未附 KAT 或开启了审批门禁；在「实时监控」页核对后点放行即可继续。 |
| 创新 2 剥离显示 `未通过 (k=0)` | 样本预算较小或末轮非线性过强（如 Feistel $F$ 支路未达 55% 门禁）触发防误报止步，属正常安全保护。 |

### 7. 源码开发环境验证与重新打包（仅源码仓库）

```bash
# 在源码仓库 cipher-agent/ 目录下（已安装 dev 依赖）执行
ruff check .
python -m mypy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q
cd frontend && npm run typecheck && RAYON_NUM_THREADS=4 npm run build
cd .. && python scripts/build_release.py
```

</details>
