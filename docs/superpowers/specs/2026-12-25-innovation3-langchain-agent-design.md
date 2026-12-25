# 创新 3：基于 LangGraph 神经符号状态机的分组密码自动化神经差分分析 Agent 设计规范

- **日期**：2026-12-25
- **分支与工作树**：`feat/innovation3-langchain-agent`（基于 `main` 提交 `9baadad`，隔离工作树 `.worktrees/innovation3-agent`）
- **独立项目目录**：`cipher-agent/`（位于仓库根目录，与现有 `cipher-lab/` 并列）
- **状态**：已批准（2026-12-25；已批准独立 `cipher-agent/.venv` 依赖安装、设计提交与子代理分阶段推进；输入默认覆盖可提取文本 PDF + 可选 OCR 挂钩，源码支持 Python 及 C/C++ 自动转译校验）

---

## 1. 背景与核心目标

### 1.1 问题背景与动机

现有工作已完成两项核心研究：
- **创新 1（结构适配与静态预测）**：通过 7 种跨家族分组密码的 68 组双骨干受控实验，确立了“末轮公开细粒度位耦合拓扑 $\mathcal{P}(E)$ 决定 1D-ResNet 表示适配性”的规律，提出零训练参数的静态感受野覆盖率指标 $\mathrm{Cov}_{k1}/\mathrm{Cov}_{k3}$ 与平均位距 $\bar d$，并总结了面向新分组密码的输入表示构造指南（`R1` 位重排、`R2` 字折叠、`R2_rot` 零密钥公开逆移位折叠、`R3` 无钥一轮派生差分）。
- **创新 2（边界标定与单轮逆剥离融合）**：建立了直接神经差分区分的近随机边界标定协议、固定合成密钥下的正向状态预测边界评测，以及密文侧结构对齐单轮神经逆剥离（如 ARX 借位链 `InverseSpeckLSTM`、SPN 逆列混合 `InverseSkinnyLSTM`）配合 `sigmoid` 软门控与 1:5 差异化学习率端到端微调的方法，并对照验证了零密钥公开逆混合子空间（如 SKINNY `public-unmix-r8`）与训练期辅助监督负对照。

当前两项创新的瓶颈在于：**每接入一个新分组密码，仍需研究者手工阅读论文或源码、手推末轮耦合位对与移位参数、手工编写表示编码与实验配置、逐阶段启动训练并手动整理准确率变化曲线**。

### 1.2 核心目标（Goals）

构建独立的自动化分析系统 `cipher-agent/`，使用户仅需提供**新分组密码的 PDF 论文或算法源码**（配合显式预算上限），系统自动完成以下端到端闭环：
1. **算法规范抽取与确定性验真**：从 PDF 论文或源码提取结构化密码描述（`CipherSpecIR`）与可执行轮函数实现，通过沙箱安全检查、加解密可逆性校验与论文测试向量（KAT）自动核验；失败时在有界次数内自动定位修复。
2. **创新 1 全自动末轮分析与表示验证**：基于校验通过的末轮函数，由**确定性位依赖追踪器**实测真实末轮位耦合对 $\mathcal{P}(E)$、检测位重排/字网格/循环移位偏移/无钥派生特征，由 LLM 映射为参数化候选表示，经确定性工具计算 $\mathrm{Cov}_{k1}/\mathrm{Cov}_{k3}/\bar d$ 排序筛选，自动生成受控配置并执行 `R0+` 基线与最优候选表示（及可选等参数 MLP 对照）的训练验证，输出**创新 1 准确率变化图**。
3. **创新 2 全自动边界扫描、逆剥离决策与软门控融合**：复用同一验真密码算法，自动执行逐轮近随机边界扫描以定位 $r_{\mathrm{rand}}$，在 $r_{\mathrm{rand}}$ 处自动探测无密钥公开逆混合子空间及密文侧逆剥离可行轮数（优先 $k=1$，受控探测 $k\le k_{\max}$），按末轮结构匹配结构对齐逆剥离器，运行受控四臂/融合对照实验，输出**创新 2 跨轮边界与方案对比准确率变化图**。
4. **证据绑定汇总交付**：汇总全部只读产物（`run.json`、校验 SHA、$\mathrm{Cov}_k$ 诊断表、准确率变化图），自动生成可追溯的 `report.md` 与 `report.html`。

### 1.3 非目标与反目标（Non-Goals & Anti-Goals）

- **非目标**：
  - 不修改或破坏现有 `cipher-lab/` 的任何历史插件、配置或已保存实验结果。
  - 不追求通用网页问答聊天机器人，聚焦受控科研分析闭环与 CLI/可编程入口（后续如需 Web 界面可在外层薄封装）。
  - 不对完整轮商业密码开展现实系统攻击或未知密钥恢复声明；所有实验结论严格限定在公开减轮算法、合成密钥、给定差分与预算范围内。
- **反目标（出现即视为设计失败）**：
  - **幻觉污染科学实验**：LLM 编造或错算 $\mathcal{P}(E)$、$\mathrm{Cov}_k$、准确率数值，或在未通过密码正确性校验时启动 GPU 训练。
  - **实验秘密泄漏**：实验运行期生成的合成主密钥、明文/密文训练与测试面板、原始逐样本标签严禁进入 LLM 上下文、Prompt、日志或公开报告。（注：论文原文中公开的标准测试向量 Public KAT 属于公开规范数据，允许在抽取阶段供 LLM 识别提取以做正确性校验，与运行期合成秘密严格隔离。）
  - **无界资源消耗**：Agent 在模型准确率停留在 50% 时自主无限重试、扩轮或超额消耗 GPU/API 预算。
  - **破坏产物不可变性**：覆盖已有 `run-id` 或已有 attempt 目录，或在生成报告时重跑模型前向与重算指标。

---

## 2. 约束条件

1. **项目与协作约束**：遵守仓库根目录 `AGENTS.md` 与 `cipher-lab/AGENTS.md`——正式训练、GPU、SSH、依赖安装、Git 提交与推送必须经过明确授权边界；所有代码变更按范围通过 `ruff`、`mypy --strict`、`pytest` 与干净源码 CLI 验证。
2. **环境现状与隔离策略**：
   - 本地环境：Python 3.12.16、`uv`、PyTorch 2.14.1+cu130、本地 NVIDIA GeForce RTX 5080（16 GiB 显存）。
   - 现有根目录 `.venv` 仅含 `torch`、`numpy`、`pytest`、`ruff` 等基础包，**未安装** `langchain-core`、`langgraph`、`langgraph-checkpoint-sqlite`、`langchain-openai`、`pydantic`、`pymupdf`/`pypdf`、`matplotlib`。
   - **环境隔离决策（设计方建议）**：在 `cipher-agent/.venv` 中建立独立虚拟环境（获批后安装依赖），不修改根 `.venv` 或 `cipher-lab/pyproject.toml`。
   - **与 `cipher-lab/` 边界决策（设计方建议）**：`cipher-agent/` 独立实现广义参数化编码器、广义双骨干、结构化逆剥离器与状态机编排，不耦合 `cipher-lab` 历史硬编码任务白名单；仅在回归基准测试中以只读方式引用 `cipher-lab` 已知密码算法与论文第 3/4/5 章指标口径（$\mathrm{Cov}_k$ 公式、Wilson CI、McNemar 检验）作为精确对齐基准。
   - 现有环境变量未预设 OpenAI/DeepSeek API Key；模型接入须通过标准环境变量配置（OpenAI 兼容接口）并支持离线 `FakeChatModel` 测试。
3. **跨机兼容约束**：默认支持本机 GPU/CPU 执行，同时在执行层保留可插拔 `ExecutionBackend` 抽象，便于后续对接远端 Windows GPU 机（Git 同步 + 异步回收 `run.json`）。

---

## 3. 架构方案对比与选型结论

设计前直接排除“单一自由 ReAct Agent + 原始 Shell 执行”方案，因其无法防住 1-bit 密码实现错误、无法约束重试预算且缺乏断点恢复与消融可复现性。经对比以下三套方案，用户已选定**方案 A**：

| 方案 | 核心机制 | 主要优势 | 主要代价 | 选型结果 |
|---|---|---|---|---|
| **方案 A：LangGraph 确定性状态机 + 神经符号混合工具链** | 用 `StateGraph` 固化科研阶段与有界条件回路，LLM 负责抽取/假设/文字总结，确定性工具负责 KAT 验真、位耦合实测、$\mathrm{Cov}_k$ 计算、预算门禁与出图；SQLite Checkpointer 持久化 | 复现性最高、防幻觉最强、天然支持长训练断点续接与论文消融评测、与 `cipher-lab` 纪律完全一致 | 需抽象通用 `CipherSpecIR`、参数化表示构造器与广义逆剥离模板 | **已选定** |
| **方案 B：LangGraph Supervisor 多智能体协作** | Supervisor 动态协调 4 个专家子 Agent（解析/创新1/创新2/报告） | 角色叙事贴合多智能体范式，非标准密码重规划较灵活 | 上下文重复传递成本高、动态路由轨迹非确定性、复现与调试难度大 | 不采用 |
| **方案 C：轻量 LangChain 静态规划器 + 独立批处理流水线** | LLM 离线生成静态 DAG 配置，下层无 LLM 批跑 | 跨机解耦最简单、LLM 不常驻 | 中间环节（边界探测后动态选剥离轮数与方案）退化为硬编码规则，智能化深度不足 | 不采用（将其执行解耦思想吸收进方案 A 的 `ExecutionBackend`） |

---

## 4. 系统详细架构（方案 A）

### 4.1 目录布局（独立文件夹 `cipher-agent/`）

```text
cipher-agent/
├── AGENTS.md                        # cipher-agent 模块开发与安全边界说明
├── README.md                        # 使用方式、环境变量、预算与离线测试说明
├── pyproject.toml                   # 独立依赖声明、ruff/mypy/pytest 严格配置
├── configs/
│   ├── budget-smoke.json            # CPU 快速合成/工程联调预算配置
│   ├── budget-screen.json           # 单机 GPU 轻量筛选预算配置
│   └── budget-formal.json           # 单机 GPU 正式评估预算配置
├── src/cipher_agent/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                       # 统一 CLI: check / analyze / resume / report
│   ├── schemas/                     # 全部严格 Pydantic v2 数据契约（无 torch 依赖）
│   │   ├── cipher_spec.py           # CipherSpecIR, KatVector, WordLayout, FinalRoundSpec
│   │   ├── representation.py        # RepresentationSpec, TopologyDiagnosis, CovScore
│   │   ├── experiment.py            # BudgetPolicy, Innovation1Plan/Result, Innovation2Plan/Result
│   │   └── state.py                 # AnalysisState (LangGraph 全局状态 TypedDict/Pydantic)
│   ├── storage/
│   │   ├── run_store.py             # 唯一不可覆盖 RunStore、SHA-256 清单、事件日志
│   │   └── checkpoint.py            # SQLite Checkpointer 封装与断点恢复校验
│   ├── llm/
│   │   ├── client.py                # ChatOpenAI 兼容工厂 + 严格调用次数/token 计数护栏
│   │   └── fake.py                  # 离线确定性 FakeChatModel（用于单元测试与无网 smoke）
│   ├── extraction/
│   │   ├── pdf_reader.py            # PDF 文本/表格提取（pymupdf/pypdf 可插拔）与源码读取
│   │   ├── prompts.py               # 密码规范抽取与 KAT 差异修复结构化 Prompt
│   │   ├── codegen.py               # LLM 结构化抽取 CipherSpecIR + 生成受控轮函数代码
│   │   └── sandbox.py               # AST 安全门禁 + 隔离进程执行 + 可逆性/KAT/雪崩校验
│   ├── topology/
│   │   ├── tracer.py                # 确定性末轮位依赖追踪器：实测 P(E) 与循环移位检测
│   │   ├── derived_check.py         # 确定性密钥抵消检测（验证 Feistel/通用派生特征 D 是否键无关）
│   │   ├── metrics.py               # 零参数静态指标 Cov_k1 / Cov_k3 / Cov_k7 与平均位距 d_bar
│   │   └── planner.py               # 结合实测拓扑与 LLM 建议合成候选 RepresentationSpec 并排序
│   ├── innovation1/
│   │   ├── encoder.py               # ParameterizedRepresentationEncoder（泛化 R0+/R1/R2/R2_rot/R3）
│   │   ├── models.py                # FlexibleUnifiedRepResNet & FlexibleUnifiedRepMLP（等参配对初始化）
│   │   ├── data.py                  # 受控合成密钥单对差分样本生成（密钥严禁离开本模块）
│   │   └── runner.py                # 创新 1 训练/DEV 选模/TEST 评估/McNemar 与 Wilson CI
│   ├── innovation2/
│   │   ├── frontier.py              # 逐轮直接区分近随机边界扫描器（定位 r_rand）
│   │   ├── public_unmix.py          # 零密钥公开逆混合基线探测（识别无钥可逆子空间）
│   │   ├── peelers.py               # 结构对齐逆剥离器（ARX 借位链 / SPN 列混合 / 通用 BiLSTM）
│   │   ├── fusion.py                # 冻结两阶段与 sigmoid 软门控 1:5 差异化 LR 端到端融合网络
│   │   └── runner.py                # 创新 2 逆剥离轮数探测(k=1..k_max)与受控四臂/融合实验执行
│   ├── execution/
│   │   ├── backend.py               # ExecutionBackend 协议（LocalBackend + RemoteHook 预留）
│   │   └── budget.py                # 协作式时间/显存/样本/LLM 预算计量与超限优雅停止
│   ├── graph/
│   │   ├── nodes.py                 # 各状态机节点实现（纯编排，调用上述确定性模块）
│   │   ├── edges.py                 # 条件路由（KAT 修复循环、逆剥离轮数分支、门禁中断）
│   │   └── workflow.py              # LangGraph StateGraph 装配与 compile(checkpointer=...)
│   └── reporting/
│       ├── charts.py                # 创新 1 与创新 2 准确率变化图（PNG + SVG，只读保存 JSON）
│       └── report.py                # 证据绑定 Markdown + 自包含 HTML 报告生成器
└── tests/
    ├── unit/                        # 按子模块拆分，零网络、零 GPU、零真实长训练
    ├── integration/                 # FakeChatModel + 内置轻量 toy cipher 端到端状态机闭环
    └── regression/                  # 针对已知密码(SPECK/SKINNY/LEA/PRESENT)的离线结构诊断回归测试
```

### 4.2 LangGraph 状态机流转与条件分支

```mermaid
flowchart TD
    START([输入: PDF论文 / 算法源码 + BudgetPolicy]) --> N1[ingest_input<br/>读取源码或提取PDF文本块并计算SHA]
    N1 --> N2[extract_cipher<br/>LLM结构化抽取CipherSpecIR与轮函数代码]
    N2 --> N3[verify_cipher_sandbox<br/>确定性AST安全检查+可逆性+KAT+雪崩校验]
    N3 -->|失败且 repair_count < max_repairs| N2
    N3 -->|失败且超上限| FAIL([终态: FAILED_EXTRACTION<br/>输出精确校验差异报告])
    N3 -->|通过| G1{require_approval?<br/>或无KAT人工核验}
    G1 -->|需确认| INT1[LangGraph interrupt<br/>展示抽取摘要与校验报告等待确认]
    INT1 --> N4
    G1 -->|全自动通过| N4[diagnose_topology<br/>确定性末轮位耦合实测 P_E + 移位/无钥派生检测]
    N4 --> N5[plan_innovation1<br/>合成候选表示 + 确定性计算Cov_k1/k3/d_bar排序]
    N5 --> G2{正式GPU预算门禁}
    G2 -->|需确认| INT2[LangGraph interrupt<br/>展示创新1+2预计样本/时长上限等待批准]
    INT2 --> N6
    G2 -->|已授权| N6[run_innovation1<br/>执行R0+基线与最优候选双骨干受控实验]
    N6 --> N7[scan_frontier<br/>用最优表示逐轮扫描定位近随机边界 r_rand]
    N7 --> N8[probe_innovation2<br/>在r_rand探测无钥公开逆混合 + 逆剥离可行轮数 k=1..k_max]
    N8 -->|可逆剥离 k>=1| N9[run_innovation2_fusion<br/>运行直接/公开逆混合/冻结剥离/软门控E2E对照]
    N8 -->|所有k剥离不可行| N10[record_infeasible_boundary<br/>记录负结果与诊断证据]
    N9 --> N11[render_charts_and_report<br/>只读保存产物生成准确率变化图与证据绑定报告]
    N10 --> N11
    N11 --> DONE([终态: SUCCEEDED / STOPPED_BUDGET])
```

### 4.3 关键确定性防幻觉机制（核心科学保障）

1. **沙箱代码安全与密码正确性四重门禁（`extraction/sandbox.py`）**：
   - **威胁模型边界（设计方建议）**：定位为科研防误操作与防代码幻觉沙箱（阻断非预期 I/O、网络访问、死循环与内存溢出，并在 Prompt 中将 PDF 内容作为不可信数据隔离防注入），不引入 Docker/seccomp 内核级虚拟化隔离。
   - **AST 白名单**：生成的密码模块仅允许 `typing`、`dataclasses`、`math`、`numpy` 等纯数值标准库/NumPy 导入，禁止 `os`、`sys`、`subprocess`、`socket`、`open`、`eval`、`exec`、`__import__`。
   - **隔离进程验证**：在独立子进程中加载并通过 `resource.setrlimit` 施加 CPU/内存/超时限制执行。
   - **协议完备性**：强制要求实现标准接口 `encrypt_blocks(plaintexts, key, rounds)`、`encrypt_round(state, round_key, round_idx)`、`decrypt_blocks(ciphertexts, key, rounds)`（若密码可逆）及 `expand_key(master_key, total_rounds)`，保证既能做整轮加密，也能在创新 1 末轮剖析和创新 2 中间状态 $S_{r-k}$ 监督时精准取到指定轮状态。
   - **正确性校验**：验证至少 64 组随机明文/密钥的加解密往返一致；若论文中提取到 Public KAT 向量（或用户通过可选 `--kat-file` 提供），必须 100% 逐比特一致；若无 KAT，则标记 `kat_status = "UNVERIFIED_NO_KAT"`，并在报告与人工门禁中显式警示。

2. **输入差分 $\Delta$、轮数范围与合成密钥协议（对齐论文第 3/4/5 章）**：
   - **可选覆盖与全自动默认值（设计方建议）**：用户只需提供 PDF 或源码即可启动全自动流程；同时提供可选 CLI 覆盖项 `--input-diff`、`--rounds`、`--kat-file`。若论文给出推荐输入差分 $\Delta$ 则自动抽取；若未给出，则先用轻量确定性低轮差分探针（在低轮候选单比特/字边界差分上快速筛选最高偏差差分）确定 $\Delta^*$ 并写入报告。
   - **创新 1 合成密钥协议（对齐第 3 章）**：单对神经差分区分采用**随机密钥协议**（每对样本独立随机合成主密钥，TRAIN/DEV/TEST 面板独立抽样且互斥），评估跨密钥通用区分能力。
   - **创新 2 合成密钥协议（对齐第 4/5 章）**：正向状态预测与密文侧单轮逆剥离采用**受控固定合成密钥协议**（每次实验在数据生成侧内存独立生成一把固定合成主密钥，TRAIN/DEV/TEST 在同一固定密钥下使用严格不相交明文面板；支持在预算内配置多把独立合成密钥以报告跨密钥稳定性）。

3. **断点恢复粒度与不可覆盖产物约定（设计方建议）**：
   - 每个分析任务强制分配唯一 `run_id`（`runs/<run-id>/`），目录内采用追加式 `attempts/001/`、`attempts/002/` 布局，严禁覆盖任何已有文件。
   - LangGraph SQLite Checkpointer 记录**节点级 + 实验臂级**状态：任务中断后通过 `cipher-agent resume --run-id <id>` 恢复，已完成的节点与实验臂直接复用其经 SHA-256 校验的已保存产物，未完成节点/臂在新的 `attempts/<n>/` 中执行，不从训练中途半成品权重续训（保持与 `cipher-lab` “不自动续训半成品”一致）。

4. **确定性末轮位耦合实测（`topology/tracer.py`）**：
   - 传统纯 LLM 推导末轮耦合对容易算错位序或漏掉循环移位。本系统通过**确定性单比特扰动追踪**直接对校验通过的 `encrypt_round` 做实测：
     - 固定多组随机输入状态 $S$ 与随机轮密钥 $rk$，逐一翻转输入第 $i$ 位（$i\in\{0,\dots,n-1\}$），统计末轮输出变化位集合 $O(i)$；
     - 由输出依赖关系与输入共源结构精确导出直接耦合位对 $\mathcal{P}(E)$（并区分纯线性异或耦合与模加进位链耦合），自动识别规则字网格 $(m, w)$ 与各字最优循环移位补偿量 $\arg\max_{\vec{s}} \mathrm{Cov}_{k1}(E, R_{\vec{s}})$；
     - 对 Feistel 等结构，由 `derived_check.py` 在多把随机密钥下确定性检验候选派生表达式 $D(C, C')$ 是否严格满足**密钥抵消不变性**，只有通过零误差检验的表达式才允许进入 `R3` 派生通道。
   - LLM 在此阶段的角色限定为：补充语义解释（如识别该结构属于哪类已知模式、为非常规混合结构提出额外的候选 `RepresentationSpec` 与无钥派生候选表达式），所有候选最终一律由确定性工具验证和打分。

5. **创新 1 与创新 2 的参数化泛化边界**：
   - **创新 1 泛化（`innovation1/`）**：
     - 保持 `UnifiedRepResNet` 的核心受控原则：所有候选表示共享相同 3 组 $k=3$ GroupNorm 残差主干与恒定展平读出维数 `projection_flat = 8 * block_bits`（64-bit 为 512，128-bit 为 1024），同一任务不同表示臂的 `trunk + readout` 初始权重 SHA-256 逐比特一致；同步支持等参数 `FlexibleUnifiedRepMLP` 反事实对照。
     - 支持动态生成：`R0+`、`R1_perm`（任意 $n$ 位双射）、`R2_fold`（任意 $m\times w = n$）、`R2_rot_fold`（任意 $m$ 字公开逆移位 + 折叠）、`R3_derived`（几何对齐 + 验真无钥派生通道）。
   - **创新 2 泛化（`innovation2/`）**：
     - **边界扫描**：以创新 1 选出的最优表示为输入，按预设轮次扫描策略（从低轮起按步进/二分推进，受 `BudgetPolicy` 限制）定位首个测试准确率 95% 同时 Wilson 置信区间下界 $\le 50\%$（或低于预设近随机阈值，如 $50.5\%$）的轮数 $r_{\mathrm{rand}}$。
     - **公开逆混合探测**：利用提取出的末轮线性/移位逆运算构造零密钥公开逆混合基线，提前区分“无密钥即可显著恢复”与“必须固定密钥神经剥离”两类密码。
     - **逆剥离深度探测（逆多少轮）**：默认从 $k=1$（$C_{r_{\mathrm{rand}}} \to \hat{S}_{r_{\mathrm{rand}}-1}$）开始，基于单轮逆剥离验证集**整块精确度（exact block accuracy）**和**逐位准确率**决策：
       - 若 $k=1$ 逐位准确率显著高于随机且整块/高置信恢复可用，则进入受控融合实验；
       - 若 $k=1$ 接近 100% 且预算允许、用户设置 `max_peel_rounds >= 2`，可继续探测 $k=2$（$C_{r_{\mathrm{rand}}} \to \hat{S}_{r_{\mathrm{rand}}-2}$）并在报告中对比 $k=1$ 与 $k=2$ 的收益与退化；
       - 剥离器按末轮操作类型自动选型：ARX 模加借位链选 `ARXCarryLSTM`（沿每个字低位到高位建模借位），SPN 列/行混合选 `SPNGroupLSTM`（按列/单元建模逆混合），其余结构选 `GenericBitBiLSTM`。
     - **软门控端到端融合**：严格复用创新 2 第 5 章验证过的无跨半对泄漏架构——密文对两半独立经过剥离器，经 `torch.sigmoid` 软门控输出连续概率状态（不使用不可微硬阈值），再送入采用创新 1 最优表示编码的分类器，以热启动 + 1:5 差异化学习率余弦退火微调，并与直接 $r_{\mathrm{rand}}$ 轮、零密钥公开逆混合、冻结两阶段剥离同索引对照。

6. **只读出图与证据绑定（`reporting/`）**：
   - 绘图模块只读取已保存的 `run.json` / `metrics.json`，绝不重新加密、前向或重算指标。
   - 必须产出三类核心图表（高分辨率 PNG + 矢量 SVG）：
     1. **创新 1 准确率变化图**：各候选表示随 epoch 的验证准确率/BCE 曲线 + 最终 TEST 准确率柱状对比 + $\mathrm{Cov}_{k3}$ 对照标注（含 1D-ResNet vs MLP 双骨干对照）。
     2. **创新 2 跨轮边界与逆剥离准确率变化图**：随加密轮数变化的直接区分准确率曲线（标出近随机边界 $r_{\mathrm{rand}}$）以及在 $r_{\mathrm{rand}}$ 处各逆剥离轮数/方案（直接、无钥逆混合、冻结剥离、软门控 E2E）的恢复提升对比。
     3. **创新 2 训练动态图**：$r_{\mathrm{rand}}$ 处冻结两阶段 vs 端到端微调的 epoch 准确率/BCE 曲线及剥离整块精度漂移曲线。
   - 报告中的每个关键数字都附带来源 `run_id` 与 JSON 字段路径；LLM 仅基于确定性生成的统计摘要撰写文字解读，并在报告中用程序表格直接渲染原始数值以杜绝篡改。

---

## 5. 创新 3 论文评测与验证设计（可量化指标）

为确保创新 3 不只是工程系统，而具备完整的学术实验证据，预留三层验证基准：
1. **离线工程与防幻觉测试（零 GPU/零 API）**：使用 `FakeChatModel` 与合成玩具密码验证完整状态机、AST 沙箱阻断、KAT 失败自动修复循环、断点恢复、预算截断与零密钥泄漏。
2. **已知密码回放基准（回归验证）**：将已有论文/规范（PRESENT、SKINNY、SIMON、SPECK、CHAM、LEA-128）作为盲输入交给 Agent，衡量：
   - 密码提取与 KAT 通过率（一次通过率 vs 修复后通过率）；
   - 自动实测 $\mathcal{P}(E)$、$\mathrm{Cov}_{k3}$ 与创新 1 人工最优表示的一致率；
   - 自动扫描的 $r_{\mathrm{rand}}$ 与创新 2 人工标定边界的一致性及逆剥离选型正确率。
3. **未见新密码样本外端到端验证 + 消融实验**（需用户另行批准 GPU 预算）：
   - 选取未在创新 1/2 主实验出现过的公开轻量级密码（例如 GIFT-64、XTEA 或 Midori-64），从 PDF/源码一键跑到最终准确率变化图；
   - 消融对照：完整神经符号 Agent vs 去掉确定性位耦合追踪（纯 LLM 选表示）vs 去掉 KAT 修复门禁。

---

## 6. 留给实施阶段（Builder）决定的细节

以下实现细节可在制定详细计划与编码时合理决定，不改变核心架构：
- 具体 Prompt 模板措辞、Few-shot 示例数量与结构化输出重试退避间隔；
- `PDFReader` 默认优先 `pymupdf` 还是 `pypdf`（只要保留统一接口并处理纯文本/源码直通）；
- `FlexibleUnifiedRepResNet` / `ARXCarryLSTM` / `SPNGroupLSTM` 的隐藏维度与批大小默认值（在 `BudgetPolicy` 允许范围内）；
- Matplotlib 配色与图例排版样式（需保证中文字体回退清晰、无重叠、同时导出 PNG 与 SVG）。

---

## 7. 子代理分工与并行推进规划

严格遵守全局 `AGENTS.md`（子代理模型表与 `resume` 复用规则）及项目 `AGENTS.md`（实现与审查分离、并行文件边界不重叠、子代理不嵌套派发、主控独占最终复验与 Git/GPU/安装决策）。

> **实测路由校准（2026-12-25 现场核验）**：
> 在本会话的 Builder Check 探测中已实测发现两项环境约束：（1）`subopenai/sol:xhigh` 对自动化分组密码分析主题返回安全拒绝（会话 `01a2ab4b-c6f0-7608-83f8-142602092ac7`）；（2）`antigravity/gemini-4-neon:high` 在 Pi 子进程内触发 `Antigravity bridge: no live session in this process`（会话 `01a2ab4c-517b-7608-83f8-1429265adfef`）；（3）`subopenai/deepseek-flash:high` 实测稳定可用（会话 `01a2ab4c-919e-7608-83f8-142a4427ce2c`）。因此下表以实测可用的 `subopenai/deepseek-flash:high` 作为实现主力（失败依次降级 `subopenai/glm:high` → `subopenai/minimax:high`），独立代码审查采用**独立新会话 `subopenai/deepseek-flash:high` / `subopenai/glm:high`（只读）+ 主控（当前模型）亲自逐项复核**双重把关。

| 阶段 | 角色 / 任务 | 子代理类型与模型 | 独占文件边界 | 并行关系与验收门禁 |
|---|---|---|---|---|
| **Stage 0** | 计划制定与独立环境准备 | 主控（调用 `writing-plans`，获批后创建 `cipher-agent/.venv`） | `docs/superpowers/plans/`、`cipher-agent/pyproject.toml` | 须在设计文档与安装获批后启动 |
| **Stage 1** | 骨架、Schema、RunStore、LLM/Fake 客户端 | `general-purpose`<br/>`subopenai/deepseek-flash:high` | `cipher-agent/src/cipher_agent/{schemas,storage,llm}/`、`cipher-agent/tests/unit/test_{schemas,storage,llm}_*.py` | 顺序先行，冻结公共契约；验收：`ruff` + `mypy --strict` + `pytest` |
| **Stage 2A** | 文档解析、密码抽取与安全沙箱校验 | `general-purpose`<br/>`subopenai/deepseek-flash:high` | `cipher-agent/src/cipher_agent/extraction/`、`cipher-agent/tests/unit/test_extraction_*.py` | 与 2B、2C **三路并行**（文件零重叠） |
| **Stage 2B** | 创新 1 确定性位耦合追踪、$\mathrm{Cov}_k$ 与广义双骨干执行器 | `general-purpose`<br/>`subopenai/deepseek-flash:high` | `cipher-agent/src/cipher_agent/{topology,innovation1}/`、`cipher-agent/tests/unit/test_{topology,innovation1}_*.py` | 与 2A、2C **三路并行**；验收包含与 SPECK/SKINNY/LEA 已知 $\mathrm{Cov}_{k3}$ 的精确回归 |
| **Stage 2C** | 创新 2 边界扫描、公开逆混合、结构化逆剥离与软门控融合 | `general-purpose`<br/>`subopenai/deepseek-flash:high` | `cipher-agent/src/cipher_agent/innovation2/`、`cipher-agent/tests/unit/test_innovation2_*.py` | 与 2A、2B **三路并行**；验收包含无跨半对泄漏、梯度可微流经 `sigmoid` 门禁 |
| **Stage 3A** | LangGraph 状态机、执行后端、预算护栏与 CLI | `general-purpose`<br/>`subopenai/deepseek-flash:high` | `cipher-agent/src/cipher_agent/{execution,graph}/`、`cli.py`、`__main__.py`、`tests/integration/` | 与 3B **两路并行**；依赖 Stage 2 全部通过 |
| **Stage 3B** | 只读绘图（准确率变化图）与证据绑定报告 | `general-purpose`<br/>`subopenai/deepseek-flash:high` | `cipher-agent/src/cipher_agent/reporting/`、`cipher-agent/tests/unit/test_reporting_*.py` | 与 3A **两路并行**；验收核查只读保存 JSON、PNG/SVG/HTML 完整产出 |
| **Stage 4** | 独立只读代码审查 | `code-review`<br/>独立新会话 `subopenai/deepseek-flash:high`（或 `subopenai/glm:high`）+ 主控独立复核 | 只读全量 `cipher-agent/` 变更 diff | 不修改文件，按严重度核查正确性、零密钥泄漏、沙箱安全与预算边界；修复项通过 `resume` 回到原实现子代理 |
| **Stage 5** | 主控最终复验与真实评测启动 | 主控直接执行 | 全量复跑 `ruff` / `mypy` / `pytest` / 干净源码 CLI smoke | 确认全部通过后向用户汇报；真实 API / GPU 实验与 Git 提交单独按授权执行 |

**子代理复用与降级规则**：
- 同一模块根据评审意见返工时，统一用 `resume: "<agent_id>"` 增量派发，不新开子代理重复读盘；
- `subopenai/deepseek-flash:high` 遇限流、额度或不可用时，按全局表依次新开 `subopenai/glm:high` → `subopenai/minimax:high`；
- 子代理禁止调用 `git commit/push`、禁止启动真实长时间 GPU 训练、禁止自行安装全局依赖。
