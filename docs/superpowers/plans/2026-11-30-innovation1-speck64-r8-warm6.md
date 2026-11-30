# SPECK64/128 direct 6→8 weights-only Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 严格核验六轮最佳权重并初始化同构八轮 M，复用八轮TRAIN/DEV，fresh Adam训练10epochs并以新TEST做一次最终评价。

**Architecture:** 保留单一 `_fit` / Meter / RunStore / checkpoint codec。SPECK专属来源验证和重放逻辑归明确小模块；runtime只加一次前置初始化seam，旧fresh行为不变，restore仍只加载目标persisted-best。远程只exactGit+原CLI，保存结果只核聚合/字节而不重评。

**Tech Stack:** Python>=3.12、PyTorch FP32、NumPy；stdlib-only check；本地既有CPython3.12/pytest/Ruff/mypy；Windows既有Python3.13/CUDA。

**Spec:** `docs/superpowers/specs/2026-11-30-innovation1-speck64-r8-warm6-design.md`

## Global Constraints
- 从56096e7隔离，main/index及其他worktree、旧产物不动；只有本地主控commit/push新ref。代理禁止再派代理。
- 一次fit/retry0，GPU0，native8400s/full9000s，从正式预检前起；不扩种子、阶段、样本、预算或安装。
- r8 Δ0x0000008080000000；source r6 Δ0x0000008000000000，仅权重/freshAdam；1087509params/.5+.5/表/前向不变。
- 9M TRAIN/1M DEV只读源池且shuffle源namespace保持；10epochs×1800updates，5000/batch；freshTEST262144在目标strict reload后，旧TEST禁读。
- 18000updates/90MTRAIN/100262144forward/524288realblocks/null0/10DEV，最低真实DEV-BCE、最早tie；80batch artifacts+1model+1freshTEST=82，TRAIN/DEV仅外部来源refs。
- 本地验证人工fixture/小tensor，真实cipher/熵/optimizer/GPU/scientific weights读取/前向全禁；已有guards不降低。源码check需纯stdlib无输出文件。
- 新目标 `innovation1-speck64-single-pair-r8-warm6-20261130-01`，root/namespace与pins以Spec为准。
- 用户已确认整个单次执行方案，项目默认子代理实现；不在内部任务边界重复申请同范围权限。

## Review Focus
1. 继承被目标restore再次执行/Adam先建：测试事件顺序，source只加载一次且最终restore不访问source。
2. 来源owner被替换、错误recipe/source、buffertamper：pinned bytes/hash先验证；strict codec的badmetadata/key/dtype/shape/finite/buffer测试。
3. 复用错shuffle namespace/读取旧TEST：同源人工fixture batch digests匹配，poison旧TEST/model/entropy直至final barrier。
4. 新计数/产物估算仍按生成10M：exact check totals、没有重复train/dev产物、82注册；保存谱系及目标strict identity必须一致。
5. helpers参数/command长度/timeout/缺nativeexit：fake wire once-only/partialtimeout/header/source binding和deadline拒绝，所有未知不得写为0。

### Task 1: Complete native warm-start capability with guarded tests
**Files:** Modify `cipher-lab/plugins/cipher_lab_plugins/innovation1/four_single/{speck_config,config,runtime,speck_runtime,training,report}.py`，必要时`application.py`,`cli.py`,`config.py`,`source.py`/inventory测试；Create `four_single/{speck_weights,speck_replay}.py`、`configs/innovation1-speck64-single-pair-r8-warm6.json`、`tests/test_speck64_warm_start.py`。不得改cipher/模型前向/公开表示或底层codec。
**Interfaces:** 消费Spec pins和原 `load_state`, `_pinned`, `FixedPairReplay`, `Provider`；产生exact `SPECK_R8_WARM6`，同一 `check/run --config`，source initialization summary及TRAIN/DEV来源。允许新增明确dataclass字段，但旧fresh `to_dict()`输出不变。载入来源原metadata而不是以目标metadata冒充source。新target checkpoint绑定初始化谱系（直接字段或配方完整pins，必须可核）。
- [ ] 编写并运行RED：exact配方/计数、错误source提前失败、weight-only严格source identity、buffers/shape/finite拒绝；source load→freshAdam顺序与restore不重初始化；同source shuffle回放；TEST barrier+fresh生成+计数fake闭环。
- [ ] 实现最小代码。SPECK replay有明确类型，不继承四任务ReplayRecipe以误触早停/旧TEST；可给Pools subclass在原 `_fit` pool setup前走专门bind，训练后沿原freshTEST路径。将实际新realblocks纳入estimate与audit。临时来源raw/state不保留超过初始化。来源异常不能随机回退。
- [ ] 新配方静态check / 边界测试 / 原SPECK与four_single相关tests通过，Ruff/mypy。保存red/green日志及实现范围。不得真实加载已保存权重或科学数组。
- [ ] 主控独立检查diff和运行 guarded suite、Ruff/strictmypy及旧六个check字节parity；独立code-review gate。只有主控在全gate后提交。

### Task 2: Adapt archive-only one-shot sync/run/intake helpers
**Files:** 仅本轮archive `run_control.py`,`launch_arm.py`,`retrieve_saved.py`,`status_once.py`,`test_helpers.py`,`helper-report.md`。从旧diffalign helpers读取并适配；不改旧helpers/product文件。
**Interfaces:** 输入最终published.txt/commit/source/config/static-check/window；输出原式 formal-attempt verified.json/nativeexit/logs/payload。新expected artifacts82，data仅newTEST；newlineage核验source/pool refs，接受sourceinventory数量动态增加，不写死127。
- [ ] RED覆盖root/id/ref/budget/command<7600/剩余deadline/once-only/timeout124保留partial输出/header只读/82注册，验证oldTRAIN/DEV不被取回重写。
- [ ] 仅实现必要适配，不新增调度/SSH科学包/daemon。远端已有source roots只读；第一次formal preflight前固定9000s窗口，native8400s，sync/run/fetch共享remaining。所有命令-B -P/禁pycache/固定G盘。
- [ ] fake wire绿+review；不联网/不启动/不取真实数据。主控发布后补最终commit/config/sourcebindings、静态render/rehearsal、审查、单次实际启动。

### Task 3: Saved-only comparison and final evidence
**Files:** 仅本轮archive `publish_comparison.py`,`test_publish.py`,`report-renderer-report.md`，输出固定 `/workspace/result/innovation1-speck64-r8-warm6-20261130/`。
**Interfaces:** 固定old diffalign/new warm6 owner+receipt、publication源码/config/source/window证据；只读JSON/stdout/nativeexit/rawhash，不读model或arrays，不重评。summary字段以Task1 native schema为准，若尚未落地则参数化人工fixture并等真实schema确认后完善。
- [ ] RED写source/config/published binding拒绝、minDEV/epoch10曲线/counts/lineage/freshTEST与旧source池验证；metrics不重算，Wilson仅用saved aggregate n/ACC。
- [ ] 实现中文结论优先、方法SVG/DEV曲线/TEST图、交叉差分/单seed/非pairedTEST/额外预训练计算/不完整AutoND的限制；报告真实9M/1M，native文本不可回写。fixedpath+atomic nooverwrite。
- [ ] fixture绿+独立review；原文和输入hash落档；本地正式存档verified后渲染/HTTP byte等值200。无浏览器则说明未视觉验收，勿安装。

### Task 4: Release and authorized single execution (parent only)
- [ ] 全部product/helper gates通过；核freeze diff/paths/tree/config/source；main index/ref/status核对。仅newref lease commit/push/readback，Git每blob验证。
- [ ] 开启9000s窗口；GPU0现场snapshot/host/G盘；exactGit一次同步、原CLI一次run，记录transport/native独立exit；无重试和自动恢复。
- [ ] launch后真正experiment agent只读本地≤1/300s，terminal-only；主控不高频轮询。
- [ ] SFTP取保存文件，核nativeexit、strict reload、曲线minimum、所有registered bytes/SHA/header、source/config/lineage/counts/budget；不load/rescore。主控真实核验，而非代理口头通过。
- [ ] 独立saved-only审查，发布三件套HTTP后简明交付，并关闭一次fit许可；保留main状态漂移未知（如有），不reset清理。

## Verification commands
现有Python3.12 `/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12`，packages `.venv/lib/python3.12/site-packages`。设置PYTHONDONTWRITEBYTECODE=1、OMP/OPENBLAS_NUM_THREADS=1、PYTHONPATH=本worktree/cipher-lab/{src,plugins,tests}+既有site-packages；`taskset -c 0,1 python -B -P -m pytest -o addopts= -p plugin_isolation -m 'not science' -p no:cacheprovider plugins/cipher_lab_plugins/innovation1/tests`。targeted strict mypy `--follow-imports=silent`；Ruff `--no-respect-gitignore`，无安装。实际工具路径存在性主控执行前核对。
