# Public Relations SPECK r7 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Steps use checkbox (`- [ ]`) syntax. 用户已授权连续实现/审查/门禁/精确发布/远端三臂/SAVED-ONLY取回，无需逐任务问继续。主助手协调验收、编码默认委派；不派嵌套代理。

**Goal:** 在原WordResNet上增加统一公开关系编译的小支路，以SPECKr7三臂探索正确关系能否改善学习。

**Architecture:** stdlib不可变公开程序编译为固定索引/mask/opcode；模型只读rawpair与编译关系，复用原ResNet主路并在stem后注入一次992参数支路。现arx_pairs插件仅有限装配，复用原训练/选模/checkpoint/Meter/RunStore，不另建执行器。

**Tech Stack:** 已安装Python3.12本地／3.13远端、PyTorch、NumPy、pytest人工隔离、Ruff、strict mypy；不安装。

**Spec:** `docs/superpowers/specs/2026-12-09-public-relations-speck-r7-design.md`（2026-12-09本会话用户“是”批准）。

## Global Constraints

- 现工作树T=`/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r6-r7-tuning`；保留实际HEAD7282d511...、两真实index/所有旧refs/无关dirty、旧产物；无reset/clean/stash/newworktree/cleanup。
- 独立index精确commit-tree发布逻辑父dc6ad511cd9e8f9ca6738f37dafe45b7fbd522f1；仅主助手发布，子代理不commit/push。
- 正式A/B/C各1fit×10epochs，54,000updates/300,786,432rows/0newcipher/0null/30DEV，单pair；SPECK64/128r7Δ(80,80000000)，9M/1M/262144固定源，batch5000/eval512，原Adam/clip/cosine。scratch、不teacher/旧weights，三臂同shuffle。
- 全新方法命名`public-relations-resnet-src-v1`，namespace同method；modes固定`raw,relation,miswired`。r7任务有限，不改变旧SPECKr8/SPECKcurriculum/旧TASKS或旧检查点。
- 表示只支持有限ROT/XOR/ADD/COPY公开规则，不宣传完整SPN/Feistel支持或通用性已证。key port缺失，0秘密/真实状态/Δ输入，carry_hint=none。
- 工程：只跑具名fake/static且`-m 'not science'`，不得裸fullpytest；不读旧binary、不数值forward/Adam/RNG/cipher，直到主助手唯一CPU门禁（3updates/≤22rows/≤11NNcalls/wall60）。不能自动重试门禁。
- 本地验证PY=`/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12`，SITE=`/workspace/blockcipher-structure-adaptive-nd-v3/.venv/lib/python3.12/site-packages`；PYTHONPATH=`T/cipher-lab/src:T/cipher-lab/plugins:T/cipher-lab/tests:SITE`。禁CUDA且单线程，`PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`，pytest显式`-o addopts= -p plugin_isolation -p no:cacheprovider --basetemp=<owned>`。
- Ruff=`/workspace/blockcipher-structure-adaptive-nd-v3/.venv/bin/ruff`，用`taskset -c 0 ... --no-cache`；mypy `--strict --no-native-parser --follow-imports=silent --cache-dir <owned>`。
- 只读已批准结构设计与本任务workspace；旧失败/其它任务workspace不作新的授权或重新执行来源。
- 远端：Windows既有GPU0 UUID固定/free≥24000MiB/util≤30%，G:普通同anchor兄弟root；真实native都`& cmd.exe /d /c`、Python-B不禁user-site，编码PS<6000 chars。一次native，重试0。push≤4/fetch≤4。CPU/SSH/GPU/发布仅由父/唯一remoteowner使用。

## Review Focus

1. 静态坐标沿ROT/COPY组合，ADD/XOR写回后重置锚点；不能把中间值当真实状态或把key做embedding。
2. C只反转有效源端口字内bit，opcode/mask/目标/记录数不变，不能误反转padding/目标。
3. B/C保留相同主路初值、24BN，992额外参数，零投影时eval等价；不把初始化相同称最终保底。
4. r7源owner/namespace/schema/pins严格绑定，缺源不得fallback生成；TEST只能最后，旧logits不能作为值读取。
5. 旧method兼容、partial/unknown保存、best earliest/原实例严格重载、固定buffers不变；不能为新方法降低旧guards或复制执行器。

## Task 1 — 公开关系编译与小支路（独立可测）

**Create:**
- `cipher-lab/src/cipher_lab/representations/public_relations.py`：不可变`PublicProgram/WordInstruction/CompiledRelations`，`compile_relations(program, *, miswired=False)`、`speck_program()`、`relation_identity()`。
- `cipher-lab/src/cipher_lab/models/public_relations_resnet.py`：`RelationResNet(relations)`，内含一个原`WordResNet`、12→16→16共享MLP与16→32零投影；不复制旧网络。
- `cipher-lab/tests/test_public_relations.py`：纯编译/模型fake/static行为。
- `cipher-lab/tests/test_public_relations_gate.py`：唯一数值门禁定义，science标记，工程不执行。

**Interfaces:** `CompiledRelations`是stdlib不可变tuple，含word_bits/state_words/opcodes/targets/ports/masks及schema；原端口key缺失sentinel由契约明确（建议L），无算法名判断。`RelationResNet`接受FP32[B,1,2,64]→logit[B,1]，固定buffer名集合/metadata给装配器使用；raw仍直接WordResNet。

- [ ] TDD写独立人工w4/w8程序字面期望：ROR/ROL方向、ROT/COPY串联、XOR/ADD锚点重置、opaque-key mask、C反转合法源、invalid types/ranges/register/未知opcode拒绝。
- [ ] 记录RED后实现最小标准库compiler，无大型解析器/registry/任意python函数执行；SPECK用公开5指令数据。
- [ ] fake/static模型测试验证收集顺序12特征、目标均值/两字均值、stem后注入/原head复用、metadata/固定buffers/schema拒绝；真实张量检查留唯一gate。
- [ ] gate定义：只人工binary，A/B/C各1update/3×2rows；再A/B各1eval×2rows，总≤22rows/11calls；初始化/梯度/全BN/strict reload固定buffer计数在同3model内完成，不构造额外模板model。先Torch技术初始化，再seal数值计数，失败不得重试；不跑密码。
- [ ] 具名fake pytest、两/四owned py Ruff+mypy；报告RED/GREEN/边界。不运行gate、不写其它生产文件。

## Task 2 — 有限实验接入、保存报告和配置（依赖Task1）

**Modify:**
- `cipher-lab/plugins/cipher_lab_plugins/arx_pairs/{config.py,application.py,training.py,saved_spn.py}`
- `cipher-lab/plugins/cipher_lab_plugins/innovation1/report.py`
- `cipher-lab/README.md`
**Create:** `cipher-lab/configs/public-relations-speck-r7.json`、`cipher-lab/tests/test_public_relations_pairs.py`。

**Consumes:** Task1 compiler/model/metadata接口；复用旧WordResNet、BestSelection、train_step、make_optimizer、Meter、RunStore、encode/decode_state、score_logits/paired_scores和保存reader。
**Produces:** 现plugin CLI check/run新方法；JSON-onlyr7bind+splitlazy读取；三mode结果、参数/关系SHA、完整DEV曲线、matched policy摘要。

- [ ] TDD配置纯检查：固定newmethod/namespace/r7/modes，预算54k/300786432、零newcipher；旧r8/curriculum/TASKS原行为不变。
- [ ] binder新有限r7分支，绑定design§5 exactowner/panelpins/schema metadata；复用现_pinned/_array/decode_panel，不调用会打开全部binary的read_saved；不牵入r5/6/8，来源provenance只保留面板/配方必要字段，不注入旧best/TESTscore。
- [ ] 假源fixture贴合实际schema1并验证late TEST；workspace-only主助手用实际publicJSON只读全bind，不解码binary；所有路径alias拒绝及普通G:sibling实际范围不退步。
- [ ] 同一原训练loop有限model装配：raw WordResNet，B/C RelationResNet；各constructor seed相同；新增固定关系buffer和全部24BN区分；唯一epochs/order/rates/decoder/selection不复制。
- [ ] fake完整3arm×人工2epoch×train4/dev2/test2/batch2/eval2：12updates，3*(2*(4+2)+2)=42rows，0cipher/null；原对象strictbest/earliest tie/失败阻断TEST/完整集合、fixedtamper等测试。
- [ ] saved-onlyreport显示A/B/C TEST、完整30DEV点、参数85025/86017、relationidentity/模型身份、0newcipher、背景historical非matched。partialTRAIN前缀不画成full，BCE轴不裁值。
- [ ] 具名safe回归、Ruff/strictmypy/newmethod静态check；README给实际入口，不称已训练或通用已证。

## Task 3 — 父验收、唯一门禁、发布、唯一原生运行（主助手＋唯一experiment owner）

- [ ] 核diff/责任与保护快照；Task1/2独立review；完成后whole review，只一个合并修复波＋限定复审。
- [ ] 父fresh safe pytest／ownedRuff+mypy／实际r7JSON-only bind／byte-identical clean副本fakeCLI；不收集旧science或技术债套件。
- [ ] 主助手在记录计时/计数后运行唯一60秒CPU gate；PASS前不Git发布/远端科学；失败停且保留证据。
- [ ] 精确路径清单比逻辑父dc6ad；独立index commit-tree，保护两真实index/HEAD/旧refs；push≤4。发布配置SHA/生产源码blob逐项冻结。
- [ ] 唯一remoteowner按源G:路径核元数据/sha、exactGitfetch≤4、GPUfresh admission；不装包/源码SCP/新scheduler。新root/id冻结，不覆盖旧root。
- [ ] 一次持久前台nativeCLI，immutable RUNNING/PIDparent/CommandLine/root/releaseconfigproof，actualLASTEXITCODE/native.exit；遇FAILED/STOP/UNKNOWN不重启。
- [ ] saved-onlySCP完整manifest+COUNT+DIR equality、源码Gitblob/计数退出/selected/BN策略/provenance，原intake不污染；无np.load/torch.load/forward/evaluate。
- [ ] 新/workspace/result报告methodSVG/30DEV点/3TESTbar、source.json，HTTP200/字节匹配；关闭许可/不用余额，保护旧产物/refs/索引/HEAD。

## Plan self-review

设计§1-4→Task1；§5-6→Task2；§7→Task3。主路/取数/任务配置输入明确；snapshot/review禁止复制训练与reader；gate唯一执行者父，子代理仅定义。项目具名fake测试、保留dirty和无自动提交纪律优先于通用skill的fullpytest/频繁commit/删除workspace。计划不自行增加科学授权。
