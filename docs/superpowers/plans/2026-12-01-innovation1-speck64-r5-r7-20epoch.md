# SPECK64/128 5→6→7各20 epoch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在一个原生owner、M和Adam生命周期内实现并按批准预算执行一次固定池5→6→7课程链，交付保存证据报告。

**Architecture:** 从现有four_single训练循环提取最小单stage遍历seam，旧路径保持原时序；新增明确的课程配置、阶段数据门面和课程控制器。独立严格live checkpoint入口只原位复制已校验权重；CLI只接线，远端只Git同步、原生命令和保存结果取回。

**Tech Stack:** Python>=3.12、原NumPy/PyTorch、stdlib配置/保存检查、pytest/Ruff/mypy；现有Windows C:\Python313\python.exe、GPU0；不安装依赖。

**Spec:** `docs/superpowers/specs/2026-12-01-innovation1-speck64-r5-r7-20epoch-design.md`，用户已回复“是”批准完整限定周期。

## Global Constraints

- base `f8ae8f675664a4fe0d2996f87eb6d953948fcea8`；W=`/workspace/worktrees/blockcipher-structure-adaptive-nd-v3-speck64-r5-r7-20epoch`；A=`/workspace/git-archives/blockcipher-structure-adaptive-nd-v3/speck64-r5-r7-20epoch-20261201`。main的HEAD/index/无关diff不动，无reset/clean/stash。
- 同一1087509参数M、init26111741一次、Adam构造一次；5→6→7各20epoch，普通Adam/BCE/FP32，固定.5/.5公开表/前向/密码/采样家族不变。
- 单pair、唯一Δ0x0000008080000000、pair内共key、每pair独立私有128bit key、正负都加密；sample26111742/shuffle26111743只控制公共流，不是key种子。
- 5/6各fresh9M TRAIN+1M DEV；7复用spec三pins，来源完整预检在任何新科学操作之前；stage7再次核验，shuffle epoch索引0..19；只最后7轮fresh262144 TEST。
- 每stage 36000updates，LR local cycle0..35999 cosine .001→.0001；独立stage best BCE严格<、tie earliest、不早停/TEST升轮。
- 三次strict live disk-best reload；不构造第二个随机M、不重建/回滚Adam、不替换Parameter；保留stage-end optimizer-state，不伪称best完整状态。
- 科学向量：3stage-fit/1chain/1init/1Adam/3reload；108000updates、540000000TRAIN呈现、600262144forward、40524288real blocks、null0/retry0。
- native43200s/full46800s协作预算，GPU0 UUID GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7，host DESKTOP-BBLPACJ，free>=24000MiB/util<=30%，无换卡/安装/科学重试/旧权重/evaluate。
- 工程只fake cipher/entropy/forward/optimizer；CPU人工state与参数格式可用，不做真实加密/拟合/GPU/SSH。子代理不再派代理、不commit/push、不启动正式命令。父最后单次提交发布限定产品文件。
- 旧recipe的canonical JSON/checkpoint/报告字节及旧40epoch LR/restore兼容不变，source closure允许新模块导致明确增长。不要新trainer/registry/workflow/远端编排，不复制_fit。
- cipher-lab下原始data/<id>/、models/<id>/、result/<id>/；交付/workspace/result/innovation1-speck64-r5-r7-20epoch-20261201/。接收只rawSHA/headers/metadata/JSON，不解码科学模型数组、不重算。

## Review Focus

1. stage7输入在长时间低轮训练后被替换：再次完整验证失败必须止于stage7之前；Task1/2测试。
2. optimizer部分参数无state或step表示为tensor：live reload保持已存在状态、绑定与内容，不要求每参数都有state；Task1测试。
3. strict加载CPU schema/CUDA目标设备不一致、恶意checkpoint固定buffer：全部验证后再copy，失败不得下一stage/TEST；Task1测试。
4. 失败封存只保留progress、模型slot和同名SPECK字段冲突：stage记录不能被覆盖/丢失，缺失是unknown；Task1/2/3测试。
5. 发布已rename但fsync/stdout失败：保存已提交路径和hash，exit2/3、retry=false，不回滚或覆盖；Task3测试。

## 文件与接口约定

路径P=`cipher-lab/plugins/cipher_lab_plugins/innovation1`。新增：
- P/four_single/speck_curriculum_config.py：stdlib-only frozen recipe、stage身份、估算及保存契约常量。
- P/four_single/speck_curriculum_data.py：stage固定pool与源校验、显式stage panel编码。
- P/four_single/speck_curriculum.py：固定三stage控制器，不复制更新循环。
可窄改P/four_single/{config,training,models,speck_runtime,report}.py及P/{config,cli,application,source}.py；旧runtime.restore保留。新配置和三个具名测试文件。若独立saved-only report体积大，可加speck_curriculum_report.py作为职责明确报告模块，并加入source；总closure/估算据实更新。

冻结配置接口：`StageKey=Literal['r5','r6','r7']`；`SpeckStage(key,task,namespace,shuffle_namespace,checkpoint_slot)`；`SpeckCurriculumRecipe(FourSingleRecipe)`（不是SpeckRecipe子类），根tasks只最终r7；`SPECK_R5_R7_20EPOCH`；本模块`official/estimate/validate_launch/stage_recipe`。

训练seam建议在four_single/training.py：`train_stage(recipe,pools,runtime,res,summary,*,updates,hooks,cosine_epochs=None)->int`。`StageHooks`包含check_source/snapshot/flush/namespace/location/after_epoch，沿原顺序pending→prepare→reserve→attempt→update→complete→finite，after_epoch负责DEV/保存best，不改变旧分支。只抽现有epoch/batch块，不将数据/报告算法塞入通用循环。

runtime仍SLOT='M-best'。新artifact slots=('M-r5-best','M-r6-best','M-best')，claim一次声明。`SpeckRuntime.select_task(task)`只更新公开上下文；`load_live_state(model,raw,expected)`与`reload_live(raw,expected,*,eval_only=False)`验证完整state并原位copy，CPU schema从live当前state而非另建模型。实际检查对象/parameter groups/state tensor内容/step不变，返回proof。

权威summary保存结构：`curriculum_schema=1`、`models`、`pending`、全局`batch_refs`、`progress`、最终`test`。`progress`含`construction_counts`、`stages`映射r5/r6/r7、`transitions`、`final_reload`。每stage含index/rounds/status/pools/updates/completed_dev_epochs/curves/best/stage_end/persisted_reload。curve含epoch/local/global updates/train_bce/dev/routes/read_tables。best含slot/ref/sha256/bytes/epoch/local/global updates/dev_bce/表路由。以此为固定语义，实装精确key/type由Task1测试契约文件列明供后续消费；仅同一语义内可微调名字，不可更改科学决策。

ledger每行含stage/rounds/epoch/cycle/global_cycle/task/groups/digest/lr/attempted/completed/bce；local cycle0..35999、global0..107999。每epoch7满256+尾8，正常480 ledger；4fresh pool+1TEST+3best，预计488登记，不把预期当实测完整。progress编码上限96KiB，同时corefailure evidence包装不得超128KiB。checkpoint独立schema2绑定完整课程recipe/source/明确stage/best更新数/该stage冻结pools/上游checkpointSHA，不能引用后续增长的bindings。

保守artifact bound约764379330B：340M fresh pool+6553600TEST+5MiB overhead+110592962ledgers+4*64MiB checkpoints（3retained+1replace temp）+32MiB record/report reserve；以实装重算，超过1GiB即阻塞不可扩权。

## Task 1: 产品接入、严格live重载与fake生命周期

**Files:** 上述P产品范围、`cipher-lab/configs/innovation1-speck64-r5-r7-20epoch.json`、P/tests/test_speck64_curriculum_config.py、test_speck64_curriculum.py、test_speck64_live_reload.py；只可机械更新旧source inventory具名断言。不得改核心密码/模型前向/Adam更新/旧数据codec/旧README/无关规则。

**Interfaces:** 消费现有Pools/FixedPairPool/FixedPairReplay/SpeckReplay/score/RunStore/Resources/严格decode_state；生产上述typed配方、train_stage、CurriculumPools和新控制器、live reload、saved-only原生报告与CLI接线。外部helper/renderer依赖精确保存结构必须写入A/product-contract.md（文本，不能夹科学运行）。

- [ ] 1. 记录baseline471tests通过；在改动前捕获所有旧innovation1配置CLI静态输出与旧纯报告golden字节，使用固定fake来源/clock；不跑真实入口。
- [ ] 2. 先写RED配置/静态准入测试：官方20/20/20、顺序/Δ/pins/ns/source overlap/三个slots、向量计数严格相等；近邻更改拒绝；check零科学import/claim/设备探针。
- [ ] 3. 实现新typed配置及exact根接线，保留旧JSON字节；估算和静态CLI GREEN。
- [ ] 4. RED人工state/live重载测试：poison构造/release/restore/add_adam/optimizer.load_state_dict，包含无state参数和tensor step；metadata/key/dtype/shape/finite/buffer错误fail closed。实现CPU schema完整验证后copy，检查对象/绑定/state不变；GREEN。
- [ ] 5. RED阶段数据与完整fake链测试：r7预检先于新cipher/entropy/model构造；r6采样晚于r5reload，stage7再核源；local LR/shuffle0..19；best tie；低轮TEST forbidden；只有最终strict reload后一次TEST；全局计数/退出/存储失败prefix。测试显式封锁speck64、私有熵、公开RNG和真实forward/update。
- [ ] 6. 提取共享stage遍历seam并先核旧fake回归，不改变原顺序。实现新控制器/数据门面/live select_task/owner保存，三stage字段不能以cipher键相互覆盖；加入有限progress门禁与failure evidence。
- [ ] 7. 新report纯saved-only；root load_config/estimate/official/claim三slots/source overlap/start/deadline/final report method/source closure全部接线；新完整配置可static check，无独立阶段CLI。
- [ ] 8. 运行focused GREEN，再guarded全innovation1 tests/Ruff/strict mypy；明确保留已有失败，不删测试或放宽断言。新lifecycle fake应跨真正assemble/reader/train/runtime/owner/TEST seam，不能把整个新控制器mock掉。
- [ ] 9. 旧CLI/report字节对照、干净源码copy的fake CLI闭环；核实际diff/模块依赖/改动范围；A/product-contract.md列明精确owner结构、slots、NPZ header metadata、counts/source和正式config语义。
- [ ] 10. 写实现报告/RED/GREEN日志到本plan工作区，等待独立review；不得commit/push或启动科学。父核对diff并fresh测后才完成Task1。

**Verification commands:** W/cipher-lab cwd；PY=/workspace/blockcipher-structure-adaptive-nd-v3/.superpowers/sdd/four-task-card-1m-recovery/python-runtime/cpython-3.12.15-linux-x86_64-gnu/bin/python3.12；PYTHONPATH= W/cipher-lab/src:W/cipher-lab/plugins:W/cipher-lab/tests:/workspace/blockcipher-structure-adaptive-nd-v3/.venv/lib/python3.12/site-packages；PYTHONDONTWRITEBYTECODE=1/OMP/OPENBLAS/MKL/NUMEXPR/RAYON threads1。
`taskset -c 0,1 "$PY" -B -P -m pytest -q -o addopts= -p plugin_isolation -m 'not science' -p no:cacheprovider plugins/cipher_lab_plugins/innovation1/tests`。
Ruff原环境`--no-cache --no-respect-gitignore`；mypy`--strict --follow-imports=silent --cache-dir=/dev/null`对全部实际产品闭包。禁止bare全仓pytest触发未授权科学。

## Task 2: 最小同步启动与保存文件验收辅助

**Files:** 仅A/{run_control.py,launch_arm.py,retrieve_saved.py,test_helpers.py,helper-report.md,product-contract.md的消费说明}；不改W源码或旧A。可复制参考旧`/workspace/git-archives/blockcipher-structure-adaptive-nd-v3/speck64-r7-40epoch-20261201`四helper/test，原件只读；适配当前三stage精确协议，不另建调度框架。

**Interfaces:** 消费Task1已审查product-contract和静态配方/closure；提供`release_bindings`、不可替换window/marker、一轮exact Git sync→同native CLI、native/SSH/controller各自exit、`verify_saved_records(bound)`纯saved seam、正常严格receipt（沿已审查21key schema若仍适用，额外stage审核放报告scope）。

- [ ] 1. RED验证新配方/计数/3slots/7pool pins/Git原始config/source/static绑定；旧浮动source/parsed-only pins/未来completion/window替换被拒。
- [ ] 2. 适配固定identity/root/config/ref、native43200/window46800；expanded Windows argv<7600；明确PYTHONPATH archive+src+plugins和-P。不新传源码包、不reset/clean/stash，不自动sync恢复。
- [ ] 3. RED合成成功与逐项损坏saved owner：480ledgers/4pool/1TEST/3best、108000local/globalLR、60DEV/stage-local最低BCE/tie/三reload/连续optimizer proof/来源。只rawSHA/ZIP NPYheaders/json，禁止np.load/torch.load/evaluate/cipher。
- [ ] 4. 适配saved verifier与报告byte-exact seam，488只是预期静态清单；实际hash核对每个登记文件，旧r7输入不复制注册。缺exit/partial不伪成功。
- [ ] 5. focused unittest、Ruff、helper独立review；父fresh复测及freeze后才允许调用。产出helper-report.md列明实际scope、命令、exit和未动态PowerShell边界。

## Task 3: 只读报告、方法/曲线及无覆盖原子发布

**Files:** 仅A/{publish_report.py,test_report.py,renderer-report.md}；不改W/Task2/旧报告；消费Task1 schema与Task2receipt，用固定有限TEXT输入。

**Interfaces:** `load_inputs/validate_inputs/render/publish_atomic/main`保持已审查旧publisher的分层；release freeze允许先UNFROZEN（拒正式IO/发布），父拿实际release rawpins后最小填freeze并复测；输出index.html/report.md/source.json到批准独立目录，无覆盖。

- [ ] 1. RED验证三stage/metrics/曲线/transition/只有7TEST以及部分失败unknown不补0；拒不匹配release/ref/config/source/window/receipt。
- [ ] 2. 固定TEXT新owner/receipt/window/config/source/static/published及必要completion/exit等路径，历史10/40仅引用已保存JSON，禁止artifact路径追踪或model/NPZ读。
- [ ] 3. 方法图明确5→6→7、best weights+stage-end Adam、各20epoch；真实保存曲线标onlineTRAIN；7TEST与旧10/40描述性并列，披露额外低轮预算/单seed/独立TEST/LR/DEV机会，不保证72%。source.json嵌入原TEXT来源与rawhash。
- [ ] 4. 保留原子no-overwrite/ownership/fsync语义。RED/GREEN必须覆盖rename后fsync失败exit2、stdout缺失/写失败exit3、双方无stream也exit3；保留committed paths/hashes/retry=false，不回滚/清外来staging。
- [ ] 5. unittest/Ruff/独立review；父freeze后fresh deterministic guarded render。实际科学结果未到不可fake发布成功。

## Task 4: 父验收、单次发布、正式链与交付

**Files:** 父只改本plan/设计批准记录、plan ledger、A验收/日志/冻结和实际结果报告；仅审查通过的产品/配置/测试/文档进入唯一release commit。任务2/3与产品集成无公共写文件时才可并行。

- [ ] 1. 父fresh focused/fullguarded/static/lint/type、旧字节对照和干净源码CLI；核scope/main-opening status/index。对真实科学性能不做新benchmark/KAT。
- [ ] 2. 独立whole-branch review、helper review、publisher review全部通过；重要问题由原实现代理TDD修复并定向复审。源码保存结构变化必须通知所有消费者并复测，不降级门禁。
- [ ] 3. 父限定git add并在W detached上单次commit；push唯一新ref，exactreadback，独立Gitblob核source闭包/rawconfig/static；helper/renderer填实际freeze重测。原author未配置时仅command-scoped identity，无全局gitconfig更改。
- [ ] 4. fresh full13h窗口arm、preflight host/storage/GPU、唯一sync/launch；stdout/stderr/native-exit基本记录；原生一次三stage CLI。不重试基础设施/科学、不因网络失败自批新窗口。
- [ ] 5. experiment代理只读监控>=300秒间隔、终态报告，权限不含网络/重启/kill；父必要时只读核实native start，PID不能冒充成功；若controller丢失，保留unknown并只在本轮许可内取回现存结果。
- [ ] 6. 完成后取回全部保存登记和日志，调用saved-only seam核原件与byte exact报告，父独立验收不重算；记录实际vector/时间/exits/partial。
- [ ] 7. 原子发布便携报告，复用/启动仅服务result的loopback服务，HTTP字节核验提供链接；无Chromium就不称视觉QA。
- [ ] 8. 核main保存、W clean/source release身份与所有实际注册；ledger关闭，剩余额度不可复用，无新fit/evaluate。

## 执行和审核裁定

项目AGENTS指定编码默认内置general-purpose、code-review独立审核，已经在设计中确认；不再为执行方式二次询问。子代理不commit（覆盖技能模板默认worker commit），父单次发布；profile路由按现有agent定义，不改model switches。所有科学权限仅父在工程门禁通过后调用；实装过程本地无科学行为。

## Self-review

Spec §§1–6→Task1配置/数据/训练与Task2计数；§7职责→Task1seam/Task4diff；§8身份→Task2/4；§9工程→Task1/4；§10权限与交付→Task2/3/4；§11引用→Task3限制。五项Review Focus均有归属测试。接口变动先由Task1列精确contract，不允许helper猜。产品文件/辅助归档互不重叠；计划短于展开代码，不写算法body；模板的频繁commit不适用于本项目单次发布授权。
