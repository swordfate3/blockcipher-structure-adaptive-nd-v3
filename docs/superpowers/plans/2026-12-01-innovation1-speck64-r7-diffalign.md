# SPECK64 七轮 10M Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development. Tasks are independent by file ownership. Parent alone commits/pushes/launches/accepts.

**Goal:** 注册并执行一次从零训练的七轮单固定差分实验。
**Architecture:** 在56096e7的exact SPECK fresh配方新增一个候选，沿用同一训练和数据；操作helpers与saved-only报告留于本次archive，不进入训练科学路径。
**Tech Stack:** Python3.12 guardedlocal；existingWindowsPython3.13/Torch，GPU0。
**Spec:** docs/superpowers/specs/2026-12-01-innovation1-speck64-r7-diffalign-design.md

## Global Constraints
1fit/retry0，GPU0，native8400/total9000sec；新鲜9MTRAIN/1MDEV/TEST262144；10epochs/18000updates；同模型/表/前向/cipher/labels/选模。local禁止science/SSH/GPU/install/commit；不用旧checkpoint。正式窗口只在全部准备完成后开。所有代理无children。

## Review Focus
- 七轮报告标题字典原不含7：fake render端到端回归。
- nativefresh旧文案误90万/10万：仅新配方9M/1M正确，旧输出不可变。
- exact配置/namespace/id/date/shapepins被误留8：strictadmission/headers/counts/source/regression。
- 上轮localPYTHONPATH缺插件导致验收失败：launch+intake完整environmentfixture/stdlib render预检，禁止科学imports。
- transfer前completion和deadline、post-fsync deadline、atomicpublicationpostrename/stdout失败：保留已审查边界，syntheticregression；没有native0不成功。

### Task 1: 七轮exact配置与native保存报告
**Files:** modify four_single/speck_config.py, four_single/report.py, tests/test_speck64_single_pair.py, tests/test_four_single_replay.py；create configs/innovation1-speck64-single-pair-r7-diffalign.json。
**Interfaces:** `SPECK_R7_DIFFALIGN`按spec由SPECK_R8_DIFFALIGN replace轮数7+newidentity；训练/cipher/model/sourceinventory无变化。exactofficial()/staticcheck自动沿用。native report正确七轮/9M1M，无旧fresh配方字节变化。
- [ ] 写guarded测试exact7/configregistration/refuseround/difference/splitmutations以及fake render七轮正确pooltext；先见RED。
- [ ] 最小实现constant/JSON/title/newrecipeonlyflow，旧行为不改。
- [ ] GREEN+Ruff+strictmypy、full guarded innovation1、old7checksbyteparity和clean-sourceCLI，logs归archive/task1-*。no真实cipher/NNoptimizer/entropy/科学weights/arrays。
- [ ] 自审diff，完成后不commit，父审查。

### Task 2: 一次同步/启动/取回 helper 与独立saved-only renderer
**Files:** archiveonly run_control.py,launch_arm.py,retrieve_saved.py,test_helpers.py,publish_report.py,test_publish.py,helper-report.md,renderer-report.md,task2-*.log。
**Interfaces:** 明确固定newid/ref/root/config；publishedcommit/rawconfig/source/static由parentfreeze，本task不发布/连接。Fresh流程84payload+7heads，NPYheaderonly、opaquept；可参考r8-diffalignhelpers和warm6后续边界修复，不带warm6外部池/metadata逻辑。
- [ ] TDD exact7身份/commandlength<7600/completeenv/cycle8400+9000/SSHtimeout/completionbeforetransfer/lastmomentdeadline/postfsyncdeadline/84files/headerreject/onceonly，STDlibtests fakeonly。
- [ ] 新archivehelpers固定最小复用，不改旧archive/产品；与Task1nonoverlap。run/intake都用Gitworktreecwd+archive/src/plugins显式PYTHONPATH。
- [ ] TDD savedtext-onlyrenderer冻结releaseconfigsource+static/ownerreceipt, allDEVmin/reload/tests/counts/exit、方法图和savedcurves/Wilsonnominal97.5；atomicnooverwriteownedstaging/durability/stdouterror如实，禁止scientificimports/arraymodelreads。
- [ ] GREEN、report/Diffs；交父review，不运行main实参，不联网，不读科学二进制。

### Task 3: Parent acceptance/release/one execution/report
- [ ] fresh parent Task1guarded/Ruff/mypy/checkparity，native+helper/renderer独立reviewpass。
- [ ] freezeapproveddiff，stageonlyknown7paths/configdocs，commitnewreflease/readback；逐127Gitblob/source/rawconfig/static绑定，cleanworktree和mainref/index/statuspreserve。
- [ ] 创建9000swindow→firstpreflight→exactGit同步→existingCLI一次GPU0；capturecontrollerexit/nativeseparate；实际monitor≥300s本地且terminalonly。
- [ ] savedintake核84hashes/headers/minDEV/reload/identity/counts/exits/time；不rescore。接受失败不重训。
- [ ] savedreport原子发布、HTTP200diskbyteexact、rawsource保存；更新账本/关闭permission。
