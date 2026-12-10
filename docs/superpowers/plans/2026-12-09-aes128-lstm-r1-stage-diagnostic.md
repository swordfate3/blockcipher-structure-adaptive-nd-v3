# AES‑128 LSTM 一轮分阶段诊断 Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development，TDD与独立审查。代理不再委派。科学运行只由主控最后交唯一远程负责人，编码代理无GPU／SSH／安装／Git提交权限。

**Goal:** 保留既有接线残差LSTM，拟合K01的initial_ark与subbytes两个目标，保存128位置正确率及e20完整TRAIN表现，定位一轮学习障碍。

**Architecture:** 密码层增加独立明确的S盒前缀API；目标数据、评分及新目标训练时序各在小模块中，复用旧Panel/采样、fit、严格checkpoint和RunStore owner。新报告只消费保存聚合及已绑定历史R1参照，不复制通用runner或改变旧八槽报告。

**Tech Stack:** Python、NumPy、PyTorch，原Cipher Lab CLI及现有验证环境。

**Spec:** `/workspace/blockcipher-structure-adaptive-nd-v3/docs/superpowers/specs/2026-12-09-aes128-lstm-r1-stage-diagnostic-design.md`；用户已“是”确认开发／发布／GPU1单次1h／收件。

## Global Constraints

- 工作树 `.superpowers/sdd/2026-12-09-aes128-lstm-r1-stage-diagnostic/repo` 基于e7e811ed68f831b57d4a329ed2e3ca892ea034df；不动旧模型／结果／主索引。
- 模型直接复用 aes128_routed_lstm.model.build(73)，三块各双层300、32nibbletoken、两公开hidden桥和末token残差；4,017,728参数。不得MLP替代或加载旧权重。
- 仅两个fresh fits：initial_ark=P XOR K0、subbytes=S(P XOR K0)原字节坐标；输入只有P，不教师／课程／中间状态输入。标签与钥留数据侧。
- K01同钥同有序面板TRAIN131072／DEV8192／TEST65536，seed/domain沿用旧AES，SHA核历史同源；同批钥SHA7bd9f2b4723d206e55b8160aac4602c1c432eeedaccc970fdef4f6950b0f5de2。训练e20／batch256／init73／order20261201／FP32 RMSprop不改。
- 两fits20480updates、5652480forwardrows、409600labels＋3publicKAT＝409603realblocks；null0／DEVselection0／retry0。GPU1总3600s，协作截止非硬kill。
- e20durable保存恢复后，复用同一TRAIN panel评价，DEV后再次SHA才一次TEST；不重新生成TRAIN标签。在线TRAIN与e20TRAIN分开。
- 各split保存完整128位置正确计数、bytes内部位准确率、整体bits／blocks／BCE／基线。整体family2同时区间、单位置family256同时区间；不输出标签、正例count、内部真状态或秘密路径。
- 历史C=旧r1-k01只用保存结果，不重训／补评价；缺e20TRAIN／128位置／逐样本错误明确未保存。旧TEST已见，探索诊断非独立确认。

## Review Focus

1. S盒出口坐标必须原字节序、未ShiftRows／MixColumns／K1；用独立NIST公开中间值验证。
2. targets不是round aliases，checkpoint跨目标／旧r1均拒绝；模型固定buffers受严格恢复保护。
3. 初始ARK标签可泄露合成钥，禁止原始标签、labelSHA、逐位正例数、私档路径落公开产物；128correct数可以保存。
4. 同一TRAIN标签只生成一次，e20评价增加的forward必须计量；TEST坏档／DEV失败／截止不冒报成功。
5. 新source清单绑定实际共享模块，stdlibcheck不importnumpy/torch；旧score/report默认行为不变；历史参照身份固定。

### Task 1: 明确标签出口、固定数据、配置和逐位评分

**Files:** modify `cipher-lab/src/cipher_lab/ciphers/aes128.py`（增加独立API，不改旧行为）；create `plugins/cipher_lab_plugins/direct_block/aes128_stage_diagnostic/{__init__,config,data,score}.py`，newJSON `configs/direct-block-aes128-stage-diagnostic.json`；newtests `test_aes128_stage_{data,score}.py`及公开出口测试 `test_aes128_stage_prefix.py`。

**Interfaces:** `aes128.initial_layers(plaintexts:uint8[N,16], key:bytes)->dict[str,uint8[N,16]]`返回恰好initial_ark和subbytes两新副本；严格批上限65536，旧encrypt_prefixes不变。`data.production(meter)->Panels`，`.panel(target:str,split:str)->Panel`复用旧Panel类，`.key_audit`公开摘要。`score.measure(labels,logits,*,positive_counts,train_rows)->dict`、`score.valid_metrics(value,rows)->bool`，既有aggregate结构仅加model内`positions`，每项`correct_bits,total_bits,accuracy,ci_lo,ci_hi`，constant保持原聚合以免重复统计和超128KiB失败证据上限；model整体ci用family2；共享score可加可选family参数默认8以避免重复BCE实现，旧调用默认原样。

- [ ] RED：公开ARK/SubBytes答案、边界／不改输入；fakeprovider两目标三split请求一次、明文SHA同历史、钥仅闭包、故障链脱敏；人工128位score分母和位置聚合一致、label正例不公开、family2/256。
- [ ] 实现最小接口，目标label生成按块每次reserve/complete；每target计一次label block，公共KAT由trainer独立计3。复用旧采样domain／seed／keyslot，固定keyarchiveSHA且同sourcekeyaudit。config新RUNID innovation2-aes128-stage-diagnostic-20261209／METHOD direct-block-aes128-stage-diagnostic-v1／SOURCEenv AES128_STAGE_DIAGNOSTIC_SOURCE_SHA256，32MiB checkpoint。配方完整计量、固定模型identity／wiringSHA、target语义和历史C参照只读记录。
- [ ] 单线程guardedpytest、Ruff、strictmypy通过；无正式钥／采样／GPU／真实优化器更新；写task1report并停审查。

### Task 2: 目标身份runtime、完整TRAIN评价与CLI

**Files:** new `aes128_stage_diagnostic/{runtime,training,cli}.py`，tests `test_aes128_stage_cycle.py`；必要仅共享AESsource/owner窄参数不改公共契约。

**Interfaces:** runtime `make_engine(device,target,arm)->fit.Engine`直接build(73)和_MatchedEngine，identity `{METHOD}/{target}/e20`、32MiB；production组装与新training。training `.run(meter,store,summary,*,gate,make_panels,make,measure=score.measure)`支持人工替身，保存`arms[target]`及`cells[target]={train,dev,test,panel_audit}`，summaryidentity含新MODEL/wiring。

- [ ] RED假engine两目标小生命周期：保留同TRAIN对象、fit_final→严格reload→整个TRAINpredict→DEV→再次readSHA→TEST→commit；所有计量精确，坏档／错目标／DEV／source／截止安全。
- [ ] 新trainer有实际新科学时序，复用fit/RunStore/predict_batch/reload_best，不复制CLIowner；新CLI复用已参数化AESowner并callbacks，sources强制新包与共享实际模块，stdlibcheckVALID。fresh目标engine不复用已消耗正式权重。
- [ ] 公开gate原AES6出口KAT1block＋新initial_layers每目标各1公开fixtureblock，共3，答案独立公开。DATA真秘密只生产阶段读，开发testfake。
- [ ] fixed20完整成功要求两cells／严格模型SHA和e20／20480updates5652480rows409603blocks、publickey/历史panel身份；失败只保留完成cell，无信号不重试。
- [ ] guardedfixtures／Ruff／strictmypy；无额外真实optimizer更新，runtime仅检查构造／恢复可用人工archive；写task2report停审查。

### Task 3: saved-only报告、最终验收、固定发布与唯一运行

**Files:** new `aes128_stage_diagnostic/report.py`、tests`test_aes128_stage_report.py`，必要小型历史`reference.py`记录绑定runSHA和旧r1-k01保存聚合；provenance/设计/计划/进度小文档。启动脚本仅任务目录，不科学源码经SSH。

- [ ] RED saved人工fixture：任意状态错目标/模型身份拒绝，缺TEST不补50，TRAIN在线与e20不同，128位顺序/分母／两fam区间一致；历史C仅保存TEST／DEV／onlineTRAIN，缺e20TRAIN/positions显示未保存。
- [ ] 报告生成中文report.md/index.html/source.json，含三目标流程图、保存的整体TRAIN/DEV/TEST图及128位置图/表、基线、限制；绑定真实run和checkpointSHA，绝不读取权重／钥／标签／再算指标。
- [ ] 主控复核实际diff/依赖、组合Ruff/mypy/pytest、干净CLI和人工小闭环，独审。不要启用旧已关闭两步fixture；本批工程最多人工两步若确需新计数须明确记录，不重复旧额度。
- [ ] 定范围commit／push新release，逐件源码及config与Gitblob核验；唯一远程负责人复用标签私档、现场GPU1／PSParser／sourcepins，原生CLI恰一次，3600s，零正式重试。
- [ ] terminal后manifest/SFTP取回work实际文件，不钥／标签／源码；主控独立核SHA／身份／计量／双退出，只读保存结果发布原件HTTP200；更新账本，无自动evaluate／扩实验。
