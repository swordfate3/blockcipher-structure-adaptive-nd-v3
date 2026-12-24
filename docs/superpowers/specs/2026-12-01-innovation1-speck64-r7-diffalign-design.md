# SPECK64/128 七轮固定单差分 10M 独立训练

用户在“同样差分和1000万数据”后确认：从零独立训练七轮，而非加载六轮或八轮权重。该简短方案已在对话批准；本文件冻结其实现细节，非追加科研许可。

## 方案和范围
- 主方案：SPECK64/128，七轮，单固定Δ `(0x80,0x80000000)`，即packed `0x0000008080000000`；一对密文一个decision。数据/私有key/负类语义沿用已验收fresh8实现。
- 不采用旧六轮跨差分warmstart（混入迁移因素）；不增加同差分六轮预训练或6→7→8阶段（超出本次只测七轮）。不是AutoND/SKNet完整复现或SOTA检验。
- 基于fresh8提交56096e7bd289ca3729c00b4c3dc16ac09da680a0，不引入后来warm6专属路径。新M/Adam，FP32/BCE，1087509参数，同SPECKword/genericnibble表和固定.5/.5前向。
- 新鲜1000万总池=900万TRAIN+100万DEV；不是1000万TRAIN另加100万DEV。各split不复用旧数据/权重；独立私有128位key每pair，两block共享该key，负类随机明文真实加密；公有seed不作为key。
- 10 epochs×1800batch×5000=18000更新/90M训练呈现，cosine.001→.0001；eval512，无早停；十次DEV，实际最低DEV BCE选模严格改善/并列最早；严格磁盘重载后生成/评分全新TEST262144一次。

## 身份和预算
- `SPECK_R7_DIFFALIGN`，namespace `innovation1-speck64-single-pair-v1-20261201-r7-diffalign`。
- config `configs/innovation1-speck64-single-pair-r7-diffalign.json`；id `innovation1-speck64-single-pair-r7-diffalign-20261201-01`。
- root `G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01`。
- 单一新release `release/innovation1-speck64-r7-diffalign-20261201`，本地审查commit/push，Windows仅exactfetch/checkout现有CLI。源码不走SCP。
- GPU0 UUID `GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7`；free≥24000MiB/util≤30%，无设备fallback/安装。
- 恰1fit/retry0。native协作预算8400秒；firstformalpreflight之前开启9000秒总窗口，含同步/训练/取回；不是OS强制进程时限。
- 预期realblocks20524288/null0；forwards100262144；84登记=80ledgers+TRAIN/DEV/TEST+model。源闭包预计127，发布前逐Gitblob核验。
- 若设备忙/同步失败/运行失败/身份异常/超时，即停并报告，不自动重试或开启其他轮数。未知exit不是阴性结果。
- 实际experiment子代理监控本地已保存文本，≥300s一次，终态通知；不SSH/停止/重启/换卡/写入/再派代理。

## 模块职权及验证
配置只新增exact配方/JSON；报告只补七轮标题及本次9M/1M叙述。密码、sampler、model、训练、strictcodec、CLI语义/旧配方不变。继续同Meter/RunStore/_fit，不建执行框架。
本地仅guardedfake/smalltensor；无真实cipher/熵/optimizer/scientificcheckpoint/arrayload/科学前向/GPU。代理无SSH/安装/提交发布权限。
TDD；Ruff/strictmypy/guardedinnovation1及clean-sourceCLI；旧配置check字节不变；独立审查后主控验收。运行后savedbytes/SHA/NPYheaders/counts/exit/minDEV/reload核验，不本地evaluate/rescore。

## 交付和结论
输出 `/workspace/result/innovation1-speck64-r7-diffalign-20261201/{report.md,index.html,source.json}`，有方法图、实际DEV曲线与TEST图及来源限制；原始产物原位。原子不覆盖发布，postrename失败如实区分。复用loopback仅result服务并HTTP字节核对，无浏览器QA证据不声称视觉验收。
报告独立随机初始化七轮单seed及新TEST；不把文献逐轮约72%当本次保证，不自动追加epoch/预训练/seed。工程核验不证明科学实现无bug，结果不外推真实部署密码。
