# SPECK64/128 八轮差分位置对齐：设计

本设计是用户已确认的单因素设置对照的落盘版本，不扩展已授权范围。

## 目标与取舍
- 基于提交 78870e729a2ee38a09a152625fc27b1e431fdc15 的 1,000 万池设置，只将输入差分由 (0x80,0) 改为 (0x80,0x80000000)，高 X/低 Y 打包为 0x0000008080000000。
- 选择固定 M 从零直训，避免同时引入跨轮 warm-start 或论文模型。论文成绩仅为背景，不称完全复现。
- 配置模块只描述并精确准入新配方；密码、数据、模型、训练、CLI 和报告实现保持不变。新输入是独立配方，输出仍为既有 CLI 数据/模型/报告。

## 科学与预算不变量
- 八轮，单对，每对独立 128-bit key，对内共 key；均衡类，负样本为两条独立随机明文的实际加密。
- TRAIN 9,000,000，DEV 1,000,000，TEST 262,144；固定90/10；TRAIN每轮shuffle；10 epochs，batch5000，18,000更新，TRAIN呈现90,000,000，前向100,262,144，加密20,524,288块。
- 同一参数结构、初始化种子、新 Adam、cosine学习率、0.5/0.5分支和读表；最低DEV BCE选模、并列取早、严格磁盘重载后一次新TEST。
- 私有key为新随机抽取；公共RNG seed含task差分及namespace，所以相同seed配置不意味着逐样本、key或shuffle序列相同。此为独立运行设置对照，不是逐样本配对估计。
- 单次fit，retry0，物理GPU0，训练预算8400秒、同步/运行/取回总9000秒；授权由本次用户“是”提供，不继承旧周期。总窗口从实际开始远程流程计时。协作预算不声称OS硬限。

## 身份与验收
- 新配置 configs/innovation1-speck64-single-pair-r8-diffalign.json。
- run_id innovation1-speck64-single-pair-r8-diffalign-20261130-01；namespace innovation1-speck64-single-pair-v1-20261130-r8-diffalign。
- Windows root G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-diffalign-01，独立发布 refs/heads/release/innovation1-speck64-r8-diffalign-20261130。
- 本地只用人工数据受保护测试，无真实密码、梯度更新、GPU、安装。正式训练仅远端已Git同步CLI。主checkout/index/ref及旧产物保留。
- 核验同步与原生exit、源码与配置、分支表、84注册产物（80 ledgers）、样本数组header、元数据、哈希和保存报告；不load权重/重评分。
- TEST ACC报告97.5% Wilson区间，随机实用区间49.5%–50.5%，BCE参照ln2。只有该单seed/固定设置的结果，不作现实密码或普适不可区分结论。
- 启动后监控交实验子代理，每5分钟最多一次只读检查；完成/失败/超时回报，不在父会话高频轮询。结果写 /workspace/result/ 下独立目录的 report.md/index.html/source.json，并验证本地HTTP。
