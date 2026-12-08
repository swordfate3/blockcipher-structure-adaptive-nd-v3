# CHAM ResNet 20epoch：延长训练周期（用户已确认）

用户要求20epoch并明确批准新周期必要Git发布/SSH/GPU0<=8h/saved取回，最多1fit/retry0。使用同一原始80轮版本CHAM64/128的前25轮、delta(8000,4000,0,0)、同一1048576/131072/262144历史面板、原85025参数WordResNet2/raw64、原init26120411/shuffle26120431/sample26120421。只从原种子新初始化训练20epoch，不载入上次best续训，不重跑旧10epoch或ArxNet。

20epoch共10240updates/23855104forward_rows/0新增cipher/null，batch2048/eval4096，原Adam/clip1/FP32/TF32off/DEV最低BCE平局最早/24BN原实例strictreloadfreeze后晚TEST不变。沿用原cosine规则按20epoch展开.001→.0001，前10epoch轨迹因此不同；10vs20是训练时长+LR周期比较，不是同一轨迹追加10轮。TEST已见/单init探索，不称独立确认/SOTA。

最小模块归属：新20epoch独立config仅epochs从10改20；SavedPanels._bind_cham不再把面板来源实验epochs等同当前候选epochs，但仍校验原source完整配方且原generic/wired best/curves按source.epochs验证，其他采样/尺寸/seed/lr等一致性不放松。现有renderer从保存recipe生成实际epoch/更新/前向预算文案，明确历史ArxNet10epoch与当前20非等预算。模型/训练循环/优化器/decoder/CLI/Config dataclass不改；新增具名人工回归不改旧marks或门禁。

对照直接用已保存10epochResNet TEST65.56015014648438%BCE.6067433248210841/run SHA9498a2482dccbce40eaa093ae337a4b42e16655b9550e8698befb8d37f1f6c8b，只读JSON，不重评权重。历史ArxNet generic50/wired66.6095733643仅上下文，保持source349378BSHA7e381571...。新结果写独立root/id，不覆盖旧证据。

权限定额wall28800/CPU57600/RSS8GiB/output2GiB/CUDA20GiB合作式，GPU0oncefree>=24000MiButil<=30，无fallback/install/额外seed/采样/CPU数值gate/evaluate。Git发布和remote fetch各最多4次同身份有界传输恢复；未知native不重启，FAILED/STOPPED停止。本周期不继承旧未用额度。actualHEAD7282/主linkedindex/历史文件保护，logicalbasecd5eee62。仅复用成功3步控制Git同步→cmd前台CLI→保存件取回；不造新runner/门禁。小改同族已确认设计不再额外方案问答。
