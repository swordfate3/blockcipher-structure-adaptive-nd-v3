# CHAM25 原始 ResNet 单 fit（用户已确认）

目标：第三个ARX任务CHAM-64/128原始80轮版本的前25轮，Δ(8000,4000,0,0)，用同一个85025参数WordResNet(block_words=2)测一次。不是重训ArxNet、不改网络为CHAM专属。自然4×16位输入先保留原字节/MSB0完整64位，再仅重排2×32喂已有网络；无XOR/backstep/接线/截断/填充。

选择复用旧1M面板以直接比较已保存ArxNet：TRAIN1048576/DEV131072/TEST262144、10epochs、batch2048/eval4096，共5120更新/12058624前向行，0新增cipher/null。新9M面板或HIGHT/RC5/RC6会新增采样/算法工作，故本轮不选。旧generic50%、wired66.6095733643%仅历史对照，不重训。与9M SPECK/LEA不能直接比较绝对成绩，TEST已见/单初始化探索，不称SOTA或全轮破解。

原init26120411/shuffle26120431/sample26120421身份保持；source任务domainCHAM2。Adam/clip1/FP32/TF32off/逐更新cosine.001→.0001、DEV最低BCE平局最早、24BN可变buffer原实例strictreload/freeze后晚TEST全部复用。

最小边界：Config新增显式cham-resnet-pairs-src-v1单CHAM，不加字段。已有SavedPanels有限兼容旧7成员NPZ(CHAMuint8[N,2,8],word_bits16,r25,methodarx-pairs-src-v1)；原LEA接口/default行为不变。只bound一次公开run.json+明确selectedsplit，不打开其他任务/旧权重或模型评估。训练只装配原WordResNet2、原loop；已有纯saved renderer分支显示generic/wired/ResNet，不另造reader/model/executor/report复制。

固定source root G:\lxy\shared-m-cipher-nd-runs\20261205-arx-pairs-src-02，id arx-pairs-src-v1-20261205-02，run.json349378B/SHA7e381571a5a02ff9cd92911634d2e5e51d8242fbd77efe3a2abc2481cb57369a。仅CHAM3面板复用；输出仍dataset/CHAM-{split}.npz。

用户“是，测ResNet这个”明确批准必要开发/审查/Git发布/SSH/GPU0最多8h/saved-only取回，全周期只1fit/retry0。无新CPU数值门禁、安装、采样、其他seed/轮数、旧模型重训/evaluate；失败或unknown停。资源同现有wall28800/CPU57600/RSS8GiB/output2GiB/CUDA20GiB合作式上限。临时远端仅Git同步→前台cmd调用已实现CLI→取回，复用已有成功命令模式，不造新控制框架。actualHEAD7282/index/旧产物保护，logicalbase dc34997f。各阶段既有授权连续执行不再逐步询问。
