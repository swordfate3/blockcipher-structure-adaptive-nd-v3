# SPECK64/128 ResNet 4→8渐进训练设计

## 已确认目标、方案与边界
用户在完整短设计后回复“是”：原85025参数WordResNet(2)，4→5→6→7→8，每级10epochs，只有4轮随机初始化；各级严格重载本级DEV最低BCE的全部参数+24 BN buffers，平局最早；下一阶段fresh Adam、重启本级cosine。不是知识蒸馏，不调用外部教师或历史模型。最后且仅8轮TEST；不重跑scratch。比较已保存scratch49.9614715576%，不称预算匹配、盲确认或论文复现。

候选：①已选4→8五阶段10epochs，测试课程路线；②单7→8省预算但不回答全链问题；③每级40epochs更近部分论文预算但本轮不选。使用原CLI/plugin/模型/steps/Meter/RunStore/严格codec，不复制执行器、模型或引入通用workflow。

## 科学合同
- Task各级SPECK64/128 first r rounds，Δ(128,2147483648)，raw单C0/C1全64位MSB0→4×32；每pair同key，pair间独立128位key，平衡标签，负类独立明文后真实加密。
- 每级TRAIN9000000、DEV1000000；只最终r8 TEST262144；batch5000/eval512；init26111741/sample26111742/shuffle26111743。r4生成分域[seed,4,split]，shuffle按[shuffle_seed,round,epoch]；r5/r6/r7/r8保存输入复用。sample seed非秘密key种子。
- Adam β(.9,.999)/eps1e-8/wd0/amsgradFalse/clip1/FP32/TF32off；每级18000update cosine.001→.0001。本级10epochs执行完再恢复best，保留同一model/Parameter/buffer对象，下一阶段重建optimizer而非继承stage-end moments。
- 一条链5阶段fit、一次初始化/五个Adam/5个best重载、50个完整DEV选择机会；总90000updates/500262144forward_rows。只r4生成10M对=20M real_blocks；null0。已有r5/r6/r7输入若文件缺失/不符则本周期停止，不默默扩采样或换来源；兼容元数据已发现，r4未找到兼容面板故唯一新生成阶段。此实现收紧于用户允许的“缺失才生成”，不扩大上界。
- 一次原生run，GPU0 UUID GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7，合作wall总28800s/CPU57600s/RSS8GiB/output2GiB/CUDA20GiB；非OS硬限。单次freshGPU准入free≥24000MiB/util≤30%。无warmup/CPU numerical gate/安装/科学retry/extra seed/epoch/teacher。
- 每stage最低完整DEV BCE/earliest，checkpoint身份包括stage/task/upstream selected SHA；r4upstream=None，仅新run自有checkpoint可加载。r8选优strict reload+eval/freeze后才读取其TEST。低轮不生成/读取TEST，历史TEST logits只作opaque bytes保存。
- FAILED/STOPPED/UNKNOWN立即停止，不追加或重启。8轮成功/近随机均结束合同；单seed探索，不证明Bayes上限或普适机制。所有TEST已观察，结果解释披露。

## 数据证据
固定旧源仅取JSON和panel bytes，不读取旧weights或分数用于训练。
1. r5/r6：G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-r5-r7-20epoch-01，id innovation1-speck64-r5-r7-20epoch-20261201-01，JSON146598B/SHA41a0419892287c5257f998d48308a83446b8164cd39e099ace6a516a5863e2bc。schema2 metadata含stage/task/recipe；r5TRAIN153020750/fabea37f00e4918854fb5fc41e72ae8b8d2eb2a36c9eef87eb5dfb702001ef16，DEV17020748/8a9901a2b4462c6280d4f568b0f60540bb27d239bdab7781d6f4d3895121b944；r6TRAIN153020750/383c2556f2577282185f2dcf809eeb8fa27a9a31a69113e9e063d72c4fbaa594，DEV17020748/a20acf23685e23db98022028abc893b62d855bd72429414e46f070546d65d037。
2. r7：G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01，id innovation1-speck64-single-pair-r7-diffalign-20261201-01，JSON38948B/SHA9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08。TRAIN153017420/5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee，DEV17017418/3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533。TEST不读。
3. r8：已有SpnSavedPanels固定SPECK源，JSON38954B/df41369af222589eaa0305fc4a030b0a1823c6c946aab0e19d419f16addd9502及三panel pins复用不改。
source JSON只作协议身份。正式前核对应已存二进制SHA，不本地解码。

## 模块职权与最小接入
- arx_pairs/config.py：新有限method speck-resnet-curriculum-src-v1，tasks固定r4..8，无自由stage registry；旧Config/method输出不变。现source fields仍指r8，r5..7固定来源由窄provider保存。
- arx_pairs/curriculum_panels.py（必要新增）：有限r5/r6/r7只读JSON绑定+懒panel；r8组合原SpnSavedPanels（仅用于面板），复用decode_panel/_pinned/_array，不复制codec；输入config/destination，输出stage+split bytes/C/y/pin及公开provenance。不训练，不写source，不打开未选TEST/模型。源/目标普通G:不同兄弟，拒绝reparse和已知alias；不新增通用路径沙箱，不宣称修复任意SUBST风险。
- training.py：在同一原循环最小接入curriculum，构造一次WordResNet，stage唯一slot与dataset名；r4复用sample_pairs/encode/save既有分支，r5..8provider；复用train_step/BestSelection/checkpointencode/decode；阶段末best restore，最终才freeze/TEST。不另建executor，其他method行为不变。
- application.py：装配唯一source/provider/store/meter，预算精确90k/500262144/20M，模型槽SPECK-r4-resnet-best…r8；sourceclosure加入新文件；只为本method注入SPECKoracle/privatebytes，check保持纯stdlib零probe/claim。
- innovation1/report.py：窄saved-only renderer，显示5stage×10curves、stage选优/继承链/实际预算/最终TEST/限制，不选模或重算。
- 模型、training/steps、cipher、checkpoint/weights decoder不修改；core不依赖plugin。

## 验证与交付
工程只named fake/static suites（plugin_isolation -m not science），Ruff/strictmypy/干净源码CLI及自含人工panel/Fake NN。不得重开旧数值门禁；父独立fresh与task/whole review，不以fake证明科学成功。
Git只本地exact reviewedpaths+本spec/plan，logicalbase57e9a5b154df0e98ac7d992bc10b62020f84f0d5，actualHEAD7282及双index/无关files/旧refs不变，push≤4/fetch≤4。远端Git同步→一个foreground nativeCLI→保存件SCP；无sourceSCP、调度器、watchdog、install。id speck-resnet-curriculum-src-v1-r4-r8-20261208-01；root G:\lxy\shared-m-cipher-nd-runs\20261208-resnet-speck-r4-r8-01。
原始件接收B/runs/received/id/，验收仅JSON/SHA/Git/nativeexit/完整manifest+COUNT/HTTP，无np.load/torch.load/新label或forward/evaluate。/workspace/result/speck-resnet-curriculum-r4-r8-20261208/保留report.md/index.html/source.json、实际曲线与方法图；HTTP字节核对不是browserQA。闭合权限，不自动追加。
