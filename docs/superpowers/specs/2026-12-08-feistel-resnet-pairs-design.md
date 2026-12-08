# Feistel 类密码的原始输入 ResNet 对照（简版设计）

用户确认“同一个原始输入 ResNet 在 SIMON/SIMECK 上的表现”，不是 Feistel 式新网络。选用 SIMON64/128 r13、SIMECK64/128 r16，历史固定明文差分均64位0x40，即32位词(0,0x40)。只输入原始 C0/C1，单pair；不调用FeistelSEExpert、relation_words或public_backstep，不加XOR/结构卡/旋转接线。

## 选择与不选择
- **选定：复用WordResNet(block_words=2)，85025参数、现有arx_pairs训练/加载/报告。** 最小补充方法/任务/面板兼容。
- 不选四pair FeistelSEExpert：样本单位与关系特征都改变，不能当单pair ResNet对照。
- 不选Feistel分支新网络：用户明确不是此目标。

## 科学与模块边界
模型及密码实现、数据编码、优化器、训练循环、BN状态恢复均不改。Config仅新增显式方法 `feistel-resnet-pairs-src-v1`，单cipher配置，不加dataclass字段。现有 `saved_spn.py::SpnSavedPanels` 有限扩展兼容同一A/M公开档案的SIMON/SIMECK面板，不复制reader。现有纯saved renderer追加Feistel文案分支，不另复制报告。训练只把同一64位输入raw ResNet接到新任务，WordResNet原class、无新executor。

每task沿用9M TRAIN/1M DEV/262144 TEST、10epochs、batch5000/eval4096、18000updates/100262144forward_rows、0新cipherblocks/null。原Adam/clip1/FP32/TF32off、.001→.0001 update-cosine；DEV BCE最低、平局最早、原模型严格reload/freeze后晚TEST。拟定init SIMON26120811/SIMECK26120812，shuffle26120831/32；sample26111742只身份不采样。每个task最多1fit、科学重试0，不重训M或已完成其他任务。

同输入来源比较历史M：SIMON51.08413696289062%、SIMECK53.26957702636719%，M为4任务联合18epochs/selected10/30epochcosine/1087509params；非等预算探索性比较，TEST已见/单初始化，不声称纯结构归因、SOTA、跨key保证或全轮破解。

## 授权与工程范围
用户已确认科学方案及两次试训目标。当前先做本地开发/具名合成fake/inert测试与审查；不安装、占GPU、SSH或发布，正式运行前一次性补齐本周期GPU/SSH/发布权限与资源上限，不继承旧窗口。旧CPU门禁不重跑、不新造门禁：模型与数值输入路径完全复用，新增逻辑以人工面板/假训练对象验证。已有真实CPU数值证据只是历史兼容依据，不是本次新验证。

已存在的linked worktree继续使用；logical base385214de，实际HEAD7282保留。只保存本轮受影响路径；不reset/clean/stash，不动旧结果/权重/索引/发布refs。远端若获准仍仅Git同步→直接CLI训练→saved-only取回，不新造控制层。
