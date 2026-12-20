# uKNIT-BC 参考实现与结构对齐神经网络原型

## 范围

本计划做本地 CPU 合成工程验证，不启动正式训练、GPU、SSH 或论文级评价。
算法确定为公开的 uKNIT-BC（IACR ePrint 2024/1962），官方实现仓库
`https://github.com/syllab-ntu/UKNIT.git`，参数表来源提交
`f6493014fb7326cf3fffa2bb642b26cd59650e4f`。

## 目标

1. 用官方 S 盒、线性层和密钥扩展表实现 uKNIT-BC 参考加解密。
2. 用官方 4 组测试向量核对位序、密钥扩展和加解密一致性。
3. 实现结构对齐的比特超图模型和基线模型。
4. 生成平衡的单比特预测合成数据，验证固定密钥面板上的极小训练流程。

## 文件

- `cipher-lab/plugins/cipher_lab_plugins/uknitbc/tables.py`：官方参数表，转换为内部 LSB0 索引。
- `cipher-lab/plugins/cipher_lab_plugins/uknitbc/structure.py`：参考加解密、结构校验、扩散报告。
- `cipher-lab/plugins/cipher_lab_plugins/uknitbc/data.py`：平衡数据集。
- `cipher-lab/plugins/cipher_lab_plugins/uknitbc/model.py`：`BitHypergraphNet`、`BitMLP`、`NibbleMLP`。
- `cipher-lab/tests/test_uknitbc.py`：官方测试向量、结构、数据、模型测试。

## 科学约束

- 轮密钥、真实中间状态不进入模型输入；模型只读明文比特。
- 本地小试运行只用于工程验证，不外推到全轮或真实系统。
- 不创建正式结果目录，不修改主工作树已有的未提交改动。
