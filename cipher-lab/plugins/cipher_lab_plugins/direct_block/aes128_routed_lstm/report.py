"""LSTM identity gate and presentation; reuse saved-only AES metrics and renderer."""
from __future__ import annotations

from ..aes128_prediction_frontier import report as original
from . import config

_TITLE = 'AES-128 第 1–4 轮接线残差 LSTM 绝对输出预测'
_FLOW = '''公开 NIST KAT → 同钥跨轮共享的原 AES 明文划分
  ├─ 模型侧 → 32 nibble tokens × 4 bits → 三块 × 双层 300 LSTM → 128 logits
  │           块间两次归一化公开 ShiftRows/MixColumns hidden 桥，传递完整序列
  │           末 token 残差系数 1 → Linear(300,128)
  └─ 标签侧 → 原 AES 数据层：完整非末轮（含 MixColumns），钥只留在标签侧
  ↓
TRAIN → durable e20 保存与严格回读 → DEV → 再核 checkpoint SHA → late TEST → 保存聚合
hidden 桥是实数归一化求和，不是真 AES 或 GF(2) XOR，也不是真实中间状态。'''
_MODEL = ('相同三块 × 双层 300 接线残差 LSTM（32 个 nibble tokens，4,017,728 参数；'
          '两次公开 hidden 桥是归一化实数和，不是真 AES/GF(2) XOR；'
          '完整序列跨块传递，末 token 残差系数 1；不加载 PRESENT 权重，'
          '三块深度固定，不与真实 AES 轮一一对应）')


def validate_complete(saved: dict[str, object]) -> None:
    original.validate_complete(saved, expected_method=config.METHOD,
                               expected_model_identity=config.MODEL_IDENTITY,
                               checkpoint_bytes=config.CHECKPOINT_BYTES)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    return original.report_files(saved, expected_method=config.METHOD,
                                 expected_model_identity=config.MODEL_IDENTITY, title=_TITLE,
                                 flow=_FLOW, model_description=_MODEL,
                                 checkpoint_bytes=config.CHECKPOINT_BYTES)
