"""Fixed seven-channel WordResNet for precomputed single-pair features."""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor

from cipher_lab.models.dedicated.speck_resnet import WordResNet, _conv


class FeistelPairResNet(WordResNet):
    """Use the original residual stack, position-major readout and initialization."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = _conv(7, 1, self.filters)
        self.reset_parameters()

    def forward(self, features: Tensor) -> Tensor:
        if (features.layout != torch.strided or features.dtype != torch.float32
                or features.ndim != 3 or features.shape[0] < 1 or features.shape[1:] != (7, 32)):
            raise ValueError('expected dense FP32 [B,7,32] with B > 0')
        hidden = self.residual(self.stem(features))
        flat = hidden.transpose(1, 2).reshape(features.shape[0], 32 * self.filters)
        return cast(Tensor, self.head(flat))
