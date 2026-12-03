"""Single-pair word-aligned author-resnet-connected-v1, returning raw logits.

Reimplements the reference's connected depth=3 graph, not its training recipe.
The reference hidden Dense loop reconnects each iteration to the flattened input:
only the last 1024->64 branch reaches the output, not two serial hidden layers.
Flatten is position-major/channel-minor, matching Keras channels-last ordering.
PyTorch BN uses eps=.001/momentum=.01; its variance details are not a bitwise
Keras reproduction. No sigmoid, kernel penalty or experiment dependencies.
"""
# Source: https://github.com/CodingHsu/SKNetND/blob/4ada48d3db3d1351ed26a157bac16f6a601e03b7/sknet_vs_resnet/train_resnet_distinguisher.py
#
# MIT License
#
# Copyright (c) 2025 CodingHsu
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn


def word_channels(bits: Tensor) -> Tensor:
    """Repartition FP32 [N,1,2,64] into C0L/C0R/C1L/C1R, preserving MSB order.

    This is geometry only, not a binary-value check or an additional feature.
    """
    if (bits.layout != torch.strided or bits.dtype != torch.float32 or bits.ndim != 4
            or bits.shape[0] < 1 or bits.shape[1:] != (1, 2, 64)):
        raise ValueError('expected dense FP32 [N,1,2,64] with N > 0')
    return bits.reshape(bits.shape[0], 4, 32)


def _conv(in_channels: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, 32, kernel, padding=kernel // 2, bias=True),
        nn.BatchNorm1d(32, eps=.001, momentum=.01),
        nn.ReLU(),
    )


class _Residual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(_conv(32, 3), _conv(32, 3))

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs + cast(Tensor, self.layers(inputs))


class SpeckResNet(nn.Module):
    """Fixed 85,025-parameter graph: FP32 [N,1,2,64] -> [N,1] logits."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = _conv(4, 1)
        self.residual = nn.Sequential(*[_Residual() for _ in range(3)])
        self.head = nn.Sequential(
            nn.Linear(1024, 64, bias=True),
            nn.BatchNorm1d(64, eps=.001, momentum=.01),
            nn.ReLU(),
            nn.Linear(64, 1, bias=True),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Glorot Conv/Dense, zero biases and fresh unit-affine BN statistics."""
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm1d):
                layer.reset_parameters()

    def forward(self, bits: Tensor) -> Tensor:
        hidden = self.residual(self.stem(word_channels(bits)))
        flat = hidden.transpose(1, 2).reshape(bits.shape[0], 1024)
        return cast(Tensor, self.head(flat))
