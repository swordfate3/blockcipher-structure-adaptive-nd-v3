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


def _validate_block_words(block_words: int) -> None:
    if type(block_words) is not int or block_words not in (2, 4):
        raise ValueError('block_words must be an actual int: 2 or 4')


def word_channels(bits: Tensor, *, block_words: int = 2) -> Tensor:
    """Repartition FP32 [N,1,2,32*block_words] into ordered 32-bit words.

    Pair, word and MSB order are preserved (C0L/C0R/C1L/C1R by default).
    This is geometry only, not a binary-value check or an additional feature.
    """
    _validate_block_words(block_words)
    fullbits = 32 * block_words
    if (bits.layout != torch.strided or bits.dtype != torch.float32 or bits.ndim != 4
            or bits.shape[0] < 1 or bits.shape[1:] != (1, 2, fullbits)):
        raise ValueError(f'expected dense FP32 [N,1,2,{fullbits}] with N > 0')
    return bits.reshape(bits.shape[0], 2 * block_words, 32)


def _conv(in_channels: int, kernel: int, filters: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_channels, filters, kernel, padding=kernel // 2, bias=True),
        nn.BatchNorm1d(filters, eps=.001, momentum=.01),
        nn.ReLU(),
    )


class _Residual(nn.Module):
    def __init__(self, filters: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(_conv(filters, 3, filters), _conv(filters, 3, filters))

    def forward(self, inputs: Tensor) -> Tensor:
        return inputs + cast(Tensor, self.layers(inputs))


class WordResNet(nn.Module):
    """Word-aligned graph: 85,025 parameters by default, 85,153 for 128 bits."""

    def __init__(self, *, block_words: int = 2, filters: int = 32, head_hidden: int = 64) -> None:
        _validate_block_words(block_words)
        if (type(filters) is not int or not 32 <= filters <= 512
                or type(head_hidden) is not int or not 8 <= head_hidden <= 512):
            raise ValueError('WORD_RESNET_CAPACITY')
        super().__init__()
        self.block_words = block_words
        self.filters = filters
        self.stem = _conv(2 * block_words, 1, filters)
        self.residual = nn.Sequential(*[_Residual(filters) for _ in range(3)])
        self.head = nn.Sequential(
            nn.Linear(32 * filters, head_hidden, bias=True),
            nn.BatchNorm1d(head_hidden, eps=.001, momentum=.01),
            nn.ReLU(),
            nn.Linear(head_hidden, 1, bias=True),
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
        hidden = self.residual(self.stem(word_channels(bits, block_words=self.block_words)))
        flat = hidden.transpose(1, 2).reshape(bits.shape[0], 32 * self.filters)
        return cast(Tensor, self.head(flat))


class SpeckResNet(WordResNet):
    """Backward-compatible 85,025-parameter SPECK graph with no geometry argument."""

    def __init__(self) -> None:
        super().__init__(block_words=2)
