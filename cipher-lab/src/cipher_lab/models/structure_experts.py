"""Three independent complete single-pair experts and a public13-only Top1 router.

W wraps the unchanged SpeckResNet. R/S adapt its connected residual topology to
new single-pair representations, not the old four-pair dedicated networks.
Every expert returns one raw logit; deployment executes only the chosen expert.
"""
# Topology adapted from models/dedicated/speck_resnet.py; upstream notice retained:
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

from collections.abc import Sequence
from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import SpeckResNet
from cipher_lab.representations.experts import (
    nibble_channels,
    rotation_channels,
    validate_expert_public,
    validate_inputs,
)


def _glorot(module: nn.Module) -> None:
    for layer in module.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.BatchNorm1d):
            layer.reset_parameters()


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
        # The second ReLU is before the addition; no post-add activation.
        return inputs + cast(Tensor, self.layers(inputs))


class WordExpert(nn.Module):
    """85,025 parameters; public content never enters the unchanged W graph."""

    def __init__(self) -> None:
        super().__init__()
        self.network = SpeckResNet()

    def forward(self, bits: Tensor, public: Tensor) -> Tensor:
        validate_inputs(bits, public)
        if self.training and bits.shape[0] < 2:
            raise ValueError('expert training requires at least two pairs per batch')
        return cast(Tensor, self.network(bits))


class _RepresentedExpert(nn.Module):
    """Complete independent stem/residual/head, with no task-specific parameters."""

    def __init__(self, channels: int, positions: int) -> None:
        super().__init__()
        self.stem = _conv(channels, 1)
        self.residual = nn.Sequential(*[_Residual() for _ in range(3)])
        self.head = nn.Sequential(
            nn.Linear(positions * 32, 64, bias=True),
            nn.BatchNorm1d(64, eps=.001, momentum=.01),
            nn.ReLU(),
            nn.Linear(64, 1, bias=True),
        )
        _glorot(self)

    def _logits(self, channels: Tensor) -> Tensor:
        # Dense BN needs N>=2; fail before any preceding BN can mutate buffers.
        if self.training and channels.shape[0] < 2:
            raise ValueError('expert training requires at least two pairs per batch')
        hidden = self.residual(self.stem(channels))
        flat = hidden.transpose(1, 2).reshape(channels.shape[0], -1)
        return cast(Tensor, self.head(flat))


class RotationExpert(_RepresentedExpert):
    """85,153 parameters; eight 32-bit raw/difference/public-relation channels."""

    def __init__(self) -> None:
        super().__init__(8, 32)

    def forward(self, bits: Tensor, public: Tensor) -> Tensor:
        return self._logits(rotation_channels(bits, public))


class NibbleExpert(_RepresentedExpert):
    """52,897 parameters; raw and publicly aligned nibble bitplanes."""

    def __init__(self) -> None:
        super().__init__(24, 16)

    def forward(self, bits: Tensor, public: Tensor) -> Tensor:
        return self._logits(nibble_channels(bits, public))


class StructureRouter(nn.Module):
    """275 parameters; one public [13] -> raw scores [3], in W/R/S order."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(13, 16), nn.ReLU(), nn.Linear(16, 3))
        _glorot(self)

    def forward(self, public: Tensor) -> Tensor:
        validate_expert_public(public)
        first = cast(nn.Linear, self.gate[0])
        if public.device != first.weight.device or public.dtype != first.weight.dtype:
            raise ValueError('public card and router must have the same dtype/device')
        scores = cast(Tensor, self.gate(public))
        if scores.shape != (3,) or not bool(torch.isfinite(scores).all()):
            raise ValueError('router must return three finite scores')
        return scores

    def probabilities(self, public: Tensor) -> Tensor:
        """Soft training weights over all three experts, not a singleton softmax."""
        scores = cast(Tensor, self(public))
        return scores.softmax(dim=0)

    def select(self, public: Tensor) -> int:
        """Stable Top1: the first maximum wins, hence W before R before S."""
        return int(self(public).argmax(dim=0).item())


def dispatch(experts: Sequence[nn.Module], index: int, bits: Tensor, public: Tensor) -> Tensor:
    """Consume an already chosen W/R/S index; never construct or call a router."""
    if len(experts) != 3 or type(index) is not int or not 0 <= index < 3:
        raise ValueError('expected three experts and an integer index in 0..2')
    return cast(Tensor, experts[index](bits, public))
