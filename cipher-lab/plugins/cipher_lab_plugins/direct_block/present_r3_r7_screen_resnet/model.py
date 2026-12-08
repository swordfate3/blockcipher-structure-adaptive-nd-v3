"""Approved PRESENT R3-to-R7 one-dimensional residual classifier geometry.

This module owns only the public input rearrangement and the network forward.
It reads no configuration, files, cipher state or labels.
"""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

_INPUT_BITS = 128
_POSITIONS = 16
_HALF_BYTES = 4
_HALF_BYTE_CHANNELS = 8
_CHANNELS = 32
_FLATTEN = 512
_HEAD_HIDDEN = 48
_HEAD_WIDTH = 32


def layout(x: Tensor) -> Tensor:
    """Map 128 MSB0 bits to ordered left/right half-byte channels.

    Columns 0..63 are C7 and columns 64..127 are C7'. Position ``i`` receives
    the four left-nibble bits in channels 0..3 followed by the four right-nibble
    bits in channels 4..7. No endpoint is exchanged and no bit is dropped.
    """
    if not isinstance(x, Tensor) or x.ndim != 2 or x.shape[1] != _INPUT_BITS:
        raise ValueError('input must be a tensor with 128 columns')
    rows = x.shape[0]
    left = x[:, :64].reshape(rows, _POSITIONS, _HALF_BYTES)
    right = x[:, 64:].reshape(rows, _POSITIONS, _HALF_BYTES)
    return torch.cat((left, right), dim=2).permute(0, 2, 1).contiguous()


class _ResidualBlock(nn.Module):
    """One 32-channel 3-wide convolution branch added to its own input."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(_CHANNELS, _CHANNELS, 3, padding=1, bias=False,
                               device='cpu', dtype=torch.float32)
        self.norm1 = nn.BatchNorm1d(_CHANNELS, device='cpu', dtype=torch.float32)
        self.conv2 = nn.Conv1d(_CHANNELS, _CHANNELS, 3, padding=1, bias=False,
                               device='cpu', dtype=torch.float32)
        self.norm2 = nn.BatchNorm1d(_CHANNELS, device='cpu', dtype=torch.float32)

    def forward(self, x: Tensor) -> Tensor:
        hidden = torch.relu(self.norm1(self.conv1(x)))
        return x + torch.relu(self.norm2(self.conv2(hidden)))


class _Student(nn.Module):
    """Eight-channel positional stem, one residual block and a 512/48/32/1 head."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(_HALF_BYTE_CHANNELS, _CHANNELS, 1, bias=False,
                      device='cpu', dtype=torch.float32),
            nn.BatchNorm1d(_CHANNELS, device='cpu', dtype=torch.float32),
            nn.ReLU(),
        )
        self.block = _ResidualBlock()
        self.head = nn.Sequential(
            nn.Linear(_FLATTEN, _HEAD_HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(_HEAD_HIDDEN, _HEAD_WIDTH, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(_HEAD_WIDTH, 1, device='cpu', dtype=torch.float32),
        )

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.stem(layout(x))
        return cast(Tensor, self.head(self.block(hidden).flatten(1)))


def build(seed: int) -> nn.Module:
    """Build one fresh CPU FP32 student with the approved deterministic seed."""
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return _Student()
