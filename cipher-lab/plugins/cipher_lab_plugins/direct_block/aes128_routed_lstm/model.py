"""Three independent old two-layer width-300 LSTMs, with public AES feature bridges.

The 32 nibble tokens each hold four groups of 75 hidden features. Bridges average
features along public bit dependencies over the reals: this is NOT GF(2) XOR,
AES encryption, or a representation of actual secret intermediate states.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ..routed_lstm.model import _lstm
from .geometry import dependency_rows

_TOKENS = 32
_WIDTH = 300
_BITS = 128
_FEATURES = 75


class AesRoute(nn.Module):
    """Parameter-free, full-width normalized dependency sum; buffers are archived."""

    indices: Tensor
    mask: Tensor
    counts: Tensor

    def __init__(self) -> None:
        super().__init__()
        rows = dependency_rows()
        size = max(map(len, rows))
        # Zero padding is masked BEFORE summing, so no duplicate source contributes.
        self.register_buffer('indices', torch.tensor(
            [(*row, *((0,) * (size - len(row)))) for row in rows],
            dtype=torch.long, device='cpu'))
        self.register_buffer('mask', torch.tensor(
            [[index < len(row) for index in range(size)] for row in rows],
            dtype=torch.float32, device='cpu').unsqueeze(-1))
        self.register_buffer('counts', torch.tensor(
            [len(row) for row in rows], dtype=torch.float32, device='cpu').reshape(_BITS, 1))

    def forward(self, states: Tensor) -> Tensor:
        if (states.ndim != 3 or states.shape[1:] != (_TOKENS, _WIDTH)
                or states.dtype != torch.float32):
            raise ValueError('AES route expects FP32 hidden features shaped [N, 32, 300]')
        # reshape accepts the noncontiguous batch_first LSTM output.
        features = states.reshape(states.shape[0], _BITS, _FEATURES)
        gathered = features.index_select(1, self.indices.reshape(-1)).reshape(
            states.shape[0], _BITS, self.indices.shape[1], _FEATURES)
        averaged = (gathered * self.mask).sum(dim=2) / self.counts
        return averaged.reshape_as(states)


class _StructuredLSTM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_lstm(4, 2), _lstm(_WIDTH, 2), _lstm(_WIDTH, 2)])
        self.routes = nn.ModuleList([AesRoute(), AesRoute()])
        self.head = nn.Linear(_WIDTH, _BITS, device='cpu', dtype=torch.float32)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 2 or inputs.shape[1] != _BITS or inputs.dtype != torch.float32:
            raise ValueError('AES routed LSTM expects FP32 inputs shaped [N, 128]')
        first, _ = self.blocks[0](inputs.reshape(inputs.shape[0], _TOKENS, 4))
        second, _ = self.blocks[1](self.routes[0](first))
        final_inputs = self.routes[1](second)
        _, (hidden, _) = self.blocks[2](final_inputs)
        logits: Tensor = self.head(hidden[-1] + final_inputs[:, -1, :])
        return logits


def build(seed: int) -> nn.Module:
    """Fresh CPU FP32 initialization, preserving caller RNG; never load old weights."""
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return _StructuredLSTM()
