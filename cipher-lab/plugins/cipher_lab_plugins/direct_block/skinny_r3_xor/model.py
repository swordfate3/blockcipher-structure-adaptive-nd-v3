"""Routed64 recurrent backbone with two four-bit fixed-product bridges."""
from __future__ import annotations

import json
from hashlib import sha256

import torch
from torch import Tensor, nn

from ..routed64_frontier.geometry import _SKINNY_ROW_INPUTS, _SKINNY_SHIFT_ROWS
from ..routed64_frontier.model import _WIDTH, _linear, _RoutedLSTM

_SOFT_BITS = 4


class _SoftXorMix(nn.Module):
    indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('indices', torch.tensor(_SKINNY_SHIFT_ROWS, dtype=torch.long,
                                                     device='cpu'), persistent=False)

    def forward(self, soft: Tensor) -> Tensor:
        rows = torch.split(soft.index_select(1, self.indices), 4, dim=1)
        mixed = []
        for first, *rest in _SKINNY_ROW_INPUTS:
            product = rows[first]
            for source in rest:
                # With 0 -> +1 and 1 -> -1, multiplication at the endpoints is XOR.
                product = product * rows[source]
            mixed.append(product)
        return torch.cat(mixed, dim=1)


class _SoftXorBridge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.project = _linear(_WIDTH, _SOFT_BITS)
        self.mix = _SoftXorMix()
        self.expand = _linear(_SOFT_BITS, _WIDTH)

    def forward(self, features: Tensor) -> Tensor:
        projected: Tensor = self.project(features)
        mixed = self.mix(projected.tanh())
        lifted: Tensor = self.expand(mixed)
        return lifted


def _require_skinny(cipher: str) -> None:
    if cipher != 'skinny':
        raise ValueError(f'fixed XOR expects the skinny cipher, got {cipher!r}')


def build(cipher: str, rounds: int, seed: int) -> nn.Module:
    """Build CPU FP32 weights with the original SKINNY R3 backbone/readout seed draws."""
    _require_skinny(cipher)
    if type(rounds) is not int or rounds != 3:
        raise ValueError(f'fixed XOR expects 3 rounds, got {rounds!r}')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        # The original bridges consume RNG draws before the head is initialized.
        model = _RoutedLSTM(cipher, rounds)
        for index in range(len(model.routes)):
            model.routes[index] = _SoftXorBridge()
    return model


def wiring_sha(cipher: str) -> str:
    """Hash the versioned fixed product, bit width, and public indices."""
    _require_skinny(cipher)
    wiring = ('skinny-r3-fixed-xor/v1/skinny', _SOFT_BITS, _SKINNY_SHIFT_ROWS, _SKINNY_ROW_INPUTS)
    return sha256(json.dumps(wiring, separators=(',', ':')).encode('ascii')).hexdigest()
