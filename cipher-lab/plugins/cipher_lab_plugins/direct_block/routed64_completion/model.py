"""Secret-free public feature routes; legacy multi-block models are returned untouched."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from ..routed64_frontier import model as old
from .geometry import (
    _CHAM_GATHERS,
    _CHAM_PREFIX_STEPS,
    _CHAM_ROTATIONS,
    _SIMECK_GATHERS,
    parameter_count,
)


def _plaintext_sequence(inputs: Tensor, cipher: str) -> Tensor:
    if cipher != 'cham':
        return old._plaintext_sequence(inputs, 4 if cipher == 'skinny' else 2)
    if inputs.ndim != 2 or inputs.shape[1] != 64 or inputs.dtype != torch.float32:
        raise ValueError('routed64 expects FP32 inputs shaped [N, 64]')
    return inputs.reshape(inputs.shape[0], 4, 16).transpose(1, 2).contiguous()


class _SimeckRoute(nn.Module):
    indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('indices', torch.tensor(sum(_SIMECK_GATHERS, ()), dtype=torch.long,
                                                     device='cpu'), persistent=False)
        self.mix = old._linear(450, 150)

    def forward(self, features: Tensor) -> Tensor:
        x, y = torch.split(features, 150, dim=-1)
        r5, r0, r1 = torch.split(x.index_select(1, self.indices), 32, dim=1)
        new_x = self.mix(torch.cat((y, 4.0 * (r5 * r0), r1), dim=-1))
        return torch.cat((new_x, x), dim=-1)


def _prefix_carry16(generate: Tensor, propagate: Tensor) -> Tensor:
    """Exclusive MSB0 carry over 16 tokens, never across feature lanes or with wrap."""
    g, p = generate[:, 1:], propagate[:, 1:]
    for distance in _CHAM_PREFIX_STEPS:
        g = torch.cat((g[:, :-distance] + p[:, :-distance] * g[:, distance:],
                       g[:, -distance:]), dim=1)
        if distance != _CHAM_PREFIX_STEPS[-1]:
            p = torch.cat((p[:, :-distance] * p[:, distance:], p[:, -distance:]), dim=1)
    return torch.cat((g, torch.zeros_like(generate[:, :1])), dim=1)


class _ChamRoute(nn.Module):
    alpha_indices: Tensor
    beta_indices: Tensor

    def __init__(self, bridge_index: int) -> None:
        super().__init__()
        alpha, beta = _CHAM_ROTATIONS[bridge_index]
        for name, shift in (('alpha_indices', alpha), ('beta_indices', beta)):
            gather = _CHAM_GATHERS[0 if shift == 1 else 1]
            self.register_buffer(name, torch.tensor(gather, dtype=torch.long, device='cpu'),
                                 persistent=False)
        self.carry_features = old._linear(150, 150)
        self.mix = old._linear(225, 75)

    def forward(self, features: Tensor) -> Tensor:
        x0, x1, x2, x3 = torch.split(features, 75, dim=-1)
        a = x1.index_select(1, self.alpha_indices)
        carry_features: Tensor = self.carry_features(torch.cat((x0, a), dim=-1))
        generate, propagate = torch.split(carry_features.sigmoid(), 75, dim=-1)
        carry = _prefix_carry16(generate, propagate)
        tail = self.mix(torch.cat((x0, a, carry), dim=-1)).index_select(1, self.beta_indices)
        return torch.cat((x1, x2, x3, tail), dim=-1)


class _CompletionLSTM(nn.Module):
    def __init__(self, cipher: str, rounds: int) -> None:
        super().__init__()
        self.cipher = cipher
        lanes = 4 if cipher in ('skinny', 'cham') else 2
        self.blocks = nn.ModuleList([old._lstm(size)
                                     for size in [lanes] + [300] * (rounds - 1)])
        self.routes = nn.ModuleList([_ChamRoute(j) if cipher == 'cham' else _SimeckRoute()
                                     for j in range(rounds - 1)])
        self.head = old._linear(300, 64)

    def forward(self, inputs: Tensor) -> Tensor:
        sequence = _plaintext_sequence(inputs, self.cipher)
        for index, route in enumerate(self.routes):
            outputs, _ = self.blocks[index](sequence)
            sequence = route(outputs)
        _, (hidden, _) = self.blocks[-1](sequence)
        # R1 has only 2/4 input lanes, so it deliberately has no hidden300 residual.
        readout = hidden[-1] if not self.routes else hidden[-1] + sequence[:, -1, :]
        logits: Tensor = self.head(readout)
        return logits


def build(cipher: str, rounds: int, seed: int) -> nn.Module:
    """Build CPU FP32 R1..4 without consuming the caller's random-generator state."""
    parameter_count(cipher, rounds)  # Validate before legacy dispatch, including bool rejection.
    if cipher in ('simon', 'skinny', 'speck') and rounds > 1:
        return old.build(cipher, rounds, seed)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return _CompletionLSTM(cipher, rounds)
