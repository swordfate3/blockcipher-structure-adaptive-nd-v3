"""Recurrent 64-logit models with public routing of learned hidden features."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .geometry import (
    _SKINNY_ROW_INPUTS,
    _SKINNY_SHIFT_ROWS,
    _SPECK_PREFIX_STEPS,
    _WORD_BITS,
    _WORD_GATHERS,
)

_WIDTH = 300
_HALF = _WIDTH // 2


def _lstm(input_size: int) -> nn.LSTM:
    return nn.LSTM(input_size, _WIDTH, num_layers=2, batch_first=True,
                   dropout=0., device='cpu', dtype=torch.float32)


def _linear(input_size: int, output_size: int) -> nn.Linear:
    return nn.Linear(input_size, output_size, device='cpu', dtype=torch.float32)


def _plaintext_sequence(inputs: Tensor, lanes: int) -> Tensor:
    if inputs.ndim != 2 or inputs.shape[1] != 64 or inputs.dtype != torch.float32:
        raise ValueError('routed64 expects FP32 inputs shaped [N, 64]')
    if lanes == 4:
        return inputs.reshape(inputs.shape[0], 16, lanes)
    # Pair position j of the high word with position j of the low word.
    return inputs.reshape(inputs.shape[0], lanes, _WORD_BITS).transpose(1, 2).contiguous()


class _SimonRoute(nn.Module):
    indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        gathers = _WORD_GATHERS['simon']
        self.register_buffer('indices', torch.tensor(sum(gathers, ()), dtype=torch.long,
                                                     device='cpu'), persistent=False)
        self.mix = _linear(3 * _HALF, _HALF)

    def forward(self, features: Tensor) -> Tensor:
        x, y = torch.split(features, _HALF, dim=-1)
        rot1, rot8, rot2 = torch.split(x.index_select(1, self.indices), _WORD_BITS, dim=1)
        new_x = self.mix(torch.cat((y, 4.0 * (rot1 * rot8), rot2), dim=-1))
        return torch.cat((new_x, x), dim=-1)


class _SkinnyRoute(nn.Module):
    indices: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('indices', torch.tensor(_SKINNY_SHIFT_ROWS, dtype=torch.long,
                                                     device='cpu'), persistent=False)
        self.mix = nn.ModuleDict({
            str(row): _linear(len(reads) * _WIDTH, _WIDTH)
            for row, reads in enumerate(_SKINNY_ROW_INPUTS) if len(reads) > 1
        })

    def forward(self, features: Tensor) -> Tensor:
        rows = torch.split(features.index_select(1, self.indices), 4, dim=1)
        outputs = []
        for row, reads in enumerate(_SKINNY_ROW_INPUTS):
            column_inputs = tuple(rows[source] for source in reads)
            outputs.append(column_inputs[0] if len(reads) == 1 else
                           self.mix[str(row)](torch.cat(column_inputs, dim=-1)))
        return torch.cat(outputs, dim=1)


def _prefix_carry(generate: Tensor, propagate: Tensor) -> Tensor:
    """Compute exclusive MSB0 carry along the token axis of [B, 32, features]."""
    # c[j] sees only positions j+1 through 31. Each pair represents the affine
    # map c -> g + p*c. Compose adjacent intervals with doubling stride.
    g, p = generate[:, 1:], propagate[:, 1:]
    for distance in _SPECK_PREFIX_STEPS:
        g = torch.cat((g[:, :-distance] + p[:, :-distance] * g[:, distance:],
                       g[:, -distance:]), dim=1)
        if distance != _SPECK_PREFIX_STEPS[-1]:
            p = torch.cat((p[:, :-distance] * p[:, distance:], p[:, -distance:]), dim=1)
    return torch.cat((g, torch.zeros_like(generate[:, :1])), dim=1)


class _SpeckRoute(nn.Module):
    ror8: Tensor
    rol3: Tensor

    def __init__(self) -> None:
        super().__init__()
        ror8, rol3 = _WORD_GATHERS['speck']
        self.register_buffer('ror8', torch.tensor(ror8, dtype=torch.long, device='cpu'),
                             persistent=False)
        self.register_buffer('rol3', torch.tensor(rol3, dtype=torch.long, device='cpu'),
                             persistent=False)
        self.carry_features = _linear(2 * _HALF, 2 * _HALF)
        self.mix_high = _linear(3 * _HALF, _HALF)
        self.mix_low = _linear(2 * _HALF, _HALF)

    def forward(self, features: Tensor) -> Tensor:
        x, y = torch.split(features, _HALF, dim=-1)
        a, r = x.index_select(1, self.ror8), y.index_select(1, self.rol3)
        carry_features: Tensor = self.carry_features(torch.cat((a, y), dim=-1))
        generate, propagate = torch.split(carry_features.sigmoid(), _HALF, dim=-1)
        carry = _prefix_carry(generate, propagate)
        new_x = self.mix_high(torch.cat((a, y, carry), dim=-1))
        new_y = self.mix_low(torch.cat((r, new_x), dim=-1))
        return torch.cat((new_x, new_y), dim=-1)


_ROUTES: dict[str, type[nn.Module]] = {
    'simon': _SimonRoute,
    'skinny': _SkinnyRoute,
    'speck': _SpeckRoute,
}


class _RoutedLSTM(nn.Module):
    def __init__(self, cipher: str, rounds: int) -> None:
        super().__init__()
        self.lanes = 4 if cipher == 'skinny' else 2
        input_sizes = [self.lanes] + [_WIDTH] * (rounds - 1)
        self.blocks = nn.ModuleList([_lstm(size) for size in input_sizes])
        self.routes = nn.ModuleList([_ROUTES[cipher]() for _ in range(rounds - 1)])
        self.head = _linear(_WIDTH, 64)

    def forward(self, inputs: Tensor) -> Tensor:
        sequence = _plaintext_sequence(inputs, self.lanes)
        for index, route in enumerate(self.routes):
            outputs, _hidden = self.blocks[index](sequence)
            sequence = route(outputs)
        _, (hidden, _) = self.blocks[-1](sequence)
        logits: Tensor = self.head(hidden[-1] + sequence[:, -1, :])
        return logits


def build(cipher: str, rounds: int, seed: int) -> nn.Module:
    """Construct a fresh CPU FP32 model while preserving the caller's RNG state."""
    if cipher not in _ROUTES:
        raise ValueError(f'unknown routed64 cipher: {cipher!r}')
    if not isinstance(rounds, int) or rounds not in (2, 3, 4, 6):
        raise ValueError(f'routed64 rounds must be 2, 3, 4 or 6, got {rounds!r}')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return _RoutedLSTM(cipher, rounds)
