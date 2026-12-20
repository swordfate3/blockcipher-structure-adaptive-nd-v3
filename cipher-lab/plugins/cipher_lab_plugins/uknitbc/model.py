"""Structure-informed neural models for the uKNIT-BC single-bit task."""
from __future__ import annotations

from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab_plugins.uknitbc.structure import (
    BITS,
    LINEAR_ROUNDS,
    NIBBLES,
    ROUNDS,
    UknitStructure,
)


def _validate_inputs(inputs: Tensor, width: int = BITS) -> None:
    if (
        not isinstance(inputs, Tensor)
        or inputs.layout != torch.strided
        or inputs.ndim != 2
        or not inputs.shape[0]
        or inputs.shape[1] != width
        or inputs.device.type != 'cpu'
        or inputs.dtype != torch.float32
        or not bool(((inputs == 0) | (inputs == 1)).all())
    ):
        raise ValueError(f'expected nonempty CPU FP32 binary input shape [N,{width}]')


class BitMLP(nn.Module):
    def __init__(self, *, input_width: int = BITS, hidden: int = 128) -> None:
        super().__init__()
        if type(input_width) is not int or input_width <= 0:
            raise ValueError('input_width must be positive')
        if type(hidden) is not int or hidden <= 0:
            raise ValueError('hidden must be positive')
        self._input_width = input_width
        self.layers = nn.Sequential(
            nn.Linear(input_width, hidden, device='cpu', dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, hidden, device='cpu', dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, 1, device='cpu', dtype=torch.float32),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        _validate_inputs(inputs, self._input_width)
        logits = cast(Tensor, self.layers(inputs)).squeeze(-1)
        if logits.shape != (inputs.shape[0],) or not bool(logits.isfinite().all()):
            raise ValueError('invalid logits')
        return logits


class NibbleMLP(nn.Module):
    nibble_weights: Tensor

    def __init__(self, *, d_model: int = 16, hidden: int = 128) -> None:
        super().__init__()
        if type(d_model) is not int or d_model <= 0:
            raise ValueError('d_model must be positive')
        if type(hidden) is not int or hidden <= 0:
            raise ValueError('hidden must be positive')
        self._d_model = d_model
        self.embedding = nn.Embedding(
            16, d_model, device='cpu', dtype=torch.float32
        )
        self.layers = nn.Sequential(
            nn.Linear(NIBBLES * d_model, hidden, device='cpu', dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, hidden, device='cpu', dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, 1, device='cpu', dtype=torch.float32),
        )
        self.register_buffer(
            'nibble_weights',
            torch.tensor((1.0, 2.0, 4.0, 8.0), dtype=torch.float32, device='cpu'),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        _validate_inputs(inputs)
        batch = inputs.shape[0]
        nibbles = inputs.reshape(batch, NIBBLES, 4)
        weights = self.nibble_weights.view(1, 1, 4)
        indices = (nibbles * weights).sum(dim=-1).round().long()
        embedded = cast(Tensor, self.embedding(indices)).reshape(batch, NIBBLES * self._d_model)
        logits = cast(Tensor, self.layers(embedded)).squeeze(-1)
        if logits.shape != (batch,) or not bool(logits.isfinite().all()):
            raise ValueError('invalid logits')
        return logits


class BitHypergraphNet(nn.Module):
    l_triples: Tensor

    def __init__(
        self,
        spec: UknitStructure,
        *,
        rounds: int,
        target_bit: int,
        d_model: int = 32,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        if type(rounds) is not int or not 1 <= rounds <= ROUNDS:
            raise ValueError('rounds must be in [1, 12]')
        if type(target_bit) is not int or not 0 <= target_bit < BITS:
            raise ValueError('target_bit must be in [0, 63]')
        if type(d_model) is not int or d_model <= 0:
            raise ValueError('d_model must be positive')
        if type(hidden) is not int or hidden <= 0:
            raise ValueError('hidden must be positive')
        self.rounds = rounds
        self.target_bit = target_bit
        self.d_model = d_model
        self._mix_indices = (
            tuple(range(rounds)) if rounds < ROUNDS else tuple(range(ROUNDS - 1))
        )
        triples = tuple(
            tuple(tuple(col for col in row) for row in spec.linear_rows[r])
            for r in range(LINEAR_ROUNDS)
        )
        self.register_buffer(
            'l_triples',
            torch.tensor(triples, dtype=torch.long, device='cpu'),
            persistent=False,
        )
        self.bit_embed = nn.Linear(1, d_model, device='cpu', dtype=torch.float32)
        self.pos_embed = nn.Parameter(
            torch.randn(BITS, d_model, dtype=torch.float32, device='cpu') * 0.02
        )
        self.nibble_mlp = nn.Sequential(
            nn.Linear(4 * d_model, hidden, device='cpu', dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, 4 * d_model, device='cpu', dtype=torch.float32),
        )
        self.nibble_film = nn.Embedding(
            rounds * NIBBLES, 8 * d_model, device='cpu', dtype=torch.float32
        )
        nn.init.zeros_(self.nibble_film.weight)
        self.mix_mlp = nn.Sequential(
            nn.Linear(3 * d_model, hidden, device='cpu', dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, d_model, device='cpu', dtype=torch.float32),
        )
        self.mix_round = nn.Parameter(
            torch.zeros(rounds, d_model, dtype=torch.float32, device='cpu')
        )
        self.mix_pos = nn.Parameter(
            torch.zeros(BITS, d_model, dtype=torch.float32, device='cpu')
        )
        self.norm1 = nn.LayerNorm(d_model, device='cpu', dtype=torch.float32)
        self.norm2 = nn.LayerNorm(d_model, device='cpu', dtype=torch.float32)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, hidden, device='cpu', dtype=torch.float32),
            nn.GELU(),
            nn.Linear(hidden, 1, device='cpu', dtype=torch.float32),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        _validate_inputs(inputs)
        batch = inputs.shape[0]
        d = self.d_model
        h = self.bit_embed(inputs.unsqueeze(-1)) + self.pos_embed.unsqueeze(0)
        film_scale = 4 * d
        for r in range(self.rounds):
            q = h.reshape(batch, NIBBLES, 4 * d)
            u = cast(Tensor, self.nibble_mlp(q))
            film = self.nibble_film.weight.reshape(
                self.rounds, NIBBLES, 8 * d
            )[r]
            gamma = film[:, :film_scale].unsqueeze(0)
            beta = film[:, film_scale:].unsqueeze(0)
            u = u * (1.0 + gamma) + beta
            h = self.norm1(h + u.reshape(batch, BITS, d))
            if r in self._mix_indices:
                triples = self.l_triples[r]
                a = h[:, triples[:, 0], :]
                b = h[:, triples[:, 1], :]
                c = h[:, triples[:, 2], :]
                mixed_input = torch.cat((a, b, c), dim=-1)
                mixed = cast(Tensor, self.mix_mlp(mixed_input))
                mixed = (
                    mixed
                    + self.mix_round[r].view(1, 1, d)
                    + self.mix_pos.unsqueeze(0)
                )
                h = self.norm2(h + mixed)
        pooled = h.mean(dim=1)
        target = h[:, self.target_bit, :]
        logits = cast(
            Tensor, self.head(torch.cat((pooled, target), dim=-1))
        ).squeeze(-1)
        if logits.shape != (batch,) or not bool(logits.isfinite().all()):
            raise ValueError('invalid logits')
        return logits
