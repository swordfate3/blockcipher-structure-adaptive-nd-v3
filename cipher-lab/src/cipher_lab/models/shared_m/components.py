"""Composable stems, shared residual suffix and shared readout."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from cipher_lab.models.shared_m.spec import SharedMSpec
from cipher_lab.representations.card_m import IndexTable
from cipher_lab.representations.neighborhoods import (
    gather_neighborhood,
    gather_relation,
    neighborhood_indices,
)


class GeometryStem(nn.Module):
    indices: torch.Tensor

    def __init__(self, kind: str, config: SharedMSpec, *, block_bits: int = 64,
                 pair_count: int = 4, table: IndexTable | None = None) -> None:
        super().__init__()
        self.channels = config.channels
        self.block_bits = block_bits
        self.pair_count = pair_count
        if table is not None and (
                len(table) != block_bits or any(len(row) != 9 for row in table)
                or any(type(i) is not int or not 0 <= i <= block_bits
                       for row in table for i in row)):
            raise ValueError('expected Lx9 public integer table in [0,L]')
        self.register_buffer("indices", (
            neighborhood_indices(kind, block_bits=block_bits) if table is None
            else torch.tensor(table, dtype=torch.long)))
        self.network = nn.Sequential(
            nn.Conv1d(27, config.stem_width, 1),
            nn.GroupNorm(config.norm_groups, config.stem_width),
            nn.ReLU(),
            nn.Conv1d(config.stem_width, config.channels, 1),
            nn.GroupNorm(config.norm_groups, config.channels),
            nn.ReLU(),
        )
        self.relation_projection = nn.Conv1d(9, config.stem_width, 1, bias=False)
        nn.init.zeros_(self.relation_projection.weight)

    def forward(self, raw: torch.Tensor, channel: torch.Tensor) -> torch.Tensor:
        base = self.network[0](gather_neighborhood(
            raw, self.indices, block_bits=self.block_bits, pair_count=self.pair_count))
        added = self.relation_projection(gather_relation(
            channel, self.indices, block_bits=self.block_bits, pair_count=self.pair_count))
        # Do not move addition past GroupNorm/ReLU or mix before each stem's norm.
        hidden = self.network[1:](base + added)
        return cast(torch.Tensor, hidden).reshape(
            -1, self.pair_count, self.channels, self.block_bits)


class Residual(nn.Module):
    def __init__(self, kernel: int, channels: int, groups: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
            nn.GroupNorm(groups, channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
            nn.GroupNorm(groups, channels),
            nn.ReLU(),
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden + cast(torch.Tensor, self.network(hidden))


class SharedReadout(nn.Module):
    def __init__(self, config: SharedMSpec, *, block_bits: int = 64,
                 pair_count: int = 4) -> None:
        super().__init__()
        self.channels = config.channels
        self.block_bits = block_bits
        self.pair_count = pair_count
        self.base = nn.Linear(config.channels * block_bits, 1)
        self.residual = nn.Sequential(
            nn.Linear(config.channels * block_bits, config.head_hidden),
            nn.ReLU(),
            nn.Linear(config.head_hidden, 1),
        )
        final = cast(nn.Linear, self.residual[2])
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if hidden.ndim != 4 or hidden.shape[1:] != (
                self.pair_count, self.channels, self.block_bits):
            raise ValueError("aligned pair features required")
        pooled = hidden.mean(1).flatten(1)
        base = cast(torch.Tensor, self.base(pooled))
        residual = cast(torch.Tensor, self.residual(hidden.flatten(2))).mean(1)
        return base + residual
