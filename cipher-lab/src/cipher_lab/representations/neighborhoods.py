"""Fixed local/word/nibble neighborhoods with a zero-padding sentinel."""

from __future__ import annotations

import torch

from cipher_lab.representations.card_m import generic_table
from cipher_lab.representations.speck import speck_word_table as speck_word_table


def neighborhood_indices(kind: str, *, block_bits: int = 64) -> torch.Tensor:
    return torch.tensor(generic_table(kind, block_bits), dtype=torch.long)


def _gather(raw: torch.Tensor, indices: torch.Tensor, channels: int, *,
            block_bits: int = 64, pair_count: int = 4) -> torch.Tensor:
    if raw.ndim != 4 or raw.shape[1:] != (pair_count, channels, block_bits):
        raise ValueError(f"expected aligned [B,{pair_count},{channels},{block_bits}] input")
    if (
        indices.shape != (block_bits, 9)
        or indices.dtype != torch.long
        or indices.device != raw.device
        or not bool(((indices >= 0) & (indices <= block_bits)).all())
    ):
        raise ValueError(f"expected same-device {block_bits}x9 integer table in [0,{block_bits}]")
    padded = torch.cat((raw, raw.new_zeros((*raw.shape[:-1], 1))), dim=-1)
    return padded[..., indices].permute(0, 1, 2, 4, 3).reshape(-1, channels * 9, block_bits)


def gather_neighborhood(raw: torch.Tensor, indices: torch.Tensor, *,
                        block_bits: int = 64, pair_count: int = 4) -> torch.Tensor:
    return _gather(raw, indices, 3, block_bits=block_bits, pair_count=pair_count)


def gather_relation(channel: torch.Tensor, indices: torch.Tensor, *,
                    block_bits: int = 64, pair_count: int = 4) -> torch.Tensor:
    return _gather(channel, indices, 1, block_bits=block_bits, pair_count=pair_count)
