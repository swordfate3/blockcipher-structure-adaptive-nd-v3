"""Stateless tensor evaluation of validated public nibble views."""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor

from cipher_lab.representations.structural_layout import PublicView, validate_view


class ViewBuffers(NamedTuple):
    view_mix_sources: Tensor
    view_mix_masks: Tensor
    view_permutation: Tensor
    view_constants: Tensor
    view_substitution_mask: Tensor
    view_sbox: Tensor


def compile_view(view: PublicView, *, device: torch.device | None = None) -> ViewBuffers:
    validate_view(view)
    sources = tuple(row + (16,) * (3 - len(row)) for row in view.mix_sources)
    masks = tuple(tuple(i < len(row) for i in range(3)) for row in view.mix_sources)
    return ViewBuffers(
        torch.tensor(sources, device=device, dtype=torch.long),
        torch.tensor(masks, device=device, dtype=torch.bool),
        torch.tensor(view.permutation, device=device, dtype=torch.long),
        torch.tensor(view.constants, device=device, dtype=torch.long),
        torch.tensor(view.substitution_mask, device=device, dtype=torch.bool),
        torch.tensor(view.sbox, device=device, dtype=torch.long),
    )


def apply_compiled_view(bits: Tensor, buffers: ViewBuffers, *, pair_count: int = 1) -> Tensor:
    """Evaluate on validated bits and trusted, same-device compiled buffers."""
    sources, masks, permutation, constants, substitute, sbox = buffers
    weights = torch.tensor([8, 4, 2, 1], device=bits.device)
    cells = (bits.reshape(bits.shape[0], pair_count, 2, 16, 4).long() * weights).sum(-1)
    # Pad an actual zero cell at index 16 before indexing the three fixed slots.
    padded = torch.cat((cells, cells.new_zeros((*cells.shape[:-1], 1))), dim=-1)
    slots = torch.where(masks, padded[..., sources], 0)
    before_sr = slots[..., 0] ^ slots[..., 1] ^ slots[..., 2]
    s = before_sr[..., permutation] ^ constants
    # Only positions marked by the public description receive a substitution.
    s = torch.where(substitute, sbox[s], s)
    shifts = torch.arange(3, -1, -1, device=bits.device)
    return (((s[..., None] >> shifts) & 1).reshape(bits.shape)).to(bits.dtype)


def _apply_validated_view(bits: Tensor, view: PublicView, *, pair_count: int) -> Tensor:
    # The legacy and public wrappers have already checked the shape and pair count.
    return apply_compiled_view(bits, compile_view(view, device=bits.device), pair_count=pair_count)


def apply_public_view(bits: Tensor, view: PublicView, *, pair_count: int = 1) -> Tensor:
    from cipher_lab.representations.input import validate_bits

    if type(pair_count) is not int or pair_count not in (1, 4):
        raise ValueError('public view pair_count must be 1 or 4')
    validate_bits(bits, pair_count=pair_count)
    return _apply_validated_view(bits, view, pair_count=pair_count)
