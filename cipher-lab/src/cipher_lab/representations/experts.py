"""Public, keyless single-pair geometry; no task, label or experiment inputs.

Raw MSB0 ciphertext bits always survive in full. SIMON B is explicitly a
key-omitted relation, not a true two-round inverse state; SPECK uses only its
public right-word XOR relation. PRESENT alignment only pulls back coordinates.
"""
from __future__ import annotations

import torch
from torch import Tensor

from cipher_lab.present_public import PRESENT_P_LAYER
from cipher_lab.representations.tasks import public_features, validate_public

# P is LSB0 source -> destination; this is its pullback in MSB0 coordinates.
_PRESENT_PULLBACK = tuple(63 - PRESENT_P_LAYER.source_to_destination[63 - i] for i in range(64))


def validate_expert_public(public: Tensor) -> None:
    """Validate one reviewed structural card, without additional task metadata."""
    validate_public(public)
    if not any(torch.equal(public, public.new_tensor(public_features(family)))
               for family in ('SPECK', 'SIMON', 'PRESENT')):
        raise ValueError('expected a SPECK, SIMON or PRESENT public13 card')


def validate_inputs(bits: Tensor, public: Tensor) -> None:
    """Reject malformed/nonbinary inputs at the representation boundary."""
    if (not isinstance(bits, Tensor) or bits.layout != torch.strided
            or bits.dtype != torch.float32 or bits.ndim != 4
            or bits.shape[0] < 1 or bits.shape[1:] != (1, 2, 64)):
        raise ValueError('expected dense FP32 [N,1,2,64] with N > 0')
    if not bool(torch.isfinite(bits).all() & ((bits == 0) | (bits == 1)).all()):
        raise ValueError('ciphertext bits must be finite and binary')
    validate_expert_public(public)
    if bits.device != public.device:
        raise ValueError('bits and public card must be on the same device')


def rotation_channels(bits: Tensor, public: Tensor) -> Tensor:
    """Return [N,8,32]: deltaL, deltaR, L0, R0, L1, R1, A, B (all MSB0)."""
    validate_inputs(bits, public)
    left, right, other_left, other_right = bits.bool().reshape(bits.shape[0], 4, 32).unbind(1)
    delta_left, delta_right = left ^ other_left, right ^ other_right
    a, b = torch.zeros_like(left), torch.zeros_like(left)
    if bool(public[1] == 1):  # SIMON; whitelist excludes other Feistel cards.
        def f(word: Tensor) -> Tensor:
            return ((torch.roll(word, -1, -1) & torch.roll(word, -8, -1))
                    ^ torch.roll(word, -2, -1))

        u, other_u = left ^ f(right), other_left ^ f(other_right)
        a = u ^ other_u
        b = right ^ f(u) ^ other_right ^ f(other_u)
    elif bool(public[0] == 1):  # SPECK: ROR3, not an XOR approximation to addition.
        a = torch.roll(delta_left ^ delta_right, 3, -1)
    return torch.stack((delta_left, delta_right, left, right, other_left, other_right, a, b),
                       dim=1).to(bits.dtype)


def nibble_channels(bits: Tensor, public: Tensor) -> Tensor:
    """Return [N,24,16]: C0/C1/XOR bitplanes, then their public aligned view.

    Within each ciphertext's four channels, channel zero is the MSB of each
    consecutive nibble. PRESENT uses aligned[...,i] = raw[...,63-P(63-i)];
    other cards use identity coordinates. Neither S-boxes nor secrets are used.
    """
    validate_inputs(bits, public)
    raw = bits[:, 0]
    triplet = torch.cat((raw, (raw[:, :1] != raw[:, 1:]).to(bits.dtype)), dim=1)
    aligned = triplet
    if bool(public[11] == 1):
        indices = torch.tensor(_PRESENT_PULLBACK, dtype=torch.long, device=bits.device)
        aligned = triplet.index_select(-1, indices)

    def planes(view: Tensor) -> Tensor:
        return view.reshape(bits.shape[0], 3, 16, 4).transpose(2, 3).reshape(bits.shape[0], 12, 16)

    return torch.cat((planes(triplet), planes(aligned)), dim=1)
