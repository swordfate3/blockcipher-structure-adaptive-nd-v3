"""Unified single-pair 64-bit input representations across SPN, Feistel and ARX.

All mappings operate deterministically on public single-pair MSB0 ciphertext bits
[B, 1, 2, 64] without accessing keys, plaintexts or internal states.
"""
from __future__ import annotations

from hashlib import sha256
from json import dumps
from struct import pack
from typing import Any, Literal

import torch
from torch import Tensor

from cipher_lab.present_public import PRESENT_P_LAYER
from cipher_lab.representations.feistel_pair import features as feistel_features
from cipher_lab.representations.input import public_backstep, validate_bits

RepresentationKind = Literal[
    'R0',
    'R0+',
    'R1',
    'R2',
    'R3',
    'R2_4x16',
    'R2_rot4x16',
    'R0+_128',
    'R2_4x32',
    'R2_rot4x32',
    'R3_speck_gpd',
    'R3_skinny_gpd',
    'R3_skinny_gpd_flat128',
    'R3_speck_gpd_flat128',
]
REPRESENTATION_KINDS: tuple[RepresentationKind, ...] = ('R0', 'R0+', 'R1', 'R2', 'R3')
ALL_REPRESENTATION_KINDS: tuple[RepresentationKind, ...] = (
    'R0',
    'R0+',
    'R1',
    'R2',
    'R3',
    'R2_4x16',
    'R2_rot4x16',
    'R0+_128',
    'R2_4x32',
    'R2_rot4x32',
    'R3_speck_gpd',
    'R3_skinny_gpd',
    'R3_skinny_gpd_flat128',
    'R3_speck_gpd_flat128',
)
_BLOCK_128_KINDS: frozenset[RepresentationKind] = frozenset({
    'R0+_128', 'R2_4x32', 'R2_rot4x32',
})
# Public inverse cyclic shifts on MSB0 32-bit LEA ciphertext words:
# Y0=ROL(s0,9)->ROR(9)=roll(+9), Y1=ROR(s1,5)->ROL(5)=roll(-5), Y2=ROR(s2,3)->ROL(3)=roll(-3), Y3=X0
LEA_INVERSE_WORD_SHIFTS: tuple[int, int, int, int] = (9, -5, -3, 0)
# Public inverse cyclic shifts on MSB0 16-bit CHAM ciphertext words (odd-round index%2==0,
# alpha=1, beta=8): X'_0=X_1->ROL(1)=roll(-1), X'_3=ROL(s,8)->ROR(8)=roll(+8).
CHAM_INVERSE_WORD_SHIFTS: tuple[int, int, int, int] = (-1, 0, 0, 8)
SPECK_INVERSE_Y_SHIFT = 3
REPRESENTATION_SHAPES: dict[RepresentationKind, tuple[int, int]] = {
    'R0': (2, 64),
    'R0+': (3, 64),
    'R1': (3, 64),
    'R2': (6, 32),
    'R3': (7, 32),
    'R2_4x16': (12, 16),
    'R2_rot4x16': (12, 16),
    'R0+_128': (3, 128),
    'R2_4x32': (12, 32),
    'R2_rot4x32': (12, 32),
    'R3_speck_gpd': (6, 32),
    'R3_skinny_gpd': (12, 16),
    'R3_skinny_gpd_flat128': (2, 64),
    'R3_speck_gpd_flat128': (2, 64),
}


def validate_permutation(permutation: object) -> tuple[int, ...]:
    """Validate a 64-element MSB0 bijection over 0..63."""
    if (type(permutation) is not tuple or len(permutation) != 64
            or any(type(index) is not int or not 0 <= index < 64 for index in permutation)
            or len(set(permutation)) != 64):
        raise ValueError('INVALID_REPRESENTATION_PERMUTATION')
    return permutation


def _validate_rotations(rotations: object) -> tuple[int, int, int]:
    if (type(rotations) is not tuple or len(rotations) != 3
            or any(type(shift) is not int or not 0 <= shift < 32 for shift in rotations)):
        raise ValueError('INVALID_FEISTEL_ROTATIONS')
    return rotations


def present_bit_permutation() -> tuple[int, ...]:
    """MSB0 source-to-destination coordinates for the public PRESENT P-layer."""
    pbox = PRESENT_P_LAYER.source_to_destination
    return validate_permutation(tuple(63 - pbox[63 - i] for i in range(64)))


def column_scan_permutation() -> tuple[int, ...]:
    """MSB0 bit coordinates for a 4x4 nibble state matrix scanned column-by-column."""
    cells = tuple(4 * row + col for col in range(4) for row in range(4))
    return validate_permutation(tuple(4 * cell + bit for cell in cells for bit in range(4)))


def encode_representation(
    bits: Tensor,
    kind: RepresentationKind,
    *,
    permutation: tuple[int, ...] | None = None,
    rotations: tuple[int, int, int] | None = None,
    backstep_rounds: int | None = None,
) -> Tensor:
    """Encode dense FP32 [B, 1, 2, 64|128] bits into supported cross-rep formats."""
    if kind not in REPRESENTATION_SHAPES:
        raise ValueError('INVALID_REPRESENTATION_KIND')
    block_bits = 128 if kind in _BLOCK_128_KINDS else 64
    validate_bits(bits, block_bits=block_bits, pair_count=1)
    if bits.dtype != torch.float32:
        raise ValueError('expected FP32 bits')

    if kind in (
        'R0',
        'R0+',
        'R2',
        'R2_4x16',
        'R2_rot4x16',
        'R0+_128',
        'R2_4x32',
        'R2_rot4x32',
        'R3_speck_gpd',
        'R3_speck_gpd_flat128',
    ):
        if permutation is not None or rotations is not None or backstep_rounds is not None:
            raise ValueError('UNEXPECTED_REPRESENTATION_PARAMETERS')
    elif kind == 'R1':
        if permutation is None or rotations is not None or backstep_rounds is not None:
            raise ValueError('R1_REQUIRES_PERMUTATION_ONLY')
        perm = validate_permutation(permutation)
    elif kind in ('R3_skinny_gpd', 'R3_skinny_gpd_flat128'):
        if (permutation is not None or rotations is not None
                or type(backstep_rounds) is not int or not 1 <= backstep_rounds <= 32):
            raise ValueError('R3_SKINNY_GPD_REQUIRES_BACKSTEP_ROUNDS')
    else:
        if permutation is not None or backstep_rounds is not None:
            raise ValueError('R3_FORBIDS_PERMUTATION')
        if rotations is not None:
            _validate_rotations(rotations)

    raw = bits[:, 0]
    if kind == 'R0':
        return raw.clone()
    if kind in ('R0+', 'R0+_128'):
        xor = (raw[:, :1] != raw[:, 1:]).to(raw.dtype)
        return torch.cat((raw, xor), dim=1)
    if kind == 'R1':
        xor = (raw[:, :1] != raw[:, 1:]).to(raw.dtype)
        stacked = torch.cat((raw, xor), dim=1)
        index = torch.tensor(perm, dtype=torch.long, device=bits.device)
        return stacked.index_select(-1, index)
    if kind == 'R2':
        left, right, other_left, other_right = bits.bool().reshape(-1, 4, 32).unbind(1)
        dl, dr = left ^ other_left, right ^ other_right
        return torch.stack((left, right, other_left, other_right, dl, dr), dim=1).float()
    if kind == 'R3_speck_gpd':
        left, right, other_left, other_right = bits.bool().reshape(-1, 4, 32).unbind(1)
        y_prev = torch.roll(left ^ right, shifts=SPECK_INVERSE_Y_SHIFT, dims=-1)
        other_y_prev = torch.roll(other_left ^ other_right, shifts=SPECK_INVERSE_Y_SHIFT, dims=-1)
        dl, dy_prev = left ^ other_left, y_prev ^ other_y_prev
        return torch.stack((left, y_prev, other_left, other_y_prev, dl, dy_prev), dim=1).float()
    if kind == 'R3_speck_gpd_flat128':
        left, right, other_left, other_right = bits.bool().reshape(-1, 4, 32).unbind(1)
        y_prev = torch.roll(left ^ right, shifts=SPECK_INVERSE_Y_SHIFT, dims=-1)
        other_y_prev = torch.roll(other_left ^ other_right, shifts=SPECK_INVERSE_Y_SHIFT, dims=-1)
        c0 = torch.cat((left, y_prev), dim=-1)
        c1 = torch.cat((other_left, other_y_prev), dim=-1)
        return torch.stack((c0, c1), dim=1).float()
    if kind == 'R2_4x16':
        c_words = bits[:, 0, 0].bool().reshape(-1, 4, 16)
        cp_words = bits[:, 0, 1].bool().reshape(-1, 4, 16)
        d_words = c_words ^ cp_words
        return torch.cat((c_words, cp_words, d_words), dim=1).float()
    if kind == 'R2_rot4x16':
        c_raw = bits[:, 0, 0].bool().reshape(-1, 4, 16)
        cp_raw = bits[:, 0, 1].bool().reshape(-1, 4, 16)
        c_words = torch.stack(
            tuple(
                torch.roll(c_raw[:, idx], shifts=shift, dims=-1)
                for idx, shift in enumerate(CHAM_INVERSE_WORD_SHIFTS)
            ),
            dim=1,
        )
        cp_words = torch.stack(
            tuple(
                torch.roll(cp_raw[:, idx], shifts=shift, dims=-1)
                for idx, shift in enumerate(CHAM_INVERSE_WORD_SHIFTS)
            ),
            dim=1,
        )
        d_words = c_words ^ cp_words
        return torch.cat((c_words, cp_words, d_words), dim=1).float()
    if kind == 'R3_skinny_gpd':
        assert backstep_rounds is not None
        back = public_backstep(bits, backstep_rounds, pair_count=1)
        c_words = back[:, 0, 0].bool().reshape(-1, 4, 16)
        cp_words = back[:, 0, 1].bool().reshape(-1, 4, 16)
        d_words = c_words ^ cp_words
        return torch.cat((c_words, cp_words, d_words), dim=1).float()
    if kind == 'R3_skinny_gpd_flat128':
        assert backstep_rounds is not None
        back = public_backstep(bits, backstep_rounds, pair_count=1)
        return back[:, 0].clone()
    if kind == 'R2_4x32':
        c_words = bits[:, 0, 0].bool().reshape(-1, 4, 32)
        cp_words = bits[:, 0, 1].bool().reshape(-1, 4, 32)
        d_words = c_words ^ cp_words
        return torch.cat((c_words, cp_words, d_words), dim=1).float()
    if kind == 'R2_rot4x32':
        c_raw = bits[:, 0, 0].bool().reshape(-1, 4, 32)
        cp_raw = bits[:, 0, 1].bool().reshape(-1, 4, 32)
        c_words = torch.stack(
            tuple(
                torch.roll(c_raw[:, idx], shifts=shift, dims=-1)
                for idx, shift in enumerate(LEA_INVERSE_WORD_SHIFTS)
            ),
            dim=1,
        )
        cp_words = torch.stack(
            tuple(
                torch.roll(cp_raw[:, idx], shifts=shift, dims=-1)
                for idx, shift in enumerate(LEA_INVERSE_WORD_SHIFTS)
            ),
            dim=1,
        )
        d_words = c_words ^ cp_words
        return torch.cat((c_words, cp_words, d_words), dim=1).float()

    # R3: Feistel 7-channel representation (branch diff D or zero 7th channel).
    if rotations is not None:
        return feistel_features(bits, rotations, 'B')
    left, right, other_left, other_right = bits.bool().reshape(-1, 4, 32).unbind(1)
    dl, dr = left ^ other_left, right ^ other_right
    zero = torch.zeros_like(dl)
    return torch.stack((left, right, other_left, other_right, dl, dr, zero), dim=1).float()


def _permutation_sha256(permutation: tuple[int, ...]) -> str:
    return sha256(pack('<64q', *permutation)).hexdigest()


def representation_identity(
    kind: RepresentationKind,
    *,
    permutation: tuple[int, ...] | None = None,
    rotations: tuple[int, int, int] | None = None,
    backstep_rounds: int | None = None,
) -> dict[str, Any]:
    """Canonical JSON-serializable identity and SHA-256 for a representation spec."""
    if kind not in REPRESENTATION_SHAPES:
        raise ValueError('INVALID_REPRESENTATION_KIND')
    channels_in, length = REPRESENTATION_SHAPES[kind]
    record: dict[str, Any] = {
        'kind': kind,
        'shape': [channels_in, length],
        'explicit_xor': kind not in ('R0', 'R3_skinny_gpd_flat128', 'R3_speck_gpd_flat128'),
    }
    if kind == 'R1':
        if permutation is None or rotations is not None or backstep_rounds is not None:
            raise ValueError('R1_REQUIRES_PERMUTATION_ONLY')
        perm = validate_permutation(permutation)
        record['permutation_sha256'] = _permutation_sha256(perm)
    elif kind == 'R3':
        if permutation is not None or backstep_rounds is not None:
            raise ValueError('R3_FORBIDS_PERMUTATION')
        if rotations is not None:
            rot = _validate_rotations(rotations)
            record['seventh_channel'] = 'feistel-branch-diff'
            record['rotations'] = list(rot)
        else:
            record['seventh_channel'] = 'zero'
    elif kind in ('R3_skinny_gpd', 'R3_skinny_gpd_flat128'):
        if (permutation is not None or rotations is not None
                or type(backstep_rounds) is not int or not 1 <= backstep_rounds <= 32):
            raise ValueError('R3_SKINNY_GPD_REQUIRES_BACKSTEP_ROUNDS')
        record['gpd'] = (
            'skinny-public-backstep-flat128'
            if kind == 'R3_skinny_gpd_flat128'
            else 'skinny-public-backstep-4x16'
        )
        record['backstep_rounds'] = backstep_rounds
    else:
        if permutation is not None or rotations is not None or backstep_rounds is not None:
            raise ValueError('UNEXPECTED_REPRESENTATION_PARAMETERS')
        if kind == 'R2_rot4x32':
            record['word_rotations'] = list(LEA_INVERSE_WORD_SHIFTS)
        elif kind == 'R2_rot4x16':
            record['word_rotations'] = list(CHAM_INVERSE_WORD_SHIFTS)
        elif kind == 'R3_speck_gpd':
            record['gpd'] = 'speck-keyless-y-prev-ror3'
            record['y_inverse_shift'] = SPECK_INVERSE_Y_SHIFT
        elif kind == 'R3_speck_gpd_flat128':
            record['gpd'] = 'speck-keyless-y-prev-ror3-flat128'
            record['y_inverse_shift'] = SPECK_INVERSE_Y_SHIFT
    body = dumps(record, sort_keys=True, separators=(',', ':')).encode('ascii')
    return dict(record, sha256=sha256(body).hexdigest())
