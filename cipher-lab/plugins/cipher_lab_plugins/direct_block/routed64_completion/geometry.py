"""Versioned public geometry and analytic sizes; standard library dependencies only."""
from __future__ import annotations

import json
from hashlib import sha256

from ..routed64_frontier.geometry import (
    _SKINNY_ROW_INPUTS,
    _SKINNY_SHIFT_ROWS,
    _SPECK_PREFIX_STEPS,
    _WORD_GATHERS,
)

ENCODING = ('MSB0 uint64 high-word-first; SIMON/SIMECK/SPECK token[j,lane]=input[32*lane+j]; '
            'SKINNY token[j,lane]=input[4*j+lane]; CHAM token[j,lane]=input[16*lane+j]')
MODEL_IDENTITY = (
    'routed64-completion/v1; CPU FP32; two-layer LSTM hidden300 dropout0; '
    'R1=one old _lstm(input_lanes), Linear300x64(hidden[-1]), no residual/projection; '
    'R2..4=independent old _lstm blocks, head(hidden[-1]+last routed input token); '
    'old SIMON/SKINNY/SPECK R2..4 directly return old build; '
    'SIMON/SIMECK hidden150+150 mix(y,4*rotA(x)*rotB(x),rotC(x)), copy x; '
    'SKINNY old ShiftRows/row affine mixing; SPECK old 32-bit sigmoid generate/propagate '
    'exclusive MSB0 carry and two affine mixes; '
    'CHAM hidden4x75, bridge j uses next zero-based round j+1: odd(alpha,beta)=(8,1), '
    'even=(1,8); sigmoid generate/propagate(x0,ROLalpha(x1)); '
    '16-bit exclusive carry steps1,2,4,8, no wrap; '
    'tail=ROLbeta(affine(x0,ROLalpha(x1),carry)); concatenate(x1,x2,x3,tail); '
    'routes are learned real features, not exact cipher states or round-key injection'
)

_CIPHERS = ('simon', 'skinny', 'speck', 'simeck', 'cham')
_BRIDGES = dict(simon=67650, skinny=630900, speck=203100, simeck=67650, cham=39600)
_SIMECK_GATHERS = tuple(tuple((j + shift) % 32 for j in range(32)) for shift in (5, 0, 1))
_CHAM_GATHERS = tuple(tuple((j + shift) % 16 for j in range(16)) for shift in (1, 8))
_CHAM_ROTATIONS = ((8, 1), (1, 8), (8, 1))
_CHAM_PREFIX_STEPS = (1, 2, 4, 8)


def _check_cipher(cipher: str) -> None:
    if type(cipher) is not str or cipher not in _CIPHERS:
        raise ValueError('unsupported routed64 completion cipher')


def parameter_count(cipher: str, rounds: int) -> int:
    """Analytic trainable parameter count for construction depths R1..4."""
    _check_cipher(cipher)
    if type(rounds) is not int or not 1 <= rounds <= 4:
        raise ValueError('routed64 completion rounds must be in 1..4')
    first = 1089600 if cipher in ('skinny', 'cham') else 1087200
    return first + (rounds - 1) * (1444800 + _BRIDGES[cipher]) + 19264


def _wiring_payload(cipher: str) -> dict[str, object]:
    _check_cipher(cipher)
    lanes = 4 if cipher in ('skinny', 'cham') else 2
    tokens = 64 // lanes
    payload: dict[str, object] = {
        'identity': MODEL_IDENTITY, 'encoding': ENCODING, 'cipher': cipher,
        'input_indices': tuple(tuple(4 * j + lane if cipher == 'skinny' else tokens * lane + j
                                     for lane in range(lanes)) for j in range(tokens)),
    }
    if cipher == 'skinny':
        payload.update(shift_rows=_SKINNY_SHIFT_ROWS, row_inputs=_SKINNY_ROW_INPUTS)
    elif cipher == 'cham':
        payload.update(gathers=_CHAM_GATHERS, rotations=_CHAM_ROTATIONS,
                       prefix_steps=_CHAM_PREFIX_STEPS, bridge_round_indices=(1, 2, 3))
    elif cipher == 'speck':
        payload.update(gathers=_WORD_GATHERS[cipher], prefix_steps=_SPECK_PREFIX_STEPS)
    else:
        payload.update(gathers=_SIMECK_GATHERS if cipher == 'simeck' else _WORD_GATHERS[cipher],
                       product_coefficient=4)
    return payload


def wiring_sha(cipher: str) -> str:
    """Bind all input layout, versioned route and single-block readout rules."""
    encoded = json.dumps(_wiring_payload(cipher), sort_keys=True, separators=(',', ':'))
    return sha256(encoded.encode('ascii')).hexdigest()
