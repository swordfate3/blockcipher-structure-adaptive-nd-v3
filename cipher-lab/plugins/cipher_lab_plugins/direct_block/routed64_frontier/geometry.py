"""Public MSB0 wiring for the three 64-bit hidden-feature routes."""

import json
from hashlib import sha256

_WORD_BITS = 32
# Destinations read (j + shift) mod 32 in MSB0. Right rotation uses a negative shift.
_WORD_GATHERS = {
    cipher: tuple(tuple((j + shift) % _WORD_BITS for j in range(_WORD_BITS)) for shift in shifts)
    for cipher, shifts in (('simon', (1, 8, 2)), ('speck', (-8, 3)))
}

# Row i moves i columns right. Tokens are nibbles in row-major order.
_SKINNY_SHIFT_ROWS = tuple(4 * row + (col - row) % 4 for row in range(4) for col in range(4))
_SKINNY_ROW_INPUTS = ((0, 2, 3), (0,), (1, 2), (0, 2))
_SPECK_PREFIX_STEPS = (1, 2, 4, 8, 16)


def wiring_sha(cipher: str) -> str:
    """Hash the versioned public wiring as compact ASCII JSON, independent of model depth."""
    rows: tuple[tuple[int, ...], ...]
    if cipher == 'skinny':
        rows = (_SKINNY_SHIFT_ROWS, *_SKINNY_ROW_INPUTS)
    elif cipher == 'simon':
        rows = _WORD_GATHERS['simon']
    elif cipher == 'speck':
        rows = (*_WORD_GATHERS['speck'], _SPECK_PREFIX_STEPS)
    else:
        raise ValueError(f'unknown routed64 cipher: {cipher!r}')
    payload = json.dumps((f'routed64-frontier/v1/{cipher}', rows), separators=(',', ':'))
    return sha256(payload.encode('ascii')).hexdigest()
