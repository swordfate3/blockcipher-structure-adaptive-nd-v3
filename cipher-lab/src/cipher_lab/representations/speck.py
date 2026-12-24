"""Public MSB0 word coordinates for SPECK64/128."""
from hashlib import sha256
from struct import pack

SPECK_WORD_SHA256 = 'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf'


def speck_word_table() -> tuple[tuple[int, ...], ...]:
    """MSB0 32-bit ARX coordinates, with zero sentinel 64 at word edges."""
    rows = []
    for center in range(64):
        j = center % 32
        slots = [center, center ^ 32, (j - 8) % 32, 32 + (j + 3) % 32]
        for t in (j + 1, j + 2):
            slots.extend(((t - 8) % 32, 32 + t) if t < 32 else (64, 64))
        rows.append((*slots, j - 1 if j else 64))
    digest = sha256(pack('<576q', *(bit for row in rows for bit in row))).hexdigest()
    if digest != SPECK_WORD_SHA256:
        raise ValueError('SPECK_WORD_TABLE')
    return tuple(rows)
