"""Public 64-bit SPN coordinates only; no key, state or round operations."""
from cipher_lab.representations.card_m import IndexTable, generic_table


def permutation_table(pbox: tuple[int, ...]) -> IndexTable:
    """Apply the PRESENT neighborhood rule to a forward LSB0 permutation."""
    if (len(pbox) != 64 or any(type(i) is not int for i in pbox)
            or sorted(pbox) != list(range(64))):
        raise ValueError('INVALID_PERMUTATION')
    # Convert both ends to MSB0 and leave the padding coordinate fixed.
    q = tuple(63 - destination for destination in reversed(pbox)) + (64,)
    rows: list[tuple[int, ...]] = [()] * 64
    for center, row in enumerate(generic_table('nibble')):
        rows[q[center]] = tuple(q[source] for source in row)
    return tuple(rows)
