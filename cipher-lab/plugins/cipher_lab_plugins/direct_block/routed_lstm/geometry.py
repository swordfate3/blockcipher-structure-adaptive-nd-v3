"""Fixed, destination-to-source wiring for the hidden MSB0 coordinates."""
from hashlib import sha256


def _renaming(cipher: str, size: int) -> list[int]:
    # Use fixed public labels to generate the permutation independently of model seeds.
    prefix = f'routed-lstm-v1/{cipher}/'.encode('ascii')
    return sorted(range(size), key=lambda i: sha256(prefix + bytes([i])).digest())


def _conjugate(gather: tuple[int, ...], rename: list[int]) -> tuple[int, ...]:
    # Treat rename as old -> new. A read d <- s becomes rename[d] <- rename[s].
    shuffled = [0] * len(gather)
    for dest, source in enumerate(gather):
        shuffled[rename[dest]] = rename[source]
    return tuple(shuffled)


# The PRESENT forward P layer sends i to 16*i mod 63, fixing 63. It has the
# same formula in MSB0 because reversal of the 64 positions commutes with P.
# The gather uses its inverse, 4*d mod 63, on flattened 4*token + lane.
_PRESENT = (tuple(4 * dest % 63 for dest in range(63)) + (63,),)
_PRESENT_SCRAMBLED = (_conjugate(_PRESENT[0], _renaming('present', 64)),)

# A left rotation by k in MSB0 reads (dest+k) % 16. Apply the same sham
# position permutation to both halves and all three shifts, so same-position
# low -> high mixer inputs and high -> low copies stay at the same position.
_SIMON = tuple(tuple((dest + k) % 16 for dest in range(16)) for k in (1, 8, 2))
_SIMON_POSITIONS = _renaming('simon', 16)
_SIMON_SCRAMBLED = tuple(_conjugate(gather, _SIMON_POSITIONS) for gather in _SIMON)


def wiring_indices(cipher: str, arm: str) -> tuple[tuple[int, ...], ...]:
    """Return gathers used at both bridges, in PRESENT or SIMON (1, 8, 2) order.

    Only the indexed reads are listed. The same-position SIMON reads are slices
    shared by both structured arms. External plaintext and logit layouts are shared too.
    """
    if cipher not in ('present', 'simon'):
        raise ValueError(f'unknown routed LSTM cipher: {cipher!r}')
    if arm == 'baseline':
        return ()
    if arm not in ('routed', 'scrambled'):
        raise ValueError(f'unknown routed LSTM arm: {arm!r}')
    if cipher == 'present':
        return _PRESENT if arm == 'routed' else _PRESENT_SCRAMBLED
    return _SIMON if arm == 'routed' else _SIMON_SCRAMBLED


def wiring_sha(cipher: str, arm: str) -> str | None:
    """Hash the concatenated gather rows as unsigned byte indices, once per arm."""
    rows = wiring_indices(cipher, arm)
    return sha256(b''.join(bytes(row) for row in rows)).hexdigest() if rows else None
