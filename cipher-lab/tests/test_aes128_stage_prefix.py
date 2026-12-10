from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.ciphers import aes128

# FIPS 197 Appendix C.1: round[1].start and round[1].s_box, before s_row.
_KEY = bytes.fromhex('000102030405060708090a0b0c0d0e0f')
_P = bytes.fromhex('00112233445566778899aabbccddeeff')
_ARK = bytes.fromhex('00102030405060708090a0b0c0d0e0f0')
_SUB = bytes.fromhex('63cab7040953d051cd60e0e7ba70e18c')


def test_public_answers_original_positions_and_fresh_outputs() -> None:
    storage = np.full((4, 32), 0xa5, dtype=np.uint8)
    points = storage[::2, ::2]
    points[:] = np.frombuffer(_P, dtype=np.uint8)
    before = storage.copy()
    points.flags.writeable = False
    outputs = aes128.initial_layers(points, _KEY)
    assert tuple(outputs) == ('initial_ark', 'subbytes')
    for target, answer in (('initial_ark', _ARK), ('subbytes', _SUB)):
        result = outputs[target]
        assert result.dtype == np.uint8 and result.shape == (2, 16)
        expected = np.tile(np.frombuffer(answer, dtype=np.uint8), (2, 1))
        np.testing.assert_array_equal(result, expected)
        assert not np.shares_memory(result, storage)
    assert not np.shares_memory(outputs['initial_ark'], outputs['subbytes'])
    outputs['initial_ark'][:] = 0
    assert outputs['subbytes'].tobytes() == _SUB * 2
    np.testing.assert_array_equal(storage, before)
    # Existing round 0 and full round 1 retain their exact meanings.
    old = aes128.encrypt_prefixes(points, _KEY, (0, 1))
    assert old[0].tobytes() == _ARK * 2
    assert old[1].tobytes() == bytes.fromhex('89d810e8855ace682d1843d8cb128fe4') * 2


def test_initial_layers_inclusive_public_batch_limit() -> None:
    points = np.broadcast_to(np.frombuffer(_P, dtype=np.uint8), (65_536, 16))
    outputs = aes128.initial_layers(points, _KEY)
    assert outputs['initial_ark'].tobytes() == _ARK * 65_536
    assert outputs['subbytes'].tobytes() == _SUB * 65_536


@pytest.mark.parametrize('points', [
    [[0] * 16], np.zeros((1, 16), dtype=np.int8), np.zeros(16, dtype=np.uint8),
    np.zeros((1, 4, 4), dtype=np.uint8), np.zeros((1, 15), dtype=np.uint8),
    np.zeros((0, 16), dtype=np.uint8), np.broadcast_to(np.uint8(0), (65_537, 16)),
])
def test_invalid_batch(points: object) -> None:
    with pytest.raises(ValueError, match='plaintexts'):
        aes128.initial_layers(cast(NDArray[np.uint8], points), _KEY)


class _Key(bytes):
    pass


@pytest.mark.parametrize('key', [_KEY[:-1], _KEY + b'0', bytearray(_KEY),
                                 memoryview(_KEY), _Key(_KEY), None])
def test_invalid_key(key: object) -> None:
    with pytest.raises(ValueError, match='key'):
        aes128.initial_layers(np.frombuffer(_P, dtype=np.uint8).reshape(1, 16), cast(bytes, key))
