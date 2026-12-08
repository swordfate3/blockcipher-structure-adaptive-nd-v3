"""Public fixed-fixture checks for PRESENT-80 whitened three-to-seven continuation.

Expected endpoints were derived once with the independent scalar reference
``cipher_lab.ciphers.present.encrypt_many`` and are frozen here as public KATs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.ciphers.present_prefix import encrypt_prefixes
from cipher_lab.ciphers.present_resume import resume_r3_to_r7

_KEY_A = (0x03020100, 0x07060504, 0x0B0A)
_KEY_B = (0x01234567, 0x89ABCDEF, 0x0123)
_POINTS = (0x0000000000000000, 0x0123456789ABCDEF,
           0xFEDCBA9876543210, 0xFFFFFFFFFFFFFFFF)
_KAT: tuple[tuple[tuple[int, int, int], tuple[int, ...],
                  tuple[int, ...], tuple[int, ...]], ...] = (
    (_KEY_A, _POINTS,
     (0x091DFD264A6C8E9E, 0x2ED3BE554B0603AB,
      0xD041B82500EA3737, 0xD334DE4E70A7F894),
     (0x6815A1C13D70C2CD, 0x753FB127D0ECECDC,
      0xF32F7F2E960B4914, 0x66AD62F3DB1ACC19)),
    (_KEY_B, _POINTS,
     (0x1D15A96F93ECF127, 0x15A28D7B6D46C851,
      0x53422C1666A187D7, 0x0E1081CBD02DE316),
     (0x6BD34446E2CB7187, 0xF3BD72B927CF32A8,
      0xA685ED7DD0A1A53F, 0x34CC64A4F51C65E5)),
)


def _points(size: int) -> NDArray[np.uint64]:
    index = np.arange(size, dtype=np.uint64)
    return index * np.uint64(0x9E37) | np.uint64(0x5A5A000000000000)


@pytest.mark.parametrize(('key', 'points', 'three', 'seven'), _KAT)
def test_public_kat_continuation_is_whitened_round_seven(
        key: tuple[int, int, int], points: tuple[int, ...],
        three: tuple[int, ...], seven: tuple[int, ...]) -> None:
    states = np.array(three, dtype=np.uint64)
    unchanged = states.tobytes()

    result = resume_r3_to_r7(states, key)

    assert states.tobytes() == unchanged
    assert result is not states
    assert result.dtype == np.uint64
    assert result.shape == (len(points),)
    assert result.flags.c_contiguous
    assert result.tolist() == list(seven)
    assert encrypt_prefixes(np.array(points, dtype=np.uint64), key, (3, 7))[:, 1].tolist() == list(
        seven)


@pytest.mark.parametrize('size', [1, 2, 65536])
def test_matches_public_prefix_oracle_at_supported_bounds(size: int) -> None:
    points = _points(size)
    prefixes = encrypt_prefixes(points, _KEY_A, (3, 7))
    states = prefixes[:, 0].copy()

    result = resume_r3_to_r7(states, _KEY_A)

    np.testing.assert_array_equal(result, prefixes[:, 1])
    np.testing.assert_array_equal(states, prefixes[:, 0])


def test_one_endpoint_bit_flip_changes_only_that_endpoint() -> None:
    points = _points(4)
    states = encrypt_prefixes(points, _KEY_B, (3,))[:, 0].copy()
    baseline = resume_r3_to_r7(states, _KEY_B)
    flipped = states.copy()
    flipped[1] ^= np.uint64(1 << 31)

    changed = resume_r3_to_r7(flipped, _KEY_B)

    assert int(changed[1]) != int(baseline[1])
    np.testing.assert_array_equal(changed[[0, 2, 3]], baseline[[0, 2, 3]])


def test_rejects_invalid_states() -> None:
    good = np.zeros(2, dtype=np.uint64)
    bad_states: list[Any] = [
        [0, 1],
        np.zeros(2, dtype=np.uint32),
        np.zeros(2, dtype=np.int64),
        np.zeros((2, 1), dtype=np.uint64),
        np.zeros(0, dtype=np.uint64),
        np.zeros(65537, dtype=np.uint64),
        np.zeros(4, dtype=np.uint64)[::2],
    ]
    for bad in bad_states:
        with pytest.raises(ValueError, match='states'):
            resume_r3_to_r7(bad, _KEY_A)
    assert resume_r3_to_r7(good, _KEY_A).shape == (2,)


def test_rejects_invalid_key_words() -> None:
    good = np.zeros(1, dtype=np.uint64)
    bad_keys: list[Any] = [
        [0, 0, 0],
        (0, 0),
        (0, 0, 0, 0),
        (0, 0, 1 << 16),
        (0, 0, -1),
        (0, 1 << 32, 0),
        (0, 0, True),
        (0, 0, 1.0),
    ]
    for bad in bad_keys:
        with pytest.raises(ValueError, match='key_words'):
            resume_r3_to_r7(good, bad)
