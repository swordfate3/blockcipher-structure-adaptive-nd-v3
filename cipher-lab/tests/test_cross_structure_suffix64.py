"""Public vectors and artificial blocks only. No sampling, labels or training."""
from __future__ import annotations

from collections.abc import Callable
from struct import pack, unpack
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.ciphers import cham, simeck, simon, skinny, speck64, suffix64

_Words = NDArray[np.uint64]
_CIPHERS = ('simon', 'skinny', 'simeck', 'speck', 'cham')
_KEY128 = '1b1a1918131211100b0a090803020100'
# SIMON/SPECK Implementation Guide, SKINNY/SIMECK papers, and the pinned
# historical CHAM gate's original 80-round vector in numeric word order.
_VECTORS = {
    'simon': (_KEY128, 0x656B696C20646E75, 44, 0x44C8FC20B9DFA07A),
    'skinny': ('f5269826fc681238', 0x06034F957724D19D, 32, 0xBB39DFB2429B8AC7),
    'simeck': (_KEY128, 0x656B696C20646E75, 44, 0x45CE69025F7AB7ED),
    'speck': (_KEY128, 0x3B7265747475432D, 27, 0x8C6FA548454E028B),
    'cham': ('010003020504070609080b0a0d0c0f0e', 0x1100332255447766, 80, 0x453C63BCDCFABF4E),
}
_MODULES = {'simon': simon, 'skinny': skinny, 'simeck': simeck, 'speck': speck64}
# The isolation plugin poisons these entry points by default. Capture originals
# for this file's explicitly authorized fixtures and restore only the case's cipher.
_LEGACY = {cipher: module.encrypt_many for cipher, module in _MODULES.items()}
_SIMON_BATCH = simon.encrypt_batch


def _legacy(cipher: str, points: _Words, key: bytes, rounds: int) -> _Words:
    if cipher == 'cham':
        state = np.array([unpack('>4H', pack('>Q', int(p))) for p in points], dtype=np.uint16)
        keys = np.array([unpack('>8H', key)] * len(points), dtype=np.uint16)
        out = cham.encrypt_word_rows(state, keys, rounds)
        return np.array([unpack('>Q', pack('>4H', *row))[0] for row in out], dtype=np.uint64)
    words = unpack(f'>{len(key) // 4}I', key)[::-1]
    return np.array(_LEGACY[cipher](tuple(map(int, points)), words, rounds), dtype=np.uint64)


@pytest.mark.parametrize('cipher', _CIPHERS)
def test_public_kat_and_both_endpoints(cipher: str) -> None:
    key_hex, point, full_rounds, answer = _VECTORS[cipher]
    key = bytes.fromhex(key_hex)
    known_point = np.array([point], dtype=np.uint64)
    assert _legacy(cipher, known_point, key, full_rounds).tolist() == [answer]
    points = np.array([point, 0xF0010000ABCD7890, 0, 2**64 - 1, point], dtype=np.uint64)
    r3 = _legacy(cipher, points, key, 3)
    snapshot = r3.copy()
    r3.flags.writeable = False
    for rounds in (7, 10):
        expected = _legacy(cipher, points, key, rounds)
        result = suffix64.continue_blocks(cipher, r3, key, rounds)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(r3, snapshot)
        assert result.dtype == np.dtype(np.uint64) and result.flags.c_contiguous
        assert result.flags.writeable and not np.shares_memory(result, r3)
        # The same key and vector must produce the same row order on chunk boundaries.
        np.testing.assert_array_equal(result, np.concatenate([
            suffix64.continue_blocks(cipher, r3[:2], key, rounds),
            suffix64.continue_blocks(cipher, r3[2:], key, rounds),
        ]))


@pytest.mark.parametrize(('rounds', 'expected'), (
    (7, [0xD2D0A945050DA18C, 0xD251A905050DA38D]),
    (10, [0xA18C5B1651C8295B, 0xA38DDA1511C8275F]),
))
def test_cham_frozen_mask_with_independent_answers(rounds: int, expected: list[int]) -> None:
    # Derived with the historical scalar reference using 16-bit numeric words
    # (d1b9a3a:cipher-lab/tests/test_arx_ciphers.py), starting at round index 3.
    key = bytes.fromhex(_VECTORS['cham'][0])
    anchor = 0x0123456789ABCDEF
    mask = int.from_bytes(pack('>4H', 0x8000, 0x4000, 0, 0), 'big')
    assert mask == 0x8000400000000000
    states = np.array([anchor, anchor ^ mask], dtype=np.uint64)
    assert suffix64.continue_blocks('cham', states, key, rounds).tolist() == expected


def test_historical_cham_per_row_keys() -> None:
    key_hex, point, rounds, answer = _VECTORS['cham']
    states = np.array([unpack('>4H', pack('>Q', point))] * 2, dtype=np.uint16)
    key = bytes.fromhex(key_hex)
    keys = np.array([unpack('>8H', key), unpack('>8H', key[::-1])], dtype=np.uint16)
    out = cham.encrypt_word_rows(states, keys, rounds)
    assert pack('>4H', *out[0]) == pack('>Q', answer)
    assert not np.array_equal(out[0], out[1])
    np.testing.assert_array_equal(out[1:], cham.encrypt_word_rows(states[1:], keys[1:], rounds))


@pytest.mark.parametrize('rounds', (3, 7, 10, 44))
def test_existing_simon_batch(rounds: int) -> None:
    points = np.array([0, 2**64 - 1, 0x656B696C20646E75], dtype=np.uint64)
    key = (0x03020100, 0x0B0A0908, 0x13121110, 0x1B1A1918)
    assert _SIMON_BATCH(points, key, rounds).tolist() == list(
        _LEGACY['simon'](tuple(map(int, points)), key, rounds))
    assert _SIMON_BATCH(points[:0], key, rounds).shape == (0,)


def test_public_metadata_is_immutable() -> None:
    assert dict(suffix64.KEY_BYTES) == dict(simon=16, skinny=8, simeck=16, speck=16, cham=16)
    assert tuple(suffix64.KEY_BYTES) == tuple(suffix64.KAT_BLOCKS) == _CIPHERS
    assert dict(suffix64.KAT_BLOCKS) == dict.fromkeys(_CIPHERS, 22)
    for metadata in (suffix64.KEY_BYTES, suffix64.KAT_BLOCKS):
        with pytest.raises(TypeError):
            cast(dict[str, int], metadata)['simon'] = 0


@pytest.mark.parametrize('cipher', _CIPHERS)
def test_public_gate_counts(cipher: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if cipher in _MODULES:
        monkeypatch.setattr(_MODULES[cipher], 'encrypt_many', _LEGACY[cipher])
    calls: list[tuple[str, int, int]] = []

    def track(kind: str, entry: Callable[..., _Words]) -> Callable[..., _Words]:
        def counted(name: str, states: _Words, key: bytes, *rounds: int) -> _Words:
            calls.append((kind, len(states), rounds[-1]))
            return entry(name, states, key, *rounds)
        return counted

    monkeypatch.setattr(suffix64, '_direct', track('direct', suffix64._direct))
    monkeypatch.setattr(suffix64, '_fixed', track('fixed', suffix64._fixed))
    assert suffix64.verify_public(cipher) == suffix64.KAT_BLOCKS[cipher]
    full_rounds = _VECTORS[cipher][2]
    assert sorted(calls) == sorted([
        ('direct', 1, full_rounds), ('fixed', 1, full_rounds), ('direct', 4, 3),
        ('direct', 4, 7), ('fixed', 4, 7), ('direct', 4, 10), ('fixed', 4, 10),
    ])
    assert sum(rows for _, rows, _ in calls) == suffix64.KAT_BLOCKS[cipher]


@pytest.mark.parametrize(('fault_rounds', 'message'), ((80, 'known-answer'), (10, 'continuation')))
def test_public_gate_rejects_altered_output(
    fault_rounds: int, message: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed = suffix64._fixed

    def corrupt(cipher: str, states: _Words, key: bytes, start: int, stop: int) -> _Words:
        result = fixed(cipher, states, key, start, stop)
        if stop == fault_rounds:
            result[0] ^= np.uint64(1)
        return result

    monkeypatch.setattr(suffix64, '_fixed', corrupt)
    with pytest.raises(RuntimeError, match=message):
        suffix64.verify_public('cham')


@pytest.mark.parametrize('cipher', ('SPECK', 'x', ['simon'], 1))
def test_unknown_cipher(cipher: object) -> None:
    with pytest.raises(ValueError, match='cipher'):
        suffix64.verify_public(cast(str, cipher))
    with pytest.raises(ValueError, match='cipher'):
        suffix64.continue_blocks(cast(str, cipher), np.zeros(1, np.uint64), bytes(16), 7)


@pytest.mark.parametrize('states', (
    [0], np.zeros(1, np.int64), np.zeros(1, np.dtype(np.uint64).newbyteorder('S')),
    np.array(0, np.uint64), np.zeros((1, 2), np.uint64), np.zeros(4, np.uint64)[::2],
    np.zeros(0, np.uint64), np.zeros(65_537, np.uint64), np.ma.array([0], dtype=np.uint64),
))
def test_rejects_invalid_states(states: object) -> None:
    with pytest.raises(ValueError, match='states'):
        suffix64.continue_blocks('simon', cast(_Words, states), bytes(16), 7)


@pytest.mark.parametrize('key', (b'', bytes(15), bytes(17), bytearray(16), memoryview(bytes(16))))
def test_rejects_invalid_keys(key: object) -> None:
    with pytest.raises(ValueError, match='key'):
        suffix64.continue_blocks('cham', np.zeros(1, np.uint64), cast(bytes, key), 7)


# SKINNY has 32 rounds, so 4..32 are valid cumulative endpoints; only
# non-integers, the bare R3 start and anything past the full cipher are rejected.
@pytest.mark.parametrize('rounds', (True, 3, 33, 7.0, np.int64(10)))
def test_rejects_invalid_endpoints(rounds: object) -> None:
    with pytest.raises(ValueError, match='rounds'):
        suffix64.continue_blocks('skinny', np.zeros(1, np.uint64), bytes(8), cast(int, rounds))
