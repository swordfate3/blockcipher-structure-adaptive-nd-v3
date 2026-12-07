"""Bind the shared Routed64 plaintext splits to one-use label panels."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from os import environ
from pathlib import Path
from struct import unpack
from threading import Lock

import numpy as np

from cipher_lab.execution import Meter

from ..present64_frontier.data import Words, _binary
from ..present_r45_transfer import data as r45
from . import key_archive

_LABEL_CHUNK_ROWS = 65_536
_SPLIT_SEED = 20261204
_SPLIT_DOMAIN = 'cipher-lab/routed64-frontier'

_Key = tuple[int, ...]
_Oracle = Callable[[tuple[int, ...], _Key, int], tuple[int, ...]]

# SIMON/SPECK Implementation Guide v1.1 and the SKINNY paper's SKINNY-64/64
# vector. Plaintexts and ciphertexts use the core's MSB-first block packing.
_KATS = {
    'simon': (0x656B696C20646E75, bytes.fromhex('1b1a1918131211100b0a090803020100'),
              44, 0x44C8FC20B9DFA07A),
    'skinny': (0x06034F957724D19D, bytes.fromhex('f5269826fc681238'),
               32, 0xBB39DFB2429B8AC7),
    'speck': (0x3B7265747475432D, bytes.fromhex('1b1a1918131211100b0a090803020100'),
              27, 0x8C6FA548454E028B),
}


@dataclass(frozen=True, slots=True)
class Panels:
    """Public split/key identities and the exclusive label owner."""

    audit: dict[str, object]
    panel: Callable[[str, str], r45.Panel] = field(repr=False, compare=False)


def _oracles() -> dict[str, _Oracle]:
    from cipher_lab.ciphers import simon, skinny, speck64

    return {'simon': simon.encrypt_many, 'skinny': skinny.encrypt_many,
            'speck': speck64.encrypt_many}


def _key_words(raw: bytes) -> _Key:
    # Use the printed key's byte order, then supply the least significant word first.
    return unpack(f'>{len(raw) // 4}I', raw)[::-1]


def _keys(
    meter: Meter, raw: bytes, *, selected: set[tuple[str, int]] | None = None,
) -> tuple[dict[tuple[str, int], bytes], dict[str, dict[str, str]]]:
    keys: dict[tuple[str, int], bytes] = {}
    hashes: dict[str, dict[str, str]] = {}
    offset = 0
    for cipher, size in key_archive.KEY_LAYOUT:
        for index in (1, 2):
            start = offset
            offset += size
            if selected is not None and (cipher, index) not in selected:
                continue
            meter.check()
            key_bytes = raw[start:offset]
            keys[cipher, index] = key_bytes
            hashes.setdefault(cipher, {})[f'k{index:02d}'] = sha256(key_bytes).hexdigest()
    return keys, hashes


def _encrypt(meter: Meter, oracle: _Oracle, points: tuple[int, ...], key: _Key,
             rounds: int, *, expected: int | None = None) -> tuple[int, ...]:
    rows = len(points)
    meter.reserve('real_blocks', rows)
    try:
        result = oracle(points, key, rounds)
    except Exception:
        # Provider exceptions may contain the arguments. Discard the original chain.
        pass
    else:
        if (type(result) is not tuple or len(result) != rows
                or any(type(word) is not int or not 0 <= word < 2**64 for word in result)):
            raise ValueError('invalid label block response')
        if expected is not None and result != (expected,):
            raise ValueError('KAT_FAILED')
        meter.complete('real_blocks', rows)
        return result
    raise ValueError('label oracle failed')


def _label(meter: Meter, oracle: _Oracle, points: Words, key: _Key, rounds: int) -> r45.Panel:
    labels = np.empty((len(points), 64), dtype=np.uint8)
    for start in range(0, len(points), _LABEL_CHUNK_ROWS):
        stop = start + _LABEL_CHUNK_ROWS
        chunk = tuple(map(int, points[start:stop]))
        result = _encrypt(meter, oracle, chunk, key, rounds)
        labels[start:stop] = _binary(np.asarray(result, dtype=np.uint64))
    return r45.Panel(points, labels)


def production(meter: Meter, *, cells: Mapping[str, tuple[str, int, int]] | None = None,
               key_sha256: Mapping[str, str] | None = None,
               label_sha256: Mapping[tuple[str, str], str] | None = None) -> Panels:
    """Admit the pinned archive and plaintext, with optional per-slot identity checks."""
    from . import config

    meter.check()
    archive_sha = config.KEY_ARCHIVE_SHA256
    if environ.get('ROUTED64_KEY_ARCHIVE_SHA256') != archive_sha:
        raise ValueError('invalid key archive')
    active_cells = dict(config.CELLS if cells is None else cells)
    keys, key_hashes = _keys(meter, key_archive.read(
        Path(environ.get('ROUTED64_KEY_ARCHIVE', '')), archive_sha,
    ), selected=None if cells is None else {
        (cipher, index) for cipher, _, index in active_cells.values()
    })
    if key_sha256 is not None and (key_sha256.keys() != active_cells.keys() or any(
        key_hashes.get(cipher, {}).get(f'k{index:02d}') != key_sha256[slot]
        for slot, (cipher, _, index) in active_cells.items()
    )):
        raise ValueError('key SHA-256 mismatch')
    pinned_labels = None if label_sha256 is None else dict(label_sha256)
    if pinned_labels is not None and pinned_labels.keys() != {
        (slot, split) for slot in active_cells for split in ('train', 'test')
    }:
        raise ValueError('incomplete label SHA-256 pins')
    train_rows, test_rows = config.TRAIN_ROWS, config.TEST_ROWS
    if train_rows <= 0 or test_rows <= 0:
        raise ValueError('invalid plaintext split sizes')
    train = r45._sample_test(meter, exclude=(), domain=f'{_SPLIT_DOMAIN}/train/v1',
                             seed=_SPLIT_SEED, rows=train_rows)
    train_sha = sha256(train.astype('<u8', copy=False)).hexdigest()
    if train_sha != config.TRAIN_PLAINTEXT_SHA256:
        raise ValueError('TRAIN plaintext SHA-256 mismatch')
    test = r45._sample_test(meter, exclude=(train,), domain=f'{_SPLIT_DOMAIN}/test/v1',
                            seed=_SPLIT_SEED, rows=test_rows)
    test_sha = sha256(test.astype('<u8', copy=False)).hexdigest()
    if test_sha != config.TEST_PLAINTEXT_SHA256:
        raise ValueError('TEST plaintext SHA-256 mismatch')
    parts = {'train': np.frombuffer(train.tobytes(), dtype=np.uint64),
             'test': np.frombuffer(test.tobytes(), dtype=np.uint64)}
    oracles = _oracles()
    audit: dict[str, object] = {
        'train_rows': train_rows,
        'test_rows': test_rows,
        'train_plaintext_sha256': train_sha,
        'test_plaintext_sha256': test_sha,
        'key_archive_sha256': archive_sha,
        'key_sha256': key_hashes,
    }
    meter.check()
    attempted: set[tuple[str, str]] = set()
    trained: set[str] = set()
    active = Lock()

    def panel(slot: str, split: str) -> r45.Panel:
        if not active.acquire(blocking=False):
            raise ValueError('label panel request is not reentrant')
        try:
            if (type(slot) is not str or slot not in active_cells
                    or type(split) is not str or split not in parts):
                raise ValueError('invalid label panel')
            identity = slot, split
            if identity in attempted:
                raise ValueError('label panel already requested')
            if split == 'test' and slot not in trained:
                raise ValueError('TEST requires completed TRAIN')
            # An eligible request spends its single attempt even if reserve or the
            # final resource check fails. Only returned TRAIN panels open TEST.
            attempted.add(identity)
            meter.check()
            cipher, rounds, index = active_cells[slot]
            key = _key_words(keys[cipher, index])
            result = _label(meter, oracles[cipher], parts[split], key, rounds)
            if pinned_labels is not None and result.label_sha256 != pinned_labels[identity]:
                raise ValueError(f'{split.upper()} label SHA-256 mismatch')
            meter.check()
            if split == 'train':
                trained.add(slot)
            return result
        finally:
            active.release()

    return Panels(audit, panel)


def gate(meter: Meter, *, cells: Mapping[str, tuple[str, int, int]] | None = None) -> None:
    """Check the public full-round vectors for the requested ciphers."""
    from . import config

    ciphers = set(_KATS) if cells is None else {cipher for cipher, _, _ in cells.values()}
    if (not ciphers or not ciphers.issubset(_KATS)
            or (cells is None and config.KAT_BLOCKS != len(_KATS))):
        raise ValueError('invalid public KAT budget')
    oracles = _oracles()
    for cipher, (point, raw, rounds, expected) in _KATS.items():
        if cipher in ciphers:
            _encrypt(meter, oracles[cipher], (point,), _key_words(raw), rounds, expected=expected)
    meter.check()
