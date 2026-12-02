"""Synthetic matched TRAIN arms, shared DEV and contiguous held-out TEST groups."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from hashlib import sha256
from typing import Literal, TypedDict, cast

import numpy as np

from cipher_lab.execution import Meter, Stopped

from ..mask_aux_single.data import (
    _PAIR_KEY,
    _SPLIT_IDS,
    BatchPanel,
    PairKeys,
    Sample,
    _keys,
    _points,
    _require_disjoint,
    _sample,
)
from ..prefix_bridge.data import Draw, Encrypt, Split, Words
from ..prefix_bridge.kat import Key
from ..present_card_per_pair_key import config as base
from ..present_card_per_pair_key.cipher import MAX_PAIRS, encrypt_pairs
from ..present_card_per_pair_key.data import DrawBytes, EncryptPairs, _call
from ..present_card_per_pair_key.data import Panels as PairPanels

METHOD = 'innovation1-present-card-heldout-keys-v1'
FIXED, PER_PAIR = base.FIXED, base.PER_PAIR
TRAIN_ROWS, DEV_ROWS = base.TRAIN_ROWS, base.DEV_ROWS
DIFFERENCE, ROUNDS = base.DIFFERENCE, base.ROUNDS
DATA_SEED = 20261202
TEST_KEYS, TEST_ROWS_PER_KEY = 64, 2048
_KEY_WIDTH = 10
_KEY_RECORD = np.dtype([('low', '<u8'), ('high', '<u2')])


class KeyIdentity(TypedDict):
    unique_keys: int
    sha256: str


class Intersections(TypedDict):
    train_dev: int | None
    train_test: int | None
    dev_test: int | None


class TestGroups(TypedDict):
    count: int
    rows_per_key: int
    positives_per_key: int


class BlockCounts(TypedDict):
    attempted: int
    completed: int


class KeyAudit(TypedDict):
    schema_version: Literal[1]
    data_seed: int
    train: KeyIdentity | None
    dev: KeyIdentity | None
    test: KeyIdentity | None
    intersections: Intersections
    test_status: Literal['pending', 'closed', 'failed', 'admitted']
    test_groups: TestGroups
    test_blocks: BlockCounts


class PanelAdmissionError(ValueError):
    """A TRAIN/DEV rejection with the anonymous audit available at failure."""

    def __init__(self, reason: str, key_audit: Mapping[str, object]) -> None:
        super().__init__(reason)
        self.key_audit = deepcopy(dict(key_audit))


class Panels(PairPanels):
    def __init__(self, trains: dict[str, BatchPanel], dev: BatchPanel,
                 generate_test: Callable[[], BatchPanel], audit: KeyAudit) -> None:
        super().__init__(trains, dev, generate_test)
        self._audit = audit

    @property
    def key_audit(self) -> dict[str, object]:
        """Return a detached JSON snapshot, including preflight and partial TEST evidence."""
        return deepcopy(dict(self._audit))

    def close(self) -> None:
        """Discard any pending TEST generator and its private state."""
        if self._pending:
            self._pending.clear()
            self._audit['test_status'] = 'closed'


def _draw_fixed(draw: Draw) -> int:
    try:
        secret = draw(80)
        if type(secret) is not int or not 0 <= secret < 1 << 80:
            raise ValueError
    except Stopped:
        raise
    except Exception:
        raise ValueError('PRIVATE_SOURCE_FAILED') from None
    return secret


def _draw_records(meter: Meter, draw_bytes: DrawBytes, count: int) -> tuple[bytes, set[bytes]]:
    meter.check()
    size = count * _KEY_WIDTH
    try:
        raw = draw_bytes(size)
        if type(raw) is not bytes or len(raw) != size:
            raise ValueError
    except Stopped:
        raise
    except Exception:
        raise ValueError('PRIVATE_SOURCE_FAILED') from None
    return raw, {raw[i:i + _KEY_WIDTH] for i in range(0, size, _KEY_WIDTH)}


def _identity(keys: set[bytes]) -> KeyIdentity:
    digest = sha256(f'{METHOD}/key-set/v1\0'.encode('ascii'))
    for key in sorted(keys):
        digest.update(key)
    return {'unique_keys': len(keys), 'sha256': digest.hexdigest()}


def _paired(meter: Meter, encrypt: EncryptPairs, pairs: Words, raw: bytes, repeat: int) -> Words:
    records = np.frombuffer(raw, dtype=_KEY_RECORD)
    low = records['low'].astype(np.uint64, order='C', copy=True)
    high = records['high'].astype(np.uint16, order='C', copy=True)
    if repeat > 1:
        low, high = low.repeat(repeat), high.repeat(repeat)
    points = pairs.copy()
    return _call(meter, pairs, lambda: encrypt(points, low, high),
                 (points, low, high), (len(pairs), 2))


def _blocks(meter: Meter) -> tuple[int, int]:
    counts = meter.snapshot()
    return cast(int, counts['attempted_real_blocks']), cast(int, counts['completed_real_blocks'])


def make_panels(meter: Meter, draw: Draw, draw_bytes: DrawBytes, encrypt: Encrypt,
                encrypt_pairs: EncryptPairs, *, sample: Sample = _sample) -> Panels:
    meter.check()
    train_rows, dev_rows = TRAIN_ROWS, DEV_ROWS
    groups, group_rows, data_seed = TEST_KEYS, TEST_ROWS_PER_KEY, DATA_SEED
    if any(type(rows) is not int or rows < 2 or rows % 2
           for rows in (train_rows, dev_rows, group_rows)):
        raise ValueError('UNBALANCED_PANEL_ROWS')
    if type(groups) is not int or groups < 1 or group_rows > MAX_PAIRS:
        raise ValueError('INVALID_TEST_GROUPS')

    earlier_plain: list[PairKeys] = []
    earlier_cipher: list[PairKeys] = []

    def generate(split: Split, rows: int, raw: bytes,
                 fixed_key: Key | None = None) -> dict[str, BatchPanel]:
        meter.check()
        seed = [data_seed, _SPLIT_IDS[split]]
        lrng, rng = (np.random.default_rng(np.random.SeedSequence([*seed, i])) for i in (0, 1))
        grouped = split == 'test'
        label_rows = group_rows if grouped else rows
        labels = np.empty((rows, 1), dtype=np.uint8)
        for start in range(0, rows, label_rows):
            labels[start:start + label_rows, 0] = lrng.permutation(label_rows) < label_rows // 2
        slots = (PER_PAIR,) if fixed_key is None else (FIXED, PER_PAIR)
        words = {slot: np.empty((rows, 2), dtype=np.uint64) for slot in slots}
        plain = np.empty(group_rows if grouped else rows, _PAIR_KEY)
        cipher = {slot: np.empty_like(plain) for slot in slots}
        chunk = group_rows if grouped else MAX_PAIRS
        for start in range(0, rows, chunk):
            meter.check()
            end = min(start + chunk, rows)
            pairs = _points(rng, end - start, labels[start:end], sample, DIFFERENCE)
            at = slice(0, end - start) if grouped else slice(start, end)
            _keys(pairs, plain[at])
            _require_disjoint(plain[at], earlier_plain)
            for slot in slots:
                if slot == FIXED:
                    assert fixed_key is not None
                    points = pairs.flatten()
                    result = _call(meter, pairs, lambda: encrypt(points, fixed_key, ROUNDS),
                                   (points,), (points.size, 1))
                else:
                    first, last = (start // group_rows, end // group_rows) if grouped else (
                        start, end)
                    result = _paired(meter, encrypt_pairs, pairs,
                                     raw[first * _KEY_WIDTH:last * _KEY_WIDTH],
                                     group_rows if grouped else 1)
                _keys(result, cipher[slot][at])
                _require_disjoint(cipher[slot][at], earlier_cipher)
                words[slot][start:end] = result
        if not grouped:
            meter.check()
            plain.sort(kind='quicksort')
            earlier_plain.append(plain)
            for keys in cipher.values():
                meter.check()
                keys.sort(kind='quicksort')
                earlier_cipher.append(keys)
        labels.flags.writeable = False
        panels = {}
        for slot, result in words.items():
            meter.check()
            digest = sha256(f'{METHOD}/{split}/{slot}/{rows}/N,2/<u8/MSB0/N,1/u8/'.encode('ascii'))
            digest.update(memoryview(labels))
            digest.update(memoryview(result.astype('<u8', copy=False)))
            result.flags.writeable = False
            panels[slot] = BatchPanel(result, labels, digest.hexdigest(), True)
        return panels

    audit: KeyAudit = {
        'schema_version': 1, 'data_seed': data_seed, 'train': None, 'dev': None, 'test': None,
        'intersections': {'train_dev': None, 'train_test': None, 'dev_test': None},
        'test_status': 'closed',
        'test_groups': {'count': groups, 'rows_per_key': group_rows,
                        'positives_per_key': group_rows // 2},
        'test_blocks': {'attempted': 0, 'completed': 0},
    }
    # Keep the identity of each complete candidate set, even if it is rejected.
    try:
        secret = _draw_fixed(draw)
        raw, train = _draw_records(meter, draw_bytes, train_rows)
        train.add(secret.to_bytes(_KEY_WIDTH, 'little'))
        audit['train'] = _identity(train)
        if len(train) != train_rows + 1:
            raise ValueError('DUPLICATE_PRIVATE_KEY')
        key = (secret & 0xFFFFFFFF, (secret >> 32) & 0xFFFFFFFF, secret >> 64)
        trains = generate('train', train_rows, raw, key)
        del secret, key, raw

        raw, dev = _draw_records(meter, draw_bytes, dev_rows)
        audit['dev'] = _identity(dev)
        train_dev = len(train & dev)
        audit['intersections']['train_dev'] = train_dev
        if len(dev) != dev_rows or train_dev:
            raise ValueError('DUPLICATE_PRIVATE_KEY')
        dev_panel = generate('dev', dev_rows, raw)[PER_PAIR]
        del raw
    except ValueError as error:
        raise PanelAdmissionError(str(error), audit) from None
    audit['test_status'] = 'pending'

    def generate_test() -> BatchPanel:
        attempted, completed = _blocks(meter)
        audit['test_status'] = 'failed'
        try:
            raw, test = _draw_records(meter, draw_bytes, groups)
            audit['test'] = _identity(test)
            train_test, dev_test = len(train & test), len(dev & test)
            audit['intersections']['train_test'] = train_test
            audit['intersections']['dev_test'] = dev_test
            if len(test) != groups or train_test or dev_test:
                raise ValueError('DUPLICATE_PRIVATE_KEY')
            panel = generate('test', groups * group_rows, raw)[PER_PAIR]
            audit['test_status'] = 'admitted'
            return panel
        finally:
            after_attempted, after_completed = _blocks(meter)
            audit['test_blocks'] = {'attempted': after_attempted - attempted,
                                    'completed': after_completed - completed}
            train.clear()
            dev.clear()
            earlier_plain.clear()
            earlier_cipher.clear()

    return Panels(trains, dev_panel, generate_test, audit)


def production_panels(meter: Meter) -> Panels:
    from secrets import randbits, token_bytes

    from cipher_lab.ciphers.present_prefix import encrypt_prefixes

    return make_panels(meter, randbits, token_bytes, encrypt_prefixes, encrypt_pairs,
                       sample=_sample)
