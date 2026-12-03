"""Exercise mixed-key data admission and streaming with artificial inputs only."""
from __future__ import annotations

import secrets
from collections.abc import Generator, Iterator
from datetime import UTC, datetime
from hashlib import sha256
from inspect import getgeneratorlocals
from struct import pack
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Words
from cipher_lab_plugins.direct_block.present_r3_multikey import config, data
from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_TRAIN = (0x8000000000000000, *range(1, 48))
_TEST = (0xFEDCBA9876543210, 99, 52)
_IDS = (*(f'T{i:02d}' for i in range(1, 17)), *(f'H{i:02d}' for i in range(1, 17)))
_KEYS = tuple(pack('>HII', i + 64, i + 32, i) for i in range(1, 33))
_TRAIN_BLOCKS = len(_TRAIN)
_ALL_BLOCKS = _TRAIN_BLOCKS + len(_TEST) * len(_IDS)


def _meter(cap: int = _ALL_BLOCKS) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0)
    return Meter(policy, clocks, lambda: 0)


def _counts(meter: Meter, attempted: int, completed: int) -> None:
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == attempted
    assert counts['completed_real_blocks'] == completed
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == 0


def _packed(words: tuple[int, ...], endian: str = '<') -> bytes:
    return pack(f'{endian}{len(words)}Q', *words)


def _bits(words: tuple[int, ...]) -> list[list[int]]:
    return [[int(bit) for bit in f'{word:064b}'] for word in words]


def _word_labels(words: tuple[int, ...], index: int) -> tuple[int, ...]:
    return tuple(word ^ (index << 56) ^ index for word in words)


class _Inputs:
    def __init__(self) -> None:
        self.keys: Iterator[object] = iter(_KEYS)
        self.draw_sizes: list[int] = []
        self.frames: list[bytes] = []

    def draw(self, size: int) -> object:
        self.draw_sizes.append(size)
        value = next(self.keys)
        if isinstance(value, OSError):
            raise value
        return value

    def stream(self, frame: bytes) -> SimpleNamespace:
        split = ('train', 'test')[len(self.frames)]
        assert frame == f'cipher-lab/present80/r3-multikey/{split}/v1'.encode() + b'\x00' + pack(
            '<Q', 20261203,
        )
        self.frames.append(frame)
        # An in-split duplicate and overlaps with both ends of TRAIN must be rejected.
        draws = (_TRAIN[0], *_TRAIN) if len(self.frames) == 1 else (
            _TRAIN[-1], _TEST[0], _TEST[0], _TRAIN[0], *_TEST[1:],
        )
        return SimpleNamespace(digest=lambda size: _packed(draws).ljust(size, b'\x00'))


@pytest.fixture
def inputs(monkeypatch: pytest.MonkeyPatch) -> _Inputs:
    fixture = _Inputs()
    monkeypatch.setattr(config, 'TRAIN_ROWS', len(_TRAIN))
    monkeypatch.setattr(config, 'TEST_ROWS', len(_TEST))
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 2)
    monkeypatch.setattr(r45, 'shake_256', fixture.stream)
    monkeypatch.setattr(secrets, 'token_bytes', fixture.draw)

    def forbidden(*args: object) -> Words:
        pytest.fail('labels require an artificial oracle')

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    return fixture


def test_balanced_train_and_deferred_shared_test(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    meter = _meter()
    calls: list[tuple[int, tuple[int, ...]]] = []
    buffers: list[Words] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        index = key[0]
        assert 1 <= index <= 32 and key == (index, index + 32, index + 64)
        assert rounds == (3,) and points.dtype == np.uint64 and points.flags.c_contiguous
        words = tuple(map(int, points))
        backing: object = points.base
        assert len(words) <= 2 and type(backing) is bytes
        assert backing == _packed(words, '=')
        with pytest.raises(ValueError):
            points.setflags(write=True)
        completed = sum(len(chunk) for _, chunk in calls)
        _counts(meter, completed + len(words), completed)
        calls.append((index, words))
        result = np.array(_word_labels(words, index), dtype=np.uint64).reshape(-1, 1)
        buffers.append(result)
        return result

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    panels = data.production(meter)
    assert len(inputs.frames) == 2 and inputs.draw_sizes == [10] * 32
    assert isinstance(panels.train, r45.Panel)
    assert tuple(map(int, panels.test_points)) == _TEST
    assert set(_TRAIN).isdisjoint(panels.test_points)
    assert panels.test_points.dtype == np.uint64 and panels.test_points.flags.c_contiguous
    with pytest.raises(ValueError):
        panels.test_points.setflags(write=True)
    # Give each access an independent array header over the immutable storage.
    assert panels.test_points is not panels.test_points
    for buffer in buffers:
        buffer.fill(0)
    buffers.clear()

    groups = [_TRAIN[start:start + 3] for start in range(0, len(_TRAIN), 3)]
    assert calls == [(i, chunk) for i, group in enumerate(groups, 1)
                     for chunk in (group[:2], group[2:])]
    expected_train = _bits(tuple(word for i, group in enumerate(groups, 1)
                                 for word in _word_labels(group, i)))
    # Exercise stable paired rows under a global order that mixes all key groups.
    order = np.arange(len(_TRAIN), dtype=np.intp).reshape(-1, 3).T.ravel()
    x, y = panels.train.batch(order)
    np.testing.assert_array_equal(x, np.asarray(_bits(_TRAIN))[order])
    np.testing.assert_array_equal(y, np.asarray(expected_train)[order])
    assert x.dtype == np.float32 and y.dtype == np.uint8
    assert not panels.train.labels.flags.writeable
    label_bytes = np.asarray(expected_train, dtype=np.uint8).tobytes()
    audit = {
        'train_rows': len(_TRAIN), 'train_rows_per_key': 3, 'test_rows': len(_TEST),
        'train_key_count': 16, 'holdout_key_count': 16,
        'train_holdout_intersection_count': 0,
        'key_batch_sha256': sha256(
            b'cipher-lab/present80/r3-multikey/key-batch/v1\x00' + b''.join(_KEYS),
        ).hexdigest(),
        'train_plaintext_sha256': sha256(_packed(_TRAIN)).hexdigest(),
        'test_plaintext_sha256': sha256(_packed(_TEST)).hexdigest(),
        'train_label_sha256': sha256(label_bytes).hexdigest(),
        'train_panel_sha256': sha256(_packed(_TRAIN, '>') + label_bytes).hexdigest(),
    }
    assert panels.audit == audit

    _counts(meter, _TRAIN_BLOCKS, _TRAIN_BLOCKS)
    stream = panels.test()
    with pytest.raises(ValueError, match='already requested'):
        panels.test()
    _counts(meter, _TRAIN_BLOCKS, _TRAIN_BLOCKS)

    for i, key_id in enumerate(_IDS, 1):
        actual, labels = next(stream)
        assert actual == key_id
        _counts(meter, _TRAIN_BLOCKS + i * len(_TEST), _TRAIN_BLOCKS + i * len(_TEST))
        assert calls[-2:] == [(i, _TEST[:2]), (i, _TEST[2:])]
        for buffer in buffers:
            buffer.fill(0)
        buffers.clear()
        assert labels.dtype == np.uint8 and labels.flags.c_contiguous
        with pytest.raises(ValueError):
            labels.setflags(write=True)
        np.testing.assert_array_equal(labels, _bits(_word_labels(_TEST, i)))

    with pytest.raises(StopIteration):
        next(stream)
    with pytest.raises(ValueError, match='already requested'):
        panels.test()
    _counts(meter, _ALL_BLOCKS, _ALL_BLOCKS)
    assert panels.audit == audit and inputs.draw_sizes == [10] * 32
    assert capsys.readouterr() == ('', '')


@pytest.mark.parametrize(('invalid', 'message'), [
    (_KEYS[0], 'collision'), (b'123456789', 'invalid synthetic key draw'),
    (b'12345678901', 'invalid synthetic key draw'),
    (bytearray(10), 'invalid synthetic key draw'),
])
def test_invalid_last_draw_uses_no_labels_or_retries(
    inputs: _Inputs, invalid: object, message: str,
) -> None:
    inputs.keys = iter((*_KEYS[:-1], invalid))
    meter = _meter()
    with pytest.raises(ValueError, match=message):
        data.production(meter)
    assert inputs.draw_sizes == [10] * 32
    _counts(meter, 0, 0)


def test_entropy_failure_is_public_and_not_retried(inputs: _Inputs) -> None:
    inputs.keys = iter((_KEYS[0], OSError('private entropy details')))
    meter = _meter()
    with pytest.raises(Stopped, match='^RANDOM_UNAVAILABLE$') as error:
        data.production(meter)
    assert error.value.__context__ is None
    assert inputs.draw_sizes == [10, 10]
    _counts(meter, 0, 0)


def test_train_budget_stop_precedes_next_dispatch(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter(cap=2)
    calls: list[tuple[int, ...]] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        calls.append(tuple(map(int, points)))
        _counts(meter, 2, 0)
        return np.zeros((len(points), 1), dtype=np.uint64)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    with pytest.raises(Stopped, match='^REAL_BLOCKS_LIMIT$'):
        data.production(meter)
    assert calls == [_TRAIN[:2]] and inputs.draw_sizes == [10] * 32
    _counts(meter, 2, 2)


def test_closing_a_partial_stream_discards_remaining_keys(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter()

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        return np.zeros((len(points), 1), dtype=np.uint64)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    panels = data.production(meter)
    stream = panels.test()
    assert isinstance(stream, Generator)
    assert next(stream)[0] == 'T01'
    pending = getgeneratorlocals(stream)['keys']
    assert tuple(pending) == _IDS[1:]
    assert _KEYS[0] not in pending.values()
    stream.close()
    assert not pending
    _counts(meter, _TRAIN_BLOCKS + len(_TEST), _TRAIN_BLOCKS + len(_TEST))
    with pytest.raises(ValueError, match='already requested'):
        panels.test()


@pytest.mark.parametrize('fault', ['budget', 'shape', 'dtype', 'strided', 'alias', 'raise'])
def test_test_failure_records_attempt_and_prevents_revisit(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    meter = _meter(cap=_TRAIN_BLOCKS + len(_TEST) if fault == 'budget' else _ALL_BLOCKS)
    calls: list[tuple[int, ...]] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        words = tuple(map(int, points))
        calls.append(words)
        rows = len(words)
        if words == _TEST[:2] and key[0] == 2:
            if fault == 'shape':
                return np.zeros(rows, dtype=np.uint64)
            if fault == 'dtype':
                return cast(Words, np.zeros((rows, 1), dtype=np.uint8))
            if fault == 'strided':
                return np.zeros((rows, 2), dtype=np.uint64)[:, :1]
            if fault == 'alias':
                return points.reshape(-1, 1)
            if fault == 'raise':
                raise RuntimeError('private oracle details')
        return np.zeros((rows, 1), dtype=np.uint64)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    panels = data.production(meter)
    stream = panels.test()
    assert next(stream)[0] == 'T01'
    completed = _TRAIN_BLOCKS + len(_TEST)
    if fault == 'budget':
        with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
            next(stream)
        assert calls[-1] == _TEST[2:]
        _counts(meter, completed, completed)
    else:
        with pytest.raises(ValueError, match='^invalid label block response$') as error:
            next(stream)
        assert error.value.__context__ is None and calls[-1] == _TEST[:2]
        _counts(meter, completed + 2, completed)
    with pytest.raises(StopIteration):
        next(stream)
    with pytest.raises(ValueError, match='already requested'):
        panels.test()
