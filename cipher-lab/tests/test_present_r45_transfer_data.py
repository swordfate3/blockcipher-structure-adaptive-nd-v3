"""R4/R5 data preparation with an in-memory archive and artificial labels."""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256, shake_256
from inspect import getclosurevars
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Words
from cipher_lab_plugins.direct_block.present_r3_key_control import config as r3_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as r3_data
from cipher_lab_plugins.direct_block.present_r45_transfer import config, data

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ARCHIVE = bytes(range(20))
_K01: Key = (0x06070809, 0x02030405, 0x0001)
_TRAIN = (0x0123456789ABCDEF, 25, 11, 0x8000000000000000, 6)
_OLD_TEST = (31, 0xFEDCBA9876543210, 17)
_TEST_FRAME = b'cipher-lab/present80/r45-transfer/test/v1\x00' + (20261203).to_bytes(8, 'little')


def _meter(cap: int = 14) -> Meter:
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


class _Archive:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.reads = 0
        self.valid = True

    def read(self, path: Path, pin: str, count: int) -> bytes:
        assert (path, pin, count) == (self.path, sha256(_ARCHIVE).hexdigest(), 2)
        self.reads += 1
        if not self.valid:
            raise ValueError('invalid key batch')
        return _ARCHIVE


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Archive:
    fixture = _Archive(tmp_path / 'in-memory-archive')
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(fixture.path))
    monkeypatch.setattr(data, 'read_batch', fixture.read)
    monkeypatch.setattr(r3_config, 'KEY_COUNT', 2)
    monkeypatch.setattr(r3_config, 'KEY_BATCH_SHA256', sha256(_ARCHIVE).hexdigest())
    monkeypatch.setattr(r3_config, 'TRAIN_ROWS', len(_TRAIN))
    monkeypatch.setattr(r3_config, 'TEST_ROWS', len(_OLD_TEST))
    train_bytes, test_bytes = _packed(_TRAIN), _packed(_OLD_TEST)
    monkeypatch.setattr(r3_config, 'PANEL_SHA256', sha256(train_bytes + test_bytes).hexdigest())
    monkeypatch.setattr(r3_config, 'TRAIN_PANEL_SHA256', sha256(train_bytes).hexdigest())
    monkeypatch.setattr(r3_config, 'TEST_PANEL_SHA256', sha256(test_bytes).hexdigest())
    monkeypatch.setattr(r3_data, 'shake_256', lambda _: SimpleNamespace(
        digest=lambda size: (train_bytes + test_bytes)[:size],
    ))
    monkeypatch.setattr(config, 'TEST_ROWS', 2)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 2)

    def forbidden(*args: object) -> Words:
        pytest.fail('oracle called without an artificial label double')

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    return fixture


def test_shared_splits_and_deferred_round_specific_labels(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    meter = _meter()
    calls: list[tuple[int, tuple[int, ...]]] = []
    chunks: list[Words] = []
    buffers: list[Words] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        assert key == _K01 and rounds in ((4,), (5,))
        assert points.dtype == np.uint64 and points.flags.c_contiguous
        with pytest.raises(ValueError):
            points.setflags(write=True)
        already_done = sum(len(chunk) for _, chunk in calls)
        _counts(meter, already_done + len(points), already_done)
        words = tuple(map(int, points))
        calls.append((rounds[0], words))
        chunks.append(points)
        result = np.array([[word ^ (rounds[0] << 60)] for word in words], dtype=np.uint64)
        buffers.append(result)
        return result

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    load = data.production(meter)
    assert calls == [] and archive.reads == 1
    _counts(meter, 0, 0)

    raw = shake_256(_TEST_FRAME).digest(16)
    expected_test = (int.from_bytes(raw[:8], 'little'), int.from_bytes(raw[8:], 'little'))
    assert len(set(_TRAIN + _OLD_TEST + expected_test)) == len(_TRAIN) + len(_OLD_TEST) + 2
    panels = {}
    for depth in (4, 5):
        panels[depth, 'train'] = load(depth, 'train')
    assert calls == [(depth, chunk) for depth in (4, 5)
                     for chunk in (_TRAIN[:2], _TRAIN[2:4], _TRAIN[4:])]
    assert archive.reads == 3
    _counts(meter, 10, 10)

    for depth in (4, 5):
        panels[depth, 'test'] = load(depth, 'test')
    assert calls[-2:] == [(4, expected_test), (5, expected_test)]
    assert archive.reads == 5
    _counts(meter, 14, 14)

    for chunk, (_, words) in zip(chunks, calls, strict=True):
        assert isinstance(chunk.base, bytes)
        assert chunk.base == _packed(words, '=')
    for buffer in buffers:
        buffer.fill(0)
    for (depth, split), panel in panels.items():
        points = _TRAIN if split == 'train' else expected_test
        want_labels = _bits(tuple(word ^ (depth << 60) for word in points))
        indexes = np.arange(len(points), dtype=np.intp)
        x, y = panel.batch(indexes)
        np.testing.assert_array_equal(x, _bits(points))
        np.testing.assert_array_equal(y, want_labels)
        assert x.dtype == np.float32 and y.dtype == np.uint8 and not panel.labels.flags.writeable
        label_bytes = np.asarray(want_labels, dtype=np.uint8).tobytes()
        assert panel.plaintext_sha256 == sha256(_packed(points)).hexdigest()
        assert panel.label_sha256 == sha256(label_bytes).hexdigest()
        assert panel.panel_sha256 == panel.digest() == sha256(
            _packed(points, '>') + label_bytes,
        ).hexdigest()
        with pytest.raises(ValueError, match='already requested'):
            load(depth, split)
    assert archive.reads == 5 and len(calls) == 8
    _counts(meter, 14, 14)
    assert capsys.readouterr() == ('', '')


def test_test_stream_rejects_the_entire_history_and_its_own_duplicates(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch,
) -> None:
    draws = _packed((_TRAIN[-1], _OLD_TEST[-1], 99, 99, _OLD_TEST[0], _TRAIN[0], 42))
    frames = []

    def stream(frame: bytes) -> SimpleNamespace:
        frames.append(frame)
        return SimpleNamespace(digest=lambda length: draws.ljust(length, b'\x00'))

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        np.testing.assert_array_equal(points, [99, 42])
        return np.zeros((len(points), 1), dtype=np.uint64)

    monkeypatch.setattr(data, 'shake_256', stream)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    for _ in range(2):
        load = data.production(_meter())
        assert load(4, 'test').plaintext_sha256 == sha256(_packed((99, 42))).hexdigest()
    assert frames == [_TEST_FRAME, _TEST_FRAME]


def test_rejection_ceiling_fails_without_labels(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(data, 'shake_256', lambda _: SimpleNamespace(
        digest=lambda size: _packed((_OLD_TEST[0],)) * (size // 8),
    ))
    meter = _meter()
    with pytest.raises(ValueError, match='plaintext draw ceiling'):
        data.production(meter)
    _counts(meter, 0, 0)


@pytest.mark.parametrize('pin', ['PANEL_SHA256', 'TRAIN_PANEL_SHA256', 'TEST_PANEL_SHA256'])
def test_all_historical_plaintext_pins_are_required(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch, pin: str,
) -> None:
    monkeypatch.setattr(r3_config, pin, '0' * 64)
    meter = _meter()
    with pytest.raises(ValueError, match='invalid plaintext panel digest'):
        data.production(meter)
    _counts(meter, 0, 0)


def test_archive_must_pass_admission_and_be_rechecked_at_each_load(archive: _Archive) -> None:
    meter = _meter()
    archive.valid = False
    with pytest.raises(ValueError, match='invalid key batch'):
        data.production(meter)
    archive.valid = True
    load = data.production(meter)
    archive.valid = False
    with pytest.raises(ValueError, match='invalid key batch'):
        load(4, 'train')
    with pytest.raises(ValueError, match='invalid key batch'):
        load(5, 'test')
    archive.valid = True
    with pytest.raises(ValueError, match='already requested'):
        load(4, 'train')
    assert archive.reads == 4
    _counts(meter, 0, 0)


def test_missing_archive_setting(archive: _Archive, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('PRESENT_R3_KEY_BATCH')
    meter = _meter()
    with pytest.raises(ValueError, match='key batch unavailable'):
        data.production(meter)
    assert archive.reads == 0
    _counts(meter, 0, 0)


@pytest.mark.parametrize(('depth', 'split'), [
    (3, 'train'), (4, 'dev'), (5.0, 'test'), (5, b'test'),
])
def test_invalid_request_does_not_access_the_archive(
    archive: _Archive, depth: int, split: str,
) -> None:
    meter = _meter()
    load = data.production(meter)
    with pytest.raises(ValueError, match='invalid label panel'):
        load(depth, split)
    assert archive.reads == 1
    _counts(meter, 0, 0)


def test_budget_denial_precedes_dispatch_and_does_not_allow_retry(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter(cap=2)
    calls = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        calls.append(len(points))
        return np.zeros((len(points), 1), dtype=np.uint64)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    load = data.production(meter)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        load(4, 'train')
    with pytest.raises(ValueError, match='already requested'):
        load(4, 'train')
    assert calls == [2] and archive.reads == 2
    _counts(meter, 2, 2)


@pytest.mark.parametrize('fault', [
    'shape', 'dtype', 'strided', 'alias', 'other-split', 'raise',
    pytest.param('chunk-strides', marks=pytest.mark.filterwarnings(
        'ignore:Setting the strides on a NumPy array has been deprecated:DeprecationWarning',
    )),
])
def test_bad_oracle_response_keeps_the_attempt_and_hides_details(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    meter = _meter()
    calls: list[Words] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        calls.append(points)
        if len(calls) == 1:
            return np.zeros((len(points), 1), dtype=np.uint64)
        if fault == 'raise':
            raise RuntimeError('artificial private detail')
        if fault == 'other-split':
            return other_split.reshape(-1, 1)
        if fault == 'chunk-strides':
            points.strides = (0,)
            return points.copy().reshape(-1, 1)
        return cast(Words, {
            'shape': np.zeros((len(points), 2), dtype=np.uint64),
            'dtype': np.zeros((len(points), 1), dtype=np.int64),
            'strided': np.zeros((len(points), 2), dtype=np.uint64)[:, :1],
            'alias': points.reshape(-1, 1),
        }[fault])

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    load = data.production(meter)
    if fault == 'other-split':
        # Inject an internal view to exercise the alias check independently of the chunk backing.
        parts = cast(dict[str, Words], getclosurevars(load).nonlocals['parts'])
        other_split = parts['test']
    with pytest.raises(ValueError, match='^invalid label block response$') as failure:
        load(4, 'train')
    assert failure.value.__context__ is None
    with pytest.raises(ValueError, match='already requested'):
        load(4, 'train')
    assert [len(points) for points in calls] == [2, 2] and archive.reads == 2
    if fault == 'chunk-strides':
        assert calls[-1].strides == (0,)
    _counts(meter, 4, 2)
