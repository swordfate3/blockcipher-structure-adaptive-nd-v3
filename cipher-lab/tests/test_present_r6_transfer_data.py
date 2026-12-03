"""R6 data preparation with artificial plaintext streams, archive and labels."""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Words
from cipher_lab_plugins.direct_block.present_r3_key_control import config as r3_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as r3_data
from cipher_lab_plugins.direct_block.present_r6_transfer import config, data
from cipher_lab_plugins.direct_block.present_r45_transfer import config as r45_config
from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45_data

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_ARCHIVE = bytes(range(20))
_K01: Key = (0x06070809, 0x02030405, 0x0001)
_TRAIN = (0x0123456789ABCDEF, 25, 11, 0x8000000000000000, 6)
_R3_TEST = (31, 0xFEDCBA9876543210, 17)
_R45_TEST = (91, 92, 93, 94)
_R6_TEST = (99, 0x8123456789ABCDEF, 42)
_R45_FRAME = b'cipher-lab/present80/r45-transfer/test/v1\x00' + pack('<Q', 20261203)
_R6_FRAME = b'cipher-lab/present80/r6-transfer/test/v1\x00' + pack('<Q', 20261203)


def _packed(words: tuple[int, ...], endian: str = '<') -> bytes:
    return pack(f'{endian}{len(words)}Q', *words)


def _pin(words: tuple[int, ...]) -> str:
    return sha256(_packed(words)).hexdigest()


def _bits(words: tuple[int, ...]) -> list[list[int]]:
    return [[int(bit) for bit in f'{word:064b}'] for word in words]


def _meter(cap: int = len(_TRAIN) + len(_R6_TEST)) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0)
    return Meter(policy, clocks, lambda: 0)


def _counts(meter: Meter, attempted: int, completed: int) -> None:
    snapshot = meter.snapshot()
    assert snapshot['attempted_real_blocks'] == attempted
    assert snapshot['completed_real_blocks'] == completed
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert snapshot[f'attempted_{kind}'] == snapshot[f'completed_{kind}'] == 0


class _Inputs:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.reads = 0
        self.valid = True
        self.frames: list[bytes] = []

    def read(self, path: Path, pin: str, count: int) -> bytes:
        assert (path, pin, count) == (self.path, sha256(_ARCHIVE).hexdigest(), 2)
        self.reads += 1
        if not self.valid:
            raise ValueError('invalid key batch')
        return _ARCHIVE

    def stream(self, frame: bytes) -> SimpleNamespace:
        self.frames.append(frame)
        draws: tuple[int, ...]
        if frame == _R45_FRAME:
            draws = (_TRAIN[-1], 91, _R3_TEST[-1], 92, 91, 93, 94)
        else:
            assert frame == _R6_FRAME
            draws = (_TRAIN[0], _R3_TEST[-1], _R45_TEST[0], 99, 99, _R45_TEST[-1],
                     0x8123456789ABCDEF, _TRAIN[-1], _R3_TEST[0], 42)
        return SimpleNamespace(digest=lambda size: _packed(draws).ljust(size, b'\x00'))


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Inputs:
    fixture = _Inputs(tmp_path / 'in-memory-archive')
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(fixture.path))
    monkeypatch.setattr(r45_data, 'read_batch', fixture.read)
    monkeypatch.setattr(r3_config, 'KEY_COUNT', 2)
    monkeypatch.setattr(r3_config, 'KEY_BATCH_SHA256', sha256(_ARCHIVE).hexdigest())
    monkeypatch.setattr(r3_config, 'TRAIN_ROWS', len(_TRAIN))
    monkeypatch.setattr(r3_config, 'TEST_ROWS', len(_R3_TEST))
    monkeypatch.setattr(r3_config, 'PANEL_SHA256', _pin(_TRAIN + _R3_TEST))
    monkeypatch.setattr(r3_config, 'TRAIN_PANEL_SHA256', _pin(_TRAIN))
    monkeypatch.setattr(r3_config, 'TEST_PANEL_SHA256', _pin(_R3_TEST))
    monkeypatch.setattr(r3_data, 'shake_256', lambda _: SimpleNamespace(
        digest=lambda size: _packed(_TRAIN + _R3_TEST)[:size],
    ))
    monkeypatch.setattr(r45_config, 'TEST_ROWS', len(_R45_TEST))
    monkeypatch.setattr(r45_data, 'shake_256', fixture.stream)
    monkeypatch.setattr(r45_data, '_LABEL_CHUNK_ROWS', 2)
    monkeypatch.setattr(config, 'TRAIN_ROWS', len(_TRAIN))
    monkeypatch.setattr(config, 'TEST_ROWS', len(_R6_TEST))
    monkeypatch.setattr(config, 'PREVIOUS_TEST_SHA256', _pin(_R45_TEST))

    def forbidden(*args: object) -> Words:
        pytest.fail('oracle called without an artificial label double')

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    return fixture


def test_frozen_data_recipe() -> None:
    assert config.ROUNDS == (6,)
    assert (config.TRAIN_ROWS, config.TEST_ROWS) == (524_288, 131_072)
    assert (config.TEST_DOMAIN, config.TEST_SEED) == ('cipher-lab/present80/r6-transfer/test/v1',
                                                    20261203)
    assert config.PREVIOUS_TEST_SHA256 == (
        '4ff3765c48e1335370560b88977960ecfd37f187981db742ea650de5a51a8a9a'
    )


def test_r6_deferred_panels_use_k01_and_exclude_all_historical_plaintext(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter()
    calls: list[tuple[int, ...]] = []
    results: list[Words] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        assert key == _K01 and rounds == (6,)
        done = sum(map(len, calls))
        _counts(meter, done + len(points), done)
        assert points.dtype == np.uint64 and points.flags.c_contiguous
        assert points.base == _packed(tuple(map(int, points)), '=')
        with pytest.raises(ValueError):
            points.setflags(write=True)
        calls.append(tuple(map(int, points)))
        result = (points ^ np.uint64(1 << 63)).reshape(-1, 1)
        results.append(result)
        return result

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    load = data.production(meter)
    assert calls == [] and inputs.reads == 1
    assert inputs.frames == [_R45_FRAME, _R6_FRAME]
    _counts(meter, 0, 0)
    for depth, split in ((4, 'train'), (5, 'test'), (6, 'dev'), (6.0, 'train'), (6, b'test')):
        with pytest.raises(ValueError, match='invalid label panel'):
            load(depth, split)  # type: ignore[arg-type]
    assert inputs.reads == 1 and calls == []

    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(inputs.path.with_name('different-archive')))
    train = load(6, 'train')
    assert calls == [_TRAIN[:2], _TRAIN[2:4], _TRAIN[4:]]
    _counts(meter, len(_TRAIN), len(_TRAIN))
    test = load(6, 'test')
    assert calls[3:] == [_R6_TEST[:2], _R6_TEST[2:]]
    for result in results:
        result.fill(0)
    for panel, words, split in ((train, _TRAIN, 'train'), (test, _R6_TEST, 'test')):
        assert type(panel) is r45_data.Panel and len(panel) == len(words)
        assert panel.plaintext_sha256 == _pin(words)
        x, y = panel.batch(np.arange(len(words), dtype=np.intp))
        np.testing.assert_array_equal(x, _bits(words))
        np.testing.assert_array_equal(y, _bits(tuple(word ^ (1 << 63) for word in words)))
        assert not panel.labels.flags.writeable
        with pytest.raises(IndexError):
            panel.batch(np.array([len(words)], dtype=np.intp))
        with pytest.raises(ValueError, match='already requested'):
            load(6, split)
    assert inputs.reads == 3 and len(calls) == 5
    _counts(meter, len(_TRAIN) + len(_R6_TEST), len(_TRAIN) + len(_R6_TEST))


def test_r45_pin_is_required_before_drawing_r6_test(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, 'PREVIOUS_TEST_SHA256', '0' * 64)
    meter = _meter()
    with pytest.raises(ValueError, match='invalid R45 TEST plaintext digest'):
        data.production(meter)
    assert inputs.frames == [_R45_FRAME]
    _counts(meter, 0, 0)


@pytest.mark.parametrize(('setting', 'rows'), [('TRAIN_ROWS', 0), ('TRAIN_ROWS', 6),
                                                ('TEST_ROWS', 0)])
def test_incomplete_or_empty_split_is_rejected(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch, setting: str, rows: int,
) -> None:
    monkeypatch.setattr(config, setting, rows)
    meter = _meter()
    with pytest.raises(ValueError, match='invalid plaintext .*split'):
        data.production(meter)
    _counts(meter, 0, 0)


def test_r6_draw_ceiling_is_a_failure_without_labels(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stream(frame: bytes) -> SimpleNamespace:
        if frame == _R45_FRAME:
            return inputs.stream(frame)
        assert frame == _R6_FRAME
        return SimpleNamespace(digest=lambda size: _packed((_R45_TEST[-1],)) * (size // 8))

    monkeypatch.setattr(r45_data, 'shake_256', stream)
    meter = _meter()
    with pytest.raises(ValueError, match='plaintext draw ceiling'):
        data.production(meter)
    _counts(meter, 0, 0)


def test_key_archive_failure_is_not_retried(inputs: _Inputs) -> None:
    meter = _meter()
    inputs.valid = False
    with pytest.raises(ValueError, match='invalid key batch'):
        data.production(meter)
    inputs.valid = True
    load = data.production(meter)
    inputs.valid = False
    with pytest.raises(ValueError, match='invalid key batch'):
        load(6, 'train')
    inputs.valid = True
    with pytest.raises(ValueError, match='already requested'):
        load(6, 'train')
    assert inputs.reads == 3
    _counts(meter, 0, 0)


@pytest.mark.parametrize('fault', ['budget', 'raised', 'alias'])
def test_failed_chunk_cannot_be_retried(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    meter = _meter(cap=2 if fault == 'budget' else 8)
    calls: list[int] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        calls.append(len(points))
        if len(calls) == 1:
            return np.zeros((len(points), 1), dtype=np.uint64)
        if fault == 'raised':
            raise RuntimeError('artificial private detail')
        return points.reshape(-1, 1)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    load = data.production(meter)
    if fault == 'budget':
        with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
            load(6, 'train')
        assert calls == [2]
        _counts(meter, 2, 2)
    else:
        with pytest.raises(ValueError, match='^invalid label block response$') as failure:
            load(6, 'train')
        assert failure.value.__context__ is None and calls == [2, 2]
        _counts(meter, 4, 2)
    with pytest.raises(ValueError, match='already requested'):
        load(6, 'train')
    assert inputs.reads == 2
