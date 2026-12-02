"""Exercise the nested panel with fixed artificial points and mocked labels."""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from typing import NoReturn

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Bytes, Encrypt, Words
from cipher_lab_plugins.direct_block.present_r3_group_diagnostic import config as prior_group
from cipher_lab_plugins.direct_block.present_r3_key_control import config as prior
from cipher_lab_plugins.direct_block.present_r3_scale_5m import panel

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_PREFIX = (0x8000000000000001, 2, 0x0102030405060703)
_TEST = (20, 0xF000000000000015)
_SUFFIX = (30, 31)
_TRAIN = _PREFIX + _SUFFIX
_STREAM = _PREFIX + _TEST + _SUFFIX
_ARCHIVE_PATH = Path('unused-artificial-archive.bin')
_SNAPSHOT = b'artificial archive snapshot handled only by mocks'


def _meter(cap: int = len(_STREAM)) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    return Meter(Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                        rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0),
                 clocks, lambda: 0)


def _blocks(meter: Meter) -> tuple[object, object]:
    counts = meter.snapshot()
    return counts['attempted_real_blocks'], counts['completed_real_blocks']


def _bits(words: tuple[int, ...]) -> bytes:
    return b''.join(bytes(int(bit) for bit in f'{word:064b}') for word in words)


def _label_bytes(words: tuple[int, ...]) -> bytes:
    return _bits(tuple(1 << (word % 64) for word in words))


def _pin_plaintext(monkeypatch: pytest.MonkeyPatch, stream: tuple[int, ...]) -> dict[str, object]:
    prefix, test, suffix = (stream[:len(_PREFIX)], stream[len(_PREFIX):-len(_SUFFIX)],
                            stream[-len(_SUFFIX):])
    raw, train_raw, test_raw, prefix_raw = (pack(f'<{len(words)}Q', *words) for words in
                                            (stream, prefix + suffix, test, prefix))
    stream_digest, train_digest, test_digest, prefix_digest = (
        sha256(value).hexdigest() for value in (raw, train_raw, test_raw, prefix_raw)
    )
    panel_digest = sha256(train_raw + test_raw).hexdigest()
    for name, checksum in (('_STREAM_SHA256', stream_digest), ('_PANEL_SHA256', panel_digest),
                           ('_TRAIN_SHA256', train_digest), ('_TEST_SHA256', test_digest),
                           ('_PREFIX_SHA256', prefix_digest)):
        monkeypatch.setattr(panel, name, checksum)

    def digest(length: int) -> bytes:
        assert length == len(raw)
        return raw

    def shake(seed: bytes) -> SimpleNamespace:
        assert seed == b'fake-scale-panel\0\x08\x07\x06\x05\x04\x03\x02\x01'
        return SimpleNamespace(digest=digest)

    monkeypatch.setattr(panel, 'shake_256', shake)
    return {'sha256': panel_digest, 'train_sha256': train_digest, 'test_sha256': test_digest,
            'train_rows': len(_TRAIN), 'test_rows': len(_TEST), 'encoding': 'little-endian uint64',
            'unique': True, 'prefix_rows': len(_PREFIX), 'prefix_sha256': prefix_digest}


def _cipher_forbidden(*args: object) -> NoReturn:
    pytest.fail('cipher was called by the mocked label path')


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str | tuple[int, ...]]:
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(_ARCHIVE_PATH))
    for name, value in {
        '_PANEL_DOMAIN': 'fake-scale-panel', '_PANEL_SEED': 0x0102030405060708,
        '_PREFIX_ROWS': len(_PREFIX), '_TEST_ROWS': len(_TEST), '_TRAIN_ROWS': len(_TRAIN),
        '_LABEL_CHUNK_ROWS': 2, '_KEY_BATCH_SHA256': 'a' * 64, '_KEY_COUNT': 64,
        '_PREFIX_LABEL_SHA256': sha256(_label_bytes(_PREFIX)).hexdigest(),
        '_TEST_LABEL_SHA256': sha256(_label_bytes(_TEST)).hexdigest(),
        '_TEST_PANEL_SHA256': sha256(pack('>2Q', *_TEST) + _label_bytes(_TEST)).hexdigest(),
    }.items():
        monkeypatch.setattr(panel, name, value)
    _pin_plaintext(monkeypatch, _STREAM)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', _cipher_forbidden)
    seen: list[str | tuple[int, ...]] = []

    def read(path: Path, pin: str, count: int) -> bytes:
        assert (path, pin, count) == (_ARCHIVE_PATH, 'a' * 64, 64)
        seen.append('archive')
        return _SNAPSHOT

    def label(raw: bytes, *, ordinal: int, points: Words, meter: Meter,
              encrypt: Encrypt) -> Bytes:
        assert raw is _SNAPSHOT and ordinal == 1 and encrypt is _cipher_forbidden
        assert points.dtype == np.uint64 and points.ndim == 1 and points.flags.c_contiguous
        assert not points.flags.writeable and 1 <= len(points) <= 2
        meter.reserve('real_blocks', len(points))
        words = tuple(points.tolist())
        seen.append(words)
        meter.complete('real_blocks', len(points))
        return np.frombuffer(_label_bytes(words), dtype=np.uint8).reshape(-1, 64)

    monkeypatch.setattr(panel, 'read_batch', read)
    monkeypatch.setattr(panel, 'labels', label)
    return seen


def test_frozen_panel_identities() -> None:
    assert (panel._TRAIN_ROWS, panel._PREFIX_ROWS, panel._TEST_ROWS) == (
        5_000_000, prior_group.TRAIN.rows, prior_group.TEST.rows,
    )
    assert (panel._PANEL_DOMAIN, panel._PANEL_SEED, panel._PANEL_ENCODING) == (
        prior.PANEL_DOMAIN, prior.PANEL_SEED, prior.PANEL_ENCODING,
    )
    assert (panel._KEY_BATCH_SHA256, panel._KEY_COUNT) == (prior.KEY_BATCH_SHA256, prior.KEY_COUNT)
    assert (panel._PREFIX_SHA256, panel._TEST_SHA256) == (
        prior.TRAIN_PANEL_SHA256, prior.TEST_PANEL_SHA256,
    )
    assert (panel._PREFIX_LABEL_SHA256, panel._TEST_LABEL_SHA256, panel._TEST_PANEL_SHA256) == (
        prior_group.TRAIN.label_sha256,
        prior_group.TEST.label_sha256,
        prior_group.TEST.panel_sha256,
    )
    assert 1 <= panel._LABEL_CHUNK_ROWS <= 65_536
    assert (
        panel._STREAM_SHA256 == 'a804c748828cc293dd84b31da99f791ca4cdb16d80684f53c7a0c7f1ad229cb3'
    )
    assert panel._TRAIN_SHA256 == '0484ab78aea71e4cdef720288b81cb72a8e3e56dfa08ad4dd4f9ad9131395ae0'
    assert panel._PANEL_SHA256 == 'e05fe6ca865ceeb009449412d9e6c689bb3c86c2ffef9464765430061e6f5143'


def test_production_preserves_split_identity_and_labels_on_demand(
    calls: list[str | tuple[int, ...]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _pin_plaintext(monkeypatch, _STREAM)
    meter = _meter()
    metadata, load, verify_key = panel.production(meter)
    assert metadata == expected and metadata['unique'] is True
    assert calls == ['archive'] and _blocks(meter) == (0, 0)
    assert verify_key('K01') is None
    assert calls == ['archive', 'archive'] and _blocks(meter) == (0, 0)

    train = load('K01', 'train')
    assert calls == ['archive', 'archive', 'archive', _TRAIN[:2], _TRAIN[2:4], _TRAIN[4:]]
    assert _blocks(meter) == (len(_TRAIN), len(_TRAIN))
    test = load('K01', 'test')
    assert calls[-2:] == ['archive', _TEST]
    assert _blocks(meter) == (len(_STREAM), len(_STREAM))
    for output, words in ((train, _TRAIN), (test, _TEST)):
        assert len(output) == len(words) and not output.labels.flags.writeable
        x, y = output.batch(np.arange(len(words), dtype=np.intp))
        assert x.astype(np.uint8).tobytes() == _bits(words)
        assert y.tobytes() == output.labels.tobytes() == _label_bytes(words)
        assert output.digest() == sha256(pack(f'>{len(words)}Q', *words) + y.tobytes()).hexdigest()
    assert test.digest() == panel._TEST_PANEL_SHA256
    for split in ('train', 'test'):
        with pytest.raises(ValueError, match='already requested'):
            load('K01', split)
    assert len(calls) == 8


@pytest.mark.parametrize('pin', ['_STREAM_SHA256', '_PANEL_SHA256', '_TRAIN_SHA256',
                                 '_TEST_SHA256', '_PREFIX_SHA256'])
def test_each_plaintext_pin_is_required(calls: list[str | tuple[int, ...]],
                                        monkeypatch: pytest.MonkeyPatch, pin: str) -> None:
    monkeypatch.setattr(panel, pin, '0' * 64)
    with pytest.raises(ValueError, match='plaintext panel digest'):
        panel.production(_meter())
    assert calls == ['archive']


@pytest.mark.parametrize('duplicate', [_PREFIX[0], _TEST[0], _SUFFIX[0]])
def test_duplicate_points_fail_even_with_matching_hashes(
    calls: list[str | tuple[int, ...]], monkeypatch: pytest.MonkeyPatch, duplicate: int,
) -> None:
    _pin_plaintext(monkeypatch, _STREAM[:-1] + (duplicate,))
    with pytest.raises(ValueError, match='distinct plaintext'):
        panel.production(_meter())
    assert calls == ['archive']


@pytest.mark.parametrize(('split', 'pin', 'message'), [
    ('train', '_PREFIX_LABEL_SHA256', 'TRAIN prefix label digest'),
    ('test', '_TEST_LABEL_SHA256', 'TEST label digest'),
    ('test', '_TEST_PANEL_SHA256', 'TEST panel digest'),
])
def test_each_label_pin_is_required(
    calls: list[str | tuple[int, ...]], monkeypatch: pytest.MonkeyPatch,
    split: str, pin: str, message: str,
) -> None:
    monkeypatch.setattr(panel, pin, '0' * 64)
    _, load, _ = panel.production(_meter())
    with pytest.raises(ValueError, match=message):
        load('K01', split)
    with pytest.raises(ValueError, match='already requested'):
        load('K01', split)
    expected_chunks = [_TRAIN[:2], _TRAIN[2:4]] if split == 'train' else [_TEST]
    assert calls == ['archive', 'archive', *expected_chunks]


def test_ids_and_splits_are_checked_before_load_or_verify(
    calls: list[str | tuple[int, ...]],
) -> None:
    _, load, verify_key = panel.production(_meter())
    for key in ('K02', 'k01', ''):
        with pytest.raises(ValueError, match='invalid key id'):
            verify_key(key)
        with pytest.raises(ValueError, match='invalid key id'):
            load(key, 'train')
    with pytest.raises(ValueError, match='invalid panel split'):
        load('K01', 'dev')
    assert calls == ['archive']


def test_archive_must_be_present_at_production(
    calls: list[str | tuple[int, ...]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv('PRESENT_R3_KEY_BATCH')
    with pytest.raises(ValueError, match='key batch unavailable'):
        panel.production(_meter())
    assert calls == []


def test_archive_is_revalidated_after_production(
    calls: list[str | tuple[int, ...]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter()
    _, load, verify_key = panel.production(meter)

    def invalid(*args: object) -> NoReturn:
        raise ValueError('invalid key batch')

    monkeypatch.setattr(panel, 'read_batch', invalid)
    with pytest.raises(ValueError, match='invalid key batch'):
        verify_key('K01')
    with pytest.raises(ValueError, match='invalid key batch'):
        load('K01', 'train')
    assert calls == ['archive'] and _blocks(meter) == (0, 0)


def test_label_budget_stops_before_next_chunk(calls: list[str | tuple[int, ...]]) -> None:
    meter = _meter(cap=2)
    _, load, _ = panel.production(meter)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        load('K01', 'train')
    assert calls == ['archive', 'archive', _TRAIN[:2]] and _blocks(meter) == (2, 2)
