"""Routed64 data tests with artificial archives, XOF streams and cipher providers."""
from __future__ import annotations

import importlib
import json
import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45
from cipher_lab_plugins.direct_block.routed64_frontier import config

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

if TYPE_CHECKING:
    from cipher_lab_plugins.direct_block.routed64_frontier import data

_NAMESPACE = 'cipher_lab_plugins.direct_block.routed64_frontier'
_CIPHERS = ('simon', 'skinny', 'speck')
_SLOT, _OTHER = 'simon-r3-k01', 'simon-r3-k02'
_TRAIN = (0x0123456789ABCDEF, 1 << 63, 7, 19, 0)
_TEST = (0xFEDCBA9876543210, 91, 2**64 - 1)
_KEYS = (bytes(range(16)), bytes(range(16, 32)), bytes(range(32, 40)), bytes(range(40, 48)),
         bytes(range(48, 64)), bytes(range(64, 80)))
# Literal low-word-first parameters serve as an independent check of the wire order.
_KEY_WORDS = ((0x0C0D0E0F, 0x08090A0B, 0x04050607, 0x00010203),
              (0x1C1D1E1F, 0x18191A1B, 0x14151617, 0x10111213),
              (0x24252627, 0x20212223), (0x2C2D2E2F, 0x28292A2B),
              (0x3C3D3E3F, 0x38393A3B, 0x34353637, 0x30313233),
              (0x4C4D4E4F, 0x48494A4B, 0x44454647, 0x40414243))
_KATS = {
    'simon': (0x656B696C20646E75, (0x03020100, 0x0B0A0908, 0x13121110, 0x1B1A1918),
              44, 0x44C8FC20B9DFA07A),
    'skinny': (0x06034F957724D19D, (0xFC681238, 0xF5269826), 32, 0xBB39DFB2429B8AC7),
    'speck': (0x3B7265747475432D, (0x03020100, 0x0B0A0908, 0x13121110, 0x1B1A1918),
              27, 0x8C6FA548454E028B),
}
_Oracle = Callable[[tuple[int, ...], tuple[int, ...], int], object]
_Call = tuple[str, tuple[int, ...], tuple[int, ...], int]


def _meter(cap: int = 56, wall: Callable[[], float] = lambda: 0.) -> Meter:
    clocks = Clocks(wall=wall, cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0)
    return Meter(policy, clocks, lambda: 0)


def _counts(meter: Meter, attempted: int, completed: int) -> None:
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == attempted
    assert counts['completed_real_blocks'] == completed
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == 0


def _packed(words: tuple[int, ...], order: str = '<') -> bytes:
    return pack(f'{order}{len(words)}Q', *words)


def _bits(words: tuple[int, ...]) -> list[list[int]]:
    return [[int(bit) for bit in f'{word:064b}'] for word in words]


@pytest.fixture
def subject(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(config, 'TRAIN_ROWS', len(_TRAIN))
    monkeypatch.setattr(config, 'TEST_ROWS', len(_TEST))
    monkeypatch.setattr(config, 'TRAIN_PLAINTEXT_SHA256', sha256(_packed(_TRAIN)).hexdigest())
    monkeypatch.setattr(config, 'TEST_PLAINTEXT_SHA256', sha256(_packed(_TEST)).hexdigest())
    return importlib.import_module(f'{_NAMESPACE}.data')


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    tmp_path.chmod(0o700)
    path = tmp_path / 'keys.bin'
    path.write_bytes(b''.join(_KEYS))
    path.chmod(0o600)
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE', str(path))
    digest = sha256(b''.join(_KEYS)).hexdigest()
    monkeypatch.setattr(config, 'KEY_ARCHIVE_SHA256', digest)
    monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', digest)
    return path


class _Fakes:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.draws: list[int] = []
        self.frames: list[bytes] = []
        self.calls: list[_Call] = []
        self.streams: dict[str, tuple[int, ...]] = {
            'train': (_TRAIN[0], _TRAIN[0], *_TRAIN[1:]),
            'test': (_TRAIN[-1], _TEST[0], _TRAIN[0], _TEST[0], *_TEST[1:]),
        }
        monkeypatch.setattr(secrets, 'token_bytes', self.draw)
        monkeypatch.setattr(r45, 'shake_256', self.xof)

    def draw(self, size: int) -> bytes:
        self.draws.append(size)
        raise AssertionError('data must not draw keys')

    def xof(self, frame: bytes) -> SimpleNamespace:
        self.frames.append(frame)
        for split, words in self.streams.items():
            expected = f'cipher-lab/routed64-frontier/{split}/v1'.encode('ascii')
            if frame == expected + b'\x00' + pack('<Q', 20261204):
                return SimpleNamespace(digest=lambda size: _packed(words).ljust(size, b'\0'))
        raise AssertionError('unexpected XOF frame')

    def replace(self, cipher: str, oracle: _Oracle) -> None:
        module = importlib.import_module(f'cipher_lab.ciphers.{cipher}')
        self.monkeypatch.setattr(module, 'encrypt_many', oracle)

    def bind(self, cipher: str, result: _Oracle) -> None:
        def record(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> object:
            self.calls.append((cipher, points, key, rounds))
            return result(points, key, rounds)

        self.replace('speck64' if cipher == 'speck' else cipher, record)


@pytest.fixture
def fakes(subject: ModuleType, monkeypatch: pytest.MonkeyPatch, archive: Path) -> _Fakes:
    monkeypatch.setattr(subject, '_LABEL_CHUNK_ROWS', 2)
    return _Fakes(monkeypatch)


def _production(subject: ModuleType, meter: Meter) -> data.Panels:
    return cast('data.Panels', subject.production(meter))


@pytest.mark.parametrize('extra_round', [False, True], ids=['r3', 'synthetic-cross-round'])
def test_shared_splits_fixed_keys_and_immutable_msb0_panels(
    subject: ModuleType, fakes: _Fakes, archive: Path, capsys: pytest.CaptureFixture[str],
    extra_round: bool,
) -> None:
    cells = config.CELLS
    if extra_round:
        cells = {**cells, 'simon-r2-k01': ('simon', 2, 1)}
        fakes.monkeypatch.setattr(config, 'CELLS', cells)
    meter = _meter()

    def labels(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
        assert type(points) is tuple and type(key) is tuple
        assert all(type(point) is int for point in points)
        done = sum(len(chunk) for _, chunk, _, _ in fakes.calls[:-1])
        _counts(meter, done + len(points), done)
        return tuple(point ^ ((key[0] << 32) | rounds) for point in points)

    for cipher in _CIPHERS:
        fakes.bind(cipher, labels)
    panels = _production(subject, meter)
    archive.unlink()  # All slots use the verified keys already bound to this owner.
    assert fakes.frames == [f'cipher-lab/routed64-frontier/{split}/v1'.encode('ascii')
                            + b'\x00' + pack('<Q', 20261204) for split in ('train', 'test')]
    assert fakes.draws == []
    assert fakes.calls == []
    _counts(meter, 0, 0)
    with pytest.raises(ValueError, match='requires completed TRAIN'):
        panels.panel(_SLOT, 'test')

    expected_calls: list[_Call] = []
    for split, points in (('train', _TRAIN), ('test', _TEST)):
        for slot, (cipher, rounds, index) in cells.items():
            key = _KEY_WORDS[2 * _CIPHERS.index(cipher) + index - 1]
            expected_calls.extend((cipher, points[i:i + 2], key, rounds)
                                  for i in range(0, len(points), 2))
            panel = panels.panel(slot, split)
            assert isinstance(panel, r45.Panel) and len(panel) == len(points)
            assert fakes.calls == expected_calls
            ciphertexts = tuple(point ^ ((key[0] << 32) | rounds) for point in points)
            x, y = panel.batch(np.arange(len(points), dtype=np.intp))
            want_labels = _bits(ciphertexts)
            np.testing.assert_array_equal(x, _bits(points))
            np.testing.assert_array_equal(y, want_labels)
            assert x.dtype == np.float32 and y.dtype == np.uint8
            with pytest.raises(ValueError):
                panel.labels.setflags(write=True)
            label_bytes = np.asarray(want_labels, dtype=np.uint8).tobytes()
            assert panel.label_sha256 == sha256(label_bytes).hexdigest()
            assert panel.panel_sha256 == panel.digest() == sha256(
                _packed(points, '>') + label_bytes,
            ).hexdigest()
            assert panel.plaintext_sha256 == sha256(_packed(points)).hexdigest()
            with pytest.raises(ValueError, match='already requested'):
                panels.panel(slot, split)
    assert fakes.draws == []
    labeled = len(cells) * (len(_TRAIN) + len(_TEST))
    _counts(meter, labeled, labeled)
    assert json.loads(json.dumps(panels.audit)) == {
        'train_rows': len(_TRAIN), 'test_rows': len(_TEST),
        'train_plaintext_sha256': sha256(_packed(_TRAIN)).hexdigest(),
        'test_plaintext_sha256': sha256(_packed(_TEST)).hexdigest(),
        'key_archive_sha256': sha256(b''.join(_KEYS)).hexdigest(),
        'key_sha256': {cipher: {f'k{index:02d}': sha256(_KEYS[2 * i + index - 1]).hexdigest()
                                for index in (1, 2)} for i, cipher in enumerate(_CIPHERS)},
    }
    assert capsys.readouterr() == ('', '')


def test_train_is_required_for_the_requested_slot_and_panel_calls_are_serial(
    subject: ModuleType, fakes: _Fakes,
) -> None:
    meter = _meter()

    def labels(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
        with pytest.raises(ValueError, match='not reentrant'):
            panels.panel(_OTHER, 'train')
        return points

    fakes.bind('simon', labels)
    panels = _production(subject, meter)
    panels.panel(_SLOT, 'train')
    with pytest.raises(ValueError, match='requires completed TRAIN'):
        panels.panel(_OTHER, 'test')
    # This slot's TEST is eligible even with other TRAIN slots unopened.
    panels.panel(_SLOT, 'test')
    for slot, split in (('unknown', 'train'), (_SLOT, 'TRAIN'), (_SLOT, 'dev')):
        with pytest.raises(ValueError, match='invalid label panel'):
            panels.panel(slot, split)
    _counts(meter, 8, 8)


def test_label_calls_respect_the_provider_chunk_cap(
    subject: ModuleType, monkeypatch: pytest.MonkeyPatch, archive: Path,
) -> None:
    fakes = _Fakes(monkeypatch)
    monkeypatch.setattr(config, 'TRAIN_ROWS', 65_537)
    # Keep both cross-split rejections in the default fake TEST stream.
    fakes.streams['train'] = (*range(100, 100 + 65_535), _TRAIN[0], _TRAIN[-1])
    monkeypatch.setattr(config, 'TRAIN_PLAINTEXT_SHA256',
                        sha256(_packed(fakes.streams['train'])).hexdigest())
    meter = _meter(cap=65_537)
    fakes.bind('simon', lambda points, key, rounds: points)
    panel = _production(subject, meter).panel(_SLOT, 'train')
    assert len(panel) == 65_537
    assert [len(points) for _, points, _, _ in fakes.calls] == [65_536, 1]
    assert fakes.calls[0][1] == fakes.streams['train'][:-1]
    assert fakes.calls[1][1] == fakes.streams['train'][-1:]
    _counts(meter, 65_537, 65_537)


def test_reserve_denial_after_first_chunk_consumes_train(
    subject: ModuleType, fakes: _Fakes,
) -> None:
    meter = _meter(cap=2)
    fakes.bind('simon', lambda points, key, rounds: points)
    panels = _production(subject, meter)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        panels.panel(_SLOT, 'train')
    with pytest.raises(ValueError, match='already requested'):
        panels.panel(_SLOT, 'train')
    with pytest.raises(ValueError, match='requires completed TRAIN'):
        panels.panel(_SLOT, 'test')
    assert len(fakes.calls) == 1
    assert fakes.draws == []
    _counts(meter, 2, 2)


@pytest.mark.parametrize('bad', [[], (0,), (0, 1, 2), (1, True), (-1, 2), (0, 2**64),
                                 (0, np.uint64(1))])
def test_invalid_oracle_response_consumes_test(
    subject: ModuleType, fakes: _Fakes, bad: object,
) -> None:
    meter = _meter()
    fakes.bind('simon', lambda points, key, rounds: points if len(fakes.calls) <= 3 else bad)
    panels = _production(subject, meter)
    panels.panel(_SLOT, 'train')
    with pytest.raises(ValueError, match='invalid label block response'):
        panels.panel(_SLOT, 'test')
    with pytest.raises(ValueError, match='already requested'):
        panels.panel(_SLOT, 'test')
    assert len(fakes.calls) == 4
    _counts(meter, 7, 5)


def test_oracle_error_is_sanitized_and_fails_train(subject: ModuleType, fakes: _Fakes) -> None:
    meter = _meter()
    leak_calls: list[tuple[tuple[int, ...], tuple[int, ...], int]] = []

    def leak(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> object:
        leak_calls.append((points, key, rounds))
        raise RuntimeError(f'private arguments {points!r} {key!r}')

    fakes.bind('simon', leak)
    panels = _production(subject, meter)
    with pytest.raises(ValueError, match='^label oracle failed$') as error:
        panels.panel(_SLOT, 'train')
    assert error.value.__context__ is None and error.value.__cause__ is None
    expected_calls = [(_TRAIN[:2], _KEY_WORDS[0], 3)]
    assert leak_calls == expected_calls
    with pytest.raises(ValueError, match='already requested'):
        panels.panel(_SLOT, 'train')
    with pytest.raises(ValueError, match='requires completed TRAIN'):
        panels.panel(_SLOT, 'test')
    assert leak_calls == expected_calls
    _counts(meter, 2, 0)


def test_check_failure_after_last_chunk_keeps_train_ineligible(
    subject: ModuleType, fakes: _Fakes,
) -> None:
    wall = 0.
    meter = _meter(wall=lambda: wall)

    def labels(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
        nonlocal wall
        if len(fakes.calls) == 3:
            wall = 1.
        return points

    fakes.bind('simon', labels)
    panels = _production(subject, meter)
    with pytest.raises(Stopped, match='WALL_LIMIT'):
        panels.panel(_SLOT, 'train')
    with pytest.raises(ValueError, match='already requested'):
        panels.panel(_SLOT, 'train')
    with pytest.raises(ValueError, match='requires completed TRAIN'):
        panels.panel(_SLOT, 'test')
    _counts(meter, 5, 5)


@pytest.mark.parametrize('fault', [
    'path_env', 'sha_env', 'missing', 'sha', 'repinned', 'short', 'duplicate',
])
def test_archive_admission_precedes_sampling_or_oracles(
    subject: ModuleType, fakes: _Fakes, archive: Path, fault: str,
) -> None:
    if fault == 'path_env':
        fakes.monkeypatch.delenv('ROUTED64_KEY_ARCHIVE')
    elif fault == 'sha_env':
        fakes.monkeypatch.delenv('ROUTED64_KEY_ARCHIVE_SHA256')
    elif fault == 'missing':
        archive.unlink()
    elif fault in ('sha', 'repinned'):
        raw = b''.join(reversed(_KEYS[:2])) + b''.join(_KEYS[2:])
        archive.write_bytes(raw)
        if fault == 'repinned':
            fakes.monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', sha256(raw).hexdigest())
    else:
        raw = b'bad' if fault == 'short' else b''.join((_KEYS[0], _KEYS[0], *_KEYS[2:]))
        archive.write_bytes(raw)
        digest = sha256(raw).hexdigest()
        fakes.monkeypatch.setattr(config, 'KEY_ARCHIVE_SHA256', digest)
        fakes.monkeypatch.setenv('ROUTED64_KEY_ARCHIVE_SHA256', digest)

    def forbidden(*args: object) -> None:
        pytest.fail('archive admission must precede sampling and oracle loading')

    if fault in ('sha_env', 'repinned'):
        fakes.monkeypatch.setattr(subject.key_archive, 'read', forbidden)
    fakes.monkeypatch.setattr(subject, '_oracles', forbidden)
    meter = _meter()
    with pytest.raises(ValueError, match='^invalid key archive$') as error:
        subject.production(meter)
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert not fakes.frames and not fakes.draws and not fakes.calls
    _counts(meter, 0, 0)


@pytest.mark.parametrize('split', ['train', 'test'])
def test_plaintext_mismatch_precedes_oracle_loading_and_labels(
    subject: ModuleType, fakes: _Fakes, split: str, capsys: pytest.CaptureFixture[str],
) -> None:
    fakes.streams[split] = tuple(reversed(fakes.streams[split]))

    def forbidden(*args: object) -> None:
        pytest.fail('panel admission must precede oracle loading and labels')

    fakes.monkeypatch.setattr(subject, '_oracles', forbidden)
    fakes.monkeypatch.setattr(subject, '_label', forbidden)
    meter = _meter()
    with pytest.raises(ValueError, match=f'^{split.upper()} plaintext SHA-256 mismatch$'):
        subject.production(meter)
    assert len(fakes.frames) == (1 if split == 'train' else 2)
    assert not fakes.draws and not fakes.calls
    assert capsys.readouterr() == ('', '')
    _counts(meter, 0, 0)


def test_xof_rejection_exhaustion_precedes_labels(subject: ModuleType, fakes: _Fakes) -> None:
    fakes.streams['test'] = (_TRAIN[-1],) * 1040
    meter = _meter()
    with pytest.raises(ValueError, match='plaintext draw ceiling'):
        subject.production(meter)
    assert fakes.draws == [] and fakes.calls == []
    _counts(meter, 0, 0)


@pytest.mark.parametrize(('fault', 'cap', 'attempted', 'completed'), [
    (None, 3, 3, 3), ('skinny', 3, 2, 1), (None, 1, 1, 1),
])
def test_public_kat_vectors_and_metering(
    subject: ModuleType, fakes: _Fakes, fault: str | None, cap: int,
    attempted: int, completed: int,
) -> None:
    meter = _meter(cap)

    def provider(cipher: str) -> _Oracle:
        def encrypt(points: tuple[int, ...], key: tuple[int, ...], rounds: int) -> tuple[int, ...]:
            vector = _KATS[cipher]
            assert (points, key, rounds) == ((vector[0],), vector[1], vector[2])
            _counts(meter, len(fakes.calls), len(fakes.calls) - 1)
            return (vector[3] ^ int(cipher == fault),)

        return encrypt

    for cipher in _CIPHERS:
        fakes.bind(cipher, provider(cipher))
    if fault:
        with pytest.raises(ValueError, match='KAT_FAILED'):
            subject.gate(meter)
    elif cap < 3:
        with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
            subject.gate(meter)
    else:
        subject.gate(meter)
    assert [cipher for cipher, *_ in fakes.calls] == list(_CIPHERS[:attempted])
    assert fakes.draws == [] and fakes.frames == []
    _counts(meter, attempted, completed)
