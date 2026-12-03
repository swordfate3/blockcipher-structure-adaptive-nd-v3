"""Verify per-key data admission and accounting with artificial inputs only."""
from __future__ import annotations

import secrets
from collections.abc import Iterator
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import sha256
from struct import pack
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Words
from cipher_lab_plugins.direct_block.present_r3_key_control import data as historical
from cipher_lab_plugins.direct_block.present_r3_multikey import data as multikey
from cipher_lab_plugins.direct_block.present_r3_per_key import config, data
from cipher_lab_plugins.direct_block.present_r45_transfer import data as r45

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_SLOTS = ('r3-k01', 'r3-k02')
_TRAIN = (0x8000000000000000, 17, 256, 2, 9)
_TEST = (0xFEDCBA9876543210, 3, 1)
_KEYS = tuple(pack('>HII', i + 64, i + 32, i) for i in (1, 2))
_TOTAL = 2 * (len(_TRAIN) + len(_TEST))


def _meter(cap: int = _TOTAL) -> Meter:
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
        assert frame == f'cipher-lab/present80/r3-per-key/{split}/v1'.encode() + b'\x00' + pack(
            '<Q', 20261203,
        )
        self.frames.append(frame)
        # Reject repeats within each split and TRAIN words in the TEST stream.
        draws = (_TRAIN[0], *_TRAIN) if split == 'train' else (
            _TRAIN[-1], _TEST[0], _TEST[0], _TRAIN[0], *_TEST[1:],
        )
        return SimpleNamespace(digest=lambda size: _packed(draws).ljust(size, b'\x00'))


@pytest.fixture
def inputs(monkeypatch: pytest.MonkeyPatch) -> _Inputs:
    fixture = _Inputs()
    monkeypatch.setattr(config, 'TRAIN_ROWS', len(_TRAIN))
    monkeypatch.setattr(config, 'TEST_ROWS', len(_TEST))
    monkeypatch.setattr(multikey, '_LABEL_CHUNK_ROWS', 2)
    monkeypatch.setattr(r45, 'shake_256', fixture.stream)
    monkeypatch.setattr(secrets, 'token_bytes', fixture.draw)

    def forbidden(*args: object) -> Words:
        pytest.fail('this fixture requires artificial inputs and labels')

    monkeypatch.setattr(historical, '_plaintext', forbidden)
    monkeypatch.setattr(r45, 'read_batch', forbidden)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    return fixture


def test_fixed_recipe() -> None:
    assert config.SLOTS == _SLOTS
    assert (config.TRAIN_ROWS, config.TEST_ROWS) == (524_288, 65_536)
    assert (config.WIDTH, config.ROUNDS) == (64, 3)


def test_shared_splits_bound_to_each_key_once(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter()
    ledger = Mock()
    ledger.attach_mock(Mock(wraps=meter.reserve), 'reserve')
    ledger.attach_mock(Mock(wraps=meter.complete), 'complete')
    monkeypatch.setattr(meter, 'reserve', ledger.reserve)
    monkeypatch.setattr(meter, 'complete', ledger.complete)
    calls: list[tuple[int, tuple[int, ...]]] = []

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        index = key[0]
        assert index in (1, 2) and key == (index, index + 32, index + 64)
        assert rounds == (3,) and points.dtype == np.uint64 and points.flags.c_contiguous
        words = tuple(map(int, points))
        assert points.base == _packed(words, '=') and not points.flags.writeable
        completed = sum(len(chunk) for _, chunk in calls)
        _counts(meter, completed + len(words), completed)
        calls.append((index, words))
        return np.array(_word_labels(words, index), dtype=np.uint64).reshape(-1, 1)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    panels = data.production(meter)
    assert len(inputs.frames) == 2 and inputs.draw_sizes == [10, 10]
    identities: dict[str, dict[str, dict[str, str]]] = {slot: {} for slot in _SLOTS}
    ordered_keys = b''.join(slot.encode() + b'\x00' + raw
                            for slot, raw in zip(_SLOTS, _KEYS, strict=True))
    expected_audit = {
        'key_batch_sha256': sha256(
            b'cipher-lab/present80/r3-per-key/key-batch/v1\x00' + ordered_keys,
        ).hexdigest(),
        'train_plaintext_sha256': sha256(_packed(_TRAIN)).hexdigest(),
        'test_plaintext_sha256': sha256(_packed(_TEST)).hexdigest(),
        'panels': identities,
    }
    assert panels.audit == expected_audit
    for slot in _SLOTS:
        with pytest.raises(ValueError, match='TRAIN'):
            panels.panel(slot, 'test')
    for slot, split in (('unknown', 'train'), (_SLOTS[0], 'dev')):
        with pytest.raises(ValueError, match='invalid label panel'):
            panels.panel(slot, split)
    assert calls == []
    _counts(meter, 0, 0)

    completed = 0
    # Reverse slot order to verify binding is independent of request order.
    for index in (2, 1):
        slot = _SLOTS[index - 1]
        for split, words in (('train', _TRAIN), ('test', _TEST)):
            start = len(calls)
            panel = panels.panel(slot, split)
            assert isinstance(panel, r45.Panel) and len(panel) == len(words)
            order = np.arange(len(words) - 1, -1, -1, dtype=np.intp)
            x, y = panel.batch(order)
            np.testing.assert_array_equal(x, np.asarray(_bits(words))[order])
            labels = np.asarray(_bits(_word_labels(words, index)), dtype=np.uint8)
            np.testing.assert_array_equal(y, labels[order])
            assert x.dtype == np.float32 and y.dtype == np.uint8
            assert not panel.labels.flags.writeable
            assert calls[start:] == [(index, words[i:i + 2]) for i in range(0, len(words), 2)]
            identities[slot][split] = {
                'label_sha256': sha256(labels.tobytes()).hexdigest(),
                'panel_sha256': sha256(_packed(words, '>') + labels.tobytes()).hexdigest(),
            }
            assert panels.audit == expected_audit
            completed += len(words)
            _counts(meter, completed, completed)
            with pytest.raises(ValueError, match='already requested'):
                panels.panel(slot, split)
            _counts(meter, completed, completed)
        if index == 2:
            with pytest.raises(ValueError, match='TRAIN'):
                panels.panel(_SLOTS[0], 'test')
    assert sum(len(chunk) for _, chunk in calls) == _TOTAL
    assert ledger.mock_calls == [event('real_blocks', len(chunk)) for _, chunk in calls
                                 for event in (call.reserve, call.complete)]
    assert len(inputs.frames) == 2 and inputs.draw_sizes == [10, 10]


@pytest.mark.parametrize(('second', 'error_type', 'message'), [
    (_KEYS[0], ValueError, 'synthetic key collision'),
    (b'artifact', ValueError, 'invalid synthetic key draw'),
    (OSError('private entropy details'), Stopped, 'RANDOM_UNAVAILABLE'),
])
def test_unusable_key_draw_is_not_retried(
    inputs: _Inputs, second: object, error_type: type[Exception], message: str,
) -> None:
    inputs.keys = iter((_KEYS[0], second))
    meter = _meter()
    with pytest.raises(error_type, match=f'^{message}$') as error:
        data.production(meter)
    assert error.value.__context__ is None and inputs.draw_sizes == [10, 10]
    _counts(meter, 0, 0)


@pytest.mark.parametrize('split', ['train', 'test'])
@pytest.mark.parametrize('fault', ['budget', 'raise', 'alias'])
def test_partial_panel_failure_is_charged_once(
    inputs: _Inputs, monkeypatch: pytest.MonkeyPatch, split: str, fault: str,
) -> None:
    slot = _SLOTS[0]
    previous_rows = len(_TRAIN) if split == 'test' else 0
    meter = _meter(cap=previous_rows + 2 if fault == 'budget' else _TOTAL)
    calls: list[tuple[int, ...]] = []
    words = _TRAIN if split == 'train' else _TEST

    def oracle(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        chunk = tuple(map(int, points))
        calls.append(chunk)
        if chunk == words[2:4]:
            if fault == 'raise':
                raise RuntimeError('private oracle details')
            if fault == 'alias':
                return points.reshape(-1, 1)
        return np.zeros((len(points), 1), dtype=np.uint64)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    panels = data.production(meter)
    if split == 'test':
        panels.panel(slot, 'train')
    calls.clear()
    before = deepcopy(panels.audit)
    if fault == 'budget':
        with pytest.raises(Stopped, match='^REAL_BLOCKS_LIMIT$'):
            panels.panel(slot, split)
        assert calls == [words[:2]]
        attempted = previous_rows + 2
    else:
        with pytest.raises(ValueError, match='^invalid label block response$') as error:
            panels.panel(slot, split)
        assert error.value.__context__ is None and calls == [words[:2], words[2:4]]
        attempted = previous_rows + len(words[:4])
    with pytest.raises(ValueError, match='already requested'):
        panels.panel(slot, split)
    if split == 'train':
        with pytest.raises(ValueError, match='TRAIN'):
            panels.panel(slot, 'test')
    _counts(meter, attempted, previous_rows + 2)
    assert panels.audit == before and inputs.draw_sizes == [10, 10]
