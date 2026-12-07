"""Exercise paired data and window assembly with artificial providers only."""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier import data as frontier
from cipher_lab_plugins.direct_block.present_r3_key_control import config as history_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as history
from cipher_lab_plugins.direct_block.present_r3_predicted_window import config, data, windows
from cipher_lab_plugins.innovation1.prefix_bridge.config import DIFFERENCE
from numpy.typing import NDArray

from cipher_lab.ciphers import present, present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_FIXTURE_KEYS = bytes(range(32, 52))
_K01 = (0x26272829, 0x22232425, 0x2021)
_OLD_TRAIN = (4, 7)
_OLD_TEST = (5 ^ DIFFERENCE, 8)
_SIZES = {'train': 4, 'dev': 2, 'test': 2}


def _meter(*, blocks: int = 0, forwards: int = 0) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=forwards)
    return Meter(policy, clocks, lambda: 0)


def _bits(word: int, width: int) -> list[int]:
    return [int(bit) for bit in f'{word:0{width}b}']


def _fake_word(point: int) -> int:
    return ((point ^ 0x8101) & 0xffff) << 48 | 0xffffffffffff


@pytest.fixture
def inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / 'artificial-key-batch'
    path.write_bytes(_FIXTURE_KEYS)
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(path))
    monkeypatch.setattr(history_config, 'KEY_BATCH_SHA256', sha256(_FIXTURE_KEYS).hexdigest())
    monkeypatch.setattr(history_config, 'KEY_COUNT', 2)
    raw_train, raw_test = (pack('<2Q', *part) for part in (_OLD_TRAIN, _OLD_TEST))
    monkeypatch.setattr(history_config, 'TRAIN_ROWS', len(_OLD_TRAIN))
    monkeypatch.setattr(history_config, 'TEST_ROWS', len(_OLD_TEST))
    monkeypatch.setattr(history_config, 'PANEL_SHA256', sha256(raw_train + raw_test).hexdigest())
    monkeypatch.setattr(history_config, 'TRAIN_PANEL_SHA256', sha256(raw_train).hexdigest())
    monkeypatch.setattr(history_config, 'TEST_PANEL_SHA256', sha256(raw_test).hexdigest())
    monkeypatch.setattr(history, 'shake_256', lambda _: SimpleNamespace(
        digest=lambda size: (raw_train + raw_test)[:size],
    ))
    monkeypatch.setattr(config, 'SPLIT_ROWS', _SIZES)
    monkeypatch.setattr(config, 'SPLIT_SEED', 91)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 3)

    def forbidden(*args: object) -> frontier.Words:
        pytest.fail('bind an artificial prefix provider before requesting a panel')

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    return path


def test_disjoint_panels_are_deterministic_and_consumed_once(
    inputs: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter(blocks=32)
    calls: list[tuple[int, ...]] = []
    # The positive stream hits historic endpoints on both sides. The negative
    # stream hits history, a peer, a positive and the configured difference.
    streams = {
        ('train', 'positive'): (4, 5, 10, 11),
        ('train', 'negative'): (7, 15, 14, 14, 10, 18, 17, 17 ^ DIFFERENCE, 12, 13, 14, 15),
        ('train', 'shuffle'): (4, 2, 1, 3),
        ('dev', 'positive'): (10, 20),
        ('dev', 'negative'): (12, 24, 22, 23),
        ('dev', 'shuffle'): (2, 1),
        ('test', 'positive'): (20, 30),
        ('test', 'negative'): (22, 34, 32, 33),
        ('test', 'shuffle'): (1, 2),
    }

    def stream(frame: bytes) -> SimpleNamespace:
        domain, seed = frame.split(b'\x00', 1)
        assert int.from_bytes(seed, 'little') == 91
        prefix, split, purpose = domain.decode('ascii').rsplit('/', 2)
        assert prefix == 'cipher-lab/present80/r3-predicted-window/v1'
        words = streams[split, purpose]
        raw = pack(f'<{len(words)}Q', *words)
        return SimpleNamespace(digest=lambda size: raw.ljust(size, b'\0'))

    def oracle(
        points: frontier.Words, key: frontier.Key, rounds: tuple[int, ...],
    ) -> frontier.Words:
        assert key == _K01 and rounds == (3,)
        assert 0 < len(points) <= 3 and not points.flags.writeable
        counts = meter.snapshot()
        assert counts['attempted_real_blocks'] == sum(map(len, calls)) + len(points)
        assert counts['completed_real_blocks'] == sum(map(len, calls))
        chunk = tuple(map(int, points))
        calls.append(chunk)
        return np.array([[_fake_word(point)] for point in chunk], dtype=np.uint64)

    monkeypatch.setattr(data, 'shake_256', stream)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    first = data.production(meter)
    assert calls == []
    history_audit = first.audit['history']
    assert isinstance(history_audit, dict)
    assert history_audit['sha256'] == history_config.PANEL_SHA256
    assert first.audit['key_batch_sha256'] == sha256(_FIXTURE_KEYS).hexdigest()
    assert str(inputs) not in repr(first.audit)

    expected = {
        'train': ((12, 13), (11, 11 ^ DIFFERENCE), (14, 15), (10, 10 ^ DIFFERENCE)),
        'dev': ((22, 23), (20, 20 ^ DIFFERENCE)),
        'test': ((30, 30 ^ DIFFERENCE), (32, 33)),
    }
    assert first.audit['split_endpoints_sha256'] == {
        split: sha256(b''.join(pack('<QQ', left, right) for left, right in points)).hexdigest()
        for split, points in expected.items()
    }
    with pytest.raises(ValueError, match='split'):
        first.panel('unknown')

    seen = set(_OLD_TRAIN + _OLD_TEST)
    panels = {}
    for split, points in expected.items():
        start = len(calls)
        pairs = panels[split] = first.panel(split)
        np.testing.assert_array_equal(pairs.points, points)
        flattened = [point for row in points for point in row]
        assert [point for chunk in calls[start:] for point in chunk] == flattened
        assert seen.isdisjoint(flattened) and len(set(flattened)) == 2 * len(points)
        seen.update(flattened)
        np.testing.assert_array_equal(pairs.labels, [[int(x ^ y == DIFFERENCE)] for x, y in points])
        np.testing.assert_array_equal(pairs.true, [
            _bits(_fake_word(x) >> 48, 16) + _bits(_fake_word(y) >> 48, 16) for x, y in points
        ])
        for array, dtype in ((pairs.points, np.uint64), (pairs.labels, np.uint8),
                             (pairs.true, np.uint8)):
            assert array.dtype == dtype
            with pytest.raises(ValueError):
                array.setflags(write=True)
        with pytest.raises(ValueError, match='already requested'):
            first.panel(split)

    second = data.production(meter)
    assert first.audit == second.audit
    for split in reversed(expected):
        np.testing.assert_array_equal(second.panel(split).points, panels[split].points)
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 32
    assert counts['attempted_forward_rows'] == counts['attempted_optimizer_updates'] == 0


def test_public_sampler_matches_fixed_split_digests() -> None:
    expected = {
        'train': 'bce2c7c079a3e96f954da7570feedef0d5f57a7f72c7dba252f371c805d94748',
        'dev': '00e0253d43370e8e7f73ee367f72ba545397450f3f9d9831e132162ce2cdbea4',
        'test': '7ea3d986bf6681308bb4832ba3fe254e5006a67afcfae547f8144f68cb980096',
    }
    meter = _meter()
    _, historical = history._plaintext(meter)
    seen = {int(point) for part in historical.values() for point in part}
    for split, digest in expected.items():
        points = data._sample(split, config.SPLIT_SEED, config.SPLIT_ROWS[split], seen, meter)
        encoded = b''.join(pack('<QQ', int(left), int(right)) for left, right in points)
        assert sha256(encoded).hexdigest() == digest, split


def test_failed_panel_is_consumed_and_archive_rechecked(inputs: Path) -> None:
    meter = _meter()
    panels = data.production(meter)
    inputs.write_bytes(bytes(reversed(_FIXTURE_KEYS)))
    with pytest.raises(ValueError, match='invalid key batch'):
        panels.panel('test')
    inputs.write_bytes(_FIXTURE_KEYS)
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('test')
    assert meter.snapshot()['attempted_real_blocks'] == 0


def test_sampling_has_fixed_rejection_ceiling(
    inputs: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sizes: list[int] = []

    def digest(size: int) -> bytes:
        sizes.append(size)
        return pack('<Q', _OLD_TRAIN[0]) * (size // 8)

    monkeypatch.setattr(data, 'shake_256', lambda _: SimpleNamespace(digest=digest))
    with pytest.raises(ValueError, match='draw ceiling'):
        data.production(_meter())
    assert sizes == [8 * (_SIZES['train'] // 2 + 1024)]


def test_public_gate_charges_sixteen_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    meter = _meter(blocks=16)
    calls: list[tuple[tuple[int, ...], frontier.Key, int]] = []

    def fake_many(points: tuple[int, ...], key: frontier.Key, depth: int) -> tuple[int, ...]:
        calls.append((points, key, depth))
        return (0x5579C1387B228445 if depth == 31 else depth,)

    def fake_prefixes(
        points: frontier.Words, key: frontier.Key, rounds: tuple[int, ...],
    ) -> frontier.Words:
        (depth,) = rounds
        assert calls[-1] == (tuple(map(int, points)), key, depth)
        return np.array([[0x5579C1387B228445 if depth == 31 else depth]], dtype=np.uint64)

    monkeypatch.setattr(present, 'encrypt_many', fake_many)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', fake_prefixes)
    data.gate(meter)
    assert [depth for _, _, depth in calls] == [31, 2, 3, 4, 5, 6, 7, 1]
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 16


def test_materialize_endpoint_order_threshold_copy_and_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    points = np.array([[0x8001000000000001, 0x4002000000000002], [1, 2], [4, 8]], dtype=np.uint64)
    labels = np.array([[1], [0], [1]], dtype=np.uint8)
    true = np.zeros((3, 32), dtype=np.uint8)
    true[0, (0, 31)] = 1
    pairs = data.EndpointPairs(points, labels, true)
    meter = _meter(forwards=6)
    seen: list[int] = []

    def predict(bits: NDArray[np.float32]) -> NDArray[np.float32]:
        assert bits.dtype == np.float32 and bits.ndim == 2 and bits.shape[1] == 64
        assert 0 < len(bits) <= 2 and np.all((bits == 0) | (bits == 1))
        assert not np.shares_memory(bits, pairs.true)
        counts = meter.snapshot()
        assert counts['attempted_forward_rows'] == len(seen) + len(bits)
        assert counts['completed_forward_rows'] == len(seen)
        seen.extend(int(''.join(str(int(bit)) for bit in row), 2) for row in bits)
        logits = bits - np.float32(1)  # The 1-bits become exactly zero.
        logits[:, 16:] = 9  # These logits must never reach either feature panel.
        return logits

    real, predicted = windows.materialize(pairs, predict, meter)
    assert seen == list(map(int, points.T.reshape(-1)))
    expected = np.array([_bits(int(x) >> 48, 16) + _bits(int(y) >> 48, 16) for x, y in points])
    np.testing.assert_array_equal(real.features, true)
    np.testing.assert_array_equal(predicted.features, expected)
    assert real.features.dtype == predicted.features.dtype == np.float32
    assert real.labels.dtype == predicted.labels.dtype == np.uint8
    assert not np.shares_memory(real.features, predicted.features)
    assert not np.shares_memory(real.labels, predicted.labels)
    assert not np.shares_memory(real.labels, pairs.labels)
    for array in (real.features, predicted.features, real.labels, predicted.labels):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    indices = np.array([2, 0, 2], dtype=np.intp)
    features, batch_labels = predicted.batch(indices)
    np.testing.assert_array_equal(features, expected[indices])
    np.testing.assert_array_equal(batch_labels, labels[indices])
    features[:] = 1
    batch_labels[:] = 0
    points[:] = 0
    labels[:] = 0
    true[:] = 0
    np.testing.assert_array_equal(predicted.features, expected)
    np.testing.assert_array_equal(real.labels, [[1], [0], [1]])
    assert real.features[0, 31] == pairs.true[0, 31] == 1
    assert meter.snapshot()['attempted_real_blocks'] == 0
    assert meter.snapshot()['completed_forward_rows'] == 6


def test_swapping_endpoints_swaps_both_windows() -> None:
    points = np.array([[0x8001000000000001, 0x4002000000000002]], dtype=np.uint64)
    labels = np.array([[1]], dtype=np.uint8)
    true = np.zeros((1, 32), dtype=np.uint8)
    true[0, (0, 31)] = 1
    meter = _meter(forwards=4)

    def predict(bits: NDArray[np.float32]) -> NDArray[np.float32]:
        return 2 * bits - 1

    original = windows.materialize(data.EndpointPairs(points, labels, true), predict, meter)
    swapped_points = points[:, ::-1]
    swapped_true = np.hstack((true[:, 16:], true[:, :16]))
    swapped = windows.materialize(data.EndpointPairs(swapped_points, labels, swapped_true),
                                  predict, meter)
    for before, after in zip(original, swapped, strict=True):
        np.testing.assert_array_equal(after.labels, before.labels)
        np.testing.assert_array_equal(after.features[:, :16], before.features[:, 16:])
        np.testing.assert_array_equal(after.features[:, 16:], before.features[:, :16])


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'nonfinite'])
def test_invalid_logits_charge_attempt_without_completion(fault: str) -> None:
    pairs = data.EndpointPairs(np.array([[1, 2]], dtype=np.uint64), np.ones((1, 1), dtype=np.uint8),
                               np.zeros((1, 32), dtype=np.uint8))
    meter = _meter(forwards=2)

    def predict(bits: NDArray[np.float32]) -> NDArray[np.float32]:
        if fault == 'dtype':
            return bits.astype(np.float64, copy=True)
        if fault == 'shape':
            return bits[:, :16]
        bits[:, 63] = np.nan
        return bits

    with pytest.raises(ValueError, match='logits'):
        windows.materialize(pairs, predict, meter)
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == 1
    assert counts['completed_forward_rows'] == 0
