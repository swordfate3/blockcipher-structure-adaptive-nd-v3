"""Artificial end-to-end checks for the W(3,10) pair panels and feature handoff."""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from inspect import signature
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier import data as frontier
from cipher_lab_plugins.direct_block.present_r3_key_control import config as r3_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as r3_data
from cipher_lab_plugins.direct_block.present_w3_10 import config, data, features
from cipher_lab_plugins.innovation1.prefix_bridge.config import DIFFERENCE

from cipher_lab.ciphers import present, present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ARCHIVE = bytes(range(20))
_K01 = (0x06070809, 0x02030405, 0x0001)
_OLD_TRAIN = (101, 102, 103)
_OLD_TEST = (201, 202)
_SIZES = {'source_train': 2, 'train': 2, 'dev': 2, 'test': 2}
_DOMAIN = 'cipher-lab/present80/w3-10/v1'


def _meter(*, blocks: int = 128, forwards: int = 0) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=forwards)
    return Meter(policy, clocks, lambda: 0)


def _bits(words: np.ndarray | list[int], width: int = 64) -> np.ndarray:
    mask = (1 << width) - 1
    return np.asarray([[int(bit) for bit in f'{int(word) & mask:0{width}b}'] for word in words],
                      dtype=np.uint8)


def _packed(words: tuple[int, ...], endian: str = '<') -> bytes:
    return pack(f'{endian}{len(words)}Q', *words)


def _fake_cipher(words: np.ndarray, depth: int) -> np.ndarray:
    """Round-dependent, nonconstant fake output; swapping R3/R10 must change bits."""
    shift = np.uint64((48 + depth) % 64)
    right = np.uint64((64 - shift) % 64)
    return ((words << shift) | (words >> right)).astype(np.uint64)


class _Archive:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.valid = True

    def read(self, path: Path, pin: str, count: int) -> bytes:
        assert (path, pin, count) == (self.path, sha256(_ARCHIVE).hexdigest(), 2)
        if not self.valid:
            raise ValueError('invalid key batch')
        return _ARCHIVE


@pytest.fixture
def archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Archive:
    fixture = _Archive(tmp_path / 'artificial-key-batch')
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(fixture.path))
    monkeypatch.setattr(data, 'read_batch', fixture.read)
    monkeypatch.setattr(r3_config, 'KEY_COUNT', 2)
    monkeypatch.setattr(r3_config, 'KEY_BATCH_SHA256', sha256(_ARCHIVE).hexdigest())
    monkeypatch.setattr(r3_config, 'TRAIN_ROWS', len(_OLD_TRAIN))
    monkeypatch.setattr(r3_config, 'TEST_ROWS', len(_OLD_TEST))
    train_bytes, test_bytes = _packed(_OLD_TRAIN), _packed(_OLD_TEST)
    monkeypatch.setattr(r3_config, 'PANEL_SHA256',
                        sha256(train_bytes + test_bytes).hexdigest())
    monkeypatch.setattr(r3_config, 'TRAIN_PANEL_SHA256', sha256(train_bytes).hexdigest())
    monkeypatch.setattr(r3_config, 'TEST_PANEL_SHA256', sha256(test_bytes).hexdigest())
    monkeypatch.setattr(r3_data, 'shake_256', lambda _: SimpleNamespace(
        digest=lambda size: (train_bytes + test_bytes)[:size],
    ))
    monkeypatch.setattr(config, 'SPLIT_ROWS', _SIZES)
    monkeypatch.setattr(config, 'SPLIT_SEED', 2026120710)
    monkeypatch.setattr(config, 'DOMAIN', _DOMAIN)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 1)

    def forbidden(*args: object) -> object:
        pytest.fail('bind an artificial cipher provider before requesting a panel')

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', forbidden)
    return fixture


def _streams() -> dict[tuple[str, str], tuple[int, ...]]:
    values = {
        ('source_train', 'positive'): (10, 20),
        ('source_train', 'negative'): (30, 31, 32, 33),
        ('source_train', 'shuffle'): (2, 1),
        ('train', 'positive'): (40, 50),
        ('train', 'negative'): (42, 43, 44, 45),
        ('train', 'shuffle'): (1, 2),
        ('dev', 'positive'): (60, 70),
        ('dev', 'negative'): (62, 63, 64, 65),
        ('dev', 'shuffle'): (2, 1),
        ('test', 'positive'): (80, 90),
        ('test', 'negative'): (82, 83, 84, 85),
        ('test', 'shuffle'): (1, 2),
    }
    return values


def _install_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    streams = _streams()

    def stream(frame: bytes) -> SimpleNamespace:
        domain, seed = frame.split(b'\x00', 1)
        assert int.from_bytes(seed, 'little') == 2026120710
        prefix, split, purpose = domain.decode('ascii').rsplit('/', 2)
        assert prefix == _DOMAIN
        words = streams[split, purpose]
        raw = pack(f'<{len(words)}Q', *words)
        return SimpleNamespace(digest=lambda size: raw.ljust(size, b'\0'))

    monkeypatch.setattr(data, 'shake_256', stream)


def test_panels_are_disjoint_balanced_one_shot_and_definitely_labeled(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_streams(monkeypatch)
    meter = _meter()
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def oracle(points: np.ndarray, key: tuple[int, int, int],
               rounds: tuple[int, ...]) -> np.ndarray:
        assert key == _K01 and rounds in ((10,), (3, 10))
        assert points.dtype == np.uint64 and not points.flags.writeable
        with pytest.raises(ValueError):
            points.setflags(write=True)
        rows = len(points)
        calls.append((tuple(map(int, points)), rounds))
        result = np.empty((rows, len(rounds)), dtype=np.uint64)
        for column, depth in enumerate(rounds):
            result[:, column] = _fake_cipher(points, depth)
        return result

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    panels = data.production(meter)
    assert calls == []
    assert panels.audit['split_rows'] == _SIZES
    assert panels.audit['split_seed'] == 2026120710
    assert panels.audit['split_domain'] == _DOMAIN
    with pytest.raises(ValueError, match='split'):
        panels.panel('unknown')

    seen = set(_OLD_TRAIN + _OLD_TEST)
    outputs = {}
    for split in ('source_train', 'train', 'dev', 'test'):
        start = len(calls)
        pair = outputs[split] = panels.panel(split)
        assert pair.labels.dtype == np.uint8 and pair.labels.shape == (2, 1)
        assert int(pair.labels.sum()) == 1
        np.testing.assert_array_equal(
            pair.labels, ((pair.points[:, 0] ^ pair.points[:, 1]) == DIFFERENCE)
            .astype(np.uint8).reshape(-1, 1))
        flattened = [int(point) for point in pair.points.reshape(-1)]
        assert seen.isdisjoint(flattened) and len(set(flattened)) == len(flattened)
        seen.update(flattened)
        assert pair.endpoints_sha256 == sha256(
            pair.points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()
        digests = cast(dict[str, str], panels.audit['split_endpoints_sha256'])
        assert digests[split] == pair.endpoints_sha256
        for array in (pair.points, pair.labels):
            with pytest.raises(ValueError):
                array.setflags(write=True)
        if split == 'source_train':
            assert len(calls) == start
            assert pair.diff10 is None and pair.diff3_true is None
        else:
            rounds = (3, 10) if split == 'test' else (10,)
            assert calls[start][1] == rounds
            left, right = pair.points[:, 0], pair.points[:, 1]
            diff10 = pair.diff10
            assert diff10 is not None
            np.testing.assert_array_equal(
                diff10, _bits(_fake_cipher(left, 10) ^ _fake_cipher(right, 10)))
            assert diff10.shape == (2, 64)
            if split == 'test':
                diff3 = pair.diff3_true
                assert diff3 is not None
                np.testing.assert_array_equal(diff3, (_bits(
                    _fake_cipher(left, 3) ^ _fake_cipher(right, 3)))[:, :16])
                assert diff3.shape == (2, 16)
                # A swapped R3/R10 column would change this comparison.
                assert not np.array_equal(diff3, diff10[:, :16])
            else:
                assert pair.diff3_true is None
        with pytest.raises(ValueError, match='already requested'):
            panels.panel(split)

    counts = meter.snapshot()
    # source_train is label-free; train/dev charge one 10-round block per endpoint.
    # TEST requests (3, 10) together and therefore charges two blocks per endpoint.
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 4 + 4 + 8
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 0


def test_rejected_panel_is_consumed_and_archive_is_rechecked(
    archive: _Archive, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_streams(monkeypatch)
    meter = _meter()
    panels = data.production(meter)
    archive.valid = False
    with pytest.raises(ValueError, match='invalid key batch'):
        panels.panel('test')
    archive.valid = True
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('test')
    assert meter.snapshot()['attempted_real_blocks'] == 0


def test_predicted_windows_and_downstream_slots_bind_rows_immutably() -> None:
    # First row is deliberately 1010 ^ 0011 = 1001 in the MSB0 window.
    points = np.array([[0xA000000000000001, 0x3000000000000002],
                       [0x5000000000000003, 0x3000000000000004],
                       [0xF000000000000005, 0x0000000000000006]], dtype=np.uint64)
    labels = np.array([[1], [0], [1]], dtype=np.uint8)
    diff10 = (np.arange(192, dtype=np.uint8) % 2).reshape(3, 64)
    diff3 = (np.arange(48, dtype=np.uint8) % 2).reshape(3, 16)
    pair = data.PairRows(points, labels, diff10, diff3)
    assert pair.points.flags.writeable is False and pair.labels.flags.writeable is False
    assert pair.diff10 is not None and pair.diff10.flags.writeable is False
    assert pair.diff3_true is not None and pair.diff3_true.flags.writeable is False

    meter = _meter(forwards=6)
    calls: list[np.ndarray] = []

    def predict(inputs: np.ndarray) -> np.ndarray:
        assert inputs.dtype == np.float32 and inputs.shape == (len(inputs), 64)
        calls.append(inputs.copy())
        logits = np.zeros((len(inputs), 64), dtype=np.float32)
        logits[:, :16] = np.where(inputs[:, :16] > .5, 1., -1.)
        return logits

    predicted = features.predicted_diff3(points, predict, meter)
    assert predicted.dtype == np.float32 and predicted.shape == (3, 16)
    assert predicted.flags.writeable is False
    assert len(calls) == 2 and all(len(call) == 3 for call in calls)
    expected = (_bits(points[:, 0] >> np.uint64(48), 16)
                ^ _bits(points[:, 1] >> np.uint64(48), 16)).astype(np.float32)
    np.testing.assert_array_equal(predicted, expected)
    np.testing.assert_array_equal(expected[0, :4], [1, 0, 0, 1])
    assert len({tuple(row) for row in expected.tolist()}) == 3
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 6

    score = features.ScoredRows(pair.endpoints_sha256,
                                np.array([[2.], [-3.], [1.]], dtype=np.float32))
    assert score.logits.flags.writeable is False
    panels = features.downstream(pair, score)
    assert tuple(panels) == ('diff10', 'score3-only', 'joint')
    zeros64 = np.zeros((3, 64), dtype=np.float32)
    expected_features = {
        'diff10': np.concatenate((diff10.astype(np.float32), np.zeros((3, 1), np.float32)), 1),
        'score3-only': np.concatenate((zeros64, score.logits), 1),
        'joint': np.concatenate((diff10.astype(np.float32), score.logits), 1),
    }
    for name, panel in panels.items():
        np.testing.assert_array_equal(panel.features, expected_features[name])
        np.testing.assert_array_equal(panel.labels, labels)
        assert panel.features.flags.writeable is False and panel.labels.flags.writeable is False
        x, y = panel.batch(np.array([2, 0], dtype=np.intp))
        np.testing.assert_array_equal(x, expected_features[name][[2, 0]])
        np.testing.assert_array_equal(y, labels[[2, 0]])
        assert panel.features.shape == (3, 65)

    # Endpoint swap changes the ordered endpoint identity even though the
    # plaintext differential label is symmetric.
    swapped = data.PairRows(points[:, ::-1].copy(), labels, diff10, diff3)
    assert swapped.endpoints_sha256 != pair.endpoints_sha256
    with pytest.raises(ValueError, match='row identity'):
        features.downstream(swapped, score)

    # An actual row reorder has its own ordered endpoint digest and must not
    # silently borrow the original score row identity.
    order = np.array([2, 0, 1])
    reordered = data.PairRows(points[order].copy(), labels[order],
                              diff10[order].copy(), diff3[order].copy())
    assert reordered.endpoints_sha256 != pair.endpoints_sha256
    with pytest.raises(ValueError, match='row identity'):
        features.downstream(reordered, score)

    with pytest.raises(ValueError, match='row identity'):
        features.downstream(pair, features.ScoredRows('0' * 64, score.logits))
    with pytest.raises(ValueError, match='finite'):
        features.ScoredRows(pair.endpoints_sha256,
                            np.array([[np.nan], [0.], [1.]], dtype=np.float32))
    with pytest.raises(ValueError, match='finite'):
        features.Panel(np.full((3, 65), np.inf, dtype=np.float32), labels)
    with pytest.raises(ValueError, match='binary'):
        data.PairRows(points, np.array([[2], [0], [1]], dtype=np.uint8))


def test_duplicate_candidate_is_rejected_by_the_sampler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def draw(split: str, purpose: str, seed: int, words: int) -> bytes:
        only = {
            'positive': (10, 10, 20, 30),
            'negative': (40, 41, 42, 43),
            'shuffle': (4, 3, 2, 1),
        }[purpose]
        return _packed(only).ljust(8 * words, b'\0')

    monkeypatch.setattr(data, '_draw', draw)
    seen: set[int] = set()
    points = data._sample('train', 2026120710, 4, seen, _meter())
    flattened = [int(point) for point in points.reshape(-1)]
    assert len(flattened) == 8
    assert len(set(flattened)) == 8
    assert flattened.count(10) == 1

def test_invalid_shapes_and_row_identity_are_rejected() -> None:
    points = np.array([[1, 2], [3, 4]], dtype=np.uint64)
    labels = np.array([[1], [0]], dtype=np.uint8)
    with pytest.raises(ValueError):
        data.PairRows(np.array([1, 2], dtype=np.uint64), labels)
    with pytest.raises(ValueError):
        data.PairRows(points, np.zeros((2, 1), dtype=np.float64))
    pair = data.PairRows(points, labels)
    score = features.ScoredRows(pair.endpoints_sha256,
                                np.array([[1.], [0.]], dtype=np.float32))
    with pytest.raises(ValueError, match='diff10'):
        features.downstream(pair, score)
    with pytest.raises(ValueError, match='rows'):
        features.downstream(
            data.PairRows(points, labels, np.zeros((2, 64), np.uint8)),
            features.ScoredRows(pair.endpoints_sha256,
                                np.array([[1.]], dtype=np.float32)))


def test_gate_runs_the_public_base_and_two_ten_round_comparisons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter(blocks=18)
    calls: list[str] = []
    value = 0x123456789ABCDEF0

    def base(ledger: Meter) -> None:
        ledger.reserve('real_blocks', 16)
        calls.append('base')
        ledger.complete('real_blocks', 16)

    def scalar(points: tuple[int, ...], key: tuple[int, int, int], rounds: int) -> tuple[int, ...]:
        assert (points, key, rounds) == ((0x0123456789ABCDEF,), _K01, 10)
        calls.append('scalar')
        return (value,)

    def prefixes(points: np.ndarray, key: tuple[int, int, int],
                 rounds: tuple[int, ...]) -> np.ndarray:
        np.testing.assert_array_equal(points, [0x0123456789ABCDEF])
        assert (key, rounds) == (_K01, (10,))
        calls.append('prefix')
        return np.array([[value]], dtype=np.uint64)

    monkeypatch.setattr(frontier, 'gate', base)
    monkeypatch.setattr(present, 'encrypt_many', scalar)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', prefixes)
    data.gate(meter)
    assert calls == ['base', 'scalar', 'prefix']
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 18
    assert set(signature(data.gate).parameters) == {'meter'}


def test_gate_mismatch_leaves_the_second_comparison_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter(blocks=18)
    value = 0x123456789ABCDEF0

    def base(ledger: Meter) -> None:
        ledger.reserve('real_blocks', 16)
        ledger.complete('real_blocks', 16)

    def scalar(points: tuple[int, ...], key: tuple[int, int, int], rounds: int) -> tuple[int, ...]:
        return (value,)

    def prefixes(points: np.ndarray, key: tuple[int, int, int],
                 rounds: tuple[int, ...]) -> np.ndarray:
        return np.array([[value ^ 1]], dtype=np.uint64)

    monkeypatch.setattr(frontier, 'gate', base)
    monkeypatch.setattr(present, 'encrypt_many', scalar)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', prefixes)
    with pytest.raises(ValueError, match='batch PRESENT gate'):
        data.gate(meter)
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == 18
    assert counts['completed_real_blocks'] == 17
