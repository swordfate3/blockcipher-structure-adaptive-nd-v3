"""Artificial end-to-end checks for paired W(3,10) ciphertext panels and features."""
from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_key_control import config as r3_config
from cipher_lab_plugins.direct_block.present_r3_key_control import data as r3_data
from cipher_lab_plugins.direct_block.present_r3_predicted_window import config as old_b_config
from cipher_lab_plugins.direct_block.present_r3_predicted_window import data as old_b_data
from cipher_lab_plugins.direct_block.present_w3_10 import data as w3_data
from cipher_lab_plugins.direct_block.present_w3_10_pair import config, data, features
from cipher_lab_plugins.innovation1.prefix_bridge.config import DIFFERENCE

from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_ARCHIVE = bytes(range(20))
_K01 = (0x06070809, 0x02030405, 0x0001)
_NEW_SIZES = {'train': 2, 'dev': 2, 'test': 2}
_NEW_SEED = 2026120810
_NEW_DOMAIN = 'cipher-lab/present80/w3-10-pair/v1'
_OLD_SEED = 991
_OLD_SIZES = {'train': 2, 'dev': 2, 'test': 2}
_OLD_HISTORY = {
    'train': np.array([101, 102], dtype=np.uint64),
    'test': np.array([201, 202], dtype=np.uint64),
}
_OLD_B = {
    'train': np.array([[7, 8], [9, 10]], dtype=np.uint64),
    'dev': np.array([[11, 12], [13, 14]], dtype=np.uint64),
    'test': np.array([[15, 16], [17, 18]], dtype=np.uint64),
}
_NEW_POINTS = {
    'train': np.array([[32, 33], [30, 30 ^ DIFFERENCE]], dtype=np.uint64),
    'dev': np.array([[40, 40 ^ DIFFERENCE], [42, 43]], dtype=np.uint64),
    'test': np.array([[52, 53], [50, 50 ^ DIFFERENCE]], dtype=np.uint64),
}


def test_uses_the_real_task_b_config() -> None:
    location = config.__file__
    assert location is not None
    path = Path(location)
    assert path.name == 'config.py' and path.parent.name == 'present_w3_10_pair'
    assert config.SPLIT_ROWS == {'train': 32768, 'dev': 8192, 'test': 65536}
    assert config.SPLIT_SEED == 2026120810
    assert config.DOMAIN == 'cipher-lab/present80/w3-10-pair/v1'
    assert config.SLOTS == ('baseline', 'assisted')
    assert (config.WIDTH, config.WINDOW_BITS, config.INPUT_BITS) == (64, 16, 129)
    assert (config.BATCH_SIZE, config.KAT_BLOCKS) == (256, 18)
    assert set(config.HISTORICAL_PANEL_SHA256) == {'train', 'dev', 'test'}
    assert all(len(digest) == 64 and set(digest) <= set('0123456789abcdef')
               for digest in config.HISTORICAL_PANEL_SHA256.values())


def _meter(*, blocks: int = 128, forwards: int = 0) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0,
                    forward_rows=forwards)
    return Meter(policy, clocks, lambda: 0)


def _bits(words: np.ndarray, width: int = 64) -> np.ndarray:
    mask = (1 << width) - 1
    return np.asarray([[int(bit) for bit in f'{int(word) & mask:0{width}b}']
                       for word in words], dtype=np.uint8)


def _window_values(windows: np.ndarray) -> np.ndarray:
    return np.asarray([int(''.join(str(int(bit)) for bit in row), 2)
                       for row in windows], dtype=np.float32).reshape(-1, 1)


def _packed(words: tuple[int, ...]) -> bytes:
    return pack(f'<{len(words)}Q', *words)


def _digest(points: np.ndarray) -> str:
    return sha256(points.astype('<u8', copy=False).tobytes(order='C')).hexdigest()


def _fake_cipher(words: np.ndarray, depth: int) -> np.ndarray:
    assert depth == 10
    return (((words << np.uint64(7)) | (words >> np.uint64(57)))
            ^ np.uint64(0x0123456789ABCDEF))


class _Archive:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.valid = True

    def read(self, path: Path, pin: str, count: int) -> bytes:
        assert (path, pin, count) == (self.path, sha256(_ARCHIVE).hexdigest(), 2)
        if not self.valid:
            raise ValueError('invalid key batch')
        return _ARCHIVE


def _history(_: Meter) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    return ({'sha256': 'artificial-history', 'unique': True},
            {name: part.copy() for name, part in _OLD_HISTORY.items()})


def _install_new_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    streams = {
        # Each split's first candidates deliberately collide with a saved
        # historical endpoint or an old-B endpoint already accepted by replay.
        ('train', 'positive'): (101, 201 ^ DIFFERENCE, 7, 11, 15, 30),
        ('train', 'negative'): (201, 900, 7, 901, 902, 15, 32, 33),
        ('train', 'shuffle'): (2, 1),
        ('dev', 'positive'): (101, 7, 40),
        ('dev', 'negative'): (201, 900, 15, 901, 42, 43),
        ('dev', 'shuffle'): (1, 2),
        ('test', 'positive'): (101, 7, 50),
        ('test', 'negative'): (201, 900, 15, 901, 52, 53),
        ('test', 'shuffle'): (2, 1),
    }

    def stream(split: str, purpose: str, seed: int, words: int, domain: str) -> bytes:
        assert seed == _NEW_SEED and domain == _NEW_DOMAIN
        values = streams[split, purpose]
        return _packed(values).ljust(8 * words, b'\0')

    monkeypatch.setattr(data, '_draw', stream)


@pytest.fixture
def bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    archive = _Archive(tmp_path / 'artificial-key-batch')
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(archive.path))
    monkeypatch.setattr(data, 'read_batch', archive.read)
    monkeypatch.setattr(r3_config, 'KEY_COUNT', 2)
    monkeypatch.setattr(r3_config, 'KEY_BATCH_SHA256', sha256(_ARCHIVE).hexdigest())
    monkeypatch.setattr(config, 'SPLIT_ROWS', _NEW_SIZES)
    monkeypatch.setattr(config, 'SPLIT_SEED', _NEW_SEED)
    monkeypatch.setattr(config, 'DOMAIN', _NEW_DOMAIN)
    monkeypatch.setattr(config, 'HISTORICAL_PANEL_SHA256',
                        {split: _digest(points) for split, points in _OLD_B.items()})
    monkeypatch.setattr(old_b_config, 'SPLIT_ROWS', _OLD_SIZES)
    monkeypatch.setattr(old_b_config, 'SPLIT_SEED', _OLD_SEED)
    monkeypatch.setattr(r3_data, '_plaintext', _history)
    calls: list[tuple[str, int, int, set[int]]] = []

    def replay(split: str, seed: int, rows: int, seen: set[int], meter: Meter) -> np.ndarray:
        calls.append((split, seed, rows, set(seen)))
        points = _OLD_B[split].copy()
        seen.update(int(point) for point in points.reshape(-1))
        return points

    monkeypatch.setattr(old_b_data, '_sample', replay)
    _install_new_streams(monkeypatch)
    return SimpleNamespace(archive=archive, replay_calls=calls)


def test_panels_bind_new_pairs_and_replay_the_old_split(
    bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter(blocks=64)
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def oracle(points: np.ndarray, key: tuple[int, int, int],
               rounds: tuple[int, ...]) -> np.ndarray:
        assert key == _K01 and rounds == (10,)
        assert points.dtype == np.uint64 and not points.flags.writeable
        calls.append((tuple(map(int, points)), rounds))
        return _fake_cipher(points, 10).reshape(-1, 1)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 1)
    panels = data.production(meter)
    assert calls == []
    assert panels.audit['split_rows'] == _NEW_SIZES
    assert panels.audit['split_seed'] == _NEW_SEED
    assert panels.audit['split_domain'] == _NEW_DOMAIN
    assert panels.audit['cipher_bits'] == 128
    assert panels.audit['historical_split_endpoints_sha256'] == {
        split: _digest(points) for split, points in _OLD_B.items()}
    assert [call[0] for call in bound.replay_calls] == ['train', 'dev', 'test']
    assert [call[1] for call in bound.replay_calls] == [_OLD_SEED] * 3
    assert [call[2] for call in bound.replay_calls] == [2, 2, 2]
    history = {int(point) for part in _OLD_HISTORY.values() for point in part}
    assert bound.replay_calls[0][3] == history
    assert bound.replay_calls[1][3] == history | {7, 8, 9, 10}
    assert bound.replay_calls[2][3] == history | set(range(7, 15))
    with pytest.raises(ValueError, match='split'):
        panels.panel('unknown')

    excluded = history | {int(point) for points in _OLD_B.values()
                          for point in points.reshape(-1)}
    for split in ('train', 'dev', 'test'):
        start = len(calls)
        pairs = panels.panel(split)
        points = _NEW_POINTS[split]
        np.testing.assert_array_equal(pairs.points, points)
        flattened = [int(point) for point in points.reshape(-1)]
        assert excluded.isdisjoint(flattened) and len(set(flattened)) == len(flattened)
        assert [point for chunk, _ in calls[start:] for point in chunk] == flattened
        assert all(rounds == (10,) for _, rounds in calls[start:])
        np.testing.assert_array_equal(
            pairs.labels, ((points[:, :1] ^ points[:, 1:]) == DIFFERENCE).astype(np.uint8))
        left, right = points[:, 0], points[:, 1]
        np.testing.assert_array_equal(
            pairs.cipher10,
            np.concatenate((_bits(_fake_cipher(left, 10)), _bits(_fake_cipher(right, 10))),
                           axis=1))
        assert pairs.cipher10.shape == (2, 128)
        assert pairs.endpoints_sha256 == _digest(points)
        audit_digests = panels.audit['split_endpoints_sha256']
        assert isinstance(audit_digests, dict)
        assert audit_digests[split] == pairs.endpoints_sha256
        for array in (pairs.points, pairs.labels, pairs.cipher10):
            with pytest.raises(ValueError):
                array.setflags(write=True)
        with pytest.raises(ValueError, match='already requested'):
            panels.panel(split)

    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 12
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 0
    second = data.production(meter)
    assert panels.audit == second.audit


def test_historical_digest_mismatch_stops_before_new_sampling(
    bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong = dict(config.HISTORICAL_PANEL_SHA256)
    wrong['dev'] = '0' * 64
    monkeypatch.setattr(config, 'HISTORICAL_PANEL_SHA256', wrong)

    def forbidden(*args: object) -> bytes:
        pytest.fail('new sampler must not run after a historical mismatch')

    monkeypatch.setattr(data, '_draw', forbidden)
    with pytest.raises(ValueError, match='historical B split digest mismatch'):
        data.production(_meter())


def test_rejected_panel_is_consumed_and_archive_is_rechecked(
    bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter()
    panels = data.production(meter)
    bound.archive.valid = False
    with pytest.raises(ValueError, match='invalid key batch'):
        panels.panel('test')
    bound.archive.valid = True
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('test')
    assert meter.snapshot()['attempted_real_blocks'] == 0


def test_second_cipher_chunk_failure_charges_only_its_attempt_and_consumes_panel(
    bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter()
    panels = data.production(meter)
    monkeypatch.setattr(data, '_LABEL_CHUNK_ROWS', 1)
    calls: list[tuple[int, ...]] = []

    def fail_second(points: np.ndarray, key: tuple[int, int, int],
                    rounds: tuple[int, ...]) -> np.ndarray:
        assert key == _K01 and rounds == (10,)
        calls.append(tuple(map(int, points)))
        if len(calls) == 2:
            raise ValueError('artificial second ciphertext chunk failure')
        return _fake_cipher(points, 10).reshape(-1, 1)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', fail_second)
    with pytest.raises(ValueError, match='artificial second ciphertext chunk failure'):
        panels.panel('train')
    assert len(calls) == 2
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == 2
    assert counts['completed_real_blocks'] == 1
    with pytest.raises(ValueError, match='already requested'):
        panels.panel('train')
    assert len(calls) == 2


def test_materialize_shares_ciphertext_rows_and_only_scores_the_assisted_arm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    points = np.array([[0xA000000000000001, 0x3000000000000002],
                       [0x5000000000000003, 0x7000000000000004],
                       [0xF000000000000005, 0xB000000000000006]], dtype=np.uint64)
    labels = np.array([[1], [0], [1]], dtype=np.uint8)
    left = np.array([0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xAAAAAAAAAAAAAAAA],
                    dtype=np.uint64)
    right = np.array([0x0F1E2D3C4B5A6978, 0x8877665544332211, 0x13579BDF2468ACE0],
                     dtype=np.uint64)
    cipher10 = np.concatenate((_bits(left), _bits(right)), axis=1)
    pairs = data.PairRows(points, labels, cipher10)
    meter = _meter(forwards=9)
    predicted_rows: list[tuple[int, ...]] = []
    scored_rows: list[tuple[int, ...]] = []

    def predict(inputs: np.ndarray) -> np.ndarray:
        assert inputs.dtype == np.float32 and inputs.shape[1] == 64
        assert 0 < len(inputs) <= 2 and np.all((inputs == 0) | (inputs == 1))
        assert not np.shares_memory(inputs, pairs.cipher10)
        counts = meter.snapshot()
        assert counts['attempted_forward_rows'] == len(predicted_rows) + len(inputs)
        assert counts['completed_forward_rows'] == len(predicted_rows)
        predicted_rows.extend(tuple(map(int, row)) for row in inputs)
        return inputs - np.float32(1)

    def score3(inputs: np.ndarray) -> np.ndarray:
        assert inputs.dtype == np.float32 and inputs.shape[1] == 32
        assert 0 < len(inputs) <= 2 and np.all((inputs == 0) | (inputs == 1))
        assert not np.shares_memory(inputs, cipher10)
        counts = meter.snapshot()
        assert counts['attempted_forward_rows'] == 2 * len(pairs) + len(scored_rows) + len(inputs)
        assert counts['completed_forward_rows'] == 2 * len(pairs) + len(scored_rows)
        scored_rows.extend(tuple(map(int, row)) for row in inputs)
        return _window_values(inputs)

    panels, logits = features.materialize(pairs, predict, score3, meter)
    assert list(panels) == ['baseline', 'assisted']
    expected_windows = np.concatenate(
        (_bits(points[:, 0] >> np.uint64(48), 16),
         _bits(points[:, 1] >> np.uint64(48), 16)), axis=1).astype(np.float32)
    assert predicted_rows == [tuple(row) for row in np.concatenate(
        (_bits(points[:, 0]), _bits(points[:, 1])), axis=0)]
    assert scored_rows == [tuple(row) for row in expected_windows]
    assert len({tuple(row[:16]) for row in expected_windows}) == 3
    assert len({tuple(row[16:]) for row in expected_windows}) == 3
    assert len({tuple(row) for row in expected_windows}) == 3
    expected_logits = _window_values(expected_windows)
    assert len(np.unique(expected_logits)) == 3
    assert logits.dtype == np.float32 and logits.shape == (3, 1)
    assert logits.flags.writeable is False
    np.testing.assert_array_equal(logits, expected_logits)

    expected_cipher = cipher10.astype(np.float32)
    baseline, assisted = panels['baseline'], panels['assisted']
    np.testing.assert_array_equal(baseline.features[:, :128], expected_cipher)
    np.testing.assert_array_equal(assisted.features[:, :128], expected_cipher)
    np.testing.assert_array_equal(baseline.features[:, 128], np.zeros(3, np.float32))
    np.testing.assert_array_equal(assisted.features[:, 128], expected_logits[:, 0])
    assert not np.array_equal(baseline.features, assisted.features)
    np.testing.assert_array_equal(
        np.flatnonzero(np.any(baseline.features != assisted.features, axis=0)), [128])
    for panel in (baseline, assisted):
        assert panel.features.dtype == np.float32 and panel.features.shape == (3, 129)
        assert panel.features.flags.writeable is False
        assert panel.labels.dtype == np.uint8 and panel.labels.shape == (3, 1)
        assert panel.labels.flags.writeable is False
        np.testing.assert_array_equal(panel.labels, labels)
    assert not np.shares_memory(baseline.features, assisted.features)
    assert not np.shares_memory(baseline.labels, assisted.labels)
    indices = np.array([2, 0, 2], dtype=np.intp)
    x, y = assisted.batch(indices)
    np.testing.assert_array_equal(x, assisted.features[indices])
    np.testing.assert_array_equal(y, labels[indices])
    x[:] = 0
    y[:] = 0
    np.testing.assert_array_equal(assisted.features[:, 128], expected_logits[:, 0])
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == counts['completed_forward_rows'] == 9


def test_materialize_keeps_left_then_right_predicted_windows_under_swap() -> None:
    points = np.array([[0xA000000000000001, 0x3000000000000002],
                       [0x5000000000000003, 0x7000000000000004]], dtype=np.uint64)
    labels = np.array([[1], [0]], dtype=np.uint8)
    cipher10 = np.concatenate((_bits(points[:, 0] ^ np.uint64(1)),
                               _bits(points[:, 1] ^ np.uint64(2))), axis=1)
    meter = _meter(forwards=12)
    seen: list[tuple[int, ...]] = []

    def predict(inputs: np.ndarray) -> np.ndarray:
        return inputs - np.float32(1)

    def score3(inputs: np.ndarray) -> np.ndarray:
        seen.append(tuple(map(int, inputs.reshape(-1))))
        return np.arange(len(inputs), dtype=np.float32).reshape(-1, 1) - np.float32(1)

    original = features.materialize(data.PairRows(points, labels, cipher10),
                                    predict, score3, meter)[0]['assisted']
    swapped_cipher = np.concatenate((cipher10[:, 64:], cipher10[:, :64]), axis=1)
    swapped = features.materialize(
        data.PairRows(points[:, ::-1].copy(), labels, swapped_cipher),
        predict, score3, meter)[0]['assisted']
    np.testing.assert_array_equal(original.features[:, :64], swapped.features[:, 64:128])
    np.testing.assert_array_equal(original.features[:, 64:128], swapped.features[:, :64])
    assert seen[0] != seen[1]
    expected_left = np.concatenate(
        (_bits(points[:, 0] >> np.uint64(48), 16),
         _bits(points[:, 1] >> np.uint64(48), 16)), axis=1).reshape(-1)
    expected_swapped = np.concatenate(
        (_bits(points[:, 1] >> np.uint64(48), 16),
         _bits(points[:, 0] >> np.uint64(48), 16)), axis=1).reshape(-1)
    assert seen[0] == tuple(map(int, expected_left))
    assert seen[1] == tuple(map(int, expected_swapped))


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'nonfinite'])
def test_invalid_endpoint_logits_charge_only_the_attempt(fault: str) -> None:
    pairs = data.PairRows(np.array([[1, 2]], dtype=np.uint64),
                          np.ones((1, 1), dtype=np.uint8),
                          np.zeros((1, 128), dtype=np.uint8))
    meter = _meter(forwards=3)

    def predict(inputs: np.ndarray) -> np.ndarray:
        if fault == 'dtype':
            return inputs.astype(np.float64)
        if fault == 'shape':
            return inputs[:, :16]
        inputs[:, 63] = np.nan
        return inputs

    with pytest.raises(ValueError, match='endpoint predictor logits'):
        features.materialize(pairs, predict,
                             lambda values: values[:, :1], meter)
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == 1
    assert counts['completed_forward_rows'] == 0


@pytest.mark.parametrize('fault', ['dtype', 'shape', 'nonfinite'])
def test_invalid_score3_logits_leave_the_pair_score_attempt_incomplete(fault: str) -> None:
    pairs = data.PairRows(np.array([[1, 2]], dtype=np.uint64),
                          np.ones((1, 1), dtype=np.uint8),
                          np.zeros((1, 128), dtype=np.uint8))
    meter = _meter(forwards=3)

    def predict(inputs: np.ndarray) -> np.ndarray:
        return np.zeros((len(inputs), 64), dtype=np.float32)

    def score3(values: np.ndarray) -> np.ndarray:
        if fault == 'dtype':
            return values[:, :1].astype(np.float64)
        if fault == 'shape':
            return values[:, :2]
        return np.full((len(values), 1), np.nan, dtype=np.float32)

    with pytest.raises(ValueError, match='finite FP32'):
        features.materialize(pairs, predict, score3, meter)
    counts = meter.snapshot()
    assert counts['attempted_forward_rows'] == 3
    assert counts['completed_forward_rows'] == 2


def test_pair_and_panel_validation_rejects_invalid_storage() -> None:
    points = np.array([[1, 2], [3, 4]], dtype=np.uint64)
    labels = np.array([[1], [0]], dtype=np.uint8)
    cipher = np.zeros((2, 128), dtype=np.uint8)
    with pytest.raises(ValueError):
        data.PairRows(np.array([1, 2], dtype=np.uint64), labels, cipher)
    with pytest.raises(ValueError):
        data.PairRows(points, labels, np.zeros((2, 64), dtype=np.uint8))
    with pytest.raises(ValueError):
        data.PairRows(points, np.array([[2], [0]], dtype=np.uint8), cipher)
    with pytest.raises(ValueError):
        features.Panel(np.zeros((2, 128), dtype=np.float32), labels)
    with pytest.raises(ValueError):
        features.Panel(np.full((2, 129), np.inf, dtype=np.float32), labels)
    with pytest.raises(ValueError):
        features.Panel(np.full((2, 129), .5, dtype=np.float32), labels)
    pair = data.PairRows(points, labels, cipher)
    swapped = data.PairRows(points[:, ::-1].copy(), labels,
                            np.concatenate((cipher[:, 64:], cipher[:, :64]), axis=1))
    assert swapped.endpoints_sha256 != pair.endpoints_sha256
    with pytest.raises(ValueError, match='PairRows'):
        features.materialize(points, lambda values: values,  # type: ignore[arg-type]
                             lambda values: values[:, :1], _meter())


def test_public_gate_delegates_to_the_existing_eighteen_block_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meter = _meter(blocks=18)
    calls: list[Meter] = []

    def gate(ledger: Meter) -> None:
        ledger.reserve('real_blocks', 18)
        calls.append(ledger)
        ledger.complete('real_blocks', 18)

    monkeypatch.setattr(w3_data, 'gate', gate)
    data.gate(meter)
    assert calls == [meter]
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == counts['completed_real_blocks'] == 18
