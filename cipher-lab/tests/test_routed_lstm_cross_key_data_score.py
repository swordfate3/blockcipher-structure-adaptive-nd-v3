"""Cross-key data and score fixtures with no private files or cipher kernel."""
from __future__ import annotations

import io
import json
import stat
import traceback
from datetime import UTC, datetime
from hashlib import sha256
from math import log, sqrt
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Words
from cipher_lab_plugins.direct_block.routed_lstm import cross_key_data, cross_key_score, score

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

# The second key and the first plaintext match the existing public PRESENT gate.
_KEYS = bytes.fromhex('00000000000000000000 00010203040506070809')
_POINTS = (0x0123456789ABCDEF, 0)


def _meter(cap: int = 65536) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=cap, null_words=0,
                    rss_stop_bytes=1, output_bytes=0, optimizer_updates=0, forward_rows=0)
    return Meter(policy, clocks, lambda: 0)


def _check_blocks(meter: Meter, attempted: int, completed: int) -> None:
    counts = meter.snapshot()
    assert counts['attempted_real_blocks'] == attempted
    assert counts['completed_real_blocks'] == completed
    for kind in ('null_words', 'optimizer_updates', 'forward_rows'):
        assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == 0


def test_read_batch_preserves_packed_order(tmp_path: Path) -> None:
    path = tmp_path / 'fixture.bin'
    path.write_bytes(_KEYS)
    raw = cross_key_data.read_batch(path, sha256(_KEYS).hexdigest(), 2)
    assert type(raw) is bytes and raw == _KEYS


@pytest.mark.parametrize('fault', [
    'missing', 'directory', 'digest', 'malformed-digest', 'short', 'long', 'duplicate',
    'zero-count', 'bool-count', 'file-link', 'parent-link', 'reparse',
])
def test_read_batch_rejects_invalid_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
) -> None:
    path = tmp_path / 'fixture.bin'
    raw = {'short': _KEYS[:-1], 'long': _KEYS + b'\x00', 'duplicate': _KEYS[:10] * 2}.get(
        fault, _KEYS,
    )
    digest = {'digest': 'f' * 64, 'malformed-digest': 'fixture-pin'}.get(
        fault, sha256(raw).hexdigest(),
    )
    count = {'zero-count': 0, 'bool-count': True}.get(fault, 2)
    if fault == 'directory':
        path.mkdir()
    elif fault != 'missing':
        path.write_bytes(raw)
    if fault == 'file-link':
        link = tmp_path / 'link.bin'
        link.symlink_to(path)
        path = link
    elif fault == 'parent-link':
        parent = tmp_path / 'link'
        parent.symlink_to(tmp_path, target_is_directory=True)
        path = parent / path.name
    elif fault == 'reparse':
        real_lstat = Path.lstat

        def lstat(candidate: Path) -> object:
            if candidate == path:
                return SimpleNamespace(st_mode=stat.S_IFREG,
                                       st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
            return real_lstat(candidate)

        monkeypatch.setattr(Path, 'lstat', lstat)
    with pytest.raises(ValueError, match='^invalid key batch$') as failure:
        cross_key_data.read_batch(path, digest, count)
    assert str(path) not in ''.join(traceback.format_exception(failure.value))


def test_read_batch_hides_io_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / 'fixture.bin'
    path.write_bytes(_KEYS)

    def unreadable(*args: object, **kwargs: object) -> None:
        raise OSError('fixture-backend-error')

    monkeypatch.setattr(Path, 'lstat', unreadable)
    with pytest.raises(ValueError, match='^invalid key batch$') as failure:
        cross_key_data.read_batch(path, sha256(_KEYS).hexdigest(), 2)
    assert 'fixture-backend-error' not in ''.join(traceback.format_exception(failure.value))
    assert failure.value.__context__ is None


def test_read_batch_bounds_the_read_if_file_grows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / 'fixture.bin'
    path.write_bytes(_KEYS)
    reads: list[int | None] = []

    class GrowingFile(io.FileIO):
        def read(self, size: int | None = -1, /) -> bytes:
            reads.append(size)
            with path.open('ab') as stream:
                stream.write(b'\x00' * 100)
            return super().read(size)

    def growing_open(file: Path, mode: str, **kwargs: object) -> GrowingFile:
        return GrowingFile(file, mode)

    monkeypatch.setattr(cross_key_data, 'open', growing_open, raising=False)
    with pytest.raises(ValueError, match='^invalid key batch$'):
        cross_key_data.read_batch(path, sha256(_KEYS).hexdigest(), 2)
    assert reads == [len(_KEYS) + 1]


@pytest.mark.parametrize(('ordinal', 'expected_key'), [
    (1, (0, 0, 0)), (2, (0x06070809, 0x02030405, 0x0001)),
])
def test_labels_bind_ordinal_round_and_msb0(ordinal: int, expected_key: Key) -> None:
    points = np.array(_POINTS, dtype=np.uint64)
    meter = _meter(cap=2)
    calls: list[int] = []

    def oracle(supplied: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        calls.append(len(supplied))
        _check_blocks(meter, 2, 0)
        assert supplied.tolist() == list(_POINTS)
        assert key == expected_key and rounds == (3,)
        # Synthetic ciphertexts from the oracle's already-whitened output column.
        return np.array([[0x8100000000000001], [0x0000000000000080]], dtype=np.uint64)

    actual = cross_key_data.labels(_KEYS, ordinal=ordinal, points=points, meter=meter,
                                   encrypt=oracle)
    expected = np.zeros((2, 64), dtype=np.uint8)
    expected[0, [0, 7, 63]] = 1
    expected[1, 56] = 1
    assert actual.dtype == expected.dtype and np.array_equal(actual, expected)
    assert points.tolist() == list(_POINTS) and calls == [2]
    _check_blocks(meter, 2, 2)


def test_labels_accept_max_rows_in_one_call() -> None:
    points = np.arange(65536, dtype=np.uint64)
    meter = _meter()
    calls: list[int] = []

    def oracle(supplied: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        calls.append(len(supplied))
        return np.zeros((len(supplied), 1), dtype=np.uint64)

    result = cross_key_data.labels(_KEYS, ordinal=1, points=points, meter=meter, encrypt=oracle)
    assert calls == [65536] and result.shape == (65536, 64) and not result.any()
    _check_blocks(meter, 65536, 65536)


@pytest.mark.parametrize('fault', ['ordinal0', 'ordinal3', 'bool', 'partial', 'empty-batch',
                                  'empty-panel', 'too-many', 'dtype', 'endian', 'shape', 'strided'])
def test_labels_validate_before_reservation(fault: str) -> None:
    points = {
        'empty-panel': np.zeros(0, dtype=np.uint64), 'too-many': np.zeros(65537, dtype=np.uint64),
        'dtype': np.zeros(2, dtype=np.int64), 'shape': np.zeros((2, 1), dtype=np.uint64),
        'strided': np.zeros(4, dtype=np.uint64)[::2],
        'endian': np.zeros(2, dtype=np.dtype(np.uint64).newbyteorder('S')),
    }.get(fault, np.zeros(2, dtype=np.uint64))
    ordinal = {'ordinal0': 0, 'ordinal3': 3, 'bool': True}.get(fault, 1)
    raw = {'partial': _KEYS[:-1], 'empty-batch': b''}.get(fault, _KEYS)
    meter = _meter()

    def unreachable(*args: object) -> Words:
        pytest.fail('invalid input reached the oracle')

    with pytest.raises(ValueError):
        cross_key_data.labels(raw, ordinal=ordinal, points=cast(Words, points), meter=meter,
                              encrypt=unreachable)
    _check_blocks(meter, 0, 0)


def test_budget_stops_before_call() -> None:
    meter = _meter(cap=1)

    def unreachable(*args: object) -> Words:
        pytest.fail('over-budget input reached the oracle')

    with pytest.raises(Stopped, match='^REAL_BLOCKS_LIMIT$'):
        cross_key_data.labels(_KEYS, ordinal=1, points=np.zeros(2, dtype=np.uint64), meter=meter,
                              encrypt=unreachable)
    _check_blocks(meter, 0, 0)


@pytest.mark.parametrize('fault', ['raise', 'shape', 'dtype', 'strided', 'alias', 'mutation'])
def test_labels_hide_failed_oracle_and_charge_attempt(fault: str) -> None:
    meter = _meter()
    points = np.array(_POINTS, dtype=np.uint64)

    def oracle(supplied: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        if fault == 'raise':
            raise RuntimeError('fixture-oracle-error')
        if fault == 'mutation':
            supplied[0] = 0
        return cast(Words, {
            'shape': np.zeros(2, dtype=np.uint64), 'dtype': np.zeros((2, 1), dtype=np.int64),
            'strided': np.zeros((2, 2), dtype=np.uint64)[:, :1], 'alias': supplied.reshape(-1, 1),
        }.get(fault, np.zeros((2, 1), dtype=np.uint64)))

    with pytest.raises(ValueError) as failure:
        cross_key_data.labels(_KEYS, ordinal=2, points=points, meter=meter, encrypt=oracle)
    assert 'fixture-oracle-error' not in ''.join(traceback.format_exception(failure.value))
    assert failure.value.__context__ is None
    assert points.tolist() == list(_POINTS)
    _check_blocks(meter, 2, 0)


def test_measure_schema_msb0_counts_and_bce() -> None:
    target = np.zeros((2, 64), dtype=np.uint8)
    target[0, 2] = 1
    logits = np.where(target == 1, 2., -2.).astype(np.float32)
    logits[1, [0, 5, 11]] = [-0., 2., 2.]  # Zero, including negative zero, predicts one.
    result = cross_key_score.measure(logits, target)
    assert result == {
        'rows': 2, 'correct_bits': 125, 'total_bits': 128, 'accuracy': 125 / 128,
        'correct_blocks': 1, 'block_accuracy': .5,
        'bce': pytest.approx((125 * np.logaddexp(0., -2.) + log(2.)
                              + 2 * np.logaddexp(0., 2.)) / 128),
        'per_bit_correct': [1 if i in (0, 5, 11) else 2 for i in range(64)],
        'groups': {name: {'correct_bits': hits, 'total_bits': bits, 'accuracy': hits / bits}
                   for name, hits, bits in [('group0', 31, 32), ('other48', 94, 96),
                                            ('mod1', 31, 32), ('mod2', 32, 32), ('mod3', 31, 32)]},
    }
    json.dumps(result, allow_nan=False)


def test_measure_extreme_logits_are_finite() -> None:
    target = np.ones((1, 64), dtype=np.uint8)
    huge = np.full(target.shape, np.finfo(np.float32).max, dtype=np.float32)
    assert cross_key_score.measure(huge, target)['bce'] == 0.
    assert cross_key_score.measure(-huge, target)['bce'] == float(huge[0, 0])


@pytest.mark.parametrize('fault', ['empty', 'label-width', 'label-type', 'label-value',
                                  'logit-type', 'logit-shape', 'nan', 'inf'])
def test_measure_rejects_invalid_panels(fault: str) -> None:
    target = np.zeros((2, 64), dtype=np.uint8)
    logits = np.zeros((2, 64), dtype=np.float32)
    targets = {'empty': target[:0], 'label-width': target[:, :32],
               'label-type': target.astype(bool), 'label-value': target + 2}
    logits_by_fault = {'logit-type': logits.astype(np.float64), 'logit-shape': logits[:1],
                       'nan': np.full_like(logits, np.nan), 'inf': np.full_like(logits, np.inf)}
    with pytest.raises(ValueError):
        cross_key_score.measure(cast(score.Logits, logits_by_fault.get(fault, logits)),
                                cast(score.Labels, targets.get(fault, target)))


def test_summarize_weights_keys_equally_and_omits_fixture_ci() -> None:
    one = cross_key_score.measure(np.ones((1, 64), dtype=np.float32), np.ones((1, 64), np.uint8))
    three = cross_key_score.measure(np.ones((3, 64), dtype=np.float32), np.zeros((3, 64), np.uint8))
    result = cross_key_score.summarize((one, three))
    assert result == {
        'accuracy': {'mean': .5, 'min': 0., 'max': 1.},
        'block_accuracy': {'mean': .5, 'min': 0., 'max': 1.},
        'bce': pytest.approx({'mean': (one['bce'] + three['bce']) / 2,
                              'min': one['bce'], 'max': three['bce']}),
    }
    with pytest.raises(ValueError):
        cross_key_score.summarize([])


def test_summarize_t_interval_for_64_keys() -> None:
    logits = np.zeros((1, 64), dtype=np.float32)
    runs = [cross_key_score.measure(logits, np.full((1, 64), i // 32, dtype=np.uint8))
            for i in range(64)]
    result = cross_key_score.summarize(runs)
    radius = 1.9983405425 * sqrt(16 / 63) / sqrt(64)
    assert result['accuracy'] == pytest.approx({'mean': .5, 'min': 0., 'max': 1.,
                                               'ci_lo': .5 - radius, 'ci_hi': .5 + radius})
    assert result['block_accuracy'] == {'mean': .5, 'min': 0., 'max': 1.}
    assert result['bce'] == pytest.approx(dict.fromkeys(('mean', 'min', 'max'), log(2.)))
    json.dumps(result, allow_nan=False)
