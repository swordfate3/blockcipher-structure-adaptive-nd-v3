"""Hand-authored inputs and oracle responses for Kimura panels and metrics."""
from __future__ import annotations

from datetime import UTC, datetime
from math import log, sqrt
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Labels
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Panel, Words, gate
from cipher_lab_plugins.direct_block.present_kimura import data, score

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped


def _meter(blocks: int) -> Meter:
    policy = Policy(2, 60, 60, '2099-01-01T00:00:00Z', blocks, 0, 1024, 1024, 0, 0)
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0., utc=lambda: datetime(2026, 12, 1, tzinfo=UTC))
    return Meter(policy, clocks, rss_bytes=lambda: 0)


def test_lazy_panels_share_owned_prefix_and_test_words_and_one_key() -> None:
    meter = _meter(13)
    original = [1 << 63, 1, 23, 7, 5]
    points = np.array(original, dtype=np.uint64)
    train_rows = {1: 1, 3: 3, 4: 3}
    calls: list[tuple[list[int], Key, tuple[int, ...]]] = []
    sampling: list[int] = []
    draws: list[int] = []
    key = (0x01234567, 0x89abcdef, 0xfedc)

    def sample(count: int, active: Meter) -> Words:
        assert active is meter and not draws
        sampling.append(count)
        return points

    def draw(bits: int) -> int:
        assert sampling == [5]
        draws.append(bits)
        return (key[2] << 64) | (key[1] << 32) | key[0]

    def encrypt(words: Words, key_words: Key, rounds: tuple[int, ...]) -> Words:
        assert not words.flags.writeable
        calls.append((words.tolist(), key_words, rounds))
        return (words ^ np.uint64(rounds[0]))[:, None].copy()

    load = data.make_panels(meter, sample=sample, draw=draw, encrypt=encrypt,
                            train_rows=train_rows, test_rows=2)
    assert sampling == [5] and draws == [80]
    assert not calls and meter.snapshot()['attempted_real_blocks'] == 0
    assert data.gate is gate
    points[:] = 0
    train_rows.clear()
    for depth, rows in ((1, 1), (3, 3), (4, 3)):
        train = load(depth, 'train')
        assert calls[-1] == (original[:rows], key, (depth,))
        test = load(depth, 'test')
        assert calls[-1] == (original[3:], key, (depth,))
        assert len(train) == rows and len(test) == 2
    assert isinstance(train, Panel)
    x, y = train.batch(np.array([0], dtype=np.intp))
    assert np.flatnonzero(x).tolist() == [0]
    assert np.flatnonzero(y).tolist() == [0, 61]
    for depth, split in ((3, 'train'), (1, 'test'), (True, 'train'), (2, 'train'), (4, 'dev')):
        with pytest.raises(ValueError):
            load(depth, split)
    assert len(calls) == 6 and draws == [80]
    snap = meter.snapshot()
    assert snap['attempted_real_blocks'] == snap['completed_real_blocks'] == 13


@pytest.mark.parametrize('fault', ['duplicate', 'dtype', 'shape', 'invalid-key'])
def test_invalid_samples_and_key_draws_are_rejected_before_labeling(fault: str) -> None:
    points = np.array([17, 20], dtype=np.uint64)
    if fault == 'duplicate':
        points[1] = points[0]
    elif fault == 'dtype':
        points = points.astype(np.int64)
    elif fault == 'shape':
        points = points[:, None]

    def draw(bits: int) -> int:
        assert fault == 'invalid-key' and bits == 80
        return 1 << 80

    def encrypt(words: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        pytest.fail('invalid panel setup must never reach the oracle')

    message = 'key draw' if fault == 'invalid-key' else 'distinct uint64 words'
    with pytest.raises(ValueError, match=message):
        data.make_panels(_meter(2), sample=lambda n, m: points, draw=draw, encrypt=encrypt,
                         train_rows={1: 1}, test_rows=1)


@pytest.mark.parametrize(('budget', 'fault', 'paid', 'completed'), [
    (65_537, False, 65_537, 65_537),
    (65_536, False, 65_536, 65_536),
    (65_537, True, 65_537, 65_536),
])
def test_chunk_accounting_and_no_retry(budget: int, fault: bool, paid: int,
                                       completed: int) -> None:
    meter = _meter(budget)
    seen: list[tuple[int, int]] = []

    def encrypt(words: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        assert 1 <= len(words) <= 65_536 and rounds == (4,)
        seen.append((int(words[0]), len(words)))
        snap = meter.snapshot()
        assert snap['attempted_real_blocks'] == int(words[0]) + len(words)
        assert snap['completed_real_blocks'] == int(words[0])
        if fault and len(seen) == 2:
            return words[:, None]  # Alias the supplied plaintexts, violating the oracle contract.
        return (words ^ np.uint64(1))[:, None].copy()

    load = data.make_panels(meter, sample=lambda n, m: np.arange(n, dtype=np.uint64),
                            draw=lambda bits: 0, encrypt=encrypt, train_rows={4: 65_537},
                            test_rows=1)
    if budget == 65_536:
        with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
            load(4, 'train')
    elif fault:
        with pytest.raises(ValueError):
            load(4, 'train')
    else:
        panel = load(4, 'train')
        assert len(panel) == 65_537
        assert np.argwhere(panel.labels[[0, -1]]).tolist() == [[0, 63], [1, 47], [1, 63]]
    with pytest.raises(ValueError):
        load(4, 'train')
    assert seen == ([(0, 65_536), (65_536, 1)] if budget == 65_537 else [(0, 65_536)])
    snap = meter.snapshot()
    assert snap['attempted_real_blocks'] == paid and snap['completed_real_blocks'] == completed


def test_oracle_cannot_request_another_panel_while_labeling() -> None:
    meter = _meter(2)
    calls: list[int] = []

    def encrypt(words: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        assert not calls or calls == [0]
        calls.append(int(words[0]))
        if calls == [0]:
            with pytest.raises(ValueError):
                load(1, 'test')
            assert calls == [0] and meter.snapshot()['attempted_real_blocks'] == 1
        return words[:, None].copy()

    load = data.make_panels(meter, sample=lambda n, m: np.arange(n, dtype=np.uint64),
                            draw=lambda bits: 0, encrypt=encrypt, train_rows={1: 1}, test_rows=1)
    load(1, 'train')
    load(1, 'test')
    assert calls == [0, 1]


def test_one_row_with_63_correct_bits_is_not_a_block_hit() -> None:
    target = np.zeros((1, 64), dtype=np.uint8)
    target[0, 0] = 1
    logits = np.full(target.shape, -1000, dtype=np.float32)
    logits[0, :2] = [0., 1000.]
    train = np.zeros((2, 64), dtype=np.uint8)
    result = score.measure(train, logits, target)
    model = cast(dict[str, object], result['model'])
    constant = cast(dict[str, object], result['constant'])
    assert set(result) == {'model', 'constant'}
    assert model == {
        'rows': 1, 'correct_blocks': 0, 'block_accuracy': 0., 'correct_bits': 63,
        'total_bits': 64, 'accuracy': 63 / 64, 'bce': pytest.approx((log(2) + 1000) / 64),
        'per_bit_correct': [1, 0] + [1] * 62, 'ci_lo': 0., 'ci_hi': 1., 'paper_hit': False,
    }
    assert constant == {
        'rows': 1, 'correct_blocks': 0, 'block_accuracy': 0., 'correct_bits': 63,
        'total_bits': 64, 'accuracy': 63 / 64,
        'bce': pytest.approx((-log(1 / 6) - 63 * log(5 / 6)) / 64),
        'per_bit_correct': [0] + [1] * 63,
    }


def test_score_uses_plaintext_interval_and_train_only_jeffreys_baseline() -> None:
    train = np.zeros((4, 64), dtype=np.uint8)
    train[:2, 0] = 1
    train[:, 1] = 1
    target = np.zeros((32, 64), dtype=np.uint8)
    target[:16] = 1
    target[:, 1] = 1
    result = score.measure(train, np.zeros(target.shape, dtype=np.float32), target)
    model = cast(dict[str, object], result['model'])
    constant = cast(dict[str, object], result['constant'])
    assert model['correct_blocks'] == constant['correct_blocks'] == 16
    assert model['block_accuracy'] == constant['block_accuracy'] == .5
    assert model['paper_hit'] is True
    assert model['bce'] == pytest.approx(log(2))
    assert constant['per_bit_correct'] == [16, 32] + [16] * 62
    assert constant['bce'] == pytest.approx(
        (-log(.5) - log(.9) - 31 * (log(.1) + log(.9))) / 64)
    radius = sqrt(log(2 * 3 / .05) / (2 * 32))
    center = (16 * 64 + 16) / (32 * 64)
    assert model['ci_lo'] == pytest.approx(center - radius)
    assert model['ci_hi'] == pytest.approx(center + radius)


@pytest.mark.parametrize('fault', [
    'train-value', 'target-value', 'label-dtype', 'empty', 'width', 'shape', 'logit-dtype',
    'nan', 'inf', '-inf',
])
def test_invalid_metric_inputs(fault: str) -> None:
    train: Labels = np.zeros((1, 64), dtype=np.uint8)
    target = train.copy()
    logits: Floats = np.zeros(target.shape, dtype=np.float32)
    if fault == 'train-value':
        train[0, 0] = 2
    elif fault == 'target-value':
        target[0, 0] = 2
    elif fault == 'label-dtype':
        target = cast(Labels, target.astype(np.bool_))
    elif fault == 'empty':
        train = train[:0]
    elif fault == 'width':
        target = target[:, :63]
    elif fault == 'shape':
        logits = logits.reshape(64)
    elif fault == 'logit-dtype':
        logits = cast(Floats, logits.astype(np.float64))
    else:
        logits[0, 0] = float(fault)
    with pytest.raises(ValueError):
        score.measure(train, logits, target)
