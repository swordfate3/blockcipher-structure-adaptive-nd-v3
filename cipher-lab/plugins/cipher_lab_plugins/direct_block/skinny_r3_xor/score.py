"""Score the fixed pair against the saved linear-bridge TEST aggregates."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt
from typing import TYPE_CHECKING, cast

from ..routed64_frontier import score as _routed
from . import config as _config

if TYPE_CHECKING:
    from ..fit import Floats, Labels

# summary.test.keys[slot].model of the run pinned in config. These are the
# saved numerators, denominators and BCE; the archived file is not a dependency.
_BASELINE: dict[str, dict[str, object]] = {
    'skinny-r3-k01': dict(rows=65_536, total_bits=4_194_304, correct_bits=2_096_234,
                          correct_blocks=0, bce=0.7478595497158382),
    'skinny-r3-k02': dict(rows=65_536, total_bits=4_194_304, correct_bits=2_096_197,
                          correct_blocks=0, bce=0.6931597878063962),
}


def _valid_baseline(entry: Mapping[str, object]) -> bool:
    rows, total = entry.get('rows'), entry.get('total_bits')
    hits, blocks, bce = entry.get('correct_bits'), entry.get('correct_blocks'), entry.get('bce')
    return (type(rows) is int and rows == _config.TEST_ROWS and rows > 0
            and type(total) is int and total == rows * _config.WIDTH
            and type(blocks) is int and 0 <= blocks <= rows
            and type(hits) is int and blocks * _config.WIDTH <= hits <= total - (rows - blocks)
            and _routed.finite_number(bce) and bce >= 0)


def _accuracy_interval(center: float, rows: int, *, paired: bool = False) -> tuple[float, float]:
    radius = sqrt(log(2 * _config._CI_FAMILY_SIZE / .05) / (2 * rows))
    if paired:
        # Paired per-plaintext differences range over [-1, 1], twice as wide as [0, 1].
        return max(-1., center - 2 * radius), min(1., center + 2 * radius)
    return max(0., center - radius), min(1., center + radius)


def _comparison(model_accuracy: float, old: Mapping[str, object]) -> dict[str, object]:
    rows = cast(int, old['rows'])
    old_accuracy = cast(int, old['correct_bits']) / cast(int, old['total_bits'])
    delta = model_accuracy - old_accuracy
    lo, hi = _accuracy_interval(delta, rows, paired=True)
    return {
        'run_id': _config._BASELINE_RUN_ID, 'run_sha256': _config._BASELINE_RUN_SHA256,
        **old, 'accuracy': old_accuracy, 'block_accuracy': cast(int, old['correct_blocks']) / rows,
        'accuracy_delta': delta, 'delta_ci_lo': lo, 'delta_ci_hi': hi,
    }


def measure_slot(slot: str, cipher: str, train: Labels, logits: Floats,
                 test: Labels) -> dict[str, object]:
    """Persist old metrics and the new-minus-old accuracy interval with the new score.

    Report consumers read ``comparison`` as saved. The old run's identity is
    ``run_id`` and ``run_sha256``. The old metrics are ``rows``, ``total_bits``,
    ``correct_bits``, ``correct_blocks``, ``accuracy``, ``block_accuracy``, and
    ``bce``. ``accuracy_delta``, ``delta_ci_lo``, and ``delta_ci_hi`` describe the
    paired difference in accuracy (new minus old).
    """
    if type(slot) is not str or slot not in _config.SLOTS or cipher != 'skinny':
        raise ValueError('invalid SKINNY comparison slot or cipher')
    old = _BASELINE.get(slot)
    if old is None or not _valid_baseline(old):
        raise ValueError('invalid baseline aggregates')
    rows = cast(int, old['rows'])
    if getattr(test, 'ndim', None) != 2 or len(test) != rows:
        raise ValueError('TEST rows do not match baseline')

    result = _routed.measure(cipher, train, logits, test, ci_family_size=_config._CI_FAMILY_SIZE)
    model = cast(_routed.Metrics, result['model'])
    result['comparison'] = _comparison(model['accuracy'], old)
    return result


def _valid_absolute_metrics(metric: _routed.Metrics) -> bool:
    rows = cast(int, metric['rows'])
    accuracy = metric['correct_bits'] / metric['total_bits']
    lo, hi = _accuracy_interval(accuracy, rows)
    return (metric['accuracy'] == accuracy
            and metric['block_accuracy'] == metric['correct_blocks'] / rows
            and (metric['ci_lo'], metric['ci_hi']) == (lo, hi))


def _delta_lower(slot: str, score: Mapping[str, object], model_accuracy: float) -> float:
    value = score.get('comparison')
    if not isinstance(value, Mapping):
        raise ValueError(f'incomplete comparison for {slot}')
    comparison = cast(Mapping[str, object], value)
    old = _BASELINE.get(slot)
    if old is None or not _valid_baseline(old) or not _valid_baseline(comparison):
        raise ValueError(f'invalid comparison for {slot}')
    expected = _comparison(model_accuracy, old)
    for field, expected_value in expected.items():
        actual = comparison.get(field)
        if actual != expected_value or (type(expected_value) is float
                                        and not _routed.finite_number(actual)):
            raise ValueError(f'invalid comparison for {slot}: {field}')
    return cast(float, expected['delta_ci_lo'])


def aggregate(keys: Mapping[str, object]) -> dict[str, object]:
    """Apply the exploratory decision thresholds to both saved slot scores."""
    if set(keys) != set(_config.SLOTS):
        raise ValueError('expected scores for exactly the configured slots')
    improved, near_random = [], []
    for slot in _config.SLOTS:
        entry = keys[slot]
        score = _routed.saved_test_score(entry)
        if score is None or score[0]['rows'] != _config.TEST_ROWS:
            raise ValueError(f'incomplete score for {slot}')
        model, constant, gain = score
        # Derived floats are saved losslessly in JSON and computed from the saved inputs.
        if (gain != constant['bce'] - model['bce']
                or not _valid_absolute_metrics(model) or not _valid_absolute_metrics(constant)):
            raise ValueError(f'inconsistent score for {slot}')
        delta_lo = _delta_lower(slot, cast(Mapping[str, object], entry), model['accuracy'])
        improved.append(model['ci_lo'] > .51 and delta_lo > 0 and gain > 0)
        near_random.append(.49 <= model['ci_lo'] <= model['ci_hi'] <= .51 and gain <= .005)
    if all(improved):
        return {'decision': 'IMPROVED'}
    if all(near_random):
        return {'decision': 'NEAR_RANDOM'}
    return {'decision': 'INCONCLUSIVE'}
