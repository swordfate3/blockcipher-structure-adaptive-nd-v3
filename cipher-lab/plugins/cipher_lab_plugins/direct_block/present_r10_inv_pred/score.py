"""Compact public TEST counts and per-depth stage P1 aggregates; saved validation stdlib."""

from __future__ import annotations

from collections.abc import Mapping
from math import isclose, isfinite, log, sqrt
from typing import TYPE_CHECKING, cast

from . import config

if TYPE_CHECKING:
    from ..fit import Floats, Labels

SERIES = ('model', 'constant')
CI_FAMILY_SIZE = config.CI_FAMILY_SIZE
# MSB0 bit index halves are descriptive only; never select on them.
GROUPS: dict[str, tuple[int, int]] = {'high': (0, 32), 'low': (32, 64)}
_DEPTHS = tuple(
    (config.SOURCE_ROUND - target, target) for target in config.TARGET_ROUNDS
)
_COUNTS = {'rows', 'correct_bits', 'total_bits', 'correct_blocks'}
_RATES = {'accuracy', 'block_accuracy', 'bce', 'ci_lo', 'ci_hi'}


def radius(rows: int) -> float:
    return sqrt(log(2 * CI_FAMILY_SIZE / config.CI_ALPHA) / (2 * rows))


def record(value: object, keys: set[str] | None = None) -> dict[str, object]:
    if type(value) is not dict or keys is not None and set(value) != keys:
        raise ValueError('invalid public record')
    return cast(dict[str, object], value)


def integer(value: object, low: int = 0) -> int:
    if type(value) is not int or value < low:
        raise ValueError('invalid public count')
    return value


def number(value: object) -> float:
    if type(value) not in (int, float):
        raise ValueError('invalid public number')
    try:
        result = float(cast(int | float, value))
    except OverflowError:
        raise ValueError('invalid public number') from None
    if not isfinite(result):
        raise ValueError('invalid public number')
    return result


def equal(value: object, expected: float) -> None:
    if not isclose(number(value), expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('inconsistent public rate')


def _metrics(value: object, rows: int) -> dict[str, object]:
    m = record(value, _COUNTS | _RATES)
    n, total, correct, blocks = (
        integer(m[k]) for k in ('rows', 'total_bits', 'correct_bits', 'correct_blocks')
    )
    wrong_blocks, errors = rows - blocks, total - correct
    if n != rows or total != 64 * rows or not 0 <= wrong_blocks <= errors <= 64 * wrong_blocks:
        raise ValueError('inconsistent bit/block counts')
    accuracy = correct / total
    equal(m['accuracy'], accuracy)
    equal(m['block_accuracy'], blocks / rows)
    r = radius(rows)
    equal(m['ci_lo'], max(0.0, accuracy - r))
    equal(m['ci_hi'], min(1.0, accuracy + r))
    bound = errors / total * log(2)
    bce = number(m['bce'])
    if bce < 0 or bce + 1e-12 + 1e-7 * bound < bound:
        raise ValueError('impossible BCE for wrong-bit count')
    return m


def validate(value: object, cipher: str = config.CIPHER, *, rows: int) -> None:
    if cipher != config.CIPHER:
        raise ValueError('unsupported cipher')
    integer(rows, 1)
    v = record(value, {'model', 'constant', 'bce_gain', 'per_bit', 'groups'})
    metrics = {s: _metrics(v[s], rows) for s in SERIES}
    if integer(metrics['constant']['correct_blocks']) > 1:
        raise ValueError('impossible constant whole-block hits for unique S_target')
    equal(v['bce_gain'], number(metrics['constant']['bce']) - number(metrics['model']['bce']))
    per = record(v['per_bit'], {'rows', 'model_correct'})
    if integer(per['rows']) != rows or type(per['model_correct']) is not list:
        raise ValueError('invalid position counts')
    hits = cast(list[object], per['model_correct'])
    if len(hits) != 64 or any(integer(hit) > rows for hit in hits):
        raise ValueError('invalid position counts')
    counts = [integer(hit) for hit in hits]
    if sum(counts) != metrics['model']['correct_bits'] or any(
        n < integer(metrics['model']['correct_blocks']) for n in counts
    ):
        raise ValueError('inconsistent position counts')
    groups = record(v['groups'], set(GROUPS))
    totals = dict.fromkeys(SERIES, 0)
    for name, (start, stop) in GROUPS.items():
        group = record(groups[name], {'start', 'stop', *SERIES})
        if integer(group['start']) != start or integer(group['stop']) != stop:
            raise ValueError('invalid group limits')
        for series in SERIES:
            g = record(group[series], {'correct_bits', 'total_bits', 'accuracy'})
            c, t = integer(g['correct_bits']), integer(g['total_bits'], 1)
            wrong_blocks = rows - integer(metrics[series]['correct_blocks'])
            if t != rows * (stop - start) or c > t or t - c > (stop - start) * wrong_blocks:
                raise ValueError('invalid group counts')
            equal(g['accuracy'], c / t)
            if series == 'model' and c != sum(counts[start:stop]):
                raise ValueError('inconsistent group positions')
            totals[series] += c
    if any(totals[s] != metrics[s]['correct_bits'] for s in SERIES):
        raise ValueError('inconsistent group totals')


def measure(cipher: str, train: Labels, logits: Floats, test: Labels) -> dict[str, object]:
    from ..present_kimura.score import measure as kimura_measure

    if cipher != config.CIPHER:
        raise ValueError('unsupported cipher')
    raw = kimura_measure(train, logits, test)
    rows = len(test)
    r = radius(rows)
    out: dict[str, object] = {}
    groups: dict[str, object] = {
        name: {'start': start, 'stop': stop} for name, (start, stop) in GROUPS.items()
    }
    for series in SERIES:
        m = record(raw[series])
        accuracy = number(m['accuracy'])
        out[series] = {
            **{k: m[k] for k in _COUNTS | {'accuracy', 'block_accuracy', 'bce'}},
            'ci_lo': max(0.0, accuracy - r),
            'ci_hi': min(1.0, accuracy + r),
        }
        hits = cast(list[int], m['per_bit_correct'])
        if series == 'model':
            out['per_bit'] = {'rows': rows, 'model_correct': hits}
        for name, (start, stop) in GROUPS.items():
            correct, total = sum(hits[start:stop]), rows * (stop - start)
            record(groups[name])[series] = dict(
                correct_bits=correct, total_bits=total, accuracy=correct / total
            )
    out.update(
        groups=groups,
        bce_gain=number(record(out['constant'])['bce']) - number(record(out['model'])['bce']),
    )
    validate(out, cipher, rows=rows)
    return out


def decide(pair: list[dict[str, object]]) -> str:
    """Classify one saved slot pair from four-item Hoeffding intervals."""
    models = [record(v['model']) for v in pair]
    if all(
        0.49 <= number(m['ci_lo']) <= number(m['ci_hi']) <= 0.51
        and number(v['bce_gain']) <= 0.005
        for m, v in zip(models, pair, strict=True)
    ):
        return 'NEAR_RANDOM'
    if all(
        number(m['ci_lo']) > 0.51 and number(v['bce_gain']) > 0
        for m, v in zip(models, pair, strict=True)
    ):
        return 'PREDICTABLE'
    return 'INCONCLUSIVE'


def aggregate(keys: Mapping[str, object]) -> dict[str, object]:
    if set(keys) != set(config.SLOTS):
        raise ValueError('expected exactly two PRESENT R10 peel-depth scores')
    for slot in config.SLOTS:
        v = record(keys[slot])
        validate(v, config.CIPHER, rows=integer(record(v['model'])['rows'], 1))
    per_depth: dict[str, object] = {}
    depth_passed: dict[str, bool] = {}
    for depth, target in _DEPTHS:
        slots = [f'present-r{config.SOURCE_ROUND}-to-r{target}-k{key:02d}'
                 for key in config.KEYS]
        models = [record(record(keys[slot])['model']) for slot in slots]
        k01, k02 = (number(model['block_accuracy']) for model in models)
        passed = k01 >= config.USABLE_BLOCK_ACCURACY and k02 >= config.USABLE_BLOCK_ACCURACY
        per_depth[str(depth)] = {
            'target_round': target,
            'k01_block_accuracy': k01,
            'k02_block_accuracy': k02,
            'min_block_accuracy': min(k01, k02),
            'passed': passed,
        }
        depth_passed[str(depth)] = passed
    k_usable = max((k for k, _ in _DEPTHS if depth_passed[str(k)]), default=0)
    return {
        'cipher': config.CIPHER,
        'source_round': config.SOURCE_ROUND,
        'per_depth': per_depth,
        'depth_passed': depth_passed,
        'k_usable': k_usable,
        'usable_threshold': config.USABLE_BLOCK_ACCURACY,
        'stage_p1_any_gate_passed': k_usable > 0,
    }
