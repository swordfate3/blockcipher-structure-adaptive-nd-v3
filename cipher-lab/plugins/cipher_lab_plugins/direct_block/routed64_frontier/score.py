"""Score saved-panel inputs and decide the two-key R4 dispositions."""
from __future__ import annotations

from collections.abc import Mapping
from math import isfinite, log, sqrt
from typing import TYPE_CHECKING, TypeGuard, cast

from . import config

if TYPE_CHECKING:
    from ..fit import Floats, Labels

SERIES = ('model', 'constant')
DECISIONS = ('NEAR_RANDOM', 'PREDICTABLE', 'INCONCLUSIVE')
CI_FAMILY_SIZE = len(config.SLOTS) * len(SERIES)
_COUNTS = ('rows', 'correct_bits', 'total_bits', 'correct_blocks')
_RATES = ('accuracy', 'block_accuracy', 'bce')
_WIDTH = 64

type Metrics = Mapping[str, int | float]


def group_limits(cipher: str) -> dict[str, tuple[int, int]]:
    """Return contiguous MSB0 diagnostic groups, in display order."""
    if cipher == 'skinny':
        return {f'row{i}': (16 * i, 16 * (i + 1)) for i in range(4)}
    if cipher in ('simon', 'speck'):
        return {'high': (0, 32), 'low': (32, 64)}
    raise ValueError('unsupported cipher')


def measure(cipher: str, train: Labels, logits: Floats, test: Labels, *,
            ci_family_size: int | None = None) -> dict[str, object]:
    """Compute each key's score with its own TRAIN baseline and TEST denominators."""
    from ..present_kimura.score import measure as kimura_measure

    family = CI_FAMILY_SIZE if ci_family_size is None else ci_family_size
    if type(family) is not int or family <= 0:
        raise ValueError('invalid interval family size')
    limits = group_limits(cipher)
    # Reuse Kimura's validated counts and stable BCE, but use this recipe's CI family.
    overall = kimura_measure(train, logits, test)
    rows = len(test)
    # The average over each plaintext's 64 bits is one [0, 1] observation.
    radius = sqrt(log(2 * family / .05) / (2 * rows))
    scores: dict[str, object] = {}
    bce: dict[str, float] = {}
    per_bit: dict[str, object] = {'rows': rows, 'train_rows': len(train)}
    groups: dict[str, dict[str, object]] = {
        name: {'start': start, 'stop': stop} for name, (start, stop) in limits.items()
    }
    for series in SERIES:
        entry = cast(Mapping[str, object], overall[series])
        hits = cast(list[int], entry['per_bit_correct'])
        center = cast(float, entry['accuracy'])
        bce[series] = cast(float, entry['bce'])
        scores[series] = {**{field: entry[field] for field in (*_COUNTS, *_RATES)},
                          'ci_lo': max(0., center - radius), 'ci_hi': min(1., center + radius)}
        per_bit[f'{series}_correct'] = hits
        for name, (start, stop) in limits.items():
            correct, total = sum(hits[start:stop]), rows * (stop - start)
            groups[name][series] = {
                'correct_bits': correct, 'total_bits': total, 'accuracy': correct / total,
            }
    train_ones = cast(list[int], train.sum(axis=0).tolist())
    per_bit.update(train_ones=train_ones,
                   majority=[int(2 * ones > len(train)) for ones in train_ones],
                   jeffreys_frequency=[(ones + .5) / (len(train) + 1) for ones in train_ones])
    scores.update(groups=groups, per_bit=per_bit, bce_gain=bce['constant'] - bce['model'])
    return scores


def finite_number(value: object) -> TypeGuard[int | float]:
    if type(value) is int or type(value) is float:
        try:
            return isfinite(value)
        except OverflowError:
            pass
    return False


def _valid_metrics(value: object) -> TypeGuard[Metrics]:
    if not isinstance(value, Mapping):
        return False
    fields = cast(Mapping[str, object], value)
    for field in _COUNTS:
        number = fields.get(field)
        if type(number) is not int or number < 0:
            return False
    for field in (*_RATES, 'ci_lo', 'ci_hi'):
        number = fields.get(field)
        if not finite_number(number) or number < 0 or (field != 'bce' and number > 1):
            return False
    metrics = cast(Metrics, fields)
    return (metrics['rows'] > 0 and metrics['total_bits'] == _WIDTH * metrics['rows']
            and metrics['correct_bits'] <= metrics['total_bits']
            and metrics['correct_blocks'] <= metrics['rows']
            and metrics['ci_lo'] <= metrics['accuracy'] <= metrics['ci_hi'])


def saved_test_score(value: object) -> tuple[Metrics, Metrics, int | float] | None:
    """Recognize a saved score pair and BCE gain without recomputing statistics."""
    if isinstance(value, Mapping):
        entry = cast(Mapping[str, object], value)
        model, constant, gain = entry.get('model'), entry.get('constant'), entry.get('bce_gain')
        if (_valid_metrics(model) and _valid_metrics(constant) and finite_number(gain)
                and model['rows'] == constant['rows']):
            return model, constant, gain
    return None


def aggregate(keys: Mapping[str, object]) -> dict[str, object]:
    """Apply both-key gates to the configured R4 slots."""
    if set(keys) != set(config.SLOTS):
        raise ValueError('expected scores for exactly the configured slots')
    by_cell: dict[tuple[str, int], dict[int, tuple[Metrics, int | float]]] = {}
    for slot in config.SLOTS:
        score = saved_test_score(keys[slot])
        if score is None:
            raise ValueError(f'incomplete score for {slot}')
        model, _, gain = score
        cipher, rounds, key = config.CELLS[slot]
        by_cell.setdefault((cipher, rounds), {})[key] = model, gain

    ciphers: dict[str, object] = {}
    for cipher in config.CIPHERS:
        round_results: dict[str, str] = {}
        for rounds in config.ROUNDS:
            pair = by_cell.get((cipher, rounds), {})
            if len(pair) != 2:
                raise ValueError(f'expected two distinct keys for {cipher} R{rounds}')
            if all(.49 <= model['ci_lo'] <= model['ci_hi'] <= .51 and gain <= .005
                   for model, gain in pair.values()):
                decision = 'NEAR_RANDOM'
            elif all(model['ci_lo'] > .51 and gain > 0 for model, gain in pair.values()):
                decision = 'PREDICTABLE'
            else:
                decision = 'INCONCLUSIVE'
            round_results[str(rounds)] = decision
        # Retain the saved schema. This field only describes the tested set.
        first = min((r for r in config.ROUNDS if round_results[str(r)] == 'NEAR_RANDOM'),
                    default=None)
        ciphers[cipher] = {'rounds': round_results, 'first_near_random_round': first}
    return {'tested_rounds': list(config.ROUNDS), 'ciphers': ciphers}
