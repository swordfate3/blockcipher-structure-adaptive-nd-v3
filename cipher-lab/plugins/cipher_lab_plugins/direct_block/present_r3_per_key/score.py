"""Per-key TEST metrics and equal-weight aggregation for the two fixed slots."""
from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import TYPE_CHECKING, TypeGuard, cast

from .config import SLOTS

if TYPE_CHECKING:
    from ..fit import Floats, Labels

SERIES = ('model', 'constant')
_RATES = ('accuracy', 'bce', 'block_accuracy')
_COUNTS = ('rows', 'correct_bits', 'total_bits', 'correct_blocks')

type Metrics = Mapping[str, int | float]


def measure(train_labels: Labels, logits: Floats, test_labels: Labels) -> dict[str, object]:
    """Use this key's TRAIN labels for the baseline and keep only the seven metrics."""
    from ..present_kimura.score import measure as kimura_measure

    scores = kimura_measure(train_labels, logits, test_labels)
    return {series: {field: cast(Metrics, scores[series])[field] for field in (*_COUNTS, *_RATES)}
            for series in SERIES}


def _valid_metrics(value: object) -> TypeGuard[Metrics]:
    if not isinstance(value, Mapping):
        return False
    fields = cast(Mapping[str, object], value)
    for field in _COUNTS:
        number = fields.get(field)
        if type(number) is not int or number < 0:
            return False
    for field in _RATES:
        number = fields.get(field)
        if not (type(number) is int or type(number) is float) or number < 0:
            return False
        try:
            if not isfinite(number) or (field != 'bce' and number > 1):
                return False
        except OverflowError:
            return False
    metrics = cast(Metrics, fields)
    return (metrics['correct_bits'] <= metrics['total_bits'] > 0
            and metrics['correct_blocks'] <= metrics['rows'] > 0)


def saved_series(value: object) -> tuple[Metrics, Metrics] | None:
    """Recognize a complete metric pair without recalculating any values."""
    if isinstance(value, Mapping):
        model, constant = (value.get(series) for series in SERIES)
        if _valid_metrics(model) and _valid_metrics(constant):
            return model, constant
    return None


def aggregate(per_key: Mapping[str, object]) -> dict[str, object]:
    """Average per-key rates, sum counts, and require scores for both slots."""
    if set(per_key) != set(SLOTS):
        raise ValueError('expected scores for exactly the two configured slots')
    keys = []
    for slot in SLOTS:
        entry = saved_series(per_key[slot])
        if entry is None:
            raise ValueError(f'incomplete score for {slot}')
        keys.append(entry)
    key_count = len(SLOTS)
    result: dict[str, object] = {'key_count': key_count}
    for index, series in enumerate(SERIES):
        entries = [entry[index] for entry in keys]
        result[series] = {
            **{field: sum(entry[field] / key_count for entry in entries) for field in _RATES},
            **{field: sum(entry[field] for entry in entries) for field in _COUNTS},
        }
    return result
