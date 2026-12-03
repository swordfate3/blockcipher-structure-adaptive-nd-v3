"""Score the R6 transfer pair, TRAIN baseline, and preregistered boundary."""
from __future__ import annotations

from collections.abc import Mapping
from math import log, sqrt
from typing import cast

from ..fit import Floats, Labels
from ..present_r34_transfer.score import _model
from ..present_r45_transfer.score import _constant
from ..routed_lstm.score import _paired, _validate_labels
from . import config


def measure(train: Labels, logits: Mapping[str, Floats], test: Labels) -> dict[str, object]:
    """Measure one absolute TEST panel and save all inputs to the boundary decision."""
    if set(logits) != set(config.SLOTS):
        raise ValueError('expected exactly the R6 warm and cold logit pair')
    warm, cold = config.SLOTS
    _validate_labels(train, config.WIDTH)
    models = {slot: _model(logits[slot], test) for slot in config.SLOTS}
    constant = _constant(train, test)
    entries: dict[str, dict[str, object]] = {
        **{slot: dict(model) for slot, model in models.items()}, 'constant': constant,
    }

    # Equal-width rows make the aggregate bit accuracy the mean of row accuracies.
    # Their range is [0,1]. The paired difference has twice that range.
    n = len(test)
    radius = sqrt(log(2 * config.CI_FAMILY / config.ALPHA) / (2 * n))
    for entry in entries.values():
        accuracy = cast(float, entry['accuracy'])
        entry.update(ci_lo=max(0., accuracy - radius), ci_hi=min(1., accuracy + radius))
    positive = test != 0
    overall = _paired((logits[warm] >= 0) == positive, (logits[cold] >= 0) == positive, 2 * radius)

    baseline_bce = cast(float, constant['bce'])
    gains = {slot: baseline_bce - model['bce'] for slot, model in models.items()}
    predictable_by_slot = {
        slot: (cast(float, entries[slot]['ci_lo']) > config.EQUIV_HIGH
               and model['bce'] < baseline_bce)
        for slot, model in models.items()
    }
    interval_in_band = {
        name: (cast(float, entry['ci_lo']) >= config.EQUIV_LOW
               and cast(float, entry['ci_hi']) <= config.EQUIV_HIGH)
        for name, entry in entries.items()
    }
    bce_gain_within_limit = {slot: gain <= config.MAX_BCE_GAIN for slot, gain in gains.items()}
    if any(predictable_by_slot.values()):
        decision = 'PREDICTABLE'
    elif all(interval_in_band.values()) and all(bce_gain_within_limit.values()):
        decision = 'NEAR_RANDOM'
    else:
        decision = 'INCONCLUSIVE'
    return {
        **entries,
        'paired': {'warm-cold': {
            'overall': overall, 'bce_difference': models[warm]['bce'] - models[cold]['bce'],
        }},
        'boundary': {
            'decision': decision, 'test_rows': n, 'alpha': config.ALPHA,
            'ci_family': config.CI_FAMILY,
            'absolute_radius': radius, 'paired_radius': 2 * radius,
            'equiv_low': config.EQUIV_LOW, 'equiv_high': config.EQUIV_HIGH,
            'max_bce_gain': config.MAX_BCE_GAIN, 'bce_gain_point_estimates': gains,
            'predictable_by_slot': predictable_by_slot, 'interval_in_band': interval_in_band,
            'bce_gain_within_limit': bce_gain_within_limit,
        },
    }
