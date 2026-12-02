"""Score supplied TEST logits, using the fixed paired decision rule."""
from collections.abc import Mapping
from math import isfinite
from typing import TypedDict

from ..present_r34_transfer.score import _constant, _model
from ..routed_lstm.score import Labels, Logits, _ArmScore
from . import config


class Verdict(TypedDict):
    outcome: str
    baseline_reproduced: bool
    baseline_mismatches: list[str]
    arm_status: dict[str, str]
    rescued: list[str]
    regressions: list[str]
    passed_fraction: dict[str, float]


class Difference(TypedDict):
    accuracy_difference: float
    bce_difference: float


class Score(TypedDict):
    arms: dict[str, _ArmScore]
    constant: dict[str, _ArmScore]
    paired: dict[str, Difference]
    verdict: Verdict


def verdict(train: Mapping[str, float], test: Mapping[str, tuple[float, float]]) -> Verdict:
    if set(train) != set(test) or set(train) != set(config.SLOTS):
        raise ValueError('the decision rule requires all eight arms')
    statuses = {}
    lo = config.STALL_CENTER - config.STALL_RADIUS
    hi = config.STALL_CENTER + config.STALL_RADIUS
    for slot in config.SLOTS:
        train_bce = train[slot]
        accuracy, test_bce = test[slot]
        if not (isfinite(train_bce) and train_bce >= 0 and isfinite(test_bce) and test_bce >= 0
                and 0 <= accuracy <= 1):
            raise ValueError('invalid decision metrics')
        if train_bce <= config.PASS_BCE and test_bce <= config.PASS_BCE:
            status = 'PASS' if accuracy >= config.PASS_ACC else 'OTHER'
        elif (lo <= train_bce <= hi and lo <= test_bce <= hi
              and config.STALL_ACC[0] <= accuracy <= config.STALL_ACC[1]):
            status = 'STALLED'
        else:
            status = 'OTHER'
        statuses[slot] = status
    mismatches, rescued, regressions = [], [], []
    for pair in config.PAIRS:
        original, residual = statuses[f'{pair}-original'], statuses[f'{pair}-residual']
        historical_pass = pair in config.HISTORICAL_PASS
        if original != ('PASS' if historical_pass else 'STALLED'):
            mismatches.append(f'{pair}-original')
        if historical_pass and residual != 'PASS':
            regressions.append(pair)
        if not historical_pass and original == 'STALLED' and residual == 'PASS':
            rescued.append(pair)
    outcome = ('UNDETERMINED' if mismatches else 'REGRESSION' if regressions else
               ('NO_IMPROVEMENT', 'PARTIAL_IMPROVEMENT', 'RESCUED')[len(rescued)])
    return Verdict(outcome=outcome, baseline_reproduced=not mismatches, arm_status=statuses,
                   baseline_mismatches=mismatches, rescued=rescued, regressions=regressions,
                   passed_fraction={variant: sum(statuses[f'{pair}-{variant}'] == 'PASS'
                                                 for pair in config.PAIRS) / len(config.PAIRS)
                                    for variant in config.VARIANTS})


def measure(train: Mapping[str, Labels], logits: Mapping[str, Logits], test: Mapping[str, Labels],
            final_train_bce: Mapping[str, float]) -> Score:
    if (set(train) != set(config.KEYS) or set(test) != set(train)
            or set(logits) != set(config.SLOTS)):
        raise ValueError('invalid score panel matrix')
    results = {slot: _model(logits[slot], test[key]) for slot, (key, _, _) in config.ARMS.items()}
    paired: dict[str, Difference] = {}
    for pair in config.PAIRS:
        original, residual = results[f'{pair}-original'], results[f'{pair}-residual']
        paired[pair] = Difference(accuracy_difference=residual['accuracy'] - original['accuracy'],
                                  bce_difference=residual['bce'] - original['bce'])
    constant = {key: _constant(train[key], test[key]) for key in config.KEYS}
    return Score(arms=results, constant=constant, paired=paired, verdict=verdict(final_train_bce, {
        slot: (arm['accuracy'], arm['bce']) for slot, arm in results.items()}))
