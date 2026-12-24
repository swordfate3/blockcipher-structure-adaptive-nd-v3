"""Constant calibration loss and pure aggregation of already-saved score columns.

Matrices use SPECK/SIMON/PRESENT rows and W/R/S columns. No sampling, model
calls, artifact reads, selection from TEST, or report rendering belongs here.
"""
from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor

from .config import EXPERTS, TASKS

_TASKS = tuple(t.cipher for t in TASKS)


def _constant_costs(costs: Tensor) -> Tensor:
    """Own an exact FP64 snapshot before validation or any caller callbacks."""
    if (not isinstance(costs, Tensor) or costs.layout != torch.strided
            or costs.shape != (3, 3) or costs.dtype != torch.float64):
        raise ValueError('CALIBRATION_COSTS')
    constant = costs.detach().clone()
    if not bool(torch.isfinite(constant).all()) or bool((constant < 0).any()):
        raise ValueError('CALIBRATION_COSTS')
    return constant


def calibration_objective(scores: Tensor, costs: Tensor) -> Tensor:
    """Equal-task expected BCE with exact FP64 costs; only scores receive gradients."""
    constant = _constant_costs(costs)
    if (not isinstance(scores, Tensor) or scores.layout != torch.strided
            or scores.shape != (3, 3) or not scores.is_floating_point()
            or scores.device != constant.device or not bool(torch.isfinite(scores).all())):
        raise ValueError('CALIBRATION_SCORES')
    return (scores.softmax(dim=1) * constant).sum(dim=1).mean()


def _matrix(matrix: dict[str, Any]) -> None:
    if type(matrix) is not dict or set(matrix) != set(_TASKS):
        raise ValueError('POLICY_MATRIX')
    for task in _TASKS:
        row = matrix[task]
        if type(row) is not dict or set(row) != set(EXPERTS):
            raise ValueError('POLICY_MATRIX')
        groups = []
        for expert in EXPERTS:
            value = row[expert]
            if (type(value) is not dict or set(value) != {'groups', 'bce', 'accuracy'}
                    or type(value['groups']) is not int or value['groups'] <= 0
                    or type(value['bce']) not in (int, float)
                    or not math.isfinite(value['bce']) or value['bce'] < 0
                    or type(value['accuracy']) not in (int, float)
                    or not math.isfinite(value['accuracy']) or not 0 <= value['accuracy'] <= 1):
                raise ValueError('POLICY_MATRIX')
            groups.append(value['groups'])
        if len(set(groups)) != 1:
            raise ValueError('POLICY_MATRIX')


def _choices(choices: dict[str, int]) -> None:
    if (type(choices) is not dict or set(choices) != set(_TASKS)
            or any(type(index) is not int or not 0 <= index < 3 for index in choices.values())):
        raise ValueError('POLICY_CHOICES')


def choose_policies(dev_scores: dict[str, Any], learned: dict[str, int]
                    ) -> dict[str, dict[str, int]]:
    """DEV-only choices; min/argmax ties always take the earliest W/R/S index."""
    _matrix(dev_scores)
    _choices(learned)
    best = min(range(3), key=lambda e: math.fsum(
        dev_scores[t][EXPERTS[e]]['bce'] for t in _TASKS) / 3)
    policies = {f'always_{e}': dict.fromkeys(_TASKS, i) for i, e in enumerate(EXPERTS)}
    policies.update(best_single=dict.fromkeys(_TASKS, best), fixed=dict(zip(_TASKS, range(3))),
        dev_lookup={t: min(range(3), key=lambda e: dev_scores[t][EXPERTS[e]]['bce'])
                    for t in _TASKS}, learned=dict(learned))
    return policies


def summarize_policies(matrix: dict[str, Any], policies: dict[str, dict[str, int]]
                       ) -> dict[str, Any]:
    """Aggregate DEV or TEST using frozen indices; never reselect from this matrix.

    Each policy returns choices, per-task metrics, macro_bce and macro_accuracy.
    equivalent_mappings groups identical complete mappings; equivalent_by_task
    groups same-column policies within each task. Both imply identical saved
    predictions, independent of coincidentally equal scalar metrics.
    """
    _matrix(matrix)
    if not policies or type(policies) is not dict:
        raise ValueError('POLICIES')
    result: dict[str, Any] = {}
    equivalence: dict[tuple[int, ...], list[str]] = {}
    for name, choices in policies.items():
        if type(name) is not str or not name:
            raise ValueError('POLICIES')
        _choices(choices)
        tasks = {t: deepcopy(matrix[t][EXPERTS[choices[t]]]) for t in _TASKS}
        result[name] = dict(choices=dict(choices), tasks=tasks,
            macro_bce=math.fsum(tasks[t]['bce'] for t in _TASKS) / 3,
            macro_accuracy=math.fsum(tasks[t]['accuracy'] for t in _TASKS) / 3)
        equivalence.setdefault(tuple(choices[t] for t in _TASKS), []).append(name)
    by_task = {}
    for task in _TASKS:
        groups: dict[int, list[str]] = {}
        for name, choices in policies.items():
            groups.setdefault(choices[task], []).append(name)
        by_task[task] = [names for names in groups.values() if len(names) > 1]
    return dict(policies=result, equivalent_by_task=by_task,
                equivalent_mappings=[names for names in equivalence.values() if len(names) > 1])
