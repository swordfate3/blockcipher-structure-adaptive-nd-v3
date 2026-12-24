"""Finite SPECK word-aligned capacity arm and saved-only report."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from html import escape
from typing import Any

import torch
from cipher_lab_plugins.innovation1.checkpoint import canonical
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet
from cipher_lab.training.steps import initialized_network

from .config import TASKS, Task
from .raw_capacity import CAPACITY_TOLERANCE_DENOMINATOR, EXECUTED_TARGET, within_tolerance

_MAX_HEAD_SHARE = .5
_INPUT_VIEW = 'word-aligned-4x32-pair-bits'


def _head_parameters(filters: int, head_hidden: int) -> int:
    return (32 * filters + 4) * head_hidden + 1


def _trunk_parameters(filters: int) -> int:
    # 1x1 stem over four word rows, plus six width-preserving 3-tap convolutions.
    # Each of the seven blocks adds one conv bias and two BN scalars per channel.
    return 18 * filters**2 + 25 * filters


def solve_word_capacity(target: int = EXECUTED_TARGET, max_head_share: float = _MAX_HEAD_SHARE
                        ) -> tuple[int, int]:
    """Rank feasible pairs by absolute parameter error, then filters, then head width."""
    if (type(target) is not int or target <= 0 or type(max_head_share) not in (int, float)
            or not 0 < max_head_share <= 1):
        raise ValueError('WORD_CAPACITY_SOLVED')
    numerator, denominator = max_head_share.as_integer_ratio()
    best: tuple[int, int, int] | None = None
    for filters in range(32, 513):
        trunk = _trunk_parameters(filters)
        for hidden in range(8, 513):
            head = _head_parameters(filters, hidden)
            total = trunk + head
            error = abs(total - target)
            if (error * CAPACITY_TOLERANCE_DENOMINATOR <= target
                    and head * denominator <= total * numerator):
                candidate = (error, filters, hidden)
                if best is None or candidate < best:
                    best = candidate
    if best is None:
        raise ValueError('WORD_CAPACITY_SOLVED')
    _, filters, hidden = best
    head = _head_parameters(filters, hidden)
    assert head * denominator <= (_trunk_parameters(filters) + head) * numerator
    return filters, hidden


def assemble_word(mode: str, task: Task
                  ) -> tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]:
    if mode != 'capacity' or task != TASKS[0]:
        raise ValueError('INVALID_WORD_CAPACITY_ARM')
    filters, head_hidden = solve_word_capacity()
    model = WordResNet(block_words=2, filters=filters, head_hidden=head_hidden)
    parameters = sum(p.numel() for p in model.parameters())
    head = _head_parameters(filters, head_hidden)
    if (parameters != _trunk_parameters(filters) + head
            or not within_tolerance(parameters) or 2 * head > parameters):
        raise ValueError('WORD_CAPACITY_PARAMETER_COUNT')
    graph = dict(
        architecture='word-capacity-resnet-v1', mode=mode, filters=filters,
        head_hidden=head_hidden, parameter_count=parameters, executed_parameter_count=parameters,
        input_view=_INPUT_VIEW, executed_target=EXECUTED_TARGET,
        capacity_tolerance=dict(numerator=1, denominator=CAPACITY_TOLERANCE_DENOMINATOR),
        fixed_buffers={},
        mutable_state={name: dict(shape=list(value.shape), dtype=str(value.dtype))
                       for name, value in model.state_dict().items()},
    )
    graph['sha256'] = sha256(canonical(graph).encode()).hexdigest()
    return model, model, graph


def initialize_arm(mode: str, task: Task, seed: int
                   ) -> tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]:
    assembled: list[tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]] = []

    def factory() -> nn.Module:
        result = assemble_word(mode, task)
        assembled.append(result)
        return result[0]

    with torch.device('cpu'):
        initialized_network(factory, seed)
    return assembled[0]


def render_word_capacity(saved: dict[str, Any]) -> dict[str, bytes]:
    summary = saved['summary']
    slot = 'SPECK-capacity-best'
    graph = summary.get('models', {}).get(slot, {})
    fit: dict[str, Any] = next(
        (item for item in summary.get('fits', []) if item['id'] == slot), {})
    selected = (fit.get('persisted_reload') or {}).get('epoch', 'UNKNOWN')
    test = summary.get('test', {}).get('SPECK')
    score = 'UNKNOWN' if test is None else f'{100 * test["accuracy"]:.10f}% / {test["bce"]:.12f}'
    reuse = summary.get('reuse', {})
    panel = reuse.get('source_run_id', 'UNKNOWN')
    report = (
        '# SPECK r7 word-aligned capacity control\n\n'
        f'- Status: {saved["status"]}\n- Graph: {graph.get("sha256", "UNKNOWN")}\n'
        f'- Executed parameters: {graph.get("executed_parameter_count", "UNKNOWN")}\n'
        f'- Input view: {graph.get("input_view", "UNKNOWN")}\n'
        f'- Panel source: {panel}\n'
        f'- Persisted selected epoch: {selected}\n- TEST ACC / BCE: {score}\n\n'
        'The SPECK64/128 r7 task shares the same pinned r7 TRAIN, DEV and TEST panels '
        'as the 85,025-parameter raw baseline. TEST was previously observed.\n\n'
        'The design preserves the 4×32 word geometry with zero public backsteps. '
        'The raw baseline allocates 77.4% of its parameters to the head. '
        'The 1,074,257-parameter arm allocates 29.8%. The comparison controls for '
        'parameter scale while changing the trunk/head allocation.\n'
    )
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>SPECK word capacity control</title><pre>' + escape(report) + '</pre></html>')
    source = {k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}
    return {'report.md': report.encode(), 'index.html': html.encode(),
            'source.json': canonical(dict(schema=1, **source)).encode()}
