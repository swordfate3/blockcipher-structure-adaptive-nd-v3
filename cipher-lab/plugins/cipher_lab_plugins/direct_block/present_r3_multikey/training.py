"""Fit once on the mixed TRAIN panel and admit one shared TEST forward pass."""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Protocol

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..fit import (
    FitSettings,
    Floats,
    Labels,
    assert_source,
    batch_indices,
    fit_final,
    reload_best,
    seeded_order,
)
from ..present64_frontier.data import Words, _binary
from ..present_r3_key_control.training import _checked_counts
from . import config

if TYPE_CHECKING:
    from ..present_r45_transfer.data import Panel
    from ..present_r45_transfer.training import TransferEngine


class _Panels(Protocol):
    @property
    def train(self) -> Panel: ...

    @property
    def test_points(self) -> Words: ...

    @property
    def audit(self) -> dict[str, object]: ...

    def test(self) -> Iterator[tuple[str, Labels]]: ...


def _predict(engine: TransferEngine, points: Words, meter: Meter) -> Floats:
    rows, width = config.TEST_ROWS, config.WIDTH
    if type(points) is not np.ndarray or points.dtype != np.uint64 or points.shape != (rows,):
        raise ValueError('invalid TEST plaintext shape or dtype')
    logits = np.empty((rows, width), dtype=np.float32)
    for at in batch_indices(rows, config.BATCH_SIZE):
        meter.check()
        inputs = _binary(points[at]).astype(np.float32)
        meter.reserve('forward_rows', len(at))
        result = engine.predict(inputs)
        if (type(result) is not np.ndarray or result.dtype != np.float32
                or result.shape != inputs.shape or not np.isfinite(result).all()):
            raise ValueError('invalid TEST logits')
        meter.complete('forward_rows', len(at))
        logits[at] = result
    logits.setflags(write=False)
    return logits


def run(
    meter: Meter, store: RunStore, summary: dict[str, object], *,
    gate: Callable[[Meter], None], make_panels: Callable[[Meter], _Panels],
    make: Callable[[dict[str, object]], TransferEngine],
    measure: Callable[[Labels, Floats, Iterator[tuple[str, Labels]]], dict[str, object]],
) -> None:
    slot = config.SLOT
    summary.update(active_slot=None, active_panel=None)

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})
        meter.check()

    mark('KAT')
    assert_source(store)
    _checked_counts(meter, config.counts())
    gate(meter)
    _checked_counts(meter, config.counts(kat=True))
    summary['public_kat'] = 'PASSED'

    summary['active_panel'] = 'train'
    mark('TRAIN_LABELS')
    assert_source(store)
    panels = make_panels(meter)
    _checked_counts(meter, config.counts(kat=True, train=True))
    train = panels.train
    train_labels = train.labels
    if (len(train) != config.TRAIN_ROWS or train_labels.dtype != np.uint8
            or train_labels.shape != (config.TRAIN_ROWS, config.WIDTH)):
        raise ValueError('invalid TRAIN panel shape or dtype')
    summary['data'] = {'audit': panels.audit, 'train': {
        'rows': len(train), 'plaintext_sha256': train.plaintext_sha256,
        'label_sha256': train.label_sha256, 'panel_sha256': train.panel_sha256,
    }}
    arm: dict[str, object] = {
        'slot': slot, 'rounds': config.ROUNDS, 'variant': 'residual', 'init_seed': config.INIT_SEED,
        'epochs_completed': 0, 'fit_attempted': False, 'fit_completed': False,
        'best_reloaded': False, 'test_activated': False,
    }
    arms = {slot: arm}
    summary.update(arms=arms, active_slot=slot, active_panel=None)
    mark('MODEL')
    assert_source(store)
    engine = make(arm)
    _checked_counts(meter, config.counts(kat=True, train=True))
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(config.TRAIN_ROWS, config.ORDER_SEED)
    arm['fit_attempted'] = True
    mark('FIT')
    best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store, phase=phase)
    if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
        raise ValueError('incomplete mixed-key fit')
    fitted_counts = config.counts(kat=True, train=True, fit=True)
    _checked_counts(meter, fitted_counts)
    arm['fit_completed'] = True
    mark('FIT_COMPLETE')
    reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store, phase=phase)
    if arm['best_reloaded'] is not True:
        raise ValueError('strict checkpoint restore required')

    mark('TEST_ACTIVATE')
    assert_source(store)
    engine.activate()
    assert_source(store)
    _checked_counts(meter, fitted_counts)
    # Commit both admission flags in the same snapshot before any TEST access.
    arm['test_activated'] = True
    summary['test_admitted'] = True
    mark('TEST_ADMITTED')

    phase('TEST_FORWARD')
    assert_source(store)
    logits = _predict(engine, panels.test_points, meter)
    _checked_counts(meter, config.counts(kat=True, train=True, fit=True, prediction=True))
    keys = config.TRAIN_IDS + config.HOLDOUT_IDS
    exhausted = False

    def tests() -> Iterator[tuple[str, Labels]]:
        nonlocal exhausted
        for index, (wanted, (key, labels)) in enumerate(zip(keys, panels.test(), strict=True), 1):
            meter.check()
            if (key != wanted or type(labels) is not np.ndarray or labels.dtype != np.uint8
                    or labels.shape != (config.TEST_ROWS, config.WIDTH)):
                raise ValueError('invalid TEST label panel')
            _checked_counts(meter, config.counts(kat=True, train=True, fit=True, prediction=True,
                                                 test_keys=index))
            yield key, labels
        exhausted = True

    summary['active_panel'] = 'test'
    mark('TEST_SCORE')
    assert_source(store)
    test = measure(train_labels, logits, tests())
    if not exhausted:
        raise ValueError('incomplete TEST label stream')
    phase('FINALIZE')
    assert_source(store)
    counts = _checked_counts(meter, config.counts(kat=True, train=True, fit=True, prediction=True,
                                                 test_keys=len(keys)))
    terminal = {**summary, 'phase': 'COMPLETE', 'test': test, 'active_slot': None,
                'active_panel': None, 'work': config.work_summary(counts, arms)}
    meter.check()
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal, 'counts': counts})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..present64_frontier.data import gate
    from ..present_r3_key_control.runtime import configure
    from ..present_r45_transfer.runtime import _engine_factory
    from ..routed_lstm import model
    from . import data, score

    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = configure(device)
    make = _engine_factory(
        device, arms={config.SLOT: (config.ROUNDS, 'cold')}, method=config.METHOD,
        width=config.WIDTH, parameters_by_round={config.ROUNDS: config.PARAMETERS},
        optimizer_options=config.optimizer_options(), checkpoint_bytes=config.CHECKPOINT_BYTES,
        warm_source_sha256='',
        build_model=lambda _rounds, _prefix: model.build('present', 'routed', config.INIT_SEED,
                                                        residual=True),
    )
    run(meter, store, summary, gate=gate, make_panels=data.production,
        make=lambda arm: make(config.SLOT, None, arm), measure=score.measure)
