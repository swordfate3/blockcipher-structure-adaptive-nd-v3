"""Fit each key from scratch, then score its own TEST after both strict reloads."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ..fit import (
    Best,
    FitSettings,
    Floats,
    Labels,
    assert_source,
    fit_final,
    reload_best,
    seeded_order,
)
from ..present_r3_key_control.training import _checked_counts
from ..present_r45_transfer.training import TransferEngine, _predict
from . import config

if TYPE_CHECKING:
    from ..present_r45_transfer.data import Panel


class _Panels(Protocol):
    @property
    def audit(self) -> dict[str, object]: ...

    def panel(self, slot: str, split: str) -> Panel: ...


def run(
    meter: Meter, store: RunStore, summary: dict[str, object], *,
    gate: Callable[[Meter], None], make_panels: Callable[[Meter], _Panels],
    make: Callable[[str, dict[str, object]], TransferEngine],
    measure: Callable[[Labels, Floats, Labels], dict[str, object]],
    aggregate: Callable[[Mapping[str, object]], dict[str, object]],
) -> None:
    arms: dict[str, dict[str, object]] = {}
    panel_ids: dict[str, dict[str, object]] = {}
    summary.update(arms=arms, panel_identities=panel_ids, active_slot=None, active_panel=None,
                   test_admitted=False)
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(config.TRAIN_ROWS, config.ORDER_SEED)

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})
        meter.check()

    def check_source() -> None:
        assert_source(store)
        meter.check()

    mark('KAT')
    check_source()
    _checked_counts(meter, config.counts())
    gate(meter)
    kat_counts = config.counts(kat=True)
    _checked_counts(meter, kat_counts)
    summary['public_kat'] = 'PASSED'

    mark('PANELS')
    check_source()
    panels = make_panels(meter)
    _checked_counts(meter, kat_counts)
    summary['data'] = {'audit': panels.audit}
    plaintext_ids: dict[str, str] = {}

    def panel(slot: str, split: str, expected: Counts) -> Panel:
        summary['active_panel'] = {'slot': slot, 'split': split}
        mark(f'{split.upper()}_LABELS')
        check_source()
        result = panels.panel(slot, split)
        _checked_counts(meter, expected)
        rows = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
        labels = result.labels
        if (len(result) != rows or labels.shape != (rows, config.WIDTH)
                or labels.dtype != np.uint8):
            raise ValueError('invalid per-key panel shape or dtype')
        plaintext = result.plaintext_sha256
        if plaintext_ids.setdefault(split, plaintext) != plaintext:
            raise ValueError('per-key plaintext order differs across slots')
        panel_ids.setdefault(slot, {}).update({
            f'{split}_rows': rows, f'{split}_plaintext_sha256': plaintext,
            f'{split}_label_sha256': result.label_sha256,
            f'{split}_panel_sha256': result.panel_sha256,
        })
        mark(f'{split.upper()}_LABELS_VERIFIED')
        return result

    train_labels: dict[str, Labels] = {}
    prepared: dict[str, tuple[TransferEngine, Best]] = {}
    for index, slot in enumerate(config.SLOTS):
        summary['active_slot'] = slot
        before = config.counts(index, kat=True, train_panels=index + 1)
        train = panel(slot, 'train', before)
        train_labels[slot] = train.labels
        arm: dict[str, object] = {
            'slot': slot, 'rounds': config.ROUNDS, 'variant': 'residual', 'arm': 'cold',
            'init_seed': config.INIT_SEED, 'epochs_completed': 0,
            'fit_attempted': False, 'fit_completed': False,
            'best_reloaded': False, 'test_activated': False,
        }
        arms[slot] = arm
        summary['active_panel'] = None
        mark('MODEL')
        check_source()
        engine = make(slot, arm)
        if any(engine is previous for previous, _ in prepared.values()):
            raise ValueError('per-key fits require independent engines')
        _checked_counts(meter, before)
        arm['fit_attempted'] = True
        mark('FIT')
        best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete per-key fit')
        _checked_counts(meter, config.counts(index + 1, kat=True, train_panels=index + 1))
        arm['fit_completed'] = True
        prepared[slot] = engine, best
        del train, engine
        mark('FIT_COMPLETE')

    slots = len(config.SLOTS)
    fitted = config.counts(slots, kat=True, train_panels=slots)
    for slot, (engine, best) in prepared.items():
        summary['active_slot'] = slot
        reload_best(engine, best, arms[slot], summary, settings.checkpoint_bytes, meter, store,
                    phase=phase)
        _checked_counts(meter, fitted)
    del engine
    if not all(arm['fit_completed'] is True and arm['best_reloaded'] is True
               for arm in arms.values()):
        raise ValueError('must complete and strictly restore both fits before TEST')

    keys: dict[str, object] = {}
    activated: dict[str, bool] = {}
    for index, slot in enumerate(config.SLOTS):
        summary['active_slot'] = slot
        mark('TEST_ACTIVATE')
        check_source()
        engine, _ = prepared.pop(slot)
        engine.activate()
        check_source()
        _checked_counts(meter, config.counts(slots, kat=True, train_panels=slots,
                                            test_panels=index, predictions=index))
        arms[slot]['test_activated'] = True
        if index == 0:
            summary['test_admitted'] = True
            mark('TEST_ADMITTED')

        test = panel(slot, 'test', config.counts(slots, kat=True, train_panels=slots,
                                                test_panels=index + 1, predictions=index))
        phase('TEST_FORWARD')
        check_source()
        logits = _predict(engine, test, meter, width=config.WIDTH, batch_size=settings.batch_size)
        del engine
        scored_counts = config.counts(slots, kat=True, train_panels=slots,
                                      test_panels=index + 1, predictions=index + 1)
        _checked_counts(meter, scored_counts)
        mark('TEST_SCORE')
        check_source()
        result = measure(train_labels.pop(slot), logits, test.labels)
        del logits, test
        check_source()
        counts = _checked_counts(meter, scored_counts)
        keys[slot] = result
        activated[slot] = arms[slot]['test_activated'] is True
        summary['test'] = {'keys': keys.copy(), 'activated': activated.copy()}
        summary['active_panel'] = None
        phase('TEST_SCORED')
        store.write_snapshot({'summary': summary, 'counts': counts})
        # The store's write-failure fallback preserves one committed evidence field.
        store._failure_evidence_key = 'test'
        meter.check()

    phase('FINALIZE')
    check_source()
    mean = aggregate(keys)
    check_source()
    counts = _checked_counts(meter, config.counts(slots, kat=True, train_panels=slots,
                                                  test_panels=slots, predictions=slots))
    terminal = {**summary, 'phase': 'COMPLETE',
                'test': {'keys': keys, 'activated': activated, 'mean': mean},
                'active_slot': None, 'active_panel': None,
                'work': config.work_summary(counts, arms)}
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
        device, arms=dict.fromkeys(config.SLOTS, (config.ROUNDS, 'cold')), method=config.METHOD,
        width=config.WIDTH, parameters_by_round={config.ROUNDS: config.PARAMETERS},
        optimizer_options=config.optimizer_options(), checkpoint_bytes=config.CHECKPOINT_BYTES,
        warm_source_sha256='',
        build_model=lambda _rounds, _prefix: model.build('present', 'routed', config.INIT_SEED,
                                                        residual=True),
    )
    run(meter, store, summary, gate=gate, make_panels=data.production,
        make=lambda slot, arm: make(slot, None, arm), measure=score.measure,
        aggregate=score.aggregate)
