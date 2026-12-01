"""Fit the four frozen key/seed arms and admit TEST only after durable reloads."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from hashlib import sha256
from typing import cast

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ..fit import (
    Best,
    Engine,
    FitSettings,
    Floats,
    Labels,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from ..present64_frontier.data import Panel
from . import config

PanelSource = tuple[dict[str, object], Callable[[str, str], Panel], Callable[[str], None]]
MakeEngine = Callable[[str, int, dict[str, object]], Engine]
Measure = Callable[[Mapping[str, Labels], Mapping[str, Floats], Mapping[str, Labels]],
                   dict[str, object]]


def _checked_counts(meter: Meter, expected: Counts) -> dict[str, object]:
    actual = meter.snapshot()
    if any(actual[f'{status}_{kind}'] != value for kind, value in expected.items()
           for status in ('attempted', 'completed')):
        raise ValueError('key control count mismatch')
    return actual


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], preflight: Callable[[Meter, dict[str, object]], None],
        make_panels: Callable[[Meter], PanelSource], make: MakeEngine, measure: Measure) -> None:
    arms: dict[str, dict[str, object]] = {}
    replay: dict[str, object] = {'status': 'NOT_STARTED'}
    summary.update(method=config.METHOD, key_batch_id=config.KEY_BATCH_ID,
                   key_batch_sha256=config.KEY_BATCH_SHA256, retry_count=0,
                   active_slot=None, arms=arms, preflight=replay)
    store._failure_evidence_key = 'arms'
    store._failure_counts_supplier = meter.snapshot
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(config.TRAIN_ROWS, config.ORDER_SEED)

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})

    def wall() -> float:
        return cast(float, meter.snapshot()['wall_elapsed_seconds'])

    mark('KAT')
    assert_source(store)
    _checked_counts(meter, config.counts())
    meter.check()
    gate(meter)
    kat_counts = config.counts(kat=True)
    _checked_counts(meter, kat_counts)
    summary['public_kat'] = 'PASSED'

    mark('PREFLIGHT')
    assert_source(store)
    meter.check()
    preflight(meter, replay)
    if replay['status'] != 'PASSED':
        raise ValueError('deterministic preflight did not pass')
    _checked_counts(meter, kat_counts)

    mark('PANELS')
    assert_source(store)
    meter.check()
    panel_metadata, load, verify_key = make_panels(meter)
    _checked_counts(meter, kat_counts)
    summary['panel'] = panel_metadata

    def panel(key_id: str, split: str, expected: Counts) -> Panel:
        summary['active_slot'] = None
        mark('TRAIN_LABELS' if split == 'train' else 'TEST_LABELS')
        assert_source(store)
        meter.check()
        result = load(key_id, split)
        rows = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
        if len(result) != rows or result.labels.shape != (rows, config.WIDTH):
            raise ValueError('invalid key control panel shape')
        _checked_counts(meter, expected)
        return result

    trains: dict[str, Panel] = {}
    identities: dict[str, dict[str, object]] = {}
    prepared: dict[str, tuple[Engine, Best]] = {}
    for fits, slot in enumerate(config.SLOTS):
        key_id, seed = config.ARMS[slot]
        if key_id not in trains:
            trains[key_id] = train = panel(key_id, 'train', config.counts(
                fits, kat=True, train_panels=len(trains) + 1))
            identities[key_id] = {
                'train_label_sha256': sha256(train.labels.data).hexdigest(),
                'train_panel_sha256': train.digest(),
                'train_plaintext_sha256': panel_metadata['train_sha256'],
            }
        train = trains[key_id]
        arm: dict[str, object] = {
            'slot': slot, 'key_id': key_id, 'init_seed': seed,
            'key_batch_id': config.KEY_BATCH_ID, 'key_batch_sha256': config.KEY_BATCH_SHA256,
            **identities[key_id], 'key_verification': 'NOT_STARTED',
            'epochs_completed': 0, 'best_reloaded': False,
        }
        arms[slot] = arm
        summary['active_slot'] = slot
        mark('VERIFY_KEY')
        assert_source(store)
        meter.check()
        verify_key(key_id)
        arm['key_verification'] = 'PASSED'
        mark('MODEL')
        before = _checked_counts(meter, config.counts(fits, kat=True, train_panels=len(trains)))
        started = wall()
        engine = make(slot, seed, arm)
        mark('FIT')
        best = fit_final(train, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete final fit')
        expected = config.counts(fits + 1, kat=True, train_panels=len(trains))
        actual = _checked_counts(meter, expected)
        keys = (f'{status}_{kind}' for kind in expected for status in ('attempted', 'completed'))
        arm.update(prepared_wall_seconds=wall() - started,
                   prepared_counts={key: cast(int, actual[key]) - cast(int, before[key])
                                    for key in keys})
        prepared[slot] = engine, best
        mark('ARM_PREPARED')

    for slot, (engine, best) in prepared.items():
        summary['active_slot'] = slot
        meter.check()
        started = wall()
        reload_best(engine, best, arms[slot], summary, settings.checkpoint_bytes, meter, store,
                    phase=phase)
        meter.check()
        arms[slot]['reload_wall_seconds'] = wall() - started

    def totals(*, test_panels: int, predictions: int = 0) -> Counts:
        return config.counts(len(config.SLOTS), kat=True, train_panels=2,
                             test_panels=test_panels, predictions=predictions)

    tests: dict[str, Panel] = {}
    for i, key_id in enumerate(trains, 1):
        tests[key_id] = panel(key_id, 'test', totals(test_panels=i))
    test_labels = {key_id: test.labels for key_id, test in tests.items()}
    test_identities = {key_id: {'test_label_sha256': sha256(test_labels[key_id].data).hexdigest(),
                                'test_panel_sha256': test.digest()}
                       for key_id, test in tests.items()}
    logits: dict[str, Floats] = {}
    for i, (slot, (engine, _)) in enumerate(prepared.items(), 1):
        summary['active_slot'] = slot
        mark('TEST_FORWARD')
        started = wall()
        key_id, _seed = config.ARMS[slot]
        test = tests[key_id]
        output = np.empty((len(test), config.WIDTH), dtype=np.float32)
        for at in batch_indices(len(test), settings.batch_size):
            meter.check()
            x, y = test.batch(at)
            if len(x) != len(at) or y.shape != (len(at), config.WIDTH):
                raise ValueError('invalid key control TEST batch shape')
            output[at] = predict_batch(engine, x, y, meter)
        meter.check()
        _checked_counts(meter, totals(test_panels=2, predictions=i))
        output.setflags(write=False)
        logits[slot] = output
        arms[slot].update(test_wall_seconds=wall() - started, **test_identities[key_id])

    summary['active_slot'] = None
    mark('TEST_SCORE')
    assert_source(store)
    meter.check()
    train_labels = {key_id: train.labels for key_id, train in trains.items()}
    result = measure(train_labels, logits, test_labels)
    phase('FINALIZE')
    assert_source(store)
    meter.check()
    terminal = {**summary, 'phase': 'COMPLETE', 'test': result}
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal,
                    'counts': _checked_counts(meter, totals(test_panels=2, predictions=4))})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..present64_frontier.data import gate
    from ..routed_lstm.geometry import wiring_sha
    from . import data, runtime, score

    summary['phase'] = 'RUNTIME'
    meter.check()
    assert_source(store)
    meter.check()
    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = runtime.configure(device)
    meter.check()

    def make(slot: str, seed: int, arm: dict[str, object]) -> Engine:
        arm['wiring_sha'] = wiring_sha('present', 'routed')
        return runtime.make_engine(device, seed, f'{config.METHOD}/{slot}')

    run(meter, store, summary, gate=gate, preflight=partial(runtime.preflight, device=device),
        make_panels=data.production, make=make, measure=score.measure)
