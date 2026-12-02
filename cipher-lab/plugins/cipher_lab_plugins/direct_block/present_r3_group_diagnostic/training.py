"""One K01 fit with deferred TEST and online TRAIN group evidence."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from hashlib import sha256

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ..fit import (
    Engine,
    FitSettings,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from ..present64_frontier.data import Panel
from ..present_r3_key_control import config as parent
from ..present_r3_key_control.training import PanelSource
from ..present_r34_transfer.score import round3
from . import config

MakeEngine = Callable[[config.Trial, list[dict[str, object]]], Engine]


def _checked_counts(meter: Meter, expected: Counts) -> dict[str, object]:
    actual = meter.snapshot()
    if any(actual[f'{status}_{kind}'] != value for kind, value in expected.items()
           for status in ('attempted', 'completed')):
        raise ValueError('group diagnostic count mismatch')
    return actual


def run(meter: Meter, store: RunStore, summary: dict[str, object], *, trial: config.Trial,
        settings: FitSettings, train_pin: config.PanelPin, test_pin: config.PanelPin,
        gate: Callable[[Meter], None], preflight: Callable[[Meter, dict[str, object]], None],
        make_panels: Callable[[Meter], PanelSource], make: MakeEngine) -> None:
    arms: dict[str, dict[str, object]] = {}
    replay: dict[str, object] = {'status': 'NOT_STARTED'}
    slot = trial.slot
    summary.update(method=config.METHOD, parent_run_id=config.PARENT_RUN_ID,
                   key_batch_id=parent.KEY_BATCH_ID, key_batch_sha256=parent.KEY_BATCH_SHA256,
                   retry_count=0, active_slot=None, arms=arms, preflight=replay)

    def phase(name: str) -> None:
        summary['phase'] = name

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        assert_source(store)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})

    mark('KAT')
    _checked_counts(meter, config.counts())
    gate(meter)
    real_blocks = parent.KAT_BLOCKS
    kat_counts = config.counts(real_blocks=real_blocks)
    _checked_counts(meter, kat_counts)
    summary['public_kat'] = 'PASSED'

    mark('PREFLIGHT')
    preflight(meter, replay)
    if any(type(replay.get(key)) is not type(value) or replay[key] != value
           for key, value in config.PREFLIGHT.items()):
        raise ValueError('invalid deterministic replay evidence')
    _checked_counts(meter, kat_counts)

    mark('PANELS')
    metadata, load, verify_key = make_panels(meter)
    _checked_counts(meter, kat_counts)
    if metadata != config.panel_metadata():
        raise ValueError('invalid frozen plaintext panel identity')
    summary['panel'] = metadata

    def panel(split: str, pin: config.PanelPin, expected: Counts) -> Panel:
        mark(f'{split.upper()}_LABELS')
        result = load(config.KEY_ID, split)
        _checked_counts(meter, expected)
        if len(result) != pin.rows or result.labels.shape != (pin.rows, parent.WIDTH):
            raise ValueError('invalid group diagnostic panel shape')
        digest = sha256(result.labels.data).hexdigest()
        if digest != pin.label_sha256 or result.digest() != pin.panel_sha256:
            raise ValueError('K01 panel does not match prior receipt')
        return result

    real_blocks += train_pin.rows
    train = panel('train', train_pin, config.counts(real_blocks=real_blocks))
    group_curve: list[dict[str, object]] = []
    arm: dict[str, object] = {
        'slot': slot, 'key_id': config.KEY_ID, 'init_seed': trial.seed,
        'key_batch_id': parent.KEY_BATCH_ID, 'key_batch_sha256': parent.KEY_BATCH_SHA256,
        'train_label_sha256': train_pin.label_sha256, 'train_panel_sha256': train_pin.panel_sha256,
        'train_plaintext_sha256': metadata['train_sha256'], 'key_verification': 'NOT_STARTED',
        'epochs_completed': 0, 'best_reloaded': False, 'group_train': group_curve,
    }
    arms[slot] = arm
    summary['active_slot'] = slot
    mark('VERIFY_KEY')
    verify_key(config.KEY_ID)
    arm['key_verification'] = 'PASSED'
    mark('MODEL')
    engine = make(trial, group_curve)
    arm['wiring_sha'] = config.WIRING_SHA256
    mark('FIT')
    best = fit_final(train, engine, seeded_order(len(train), parent.ORDER_SEED), slot, arm,
                     summary, settings, meter, store, phase=phase)
    updates = settings.epochs * ((len(train) + settings.batch_size - 1) // settings.batch_size)
    forwards = settings.epochs * len(train)
    _checked_counts(meter, config.counts(real_blocks=real_blocks, updates=updates,
                                         forwards=forwards))
    if (best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs
            or len(group_curve) != settings.epochs
            or any(point.get('epoch') != epoch or point.get('rows') != len(train)
                   for epoch, point in enumerate(group_curve, 1))):
        raise ValueError('incomplete final fit or group curve')
    reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store, phase=phase)

    real_blocks += test_pin.rows
    test = panel('test', test_pin, config.counts(real_blocks=real_blocks, updates=updates,
                                                forwards=forwards))
    arm.update(test_label_sha256=test_pin.label_sha256, test_panel_sha256=test_pin.panel_sha256,
               test_plaintext_sha256=metadata['test_sha256'])
    mark('TEST_FORWARD')
    logits = np.empty((len(test), parent.WIDTH), dtype=np.float32)
    for at in batch_indices(len(test), settings.batch_size):
        meter.check()
        x, y = test.batch(at)
        if len(x) != len(at) or y.shape != (len(at), parent.WIDTH):
            raise ValueError('invalid group diagnostic TEST batch shape')
        logits[at] = predict_batch(engine, x, y, meter)
    totals = config.counts(real_blocks=real_blocks, updates=updates, forwards=forwards + len(test))
    _checked_counts(meter, totals)
    logits.setflags(write=False)
    summary['active_slot'] = None
    mark('TEST_SCORE')
    scores = round3(train.labels, logits, test.labels)
    phase('FINALIZE')
    assert_source(store)
    meter.check()
    terminal = {**summary, 'phase': 'COMPLETE',
                'test': {'model': scores['pretrain'], 'constant': scores['constant']}}
    store.finalize({'summary': terminal, 'status': 'SUCCEEDED',
                    'counts': _checked_counts(meter, totals)})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object],
               trial: config.Trial) -> None:
    import torch

    from ..present64_frontier.data import gate
    from ..present_r3_key_control import data, runtime
    from ..routed_lstm.geometry import wiring_sha
    from . import observe

    meter.check()
    assert_source(store)
    meter.check()
    device = torch.device(parent.GPU_DEVICE)
    summary['runtime'] = runtime.configure(device)
    meter.check()

    def make(spec: config.Trial, curve: list[dict[str, object]]) -> Engine:
        if wiring_sha('present', 'routed') != config.WIRING_SHA256:
            raise ValueError('wiring does not match prior K01 receipt')
        engine = runtime.make_engine(device, spec.seed, f'{config.METHOD}/{spec.slot}')
        return observe.wrap(engine, config.TRAIN.rows, curve)

    settings = FitSettings(parent.EPOCHS, parent.BATCH_SIZE, parent.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    run(meter, store, summary, trial=trial, settings=settings, train_pin=config.TRAIN,
        test_pin=config.TEST, gate=gate, preflight=partial(runtime.preflight, device=device),
        make_panels=data.production, make=make)
