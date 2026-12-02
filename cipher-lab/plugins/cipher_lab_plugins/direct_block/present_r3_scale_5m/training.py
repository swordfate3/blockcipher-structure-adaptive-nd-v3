"""Fit one expanded K01 arm using fixed windows and defer TEST until reload."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from hashlib import sha256

import numpy as np

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..fit import (
    Engine,
    FitSettings,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
)
from ..present64_frontier.data import Panel
from ..present_r3_group_diagnostic.training import MakeEngine, _checked_counts
from ..present_r3_key_control import config as parent
from ..present_r3_key_control.training import PanelSource
from ..present_r34_transfer.score import round3
from . import config


def _panel_identity(panel: Panel, rows: int) -> config.PanelPin:
    if len(panel) != rows or panel.labels.shape != (rows, parent.WIDTH):
        raise ValueError('invalid scale-5m panel shape')
    return config.PanelPin(rows, sha256(panel.labels).hexdigest(), panel.digest())


def _train_prefix(train: Panel, meter: Meter) -> config.PanelPin:
    pin = config.TRAIN_PREFIX
    if not 0 < pin.rows <= len(train):
        raise ValueError('invalid TRAIN prefix size')
    labels = train.labels[:pin.rows]
    # Panel.digest hashes big-endian plaintext octets before the unpacked labels.
    digest = sha256()
    for indices in batch_indices(pin.rows, 65_536):
        meter.check()
        inputs, _ = train.batch(indices)
        digest.update(np.packbits(inputs.astype(np.uint8), axis=1))
    digest.update(labels)
    actual = config.PanelPin(pin.rows, sha256(labels).hexdigest(), digest.hexdigest())
    if actual != pin:
        raise ValueError('K01 TRAIN prefix does not match prior receipt')
    return actual


def run(meter: Meter, store: RunStore, summary: dict[str, object], *, trial: config.Trial,
        gate: Callable[[Meter], None], preflight: Callable[[Meter, dict[str, object]], None],
        make_panels: Callable[[Meter], PanelSource], make: MakeEngine) -> None:
    from .schedule import WindowPanel

    window_rows = config.WINDOW_ROWS
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, parent.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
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
    kat_counts = config.counts(real_blocks=parent.KAT_BLOCKS)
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
    expected = config.panel_metadata()
    if metadata.keys() != expected.keys() or any(
        type(metadata[key]) is not type(value) or metadata[key] != value
        for key, value in expected.items()
    ):
        raise ValueError('invalid frozen plaintext panel identity')
    summary['panel'] = metadata

    mark('TRAIN_LABELS')
    train = load(config.KEY_ID, 'train')
    real_blocks = parent.KAT_BLOCKS + config.TRAIN_ROWS
    _checked_counts(meter, config.counts(real_blocks=real_blocks))
    train_identity = _panel_identity(train, config.TRAIN_ROWS)
    prefix_identity = _train_prefix(train, meter)
    group_curve: list[dict[str, object]] = []
    arm: dict[str, object] = {
        'slot': slot, 'key_id': config.KEY_ID, 'init_seed': trial.seed,
        'key_batch_id': parent.KEY_BATCH_ID, 'key_batch_sha256': parent.KEY_BATCH_SHA256,
        'train_label_sha256': train_identity.label_sha256,
        'train_panel_sha256': train_identity.panel_sha256,
        'train_prefix_label_sha256': prefix_identity.label_sha256,
        'train_prefix_panel_sha256': prefix_identity.panel_sha256,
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
    window = WindowPanel(train, window_rows, config.ORDER_SEED)
    best = fit_final(window, engine, window.order, slot, arm, summary, settings, meter, store,
                     phase=phase)
    updates = settings.epochs * ((window_rows + settings.batch_size - 1) // settings.batch_size)
    forwards = settings.epochs * window_rows
    _checked_counts(meter, config.counts(real_blocks=real_blocks, updates=updates,
                                         forwards=forwards))
    if (best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs
            or len(group_curve) != settings.epochs
            or any(point.get('epoch') != epoch or point.get('rows') != window_rows
                   for epoch, point in enumerate(group_curve, 1))):
        raise ValueError('incomplete final fit or group curve')
    reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store, phase=phase)

    mark('TEST_LABELS')
    test = load(config.KEY_ID, 'test')
    real_blocks += config.TEST.rows
    _checked_counts(meter, config.counts(real_blocks=real_blocks, updates=updates,
                                         forwards=forwards))
    if _panel_identity(test, config.TEST.rows) != config.TEST:
        raise ValueError('K01 TEST does not match prior receipt')
    arm.update(test_label_sha256=config.TEST.label_sha256,
               test_panel_sha256=config.TEST.panel_sha256,
               test_plaintext_sha256=metadata['test_sha256'])
    mark('TEST_FORWARD')
    logits = np.empty((len(test), parent.WIDTH), dtype=np.float32)
    for at in batch_indices(len(test), settings.batch_size):
        meter.check()
        x, y = test.batch(at)
        if len(x) != len(at) or y.shape != (len(at), parent.WIDTH):
            raise ValueError('invalid scale-5m TEST batch shape')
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
    from ..present_r3_group_diagnostic import observe
    from ..present_r3_key_control import runtime
    from ..routed_lstm.geometry import wiring_sha
    from .panel import production as make_panels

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
        return observe.wrap(engine, config.WINDOW_ROWS, curve)

    run(meter, store, summary, trial=trial, gate=gate,
        preflight=partial(runtime.preflight, device=device), make_panels=make_panels, make=make)
