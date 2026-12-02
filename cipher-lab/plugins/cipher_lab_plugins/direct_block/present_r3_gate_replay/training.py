"""Assemble the inherited 5M TRAIN stream with observational gate probes."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

from cipher_lab.artifacts import RunStore
from cipher_lab.execution import Meter

from ..fit import Engine, FitSettings, assert_source, fit_final, reload_best
from ..present_r3_group_diagnostic.training import _checked_counts
from ..present_r3_key_control import config as parent
from ..present_r3_key_control.training import PanelSource
from ..present_r3_scale_5m.schedule import WindowPanel
from ..present_r3_scale_5m.training import _panel_identity, _train_prefix
from . import config

type Curve = list[dict[str, object]]
type WrapEngine[Native: Engine] = Callable[[Native, int, Curve, tuple[int, ...], Curve], Engine]
_PROBE_FIELDS = frozenset({
    'step', 'rows', 'input_sha256', 'gates', 'hidden_std_rms', 'native_hidden_grad_rms',
    'grad_rms', 'groups',
})


def _check_trace(trace: Curve, window_rows: int, batch_size: int, steps_per_window: int) -> None:
    for step, point in zip(config.PROBE_STEPS, trace, strict=True):
        rows = min(batch_size, window_rows - step % steps_per_window * batch_size)
        if (not _PROBE_FIELDS <= point.keys()
                or type(point['step']) is not int or point['step'] != step
                or type(point['rows']) is not int or point['rows'] != rows):
            raise ValueError('invalid TRAIN probe coverage')


def run[Native: Engine](
    meter: Meter, store: RunStore, summary: dict[str, object], *, trial: config.Trial,
    gate: Callable[[Meter], None], preflight: Callable[[Meter, dict[str, object]], None],
    make_panels: Callable[[Meter], PanelSource], make: Callable[[config.Trial], Native],
    wrap: WrapEngine[Native],
) -> None:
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
    if train_identity != config.TRAIN:
        raise ValueError('full K01 TRAIN does not match prior receipt')
    prefix_identity = _train_prefix(train, meter)

    group_curve: Curve = []
    trace: Curve = []
    arm: dict[str, object] = {
        'slot': slot, 'key_id': config.KEY_ID, 'init_seed': trial.seed,
        'key_batch_id': parent.KEY_BATCH_ID, 'key_batch_sha256': parent.KEY_BATCH_SHA256,
        'train_label_sha256': train_identity.label_sha256,
        'train_panel_sha256': train_identity.panel_sha256,
        'train_prefix_label_sha256': prefix_identity.label_sha256,
        'train_prefix_panel_sha256': prefix_identity.panel_sha256,
        'train_plaintext_sha256': metadata['train_sha256'], 'key_verification': 'NOT_STARTED',
        'epochs_completed': 0, 'best_reloaded': False, 'group_train': group_curve, 'trace': trace,
    }
    arms[slot] = arm
    summary['active_slot'] = slot
    mark('VERIFY_KEY')
    verify_key(config.KEY_ID)
    arm['key_verification'] = 'PASSED'
    mark('MODEL')
    engine = wrap(make(trial), window_rows, group_curve, config.PROBE_STEPS, trace)
    arm['wiring_sha'] = config.WIRING_SHA256

    mark('FIT')
    window = WindowPanel(train, window_rows, config.ORDER_SEED)
    best = fit_final(window, engine, window.order, slot, arm, summary, settings, meter, store,
                     phase=phase)
    steps_per_window = (window_rows + settings.batch_size - 1) // settings.batch_size
    totals = config.counts(real_blocks=real_blocks, updates=settings.epochs * steps_per_window,
                           forwards=settings.epochs * window_rows)
    _checked_counts(meter, totals)
    if (best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs
            or len(group_curve) != settings.epochs
            or any(point.get('epoch') != epoch or point.get('rows') != window_rows
                   for epoch, point in enumerate(group_curve, 1))):
        raise ValueError('incomplete final fit or group curve')
    phase('TRACE_CHECK')
    _check_trace(trace, window_rows, settings.batch_size, steps_per_window)
    reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store, phase=phase)

    phase('FINALIZE')
    assert_source(store)
    meter.check()
    terminal = {**summary, 'phase': 'COMPLETE', 'active_slot': None}
    store.finalize({'summary': terminal, 'status': 'SUCCEEDED',
                    'counts': _checked_counts(meter, totals)})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object],
               trial: config.Trial) -> None:
    import torch

    from ..present64_frontier.data import gate
    from ..present_r3_key_control import runtime
    from ..present_r3_scale_5m.panel import production as make_panels
    from ..routed_lstm.geometry import wiring_sha
    from .observe import wrap

    meter.check()
    assert_source(store)
    meter.check()
    device = torch.device(parent.GPU_DEVICE)
    summary['runtime'] = runtime.configure(device)
    meter.check()

    def make(spec: config.Trial) -> runtime.ReplayableEngine:
        if wiring_sha('present', 'routed') != config.WIRING_SHA256:
            raise ValueError('wiring does not match prior K01 receipt')
        return runtime.make_engine(device, spec.seed, f'{config.METHOD}/{spec.slot}')

    run(meter, store, summary, trial=trial, gate=gate,
        preflight=partial(runtime.preflight, device=device), make_panels=make_panels,
        make=make, wrap=wrap)
