"""Fit the fixed paired matrix, then admit TEST only after all strict reloads."""
from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable
from functools import partial
from hashlib import sha256
from math import isfinite
from re import fullmatch
from typing import cast
from zlib import compress

import numpy as np

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, ArtifactError, RunStore, _encode
from cipher_lab.execution import Meter

from ..fit import (
    Best,
    Engine,
    FitSettings,
    Floats,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from ..present64_frontier.data import Panel
from ..present_r3_key_control.training import PanelSource as PanelSource
from ..present_r3_key_control.training import _checked_counts
from . import config, score

Curve = list[dict[str, object]]
_CURVE_FIELDS = frozenset(('train', 'group_train', 'probes'))


def _fit_identity(arm: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in arm.items() if key not in _CURVE_FIELDS}


def _stage_pending_fit(recovery: dict[str, object], slot: str,
                       payload: dict[str, object]) -> None:
    """Fit a lossless copy into RunStore's existing single failure-evidence field."""
    raw = _encode(payload)
    if len(raw) <= config.RECOVERY_MAX_RAW_BYTES:
        pending = {'slot': slot, 'encoding': config.RECOVERY_ENCODING,
                   'data': b64encode(compress(raw)).decode('ascii')}
        packed = _encode({'recovery': {**recovery, 'pending_fit': pending}})
        if len(packed) <= _MAX_FAILURE_EVIDENCE:
            recovery['pending_fit'] = pending
            return
    recovery['pending_fit_omitted'] = 'SIZE_LIMIT'


def label_identity(panel: Panel, split: str) -> dict[str, str]:
    return {f'{split}_label_sha256': sha256(panel.labels.data).hexdigest(),
            f'{split}_panel_sha256': panel.digest()}


def _probe_identity(trace: Curve) -> tuple[tuple[object, ...], ...]:
    return tuple((p['step'], p['rows'], p['input_sha256']) for p in trace)


def _rms(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and (
        isfinite(value) and value >= 0
    )


def _four_rms(value: object) -> bool:
    return isinstance(value, list) and len(value) == 4 and all(map(_rms, value))


def _checked_probes(trace: Curve) -> int:
    fields = {'step', 'rows', 'input_sha256', 'branches', 'grad_rms'}
    if len(trace) != len(config.PROBE_STEPS):
        raise ValueError('incomplete probe coverage')
    invalid = 0
    for point, step in zip(trace, config.PROBE_STEPS, strict=True):
        digest = point.get('input_sha256')
        if (type(point.get('step')) is not int or point['step'] != step
                or type(point.get('rows')) is not int
                or point['rows'] != config.probe_batch_rows(step)
                or not isinstance(digest, str) or not fullmatch(r'[0-9a-f]{64}', digest)):
            raise ValueError('invalid probe identity')
        branches, grads = point.get('branches'), point.get('grad_rms')
        if point.get('status') == 'INVALID':
            reason = point.get('reason')
            if (set(point) != fields | {'status', 'reason'} or branches is not None
                    or grads is not None or reason != config.INVALID_PROBE_REASON):
                raise ValueError('invalid diagnostic sentinel')
            invalid += 1
            continue
        if (set(point) != fields or not _four_rms(grads) or not isinstance(branches, dict)
                or set(branches) != {'native', 'skip', 'readout'}):
            raise ValueError('invalid probe metrics')
        for stats in branches.values():
            if (not isinstance(stats, dict) or set(stats) != {'std_rms', 'group_cov_rms'}
                    or not _rms(stats['std_rms']) or not _four_rms(stats['group_cov_rms'])):
                raise ValueError('invalid branch metrics')
    return invalid


def run[Native: Engine](
    meter: Meter, store: RunStore, summary: dict[str, object], *,
    gate: Callable[[Meter], None], preflight: Callable[[Meter, dict[str, object]], None],
    make_panels: Callable[[Meter], PanelSource],
    make: Callable[[str, int, dict[str, object]], Native],
    observer: Callable[[Native, int, Curve, tuple[int, ...], Curve], Engine],
) -> None:
    arms: dict[str, dict[str, object]] = {}
    compact_arms: dict[str, dict[str, object]] = {}
    recovery: dict[str, object] = {'arms': compact_arms}
    panel_ids: dict[str, dict[str, str]] = {}
    replay: dict[str, object] = {'status': 'NOT_STARTED'}
    history = config.baseline()
    summary.update(method=config.METHOD, historical=config.baseline_source(), retry_count=0,
                   key_batch_id=config.KEY_BATCH_ID,
                   key_batch_sha256=config.KEY_BATCH_SHA256, arms=arms,
                   panel_identities=panel_ids, preflight=replay,
                   active_slot=None, test_admitted=False, recovery=recovery)
    store._failure_evidence_key = 'recovery'
    store._failure_counts_supplier = meter.snapshot
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES,
                           allow_partial_batch=True)
    order = seeded_order(config.TRAIN_ROWS, config.ORDER_SEED)

    def phase(name: str) -> None:
        if name == 'TRAIN' and summary.get('phase') == 'TRAIN':
            active = cast(str, summary['active_slot'])
            if compact_arms[active]['epochs_completed'] == arms[active]['epochs_completed']:
                return
        summary['phase'] = name
        slot = summary.get('active_slot')
        recovery.update(phase=name, active_slot=slot, active_panel=summary.get('active_panel'),
                        test_admitted=summary['test_admitted'])
        if isinstance(slot, str) and slot in arms:
            arm = arms[slot]
            compact_arms[slot] = (_fit_identity(arm) if _CURVE_FIELDS.intersection(arm) else arm)

    def mark(name: str) -> None:
        phase(name)
        meter.check()
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})

    mark('KAT')
    assert_source(store)
    _checked_counts(meter, config.counts())
    meter.check()
    gate(meter)
    kat = config.counts(kat=True)
    _checked_counts(meter, kat)
    summary['public_kat'] = 'PASSED'

    mark('PREFLIGHT')
    assert_source(store)
    meter.check()
    preflight(meter, replay)
    if replay['status'] != 'PASSED':
        raise ValueError('deterministic preflight did not pass')
    _checked_counts(meter, kat)

    mark('PANELS')
    assert_source(store)
    meter.check()
    metadata, load, verify_key = make_panels(meter)
    if metadata != config.panel_identity():
        raise ValueError('fixed plaintext identity mismatch')
    _checked_counts(meter, kat)
    summary['panel'] = metadata

    def panel(key: str, split: str, *, fits: int, train_panels: int, test_panels: int = 0) -> Panel:
        summary['active_slot'] = None
        summary['active_panel'] = {'key_id': key, 'split': split}
        mark(f'{split.upper()}_LABELS')
        assert_source(store)
        meter.check()
        result = load(key, split)
        rows = config.TRAIN_ROWS if split == 'train' else config.TEST_ROWS
        if len(result) != rows or result.labels.shape != (rows, config.WIDTH):
            raise ValueError('invalid panel shape')
        identity = label_identity(result, split)
        if any(config.LABEL_PINS[key][field] != digest for field, digest in identity.items()):
            raise ValueError('archived label identity mismatch')
        _checked_counts(meter, config.counts(fits, kat=True, train_panels=train_panels,
                                            test_panels=test_panels))
        panel_ids.setdefault(key, {}).update(identity)
        summary['active_panel'] = None
        mark(f'{split.upper()}_LABELS_VERIFIED')
        return result

    trains: dict[str, Panel] = {}
    prepared: dict[str, tuple[Native, Best]] = {}
    seeds: dict[int, object] = {}
    probe_ids: dict[str, tuple[tuple[object, ...], ...]] = {}
    last_train_bce: dict[str, float] = {}
    for fits, slot in enumerate(config.SLOTS):
        key, seed, variant = config.ARMS[slot]
        pair = slot.removesuffix(f'-{variant}')
        if key not in trains:
            trains[key] = panel(key, 'train', fits=fits, train_panels=len(trains) + 1)
        group_train: Curve = []
        trace: Curve = []
        arm: dict[str, object] = {
            'slot': slot, 'key_id': key, 'init_seed': seed, 'variant': variant,
            'epochs_completed': 0, 'fit_attempted': False, 'fit_completed': False,
            'best_reloaded': False, 'key_verification': 'NOT_STARTED',
            'train_plaintext_sha256': metadata['train_sha256'], **panel_ids[key],
            'group_train': group_train, 'probes': trace,
        }
        if variant == 'original':
            arm['historical'] = history[pair]
        arms[slot] = arm
        summary['active_slot'] = slot
        mark('VERIFY_KEY')
        assert_source(store)
        meter.check()
        verify_key(key)
        arm['key_verification'] = 'PASSED'
        mark('MODEL')
        meter.check()
        initial = _checked_counts(meter, config.counts(fits, kat=True, train_panels=len(trains)))
        engine = make(slot, seed, arm)
        digest = arm.get('initial_sha256')
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)
                or seeds.setdefault(seed, digest) != digest
                or arm.get('wiring_sha') != config.WIRING_SHA
                or any(engine is existing for existing, _ in prepared.values())):
            raise ValueError('variant initialization, wiring or storage mismatch')
        observed = observer(engine, config.TRAIN_ROWS, group_train, config.PROBE_STEPS, trace)
        mark('FIT')
        arm['fit_attempted'] = True
        phase('FIT')
        store.write_snapshot({'summary': summary})
        try:
            best = fit_final(trains[key], observed, order, slot, arm, summary, settings, meter,
                             store, phase=phase)
        except (Exception, KeyboardInterrupt) as error:
            # Preserve successful in-epoch probes on cooperative failures. Leave storage
            # failures to RunStore's existing sealing and committed-evidence boundary.
            if not isinstance(error, ArtifactError):
                try:
                    store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})
                except (OSError, ArtifactError):
                    pass
            raise
        if best[0] != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete final fit')
        curve = cast(Curve, arm['train'])
        actual = _checked_counts(meter, config.counts(fits + 1, kat=True, train_panels=len(trains)))
        invalid = _checked_probes(trace)
        if ([p['epoch'] for p in group_train] != list(range(1, settings.epochs + 1))
                or any(p['rows'] != config.TRAIN_ROWS for p in group_train)):
            raise ValueError('incomplete TRAIN group coverage')
        if probe_ids.setdefault(pair, _probe_identity(trace)) != _probe_identity(trace):
            raise ValueError('paired native batch identity mismatch')
        last_train_bce[slot] = cast(float, curve[-1]['train_bce'])
        prepared[slot] = engine, best
        arm.update(fit_completed=True, invalid_probes=invalid,
                   prepared_counts={name: cast(int, actual[name]) - cast(int, before)
                                    for name, before in initial.items() if name.startswith((
                                        'attempted_', 'completed_'))},
                   fit_wall_seconds=cast(float, actual['wall_elapsed_seconds'])
                   - cast(float, initial['wall_elapsed_seconds']))
        evidence = {
            'slot': slot, 'identity': _fit_identity(arm),
            'train': curve, 'group_train': group_train, 'probes': trace,
            'probe_rows': sum(cast(int, p['rows']) for p in trace), 'invalid_probes': invalid,
            'short_probes': [p['step'] for p in trace if p['rows'] != config.BATCH_SIZE],
        }
        phase('FIT_EVIDENCE')
        _stage_pending_fit(recovery, slot, evidence)
        if 'pending_fit' in recovery:
            # Keep one copy in the last RUNNING record before writing the payload.
            for field in _CURVE_FIELDS:
                arm.pop(field, None)
        mark('FIT_EVIDENCE')
        arm['fit_ref'] = store.write_payload(slot, evidence)
        recovery.pop('pending_fit', None)
        recovery.pop('pending_fit_omitted', None)
        for field in _CURVE_FIELDS:
            arm.pop(field, None)
        mark('ARM_PREPARED')

    if tuple(prepared) != config.SLOTS:
        raise ValueError('must prepare exactly eight final checkpoints')
    for slot, (engine, best) in prepared.items():
        summary['active_slot'] = slot
        reload_best(engine, best, arms[slot], summary, config.CHECKPOINT_BYTES, meter, store,
                    phase=phase)
    if not all(arms[slot]['best_reloaded'] is True for slot in config.SLOTS):
        raise ValueError('must strictly reload all eight final checkpoints')
    summary.update(active_slot=None, test_admitted=True)
    mark('TEST_ADMITTED')

    tests = {key: panel(key, 'test', fits=len(config.SLOTS), train_panels=len(trains),
                        test_panels=n) for n, key in enumerate(config.KEYS, 1)}
    logits: dict[str, Floats] = {}
    for n, (slot, (engine, _)) in enumerate(prepared.items(), 1):
        summary['active_slot'] = slot
        mark('TEST_FORWARD')
        key, _, _ = config.ARMS[slot]
        test = tests[key]
        output = np.empty((len(test), config.WIDTH), dtype=np.float32)
        for indices in batch_indices(len(test), config.BATCH_SIZE):
            meter.check()
            x, y = test.batch(indices)
            output[indices] = predict_batch(engine, x, y, meter)
        _checked_counts(meter, config.counts(len(config.SLOTS), kat=True, train_panels=len(trains),
                                            test_panels=len(tests), predictions=n))
        output.setflags(write=False)
        logits[slot] = output
        arms[slot].update(test_forward_completed=True, **panel_ids[key])
        mark('TEST_FORWARD_COMPLETE')

    summary['active_slot'] = None
    mark('TEST_SCORE')
    assert_source(store)
    meter.check()
    result = score.measure({key: train.labels for key, train in trains.items()}, logits,
                           {key: test.labels for key, test in tests.items()}, last_train_bce)
    phase('FINALIZE')
    assert_source(store)
    meter.check()
    counts = _checked_counts(meter, config.counts(len(config.SLOTS), kat=True, train_panels=2,
                                                 test_panels=2, predictions=len(config.SLOTS)))
    terminal = {key: value for key, value in summary.items() if key != 'recovery'}
    terminal.update(phase='COMPLETE', test=result, work=config.work_summary(counts, arms))
    store.finalize({'status': 'SUCCEEDED', 'summary': terminal, 'counts': counts})
    summary.update(terminal)


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..present64_frontier.data import gate
    from ..present_r3_key_control import data
    from . import observe, runtime

    meter.check()
    assert_source(store)
    meter.check()
    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = runtime.configure(device)
    meter.check()
    run(meter, store, summary, gate=gate, preflight=partial(runtime.preflight, device=device),
        make_panels=data.production, make=partial(runtime.make_engine, device),
        observer=observe.wrap)
