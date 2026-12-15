"""Fixed-epoch training and global readback gate for the filtered-arm experiment."""
from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import numpy as np

from ..simeck_r3_predicted_pair.training import _require, _same_labels, _track
from . import audit, config, score

if TYPE_CHECKING:
    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Meter

    from ..fit import Best, Engine, FitSettings, Floats, Indices
    from ..simeck_r3_predicted_pair.data import Panel, Predict
    from .data import Panels


def _slots(key_id: str) -> tuple[str, ...]:
    return tuple(slot for slot in config.SLOTS if slot.startswith(f'{key_id}-'))


def _checked(panel: Panel, rows: int, split: str, *, balanced: bool = True) -> Panel:
    labels = panel.labels
    if (len(panel) != rows or labels.dtype != np.uint8 or labels.shape != (rows, 1)
            or np.any(labels > 1) or (balanced and np.count_nonzero(labels) != rows // 2)):
        raise ValueError(f'invalid {split} panel labels or row count')
    return panel


def _predict(engine: Engine, panel: Panel, meter: Meter) -> Floats:
    from ..fit import batch_indices, predict_batch

    logits = np.empty(panel.labels.shape, dtype=np.float32)
    for indices in batch_indices(len(panel), config.BATCH_SIZE):
        meter.check()
        inputs, labels = panel.batch(indices)
        if (inputs.shape != (len(indices), config.INPUT_BITS) or inputs.dtype != np.float32
                or not np.array_equal(labels, panel.labels[indices])):
            raise ValueError('invalid prediction batch')
        logits[indices] = predict_batch(engine, inputs, labels, meter)
    return logits


def _fit_train(panel: Panel, engine: Engine, order: Callable[[int], Indices], slot: str,
               arm: dict[str, object], summary: dict[str, object], settings: FitSettings,
               meter: Meter, store: RunStore, phase: Callable[[str], None]) -> Best:
    """Use contiguous slices of the epoch order and keep the final batch BN-safe."""
    from ..fit import _checkpoint, _train_batch, _training_order, assert_source, fit_final

    rows, batch = len(panel), settings.batch_size
    if rows % batch != 1:
        return fit_final(panel, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
    if (settings.selected_columns is not None or settings.dev_every_steps is not None
            or settings.early_stopping is not None or not settings.record_train_bce):
        raise ValueError('invalid final fit settings')
    if rows < 2 or batch < 3:
        raise ValueError('invalid fit panel size')

    # The shared fitter is pinned by the parent plugin. Reuse its validation and
    # accounting primitives, moving only the last full batch's final row to the tail.
    tail = rows - 2
    boundaries = (*range(0, tail, batch), tail, rows)
    meter.check()
    assert_source(store)
    curve: list[dict[str, object]] = []
    arm['train'] = curve
    step = 0
    for epoch in range(settings.epochs):
        meter.check()
        at = _training_order(order, epoch, rows)
        train_total = 0.
        train_rows = 0
        for start, stop in pairwise(boundaries):
            phase('TRAIN')
            meter.check()
            indices = at[start:stop]
            x, y = panel.batch(indices)
            if len(x) != len(indices) or len(y) != len(indices):
                raise ValueError('invalid training batch size')
            train_total, train_rows = _train_batch(
                engine, x, y, meter, train_total, train_rows, record_train_bce=True,
            )
            step += 1
        meter.check()
        assert_source(store)
        meter.check()
        point: dict[str, object] = {
            'epoch': epoch + 1, 'step': step, 'train_bce': train_total / train_rows,
        }
        curve.append(point)
        arm['epochs_completed'] = epoch + 1
        counts = meter.snapshot()
        store.write_snapshot({'counts': counts, 'summary': summary})
        meter.check()
        store.append_event({'kind': 'epoch', 'counts': counts, 'summary': {**point, 'slot': slot}})

    phase('FINAL_SAVE')
    meter.check()
    raw = _checkpoint(engine, meter, settings.checkpoint_bytes)
    digest = sha256(raw).hexdigest()
    assert_source(store)
    meter.check()
    ref = store.write_model(slot, raw)
    del raw
    meter.check()
    arm['selected'] = {**curve[-1], 'ref': ref, 'sha256': digest}
    store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})
    meter.check()
    return ref, digest


def empty_work() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in config.work_caps()}


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        kat_blocks: int, gate: Callable[[Meter], int],
        make_panels: Callable[[str, Meter, Predict], Panels],
        make_predictor: Callable[[str], Predict],
        make_engine: Callable[[str, dict[str, object], int], Engine]) -> None:
    from ..fit import FitSettings, assert_source, reload_best, seeded_order

    if type(kat_blocks) is not int or not 0 < kat_blocks <= config.KAT_BLOCK_LIMIT:
        raise ValueError('invalid public gate count')
    sizes = config.SPLIT_ROWS
    if (set(sizes) != {'train', 'dev', 'test'}
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())):
        raise ValueError('invalid split sizes')
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    if settings.batch_size < 3:
        raise ValueError('TRAIN batch size must accommodate singleton tail rebalancing')
    order = seeded_order(sizes['train'], config.ORDER_SEED)
    arms: dict[str, dict[str, object]] = {}
    keys: dict[str, object] = {}
    panel_audit: dict[str, dict[str, object]] = {}
    train_rows: dict[str, dict[str, int]] = {}
    kat: dict[str, object] = {'expected_blocks': kat_blocks, 'verified_blocks': None}
    work = empty_work()
    summary.update(arms=arms, keys=keys, panel_audit=panel_audit, kat=kat, work=work,
                   test_admitted=False, active_key=None, active_slot=None, active_panel=None)

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot() -> None:
        store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})

    phase('KAT')
    assert_source(store)
    snapshot()
    with _track(meter, work, 'kat_blocks', 'real_blocks'):
        blocks = gate(meter)
    if type(blocks) is not int or blocks != kat_blocks:
        raise ValueError('incorrect public gate receipt')
    kat['verified_blocks'] = blocks
    snapshot()
    meter.check()

    providers: dict[str, Panels] = {}
    engines: dict[str, Engine] = {}
    checkpoints: dict[str, tuple[str, str]] = {}

    def capture_audit(key: str, provider: Panels, *, first: bool = False) -> None:
        recorded = deepcopy(provider.audit)
        rows = audit.train_rows(recorded, key)
        if first:
            train_rows[key] = rows
        elif (rows != train_rows[key] or recorded['filtered_train_rows_sha256']
              != panel_audit[key]['filtered_train_rows_sha256']):
            raise ValueError('TRAIN receipt changed during run')
        panel_audit[key] = recorded

    def claim_split(key: str, provider: Panels, split: str) -> None:
        phase(split.upper() + '_PANEL')
        summary['active_panel'] = split
        assert_source(store)
        meter.check()
        snapshot()
        with (_track(meter, work, 'anchor_blocks', 'real_blocks'),
              _track(meter, work, 'predictor_rows', 'forward_rows')):
            provider.prepare(split)
        capture_audit(key, provider, first=split == 'train')
        snapshot()
        meter.check()

    def fit_key(key: str) -> None:
        summary.update(active_key=key, active_slot=None, active_panel=None)
        phase('PANELS')
        provider = make_panels(key, meter, make_predictor(key))
        providers[key] = provider
        claim_split(key, provider, 'train')
        claim_split(key, provider, 'dev')

        def filtered_order(epoch: int) -> Indices:
            return provider.project_train_order(order(epoch))

        slots = _slots(key)
        if len(slots) != len(config.D_ROUNDS) * len(config.ANCHOR_ARMS):
            raise ValueError('incomplete per-key fits')
        for slot in slots:
            _, endpoint, name = slot.split('-', 2)
            rows = train_rows[key][name]
            filtered = name == config.FILTER_ARM
            slot_arm: dict[str, object] = {}
            arms[slot] = slot_arm
            summary.update(active_slot=slot, active_panel='train')
            phase('FIT')
            meter.check()
            work['attempted_fits'] += 1
            snapshot()
            with _track(meter, work, 'suffix_blocks', 'real_blocks'):
                panel = _checked(provider.train(int(endpoint[1:]), name), rows, 'train',
                                 balanced=not filtered)
            capture_audit(key, provider)
            engine = make_engine(slot, slot_arm, rows)
            if any(engine is previous for previous in engines.values()):
                raise ValueError('arms must use distinct engines')
            engines[slot] = engine
            with _track(meter, work, 'train_presentations', 'forward_rows'):
                best = _fit_train(panel, engine, filtered_order if filtered else order, slot,
                                  slot_arm, summary, settings, meter, store, phase)
            if best[0] != f'model/{slot}.pt':
                raise ValueError('incorrect arm archive reference')
            checkpoints[slot] = best
            work['completed_fits'] += 1
            snapshot()

        for slot in slots:
            _, endpoint, name = slot.split('-', 2)
            summary.update(active_slot=slot, active_panel='dev')
            engine, arm = engines[slot], arms[slot]
            reload_best(engine, checkpoints[slot], arm, summary, settings.checkpoint_bytes,
                        meter, store, phase=phase)
            phase('DEV')
            with _track(meter, work, 'suffix_blocks', 'real_blocks'):
                dev = _checked(provider.panel('dev', int(endpoint[1:]), name), sizes['dev'], 'dev')
            capture_audit(key, provider)
            with _track(meter, work, 'dev_forward_pairs', 'forward_rows'):
                logits = _predict(engine, dev, meter)
            metrics = score.measure(dev.labels, logits)
            if not score.valid_metrics(metrics, sizes['dev']):
                raise ValueError('invalid DEV metrics')
            arm['dev'] = metrics
            meter.check()
            snapshot()

    def test_key(key: str) -> None:
        provider = providers[key]
        claim_split(key, provider, 'test')
        phase('TEST')
        panels: dict[int, dict[str, Panel]] = {}
        slots = _slots(key)
        with _track(meter, work, 'suffix_blocks', 'real_blocks'):
            for slot in slots:
                _, endpoint, name = slot.split('-', 2)
                rounds = int(endpoint[1:])
                panels.setdefault(rounds, {})[name] = _checked(
                    provider.panel('test', rounds, name), sizes['test'], 'test')
        capture_audit(key, provider)
        labels = _same_labels(panels)
        logits: dict[int, dict[str, Floats]] = {}
        for slot in slots:
            _, endpoint, name = slot.split('-', 2)
            rounds = int(endpoint[1:])
            summary['active_slot'] = slot
            with _track(meter, work, 'test_forward_pairs', 'forward_rows'):
                logits.setdefault(rounds, {})[name] = _predict(
                    engines[slot], panels[rounds][name], meter)
        result = score.test(labels, logits)
        if not score.valid_test(result, sizes['test']):
            raise ValueError('invalid TEST metrics')
        assert_source(store)
        meter.check()
        keys[key] = {'panel_audit': panel_audit[key], 'test': result}
        summary['active_slot'] = None
        phase('KEY_COMPLETE')
        snapshot()

    for key in config.KEY_IDS:
        with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                     cpu_seconds=config.KEY_CPU_SECONDS):
            fit_key(key)

    with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                 cpu_seconds=config.KEY_CPU_SECONDS):
        summary.update(active_key=None, active_slot=None, active_panel=None)
        phase('TEST_READBACK')
        assert_source(store)
        for slot in config.SLOTS:
            ref, digest = checkpoints[slot]
            meter.check()
            store.read_model(ref, digest, settings.checkpoint_bytes)
        meter.check()
        summary['test_admitted'] = True
        for key in config.KEY_IDS:
            summary.update(active_key=key, active_panel=None)
            test_key(key)

    phase('ACCOUNTING')
    # The terminal receipt, rather than the admission ceilings, determines exact work.
    terminal_rows = {key: audit.train_rows(panel_audit[key], key) for key in config.KEY_IDS}
    if terminal_rows != train_rows:
        raise ValueError('inconsistent terminal TRAIN receipt')
    expected_work, expected_counts = config.accounting(terminal_rows, kat_blocks=blocks)
    _require(work, expected_work)
    _require(meter.snapshot(), cast(dict[str, int], dict(expected_counts)))
    assert_source(store)
    meter.check()
    summary.update(phase='COMPLETE', active_key=None, active_panel=None, active_slot=None,
                   reason='COMPLETE')
    store.finalize({'status': 'SUCCEEDED', 'counts': meter.snapshot(), 'summary': summary})


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import os

    summary['phase'] = 'DEVICE'
    if os.environ.get('CUDA_VISIBLE_DEVICES') != config.GPU_UUID:
        raise ValueError('unexpected CUDA selector')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != config.CUBLAS_WORKSPACE_CONFIG:
        raise ValueError('unexpected cuBLAS workspace configuration')
    import torch

    from . import data, runtime

    visible = torch.cuda.device_count()
    if type(visible) is not int or visible != 1:
        raise ValueError('unexpected CUDA device count')
    try:
        props = torch.cuda.get_device_properties(config.GPU_DEVICE)
        uuid = str(props.uuid).lower().removeprefix('gpu-')
        if (uuid != config.GPU_UUID.lower().removeprefix('gpu-')
                or not isinstance(props.name, str) or not props.name
                or type(props.total_memory) is not int or props.total_memory <= 0):
            raise ValueError
    except Exception:
        raise ValueError('GPU_IDENTITY') from None
    free, _ = torch.cuda.mem_get_info(config.GPU_DEVICE)
    if type(free) is not int or free < config.GPU_FREE_BYTES:
        raise ValueError('insufficient CUDA memory')
    summary['device'] = {
        'logical_device': config.GPU_DEVICE, 'physical_gpu_index': config.GPU_PHYSICAL_INDEX,
        'uuid': config.GPU_UUID, 'name': props.name, 'total_bytes': props.total_memory,
        'visible_count': visible, 'free_bytes': free,
    }
    meter.check()

    summary['phase'] = 'RUNTIME'
    device = runtime.device()
    summary['runtime'] = runtime.configure(device)
    meter.check()
    run(meter, store, summary, kat_blocks=config.KAT_BLOCK_LIMIT, gate=data.verify_public,
        make_panels=data.production,
        make_predictor=lambda key: runtime.load_predictor_for(key, device),
        make_engine=lambda slot, arm, rows: runtime.make_engine(device, slot, arm, rows))
