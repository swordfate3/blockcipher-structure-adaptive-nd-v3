"""Fixed-epoch fitting and global readback gate for the 12-slot experiment."""
from __future__ import annotations

import math
import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from itertools import pairwise
from sys import platform as _PLATFORM
from typing import TYPE_CHECKING, cast

import numpy as np

from cipher_lab.artifacts import ArtifactError, RunStore, _location
from cipher_lab.execution import Meter

from ..fit import FitSettings, assert_source, fit_final, reload_best, seeded_order
from . import audit, config, score

if TYPE_CHECKING:
    from cipher_lab.artifacts import RunStore as _Store
    from cipher_lab.execution import Meter as _Meter

    from ..fit import Best, Engine, Floats, Indices, Labels
    from .data import Panel, Panels, Predict


@contextmanager
def _hold_model_reads(store: _Store, refs: tuple[str, ...], meter: _Meter) -> Iterator[None]:
    if _PLATFORM != 'win32':
        yield
        return

    import ctypes

    kernel = getattr(ctypes, 'WinDLL')('kernel32.dll', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                       ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p)
    create.restype = ctypes.c_void_p
    inspect = kernel.GetFileInformationByHandleEx
    inspect.argtypes = (ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint32)
    inspect.restype = ctypes.c_int32
    close = kernel.CloseHandle
    close.argtypes = (ctypes.c_void_p,)
    close.restype = ctypes.c_int32
    invalid = ctypes.c_void_p(-1).value

    def release(handle: int) -> None:
        if not close(handle):
            raise ArtifactError('READ_FAILED')

    with ExitStack() as handles:
        for ref in refs:
            meter.check()
            path = _location(store._root, store._run_id, ref)
            # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, OPEN_REPARSE_POINT.
            handle = create(str(path), 0x80000000, 1, None, 3, 0x00200000, None)
            if handle in (None, 0, invalid):
                raise ArtifactError('READ_FAILED')
            handles.callback(release, handle)
            attributes = (ctypes.c_uint32 * 2)()
            if (not inspect(handle, 9, attributes, ctypes.sizeof(attributes))
                    or attributes[0] & 0x410):
                raise ArtifactError('READ_FAILED')
        yield


def _model_metadata(store: _Store, ref: str) -> tuple[int, int, int, int, int]:
    try:
        info = _location(store._root, store._run_id, ref).lstat()
    except OSError:
        raise ArtifactError('HASH_MISMATCH') from None
    if not stat.S_ISREG(info.st_mode):
        raise ArtifactError('HASH_MISMATCH')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _slots(cell_id: str) -> tuple[str, ...]:
    return config.cell_slots(cell_id)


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


def _training_order(at: Indices, rows: int) -> Indices:
    if (at.shape != (rows,) or at.dtype != np.intp or at.min() != 0 or at.max() != rows - 1
            or not (np.bincount(at) == 1).all()):
        raise ValueError('invalid training permutation')
    return at


def _train_batch_ledger(engine: Engine, x: Floats, y: Labels, meter: Meter,
                        train_total: float, train_rows: int) -> tuple[float, int]:
    meter.reserve('forward_rows', len(x))
    backward = engine.train_forward(x)
    meter.complete('forward_rows', len(x))
    meter.check()
    loss = backward(y)
    del backward
    if loss is None or not math.isfinite(loss) or loss < 0:
        raise ValueError('invalid training BCE')
    train_total += loss * len(x)
    train_rows += len(x)
    meter.reserve('optimizer_updates', 1)
    engine.update()
    meter.complete('optimizer_updates', 1)
    return train_total, train_rows


def _save_checkpoint(engine: Engine, meter: Meter, max_bytes: int) -> bytes:
    raw = engine.dump()
    meter.check()
    if type(raw) is not bytes or not 0 < len(raw) <= max_bytes:
        raise ValueError('invalid checkpoint size')
    return raw


def _fit_train(panel: Panel, engine: Engine, order: Callable[[int], Indices], slot: str,
               arm: dict[str, object], summary: dict[str, object], settings: FitSettings,
               meter: Meter, store: RunStore, phase: Callable[[str], None]) -> Best:
    """Use contiguous slices of the epoch order and keep the final batch BN-safe."""
    rows, batch = len(panel), settings.batch_size
    if rows % batch != 1:
        return fit_final(panel, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
    if (settings.selected_columns is not None or settings.dev_every_steps is not None
            or settings.early_stopping is not None or not settings.record_train_bce):
        raise ValueError('invalid final fit settings')
    if rows < 2 or batch < 3:
        raise ValueError('invalid fit panel size')
    tail = rows - 2
    boundaries = (*range(0, tail, batch), tail, rows)
    meter.check()
    assert_source(store)
    curve: list[dict[str, object]] = []
    arm['train'] = curve
    step = 0
    for epoch in range(settings.epochs):
        meter.check()
        at = _training_order(order(epoch), rows)
        train_total = 0.
        train_rows = 0
        for start, stop in pairwise(boundaries):
            phase('TRAIN')
            meter.check()
            indices = at[start:stop]
            x, y = panel.batch(indices)
            if len(x) != len(indices) or len(y) != len(indices):
                raise ValueError('invalid training batch size')
            train_total, train_rows = _train_batch_ledger(
                engine, x, y, meter, train_total, train_rows)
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
    raw = _save_checkpoint(engine, meter, settings.checkpoint_bytes)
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


@contextmanager
def _track(meter: Meter, work: dict[str, int], unit: str, kind: str,
           *, store: RunStore | None = None) -> Iterator[None]:
    before = meter.snapshot()
    base = {f'{status}_{unit}': work[f'{status}_{unit}']
            for status in ('attempted', 'completed')}

    def sync() -> None:
        after = meter.snapshot()
        for status in ('attempted', 'completed'):
            work[f'{status}_{unit}'] = base[f'{status}_{unit}'] + (
                cast(int, after[f'{status}_{kind}']) - cast(int, before[f'{status}_{kind}']))

    wrapped = False
    original_write: Callable[[dict[str, object]], None] | None = None
    if store is not None:
        namespace = vars(store)
        original_write = store.write_snapshot
        stored_attribute = namespace.get('write_snapshot')
        had_attribute = 'write_snapshot' in namespace

        def write_snapshot(value: dict[str, object]) -> None:
            sync()
            assert original_write is not None
            original_write(value)

        setattr(store, 'write_snapshot', write_snapshot)
        wrapped = True
    try:
        yield
    finally:
        if wrapped and store is not None:
            if had_attribute:
                setattr(store, 'write_snapshot', stored_attribute)
            else:
                delattr(store, 'write_snapshot')
        sync()


def _require(actual: Mapping[str, object], expected: Mapping[str, int]) -> None:
    if any(actual[f'{status}_{kind}'] != value for status in ('attempted', 'completed')
           for kind, value in expected.items()):
        raise ValueError('work count mismatch')


def _same_labels(panels: Mapping[int, Mapping[str, Panel]]) -> Labels:
    reference: Labels | None = None
    for endpoints in panels.values():
        for panel in endpoints.values():
            labels = panel.labels
            if reference is None:
                reference = labels.reshape(-1, 1)
            elif not np.array_equal(labels, reference):
                raise ValueError('TEST panels disagree on the shared labels')
    if reference is None:
        raise ValueError('missing TEST panels')
    return reference


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        kat_blocks: int, gate: Callable[[Meter], int],
        make_panels: Callable[[str, Meter, Predict], Panels],
        make_predictor: Callable[[str], Predict],
        make_engine: Callable[[str, dict[str, object], int], Engine]) -> None:
    from ..fit import FitSettings as Settings

    if type(kat_blocks) is not int or kat_blocks != config.KAT_BLOCK_LIMIT:
        raise ValueError('invalid public gate count')
    sizes = config.SPLIT_ROWS
    if (set(sizes) != {'train', 'dev', 'test'}
            or any(type(n) is not int or n <= 0 or n % 2 for n in sizes.values())):
        raise ValueError('invalid split sizes')
    settings = Settings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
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
    before_gate = meter.snapshot()
    with _track(meter, work, 'kat_blocks', 'real_blocks'):
        blocks = gate(meter)
    after_gate = meter.snapshot()
    if (type(blocks) is not int or blocks != config.KAT_BLOCK_LIMIT
            or any(cast(int, after_gate[f'{status}_real_blocks'])
                   - cast(int, before_gate[f'{status}_real_blocks']) != config.KAT_BLOCK_LIMIT
                   for status in ('attempted', 'completed'))):
        raise ValueError('incorrect public gate receipt')
    kat['verified_blocks'] = blocks
    snapshot()
    meter.check()

    providers: dict[str, Panels] = {}
    engines: dict[str, Engine] = {}
    checkpoints: dict[str, tuple[str, str]] = {}

    def capture_audit(cell: str, provider: Panels, *, first: bool = False) -> None:
        recorded = deepcopy(provider.audit)
        rows = audit.train_rows(recorded, cell)
        if first:
            train_rows[cell] = rows
        elif (rows != train_rows[cell] or recorded['filtered_train_rows_sha256']
              != panel_audit[cell]['filtered_train_rows_sha256']):
            raise ValueError('TRAIN receipt changed during run')
        panel_audit[cell] = recorded

    def claim_split(cell: str, provider: Panels, split: str) -> None:
        phase(split.upper() + '_PANEL')
        summary['active_panel'] = split
        assert_source(store)
        meter.check()
        snapshot()
        try:
            with (_track(meter, work, 'anchor_blocks', 'real_blocks'),
                  _track(meter, work, 'predictor_rows', 'forward_rows')):
                provider.prepare(split)
        except audit.FilteredTrainError:
            # Preserve completed sampling/prediction evidence before failing this cell.
            recorded = deepcopy(provider.audit)
            audit.train_rows(recorded, cell, admit=False)
            panel_audit[cell] = recorded
            snapshot()
            raise
        capture_audit(cell, provider, first=split == 'train')
        snapshot()
        meter.check()

    def fit_cell(cell: str) -> None:
        summary.update(active_key=cell, active_slot=None, active_panel=None)
        phase('PANELS')
        provider = make_panels(cell, meter, make_predictor(cell))
        providers[cell] = provider
        claim_split(cell, provider, 'train')
        claim_split(cell, provider, 'dev')

        def filtered_order(epoch: int) -> Indices:
            return provider.project_train_order(order(epoch))

        slots = _slots(cell)
        if len(slots) != len(config.ANCHOR_ARMS):
            raise ValueError('incomplete per-cell fits')
        d = int(config.CELL_SPECS[cell]['d'])
        for slot in slots:
            _, name = config.SLOT_META[slot]
            rows = train_rows[cell][name]
            filtered = name == config.FILTER_ARM
            slot_arm: dict[str, object] = {}
            arms[slot] = slot_arm
            summary.update(active_slot=slot, active_panel='train')
            phase('FIT')
            meter.check()
            work['attempted_fits'] += 1
            snapshot()
            with _track(meter, work, 'suffix_blocks', 'real_blocks'):
                panel = _checked(provider.train(d, name), rows, 'train',
                                 balanced=not filtered)
            capture_audit(cell, provider)
            engine = make_engine(slot, slot_arm, rows)
            if any(engine is previous for previous in engines.values()):
                raise ValueError('arms must use distinct engines')
            engines[slot] = engine
            with _track(meter, work, 'train_presentations', 'forward_rows', store=store):
                best = _fit_train(panel, engine, filtered_order if filtered else order, slot,
                                  slot_arm, summary, settings, meter, store, phase)
            if best[0] != f'model/{slot}.pt':
                raise ValueError('incorrect arm archive reference')
            checkpoints[slot] = best
            work['completed_fits'] += 1
            snapshot()

        for slot in slots:
            _, name = config.SLOT_META[slot]
            summary.update(active_slot=slot, active_panel='dev')
            engine, arm = engines[slot], arms[slot]
            reload_best(engine, checkpoints[slot], arm, summary, settings.checkpoint_bytes,
                        meter, store, phase=phase)
            phase('DEV')
            with _track(meter, work, 'suffix_blocks', 'real_blocks'):
                dev = _checked(provider.panel('dev', d, name), sizes['dev'], 'dev')
            capture_audit(cell, provider)
            with _track(meter, work, 'dev_forward_pairs', 'forward_rows'):
                logits = _predict(engine, dev, meter)
            metrics = score.measure(dev.labels, logits)
            if not score.valid_metrics(metrics, sizes['dev']):
                raise ValueError('invalid DEV metrics')
            arm['dev'] = metrics
            meter.check()
            snapshot()

    def test_cell(cell: str) -> None:
        provider = providers[cell]
        claim_split(cell, provider, 'test')
        phase('TEST')
        d = int(config.CELL_SPECS[cell]['d'])
        panels: dict[int, dict[str, Panel]] = {d: {}}
        slots = _slots(cell)
        with _track(meter, work, 'suffix_blocks', 'real_blocks'):
            for slot in slots:
                _, name = config.SLOT_META[slot]
                panels[d][name] = _checked(
                    provider.panel('test', d, name), sizes['test'], 'test')
        capture_audit(cell, provider)
        labels = _same_labels(panels)
        logits: dict[int, dict[str, Floats]] = {d: {}}
        for slot in slots:
            _, name = config.SLOT_META[slot]
            summary['active_slot'] = slot
            with _track(meter, work, 'test_forward_pairs', 'forward_rows'):
                logits[d][name] = _predict(engines[slot], panels[d][name], meter)
        result = score.test(labels, logits)
        if not score.valid_test(result, sizes['test'], d):
            raise ValueError('invalid TEST metrics')
        assert_source(store)
        meter.check()
        keys[cell] = {'panel_audit': panel_audit[cell], 'test': result}
        summary['active_slot'] = None
        phase('KEY_COMPLETE')
        snapshot()

    for cell in config.CELL_IDS:
        with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                     cpu_seconds=config.KEY_CPU_SECONDS):
            fit_cell(cell)

    with meter.cumulative_budget(wall_seconds=config.KEY_WALL_SECONDS,
                                 cpu_seconds=config.KEY_CPU_SECONDS):
        summary.update(active_key=None, active_slot=None, active_panel=None)
        phase('TEST_READBACK')
        assert_source(store)
        refs = tuple(ref for ref, _ in checkpoints.values())
        with _hold_model_reads(store, refs, meter):
            metadata = {ref: _model_metadata(store, ref) for ref in refs}
            for slot in config.SLOTS:
                arm = arms[slot]
                if (arm.get('epochs_completed') != settings.epochs
                        or arm.get('best_reloaded') is not True
                        or not score.valid_metrics(arm.get('dev'), sizes['dev'])):
                    raise ValueError('incomplete global TEST gate')
                ref, digest = checkpoints[slot]
                meter.check()
                store.read_model(ref, digest, settings.checkpoint_bytes)
            assert_source(store)
            for ref, expected in metadata.items():
                meter.check()
                if _model_metadata(store, ref) != expected:
                    raise ValueError('global weight metadata changed')
            meter.check()
            store._failure_evidence_key = 'keys'
            summary['test_admitted'] = True
            snapshot()
            # Keep all twelve read-only handles until TEST scoring is complete.
            for cell in config.CELL_IDS:
                summary.update(active_key=cell, active_panel=None)
                test_cell(cell)

    phase('ACCOUNTING')
    # The terminal receipt, rather than the admission ceilings, determines exact work.
    terminal_rows = {cell: audit.train_rows(panel_audit[cell], cell) for cell in config.CELL_IDS}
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
        make_predictor=lambda cell: runtime.load_predictor_for(cell, device),
        make_engine=lambda slot, arm, rows: runtime.make_engine(device, slot, arm, rows))
