"""Fixed final-epoch fits, DEV diagnostics and one matrix-wide TEST gate."""
from __future__ import annotations

import stat
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from sys import platform as _PLATFORM
from typing import TYPE_CHECKING

import numpy as np

from cipher_lab.artifacts import ArtifactError, RunStore, _location
from cipher_lab.execution import Meter

from ..fit import (
    Best,
    Engine,
    FitSettings,
    assert_source,
    batch_indices,
    fit_final,
    predict_batch,
    reload_best,
    seeded_order,
)
from ..simeck_r3_filtered_arm import config as hardware
from . import config, score

if TYPE_CHECKING:
    from ..cross_structure_state_pair.data import Panel
    from .data import Panels


def _account(meter: Meter, expected: Mapping[str, object]) -> None:
    observed = meter.snapshot()
    if any(observed[f'{state}_{kind}'] != amount for kind, amount in expected.items()
           for state in ('attempted', 'completed')):
        raise ValueError('incorrect meter receipt')


@contextmanager
def _hold_model_reads(store: RunStore, refs: tuple[str, ...], meter: Meter) -> Iterator[None]:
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
            # FileAttributeTagInfo: two DWORDs. Reject directories and reparse points.
            attributes = (ctypes.c_uint32 * 2)()
            if (not inspect(handle, 9, attributes, ctypes.sizeof(attributes))
                    or attributes[0] & 0x410):
                raise ArtifactError('READ_FAILED')
        yield


def _model_metadata(store: RunStore, ref: str) -> tuple[int, int, int, int, int]:
    try:
        info = _location(store._root, store._run_id, ref).lstat()
    except OSError:
        raise ArtifactError('HASH_MISMATCH') from None
    if not stat.S_ISREG(info.st_mode):
        raise ArtifactError('HASH_MISMATCH')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _measure(engine: Engine, panel: Panel, split: str, meter: Meter) -> dict[str, object]:
    rows = config.SPLIT_ROWS[split]
    labels = panel.labels
    if (len(panel) != rows or labels.shape != (rows, 1) or labels.dtype != np.uint8
            or np.any(labels > 1) or np.count_nonzero(labels) != rows // 2):
        raise ValueError('invalid diagnostic labels')
    logits = np.empty_like(labels, dtype=np.float32)
    for indices in batch_indices(rows, config.BATCH_SIZE):
        meter.check()
        inputs, target = panel.batch(indices)
        if (inputs.shape != (len(indices), config.INPUT_BITS) or inputs.dtype != np.float32
                or not np.array_equal(target, labels[indices])):
            raise ValueError('invalid diagnostic batch')
        logits[indices] = predict_batch(engine, inputs, target, meter)
    result = score.measure(labels, logits)
    if not score.valid_metrics(result, rows):
        raise ValueError('invalid diagnostic metrics')
    return result


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Panels],
        make_engine: Callable[[str, dict[str, object]], Engine]) -> None:
    arms: dict[str, dict[str, object]] = {}
    engines: dict[str, Engine] = {}
    checkpoints: dict[str, Best] = {}
    intervals: dict[str, score.Interval] = {}
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    order = seeded_order(config.SPLIT_ROWS['train'], config.ORDER_SEED)
    summary.update(arms=arms, boundary=score.boundaries(intervals), test_admitted=False,
                   active_slot=None, active_panel=None, dev_selections=0)

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot(event: str | None = None) -> None:
        counts = meter.snapshot()
        store.write_snapshot({'counts': counts, 'summary': summary})
        if event is not None:
            meter.check()
            store.append_event({'kind': event, 'counts': counts,
                                'summary': {'slot': summary['active_slot']}})

    phase('KAT')
    assert_source(store)
    snapshot()
    gate(meter)
    kat = config.work_caps()['kat_blocks']
    _account(meter, {'real_blocks': kat, 'null_words': 0, 'optimizer_updates': 0,
                     'forward_rows': 0})
    summary['kat_blocks'] = kat
    phase('ARCHIVES')
    assert_source(store)
    meter.check()
    panels = make_panels(meter)
    summary['data_binding'] = panels.audit
    snapshot('archives_bound')

    for slot in config.SLOTS:
        summary.update(active_slot=slot, active_panel='train')
        phase('TRAIN_PANEL')
        assert_source(store)
        meter.check()
        panel = panels.panel(slot, 'train')
        if len(panel) != config.SPLIT_ROWS['train']:
            raise ValueError('invalid TRAIN size')
        arm: dict[str, object] = {}
        arms[slot] = arm
        phase('ENGINE')
        engine = make_engine(slot, arm)
        if any(engine is prior for prior in engines.values()):
            raise ValueError('reused classifier engine')
        engines[slot] = engine
        best = fit_final(panel, engine, order, slot, arm, summary, settings, meter, store,
                         phase=phase)
        del panel
        if best[0] != f'model/{slot}.pt':
            raise ArtifactError('INVALID_MODEL_REF')
        checkpoints[slot] = best
        reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store,
                    phase=phase)
        summary['active_panel'] = 'dev'
        phase('DEV')
        arm['dev'] = _measure(engine, panels.panel(slot, 'dev'), 'dev', meter)
        assert_source(store)
        meter.check()
        snapshot('dev_complete')

    summary.update(active_slot=None, active_panel=None)
    phase('TEST_READBACK')
    assert_source(store)
    _account(meter, config.counts(test=False))
    refs = tuple(ref for ref, _ in checkpoints.values())
    with _hold_model_reads(store, refs, meter):
        # Bracket all digest reads to detect changes to an already-read checkpoint.
        metadata = {ref: _model_metadata(store, ref) for ref in refs}
        for slot in config.SLOTS:
            meter.check()
            arm = arms[slot]
            if (arm.get('epochs_completed') != settings.epochs
                    or arm.get('best_reloaded') is not True
                    or not score.valid_metrics(arm.get('dev'), config.SPLIT_ROWS['dev'])):
                raise ValueError('incomplete TEST gate')
            ref, digest = checkpoints[slot]
            store.read_model(ref, digest, settings.checkpoint_bytes)
        assert_source(store)
        for ref, expected in metadata.items():
            meter.check()
            if _model_metadata(store, ref) != expected:
                raise ArtifactError('HASH_MISMATCH')
        meter.check()
        panels.admit_test()
        summary['test_admitted'] = True
        snapshot('test_admitted')

    for slot in config.SLOTS:
        summary.update(active_slot=slot, active_panel='test')
        phase('TEST')
        assert_source(store)
        meter.check()
        metrics = _measure(engines[slot], panels.panel(slot, 'test'), 'test', meter)
        correct = metrics['correct']
        if type(correct) is not int:
            raise ValueError('invalid TEST correct count')
        intervals[slot] = score.interval(correct, config.SPLIT_ROWS['test'])
        arms[slot]['test'] = {**metrics, **intervals[slot]}
        snapshot('test_complete')

    phase('ACCOUNTING')
    _account(meter, config.counts())
    assert_source(store)
    meter.check()
    summary.update(phase='COMPLETE', reason='COMPLETE', active_slot=None, active_panel=None,
                   boundary=score.boundaries(intervals), work=config.work_caps())
    store.finalize({'status': 'SUCCEEDED', 'counts': meter.snapshot(), 'summary': summary})


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from . import data, runtime

    device = torch.device(hardware.GPU_DEVICE)
    summary['runtime'] = runtime.configure(device)
    meter.check()
    run(meter, store, summary, gate=data.gate, make_panels=data.production,
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm))
