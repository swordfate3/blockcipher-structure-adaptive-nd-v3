"""Own fixed-epoch fits and the per-cipher TEST admission boundary."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from typing import TYPE_CHECKING, Protocol, cast

from . import config

if TYPE_CHECKING:
    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Meter

    from ..fit import BatchPanel, Engine, Floats, Labels

    class Panel(BatchPanel, Protocol):
        @property
        def labels(self) -> Labels: ...

    class Panels(Protocol):
        @property
        def audit(self) -> dict[str, object]: ...

        def panel(self, split: str, rounds: int) -> Panel: ...


type Measure = Callable[[Labels, Floats], dict[str, object]]
type Score = Callable[[Labels, Floats, Floats], dict[str, object]]
type Validate = Callable[[object, int], bool]

_STATUSES = ('attempted', 'completed')


def empty_work() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in _STATUSES for unit in config.work_caps()}


@contextmanager
def _track(meter: Meter, work: dict[str, int], unit: str, kind: str) -> Iterator[None]:
    before = meter.snapshot()
    try:
        yield
    finally:
        after = meter.snapshot()
        for status in _STATUSES:
            key = f'{status}_{kind}'
            work[f'{status}_{unit}'] += cast(int, after[key]) - cast(int, before[key])


def _require(actual: Mapping[str, object], expected: Mapping[str, int]) -> None:
    if any(actual[f'{status}_{kind}'] != value for status in _STATUSES
           for kind, value in expected.items()):
        raise ValueError('work count mismatch')


def _panels(provider: Panels, split: str, rows: int) -> tuple[Panel, Panel]:
    import numpy as np

    outputs = tuple(provider.panel(split, rounds) for rounds in config.ROUNDS)
    c7, c10 = outputs
    for panel in outputs:
        labels = panel.labels
        if (len(panel) != rows or labels.dtype != np.uint8
                or labels.shape not in ((rows,), (rows, 1))
                or np.any(labels > 1) or np.count_nonzero(labels) != rows // 2):
            raise ValueError('invalid panel labels')
    if not np.array_equal(c7.labels, c10.labels):
        raise ValueError('misaligned panel labels')
    return c7, c10


def _predict(engine: Engine, panel: Panel, meter: Meter) -> Floats:
    import numpy as np

    from ..fit import batch_indices, predict_batch

    labels = panel.labels
    logits = np.empty(labels.shape, dtype=np.float32)
    for at in batch_indices(len(panel), config.BATCH_SIZE):
        meter.check()
        inputs, batch_labels = panel.batch(at)
        if (inputs.shape != (len(at), config.INPUT_BITS) or inputs.dtype != np.float32
                or not np.array_equal(batch_labels, labels[at])):
            raise ValueError('invalid prediction batch')
        logits[at] = predict_batch(engine, inputs, batch_labels, meter)
    return logits


def run(
    meter: Meter, store: RunStore, summary: dict[str, object], *,
    kat_blocks: Mapping[str, int], gate: Callable[[str], int],
    make_panels: Callable[[str, Meter], Panels],
    make_engine: Callable[[str, dict[str, object]], Engine],
    measure: Measure, score_test: Score, valid_metrics: Validate, valid_test: Validate,
) -> None:
    from ..fit import Best, FitSettings, assert_source, fit_final, reload_best, seeded_order

    if (set(kat_blocks) != set(config.CIPHERS)
            or any(type(n) is not int or not 0 < n <= config.KAT_BLOCK_LIMIT
                   for n in kat_blocks.values())):
        raise ValueError('invalid public gate counts')
    rows = config.SPLIT_ROWS
    if any(type(n) is not int or n <= 0 or n % 2 for n in rows.values()):
        raise ValueError('invalid split sizes')
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    order = seeded_order(rows['train'], config.ORDER_SEED)
    arms: dict[str, dict[str, object]] = {}
    ciphers: dict[str, object] = {}
    panel_audit: dict[str, object] = {}
    kat: dict[str, object] = {}
    work = empty_work()
    summary.update(arms=arms, ciphers=ciphers, panel_audit=panel_audit, kat=kat, work=work)

    def phase(name: str) -> None:
        summary['phase'] = name

    def snapshot() -> None:
        store.write_snapshot({'counts': meter.snapshot(), 'summary': summary})

    def admit(provider: Panels, cipher: str, split: str) -> tuple[Panel, Panel]:
        phase(split.upper() + '_PANEL')
        summary['active_panel'] = split
        assert_source(store)
        meter.check()
        snapshot()
        before = dict(work)
        try:
            with _track(meter, work, 'suffix_endpoints', 'real_blocks'):
                panels = _panels(provider, split, rows[split])
        finally:
            panel_audit[cipher] = deepcopy(provider.audit)
            snapshot()
        if any(work[key] - before[key] != 4 * rows[split]
               for key in ('attempted_suffix_endpoints', 'completed_suffix_endpoints')):
            raise ValueError('incorrect suffix endpoint count')
        meter.check()
        return panels

    def run_cipher(cipher: str) -> None:
        summary.update(active_cipher=cipher, active_slot=None, active_panel=None,
                       test_admitted=False)
        phase('KAT')
        receipt: dict[str, object] = {
            'expected_blocks': kat_blocks[cipher], 'verified_blocks': None,
        }
        kat[cipher] = receipt
        assert_source(store)
        snapshot()
        with _track(meter, work, 'kat_blocks', 'real_blocks'):
            meter.reserve('real_blocks', kat_blocks[cipher])
            blocks = gate(cipher)
            if type(blocks) is not int or blocks != kat_blocks[cipher]:
                raise ValueError('incorrect public gate receipt')
            meter.complete('real_blocks', blocks)
        receipt['verified_blocks'] = blocks
        snapshot()
        meter.check()
        phase('PANELS')
        provider = make_panels(cipher, meter)
        train = admit(provider, cipher, 'train')
        dev = admit(provider, cipher, 'dev')

        prepared: list[tuple[Engine, Best, dict[str, object]]] = []
        for rounds, train_panel in zip(config.ROUNDS, train, strict=True):
            slot = f'{cipher}-c{rounds}'
            arm: dict[str, object] = {}
            arms[slot] = arm
            summary.update(active_slot=slot, active_panel='train')
            phase('FIT')
            meter.check()
            work['attempted_fits'] += 1
            snapshot()
            engine = make_engine(slot, arm)
            with _track(meter, work, 'train_presentations', 'forward_rows'):
                best = fit_final(train_panel, engine, order, slot, arm, summary,
                                 settings, meter, store, phase=phase)
            if best[0] != f'model/{slot}.pt':
                raise ValueError('incorrect arm archive reference')
            work['completed_fits'] += 1
            prepared.append((engine, best, arm))
            snapshot()

        if prepared[0][0] is prepared[1][0]:
            raise ValueError('arms must use distinct engines')
        for rounds, panel, (engine, best, arm) in zip(config.ROUNDS, dev, prepared, strict=True):
            summary.update(active_slot=f'{cipher}-c{rounds}', active_panel='dev')
            reload_best(engine, best, arm, summary, settings.checkpoint_bytes, meter, store,
                        phase=phase)
            phase('DEV')
            with _track(meter, work, 'dev_forward_pairs', 'forward_rows'):
                logits = _predict(engine, panel, meter)
            metrics = measure(panel.labels, logits)
            if not valid_metrics(metrics, rows['dev']):
                raise ValueError('invalid DEV metrics')
            arm['dev'] = metrics
            meter.check()
            snapshot()
        del train, dev

        # DEV can take time. Recheck both saved digests at the TEST boundary.
        phase('TEST_READBACK')
        summary['active_slot'] = None
        assert_source(store)
        for _, (ref, digest), _ in prepared:
            meter.check()
            store.read_model(ref, digest, settings.checkpoint_bytes)
        meter.check()
        summary['test_admitted'] = True
        c7, c10 = admit(provider, cipher, 'test')
        phase('TEST')
        with _track(meter, work, 'test_forward_pairs', 'forward_rows'):
            logits7 = _predict(prepared[0][0], c7, meter)
            logits10 = _predict(prepared[1][0], c10, meter)
        paired = score_test(c7.labels, logits7, logits10)
        if not valid_test(paired, rows['test']):
            raise ValueError('invalid TEST metrics')
        assert_source(store)
        meter.check()
        ciphers[cipher] = {'panel_audit': panel_audit[cipher], 'test': paired}
        phase('CIPHER_COMPLETE')
        snapshot()

    for cipher in config.CIPHERS:
        with meter.cumulative_budget(wall_seconds=config.CIPHER_WALL_SECONDS,
                                     cpu_seconds=config.CIPHER_CPU_SECONDS):
            run_cipher(cipher)

    phase('ACCOUNTING')
    expected = config.work_caps()
    expected['kat_blocks'] = sum(kat_blocks.values())
    _require(work, expected)
    caps = config.count_caps()
    _require(meter.snapshot(), {
        'real_blocks': expected['suffix_endpoints'] + expected['kat_blocks'],
        'null_words': caps['null_words'],
        'optimizer_updates': caps['optimizer_updates'],
        'forward_rows': caps['forward_rows'],
    })
    assert_source(store)
    meter.check()
    summary.update(phase='COMPLETE', active_cipher=None, active_panel=None, active_slot=None,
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

    from ..cube_compare.resources import device_identity

    visible = torch.cuda.device_count()
    if type(visible) is not int or visible != 1:
        raise ValueError('unexpected CUDA device count')
    identity = device_identity()
    free, _ = torch.cuda.mem_get_info(config.GPU_DEVICE)
    if type(free) is not int or free < config.GPU_FREE_BYTES:
        raise ValueError('insufficient CUDA memory')
    summary['device'] = {**identity, 'visible_count': visible, 'free_bytes': free}
    meter.check()

    from cipher_lab.ciphers.suffix64 import KAT_BLOCKS, verify_public

    from . import data, runtime, score

    summary['phase'] = 'RUNTIME'
    device = runtime.device()
    summary['runtime'] = runtime.configure(device)
    meter.check()
    run(meter, store, summary, kat_blocks=KAT_BLOCKS, gate=verify_public,
        make_panels=data.production,
        make_engine=lambda slot, arm: runtime.make_engine(device, slot, arm),
        measure=score.measure, score_test=score.test,
        valid_metrics=score.valid_metrics, valid_test=score.valid_test)
