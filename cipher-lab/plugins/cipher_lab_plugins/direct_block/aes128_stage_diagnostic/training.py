"""Target-specific e20/retained-TRAIN/DEV/late-TEST sequencing, not a new executor."""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, RunStore, _encode
from cipher_lab.execution import Kind, Meter

from ..aes128_prediction_frontier.training import Measure, Panel, _predict
from ..fit import Engine, FitSettings, assert_source, fit_final, reload_best, seeded_order
from . import config, score


class Panels(Protocol):
    @property
    def key_audit(self) -> dict[str, object]: ...

    def panel(self, target: str, split: str) -> Panel: ...


def public_kat(meter: Meter) -> None:
    """Original one-block AES KAT plus one public initial-layer answer per target."""
    from cipher_lab.ciphers.aes128 import initial_layers

    from ..aes128_prediction_frontier.training import public_kat as original_kat

    original_kat(meter)
    key = bytes.fromhex('2b7e151628aed2a6abf7158809cf4f3c')
    plaintext = np.frombuffer(bytes.fromhex('6bc1bee22e409f96e93d7e117393172a'),
                              dtype=np.uint8).reshape(1, 16)
    answers = {'initial_ark': '40bfabf406ee4d3042ca6b997a5c5816',
               'subbytes': '090862bf6f28e3042c747feeda4a6a47'}
    for target in config.TARGETS:
        meter.reserve('real_blocks', 1)
        outputs = initial_layers(plaintext, key)
        if (set(outputs) != set(config.TARGETS) or outputs[target].dtype != np.uint8
                or outputs[target].shape != (1, 16)
                or outputs[target].tobytes() != bytes.fromhex(answers[target])):
            raise ValueError('public initial-layer KAT mismatch')
        meter.complete('real_blocks', 1)


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Panels],
        make: Callable[[str, dict[str, object]], Engine], measure: Measure = score.measure) -> None:
    """Two fresh fits, one label request/split; cell visible only after all SHA checks."""
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, config.CHECKPOINT_BYTES)
    train_rows = config.SPLIT_ROWS['train']
    if train_rows % settings.batch_size:
        raise ValueError('TRAIN must contain complete batches')
    order = seeded_order(train_rows, config.ORDER_SEED)
    arms: dict[str, dict[str, object]] = {}
    cells: dict[str, object] = {}
    summary.update(arms=arms, cells=cells, active_slot=None, kat_blocks=0)
    expected: dict[Kind, int] = dict.fromkeys(
        ('real_blocks', 'null_words', 'optimizer_updates', 'forward_rows'), 0)

    def phase(name: str) -> None:
        summary['phase'] = name

    def check() -> dict[str, object]:
        meter.check()
        assert_source(store)
        meter.check()
        counts = meter.snapshot()
        if any(counts[f'{stage}_{kind}'] != n for kind, n in expected.items()
               for stage in ('attempted', 'completed')):
            raise ValueError('stage diagnostic work count mismatch')
        return counts

    phase('KAT')
    check()
    gate(meter)
    expected['real_blocks'] += config.KAT_BLOCKS
    check()
    summary.update(public_kat='PASSED', kat_blocks=config.KAT_BLOCKS)
    phase('PANELS')
    panels = make_panels(meter)
    check()
    if panels.key_audit != {'key_ids': ['K01'], 'key_batch_sha256': config.KEY_BATCH_SHA256}:
        raise ValueError('invalid public key audit')
    summary['key_audit'] = {'key_ids': ['K01'], 'key_batch_sha256': config.KEY_BATCH_SHA256}
    store.write_snapshot({'summary': summary, 'counts': check()})

    def load(target: str, split: str, audit: dict[str, object]) -> Panel:
        phase(f'{split.upper()}_LABELS')
        check()
        panel = panels.panel(target, split)
        rows = config.SPLIT_ROWS[split]
        expected['real_blocks'] += rows
        check()
        if (len(panel) != rows or panel.labels.shape != (rows, 128)
                or panel.labels.dtype != np.uint8 or np.any(panel.labels > 1)
                or panel.plaintext_sha256 != config.PLAINTEXT_SHA256[split]):
            raise ValueError('invalid historical target panel')
        audit[split] = {'rows': rows, 'plaintext_sha256': panel.plaintext_sha256}
        return panel

    def evaluate(panel: Panel, engine: Engine, split: str,
                 positive_counts: object) -> dict[str, object]:
        phase(f'{split.upper()}_SCORE')
        logits = _predict(panel, engine, settings.batch_size, meter)
        expected['forward_rows'] += len(panel)
        check()
        value = measure(panel.labels, logits, positive_counts=positive_counts,
                        train_rows=train_rows)
        if not score.valid_metrics(value, len(panel)):
            raise ValueError(f'invalid {split.upper()} aggregate')
        check()
        return value

    for target in config.TARGETS:
        summary['active_slot'] = target
        arm: dict[str, object] = {'target': target, 'key_slot': 1}
        arms[target] = arm
        audit: dict[str, object] = {}
        train = load(target, 'train', audit)
        positive_counts = train.labels.sum(axis=0, dtype=np.int64)
        phase('MODEL')
        engine = make(target, arm)
        if arm.get('checkpoint_identity') != f'{config.METHOD}/{target}/e20':
            raise ValueError('invalid target checkpoint identity')
        ref, digest = fit_final(train, engine, order, target, arm, summary, settings, meter,
                                store, phase=phase)
        expected['optimizer_updates'] += settings.epochs * (train_rows // settings.batch_size)
        expected['forward_rows'] += settings.epochs * train_rows
        check()
        if ref != f'model/{target}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete target fit')
        reload_best(engine, (ref, digest), arm, summary, settings.checkpoint_bytes,
                    meter, store, phase=phase)
        train_result = evaluate(train, engine, 'train', positive_counts)
        del train
        dev = load(target, 'dev', audit)
        dev_result = evaluate(dev, engine, 'dev', positive_counts)
        del dev
        phase('TEST_ADMISSION')
        check()
        store.read_model(ref, digest, settings.checkpoint_bytes)
        check()
        test = load(target, 'test', audit)
        test_result = evaluate(test, engine, 'test', positive_counts)
        del test, engine, positive_counts
        phase('CELL_COMMIT')
        store.read_model(ref, digest, settings.checkpoint_bytes)
        proposed = {**cells, target: {'train': train_result, 'dev': dev_result,
                                    'test': test_result, 'panel_audit': audit}}
        if len(_encode({'cells': proposed})) > _MAX_FAILURE_EVIDENCE:
            raise ValueError('cell evidence exceeds RunStore failure record ceiling')
        counts = check()
        store.write_snapshot({'summary': {**summary, 'cells': proposed}, 'counts': counts})
        cells[target] = proposed[target]
    summary.update(phase='COMPLETE', active_slot=None)
    check()


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..cube_compare.engine import configure_runtime
    from . import data, runtime

    summary['runtime'] = configure_runtime()
    device = torch.device(config.GPU_DEVICE)
    run(meter, store, summary, gate=public_kat, make_panels=data.production,
        make=lambda target, arm: runtime.make_engine(device, target, arm))
