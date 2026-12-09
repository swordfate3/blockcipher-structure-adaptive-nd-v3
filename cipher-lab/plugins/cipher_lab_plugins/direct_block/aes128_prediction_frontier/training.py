"""Own the metered fixed-epoch fit and the late TEST boundary for each slot."""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

import numpy as np

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, RunStore, _encode
from cipher_lab.execution import Kind, Meter

from ..fit import (
    BatchPanel,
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
from . import config, score

_BLOCK_BITS = config.INPUT_BITS


class Panel(BatchPanel, Protocol):
    @property
    def labels(self) -> Labels: ...

    @property
    def plaintext_sha256(self) -> str: ...

class Panels(Protocol):
    # Optional key_audit is read with getattr; synthetic providers may omit it.
    def panel(self, key_slot: int, rounds: int, split: str) -> Panel: ...


class Measure(Protocol):
    def __call__(self, labels: Labels, logits: Floats, *, positive_counts: object,
                 train_rows: int) -> dict[str, object]: ...


def public_kat(meter: Meter) -> None:
    """One NIST AES_Core128 fixture spanning R0, R1–R4, and the final ciphertext."""
    from cipher_lab.ciphers.aes128 import encrypt_prefixes

    key = bytes.fromhex('2b7e1516 28aed2a6 abf71588 09cf4f3c')
    plaintext = bytes.fromhex('6bc1bee2 2e409f96 e93d7e11 7393172a')
    expected = {
        0: bytes.fromhex('40bfabf4 06ee4d30 42ca6b99 7a5c5816'),
        1: bytes.fromhex('f265e8d5 1fd2397b c3b9976d 9076505c'),
        2: bytes.fromhex('fdf37cdb 4b0c8c1b f7fcd8e9 4aa9bbf8'),
        3: bytes.fromhex('acd1ec9c a242e2c3 1f690f7a b704b90f'),
        4: bytes.fromhex('a2616e5f 44a54d39 c029e200 92b764e9'),
        10: bytes.fromhex('3ad77bb4 0d7a3660 a89ecaf3 2466ef97'),
    }
    meter.reserve('real_blocks', config.KAT_BLOCKS)
    states = encrypt_prefixes(np.frombuffer(plaintext, dtype=np.uint8).reshape(1, 16),
                              key, tuple(expected))
    if set(states) != set(expected) or any(
        states[r].shape != (1, 16) or states[r].dtype != np.uint8
        or states[r].tobytes() != answer for r, answer in expected.items()
    ):
        raise ValueError('public AES KAT mismatch')
    meter.complete('real_blocks', config.KAT_BLOCKS)


def _predict(panel: Panel, engine: Engine, batch_size: int, meter: Meter) -> Floats:
    logits = np.empty((len(panel), _BLOCK_BITS), dtype=np.float32)
    for at in batch_indices(len(panel), batch_size):
        meter.check()
        inputs, labels = panel.batch(at)
        shape = (len(at), _BLOCK_BITS)
        if inputs.shape != shape or labels.shape != shape:
            raise ValueError('invalid evaluation batch shape')
        logits[at] = predict_batch(engine, inputs, labels, meter)
    return logits


def run(meter: Meter, store: RunStore, summary: dict[str, object], *,
        gate: Callable[[Meter], None], make_panels: Callable[[Meter], Panels],
        make: Callable[[str, dict[str, object]], Engine], measure: Measure = score.measure,
        require_key_audit: bool = False, checkpoint_bytes: int = config.CHECKPOINT_BYTES) -> None:
    """Commit a cell only when its restored checkpoint and both scores verify."""
    settings = FitSettings(config.EPOCHS, config.BATCH_SIZE, checkpoint_bytes)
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
        if any(counts[f'{stage}_{kind}'] != amount for kind, amount in expected.items()
               for stage in ('attempted', 'completed')):
            raise ValueError('AES work count mismatch')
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
    key_audit = getattr(panels, 'key_audit', None)
    if key_audit is not None or require_key_audit:
        if (type(key_audit) is not dict
                or set(key_audit) != {'key_ids', 'key_batch_sha256'}
                or type(key_audit['key_ids']) is not list
                or key_audit['key_ids'] != ['K01', 'K02']
                or type(key_audit['key_batch_sha256']) is not str
                or re.fullmatch(r'[0-9a-f]{64}', key_audit['key_batch_sha256']) is None):
            raise ValueError('invalid public key audit')
        # Detach and whitelist before any label request; no archive bytes or path.
        summary['key_audit'] = {'key_ids': ['K01', 'K02'],
                                'key_batch_sha256': key_audit['key_batch_sha256']}
        store.write_snapshot({'summary': summary, 'counts': check()})
    plaintexts: dict[tuple[int, str], str] = {}

    def load(key: int, rounds: int, split: str, audit: dict[str, object]) -> Panel:
        phase(f'{split.upper()}_LABELS')
        check()
        panel = panels.panel(key, rounds, split)
        rows = config.SPLIT_ROWS[split]
        expected['real_blocks'] += rows
        check()
        if (len(panel) != rows or panel.labels.shape != (rows, _BLOCK_BITS)
                or panel.labels.dtype != np.uint8 or np.any(panel.labels > 1)):
            raise ValueError('invalid AES panel')
        digest = panel.plaintext_sha256
        if plaintexts.setdefault((key, split), digest) != digest:
            raise ValueError('inconsistent plaintext panel across round exits')
        audit[split] = {'rows': rows, 'plaintext_sha256': digest}
        return panel

    for slot in config.SLOTS:
        key, rounds = config.CELLS[slot]
        summary['active_slot'] = slot
        arm: dict[str, object] = {'key_slot': key, 'rounds': rounds}
        arms[slot] = arm
        audit: dict[str, object] = {}
        train = load(key, rounds, 'train', audit)
        positive_counts = train.labels.sum(axis=0, dtype=np.int64)
        phase('MODEL')
        engine = make(slot, arm)
        ref, digest = fit_final(train, engine, order, slot, arm, summary, settings, meter,
                                store, phase=phase)
        del train
        expected['optimizer_updates'] += settings.epochs * (train_rows // settings.batch_size)
        expected['forward_rows'] += settings.epochs * train_rows
        check()
        if ref != f'model/{slot}.pt' or arm['epochs_completed'] != settings.epochs:
            raise ValueError('incomplete AES fit')
        reload_best(engine, (ref, digest), arm, summary, settings.checkpoint_bytes,
                    meter, store, phase=phase)

        dev = load(key, rounds, 'dev', audit)
        phase('DEV_SCORE')
        logits = _predict(dev, engine, settings.batch_size, meter)
        expected['forward_rows'] += len(dev)
        check()
        dev_result = measure(dev.labels, logits, positive_counts=positive_counts,
                             train_rows=train_rows)
        if not score.valid_metrics(dev_result, len(dev)):
            raise ValueError('invalid DEV aggregate')
        del dev, logits
        phase('TEST_ADMISSION')
        check()
        store.read_model(ref, digest, settings.checkpoint_bytes)

        test = load(key, rounds, 'test', audit)
        phase('TEST_SCORE')
        logits = _predict(test, engine, settings.batch_size, meter)
        expected['forward_rows'] += len(test)
        check()
        test_result = measure(test.labels, logits, positive_counts=positive_counts,
                              train_rows=train_rows)
        if not score.valid_metrics(test_result, len(test)):
            raise ValueError('invalid TEST aggregate')
        del test, logits, engine, positive_counts
        phase('CELL_COMMIT')
        store.read_model(ref, digest, settings.checkpoint_bytes)
        proposed = {**cells, slot: {'dev': dev_result, 'test': test_result, 'panel_audit': audit}}
        if len(_encode({'cells': proposed})) > _MAX_FAILURE_EVIDENCE:
            raise ValueError('cell evidence exceeds RunStore failure record ceiling')
        counts = check()
        store.write_snapshot({'summary': {**summary, 'cells': proposed}, 'counts': counts})
        cells[slot] = proposed[slot]

    summary.update(phase='COMPLETE', active_slot=None)
    check()


def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..cube_compare.engine import configure_runtime
    from . import data, runtime

    summary['runtime'] = configure_runtime()
    device = torch.device(config.GPU_DEVICE)
    run(meter, store, summary, gate=public_kat, make_panels=data.production,
        make=lambda slot, arm: runtime.make_engine(device, slot, arm), require_key_audit=True)
