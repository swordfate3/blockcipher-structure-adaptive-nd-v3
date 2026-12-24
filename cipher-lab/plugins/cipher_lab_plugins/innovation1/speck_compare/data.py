"""Historical TRAIN/DEV readers and one post-reload shared fresh TEST."""
from __future__ import annotations

import io
import math
import re
from collections.abc import Callable
from dataclasses import asdict
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cipher_lab.artifacts import _source

from ..config import canonical
from ..contracts import MAX_CHECKPOINT
from ..data import BlockMeter, Oracle, PrivateSource
from ..four_single.config import PANEL_OVERHEAD
from ..four_single.speck_config import SPECK_R7_DIFFALIGN
from ..four_single.speck_replay import SpeckReplay
from ..single_train.config import BACKEND
from ..single_train.data import PairBatch, Provider
from .config import ARMS, SLOTS, CompareFitRecipe, CompareRecipe, model_spec


def fit_reader(view: CompareFitRecipe, check: Callable[[], None]) -> SpeckReplay:
    if (type(view) is not CompareFitRecipe or view.namespace != SPECK_R7_DIFFALIGN.namespace
            or view.tasks != SPECK_R7_DIFFALIGN.tasks or view.training.epochs != 10):
        raise ValueError('COMPARE_REPLAY_IDENTITY')
    view.to_dict()
    return SpeckReplay(view, check)


def _reloads(recipe: CompareRecipe, reloads: dict[str, Any]) -> None:
    if type(reloads) is not dict or set(reloads) != set(ARMS):
        raise ValueError('TEST_RELOAD_PROOF')
    for arm, slot in zip(ARMS, SLOTS, strict=True):
        proof = reloads[arm]
        if type(proof) is not dict:
            raise ValueError('TEST_RELOAD_PROOF')
        epoch, size = (proof.get(key) for key in ('epoch', 'checkpoint_bytes'))
        bce: Any = proof.get('dev_bce')
        signature = proof.get('optimizer_signature_before')
        if (proof.get('arm') != arm or proof.get('checkpoint_slot') != slot
                or type(epoch) is not int or not 1 <= epoch <= recipe.training.epochs
                or type(size) is not int or not 0 < size <= MAX_CHECKPOINT
                or type(bce) not in (float, int) or not math.isfinite(bce) or bce < 0
                or any(type(v) is not str or re.fullmatch('[a-f0-9]{64}', v) is None
                       for v in (proof.get('checkpoint_sha256'), signature))
                or signature != proof.get('optimizer_signature_after')
                or any(proof.get(k) is not True for k in ('model_preserved', 'optimizer_preserved',
                                                         'parameter_bindings_preserved'))
                or any(proof.get(k) is not False
                       for k in ('optimizer_rebuilt', 'optimizer_rewound'))):
            raise ValueError('TEST_RELOAD_PROOF')


def require_complete(recipe: CompareRecipe, fits: list[dict[str, Any]],
                     reloads: dict[str, Any]) -> None:
    _reloads(recipe, reloads)
    if type(fits) is not list or len(fits) != 2:
        raise ValueError('TEST_ORDER')
    tr = recipe.training
    for arm, slot, fit in zip(ARMS, SLOTS, fits, strict=True):
        updates = tr.epochs * tr.batches_per_epoch
        if (fit.get('arm') != arm or fit.get('status') != 'COMPLETE'
                or type(fit.get('completed_dev_epochs')) is not int
                or fit['completed_dev_epochs'] != tr.epochs
                or len(fit.get('curves', [])) != tr.epochs
                or fit.get('updates') != dict(attempted=updates, completed=updates)
                or type(fit.get('best')) is not dict):
            raise ValueError('TEST_ORDER')
        best, proof = fit['best'], reloads[arm]
        if (best.get('slot') != slot or best.get('ref') != f'model/{slot}.pt'
                or any(proof.get(witness) != best.get(field) for witness, field in (
                    ('checkpoint_sha256', 'sha256'), ('checkpoint_bytes', 'bytes'),
                    ('epoch', 'epoch'), ('dev_bce', 'dev_bce')))):
            raise ValueError('TEST_RELOAD_BINDING')


class SharedTest:
    """A single consumed-on-attempt gate; no fit reader has TEST access."""

    def __init__(self, recipe: CompareRecipe, oracle: Oracle, private: PrivateSource,
                 meter: BlockMeter) -> None:
        self.recipe, self.oracle, self.private, self.meter = recipe, oracle, private, meter
        self._consumed = False
        self._lock = Lock()

    @property
    def consumed(self) -> bool:
        with self._lock:
            return self._consumed

    def test(self, fits: list[dict[str, Any]], reloads: dict[str, Any],
             progress: Callable[[int], None]) -> PairBatch:
        with self._lock:
            if self._consumed:
                raise ValueError('TEST_ORDER')
            require_complete(self.recipe, fits, reloads)
            self._consumed = True
        self.meter.check()
        provider = Provider(self.recipe, self.oracle, self.private, self.meter,
            streams=self.recipe.streams, task=self.recipe.tasks[0], progress=progress)
        return provider.panel('test')


def encode_test(batch: PairBatch, recipe: CompareRecipe, source: dict[str, str], *,
                logits: dict[str, NDArray[np.float64]], best: dict[str, Any]) -> bytes:
    _reloads(recipe, best)
    _source(source)
    groups = recipe.training.test_groups
    if (batch.split, batch.index, batch.namespace, batch.groups) != (
            'test', 0, recipe.namespace, groups):
        raise ValueError('TEST_PANEL_IDENTITY')
    if set(logits) != set(ARMS) or any(
            v.shape != batch.labels.shape or v.dtype != np.float64 or not np.isfinite(v).all()
            for v in logits.values()):
        raise ValueError('TEST_LOGITS')
    metadata = dict(schema=2, family='speck64-matched-compare', method=recipe.method,
        run_id=recipe.run_id, recipe=recipe.to_dict(), backend=BACKEND, source=source,
        task=asdict(recipe.tasks[0]), split='test', namespace=batch.namespace, digest=batch.digest,
        rows=groups, encoding='packed-msb0-single-pair-v1', best=best,
        models={arm: model_spec(arm) for arm in ARMS})
    stream = io.BytesIO()
    np.savez(stream, metadata=np.frombuffer(canonical(metadata).encode('ascii'), dtype=np.uint8),
        ciphertext=batch.ciphertext, labels=batch.labels,
        logits_M=logits['M'], logits_ResNet=logits['ResNet'])
    raw = stream.getvalue()
    if len(raw) > groups * 33 + PANEL_OVERHEAD:
        raise ValueError('TEST_PANEL_SIZE')
    return raw
