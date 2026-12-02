"""Fit-local historical TRAIN/DEV replay and the outer run's one fresh TEST."""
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

from ..config import canonical
from ..contracts import MAX_CHECKPOINT
from ..data import BlockMeter, Oracle, PrivateSource
from ..single_train.config import BACKEND
from ..single_train.data import PairBatch, Provider
from .config import PANEL_OVERHEAD
from .speck_config import SPECK_R7_DIFFALIGN
from .speck_replay import SpeckReplay
from .speck_tuning_config import (
    FINAL_KEY,
    FitSpec,
    SpeckTuningRecipe,
    TuningFitRecipe,
    fit_recipe,
)

FAMILY = 'speck64-tuning-M'


def fit_reader(view: TuningFitRecipe, check: Callable[[], None]) -> SpeckReplay:
    """Each call creates an unbound reader with a fresh local cycle counter."""
    if (type(view) is not TuningFitRecipe or view.namespace != SPECK_R7_DIFFALIGN.namespace
            or view.tasks != SPECK_R7_DIFFALIGN.tasks):
        raise ValueError('FIT_REPLAY_IDENTITY')
    view.to_dict()  # Validate the registered fit and its epoch limit at consumption.
    return SpeckReplay(view, check)


def _require_final_reload(recipe: SpeckTuningRecipe, fit: FitSpec, reload: dict[str, Any]) -> None:
    fit_recipe(recipe, fit)
    if fit.key != FINAL_KEY or type(reload) is not dict:
        raise ValueError('TEST_ORDER')
    epoch, size = (reload.get(key) for key in ('epoch', 'checkpoint_bytes'))
    bce: Any = reload.get('dev_bce')
    signature = reload.get('optimizer_signature_before')
    if (canonical(reload.get('fit')) != canonical(fit.to_dict())
            or reload.get('checkpoint_slot') != fit.checkpoint_slot
            or type(epoch) is not int or not 1 <= epoch <= fit.epochs
            or type(size) is not int or not 0 < size <= MAX_CHECKPOINT
            or type(bce) not in (int, float) or not math.isfinite(bce) or bce < 0
            or any(type(v) is not str or re.fullmatch('[a-f0-9]{64}', v) is None
                   for v in (reload.get('checkpoint_sha256'), signature))
            or signature != reload.get('optimizer_signature_after')
            or any(reload.get(key) is not True for key in (
                'model_preserved', 'optimizer_preserved', 'parameter_bindings_preserved'))
            or any(reload.get(key) is not False for key in ('optimizer_rebuilt', 'optimizer_rewound'))):
        raise ValueError('TEST_RELOAD_PROOF')


class FinalTest:
    """One gate per tuning run, held by the controller for the entire run."""

    def __init__(self, recipe: SpeckTuningRecipe, oracle: Oracle, private: PrivateSource,
                 meter: BlockMeter) -> None:
        self._recipe, self._oracle, self._private, self._meter = recipe, oracle, private, meter
        self._consumed = False
        self._lock = Lock()

    @property
    def consumed(self) -> bool:
        with self._lock:
            return self._consumed

    def test(self, fit: FitSpec, completed_epochs: int, reload: dict[str, Any],
             progress: Callable[[int], None]) -> PairBatch:
        with self._lock:
            if self._consumed or type(completed_epochs) is not int or completed_epochs != fit.epochs:
                raise ValueError('TEST_ORDER')
            _require_final_reload(self._recipe, fit, reload)
            self._consumed = True
        self._meter.check()
        provider = Provider(self._recipe, self._oracle, self._private, self._meter,
                            streams=self._recipe.streams, task=self._recipe.tasks[0],
                            progress=progress)
        return provider.panel('test')


def encode_panel(batch: PairBatch, recipe: SpeckTuningRecipe, fit: FitSpec,
                 source: dict[str, str], *, logits: NDArray[np.float64],
                 best: dict[str, Any]) -> bytes:
    """Encode only the final fit's scored TEST under the new owner identity."""
    _require_final_reload(recipe, fit, best)
    groups = recipe.training.test_groups
    if (batch.split, batch.index, batch.namespace, batch.groups) != ('test', 0, recipe.namespace, groups):
        raise ValueError('PANEL_IDENTITY')
    if logits.shape != batch.labels.shape or logits.dtype != np.float64 or not np.isfinite(logits).all():
        raise ValueError('TEST_LOGITS')
    task = recipe.tasks[0]
    metadata = dict(schema=2, family=FAMILY, method=recipe.method, run_id=recipe.run_id,
        recipe=recipe.to_dict(), backend=BACKEND, source=source, cipher=task.cipher, task=asdict(task),
        fit=fit.to_dict(), split=batch.split, namespace=batch.namespace, digest=batch.digest,
        rows=groups, encoding='packed-msb0-single-pair-v1', best=best)
    stream = io.BytesIO()
    np.savez(stream, metadata=np.frombuffer(canonical(metadata).encode('ascii'), dtype=np.uint8),
        ciphertext=batch.ciphertext, labels=batch.labels, logits=logits)
    raw = stream.getvalue()
    if len(raw) > groups * 25 + PANEL_OVERHEAD:
        raise ValueError('PANEL_SIZE')
    return raw
