"""Bounded stage pools. Historical reader is reused, never old weights or TEST."""
from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import asdict, replace
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from ..config import Task, canonical
from ..data import BlockMeter, Oracle, PrivateSource
from ..single_train.config import BACKEND
from ..single_train.data import PairBatch
from .config import PANEL_OVERHEAD
from .data import Pools
from .speck_curriculum_config import SpeckCurriculumRecipe, SpeckStage, stage_recipe
from .speck_replay import SpeckReplay


class CurriculumPools:
    """Only one stage's numeric arrays retained; preflight releases all arrays."""

    def __init__(self, recipe: SpeckCurriculumRecipe, meter: BlockMeter) -> None:
        self.recipe, self.meter = recipe, meter
        self._preflight = False
        self._next = 0
        self._active: SpeckStage | None = None
        self._pool: Pools | SpeckReplay | None = None
        self._science: tuple[Oracle, PrivateSource] | None = None
        self._test = False

    def preflight(self, visit: Callable[[str], None]) -> dict[str, Any]:
        if self._preflight:
            raise ValueError('POOL_ORDER')
        reader = SpeckReplay(stage_recipe(self.recipe, self.recipe.stages[2]), self.meter.check)
        dev, evidence = reader.bind(visit)
        reader.release_train()
        del dev, reader
        self._preflight = True
        return cast(dict[str, Any], evidence['SPECK'])

    def attach_science(self, oracle: Oracle, private: PrivateSource) -> None:
        if not self._preflight or self._science is not None:
            raise ValueError('POOL_ORDER')
        self._science = oracle, private

    def enter(self, stage: SpeckStage, progress: Callable[[int], None],
              visit: Callable[[str], None]) -> tuple[PairBatch | None, PairBatch, dict[str, Any]]:
        if (not self._preflight or self._science is None or self._pool is not None
                or self._next >= len(self.recipe.stages)
                or stage != self.recipe.stages[self._next]):
            raise ValueError('STAGE_POOL_ORDER')
        view = stage_recipe(self.recipe, stage)
        self._active = stage
        if stage.key == 'r7':
            reader = SpeckReplay(view, self.meter.check)
            self._pool = reader
            dev, evidence = reader.bind(visit)  # re-pin source at entry, after r6 reload
            return None, dev['SPECK'], evidence['SPECK']
        oracle, private = self._science
        pool = Pools(view, {'SPECK': oracle}, private, self.meter)
        self._pool = pool
        train, dev_panel = pool.collect(stage.task, progress)
        return train, dev_panel, {}

    def activate(self) -> None:
        if self._pool is None:
            raise ValueError('POOL_NOT_READY')
        self._pool.activate()

    def train(self, task: Task, cycle: int) -> PairBatch:
        if self._pool is None or self._active is None or task != self._active.task:
            raise ValueError('POOL_NOT_READY')
        return self._pool.train(task, cycle)

    def release_stage(self, stage: SpeckStage) -> None:
        if self._active != stage or self._pool is None:
            raise ValueError('STAGE_POOL_ORDER')
        self._pool.release_train()
        self._pool = None
        self._active = None
        self._next += 1

    def test(self, task: Task, progress: Callable[[int], None]) -> PairBatch:
        if (self._next != 3 or self._pool is not None or self._science is None
                or task != self.recipe.stages[2].task or self._test):
            raise ValueError('TEST_ORDER')
        self._test = True
        oracle, private = self._science
        # Reuse exactly the ordinary fresh TEST provider path, but with the new
        # owner namespace (not the historical r7 TRAIN/DEV namespace).
        view = replace(stage_recipe(self.recipe, self.recipe.stages[2]),
                       namespace=self.recipe.namespace, pool_source=None)
        pool = Pools(view, {'SPECK': oracle}, private, self.meter)
        pool.release_train()
        return pool.test(task, progress)


def encode_panel(batch: PairBatch, recipe: SpeckCurriculumRecipe, stage: SpeckStage,
                 source: dict[str, str], *, logits: NDArray[np.float64] | None = None,
                 best: dict[str, Any] | None = None) -> bytes:
    """New schema only; the legacy panel codec and bytes are untouched."""
    tr = recipe.training
    scored = batch.split == 'test'
    groups = {'train': tr.batch_groups * tr.batches_per_epoch,
              'dev': tr.dev_groups, 'test': tr.test_groups}[batch.split]
    namespace = recipe.namespace if scored else stage.namespace
    if (stage not in recipe.stages or batch.index != 0 or batch.groups != groups
            or batch.namespace != namespace or scored != (logits is not None)
            or scored != (best is not None) or (scored != (stage.key == 'r7'))):
        # r7 TRAIN/DEV are read-only reused references, never encoded here.
        raise ValueError('PANEL_IDENTITY')
    meta = dict(schema=2, method=recipe.method, run_id=recipe.run_id, recipe=recipe.to_dict(),
                backend=BACKEND, source=source, cipher=stage.task.cipher, task=asdict(stage.task),
                stage=asdict(stage), split=batch.split, namespace=batch.namespace,
                digest=batch.digest, rows=batch.groups, encoding='packed-msb0-single-pair-v1')
    arrays: dict[str, Any] = dict(ciphertext=batch.ciphertext, labels=batch.labels)
    if logits is not None:
        if (logits.shape != batch.labels.shape or logits.dtype != np.float64
                or not np.isfinite(logits).all()):
            raise ValueError('TEST_LOGITS')
        arrays['logits'] = logits
        meta['best'] = best
    stream = io.BytesIO()
    np.savez(stream, metadata=np.frombuffer(canonical(meta).encode('ascii'), dtype=np.uint8),
             **arrays)
    raw = stream.getvalue()
    if len(raw) > groups * (25 if scored else 17) + PANEL_OVERHEAD:
        raise ValueError('PANEL_SIZE')
    return raw
