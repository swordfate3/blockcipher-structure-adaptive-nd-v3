"""Bind the matched initialization and checkpoint identity to each slot."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from ..checkpoint import canonical
from ..config import Task
from ..present_card_fresh import config as pure
from ..present_card_fresh import model, weights
from ..present_card_per_pair_key import config as paired_config
from ..present_card_per_pair_key import runtime as paired
from . import config


def _identity(slot: str, source: Mapping[str, str], run_id: str, epoch: int, bce: float,
              initial: str, geometry: Mapping[str, str]) -> dict[str, Any]:
    seed, condition, repeat = config.slot_identity(slot)
    if run_id != config.RUN_ID:
        raise ValueError('CHECKPOINT_IDENTITY')
    identity = weights.identity(pure.SLOT, source, run_id, epoch, bce, initial, geometry)
    identity.update(method=config.METHOD, slot=slot, recipe=config.recipe(),
                    seed=seed, condition=condition, repeat=repeat)
    return identity


def _require_identity(slot: str, metadata: dict[str, Any]) -> None:
    try:
        expected = _identity(slot, metadata['source'], metadata['run_id'], metadata['epoch'],
                             metadata['bce'], metadata['initial_sha256'], metadata['geometry'])
        if canonical(expected) != canonical(metadata):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        raise ValueError('CHECKPOINT_IDENTITY') from None


class Runtime(paired.Runtime):
    _require_identity = staticmethod(_require_identity)

    def __init__(self, slot: str, *, origin: int) -> None:
        self._seed, _, _ = config.slot_identity(slot)
        super().__init__(slot, origin=origin)

    def _input_domain(self, slot: str) -> tuple[Task, None]:
        return super()._input_domain(paired_config.FIXED)

    def _build_cpu(self) -> model.Classifier:
        return model.build(init_seed=self._seed)


class FitRuntime(paired.FitRuntime):
    def __init__(self, slot: str, arm: dict[str, object], train: bool, *,
                 source: dict[str, str], run_id: str, origin: int) -> None:
        self._runtime = Runtime(slot, origin=origin)
        self._slot, self._arm, self._source, self._run_id = slot, arm, dict(source), run_id
        if train:
            self._runtime.start()

    def _metadata(self, point: object) -> dict[str, Any]:
        if not isinstance(point, dict) or type(point.get('epoch')) is not int:
            raise ValueError('MISSING_DEV_SELECTION')
        if type(point.get('step')) is not int or point['step'] != pure._steps(point['epoch']):
            raise ValueError('INVALID_DEV_STEP')
        return _identity(self._slot, self._source, self._run_id, point['epoch'], point['bce'],
                         cast(str, self._arm['initial_sha256']),
                         cast('dict[str, str]', self._arm['geometry']))
