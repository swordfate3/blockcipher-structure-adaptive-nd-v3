"""Bind the public routed models to the native FP32 engine and checkpoint identity."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Protocol

import torch
from torch import nn

from ..cube_compare import checkpoint
from ..fit import Floats
from ..present_r3_matched.runtime import _MatchedEngine
from . import config


class RoutedEngine(_MatchedEngine):
    _restored = False
    _active = False

    def restore(self, raw: bytes) -> None:
        if self._restored:
            raise ValueError('model already restored')
        # The optimizer holds its own references to both state and parameters.
        del self._optimizer
        self._model.zero_grad(set_to_none=True)
        self._model.cpu()
        checkpoint.restore(self._model, raw, identity=self._identity,
                           max_bytes=self._checkpoint_bytes)
        self._model.requires_grad_(False).eval()
        self._restored = True

    def activate(self) -> None:
        if not self._restored or self._active:
            raise ValueError('expected a strictly restored CPU model')
        self._model.to(device=self._device, dtype=torch.float32)
        if self._device.type == 'cuda':
            torch.cuda.synchronize(self._device)
        self._active = True

    def predict(self, inputs: Floats) -> Floats:
        if not self._active:
            raise ValueError('activate restored weights before TEST')
        return super().predict(inputs)


class EngineRecipe(Protocol):
    CELLS: dict[str, tuple[str, int, int]]
    PARAMETERS: dict[tuple[str, int], int]
    INIT_SEED: int
    METHOD: str
    WIDTH: int
    CHECKPOINT_BYTES: int


def engine_factory(device: torch.device, *, build: Callable[[str, int, int], nn.Module],
                   wiring_sha: Callable[[str], str], recipe: EngineRecipe = config,
                   observe: Callable[[nn.Module, dict[str, object]], None] | None = None,
                   ) -> Callable[[str, dict[str, object]], RoutedEngine]:
    # The fixed-XOR experiment inherits Routed64's RMSprop options verbatim.
    optimizer = partial(torch.optim.RMSprop, **config.optimizer_options())

    def make(slot: str, arm: dict[str, object]) -> RoutedEngine:
        cipher, rounds, _ = recipe.CELLS[slot]
        network = build(cipher, rounds, recipe.INIT_SEED)
        parameters = sum(p.numel() for p in network.parameters() if p.requires_grad)
        if parameters != recipe.PARAMETERS[cipher, rounds]:
            raise ValueError('unexpected Routed64 parameter count')
        wiring = wiring_sha(cipher)
        if len(wiring) != 64 or any(c not in '0123456789abcdef' for c in wiring):
            raise ValueError('invalid Routed64 wiring SHA-256')
        identity = f'{recipe.METHOD}/{slot}'
        arm.update(parameters=parameters, checkpoint_identity=identity, wiring_sha=wiring)
        if observe is not None:
            observe(network, arm)
        return RoutedEngine(network, device, identity=identity, width=recipe.WIDTH,
                            optimizer_factory=optimizer, clip=None,
                            checkpoint_bytes=recipe.CHECKPOINT_BYTES)

    return make
