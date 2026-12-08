"""Strict classifier restores plus the existing full frozen R3 predictor."""
from __future__ import annotations

from functools import partial

import torch
from torch import nn

from ..cube_compare.engine import OptimizerFactory
from ..fit import Floats
from ..present_r3_matched.runtime import _MatchedEngine
from ..present_r3_predicted_window.runtime import load_predictor as load_predictor
from . import config, model


class ClassifierEngine(_MatchedEngine):
    _restored = False

    def __init__(self, network: nn.Module, device: torch.device, *, identity: str, width: int,
                 optimizer_factory: OptimizerFactory, checkpoint_bytes: int) -> None:
        # The shared engine validates its historical 64-wide physical geometry; the
        # classifier keeps its narrower input width for FP32 input validation.
        super().__init__(network, device, identity=identity, width=64,
                         optimizer_factory=optimizer_factory, clip=None,
                         checkpoint_bytes=checkpoint_bytes)
        self._width = width

    def restore(self, raw: bytes) -> None:
        super().restore(raw)
        self._optimizer.state.clear()
        self._model.zero_grad(set_to_none=True)
        self._model.requires_grad_(False).eval()
        self._restored = True

    def predict(self, inputs: Floats) -> Floats:
        if not self._restored:
            raise ValueError('classifier requires strict checkpoint restore before evaluation')
        return super().predict(inputs)


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> ClassifierEngine:
    if slot not in config.SLOTS:
        raise ValueError('invalid classifier slot')
    width = config.WINDOW_BITS if slot == config.SOURCE_SLOT else config.WIDTH + 1
    network = model.build(width, config.INIT_SEED)
    parameters = sum(parameter.numel() for parameter in network.parameters())
    if parameters != config.PARAMETERS[slot]:
        raise ValueError('unexpected classifier parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    arm.update(parameters=parameters, checkpoint_identity=identity, input_bits=width)
    return ClassifierEngine(network, device, identity=identity, width=width,
                            optimizer_factory=partial(torch.optim.RMSprop,
                                                      **config.optimizer_options()),
                            checkpoint_bytes=config.CHECKPOINT_BYTES)
