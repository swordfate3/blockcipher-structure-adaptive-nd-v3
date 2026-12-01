"""Assemble the two FP32 prediction engines with the same optimizer settings."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
from torch import nn

from ..cube_compare.engine import OptimizerFactory, TorchEngine
from ..fit import Floats, Labels
from ..present64_frontier import model as sharedm
from ..present_kimura import model as lstm
from . import config


class _MatchedEngine(TorchEngine):
    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        backward = super().train_forward(inputs)
        # fit_final credits the forward as soon as this method returns.
        if self._device.type == 'cuda':
            torch.cuda.synchronize(self._device)
        return backward


def make_engine(arm: str, device: torch.device) -> TorchEngine:
    network: nn.Module
    if arm == 'sharedm':
        network = sharedm.build(config.INIT_SEED)
    elif arm == 'lstm':
        network = lstm.build(config.INIT_SEED, layers=config.LSTM_LAYERS, width=config.LSTM_WIDTH)
    else:
        raise ValueError('invalid matched arm')

    optimizer_factory: OptimizerFactory = partial(torch.optim.RMSprop, **config.optimizer_options())
    return _MatchedEngine(network, device, identity=f'{config.METHOD}/{arm}-final', width=64,
                          optimizer_factory=optimizer_factory, clip=None,
                          checkpoint_bytes=config.CHECKPOINT_BYTES)
