"""Fresh original build(73) LSTM, independent target-bound strict archive identity."""
from __future__ import annotations

from functools import partial

import torch

from .. import fit
from ..aes128_routed_lstm.model import build
from ..present_r3_matched.runtime import _MatchedEngine
from . import config


def make_engine(device: torch.device, target: str, arm: dict[str, object]) -> fit.Engine:
    if type(target) is not str or target not in config.TARGETS:
        raise ValueError('invalid stage diagnostic target')
    model = build(config.INIT_SEED)
    identity = f'{config.METHOD}/{target}/e20'
    engine = _MatchedEngine(
        model, device, identity=identity, width=128, clip=None,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES)
    arm.update(target=target, model_identity=config.MODEL_IDENTITY,
               checkpoint_identity=identity, input_bits=128, output_bits=128,
               parameters=sum(p.numel() for p in model.parameters()),
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return engine
