"""Independent FP32 initialization and slot-bound strict archives for the AES LSTM."""
from __future__ import annotations

from functools import partial

import torch

from .. import fit
from ..present_r3_matched.runtime import _MatchedEngine
from .model import build

# Deliberately independent of the later config owner: that owner must match these.
_METHOD = 'direct-block-aes128-routed-lstm-v1'
_SLOTS = frozenset(f'r{rounds}-k{key:02d}' for rounds in range(1, 5) for key in (1, 2))
_INIT_SEED = 73
_FINAL_EPOCH = 20
_CHECKPOINT_BYTES = 32 * 2**20


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> fit.Engine:
    """Create the same fresh three-block predictor for each of the eight old slot names."""
    if type(slot) is not str or slot not in _SLOTS:
        raise ValueError('invalid AES-128 routed LSTM slot')
    model = build(_INIT_SEED)
    identity = f'{_METHOD}/{slot}/e{_FINAL_EPOCH}'
    engine = _MatchedEngine(
        model, device, identity=identity, width=128, clip=None,
        optimizer_factory=partial(torch.optim.RMSprop, lr=.001, alpha=.9, eps=1e-7,
                                  weight_decay=0., momentum=0., centered=False, foreach=False),
        checkpoint_bytes=_CHECKPOINT_BYTES,
    )
    arm.update(input_bits=128, output_bits=128, checkpoint_identity=identity,
               parameters=sum(p.numel() for p in model.parameters()),
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return engine
