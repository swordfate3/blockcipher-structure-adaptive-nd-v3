"""Assemble independent FP32 engines with slot-bound model archives."""
from __future__ import annotations

from functools import partial

import torch

from .. import fit
from ..present_r3_matched.runtime import _MatchedEngine
from .model import BLOCK_BITS, ByteGraph

_METHOD = 'direct-block-aes128-prediction-frontier-v1'
_SLOTS = frozenset(f'r{rounds}-k{key:02d}' for rounds in range(1, 5) for key in (1, 2))
_INIT_SEED = 73
_FINAL_EPOCH = 20
_CHECKPOINT_BYTES = 2**20


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> fit.Engine:
    """Initialize the same graph from scratch for each slot."""
    if type(slot) is not str or slot not in _SLOTS:
        raise ValueError('invalid AES-128 prediction slot')
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(_INIT_SEED)
        model = ByteGraph()

    identity = f'{_METHOD}/{slot}/e{_FINAL_EPOCH}'
    engine = _MatchedEngine(
        model, device, identity=identity, width=BLOCK_BITS, clip=None,
        optimizer_factory=partial(torch.optim.RMSprop, lr=.001, alpha=.9, eps=1e-7,
                                  weight_decay=0., momentum=0., centered=False, foreach=False),
        checkpoint_bytes=_CHECKPOINT_BYTES,
    )
    arm.update(input_bits=BLOCK_BITS, output_bits=BLOCK_BITS, checkpoint_identity=identity,
               parameters=sum(p.numel() for p in model.parameters()),
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return engine
