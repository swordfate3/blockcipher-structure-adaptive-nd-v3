"""Adapt flat classifier batches to the public PRESENT Card."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

import torch
from torch import Tensor, nn

from ...innovation1.present_card_fresh import model
from ..fit import Floats
from ..present_r3_key_control.runtime import configure as configure
from ..present_r3_predicted_window.runtime import load_predictor as load_predictor
from ..present_w3_10_pair import runtime as previous_runtime
from . import config

device = previous_runtime.device

_ROUTER_PREFIX = 'pair.shared.router.'
_TRAINABLE_PARAMETERS = 1_087_234  # The frozen 13 -> 16 -> 3 router accounts for 275.


class _CardRecipe(Protocol):
    METHOD: str
    SLOTS: tuple[str, ...]
    INPUT_BITS: int
    INIT_SEED: int
    EPOCHS: int
    PARAMETERS: int
    CHECKPOINT_BYTES: int


class ClassifierEngine(previous_runtime.ClassifierEngine):
    def _input(self, inputs: Floats) -> Tensor:
        bits = super()._input(inputs)
        # Two contiguous 64-bit halves per row. Card owns bit and batch validation.
        return bits.reshape(len(bits), 1, 2, 64)


def _check_frozen_router(module: nn.Module, state: dict[str, Tensor], prefix: str,
                         *_: object) -> None:
    # The inherited loader checks all keys, tensors and buffers first. Check the
    # frozen parameters before load_state_dict copies any learned tensors.
    for name, parameter in module.named_parameters():
        if name.startswith(_ROUTER_PREFIX) and not torch.equal(
                state[prefix + name], parameter.detach().cpu()):
            raise ValueError('invalid checkpoint frozen router')


def _optimizer(parameters: Iterable[nn.Parameter]) -> torch.optim.RMSprop:
    # Both experiments use the same optimizer recipe, excluding the frozen router.
    return torch.optim.RMSprop((p for p in parameters if p.requires_grad),
                               **config.optimizer_options())


def _make_engine(device: torch.device, slot: str, arm: dict[str, object], *,
                 recipe: _CardRecipe, rounds: int | None = None) -> ClassifierEngine:
    """Build an independently seeded FP32 student and record its actual counts."""
    if slot not in recipe.SLOTS:
        raise ValueError('invalid classifier slot')
    if recipe.INPUT_BITS != 128:
        raise ValueError('invalid classifier input recipe')

    if rounds is None:
        network = model.build(seed=recipe.INIT_SEED)
    else:
        network = model.build(seed=recipe.INIT_SEED, rounds=rounds)
    named = tuple(network.named_parameters())
    parameters = sum(p.numel() for _, p in named)
    trainable = sum(p.numel() for _, p in named if p.requires_grad)
    if type(recipe.PARAMETERS) is not int or parameters != recipe.PARAMETERS:
        raise ValueError('unexpected classifier parameter count')
    if trainable != _TRAINABLE_PARAMETERS or any(
            p.requires_grad != (not name.startswith(_ROUTER_PREFIX)) for name, p in named):
        raise ValueError('unexpected classifier trainable parameters')
    network.register_load_state_dict_pre_hook(_check_frozen_router)  # type: ignore[no-untyped-call]

    identity = f'{recipe.METHOD}/{slot}/e{recipe.EPOCHS}'
    engine = ClassifierEngine(
        network, device, identity=identity, width=recipe.INPUT_BITS,
        optimizer_factory=_optimizer, checkpoint_bytes=recipe.CHECKPOINT_BYTES,
    )
    arm.update(parameters=parameters, trainable_parameters=trainable, checkpoint_identity=identity,
               input_bits=recipe.INPUT_BITS)
    return engine


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> ClassifierEngine:
    return _make_engine(device, slot, arm, recipe=config)
