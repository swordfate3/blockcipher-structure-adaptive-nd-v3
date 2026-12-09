"""Bind the Shared-M Card to the ten-round public context and R10 identities."""
from __future__ import annotations

from typing import TYPE_CHECKING

from ..present_r3_r7_screen_sharedm_1m import runtime as shared
from . import config

if TYPE_CHECKING:
    from torch import device as TorchDevice

configure = shared.configure
device = shared.device
load_predictor = shared.load_predictor


def make_engine(device: TorchDevice, slot: str, arm: dict[str, object]) -> shared.ClassifierEngine:
    return shared._make_engine(device, slot, arm, recipe=config, rounds=config.ROUNDS)
