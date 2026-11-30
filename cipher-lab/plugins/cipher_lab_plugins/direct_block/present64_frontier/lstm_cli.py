"""Frozen LSTM binding for the PRESENT absolute ciphertext protocol."""
from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from cipher_lab.execution import Clocks

from ...innovation1.prefix_bridge.cli import _main
from . import config
from .cli import _run_variant

if TYPE_CHECKING:
    from ..cube_compare.lstm64 import DirectLSTM64


def build(seed: int) -> DirectLSTM64:
    import torch

    from ..cube_compare.lstm64 import DirectLSTM64

    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return DirectLSTM64()


def main(argv: list[str]) -> int:
    return _main(argv, prog='present64-lstm', recipe=config.lstm_recipe(), wall=config.WALL_SECONDS,
                 cpu=config.CPU_SECONDS, rss=config.RSS_BYTES, output=config.OUTPUT_BYTES,
                 caps=config.CAPS, clocks_factory=Clocks,
                 runner=partial(_run_variant, method=config.LSTM_METHOD, build=build))
