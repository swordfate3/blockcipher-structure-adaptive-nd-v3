"""Build the two fresh matched students and expose the checked R3 predictor."""
from __future__ import annotations

from functools import partial

import torch
from torch import nn

from ..present_r3_key_control.runtime import configure as configure
from ..present_r3_predicted_window.runtime import load_predictor as load_predictor
from ..present_w3_10_pair import config as previous_config
from ..present_w3_10_pair import runtime as previous_runtime
from . import config  # type: ignore[attr-defined, unused-ignore]

# The previous pair owns the checked runtime setup and absolute-predictor loader.
device = previous_runtime.device


def _build_student() -> nn.Sequential:
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        return nn.Sequential(
            nn.Linear(config.INPUT_BITS, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, 1, device='cpu', dtype=torch.float32),
        )


def make_engine(device: torch.device, slot: str,
                arm: dict[str, object]) -> previous_runtime.ClassifierEngine:
    """Construct one fresh, independently seeded 128->128->128->1 student."""
    if slot not in config.SLOTS:
        raise ValueError('invalid student slot')
    if config.INPUT_BITS != 2 * config.WIDTH:
        raise ValueError('invalid student input recipe')
    network = _build_student()
    parameters = sum(parameter.numel() for parameter in network.parameters())
    raw_expected: object = getattr(config, 'PARAMETERS')
    expected = raw_expected.get(slot) if isinstance(raw_expected, dict) else raw_expected
    if type(expected) is not int or parameters != expected:
        raise ValueError('unexpected student parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    arm.update(parameters=parameters, checkpoint_identity=identity,
               input_bits=config.INPUT_BITS)
    return previous_runtime.ClassifierEngine(
        network, device, identity=identity, width=config.INPUT_BITS,
        optimizer_factory=partial(torch.optim.RMSprop,
                                  **previous_config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES)
