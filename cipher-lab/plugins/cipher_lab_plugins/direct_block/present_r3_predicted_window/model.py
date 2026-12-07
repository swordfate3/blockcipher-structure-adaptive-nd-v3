"""Matched FP32 two-hidden-layer window classifiers."""
from __future__ import annotations

import torch
from torch import nn

from . import config


def build() -> nn.Sequential:
    """Two calls construct independent parameters with the same initialization."""
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        return nn.Sequential(
            nn.Linear(config.INPUT_BITS, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, 1, device='cpu', dtype=torch.float32),
        )
