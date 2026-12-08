"""Exact FP32 W(3,10) classifiers for the two frozen input geometries."""
from __future__ import annotations

import torch
from torch import nn

from . import config


def build(width: int, seed: int) -> nn.Sequential:
    """Build one 128/128/1 MLP; equal seeds give independent equal parameters."""
    if width not in (config.WINDOW_BITS, config.WIDTH + 1):
        raise ValueError('width must be 16 or 65')
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(seed)
        return nn.Sequential(
            nn.Linear(width, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, 1, device='cpu', dtype=torch.float32),
        )
