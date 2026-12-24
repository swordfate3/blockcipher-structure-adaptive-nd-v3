"""Owner-local fail-closed tests; never changes another owner's conftest."""
from __future__ import annotations

import socket
import subprocess
from collections.abc import Iterator

import pytest
from plugin_isolation import forbidden


@pytest.fixture(autouse=True)
def innovation1_guard(monkeypatch: pytest.MonkeyPatch,
                      request: pytest.FixtureRequest) -> Iterator[None]:
    # The globally loaded plugin_isolation supplies entropy/cipher/layer/Adam/RSS poison.
    request.getfixturevalue('default_science_poison')
    import torch

    if request.node.path.name in ('test_arx_config_data.py', 'test_arx_training.py',
                                  'test_arx_cli.py'):
        # New ARX tests do NOT inherit historical CPU initialization permission.
        import random

        import numpy as np

        for layer_cls in (torch.nn.Linear, torch.nn.LayerNorm):
            monkeypatch.setattr(layer_cls, '__init__', forbidden)
        for name in dir(torch.nn.init):
            if name.endswith('_') and not name.startswith('__'):
                monkeypatch.setattr(torch.nn.init, name, forbidden)
        for name in ('uniform_', 'normal_', 'random_', 'bernoulli_', 'exponential_',
                     'cauchy_', 'log_normal_', 'geometric_'):
            monkeypatch.setattr(torch.Tensor, name, forbidden)
        for name in ('manual_seed', 'seed', 'rand', 'randn', 'randint', 'randperm',
                     'normal', 'bernoulli', 'multinomial', 'poisson', 'rand_like',
                     'randn_like', 'randint_like', 'Generator', 'get_rng_state',
                     'set_rng_state'):
            monkeypatch.setattr(torch, name, forbidden)
        for owner in (torch.random, torch.cuda):
            for name in ('manual_seed', 'manual_seed_all', 'seed', 'seed_all',
                         'get_rng_state', 'get_rng_state_all', 'set_rng_state',
                         'set_rng_state_all', 'initial_seed'):
                if hasattr(owner, name):
                    monkeypatch.setattr(owner, name, forbidden)
        for owner in (np.random, random):
            for name in dir(owner):
                if not name.startswith('_') and callable(getattr(owner, name)):
                    monkeypatch.setattr(owner, name, forbidden)
        # Poison captured aliases to Python's constructor too.
        from cipher_lab_plugins.innovation1 import arx_data
        monkeypatch.setattr(arx_data, '_public_rng', forbidden)
        # Loss/gradient clipping are numerical work too, even with a toy tensor.
        monkeypatch.setattr(torch.nn.functional, 'binary_cross_entropy_with_logits', forbidden)
        monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', forbidden)

    for owner, names in ((socket, ('socket', 'create_connection')),
                         (subprocess, ('Popen', 'run', 'check_output'))):
        for name in names:
            monkeypatch.setattr(owner, name, forbidden)
    # Even a dedicated forward that exits before a Torch layer is unauthorized.
    try:
        from cipher_lab.models.dedicated import FeistelSEExpert, PresentExpert, SkinnyExpert
    except ImportError:
        yield  # RED phase: missing implementation must fail the tests themselves.
        return
    for cls in (FeistelSEExpert, PresentExpert, SkinnyExpert):
        monkeypatch.setattr(cls, 'forward', forbidden)
    monkeypatch.setattr(torch.Tensor, 'cuda', forbidden)
    from cipher_lab_plugins.innovation1 import application, resources
    monkeypatch.setattr(resources, 'production_rss_bytes', forbidden)
    monkeypatch.setattr(application, 'prepare_device', forbidden)
    import ctypes
    monkeypatch.setattr(ctypes, 'CDLL', forbidden)
    if hasattr(ctypes, 'WinDLL'):
        monkeypatch.setattr(ctypes, 'WinDLL', forbidden)
    yield
