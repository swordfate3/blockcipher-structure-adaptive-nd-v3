"""Build the matched 128-bit students and expose the soft TRAIN forward."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..fit import Floats
from ..present_w3_10_pair import runtime as previous_runtime
from . import config  # type: ignore[attr-defined, unused-ignore]

# The previous pair owns the checked frozen-source loader and runtime setup.
load_sources = previous_runtime.load_sources
configure = previous_runtime.configure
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


class StudentEngine(previous_runtime.ClassifierEngine):
    """The previous strict-restore classifier with an explicit soft-target forward."""

    def train_forward_soft(self, inputs: Floats) -> Callable[[Floats], float]:
        """Forward the shared ciphertext and backpropagate only supplied probabilities."""
        self._model.train()
        self._optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self._device.type, enabled=False):
            logits = cast(Tensor, self._model(self._input(inputs)))
        # fit credits the forward as soon as this method returns.
        if self._device.type == 'cuda':
            torch.cuda.synchronize(self._device)

        def backward(targets: Floats) -> float:
            if (type(targets) is not np.ndarray or targets.dtype != np.float32
                    or targets.shape != tuple(logits.shape)
                    or not np.isfinite(targets).all()
                    or np.any(targets < 0) or np.any(targets > 1)):
                raise ValueError('invalid soft training targets')
            target = torch.tensor(targets, device=self._device, dtype=torch.float32)
            with torch.autocast(device_type=self._device.type, enabled=False):
                loss = F.binary_cross_entropy_with_logits(logits, target)
            value = float(loss.detach().item())
            if not bool(loss.isfinite()):
                raise ValueError('invalid training loss')
            loss.backward()  # type: ignore[no-untyped-call]  # PyTorch stub
            if self._clip is not None:
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), self._clip,
                                               error_if_nonfinite=True)
            return value

        return backward


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> StudentEngine:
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
    return StudentEngine(
        network, device, identity=identity, width=config.INPUT_BITS,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES)
