"""Bind the two frozen sources and construct the paired FP32 classifiers."""
from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from pathlib import Path, PureWindowsPath
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from ..cube_compare import checkpoint
from ..cube_compare.engine import OptimizerFactory
from ..fit import Floats
from ..present_r3_matched.runtime import _MatchedEngine
from ..present_r3_predicted_window import model as old_b_model
from ..present_r3_predicted_window.runtime import load_predictor as load_predictor
from ..present_r45_transfer.runtime import (
    _checked_source_location,
    _read_checked_source,
)
from . import config


class ClassifierEngine(_MatchedEngine):
    """A 129-wide optimizer-carrying engine that admits only restored inference."""

    _restored = False

    def __init__(self, network: nn.Module, device: torch.device, *, identity: str,
                 width: int, optimizer_factory: OptimizerFactory,
                 checkpoint_bytes: int) -> None:
        # The shared engine validates its historical 64-wide geometry; this
        # classifier keeps the paired 129-wide input validation.
        super().__init__(network, device, identity=identity, width=64,
                         optimizer_factory=optimizer_factory, clip=None,
                         checkpoint_bytes=checkpoint_bytes)
        self._width = width

    def restore(self, raw: bytes) -> None:
        super().restore(raw)
        self._optimizer.state.clear()
        self._model.zero_grad(set_to_none=True)
        self._model.requires_grad_(False).eval()
        self._restored = True

    def predict(self, inputs: Floats) -> Floats:
        if not self._restored:
            raise ValueError('classifier requires strict checkpoint restore before evaluation')
        return super().predict(inputs)


def _build_classifier() -> nn.Sequential:
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        return nn.Sequential(
            nn.Linear(config.INPUT_BITS, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, config.HIDDEN, device='cpu', dtype=torch.float32),
            nn.ReLU(),
            nn.Linear(config.HIDDEN, 1, device='cpu', dtype=torch.float32),
        )


def _score3_location(value: str) -> PureWindowsPath:
    return _checked_source_location(
        value, ref=config.SCORE3_SOURCE_REF, source='old-B')


def _score3_bytes(path: Path) -> bytes:
    return _read_checked_source(
        path, max_bytes=config.CHECKPOINT_BYTES,
        expected_sha256=config.SCORE3_SOURCE_SHA256, source='old-B')


def _restore_score3(raw: bytes, device: torch.device) -> Callable[[Floats], Floats]:
    network = old_b_model.build()
    checkpoint.restore(network, raw, identity=config.SCORE3_SOURCE_IDENTITY,
                       max_bytes=config.CHECKPOINT_BYTES)
    network.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    def score3(inputs: Floats) -> Floats:
        if (inputs.dtype != np.float32 or inputs.ndim != 2
                or inputs.shape[1] != 2 * config.WINDOW_BITS
                or not 0 < len(inputs) <= config.BATCH_SIZE
                or not ((inputs == 0) | (inputs == 1)).all()):
            raise ValueError('invalid frozen old-B score3 input')
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            # Own the tensor backing even when the provider passes a read-only view.
            windows = torch.tensor(inputs, device=device, dtype=torch.float32)
            logits = cast(Tensor, network(windows))
            result = cast(Floats, logits.cpu().numpy())
        if (result.dtype != np.float32 or result.shape != (len(inputs), 1)
                or not np.isfinite(result).all()):
            raise ValueError('invalid frozen old-B score3 output')
        return result

    return score3


def _load_score3(device: torch.device) -> Callable[[Floats], Floats]:
    path = _score3_location(os.environ.get(config.SCORE3_SOURCE_ENV, ''))
    if os.name != 'nt':
        raise ValueError('the old-B checkpoint is only admitted on Windows')
    return _restore_score3(_score3_bytes(Path(path)), device)


def load_sources(
    device: torch.device,
) -> tuple[Callable[[Floats], Floats], Callable[[Floats], Floats]]:
    """Strictly restore the frozen absolute predictor and frozen old-B scorer."""
    return load_predictor(device), _load_score3(device)


def configure(device: torch.device) -> dict[str, object]:
    from ..present_r3_key_control.runtime import configure as configure_runtime

    return configure_runtime(device)


def device() -> torch.device:
    return torch.device(config.GPU_DEVICE)


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> ClassifierEngine:
    if slot not in config.SLOTS:
        raise ValueError('invalid paired classifier slot')
    network = _build_classifier()
    parameters = sum(parameter.numel() for parameter in network.parameters())
    if parameters != config.PARAMETERS[slot]:
        raise ValueError('unexpected paired classifier parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    arm.update(parameters=parameters, checkpoint_identity=identity,
               input_bits=config.INPUT_BITS)
    return ClassifierEngine(
        network, device, identity=identity, width=config.INPUT_BITS,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES)
