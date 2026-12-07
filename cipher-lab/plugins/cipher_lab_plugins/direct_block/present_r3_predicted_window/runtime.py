"""Strict full R3 restore and independent classifier engines. Labels stay in data."""
from __future__ import annotations

import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from ..cube_compare import checkpoint
from ..fit import Floats
from ..present_r3_matched.runtime import _MatchedEngine
from ..present_r45_transfer import config as archive_config
from ..present_r45_transfer.runtime import _read_source, _source_location
from ..routed_lstm import model as archived_model
from . import config, model


def _restore_predictor(raw: bytes, device: torch.device) -> Callable[[Floats], Floats]:
    network = archived_model.build('present', 'routed', config.INIT_SEED, residual=True)
    checkpoint.restore(network, raw, identity=archive_config.WARM_SOURCE_IDENTITY,
                       max_bytes=archive_config.CHECKPOINT_BYTES)
    network.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

    def predict(inputs: Floats) -> Floats:
        if (inputs.dtype != np.float32 or inputs.ndim != 2
                or inputs.shape[1] != config.WIDTH or not 0 < len(inputs) <= config.BATCH_SIZE
                or not ((inputs == 0) | (inputs == 1)).all()):
            raise ValueError('invalid frozen predictor input')
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            # Own the tensor backing even when the window provider passes a read-only view.
            bits = torch.tensor(inputs, device=device, dtype=torch.float32)
            logits = cast(Tensor, network(bits))
            return cast(Floats, logits.cpu().numpy())

    return predict


def load_predictor(device: torch.device) -> Callable[[Floats], Floats]:
    path = _source_location(os.environ.get(archive_config.WARM_SOURCE_ENV, ''))
    if os.name != 'nt':
        raise ValueError('the R3 checkpoint is only admitted on Windows')
    return _restore_predictor(_read_source(Path(path)), device)


class ClassifierEngine(_MatchedEngine):
    _restored = False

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


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> ClassifierEngine:
    if slot not in config.SLOTS:
        raise ValueError('invalid classifier slot')
    network = model.build()
    parameters = sum(parameter.numel() for parameter in network.parameters())
    if parameters != config.PARAMETERS:
        raise ValueError('unexpected classifier parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    arm.update(parameters=parameters, checkpoint_identity=identity)
    return ClassifierEngine(network, device, identity=identity, width=config.INPUT_BITS,
                            optimizer_factory=partial(torch.optim.RMSprop,
                                                      **config.optimizer_options()),
                            clip=None, checkpoint_bytes=config.CHECKPOINT_BYTES)
