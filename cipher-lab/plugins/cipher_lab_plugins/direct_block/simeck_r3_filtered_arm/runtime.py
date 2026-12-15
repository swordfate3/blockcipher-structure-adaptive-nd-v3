"""FP32 WordResNet classifier with strict, receipt-dependent BatchNorm readback."""
from __future__ import annotations

from functools import partial
from io import BytesIO
from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ..fit import Engine
from ..simeck_r3_predicted_pair.runtime import _ClassifierEngine
from ..simeck_r3_predicted_pair.runtime import configure as configure
from ..simeck_r3_predicted_pair.runtime import load_predictor_for as load_predictor_for
from . import config


def device() -> torch.device:
    return torch.device(config.GPU_DEVICE)


def _validated_state(model: nn.Module, raw: bytes, *, identity: str, max_bytes: int,
                     expected_steps: int) -> dict[str, Tensor]:
    if (type(max_bytes) is not int or type(raw) is not bytes or not 0 < len(raw) <= max_bytes
            or type(expected_steps) is not int or expected_steps <= 0):
        raise ValueError('invalid checkpoint size or expected steps')
    try:
        loaded: object = torch.load(BytesIO(raw), weights_only=True, map_location='cpu')
    except Exception:
        raise ValueError('invalid checkpoint archive') from None
    if type(loaded) is not dict:
        raise ValueError('invalid checkpoint identity')
    record = cast(dict[str, object], loaded)
    if (record.keys() != {'identity', 'state'}
            or type(record['identity']) is not str or record['identity'] != identity):
        raise ValueError('invalid checkpoint identity')
    expected, state = model.state_dict(), record['state']
    if type(state) is not dict or state.keys() != expected.keys():
        raise ValueError('invalid checkpoint keys')
    validated: dict[str, Tensor] = {}
    for name, target in expected.items():
        value = state[name]
        if (type(value) is not Tensor or value.device.type != 'cpu'
                or value.layout != torch.strided or not value.is_contiguous()
                or value.dtype != target.dtype or value.shape != target.shape
                or not bool(value.isfinite().all())):
            raise ValueError('invalid checkpoint tensor')
        if name.endswith('.running_var') and bool((value < 0).any()):
            raise ValueError('invalid checkpoint batch norm statistic')
        if name.endswith('.num_batches_tracked') and value.item() != expected_steps:
            raise ValueError('invalid checkpoint batch norm batch count')
        validated[name] = value
    return validated


class _FilteredEngine(_ClassifierEngine):
    expected_steps: int

    def restore(self, raw: bytes) -> None:
        state = _validated_state(self._model, raw, identity=self._identity,
                                 max_bytes=self._checkpoint_bytes,
                                 expected_steps=self.expected_steps)
        self._model.load_state_dict(state, strict=True)
        self._optimizer.state.clear()
        self._model.zero_grad(set_to_none=True)
        self._model.requires_grad_(False).eval()
        self._restored = True


def make_engine(device_: torch.device, slot: str, arm: dict[str, object],
                train_rows: int) -> Engine:
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid classifier slot')
    full = config.SPLIT_ROWS['train']
    if (type(train_rows) is not int or not 0 < train_rows <= full
            or (slot.split('-', 2)[2] != config.FILTER_ARM and train_rows != full)):
        raise ValueError('invalid classifier TRAIN row count')
    if config.INPUT_BITS != 128 or torch.get_default_dtype() != torch.float32:
        raise ValueError('invalid FP32 classifier recipe')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        network = WordResNet(block_words=2)
    parameters = sum(p.numel() for p in network.parameters())
    trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    if parameters != 85_025 or parameters != config.PARAMETERS or trainable != parameters:
        raise ValueError('unexpected classifier parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    engine = _FilteredEngine(
        network, device_, identity=identity, width=config.INPUT_BITS, clip=None,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES,
    )
    engine.expected_steps = config.steps_per_fit(train_rows)
    arm.update(parameters=parameters, trainable_parameters=trainable,
               checkpoint_identity=identity, input_bits=config.INPUT_BITS)
    return engine
