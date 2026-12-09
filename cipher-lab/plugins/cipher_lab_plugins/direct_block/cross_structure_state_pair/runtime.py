"""Bind the historical WordResNet graph to the fixed-epoch FP32 engine."""
from __future__ import annotations

from functools import partial
from io import BytesIO
from typing import cast

import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ..fit import Engine, Floats
from ..present_r3_key_control.runtime import configure as configure
from ..present_r3_matched.runtime import _MatchedEngine
from . import config

_INPUT_BITS = 128
_PARAMETERS = 85_025


def device() -> torch.device:
    return torch.device(config.GPU_DEVICE)


def _validated_state(model: nn.Module, raw: bytes, *, identity: str,
                     max_bytes: int) -> dict[str, Tensor]:
    """Validate the complete model-only archive before touching live state."""
    if type(max_bytes) is not int or type(raw) is not bytes or not 0 < len(raw) <= max_bytes:
        raise ValueError('invalid checkpoint size')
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

    expected = model.state_dict()
    state = record['state']
    if type(state) is not dict or state.keys() != expected.keys():
        raise ValueError('invalid checkpoint keys')
    # The final-only fit saves after one training forward per batch, each
    # visiting every WordResNet BatchNorm exactly once.
    expected_steps = config.steps_per_fit()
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


class _ClassifierEngine(_MatchedEngine):
    _restored = False

    def _input(self, inputs: Floats) -> Tensor:
        if inputs.ndim != 2 or len(inputs) == 0:
            raise ValueError('expected nonempty FP32 [N,128] classifier input')
        return super()._input(inputs).reshape(len(inputs), 1, 2, 64)

    def restore(self, raw: bytes) -> None:
        # The shared dump includes every registered BN buffer, but its matching
        # loader treats buffers as fixed wiring. Here BN statistics are learned.
        state = _validated_state(self._model, raw, identity=self._identity,
                                 max_bytes=self._checkpoint_bytes)
        self._model.load_state_dict(state, strict=True)
        self._optimizer.state.clear()
        self._model.zero_grad(set_to_none=True)
        self._model.requires_grad_(False).eval()
        self._restored = True

    def predict(self, inputs: Floats) -> Floats:
        if not self._restored:
            raise ValueError('classifier requires strict checkpoint restore before evaluation')
        return super().predict(inputs)


def make_engine(device: torch.device, slot: str, arm: dict[str, object]) -> Engine:
    """Start a fresh independent classifier with the shared initialization seed."""
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid classifier slot')
    if config.INPUT_BITS != _INPUT_BITS:
        raise ValueError('invalid classifier input recipe')
    if torch.get_default_dtype() != torch.float32:
        raise ValueError('configure FP32 runtime before building the classifier')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        network = WordResNet(block_words=2)
    parameters = sum(p.numel() for p in network.parameters())
    trainable = sum(p.numel() for p in network.parameters() if p.requires_grad)
    if parameters != _PARAMETERS or parameters != config.PARAMETERS or trainable != parameters:
        raise ValueError('unexpected classifier parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    engine = _ClassifierEngine(
        network, device, identity=identity, width=_INPUT_BITS, clip=None,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES,
    )
    arm.update(parameters=parameters, trainable_parameters=trainable,
               checkpoint_identity=identity, input_bits=_INPUT_BITS)
    return engine
