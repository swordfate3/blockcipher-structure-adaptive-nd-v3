"""FP32 ResNet lifecycle over the old classifier engine and strict checkpoints."""
from __future__ import annotations

from functools import partial
from io import BytesIO
from typing import cast

import torch
from torch import Tensor, nn

from ..present_r3_key_control.runtime import configure as configure
from ..present_r3_predicted_window.runtime import load_predictor as load_predictor
from ..present_w3_10_pair import runtime as previous_runtime
from . import config, model

# The previous pair owns the checked runtime setup and absolute-predictor loader.
device = previous_runtime.device

_BN_SUFFIXES = ('running_mean', 'running_var', 'num_batches_tracked')
_NONNEGATIVE_BN_SUFFIXES = ('running_var', 'num_batches_tracked')


def _validated_batch_norm(model: nn.Module, raw: bytes, *, identity: str,
                          max_bytes: int) -> list[tuple[str, Tensor]]:
    """Collect strict learned BN state before writing any model tensors.

    The shared loader treats named buffers as immutable layout. Admitting
    learned BN statistics first lets that loader check the remaining state
    with its existing validation of archives, identities, keys and tensors.
    """
    if type(raw) is not bytes or not 0 < len(raw) <= max_bytes:
        raise ValueError('invalid checkpoint size')
    try:
        loaded = torch.load(BytesIO(raw), weights_only=True, map_location='cpu')
    except Exception:
        raise ValueError('invalid checkpoint archive') from None
    if type(loaded) is not dict:
        raise ValueError('invalid checkpoint record')
    record = cast(dict[str, object], loaded)
    if (record.keys() != {'identity', 'state'}
            or type(record['identity']) is not str or record['identity'] != identity):
        raise ValueError('invalid checkpoint identity')
    state = record['state']
    expected = model.state_dict()
    if type(state) is not dict:
        raise ValueError('invalid checkpoint state')
    values = cast(dict[str, Tensor], state)
    if values.keys() != expected.keys():
        raise ValueError('invalid checkpoint keys')
    staged: list[tuple[str, Tensor]] = []
    for name, target in expected.items():
        if not name.endswith(_BN_SUFFIXES):
            continue
        value = values[name]
        if (type(value) is not Tensor or value.device.type != 'cpu'
                or value.layout != torch.strided or value.dtype != target.dtype
                or value.shape != target.shape or not bool(value.isfinite().all())):
            raise ValueError('invalid checkpoint tensor')
        if (name.endswith(_NONNEGATIVE_BN_SUFFIXES)
                and bool((value < 0).any())):
            raise ValueError('invalid checkpoint batch norm statistic')
        staged.append((name, value))
    return staged


class ClassifierEngine(previous_runtime.ClassifierEngine):
    """The old strict inference engine with learned BN buffers admitted exactly."""

    def restore(self, raw: bytes) -> None:
        staged = _validated_batch_norm(self._model, raw, identity=self._identity,
                                       max_bytes=self._checkpoint_bytes)
        before = {name: value.detach().clone()
                  for name, value in self._model.state_dict().items()}
        try:
            with torch.no_grad():
                for name, value in staged:
                    self._model.get_buffer(name).copy_(value)
            super().restore(raw)
        except Exception:
            with torch.no_grad():
                self._model.load_state_dict(before, strict=True)
            raise


def make_engine(device: torch.device, slot: str,
                arm: dict[str, object]) -> ClassifierEngine:
    """Construct one fresh, independently seeded e20 ResNet classifier."""
    if slot not in config.SLOTS:
        raise ValueError('invalid classifier slot')
    if config.INPUT_BITS != 128:
        raise ValueError('invalid classifier input recipe')
    network = model.build(config.INIT_SEED)
    parameters = sum(parameter.numel() for parameter in network.parameters())
    raw_expected: object = getattr(config, 'PARAMETERS')
    expected = raw_expected.get(slot) if isinstance(raw_expected, dict) else raw_expected
    if type(expected) is not int or parameters != expected:
        raise ValueError('unexpected classifier parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    arm.update(parameters=parameters, checkpoint_identity=identity,
               input_bits=config.INPUT_BITS)
    return ClassifierEngine(
        network, device, identity=identity, width=config.INPUT_BITS,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES)
