"""FP32 AuxStateWordResNet training engine with strict restore and single-pass aux readout."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol, cast

import numpy as np
import torch
from torch import Tensor

from ..fit import Engine, Floats, Labels
from ..simeck_r3_filtered_arm.runtime import _validated_state
from ..speck_r8_peel_pair.runtime import _gpu_utilization as _gpu_utilization
from ..speck_r8_peel_pair.runtime import configure as configure
from ..speck_r8_peel_pair.runtime import device as device
from . import config, model

_HALF_BITS = config.AUX_BITS // 2


def arm_of(slot: str) -> str:
    """Split one frozen ``<key>-<arm>`` slot into its arm; the arm is validated exactly once."""
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid aux-s7 slot')
    return slot.split('-', 1)[1]


class AuxEngine(Engine, Protocol):
    """Training engine of this plugin: strict restore, auxiliary loss, aux readout."""

    @property
    def aux_weight(self) -> float: ...

    def train_forward_aux(self, inputs: Floats
                          ) -> Callable[[Labels, Floats], tuple[float, float, float]]: ...
    def predict_with_aux(self, inputs: Floats) -> tuple[Floats, Floats]: ...


class _AuxEngine:
    """FP32 AuxStateWordResNet engine with strict restore and single-pass aux readout."""

    def __init__(self, network: model.AuxStateWordResNet, device: torch.device, *, identity: str,
                 aux_weight: float, fit_steps: int,
                 checkpoint_bytes: int = config.CHECKPOINT_BYTES) -> None:
        if config.INPUT_BITS != 128 or torch.get_default_dtype() != torch.float32:
            raise ValueError('invalid FP32 aux-s7 recipe')
        if type(aux_weight) not in (int, float) or not math.isfinite(float(aux_weight)) \
                or float(aux_weight) <= 0.:
            raise ValueError('invalid auxiliary weight')
        if type(fit_steps) is not int or fit_steps <= 0:
            raise ValueError('invalid fit step count')
        self._device = device
        self._model = network.to(device=device, dtype=torch.float32)
        self._identity = identity
        self._aux_weight = float(aux_weight)
        self._checkpoint_bytes = checkpoint_bytes
        self.fit_steps = fit_steps
        # BatchNorm is updated once per training forward; a trained archive carries fit_steps.
        self.expected_steps = fit_steps
        self._restored = False
        self._optimizer = torch.optim.RMSprop(list(self._model.parameters()),
                                              **config.optimizer_options())

    @property
    def aux_weight(self) -> float:
        return self._aux_weight

    def _input(self, inputs: Floats) -> Tensor:
        if (type(inputs) is not np.ndarray or inputs.dtype != np.float32 or inputs.ndim != 2
                or inputs.shape[1:] != (config.INPUT_BITS,) or not len(inputs)
                or not np.isfinite(inputs).all() or np.any((inputs != 0.) & (inputs != 1.))):
            raise ValueError('expected binary FP32 [N,128] ciphertext bits')
        return torch.from_numpy(np.ascontiguousarray(inputs)).to(self._device)

    def _sync(self) -> None:
        if self._device.type == 'cuda':
            torch.cuda.synchronize(self._device)

    def train_forward_aux(self, inputs: Floats
                          ) -> Callable[[Labels, Floats], tuple[float, float, float]]:
        if self._restored:
            raise ValueError('restored engine is read-only')
        self._model.train()
        self._optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=self._device.type, enabled=False):
            logits, aux_logits = self._model.forward_with_aux(self._input(inputs))
        self._sync()

        def backward(labels: Labels, aux_targets: Floats) -> tuple[float, float, float]:
            if (type(labels) is not np.ndarray or labels.dtype != np.uint8
                    or labels.shape != tuple(logits.shape) or bool((labels > 1).any())):
                raise ValueError('invalid training labels')
            if (type(aux_targets) is not np.ndarray or aux_targets.dtype != np.float32
                    or aux_targets.ndim != 2
                    or aux_targets.shape != (labels.shape[0], config.AUX_BITS)
                    or not np.isfinite(aux_targets).all()
                    or np.any((aux_targets != 0.) & (aux_targets != 1.))):
                raise ValueError('invalid auxiliary training targets')
            targets = torch.from_numpy(labels).to(self._device, dtype=torch.float32)
            aux = torch.from_numpy(np.ascontiguousarray(aux_targets)).to(
                self._device, dtype=torch.float32)
            with torch.autocast(device_type=self._device.type, enabled=False):
                cls_bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
                aux_bce = torch.nn.functional.binary_cross_entropy_with_logits(aux_logits, aux)
                loss = cls_bce + self._aux_weight * aux_bce
            cls_value = float(cls_bce.detach().item())
            aux_value = float(aux_bce.detach().item())
            total_value = float(loss.detach().item())
            if (not bool(cls_bce.isfinite()) or not bool(aux_bce.isfinite())
                    or not bool(loss.isfinite())
                    or cls_value < 0. or aux_value < 0. or total_value < 0.):
                raise ValueError('invalid training loss')
            loss.backward()  # type: ignore[no-untyped-call]  # PyTorch stub
            return cls_value, aux_value, total_value

        return backward

    def train_forward(self, inputs: Floats) -> Callable[[Labels], float]:
        raise ValueError('auxiliary engine requires auxiliary training targets')

    def update(self) -> None:
        if self._restored:
            raise ValueError('restored engine is read-only')
        self._optimizer.step()
        self._sync()

    def predict_with_aux(self, inputs: Floats) -> tuple[Floats, Floats]:
        """One forward pass returning ``(cls_logits [N,1], aux_logits [N,2,64])``."""
        if not self._restored:
            raise ValueError('aux engine requires strict checkpoint restore before evaluation')
        self._model.eval()
        with torch.no_grad(), torch.autocast(device_type=self._device.type, enabled=False):
            logits, aux = self._model.forward_with_aux(self._input(inputs))
            cls = logits.detach().to(device='cpu', dtype=torch.float32).numpy()
            aux_np = aux.detach().to(device='cpu', dtype=torch.float32).numpy()
        self._sync()
        if (type(cls) is not np.ndarray or cls.dtype != np.float32
                or cls.shape != (len(inputs), 1) or not np.isfinite(cls).all()
                or type(aux_np) is not np.ndarray or aux_np.dtype != np.float32
                or aux_np.shape != (len(inputs), config.AUX_BITS)
                or not np.isfinite(aux_np).all()):
            raise ValueError('invalid auxiliary engine response')
        reshaped = np.ascontiguousarray(aux_np.reshape(len(inputs), 2, _HALF_BITS))
        return cast(Floats, cls), cast(Floats, reshaped)

    def predict(self, inputs: Floats) -> Floats:
        return self.predict_with_aux(inputs)[0]

    def dump(self) -> bytes:
        from ..cube_compare import checkpoint

        return checkpoint.dump(self._model, identity=self._identity,
                               max_bytes=self._checkpoint_bytes)

    def restore(self, raw: bytes) -> None:
        state = _validated_state(self._model, raw, identity=self._identity,
                                 max_bytes=self._checkpoint_bytes,
                                 expected_steps=self.expected_steps)
        self._model.load_state_dict(state, strict=True)
        self._optimizer.state.clear()
        self._model.zero_grad(set_to_none=True)
        self._model.requires_grad_(False).eval()
        self._restored = True


def make_engine(device_: torch.device, slot: str, arm: dict[str, object]) -> AuxEngine:
    """Build one fresh auxiliary-supervision fit sharing the public initialization seed."""
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid aux-s7 slot')
    name = arm_of(slot)
    if torch.get_default_dtype() != torch.float32:
        raise ValueError('configure FP32 runtime before building the aux network')
    fit_steps = config.steps_per_fit()
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    network = model.build(config.INIT_SEED)
    weight = config.AUX_WEIGHTS[name]
    engine = _AuxEngine(network, device_, identity=identity, aux_weight=weight,
                        fit_steps=fit_steps, checkpoint_bytes=config.CHECKPOINT_BYTES)
    arm.update(parameters=config.PARAMETERS, trainable_parameters=config.PARAMETERS,
               classifier_parameters=config.CLASSIFIER_PARAMETERS,
               aux_head_parameters=config.AUX_HEAD_PARAMETERS, aux_weight=weight,
               input_bits=config.INPUT_BITS, arm=name, checkpoint_identity=identity)
    return cast(AuxEngine, engine)
