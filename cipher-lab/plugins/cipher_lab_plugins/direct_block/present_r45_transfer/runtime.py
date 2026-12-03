"""Read the pinned R3 weight snapshot and bind independent FP32 transfer engines."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable, Mapping
from functools import partial
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from ...innovation1.source import no_reparse
from . import config

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch import device as Device

    from ..fit import Floats
    from ..present_r3_matched.config import RMSpropOptions
    from .training import TransferEngine

    _EngineFactory = Callable[[str, Mapping[str, Tensor] | None, dict[str, object]], TransferEngine]


def _checked_source_location(value: str, *, ref: PurePosixPath, source: str) -> PureWindowsPath:
    path = PureWindowsPath(value)
    suffix = ref.parts
    if (not path.is_absolute() or path.drive.lower() != 'g:' or len(path.parts) < len(suffix) + 2
            or path.parts[1].lower() != 'lxy' or path.parts[-len(suffix):] != suffix
            or any(part.endswith(('.', ' ')) or ':' in part or PureWindowsPath(part).is_reserved()
                   for part in path.parts[1:])):
        raise ValueError(f'unexpected {source} checkpoint path')
    return path


def _read_checked_source(path: Path, *, max_bytes: int, expected_sha256: str, source: str) -> bytes:
    path = no_reparse(path)
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= max_bytes:
        raise ValueError(f'invalid {source} checkpoint file')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    flags |= getattr(os, 'O_NONBLOCK', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if (not stat.S_ISREG(opened.st_mode) or not os.path.samestat(opened, before)
                or opened.st_size != before.st_size):
            raise ValueError(f'invalid {source} checkpoint file')
        raw = stream.read(before.st_size + 1)
        if not os.path.samestat(opened, no_reparse(path).lstat()):
            raise ValueError(f'{source} checkpoint path changed')
    if len(raw) != before.st_size or sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f'{source} checkpoint SHA-256 mismatch')
    return raw


def _source_location(value: str) -> PureWindowsPath:
    return _checked_source_location(value, ref=config.WARM_SOURCE_REF, source='R3')


def _read_source(path: Path) -> bytes:
    return _read_checked_source(path, max_bytes=config.CHECKPOINT_BYTES,
                                expected_sha256=config.WARM_SOURCE_SHA256, source='R3')


def _restore_prefix(raw: bytes) -> dict[str, Tensor]:
    from ..cube_compare import checkpoint
    from ..routed_lstm import model as old_model

    old = old_model.build('present', 'routed', config.INIT_SEED, residual=True)
    checkpoint.restore(old, raw, identity=config.WARM_SOURCE_IDENTITY,
                       max_bytes=config.CHECKPOINT_BYTES)
    return {name: value.detach().clone() for name, value in old.state_dict().items()
            if name.startswith(('blocks.0.', 'blocks.1.', 'blocks.2.'))}


def load_prefix() -> dict[str, Tensor]:
    """Check the authorized Windows path and bytes before weight-only deserialization."""
    location = _source_location(os.environ.get(config.WARM_SOURCE_ENV, ''))
    if os.name != 'nt':
        raise ValueError('the R3 checkpoint is only admitted on Windows')
    return _restore_prefix(_read_source(Path(location)))


def engine_factory(device: Device) -> _EngineFactory:
    from .model import build

    seed = config.INIT_SEED
    return _engine_factory(
        device, arms=config.ARMS, method=config.METHOD, width=config.WIDTH,
        parameters_by_round=config.PARAMETERS, optimizer_options=config.optimizer_options(),
        checkpoint_bytes=config.CHECKPOINT_BYTES, warm_source_sha256=config.WARM_SOURCE_SHA256,
        build_model=lambda rounds, prefix: build(rounds, seed, prefix=prefix),
    )


def _engine_factory(
    device: Device, *, arms: Mapping[str, tuple[int, str]], method: str, width: int,
    parameters_by_round: Mapping[int, int], optimizer_options: RMSpropOptions,
    checkpoint_bytes: int, warm_source_sha256: str,
    build_model: Callable[[int, Mapping[str, Tensor] | None], nn.Module],
) -> _EngineFactory:
    import torch

    from ..cube_compare import checkpoint
    from ..present_r3_matched.runtime import _MatchedEngine
    from ..routed_lstm.geometry import wiring_sha

    class Engine(_MatchedEngine):
        _restored = False
        _active = False

        def restore(self, raw: bytes) -> None:
            # Move weights off GPU and discard optimizer state before admitting TEST.
            self._optimizer.state.clear()
            self._model.zero_grad(set_to_none=True)
            self._model.cpu()
            checkpoint.restore(self._model, raw, identity=self._identity,
                               max_bytes=self._checkpoint_bytes)
            self._model.requires_grad_(False).eval()
            self._restored = True

        def activate(self) -> None:
            if not self._restored or self._active:
                raise ValueError('expected a strictly restored CPU model')
            self._model.to(device=self._device, dtype=torch.float32)
            if self._device.type == 'cuda':
                torch.cuda.synchronize(self._device)
            self._active = True

        def predict(self, inputs: Floats) -> Floats:
            if not self._active:
                raise ValueError('model must be activated before TEST')
            return super().predict(inputs)

    optimizer = partial(torch.optim.RMSprop, **optimizer_options)

    def make(slot: str, prefix: Mapping[str, Tensor] | None, arm: dict[str, object]) -> Engine:
        rounds, kind = arms[slot]
        if (prefix is not None) != (kind == 'warm'):
            raise ValueError('wrong prefix for transfer arm')
        identity = f'{method}/{slot}'
        if prefix is not None:
            identity = f'{identity}/{warm_source_sha256}'
        network = build_model(rounds, prefix)
        parameters = sum(p.numel() for p in network.parameters() if p.requires_grad)
        if parameters != parameters_by_round[rounds]:
            raise ValueError('unexpected transfer parameter count')
        arm.update(parameters=parameters, checkpoint_identity=identity,
                   wiring_sha=wiring_sha('present', 'routed'))
        return Engine(network, device, identity=identity, width=width,
                      optimizer_factory=optimizer, clip=None, checkpoint_bytes=checkpoint_bytes)

    return make
