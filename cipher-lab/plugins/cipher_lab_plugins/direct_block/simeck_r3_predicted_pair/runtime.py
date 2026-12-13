"""Bind the frozen absolute predictor and the WordResNet pair classifier to FP32."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ..fit import Engine, Floats
from ..present_r3_key_control.runtime import configure as configure
from ..present_r3_matched.runtime import _MatchedEngine
from ..routed64_completion import config as predictor_config
from ..routed64_completion.runtime import load_predictor
from . import config, data

_INPUT_BITS = 128
_BITS = 64
_PARAMETERS = 85_025
_READ_BYTES = 1 << 20


def device() -> torch.device:
    return torch.device(config.GPU_DEVICE)


def _read_archive(key_id: str) -> bytes:
    """Read one predictor archive as raw bounded bytes; never a key or a fresh draw."""
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown predictor key id')
    location = os.environ.get(config.MODEL_ARCHIVE_ENV, '')
    if not location:
        raise ValueError('predictor archive unavailable')
    folder = Path(location)
    if not folder.is_absolute() or not folder.is_dir():
        raise ValueError('invalid predictor archive directory')
    path = folder / f'simeck-r3-{key_id}.pt'
    limit = predictor_config.CHECKPOINT_BYTES
    # O_BINARY keeps the Windows CRT from folding CRLF or stopping at 0x1a in a .pt
    # archive; the flag is absent on POSIX, where every open is already binary.
    try:
        handle = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                         | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
    except OSError:
        raise ValueError('predictor archive unavailable') from None
    try:
        info = os.fstat(handle)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or not 0 < info.st_size <= limit
                or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError('invalid predictor archive')
        chunks: list[bytes] = []
        remaining = info.st_size
        while remaining:
            chunk = os.read(handle, min(remaining, _READ_BYTES))
            if not chunk:
                raise ValueError('invalid predictor archive')
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b''.join(chunks)
    finally:
        os.close(handle)
    if not 0 < len(raw) <= limit:
        raise ValueError('invalid predictor archive')
    return raw


def load_predictor_for(key_id: str, device_: torch.device) -> Callable[[Floats], Floats]:
    """Return the pinned same-key R3 predictor as raw FP32 logits per input row."""
    if not isinstance(device_, torch.device):
        raise ValueError('invalid predictor device')
    slot = f'simeck-r3-{key_id}'
    _, key_sha256 = data.read_key(key_id)
    network = load_predictor(_read_archive(key_id), device_, slot=slot, key_sha256=key_sha256,
                             source_sha256=config.PREDICTOR_SOURCE_SHA256)
    network.eval()
    network.requires_grad_(False)

    def predict(inputs: Floats) -> Floats:
        if (type(inputs) is not np.ndarray or inputs.dtype != np.float32 or inputs.ndim != 2
                or inputs.shape[1:] != (_BITS,) or not len(inputs)
                or not np.isfinite(inputs).all()):
            raise ValueError('expected nonempty finite FP32 [N,64] plaintext bits')
        tensor = torch.from_numpy(np.ascontiguousarray(inputs)).to(device_)
        with torch.no_grad():
            logits = network(tensor)
        result = cast(Tensor, logits).detach().to(device='cpu', dtype=torch.float32).numpy()
        if (result.dtype != np.float32 or result.shape != inputs.shape
                or not np.isfinite(result).all()):
            raise ValueError('invalid absolute predictor response')
        return cast(Floats, result)

    return predict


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
    # fit_final saves once, after every training batch visited each BatchNorm once.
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
        return super()._input(inputs).reshape(len(inputs), 1, 2, _BITS)

    def restore(self, raw: bytes) -> None:
        # BN statistics are learned here, so they are validated and restored rather
        # than treated as fixed wiring by the shared loader.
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


def make_engine(device_: torch.device, slot: str, arm: dict[str, object]) -> Engine:
    """Start a fresh independent pair classifier with the shared initialization seed."""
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
        network, device_, identity=identity, width=_INPUT_BITS, clip=None,
        optimizer_factory=partial(torch.optim.RMSprop, **config.optimizer_options()),
        checkpoint_bytes=config.CHECKPOINT_BYTES,
    )
    arm.update(parameters=parameters, trainable_parameters=trainable,
               checkpoint_identity=identity, input_bits=_INPUT_BITS)
    return engine
