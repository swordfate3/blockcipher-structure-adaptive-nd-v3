"""CPU predictor loaders and FP32 WordResNet classifier with strict restore."""
from __future__ import annotations

import os
import platform
import stat
from collections.abc import Callable
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ...innovation1.source import no_reparse
from ..cube_compare import checkpoint
from ..cube_compare.engine import TorchEngine, configure_runtime
from ..fit import Engine
from ..routed64_completion import runtime as completion_runtime
from ..routed64_frontier import config as old_config
from ..routed64_frontier import geometry as old_geometry
from ..routed64_frontier import model as old_model
from . import config, data

_READ_BYTES = 1 << 20
__all__ = ['completion_runtime', 'configure', 'device', 'load_predictor_for',
           'make_engine', 'old_model', 'read_simon_archive', 'read_skinny_archive']


def device() -> torch.device:
    return torch.device(config.GPU_DEVICE)


def configure(device: torch.device) -> dict[str, object]:
    workspace = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    if device.type == 'cuda' and workspace != config.CUBLAS_WORKSPACE_CONFIG:
        raise ValueError('CUBLAS_WORKSPACE_CONFIG must be set before launch')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    return {
        **configure_runtime(),
        'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),  # type: ignore[no-untyped-call]
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'cublas_workspace_config': workspace,
    }


def _read_archive(env: str, filename: str, size: int, expected_sha: str) -> bytes:
    """Read one fixed-size, SHA-pinned predictor archive without ever writing."""
    try:
        location = os.environ.get(env, '')
        if not location:
            raise ValueError('invalid predictor archive')
        folder = Path(location)
        if not folder.is_absolute() or not no_reparse(folder).is_dir():
            raise ValueError('invalid predictor archive')
        path = no_reparse(folder / filename)
        before = path.lstat()
        handle = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                         | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
        try:
            info = os.fstat(handle)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_size != size or not os.path.samestat(info, before)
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
            after = os.fstat(handle)
            if (os.read(handle, 1) or not os.path.samestat(info, path.lstat())
                    or (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                    != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                raise ValueError('invalid predictor archive')
            raw = b''.join(chunks)
        finally:
            os.close(handle)
        if (len(raw) != size or sha256(raw).hexdigest() != expected_sha):
            raise ValueError('invalid predictor archive')
        return raw
    except Exception:
        raise ValueError('invalid predictor archive') from None


def read_simon_archive(key_id: str) -> bytes:
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown predictor key id')
    return _read_archive(config.SIMON_MODEL_ARCHIVE_ENV, f'simon-r3-{key_id}.pt',
                         config.SIMON_PREDICTOR_BYTES,
                         config.SIMON_PREDICTOR_SHA256[key_id])


def read_skinny_archive(key_id: str) -> bytes:
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown predictor key id')
    return _read_archive(config.SKINNY_MODEL_ARCHIVE_ENV, f'skinny-r1-{key_id}.pt',
                         config.SKINNY_R1_PREDICTOR_BYTES,
                         config.SKINNY_R1_PREDICTOR_SHA256[key_id])


def _validate_simon_network(network: nn.Module) -> None:
    """Bind the legacy old-model structure; its checkpoint literal has no source SHA."""
    parameters = sum(p.numel() for p in network.parameters())
    if parameters != config.SIMON_R3_PREDICTOR_PARAMETERS:
        raise ValueError('unexpected legacy simon predictor parameter count')
    if getattr(network, 'lanes', None) != 2:
        raise ValueError('invalid legacy simon predictor structure')
    blocks = getattr(network, 'blocks', None)
    routes = getattr(network, 'routes', None)
    head = getattr(network, 'head', None)
    if (not isinstance(blocks, nn.ModuleList) or len(blocks) != 3
            or not isinstance(routes, nn.ModuleList) or len(routes) != 2):
        raise ValueError('invalid legacy simon predictor structure')
    if not isinstance(head, nn.Linear) or (head.in_features, head.out_features) != (300, 64):
        raise ValueError('invalid legacy simon predictor structure')
    for block, input_size in zip(blocks, (2, 300, 300), strict=True):
        if (not isinstance(block, nn.LSTM)
                or (block.input_size, block.hidden_size, block.num_layers, block.dropout)
                != (input_size, 300, 2, 0.)):
            raise ValueError('invalid legacy simon predictor structure')
    if any(p.device.type != 'cpu' for p in network.parameters()):
        raise ValueError('legacy simon predictor must stay on CPU')


def _legacy_file_sha(module: object, expected: str) -> None:
    location = getattr(module, '__file__', None)
    if type(location) is not str:
        raise ValueError('legacy simon source unavailable')
    try:
        digest = sha256(Path(location).read_bytes()).hexdigest()
    except OSError:
        raise ValueError('legacy simon source unavailable') from None
    if digest != expected:
        raise ValueError('legacy simon source mismatch')


def _build_legacy_simon() -> nn.Module:
    """Reconstruct the old R3 predictor and verify its pinned wiring/structure.

    ``direct-block-routed64-r3-v1/simon-r3-k01`` is only an identity literal and
    carries no training-source SHA, so this caller pins the old source closure,
    old wiring digest and the complete old model structure (including the last
    routed token residual readout) before restoring weights.
    """
    _legacy_file_sha(old_model, config.SIMON_R3_LEGACY_MODEL_FILE_SHA256)
    _legacy_file_sha(old_geometry, config.SIMON_R3_LEGACY_GEOMETRY_FILE_SHA256)
    _legacy_file_sha(old_config, config.SIMON_R3_LEGACY_CONFIG_FILE_SHA256)
    if old_config.METHOD != 'direct-block-routed64-r3-v1':
        raise ValueError('legacy simon method mismatch')
    if old_geometry.wiring_sha('simon') != config.SIMON_R3_WIRING_SHA256:
        raise ValueError('legacy simon wiring mismatch')
    network = old_model.build('simon', 3, config.INIT_SEED)
    _validate_simon_network(network)
    return network


def _validate_skinny_network(network: nn.Module) -> None:
    parameters = sum(p.numel() for p in network.parameters())
    if parameters != config.SKINNY_R1_PREDICTOR_PARAMETERS:
        raise ValueError('unexpected skinny predictor parameter count')
    if getattr(network, 'cipher', None) != 'skinny':
        raise ValueError('invalid skinny predictor structure')
    blocks = getattr(network, 'blocks', None)
    routes = getattr(network, 'routes', None)
    head = getattr(network, 'head', None)
    if (not isinstance(blocks, nn.ModuleList) or len(blocks) != 1
            or not isinstance(routes, nn.ModuleList) or len(routes) != 0):
        raise ValueError('invalid skinny predictor structure')
    block = blocks[0]
    if (not isinstance(block, nn.LSTM)
            or (block.input_size, block.hidden_size, block.num_layers, block.dropout)
            != (4, 300, 2, 0.)):
        raise ValueError('invalid skinny predictor structure')
    if not isinstance(head, nn.Linear) or (head.in_features, head.out_features) != (300, 64):
        raise ValueError('invalid skinny predictor structure')
    if any(p.device.type != 'cpu' for p in network.parameters()):
        raise ValueError('skinny predictor must stay on CPU')


def load_predictor_for(cell_id: str, device_: torch.device) -> Callable[[data.Floats], data.Floats]:
    """Return this cell's frozen predictor on CPU, regardless of classifier device."""
    if not isinstance(device_, torch.device) or type(cell_id) is not str \
            or cell_id not in config.CELL_SPECS:
        raise ValueError('invalid predictor binding')
    spec = config.CELL_SPECS[cell_id]
    cipher, key_id = spec['cipher'], spec['key_id']
    _, key_sha = data.read_key(cell_id)
    cpu = torch.device('cpu')
    network: nn.Module
    if cipher == 'simon':
        raw = read_simon_archive(str(key_id))
        network = _build_legacy_simon()
        checkpoint.restore(network, raw,
                           identity=config.SIMON_R3_CHECKPOINT_IDENTITY[str(key_id)],
                           max_bytes=config.SIMON_PREDICTOR_BYTES)
        network.requires_grad_(False).eval().cpu()
    else:
        raw = read_skinny_archive(str(key_id))
        network = completion_runtime.load_predictor(
            raw, cpu, slot=f'skinny-r1-{key_id}', key_sha256=key_sha,
            source_sha256=config.SKINNY_R1_PREDICTOR_SOURCE_SHA256)
        _validate_skinny_network(network)
        network.requires_grad_(False).eval()

    def predict(inputs: data.Floats) -> data.Floats:
        if (type(inputs) is not np.ndarray or inputs.dtype != np.float32
                or inputs.ndim != 2 or inputs.shape[1:] != (64,) or not len(inputs)
                or not np.isfinite(inputs).all() or np.any((inputs != 0.) & (inputs != 1.))):
            raise ValueError('expected binary FP32 [N,64] plaintext bits')
        with torch.no_grad():
            logits = network(torch.from_numpy(np.ascontiguousarray(inputs)).to(cpu))
        if (type(logits) is not Tensor or logits.device.type != 'cpu'
                or logits.dtype != torch.float32 or tuple(logits.shape) != inputs.shape):
            raise ValueError('invalid frozen predictor response')
        result = logits.detach().numpy()
        if not np.isfinite(result).all():
            raise ValueError('invalid frozen predictor response')
        return cast(data.Floats, result)

    return predict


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


class _ClassifierEngine(TorchEngine):
    expected_steps: int = 0
    _restored = False

    def _input(self, inputs: data.Floats) -> Tensor:
        if inputs.ndim != 2 or len(inputs) == 0:
            raise ValueError('expected nonempty FP32 [N,128] classifier input')
        return super()._input(inputs).reshape(len(inputs), 1, 2, 64)

    def train_forward(self, inputs: data.Floats) -> Callable[[data.Labels], float]:
        backward = super().train_forward(inputs)
        if self._device.type == 'cuda':
            torch.cuda.synchronize(self._device)
        return backward

    def restore(self, raw: bytes) -> None:
        state = _validated_state(self._model, raw, identity=self._identity,
                                 max_bytes=self._checkpoint_bytes,
                                 expected_steps=self.expected_steps)
        self._model.load_state_dict(state, strict=True)
        self._optimizer.state.clear()
        self._model.zero_grad(set_to_none=True)
        self._model.requires_grad_(False).eval()
        self._restored = True

    def predict(self, inputs: data.Floats) -> data.Floats:
        if not self._restored:
            raise ValueError('classifier requires strict checkpoint restore before evaluation')
        return super().predict(inputs)


class _FilteredEngine(_ClassifierEngine):
    pass


def make_engine(device_: torch.device, slot: str, arm: dict[str, object],
                train_rows: int) -> Engine:
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid classifier slot')
    cell, arm_name = config.SLOT_META[slot]
    full = config.SPLIT_ROWS['train']
    if (type(train_rows) is not int or not 0 < train_rows <= full
            or (arm_name != config.FILTER_ARM and train_rows != full)):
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
