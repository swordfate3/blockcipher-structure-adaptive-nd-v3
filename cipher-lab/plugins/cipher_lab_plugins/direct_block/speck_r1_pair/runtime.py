"""FP32 WordResNet classifier with strict, receipt-dependent BatchNorm readback."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ...innovation1.source import no_reparse
from ..fit import Engine
from ..routed64_completion.runtime import load_predictor
from ..simeck_r3_filtered_arm.runtime import _FilteredEngine as _FilteredEngine
from ..simeck_r3_filtered_arm.runtime import _validated_state as _validated_state
from ..simeck_r3_predicted_pair.runtime import configure as configure
from . import config, data


def _read_archive(key_id: str) -> bytes:
    if type(key_id) is not str or key_id not in config.KEY_IDS:
        raise ValueError('unknown predictor key id')
    try:
        folder = Path(os.environ.get(config.MODEL_ARCHIVE_ENV, ''))
        if not folder.is_absolute() or not no_reparse(folder).is_dir():
            raise ValueError
        path = no_reparse(folder / f'speck-r1-{key_id}.pt')
        before = path.lstat()
        handle = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                         | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
        try:
            info = os.fstat(handle)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_size != config.PREDICTOR_BYTES
                    or not os.path.samestat(info, before)
                    or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError
            chunks: list[bytes] = []
            remaining = info.st_size
            while remaining:
                chunk = os.read(handle, min(remaining, 1 << 20))
                if not chunk:
                    raise ValueError
                chunks.append(chunk)
                remaining -= len(chunk)
            after = os.fstat(handle)
            if (os.read(handle, 1) or not os.path.samestat(info, path.lstat())
                    or (info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                    != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                raise ValueError
            raw = b''.join(chunks)
        finally:
            os.close(handle)
        if (len(raw) != config.PREDICTOR_BYTES
                or sha256(raw).hexdigest() != config.PREDICTOR_SHA256[key_id]):
            raise ValueError
        return raw
    except Exception:
        raise ValueError('invalid predictor archive') from None


def load_predictor_for(key_id: str, device_: torch.device) -> Callable[[data.Floats], data.Floats]:
    """GPU classifier device is explicit; the frozen predictor always stays on CPU."""
    if not isinstance(device_, torch.device) or key_id not in config.KEY_IDS:
        raise ValueError('invalid predictor binding')
    _, key_sha = data.read_key(key_id)
    cpu = torch.device('cpu')
    network = load_predictor(_read_archive(key_id), cpu, slot=f'speck-r1-{key_id}',
                             key_sha256=key_sha, source_sha256=config.PREDICTOR_SOURCE_SHA256)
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


def device() -> torch.device:
    return torch.device(config.GPU_DEVICE)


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
