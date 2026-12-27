"""Frozen GPU/CPU inverse predictor binding and FP32 WordResNet classifier engine."""
from __future__ import annotations

import os
import stat
import subprocess
from collections.abc import Callable
from functools import partial
from hashlib import sha256
from os import environ
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from cipher_lab.models.dedicated.speck_resnet import WordResNet

from ...innovation1.source import no_reparse
from ..fit import Engine
from ..present_r10_inv_pred.runtime import load_predictor
from ..simeck_r3_filtered_arm.runtime import _FilteredEngine as _FilteredEngine
from ..simeck_r3_predicted_pair.runtime import configure as configure
from . import config, data

_READ_BYTES = 1 << 20


def _read_archive(key_id: str, peel_arm: str) -> bytes:
    """Read one frozen Stage P1 predictor archive as raw bounded bytes; never a key."""
    if (type(key_id) is not str or key_id not in config.KEY_IDS
            or type(peel_arm) is not str or peel_arm not in config.PEEL_ARMS):
        raise ValueError('unknown predictor key or peel arm')
    try:
        folder = Path(os.environ.get(config.MODEL_ARCHIVE_ENV, ''))
        if not folder.is_absolute() or not no_reparse(folder).is_dir():
            raise ValueError
        slot = config.PREDICTOR_SLOTS[key_id][peel_arm]
        path = no_reparse(folder / f'{slot}.pt')
        before = path.lstat()
        handle = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
                         | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_BINARY', 0))
        try:
            info = os.fstat(handle)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_size != config.PREDICTOR_BYTES
                    or not os.path.samestat(info, before)
                    or getattr(info, 'st_file_attributes', 0)
                    & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError
            chunks: list[bytes] = []
            remaining = info.st_size
            while remaining:
                chunk = os.read(handle, min(remaining, _READ_BYTES))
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
                or sha256(raw).hexdigest() != config.PREDICTOR_SHA256[key_id][peel_arm]):
            raise ValueError
        return raw
    except Exception:
        raise ValueError('invalid predictor archive') from None


def load_predictor_for(key_id: str, peel_arm: str,
                       device_: torch.device) -> Callable[[data.Floats], data.Floats]:
    """Load one frozen Stage P1 inverse predictor on the pinned device in deterministic FP32."""
    if (not isinstance(device_, torch.device)
            or key_id not in config.KEY_IDS or peel_arm not in config.PEEL_ARMS):
        raise ValueError('invalid predictor binding')
    _, key_sha = data.read_key(key_id)
    slot = config.PREDICTOR_SLOTS[key_id][peel_arm]
    network = load_predictor(
        _read_archive(key_id, peel_arm), device_, slot=slot, key_sha256=key_sha,
        source_sha256=config.PREDICTOR_SOURCE_SHA256,
        expected_checkpoint_sha256=config.PREDICTOR_SHA256[key_id][peel_arm])
    network.requires_grad_(False).eval()

    def predict(inputs: data.Floats) -> data.Floats:
        if (type(inputs) is not np.ndarray or inputs.dtype != np.float32
                or inputs.ndim != 2 or inputs.shape[1:] != (64,) or not len(inputs)
                or not np.isfinite(inputs).all() or np.any((inputs != 0.) & (inputs != 1.))):
            raise ValueError('expected binary FP32 [N,64] ciphertext bits')
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(inputs)).to(
                device=device_, dtype=torch.float32)
            logits = network(tensor)
        if (type(logits) is not Tensor or logits.device.type != device_.type
                or logits.dtype != torch.float32 or tuple(logits.shape) != inputs.shape):
            raise ValueError('invalid frozen predictor response')
        result = logits.detach().cpu().numpy()
        if (type(result) is not np.ndarray or result.dtype != np.float32
                or not np.isfinite(result).all()):
            raise ValueError('invalid frozen predictor response')
        return cast(data.Floats, result)

    return predict


def make_predictor_factory(key_id: str, device_: torch.device) -> data.PredictorFactory:
    """Return a per-arm frozen predictor loader bound to one key and pinned device."""
    if not isinstance(device_, torch.device) or key_id not in config.KEY_IDS:
        raise ValueError('invalid predictor factory binding')

    def load_arm(peel_arm: str) -> data.Predict:
        return load_predictor_for(key_id, peel_arm, device_)

    return load_arm


def _gpu_utilization() -> int:
    """Query physical GPU0 utilization via nvidia-smi; fail closed on any mismatch."""
    try:
        completed = subprocess.run(
            ['nvidia-smi', '-i', str(config.GPU_PHYSICAL_INDEX),
             '--query-gpu=index,uuid,name,utilization.gpu', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except Exception:
        raise ValueError('GPU utilization query failed') from None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if completed.returncode != 0 or len(lines) != 1:
        raise ValueError('GPU utilization query failed')
    fields = [part.strip() for part in lines[0].split(',')]
    if (len(fields) != 4 or fields[0] != str(config.GPU_PHYSICAL_INDEX)
            or fields[1].lower().removeprefix('gpu-') != config.GPU_UUID.lower()[4:]
            or fields[2] != config.GPU_NAME or not fields[3].isdigit()):
        raise ValueError('unexpected GPU identity')
    util = int(fields[3])
    if not 0 <= util <= 100:
        raise ValueError('GPU utilization query failed')
    return util


def device() -> dict[str, object]:
    """Admit exactly the pinned physical GPU0 by UUID, name, memory and utilization."""
    if (environ.get('CUDA_VISIBLE_DEVICES') != config.GPU_UUID
            or environ.get('CUBLAS_WORKSPACE_CONFIG') != config.CUBLAS_WORKSPACE_CONFIG):
        raise ValueError('unexpected CUDA environment')
    visible = torch.cuda.device_count()
    if type(visible) is not int or visible != 1:
        raise ValueError('unexpected CUDA device count')
    props = torch.cuda.get_device_properties(config.GPU_DEVICE)
    if (str(props.uuid).lower().removeprefix('gpu-') != config.GPU_UUID.lower()[4:]
            or not isinstance(props.name, str) or props.name != config.GPU_NAME
            or type(props.total_memory) is not int or props.total_memory <= 0):
        raise ValueError('unexpected GPU identity')
    free, _ = torch.cuda.mem_get_info(config.GPU_DEVICE)
    if type(free) is not int or free < config.GPU_FREE_BYTES:
        raise ValueError('insufficient CUDA memory')
    util = _gpu_utilization()
    if type(util) is not int or util > config.GPU_UTILIZATION_MAX_PERCENT:
        raise ValueError('GPU0 utilization above limit')
    return dict(logical_device=config.GPU_DEVICE,
                physical_gpu_index=config.GPU_PHYSICAL_INDEX,
                uuid=config.GPU_UUID, name=props.name, total_bytes=props.total_memory,
                visible_count=visible, free_bytes=free)


def make_engine(device_: torch.device, slot: str, arm: dict[str, object]) -> Engine:
    if type(slot) is not str or slot not in config.SLOTS:
        raise ValueError('invalid classifier slot')
    if config.INPUT_BITS != 128 or torch.get_default_dtype() != torch.float32:
        raise ValueError('invalid FP32 classifier recipe')
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(config.INIT_SEED)
        network = WordResNet(block_words=2)
    total = sum(parameter.numel() for parameter in network.parameters())
    trainable = sum(parameter.numel() for parameter in network.parameters()
                    if parameter.requires_grad)
    if total != config.PARAMETERS or trainable != config.PARAMETERS:
        raise ValueError('unexpected WordResNet parameter count')
    identity = f'{config.METHOD}/{slot}/e{config.EPOCHS}'
    factory = partial(torch.optim.RMSprop, **config.optimizer_options())
    engine = _FilteredEngine(network, device_, identity=identity, width=config.INPUT_BITS,
                             optimizer_factory=factory, clip=None,
                             checkpoint_bytes=config.CHECKPOINT_BYTES)
    engine.expected_steps = config.steps_per_fit(config.SPLIT_ROWS['train'])
    arm.update(parameters=total, trainable_parameters=trainable,
               input_bits=config.INPUT_BITS, checkpoint_identity=identity)
    return engine
