"""Strict frozen inference followed by metered label-side scoring."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.execution import Meter

from ...innovation1.prefix_bridge.config import Counts
from ...innovation1.source import no_reparse
from ..cube_compare import checkpoint
from . import cross_key_config as config
from . import model

Words = NDArray[np.uint64]
Logits = NDArray[np.float32]
Labels = NDArray[np.uint8]


def _checkpoint(path: Path) -> bytes:
    path = no_reparse(path)
    if config.CHECKPOINT_SIZE > config.CHECKPOINT_BYTES:
        raise ValueError('checkpoint exceeds byte cap')
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size != config.CHECKPOINT_SIZE:
        raise ValueError('invalid checkpoint file')
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0)
    flags |= getattr(os, 'O_NONBLOCK', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or not os.path.samestat(info, before)
                or info.st_size != config.CHECKPOINT_SIZE):
            raise ValueError('invalid checkpoint file')
        raw = stream.read(config.CHECKPOINT_SIZE + 1)
        if not os.path.samestat(info, no_reparse(path).lstat()):
            raise ValueError('checkpoint path changed')
    if len(raw) != config.CHECKPOINT_SIZE or sha256(raw).hexdigest() != config.CHECKPOINT_SHA256:
        raise ValueError('checkpoint integrity mismatch')
    return raw


def _load(meter: Meter) -> nn.Module:
    meter.check()
    raw = _checkpoint(Path(os.environ['PRESENT_R3_CHECKPOINT']))
    meter.check()
    network = model.build('present', 'routed', config.INIT_SEED)
    checkpoint.restore(network, raw, identity=config.CHECKPOINT_IDENTITY,
                       max_bytes=config.CHECKPOINT_BYTES)
    meter.check()
    network.requires_grad_(False)
    network.eval()
    return network.to(device=config.GPU_DEVICE, dtype=torch.float32)


def predict(network: nn.Module, plaintext: bytes, meter: Meter) -> Logits:
    """Collect one FP32 logit row per canonical big-endian plaintext word."""
    octets = np.frombuffer(plaintext, dtype=np.uint8).reshape(config.ROWS, config.WIDTH // 8)
    output = np.empty((config.ROWS, config.WIDTH), dtype=np.float32)
    device = torch.device(config.GPU_DEVICE)
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for start in range(0, len(octets), config.BATCH_SIZE):
            chunk = octets[start:start + config.BATCH_SIZE]
            meter.reserve('forward_rows', len(chunk))
            bits = np.unpackbits(chunk, axis=1, bitorder='big').astype(np.float32)
            inputs = torch.from_numpy(bits).to(device=device)
            predicted: Tensor = network(inputs)
            if predicted.dtype != torch.float32 or predicted.shape != bits.shape:
                raise ValueError('invalid prediction shape or dtype')
            # A blocking D2H copy and host validation precede the completion charge.
            received = predicted.to(device='cpu', non_blocking=False).numpy()
            if not np.isfinite(received).all():
                raise ValueError('nonfinite prediction')
            output[start:start + len(chunk)] = received
            meter.complete('forward_rows', len(chunk))
    output.setflags(write=False)
    meter.check()
    return output


def _counts(meter: Meter, expected: Counts) -> dict[str, object]:
    counts = meter.snapshot()
    if any(counts[f'{state}_{kind}'] != limit for kind, limit in expected.items()
           for state in ('attempted', 'completed')):
        raise ValueError('cross-key count mismatch')
    return counts


def _check_source(store: RunStore) -> None:
    if store.current_source_identity() != store.source_snapshot():
        raise ArtifactError('SOURCE_CHANGED')


def run[Score: Mapping[str, object]](
    meter: Meter, store: RunStore, summary: dict[str, object], *,
    gate: Callable[[Meter], None], sample: Callable[[int, Meter], Words],
    open_labels: Callable[[Words, Meter], Callable[[int], Labels]],
    measure: Callable[[Logits, Labels], Score],
    summarize: Callable[[Sequence[Score]], Mapping[str, object]],
) -> None:
    def enter(phase: str) -> None:
        summary['phase'] = phase
        meter.check()

    enter('KAT')
    _check_source(store)
    _counts(meter, config.counts())
    gate(meter)
    _counts(meter, config.counts(kat=True))
    summary['public_kat'] = 'PASSED'

    enter('CHECKPOINT')
    network = _load(meter)
    summary['checkpoint_sha256'] = config.CHECKPOINT_SHA256

    enter('PLAINTEXT')
    sampled = sample(config.ROWS, meter)
    if (type(sampled) is not np.ndarray or sampled.dtype != np.uint64
            or sampled.shape != (config.ROWS,) or np.unique(sampled).size != config.ROWS):
        raise ValueError('expected distinct uint64 plaintexts')
    points = np.frombuffer(sampled.tobytes(), dtype=np.uint64)
    canonical = points.astype('>u8', copy=False).tobytes()
    summary['plaintext_sha256'] = sha256(canonical).hexdigest()

    enter('FORWARD')
    logits = predict(network, canonical, meter)
    _counts(meter, config.counts(kat=True, predicted=True))
    del network

    enter('KEY_BATCH')
    _check_source(store)
    meter.check()
    label = open_labels(points, meter)
    scores: list[Score] = []
    keys: list[dict[str, object]] = []
    for ordinal in range(1, config.KEY_COUNT + 1):
        enter('LABELS')
        panel = label(ordinal)
        _counts(meter, config.counts(ordinal, kat=True, predicted=True))
        enter('SCORE')
        score = measure(logits, panel)
        del panel
        scores.append(score)
        keys.append({**score, 'key_id': f'K{ordinal:02}'})
    del label

    enter('AGGREGATE')
    aggregate = summarize(scores)
    enter('FINALIZE')
    _check_source(store)
    meter.check()
    actual = _counts(meter, config.CAPS)
    store.finalize({'status': 'SUCCEEDED', 'counts': actual, 'summary': {
        **summary, 'phase': 'COMPLETE', 'keys': keys, 'aggregate': aggregate,
    }})
