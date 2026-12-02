"""Assemble independent FP32 engines and verify the bounded artificial replay."""
from __future__ import annotations

import json
from functools import partial
from hashlib import sha256
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn

from cipher_lab.execution import Meter, Stopped

from ..fit import Floats, Labels
from ..present_r3_key_control import config as parent
from ..present_r3_key_control.runtime import ReplayableEngine
from ..present_r3_key_control.runtime import configure as configure
from ..routed_lstm import model
from ..routed_lstm.geometry import wiring_indices, wiring_sha
from . import config


def _initial_sha(network: nn.Module) -> str:
    digest = sha256(b'present-r3-fp32-parameters/v1\n')
    count = 0
    for name, value in network.named_parameters():
        if value.dtype != torch.float32 or value.device.type != 'cpu':
            raise ValueError('expected CPU FP32 initialization')
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode('ascii'))
        digest.update(b'\n')
        digest.update(value.detach().contiguous().numpy().astype('<f4', copy=False).data)
        count += value.numel()
    if count != config.PARAMETERS:
        raise ValueError('unexpected parameter count')
    return digest.hexdigest()


def make_engine(device: torch.device, slot: str, seed: int,
                evidence: dict[str, object]) -> ReplayableEngine:
    _, expected_seed, variant = config.ARMS[slot]
    if seed != expected_seed:
        raise ValueError('wrong arm seed')
    network = model.build('present', 'routed', seed, residual=variant == 'residual')
    (gather,) = wiring_indices('present', 'routed')
    buffers = dict(network.named_buffers())
    if any(tuple(buffers[f'routes.{index}.indices'].tolist()) != gather for index in range(2)):
        raise ValueError('unexpected actual wiring')
    identity = f'{config.METHOD}/{slot}'
    evidence.update(initial_sha256=_initial_sha(network),
                    wiring_sha=wiring_sha('present', 'routed'),
                    checkpoint_identity=identity, parameters=config.PARAMETERS)
    return ReplayableEngine(network, device, identity=identity, width=config.WIDTH,
                            optimizer_factory=partial(torch.optim.RMSprop,
                                                      **parent.optimizer_options()),
                            clip=None, checkpoint_bytes=config.CHECKPOINT_BYTES)


def preflight(meter: Meter, evidence: dict[str, object], *, device: torch.device) -> None:
    """Two same-seed artificial replays per variant, outside the formal counts."""
    rows = config.BATCH_SIZE
    counts = dict.fromkeys(('attempted_forward_rows', 'completed_forward_rows',
                            'attempted_optimizer_updates', 'completed_optimizer_updates'), 0)
    variants: dict[str, dict[str, object]] = {}
    evidence.update(status='RUNNING', batch_rows=rows, variants=variants, counts=counts)
    started = meter.snapshot()

    def replay(slot: str, x: Floats, y: Labels, identity: dict[str, object],
               ) -> tuple[dict[str, Tensor], Floats]:
        meter.check()
        engine = make_engine(device, slot, config.ARMS[slot][1], identity)
        meter.check()
        counts['attempted_forward_rows'] += rows
        backward = engine.train_forward(x)
        counts['completed_forward_rows'] += rows
        meter.check()
        backward(y)
        del backward
        meter.check()
        counts['attempted_optimizer_updates'] += 1
        engine.update()
        counts['completed_optimizer_updates'] += 1
        meter.check()
        counts['attempted_forward_rows'] += rows
        output = engine.predict(x)
        counts['completed_forward_rows'] += rows
        if output.shape != x.shape or output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError('invalid deterministic replay output')
        meter.check()
        return engine.replay_state(), output

    try:
        indices = np.arange(rows * config.WIDTH).reshape(rows, config.WIDTH)
        row = indices // config.WIDTH
        x = ((indices * 17 + row * 3) % 31 < 15).astype(np.float32)
        y = ((indices * 11 + row * 5) % 29 < 14).astype(np.uint8)
        for variant in config.VARIANTS:
            slot = f'{config.PAIRS[0]}-{variant}'
            first: dict[str, object] = {}
            second: dict[str, object] = {}
            variants[variant] = first
            state1, out1 = replay(slot, x, y, first)
            state2, out2 = replay(slot, x, y, second)
            state_equal = state1.keys() == state2.keys() and all(
                torch.equal(state1[name], state2[name]) for name in state1)
            out_equal = np.array_equal(out1, out2)
            first.update(state_equal=state_equal, output_equal=out_equal)
            meter.check()
            if (not state_equal or not out_equal
                    or first['initial_sha256'] != second['initial_sha256']):
                raise ValueError('deterministic replay mismatch')
            del state1, state2, out1, out2
        if variants['original']['initial_sha256'] != variants['residual']['initial_sha256']:
            raise ValueError('preflight variant initialization mismatch')
        evidence['status'] = 'PASSED'
    except (Stopped, KeyboardInterrupt):
        evidence['status'] = 'STOPPED'
        raise
    except Exception:
        evidence['status'] = 'FAILED'
        raise
    finally:
        current = meter.snapshot()
        for clock in ('wall', 'cpu'):
            key = f'{clock}_elapsed_seconds'
            evidence[f'{clock}_seconds'] = cast(float, current[key]) - cast(float, started[key])
