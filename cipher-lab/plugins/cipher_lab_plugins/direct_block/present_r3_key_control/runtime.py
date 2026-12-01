"""Deterministic FP32 runtime and artificial same-seed replay gate."""
from __future__ import annotations

import os
import platform
from functools import partial
from typing import cast

import numpy as np
import torch
from torch import Tensor

from cipher_lab.execution import Meter, Stopped

from ..cube_compare.engine import configure_runtime
from ..fit import Floats, Labels
from ..present_r3_matched.runtime import _MatchedEngine
from ..routed_lstm import model
from . import config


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


class ReplayableEngine(_MatchedEngine):
    def replay_state(self) -> dict[str, Tensor]:
        return {name: value.detach().cpu().clone()
                for name, value in self._model.state_dict().items()}


def make_engine(device: torch.device, seed: int, identity: str) -> ReplayableEngine:
    network = model.build('present', 'routed', seed)
    factory = partial(torch.optim.RMSprop, **config.optimizer_options())
    return ReplayableEngine(network, device, identity=identity, width=config.WIDTH,
                            optimizer_factory=factory, clip=None,
                            checkpoint_bytes=config.CHECKPOINT_BYTES)


def preflight(meter: Meter, evidence: dict[str, object], *, device: torch.device) -> None:
    """Use the formal meter's resource checks and an independent work ledger."""
    batch_rows = config.BATCH_SIZE
    seed = config.ARMS[config.SLOTS[0]][1]
    counts = dict.fromkeys(('attempted_optimizer_updates', 'completed_optimizer_updates',
                            'attempted_forward_rows', 'completed_forward_rows'), 0)
    evidence.update(status='RUNNING', init_seed=seed, batch_rows=batch_rows, replays=2,
                    state_equal=None, output_equal=None, **counts)
    started = meter.snapshot()

    def replay(x: Floats, y: Labels) -> tuple[dict[str, Tensor], Tensor]:
        meter.check()
        engine = make_engine(device, seed, f'{config.METHOD}/preflight')
        meter.check()
        counts['attempted_forward_rows'] += batch_rows
        backward = engine.train_forward(x)
        counts['completed_forward_rows'] += batch_rows
        meter.check()
        backward(y)
        del backward
        meter.check()
        counts['attempted_optimizer_updates'] += 1
        engine.update()
        counts['completed_optimizer_updates'] += 1
        meter.check()
        counts['attempted_forward_rows'] += batch_rows
        logits = engine.predict(x)
        if logits.shape != x.shape or logits.dtype != np.float32 or not np.isfinite(logits).all():
            raise ValueError('invalid deterministic replay output')
        counts['completed_forward_rows'] += batch_rows
        meter.check()
        state = engine.replay_state()
        result = torch.from_numpy(logits).clone()
        meter.check()
        return state, result

    try:
        meter.check()
        started = meter.snapshot()
        indices = np.arange(batch_rows * config.WIDTH).reshape(batch_rows, config.WIDTH)
        rows = indices // config.WIDTH
        x = ((indices * 17 + rows * 3) % 31 < 15).astype(np.float32)
        y = ((indices * 11 + rows * 5) % 29 < 14).astype(np.uint8)
        state1, output1 = replay(x, y)
        state2, output2 = replay(x, y)
        state_equal = state1.keys() == state2.keys() and all(
            torch.equal(state1[key], state2[key]) for key in state1)
        output_equal = torch.equal(output1, output2)
        evidence.update(state_equal=state_equal, output_equal=output_equal)
        meter.check()
        if not state_equal or not output_equal:
            raise ValueError('deterministic replay mismatch')
        evidence['status'] = 'PASSED'
    except (Stopped, KeyboardInterrupt):
        evidence['status'] = 'STOPPED'
        raise
    except Exception:
        evidence['status'] = 'FAILED'
        raise
    finally:
        current = meter.snapshot()
        evidence.update(counts, wall_seconds=cast(float, current['wall_elapsed_seconds'])
                        - cast(float, started['wall_elapsed_seconds']),
                        cpu_seconds=cast(float, current['cpu_elapsed_seconds'])
                        - cast(float, started['cpu_elapsed_seconds']))
