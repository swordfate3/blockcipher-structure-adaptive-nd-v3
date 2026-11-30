"""Admit the fixed one-panel round recipe and bind the existing GPU runtime."""
from __future__ import annotations

from collections.abc import Callable
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _device, _main, _run_owned
from ..bit_structure.source import source_identity as bit_source_identity
from . import config

if TYPE_CHECKING:
    from torch import nn


def source_identity() -> dict[str, str]:
    result = bit_source_identity()
    prefix = 'cipher_lab_plugins/direct_block/round_scale/'
    required = {prefix + name + '.py' for name in (
        '__init__', 'cli', 'config', 'data', 'report', 'training',
    )}
    if not required <= result.keys():
        raise ArtifactError('SOURCE_UNAVAILABLE')
    return result


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    from .report import report_files

    def build_model(seed: int) -> nn.Module:
        from ..bit_structure.model import build

        return build('mlp', seed, rounds=config.MODEL_ROUNDS)

    return _run_variant(root, run_id, recipe, policy, clocks, build_model=build_model,
                        method=config.METHOD, parameters=config.PARAMS,
                        checkpoint_bytes=config.CHECKPOINT_BYTES, data_seed=config.DATA_SEED,
                        source=source_identity, report=report_files)


def _run_variant(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
                 clocks: Clocks, *, build_model: Callable[[int], nn.Module], method: str,
                 parameters: int, checkpoint_bytes: int, data_seed: int,
                 source: Callable[[], dict[str, str]],
                 report: Callable[[dict[str, object]], dict[str, bytes]]) -> int:
    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        import torch

        from ..cube_compare.checkpoint import dump
        from ..cube_compare.config import GPU_DEVICE
        from ..cube_compare.engine import TorchEngine, configure_runtime
        from ..cube_compare.preflight import gpu_peaks
        from ..split8.kat import production
        from . import data, training

        summary['runtime'] = configure_runtime()

        def make(slot: str, arm: dict[str, object], seed: int) -> TorchEngine:
            model = build_model(seed)
            arm['parameters'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            arm['initial_sha256'] = sha256(dump(model, identity='initial')).hexdigest()
            return TorchEngine(model, torch.device(GPU_DEVICE), width=32,
                               identity=f'{method}/{slot}')

        training.run(meter, store, summary, gate=production,
                     make_panel=partial(data.production_panel, seed=data_seed), make=make,
                     peaks=gpu_peaks, method=method, parameters=parameters,
                     checkpoint_bytes=checkpoint_bytes)

    return _run_owned(root, run_id, recipe, policy, clocks, slots=config.SLOTS, device=_device,
                      source_identity=source, execute=execute, report=report)


def main(argv: list[str]) -> int:
    return _main(argv, prog='simon32-r56-mlp-10m', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
