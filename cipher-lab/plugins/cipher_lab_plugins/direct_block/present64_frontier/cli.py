"""Bind the frozen PRESENT prediction recipe to the common run owner."""
from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch.nn import Module

from cipher_lab.artifacts import ArtifactError, RunStore, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _device, _main, _run_owned
from ...innovation1.present_card_fresh.source import source_identity as card_identity
from ...innovation1.source import no_reparse
from . import config


def source_identity() -> dict[str, str]:
    """Hash the in-checkout inventory; the controller pins config bytes separately."""
    result = card_identity()
    root = Path(__file__).absolute().parents[2]
    inventory = {
        'direct_block': ('model',),
        'direct_block/cube_compare': ('checkpoint', 'data', 'engine', 'lstm', 'lstm64', 'model'),
        'direct_block/present64_frontier': ('__init__', 'cli', 'config', 'data', 'metrics',
                                            'model', 'training', 'report', 'lstm_cli'),
    }
    try:
        for pkg, modules in inventory.items():
            for name in modules:
                rel = Path(pkg, name + '.py')
                result[f'{root.name}/{rel.as_posix()}'] = sha256(
                    no_reparse(root / rel).read_bytes()).hexdigest()
        _source(result)
    except (ValueError, OSError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
         clocks: Clocks) -> int:
    def build(seed: int) -> Module:
        from . import model

        return model.build(seed)

    return _run_variant(root, run_id, recipe, policy, clocks, method=config.METHOD, build=build)


def _run_variant(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
                 clocks: Clocks, *, method: str, build: Callable[[int], Module]) -> int:
    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        import torch

        from ..cube_compare.checkpoint import dump
        from ..cube_compare.config import GPU_DEVICE
        from ..cube_compare.engine import TorchEngine, configure_runtime
        from ..cube_compare.preflight import gpu_peaks
        from . import data, metrics, training

        summary['runtime'] = configure_runtime()

        def make(depth: int, slot: str, arm: dict[str, object], seed: int) -> TorchEngine:
            network = build(seed)
            arm['parameters'] = sum(p.numel() for p in network.parameters() if p.requires_grad)
            arm['initial_sha256'] = sha256(dump(network, identity='initial')).hexdigest()
            return TorchEngine(network, torch.device(GPU_DEVICE),
                               identity=f'{method}/{slot}', width=64)

        training.run(meter, store, summary, gate=data.gate, make_panels=data.production_panels,
                     make=make, read_snapshot=lambda: read_saved(root, run_id), metrics=metrics,
                     peaks=gpu_peaks, method=method)

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        from .report import report_files

        return report_files(saved)

    return _run_owned(root, run_id, recipe, policy, clocks, slots=config.SLOTS,
                      source_identity=source_identity, device=_device,
                      execute=execute, report=report)


def main(argv: list[str]) -> int:
    return _main(argv, prog='present64-frontier', recipe=config.recipe(), wall=config.WALL_SECONDS,
                 cpu=config.CPU_SECONDS, rss=config.RSS_BYTES, output=config.OUTPUT_BYTES,
                 caps=config.CAPS, clocks_factory=Clocks, runner=_run)
