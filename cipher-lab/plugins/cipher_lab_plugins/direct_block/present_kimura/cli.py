"""Bind the frozen Kimura recipe to the existing plugin entry and run owner."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _main, _run_owned
from ...innovation1.source import no_reparse
from ..present64_frontier.cli import source_identity as frontier_identity
from . import config


def source_identity() -> dict[str, str]:
    """Extend the existing PRESENT runtime closure with all Kimura modules."""
    result = frontier_identity()
    folder = Path(__file__).absolute().parent
    prefix = 'cipher_lab_plugins/direct_block/present_kimura'
    try:
        for name in ('__init__', 'cli', 'config', 'data', 'model', 'report', 'score', 'training'):
            result[f'{prefix}/{name}.py'] = sha256(
                no_reparse(folder / f'{name}.py').read_bytes()).hexdigest()
        _source(result)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def _device() -> dict[str, object]:
    from ..cube_compare.preflight import DeviceError, gpu_gate

    identity = gpu_gate()
    free = identity.get('entry_free_bytes')
    if type(free) is not int or free < config.GPU_FREE_BYTES:
        raise DeviceError('GPU_FREE_MEMORY')
    return identity


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
         clocks: Clocks) -> int:
    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        import torch

        from ..cube_compare.engine import TorchEngine, configure_runtime
        from ..cube_compare.preflight import gpu_peaks
        from ..present64_frontier.data import gate
        from . import data, model, score, training

        summary['runtime'] = configure_runtime()
        device = torch.device(config.GPU_DEVICE)

        def make(depth: int) -> TorchEngine:
            layers, width, optimizer, lr = config.ARCHITECTURES[depth]
            return model.make_engine(config.INIT_SEED, layers=layers, width=width,
                                     optimizer=optimizer, lr=lr, device=device,
                                     identity=f'{config.METHOD}/r{depth}-final')

        training.run(meter, store, summary, gate=gate, make=make, measure=score.measure,
                     make_panels=lambda ledger: data.production_panels(
                         ledger, config.TRAIN_ROWS, config.TEST_ROWS),
                     read_snapshot=lambda: read_saved(root, run_id), peaks=gpu_peaks)

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        from .report import report_files

        return report_files(saved)

    return _run_owned(root, run_id, recipe, policy, clocks, slots=config.SLOTS,
                      source_identity=source_identity, device=_device,
                      execute=execute, report=report)


def main(argv: list[str]) -> int:
    return _main(argv, prog='present80-kimura-lstm', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
