"""Bind the matched recipe to the existing CLI, device gate and run owner."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _source
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _main, _run_owned
from ...innovation1.source import no_reparse
from ..present_kimura.cli import _device
from ..present_kimura.cli import source_identity as kimura_identity
from . import config


def source_identity() -> dict[str, str]:
    """Extend the existing runtime closure. The controller pins config bytes separately."""
    result = kimura_identity()
    folder = Path(__file__).absolute().parent
    prefix = 'cipher_lab_plugins/direct_block/present_r3_matched'
    try:
        for name in ('__init__', 'cli', 'config', 'report', 'runtime', 'score', 'training'):
            result[f'{prefix}/{name}.py'] = sha256(
                no_reparse(folder / f'{name}.py').read_bytes()).hexdigest()
        _source(result)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
         clocks: Clocks) -> int:
    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        import torch

        from ..cube_compare.engine import configure_runtime
        from ..cube_compare.preflight import gpu_peaks
        from ..present_kimura import data
        from . import runtime, training

        summary['runtime'] = configure_runtime()
        device = torch.device(config.GPU_DEVICE)
        training.run(meter, store, summary, gate=data.gate,
                     make_panels=lambda ledger: data.production_panels(
                         ledger, {config.ROUNDS: config.TRAIN_ROWS}, config.TEST_ROWS),
                     make=lambda arm: runtime.make_engine(arm, device), peaks=gpu_peaks)

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        from .report import report_files

        return report_files(saved)

    return _run_owned(root, run_id, recipe, policy, clocks, slots=config.SLOTS,
                      source_identity=source_identity, device=_device,
                      execute=execute, report=report)


def main(argv: list[str]) -> int:
    return _main(argv, prog='present80-r3-matched', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
