"""Stdlib recipe admission and owned six-fit run."""
from __future__ import annotations

from pathlib import Path

from cipher_lab.artifacts import RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ..prefix_bridge.cli import _device, _emit, _main, _run_owned
from ..present_card_fresh import config as pure
from . import config


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_ARGUMENTS_OR_CONFIG', 2)

    from .source import source_identity

    def execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        from cipher_lab_plugins.direct_block.cube_compare.preflight import gpu_peaks

        from ..prefix_bridge.runtime import configure
        from ..present_card_per_pair_key import gate
        from . import data, score, training
        from .runtime import FitRuntime

        source = store.source_snapshot()
        summary['runtime'] = configure()

        def make(slot: str, arm: dict[str, object], train: bool, origin: int) -> FitRuntime:
            return FitRuntime(slot, arm, train, source=source, run_id=run_id, origin=origin)

        def panels_for(active: Meter) -> data.Panels:
            try:
                return data.production_panels(active)
            except data.PanelAdmissionError as error:
                summary['key_audit'] = dict(error.key_audit)
                raise

        training.run(meter, store, summary, gate=gate.production, panels_for=panels_for,
                     make=make, peaks=gpu_peaks, measure=score.measure)

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        from .report import report_files

        return report_files(saved)

    return _run_owned(root, run_id, recipe, policy, clocks, slots=config.SLOTS,
                      source_identity=source_identity, device=_device, execute=execute,
                      report=report)


def main(argv: list[str]) -> int:
    return _main(argv, prog='present-card-heldout-keys', recipe=config.recipe(),
                 wall=pure.WALL_SECONDS, cpu=pure.CPU_SECONDS, rss=pure.RSS_BYTES,
                 output=pure.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
