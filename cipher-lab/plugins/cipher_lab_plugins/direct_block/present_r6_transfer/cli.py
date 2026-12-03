"""Stdlib admission for the six-round transfer and saved-only reporting."""
from __future__ import annotations

from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _main
from ..cube_compare.resources import working_set_bytes
from ..present_r3_key_control.cli import _device
from ..present_r45_transfer import cli as r45
from . import config


def source_identity() -> dict[str, str]:
    folder = Path(__file__).absolute().parent
    modules = ('__init__', 'cli', 'config', 'data', 'runtime', 'score', 'report')
    return r45._pin_files(r45.source_identity(), folder.parents[1],
                          (folder / f'{module}.py' for module in modules))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    import torch

    from ..present64_frontier.data import gate
    from ..present_r3_key_control.runtime import configure
    from ..present_r45_transfer.training import run
    from . import data, runtime, score

    device = torch.device(config.GPU_DEVICE)
    summary['runtime'] = configure(device)
    run(meter, store, summary, gate=gate, load_prefix=runtime.load_prefix,
        make_panels=data.production, make=runtime.engine_factory(device), measure=score.measure,
        recipe=config)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    from .report import report_files

    files = report_files(saved)
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    return files


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    return r45._run_owned(root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
                          method=config.METHOD, slots=config.SLOTS, source=source_identity,
                          rss=working_set_bytes, device=_device, execute=_execute, report=_report,
                          work_summary=config.work_summary)


def main(argv: list[str]) -> int:
    return _main(argv, prog='direct-block-present80-r6-transfer', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
