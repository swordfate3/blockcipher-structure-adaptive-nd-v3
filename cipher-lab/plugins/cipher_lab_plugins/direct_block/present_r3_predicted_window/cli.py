"""Stdlib recipe admission with an external pin and retained RunStore ownership."""
from __future__ import annotations

import json
import os
import re
import sys
from functools import partial
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ..cube_compare.resources import working_set_bytes
from ..present_r3_key_control.cli import _device
from ..present_r45_transfer import cli as r45
from ..skinny_r3_xor.cli import release_source_sha256 as release_source_sha256
from . import config


def source_identity() -> dict[str, str]:
    folder = Path(__file__).absolute().parent
    modules = ('__init__', 'cli', 'config', 'data', 'windows', 'model', 'runtime', 'training',
               'score', 'report')
    root = folder.parents[1]
    inherited = r45.source_identity()
    paths = [folder / f'{name}.py' for name in modules]
    paths.extend(root / 'direct_block' / 'skinny_r3_xor' / name
                 for name in ('__init__.py', 'cli.py'))
    return r45._pin_files(inherited, root, paths)


def _execute(meter: Meter, store: RunStore, summary: dict[str, object], *,
             work: dict[str, int]) -> None:
    if store.current_source_identity() != store.source_snapshot():
        raise ArtifactError('SOURCE_CHANGED')
    from . import training

    training.production(meter, store, summary, work=work)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    from .report import report_files

    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    files = report_files(saved)
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    return files


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks, *,
         startup: dict[str, str] | None) -> int:
    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    if startup is None or recipe != config.recipe():
        return _emit('FAILED', 'SOURCE_CHANGED', 4)

    def source() -> dict[str, str]:
        current = source_identity()
        if current != startup:
            raise ArtifactError('SOURCE_CHANGED')
        return current

    work = {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in config.work_caps()}
    return r45._run_owned(root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
                          method=config.METHOD, slots=config.SLOTS, source=source,
                          rss=working_set_bytes, device=_device, report=_report,
                          execute=partial(_execute, work=work),
                          work_summary=lambda actual, arms: dict(work),
                          enforce_failure_report_deadline=True, recover_unreadable_run=True)


def main(argv: list[str]) -> int:
    try:
        startup = None
        if argv[:1] == ['run']:
            pin = os.environ.get(config.SOURCE_PIN_ENV)
            if pin is None:
                return _emit('FAILED', 'SOURCE_PIN_MISSING', 4)
            if re.fullmatch(r'[0-9a-f]{64}', pin) is None:
                return _emit('FAILED', 'SOURCE_PIN_INVALID', 4)
            try:
                startup = source_identity()
            except ArtifactError as error:
                return _emit('FAILED', _artifact_reason(error, 'SOURCE_UNAVAILABLE'), 4)
            if release_source_sha256(startup) != pin:
                return _emit('FAILED', 'SOURCE_CHANGED', 4)
        return _main(argv, prog='direct-block-present-r3-predicted-window', recipe=config.recipe(),
                     wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                     output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks,
                     runner=partial(_run, startup=startup))
    except KeyboardInterrupt:
        print(json.dumps({'status': 'STOPPED', 'reason': 'INTERRUPTED'}), file=sys.stderr)
        return 3
