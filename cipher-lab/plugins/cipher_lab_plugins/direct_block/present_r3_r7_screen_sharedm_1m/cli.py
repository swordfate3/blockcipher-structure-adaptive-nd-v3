"""Stdlib admission and RunStore ownership for the Shared-M screen."""
from __future__ import annotations

import json
import os
import re
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import cast

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ...innovation1.present_card_fresh import source as card_source
from ..cube_compare.resources import working_set_bytes
from ..present_r3_key_control.cli import _device
from ..present_r3_r7_screen_resnet import cli as old_resnet
from ..present_r45_transfer import cli as r45
from ..skinny_r3_xor.cli import release_source_sha256
from . import config

_MODULES = ('__init__', 'config', 'cli', 'replay', 'runtime', 'report')


def source_identity() -> dict[str, str]:
    """Bind the inherited screen closure, the complete Card closure and this plugin."""
    folder = Path(__file__).absolute().parent
    inherited = old_resnet.source_identity()
    card = card_source.source_identity()
    # Both upstream inventories include the Card under the same path keys.
    if any(inherited[key] != card[key] for key in inherited.keys() & card.keys()):
        raise ArtifactError('SOURCE_CHANGED')
    added = r45._pin_files({}, folder.parents[1],
                           (folder / f'{name}.py' for name in _MODULES))
    if added.keys() & (inherited.keys() | card.keys()):
        raise ArtifactError('SOURCE_CHANGED')
    return dict(sorted((inherited | card | added).items()))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object], *,
             work: dict[str, int]) -> None:
    if store.current_source_identity() != store.source_snapshot():
        raise ArtifactError('SOURCE_CHANGED')
    from . import replay

    replay.run(meter, store, summary, work=work)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    report = import_module('.report', __package__)
    files: object = report.report_files(saved)
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    if not isinstance(files, dict):
        raise ValueError('report_files must return a file mapping')
    return cast(dict[str, bytes], files)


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
    return r45._run_owned(
        root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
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
        return _main(argv, prog='direct-block-present80-r3-r7-screen-sharedm-1m',
                     recipe=config.recipe(), wall=config.WALL_SECONDS,
                     cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                     output=config.OUTPUT_BYTES, caps=config.CAPS,
                     clocks_factory=Clocks, runner=partial(_run, startup=startup))
    except KeyboardInterrupt:
        print(json.dumps({'status': 'STOPPED', 'reason': 'INTERRUPTED'}), file=sys.stderr)
        return 3
