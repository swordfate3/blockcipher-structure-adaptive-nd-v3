"""Stdlib admission and native RunStore ownership for the fixed-XOR recipe."""
from __future__ import annotations

import json
import os
import re
import sys
from functools import partial
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

_FOLDER = Path(__file__).absolute().parent
_MODULES = ('__init__', 'cli', 'config', 'data', 'model', 'observe', 'report', 'score', 'training')
_PIN_ENV = 'SKINNY_R3_XOR_SOURCE_SHA256'


def release_source_sha256(identity: dict[str, str]) -> str:
    """Hash the canonical JSON inventory used by the external release pin."""
    canonical = json.dumps(identity, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return sha256(canonical.encode('utf-8')).hexdigest()


def source_identity() -> dict[str, str]:
    """Pin this plugin and the inherited owner, runtime, data and report closure."""
    from ..present_r45_transfer.cli import _pin_files
    from ..routed64_frontier.cli import source_identity as routed_identity

    return _pin_files(routed_identity(), _FOLDER.parents[1],
                      (_FOLDER / f'{name}.py' for name in _MODULES))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object], *,
             test_forwards: dict[str, int]) -> None:
    if store.current_source_identity() != store.source_snapshot():
        raise ArtifactError('SOURCE_CHANGED')
    from . import training

    training.production(meter, store, summary, test_forwards=test_forwards)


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
    from ...innovation1.prefix_bridge.cli import _emit
    from ..cube_compare.resources import working_set_bytes
    from ..present_kimura.cli import _device
    from ..present_r45_transfer.cli import _run_owned
    from . import config

    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    if startup is None or recipe != config.recipe():
        return _emit('FAILED', 'SOURCE_CHANGED', 4)

    def source() -> dict[str, str]:
        current = source_identity()
        if current != startup:
            raise ArtifactError('SOURCE_CHANGED')
        return current

    test_forwards: dict[str, int] = {}
    return _run_owned(root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
                      method=config.METHOD, slots=config.SLOTS, source=source,
                      rss=working_set_bytes, device=_device, report=_report,
                      execute=partial(_execute, test_forwards=test_forwards),
                      work_summary=partial(config.work_summary, test_forwards=test_forwards),
                      enforce_failure_report_deadline=True)


def main(argv: list[str]) -> int:
    try:
        from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main

        if argv[:1] == ['validate']:
            argv = ['check', *argv[1:]]
        startup = None
        if argv[:1] == ['run']:
            pin = os.environ.get(_PIN_ENV)
            if pin is None:
                return _emit('FAILED', 'SOURCE_PIN_MISSING', 4)
            if re.fullmatch(r'[0-9a-f]{64}', pin) is None:
                return _emit('FAILED', 'SOURCE_PIN_INVALID', 4)
            # Inherited config imports can precede the first read of their files.
            # Compare against the release inventory before accepting a local snapshot.
            try:
                startup = source_identity()
            except ArtifactError as error:
                return _emit('FAILED', _artifact_reason(error, 'SOURCE_UNAVAILABLE'), 4)
            if release_source_sha256(startup) != pin:
                return _emit('FAILED', 'SOURCE_CHANGED', 4)
        from . import config

        return _main(argv, prog='direct-block-skinny-r3-fixed-xor', recipe=config.recipe(),
                     wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                     output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks,
                     runner=partial(_run, startup=startup))
    except KeyboardInterrupt:
        # The shared CLI import itself may have been interrupted.
        print(json.dumps({'status': 'STOPPED', 'reason': 'INTERRUPTED'}), file=sys.stderr)
        return 3
