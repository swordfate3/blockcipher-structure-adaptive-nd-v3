"""Stdlib preflight and native owner binding for the fixed Routed64 recipe."""
from __future__ import annotations

from functools import partial
from hashlib import sha256
from pathlib import Path

from cipher_lab import artifacts
from cipher_lab.artifacts import ArtifactError, RunStore, _source
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _main
from ...innovation1.source import no_reparse
from ..cube_compare.resources import working_set_bytes
from ..present_kimura.cli import _device
from ..present_r45_transfer.cli import _run_owned as _run_owned
from ..present_r45_transfer.cli import source_identity as shared_identity
from . import config


def _pin_sources(shared: dict[str, str], plugins: Path, core: Path) -> dict[str, str]:
    result = dict(shared)
    inventory = {
        plugins: tuple(f'direct_block/routed64_frontier/{name}.py' for name in
                       ('__init__', 'cli', 'config', 'data', 'geometry', 'key_archive', 'model',
                        'runtime', 'training', 'score', 'report')),
        core: ('ciphers/simon.py', 'ciphers/skinny.py', 'ciphers/speck64.py'),
    }
    try:
        for root, names in inventory.items():
            for rel in names:
                source_file = no_reparse(root / rel)
                result[f'{root.name}/{rel}'] = sha256(source_file.read_bytes()).hexdigest()
        _source(result)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def source_identity() -> dict[str, str]:
    """Pin exact files from the active plugin and core package roots."""
    return _pin_sources(shared_identity(), Path(__file__).absolute().parents[2],
                        Path(artifacts.__file__).absolute().parent)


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
    return report_files(saved)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    test_forwards: dict[str, int] = {}
    return _run_owned(root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
                      method=config.METHOD, slots=config.SLOTS, source=source_identity,
                      rss=working_set_bytes, device=_device, report=_report,
                      execute=partial(_execute, test_forwards=test_forwards),
                      work_summary=partial(config.work_summary, test_forwards=test_forwards))


def main(argv: list[str]) -> int:
    if argv[:1] == ['validate']:
        argv = ['check', *argv[1:]]
    return _main(argv, prog='direct-block-routed64-frontier', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
