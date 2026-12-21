"""Stdlib admission to the existing source-pinned RunStore owner."""
from __future__ import annotations

import os
import re
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _source
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ...innovation1.source import no_reparse
from ..cube_compare.resources import working_set_bytes
from ..present_r45_transfer.cli import _run_owned
from ..simeck_r3_predicted_pair import cli as base
from ..simeck_r3_predicted_pair.cli import release_source_sha256 as release_source_sha256
from . import config

_EXTRA = {
    'direct_boundary_cham': '__init__ cli config data report runtime score training',
    'cross_structure_state_pair': '__init__ config data score',
    'present64_frontier': 'cli config data',
    'present_kimura': 'cli',
    'present_r34_transfer': 'cli',
    'present_r3_key_control': 'cli data',
    'present_r3_residual_stability': '__init__ config',
    'present_r45_transfer': '__init__ cli config data',
    'routed_lstm': 'cli cross_key_cli cross_key_data',
    'routed64_completion': 'data',
    'routed64_frontier': 'key_archive',
    'simeck_r3_filtered_arm': '__init__ config runtime',
}


def source_identity() -> dict[str, str]:
    files = base.source_identity()
    prefix = 'plugins/cipher_lab_plugins/direct_block'
    try:
        for branch, stems in _EXTRA.items():
            folder = base._ROOT / prefix / branch
            for stem in stems.split():
                path = no_reparse(folder / f'{stem}.py')
                package = stem == '__init__'
                name = f'cipher_lab_plugins.direct_block.{branch}'
                if not package:
                    name += f'.{stem}'
                base._module_path(name, path, package=package,
                                  search=[str(folder.parent if package else folder)])
                relative = path.relative_to(base._ROOT).as_posix()
                files[relative] = sha256(path.read_bytes()).hexdigest()
        relative = 'plugins/cipher_lab_plugins/innovation1/present_card_fresh/source.py'
        path = no_reparse(base._ROOT / relative)
        base._module_path('cipher_lab_plugins.innovation1.present_card_fresh.source', path,
                          package=False, search=[str(path.parent)])
        files[relative] = sha256(path.read_bytes()).hexdigest()
        _source(files)
    except ArtifactError as error:
        if str(error) == 'SOURCE_CHANGED':
            raise
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    except (AttributeError, ImportError, RuntimeError, TypeError):
        raise ArtifactError('SOURCE_CHANGED') from None
    return dict(sorted(files.items()))


def _device() -> dict[str, object]:
    from .runtime import device

    return device()


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from .training import production

    production(meter, store, summary)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .report import report_files

    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    files = report_files(saved)
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    return files


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    pin = os.environ.get(config.SOURCE_PIN_ENV)
    if pin is None:
        return _emit('FAILED', 'SOURCE_PIN_MISSING', 4)
    if re.fullmatch('[0-9a-f]{64}', pin) is None:
        return _emit('FAILED', 'SOURCE_PIN_INVALID', 4)

    def source() -> dict[str, str]:
        current = source_identity()
        if release_source_sha256(current) != pin:
            raise ArtifactError('SOURCE_CHANGED')
        return current

    # Check the external pin before the owner can claim a destination.
    try:
        source()
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'SOURCE_UNAVAILABLE'), 4)
    return _run_owned(root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
                      method=config.METHOD, slots=config.SLOTS, source=source,
                      rss=working_set_bytes, device=_device, execute=_execute, report=_report,
                      work_summary=lambda counts, arms: {'slots_recorded': len(arms)},
                      recover_unreadable_run=True)


def main(argv: list[str]) -> int:
    try:
        return _main(argv, prog=config.METHOD, recipe=config.recipe(), wall=config.WALL_SECONDS,
                     cpu=config.CPU_SECONDS, rss=config.RSS_BYTES, output=config.OUTPUT_BYTES,
                     caps=config.CAPS, clocks_factory=Clocks, runner=_run)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
