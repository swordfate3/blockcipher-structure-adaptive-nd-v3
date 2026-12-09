"""Own the R10 run and bind its sources before importing scientific providers."""
from __future__ import annotations

import os
import re
import sys
from functools import partial
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import cast

import cipher_lab
from cipher_lab.artifacts import ArtifactError, RunStore
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ..cube_compare.resources import working_set_bytes
from ..present_r3_key_control.cli import _device
from ..present_r3_state_pair_r7 import cli as r7_cli
from ..present_r45_transfer import cli as owner
from ..skinny_r3_xor.cli import release_source_sha256
from . import config

_MODULES = ('__init__', 'config', 'cli', 'runtime', 'replay', 'data', 'report')
_RESUME = 'src/cipher_lab/ciphers/present_resume10.py'


def _verify_core(core: Path) -> None:
    try:
        if Path(cipher_lab.__file__).resolve(strict=True) != core / '__init__.py':
            raise ArtifactError('SOURCE_CHANGED')
        name = 'cipher_lab.ciphers'
        if name in sys.modules:
            origin = getattr(sys.modules[name], '__file__', None)
            locations = getattr(sys.modules[name], '__path__', None)
        else:
            # Inspect the package without executing its initializer.
            spec = find_spec(name)
            origin = spec.origin if spec else None
            locations = spec.submodule_search_locations if spec else None
        ciphers = core / 'ciphers'
        if (origin is None or locations is None
                or Path(origin).resolve(strict=True) != ciphers / '__init__.py'
                or [Path(path).resolve(strict=True) for path in locations] != [ciphers]):
            raise ArtifactError('SOURCE_CHANGED')

        leaf = f'{name}.present_resume10'
        resume = ciphers / 'present_resume10.py'
        leaf_spec = None
        if leaf in sys.modules:
            module = sys.modules[leaf]
            if (not isinstance(module, ModuleType) or module.__file__ is None
                    or Path(module.__file__).resolve(strict=True) != resume):
                raise ArtifactError('SOURCE_CHANGED')
            leaf_spec = module.__spec__
        else:
            # Dotted util.find_spec would import the parent. Ask the same
            # finders directly using the verified package search path.
            for finder in tuple(sys.meta_path):
                find = getattr(finder, 'find_spec', None)
                if find is not None:
                    leaf_spec = find(leaf, locations)
                    if leaf_spec is not None:
                        break
        if (isinstance(leaf_spec, ModuleSpec) and leaf_spec.name == leaf
                and leaf_spec.loader is not None and leaf_spec.origin is not None
                and Path(leaf_spec.origin).resolve(strict=True) == resume):
            return
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        pass
    raise ArtifactError('SOURCE_CHANGED')


def source_identity() -> dict[str, str]:
    """Pin the R7 closure, the R10 plugin and its public continuation core."""
    folder = Path(__file__).absolute().parent
    repository = folder.parents[3]
    resume = repository / _RESUME
    _verify_core(resume.parents[1])
    inherited = r7_cli.source_identity()
    added = owner._pin_files({}, folder.parents[1],
                             (folder / f'{name}.py' for name in _MODULES))
    added = owner._pin_files(added, repository, (resume,))
    if added.keys() & inherited.keys():
        raise ArtifactError('SOURCE_CHANGED')
    return dict(sorted((inherited | added).items()))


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
    return owner._run_owned(
        root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID, method=config.METHOD,
        slots=config.SLOTS, source=source, rss=working_set_bytes, device=_device, report=_report,
        execute=partial(_execute, work=work), work_summary=lambda counts, arms: dict(work),
        enforce_failure_report_deadline=True, recover_unreadable_run=True,
    )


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
        return _main(argv, prog='direct-block-present80-r3-state-pair-r10', recipe=config.recipe(),
                     wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                     output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks,
                     runner=partial(_run, startup=startup))
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
