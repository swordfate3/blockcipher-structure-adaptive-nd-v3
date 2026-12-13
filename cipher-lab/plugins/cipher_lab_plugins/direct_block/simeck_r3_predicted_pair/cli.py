"""Admit the frozen predicted-pair recipe and publish the terminal saved record."""
from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from functools import partial
from hashlib import sha256
from importlib.machinery import ModuleSpec
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _mapping, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ...innovation1.source import no_reparse
from ..cube_compare.resources import working_set_bytes
from . import config

_ROOT = Path(__file__).absolute().parents[4]
# Paths are repository-relative so the controller can reproduce the pin from Git blobs.
# Covers CLI admission and the lazy training, runtime, data, score and report imports.
# The outer cipher_lab command dispatcher is a caller, outside this plugin's import closure.
_MODULES = {
    'src/cipher_lab': '__init__ artifacts config execution training_config',
    'src/cipher_lab/ciphers': '__init__ cham prefix64 simeck simon skinny speck64 suffix64',
    'src/cipher_lab/models': '__init__ feature_mlp frontier_mlp mlp',
    'src/cipher_lab/models/dedicated': '__init__ feistel present skinny speck_resnet',
    'src/cipher_lab/models/shared_m': '__init__ components router spec system',
    'src/cipher_lab/representations': '__init__ dedicated input neighborhoods tasks',
    'src/cipher_lab/training': '__init__ early_stopping',
    'plugins/cipher_lab_plugins': '__init__',
    'plugins/cipher_lab_plugins/innovation1': '__init__ batch checkpoint config contracts models '
                                             'source',
    'plugins/cipher_lab_plugins/innovation1/prefix_bridge': '__init__ cli config',
    'plugins/cipher_lab_plugins/innovation1/present_card_fresh': '__init__ layout present_public',
    'plugins/cipher_lab_plugins/direct_block': '__init__ fit model',
    'plugins/cipher_lab_plugins/direct_block/cube_compare': (
        '__init__ checkpoint config data engine lstm lstm64 model resources'),
    'plugins/cipher_lab_plugins/direct_block/present64_frontier': '__init__ model',
    'plugins/cipher_lab_plugins/direct_block/present_kimura': '__init__ config model',
    'plugins/cipher_lab_plugins/direct_block/present_r34_transfer': '__init__ config',
    'plugins/cipher_lab_plugins/direct_block/present_r3_key_control': '__init__ config runtime',
    'plugins/cipher_lab_plugins/direct_block/present_r3_matched': '__init__ config runtime',
    'plugins/cipher_lab_plugins/direct_block/routed_lstm': '__init__ config cross_key_config '
                                                         'geometry model',
    'plugins/cipher_lab_plugins/direct_block/routed64_frontier': (
        '__init__ config geometry model runtime'),
    'plugins/cipher_lab_plugins/direct_block/routed64_completion': (
        '__init__ config geometry identity key_archive model runtime'),
    'plugins/cipher_lab_plugins/direct_block/simeck_r3_predicted_pair': (
        '__init__ cli config data report runtime score training'),
}


def _module_path(name: str, path: Path, *, package: bool,
                 search: Sequence[str] | None) -> None:
    if name in sys.modules:
        loaded = sys.modules[name]
        origin = loaded.__file__
        if origin is None or Path(origin).resolve(strict=True) != path:
            raise ArtifactError('SOURCE_CHANGED')
        if package and [Path(entry).resolve(strict=True) for entry in loaded.__path__] != [
            path.parent
        ]:
            raise ArtifactError('SOURCE_CHANGED')
        spec = loaded.__spec__
    else:
        # Standard resolution order without importing scientific parent packages.
        spec = None
        for finder in tuple(sys.meta_path):
            find = getattr(finder, 'find_spec', None)
            if find is not None:
                spec = find(name, search)
                if spec is not None:
                    break
    if (not isinstance(spec, ModuleSpec) or spec.name != name or spec.loader is None
            or spec.origin is None or Path(spec.origin).resolve(strict=True) != path):
        raise ArtifactError('SOURCE_CHANGED')
    locations = spec.submodule_search_locations
    if package and (locations is None or [Path(entry).resolve(strict=True)
                                          for entry in locations] != [path.parent]):
        raise ArtifactError('SOURCE_CHANGED')


def source_identity() -> dict[str, str]:
    files: dict[str, str] = {}
    try:
        for directory, modules in _MODULES.items():
            folder = _ROOT / directory
            package_name = '.'.join(folder.relative_to(_ROOT).parts[1:])
            for stem in modules.split():
                path = no_reparse(folder / f'{stem}.py')
                package = stem == '__init__'
                name = package_name if package else f'{package_name}.{stem}'
                parent = folder.parent if package else folder
                search = [str(parent)] if '.' in name else None
                _module_path(name, path, package=package, search=search)
                files[path.relative_to(_ROOT).as_posix()] = sha256(path.read_bytes()).hexdigest()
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


def release_source_sha256(identity: Mapping[str, str]) -> str:
    canonical = json.dumps(dict(identity), sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return sha256(canonical.encode('utf-8')).hexdigest()


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from .training import production

    production(meter, store, summary)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    from .report import report_files

    files: object = report_files(saved)
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    if not isinstance(files, dict):
        raise ValueError('report_files must return a file mapping')
    return files


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks, *,
         startup: dict[str, str] | None) -> int:
    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    if startup is None:
        return _emit('FAILED', 'SOURCE_CHANGED', 4)

    def source() -> dict[str, str]:
        current = source_identity()
        if current != startup:
            raise ArtifactError('SOURCE_CHANGED')
        return current

    try:
        meter = Meter(policy, clocks, working_set_bytes)
        store = RunStore.claim(root, run_id, needs_models=True, output_bytes=policy.output_bytes,
                               model_slots=config.SLOTS, source_supplier=source)
    except Stopped as error:
        return _emit('STOPPED', error.reason, 3)
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'CLAIM_FAILED'), 4)
    except Exception:
        return _emit('FAILED', 'CLAIM_FAILED', 4)

    summary: dict[str, object] = {
        'method': config.METHOD, 'run_id': run_id, 'phase': 'ADMISSION', 'retry_count': 0,
        'dev_selections': 0, 'active_key': None, 'active_slot': None, 'active_panel': None,
        'test_admitted': False, 'arms': {}, 'keys': {}, 'kat': {}, 'panel_audit': {},
        'work': {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
                 for unit in config.work_caps()},
    }
    store._failure_counts_supplier = meter.snapshot
    store._failure_evidence_key = 'keys'
    status, reason, code = 'FAILED', 'RUN_FAILED', 4
    try:
        store.write_snapshot({'recipe': recipe, 'policy': policy.to_dict(),
                              'counts': meter.snapshot(), 'summary': summary})
        meter.check()
        source()
        meter.check()
        summary['phase'] = 'RUNTIME'
        _execute(meter, store, summary)
        if read_saved(root, run_id)['status'] != 'SUCCEEDED':
            raise ArtifactError('NOT_FINALIZED')
        status, reason, code = 'SUCCEEDED', 'COMPLETE', 0
    except Stopped as error:
        status, reason, code = 'STOPPED', error.reason, 3
    except ArtifactError as error:
        reason = _artifact_reason(error, 'ARTIFACT_FAILED')
    except KeyboardInterrupt:
        status, reason, code = 'STOPPED', 'INTERRUPTED', 3
    except Exception:
        reason = f'{summary["phase"]}_FAILED'

    if code and not store._sealed:
        try:
            previous = read_saved(root, run_id)
            if previous['status'] != 'RUNNING':
                raise ArtifactError('OWNERSHIP_LOST')
            terminal = {**_mapping(previous['summary']), 'reason': reason}
            for key in ('phase', 'active_key', 'active_slot', 'active_panel', 'work'):
                terminal[key] = summary[key]
            store.finalize({'status': status, 'counts': meter.snapshot(), 'summary': terminal})
        except (OSError, ArtifactError) as error:
            if not store._sealed:
                reason = _artifact_reason(error, 'ARTIFACT_FAILED') if isinstance(
                    error, ArtifactError) else 'WRITE_FAILED'
                store._failed(reason)
            status, code = 'FAILED', 4
        except KeyboardInterrupt:
            return _emit('STOPPED', 'INTERRUPTED', 3, meter)

    global_time_stops = ('DEADLINE', 'WALL_LIMIT')
    expired_stop = status == 'STOPPED' and reason in global_time_stops

    def check_report_budget() -> None:
        try:
            meter.check()
        except Stopped as error:
            # The terminal report only reads bounded saved artifacts and writes budgeted files.
            if not expired_stop or error.reason not in global_time_stops:
                raise

    training_succeeded = code == 0
    try:
        check_report_budget()
        saved = read_saved(root, run_id)
        if (saved['status'] not in ('SUCCEEDED', 'FAILED', 'STOPPED')
                or (expired_stop and saved['status'] != 'STOPPED')):
            raise ArtifactError('NOT_FINALIZED')
        # The saved reader verifies every registered model SHA without decoding it.
        files = _report(saved)
        check_report_budget()
        if read_saved(root, run_id)['run_sha256'] != saved['run_sha256']:
            raise ArtifactError('HASH_MISMATCH')
        check_report_budget()
        store.write_report_files(files)
        check_report_budget()
    except Stopped as error:
        if training_succeeded:
            status, reason, code = 'STOPPED', error.reason, 3
    except KeyboardInterrupt:
        if training_succeeded:
            status, reason, code = 'STOPPED', 'INTERRUPTED', 3
    except Exception:
        if training_succeeded:
            # The saved training terminal is sealed. Fail the CLI publication only.
            status, reason, code = 'FAILED', 'REPORT_FAILED', 4
    return _emit(status, reason, code, meter)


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
        return _main(argv, prog=config.METHOD, recipe=config.recipe(), wall=config.WALL_SECONDS,
                     cpu=config.CPU_SECONDS, rss=config.RSS_BYTES, output=config.OUTPUT_BYTES,
                     caps=config.CAPS, clocks_factory=Clocks,
                     runner=partial(_run, startup=startup))
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
