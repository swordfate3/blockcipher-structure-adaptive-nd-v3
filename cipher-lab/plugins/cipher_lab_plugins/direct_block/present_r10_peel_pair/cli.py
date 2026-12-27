"""Admit the independently pinned Stage P2 recipe and publish its saved terminal report."""
from __future__ import annotations

import os
import re
from functools import partial
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _mapping, _path, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ..aes128_prediction_frontier.cli import _module_path
from ..aes128_prediction_frontier.cli import release_source_sha256 as release_source_sha256
from ..aes128_prediction_frontier.cli import source_identity as _source_identity
from ..cube_compare.resources import working_set_bytes
from ..present_r10_inv_pred import cli as inverse
from . import config

_STEMS = ('__init__', 'cli', 'config', 'data', 'report', 'runtime', 'score', 'training')
_OWN_REQUIRED = tuple(
    f'cipher_lab_plugins/direct_block/present_r10_peel_pair/{stem}.py' for stem in _STEMS
)
_EXTRA_REQUIRED = (
    'cipher_lab/ciphers/present.py',
    'cipher_lab/ciphers/present_prefix.py',
    'cipher_lab_plugins/innovation1/prefix_bridge/__init__.py',
    'cipher_lab_plugins/innovation1/prefix_bridge/cli.py',
    'cipher_lab_plugins/innovation1/prefix_bridge/config.py',
    'cipher_lab_plugins/innovation1/source.py',
    'cipher_lab_plugins/innovation1/present_card_fresh/__init__.py',
    'cipher_lab_plugins/innovation1/present_card_fresh/source.py',
    'cipher_lab_plugins/direct_block/__init__.py',
    'cipher_lab_plugins/direct_block/fit.py',
    'cipher_lab_plugins/direct_block/model.py',
    'cipher_lab_plugins/direct_block/direct_boundary/__init__.py',
    'cipher_lab_plugins/direct_block/direct_boundary/cli.py',
    'cipher_lab_plugins/direct_block/direct_boundary/config.py',
    'cipher_lab_plugins/direct_block/direct_boundary/data.py',
    'cipher_lab_plugins/direct_block/direct_boundary/report.py',
    'cipher_lab_plugins/direct_block/direct_boundary/runtime.py',
    'cipher_lab_plugins/direct_block/direct_boundary/score.py',
    'cipher_lab_plugins/direct_block/direct_boundary/training.py',
    'cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/__init__.py',
    'cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/cli.py',
    'cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/config.py',
    'cipher_lab_plugins/direct_block/simeck_r3_filtered_arm/runtime.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/__init__.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/cli.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/config.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/data.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/report.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/runtime.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/score.py',
    'cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/training.py',
)
_MANUAL_MODULES = tuple(inverse._EXTRA_MODULES)
_REQUIRED = tuple(dict.fromkeys((
    *_OWN_REQUIRED,
    *inverse._REQUIRED,
    *_MANUAL_MODULES,
    *_EXTRA_REQUIRED,
)))


def source_identity() -> dict[str, str]:
    """Stdlib source closure of this package, its predictor owner and dependencies."""
    base = tuple(relative for relative in _REQUIRED
                 if relative not in _MANUAL_MODULES
                 and not relative.startswith('cipher_lab_plugins/innovation1/'))
    files = _source_identity(required_modules=base)
    plugins_root = Path(__file__).absolute().parents[2]
    try:
        for relative in _MANUAL_MODULES:
            path = _path(
                plugins_root / relative.removeprefix('cipher_lab_plugins/')
            ).resolve(strict=True)
            name = relative.removesuffix('.py').replace('/', '.')
            _module_path(name, path, package=False, search=[str(path.parent)])
            files[relative] = sha256(path.read_bytes()).hexdigest()
        for relative in _REQUIRED:
            if relative not in files:
                raise ArtifactError('SOURCE_UNAVAILABLE')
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


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from .training import production

    production(meter, store, summary)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
    from .report import report_files

    files = report_files(saved)
    if source_identity() != saved['source']:
        raise ArtifactError('SOURCE_CHANGED')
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
            if not expired_stop or error.reason not in global_time_stops:
                raise

    training_succeeded = code == 0
    try:
        check_report_budget()
        saved = read_saved(root, run_id)
        if (saved['status'] not in ('SUCCEEDED', 'FAILED', 'STOPPED')
                or (expired_stop and saved['status'] != 'STOPPED')):
            raise ArtifactError('NOT_FINALIZED')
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
    except ArtifactError as error:
        if training_succeeded:
            status, reason, code = 'FAILED', _artifact_reason(error, 'REPORT_FAILED'), 4
    except KeyboardInterrupt:
        if training_succeeded:
            status, reason, code = 'STOPPED', 'INTERRUPTED', 3
    except Exception:
        if training_succeeded:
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
        return _main(argv, prog='direct-block-present-r10-peel-pair', recipe=config.recipe(),
                     wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                     output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks,
                     runner=partial(_run, startup=startup))
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
