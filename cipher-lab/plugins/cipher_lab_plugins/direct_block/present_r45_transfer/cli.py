"""Stdlib CLI admission and saved-only reporting through the retained RunStore."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _mapping, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ...innovation1.source import no_reparse
from ..cube_compare.resources import working_set_bytes
from ..present_r3_key_control.cli import _device
from ..present_r3_key_control.cli import source_identity as key_control_identity
from . import config


def source_identity() -> dict[str, str]:
    result = key_control_identity()
    folder = Path(__file__).absolute().parent
    root = folder.parents[1]
    modules = ('__init__', 'cli', 'config', 'data', 'model', 'runtime', 'training', 'score',
               'report')
    paths = [folder / f'{module}.py' for module in modules]
    paths.extend(folder.parent / 'present_r3_residual_stability' / name
                 for name in ('__init__.py', 'config.py'))
    return _pin_files(result, root, paths)


def _pin_files(result: dict[str, str], root: Path, paths: Iterable[Path]) -> dict[str, str]:
    try:
        for path in paths:
            key = f'{root.name}/{path.relative_to(root).as_posix()}'
            result[key] = sha256(no_reparse(path).read_bytes()).hexdigest()
        _source(result)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from .training import production

    production(meter, store, summary)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .report import report_files

    return report_files(saved)


def _run_owned(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks,
               *, expected_run_id: str, method: str, slots: tuple[str, ...],
               source: Callable[[], dict[str, str]], rss: Callable[[], int],
               device: Callable[[], dict[str, object]],
               execute: Callable[[Meter, RunStore, dict[str, object]], None],
               report: Callable[[dict[str, object]], dict[str, bytes]],
               work_summary: Callable[[Mapping[str, object], Mapping[str, object]],
                                      dict[str, object]],
               enforce_failure_report_deadline: bool = False,
               recover_unreadable_run: bool = False,
               initialize_summary: Callable[[RunStore, dict[str, object]], None] | None = None,
               ) -> int:
    if run_id != expected_run_id:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    try:
        meter = Meter(policy, clocks, rss)
        store = RunStore.claim(root, run_id, output_bytes=policy.output_bytes, needs_models=True,
                               model_slots=slots, source_supplier=source)
    except Stopped as error:
        return _emit('STOPPED', error.reason, 3)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'CLAIM_FAILED'), 4)
    except Exception:
        return _emit('FAILED', 'CLAIM_FAILED', 4)

    summary: dict[str, object] = {'method': method, 'phase': 'ADMISSION', 'retry_count': 0,
                                  'test_admitted': False, 'dev_selections': 0, 'arms': {}}
    store._failure_evidence_key = 'arms'
    store._failure_counts_supplier = meter.snapshot
    status, reason, code = 'FAILED', 'RUN_FAILED', 4
    try:
        if initialize_summary is not None:
            initialize_summary(store, summary)
        store.write_snapshot({'recipe': recipe, 'policy': policy.to_dict(),
                              'counts': meter.snapshot(), 'summary': summary})
        meter.check()
        if store.current_source_identity() != store.source_snapshot():
            raise ArtifactError('SOURCE_CHANGED')
        summary['phase'] = 'DEVICE'
        summary['device'] = device()
        meter.check()
        summary['phase'] = 'RUNTIME'
        execute(meter, store, summary)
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

    if code:
        try:
            try:
                previous = read_saved(root, run_id)
            except ArtifactError as error:
                if recover_unreadable_run and not store._sealed:
                    # The reader verifies artifacts before returning the record.
                    # Seal from the owner's last committed snapshot and skip reporting.
                    reason = _artifact_reason(error, 'ARTIFACT_FAILED')
                    store._failed(reason)
                    return _emit('FAILED', reason, 4, meter)
                raise
            if previous['status'] == 'RUNNING':
                committed = _mapping(previous['summary'])
                arms = _mapping(committed.get('arms', {}))
                counts = meter.snapshot()
                terminal = {**committed, 'phase': summary['phase'], 'reason': reason,
                            'active_slot': summary.get('active_slot'),
                            'active_panel': summary.get('active_panel'),
                            'work': work_summary(counts, arms)}
                store.finalize({'status': status, 'counts': counts, 'summary': terminal})
        except (OSError, ArtifactError, KeyboardInterrupt):
            pass

    # The terminal record is already sealed. Optional report checks cannot
    # replace an existing FAILED or STOPPED outcome.
    check_report = not code or enforce_failure_report_deadline
    try:
        if check_report:
            meter.check()
        saved = read_saved(root, run_id)
        if saved['status'] not in ('SUCCEEDED', 'FAILED', 'STOPPED'):
            raise ArtifactError('NOT_FINALIZED')
        if code and enforce_failure_report_deadline:
            meter.check()
        files = report(saved)
        if check_report:
            meter.check()
        store.write_report_files(files)
        if check_report:
            meter.check()
    except Stopped as error:
        if not code:
            return _emit('STOPPED', error.reason, 3, meter)
    except KeyboardInterrupt:
        if not code:
            return _emit('STOPPED', 'INTERRUPTED', 3, meter)
    except Exception:
        if not code:
            return _emit('FAILED', 'REPORT_FAILED', 4, meter)
    return _emit(status, reason, code, meter)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    return _run_owned(root, run_id, recipe, policy, clocks, expected_run_id=config.RUN_ID,
                      method=config.METHOD, slots=config.SLOTS, source=source_identity,
                      rss=working_set_bytes, device=_device, execute=_execute, report=_report,
                      work_summary=config.work_summary)


def main(argv: list[str]) -> int:
    return _main(argv, prog='direct-block-present80-r45-transfer', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
