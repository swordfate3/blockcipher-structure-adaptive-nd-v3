"""Stdlib CLI admission, RunStore ownership and reporting from the saved terminal."""
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _mapping, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ...innovation1.source import no_reparse
from ..cube_compare.resources import working_set_bytes
from ..present_r3_gate_replay.cli import source_identity as replay_identity
from ..present_r3_key_control.cli import _device
from . import config


def source_identity() -> dict[str, str]:
    result = replay_identity()
    folder = Path(__file__).absolute().parent
    prefix = 'cipher_lab_plugins/direct_block/present_r3_residual_stability'
    try:
        for module in ('__init__', 'cli', 'config', 'runtime', 'training', 'observe', 'score',
                       'report'):
            name = f'{module}.py'
            result[f'{prefix}/{name}'] = sha256(no_reparse(folder / name).read_bytes()).hexdigest()
        _source(result)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from .training import production

    production(meter, store, summary)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    try:
        meter = Meter(policy, clocks, working_set_bytes)
        store = RunStore.claim(root, run_id, output_bytes=policy.output_bytes, needs_models=True,
                               model_slots=config.SLOTS, source_supplier=source_identity)
    except Stopped as error:
        return _emit('STOPPED', error.reason, 3)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'CLAIM_FAILED'), 4)
    except Exception:
        return _emit('FAILED', 'CLAIM_FAILED', 4)

    summary: dict[str, object] = {'method': config.METHOD, 'phase': 'ADMISSION', 'arms': {},
                                  'retry_count': 0, 'test_admitted': False,
                                  'recovery': {'phase': 'ADMISSION', 'test_admitted': False,
                                               'arms': {}}}
    store._failure_evidence_key = 'recovery'
    store._failure_counts_supplier = meter.snapshot
    status, reason, code = 'FAILED', 'RUN_FAILED', 4
    saved = None
    try:
        store.write_snapshot({'recipe': recipe, 'policy': policy.to_dict(),
                              'counts': meter.snapshot(), 'summary': summary})
        meter.check()
        if store.current_source_identity() != store.source_snapshot():
            raise ArtifactError('SOURCE_CHANGED')
        summary['phase'] = 'DEVICE'
        summary['device'] = _device()
        meter.check()
        summary['phase'] = 'RUNTIME'
        _execute(meter, store, summary)
        saved = read_saved(root, run_id)
        if saved['status'] != 'SUCCEEDED':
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
            previous = read_saved(root, run_id)
            if previous['status'] == 'RUNNING':
                committed = _mapping(previous['summary'])
                arms = _mapping(committed.get('arms', {}))
                counts = meter.snapshot()
                terminal = {**summary, 'arms': arms, 'reason': reason,
                            'recovery': committed.get('recovery', {}),
                            'work': config.work_summary(counts, arms)}
                terminal.pop('test', None)
                store.finalize({'status': status, 'counts': counts, 'summary': terminal})
                saved = None
            else:
                saved = previous
        except (OSError, ArtifactError, KeyboardInterrupt):
            pass

    try:
        from .report import report_files

        if not code:
            meter.check()
        if saved is None:
            saved = read_saved(root, run_id)
        if saved['status'] not in ('SUCCEEDED', 'FAILED', 'STOPPED'):
            raise ArtifactError('NOT_FINALIZED')
        files = report_files(saved)
        if not code:
            meter.check()
        store.write_report_files(files)
        if not code:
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


def main(argv: list[str]) -> int:
    return _main(argv, prog='direct-block-present80-r3-residual-stability', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
