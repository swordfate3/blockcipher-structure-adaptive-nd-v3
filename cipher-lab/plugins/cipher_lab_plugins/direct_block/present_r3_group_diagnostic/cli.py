"""Strict stdlib check and single-owner admission for the group diagnostic."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _mapping, _source, read_saved
from cipher_lab.config import Policy, _load
from cipher_lab.execution import Clocks, Meter, Stopped

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _Parser
from ...innovation1.source import no_reparse
from ..present_r3_key_control.cli import _device
from ..present_r3_key_control.cli import source_identity as parent_identity
from . import config


def source_identity() -> dict[str, str]:
    source = parent_identity()
    folder = Path(__file__).absolute().parent
    prefix = 'cipher_lab_plugins/direct_block/present_r3_group_diagnostic'
    try:
        for module in ('__init__', 'cli', 'config', 'training', 'observe', 'report'):
            name = f'{module}.py'
            source[f'{prefix}/{name}'] = sha256(no_reparse(folder / name).read_bytes()).hexdigest()
        _source(source)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(source.items()))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object],
             trial: config.Trial) -> None:
    from .training import production

    production(meter, store, summary, trial)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .report import report_files

    return report_files(saved)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy, clocks: Clocks) -> int:
    from ..cube_compare.resources import working_set_bytes

    trial = config.TRIALS[run_id]
    try:
        meter = Meter(policy, clocks, working_set_bytes)
        store = RunStore.claim(root, run_id, output_bytes=policy.output_bytes, needs_models=True,
                               model_slots=(trial.slot,), source_supplier=source_identity)
    except Stopped as error:
        return _emit('STOPPED', error.reason, 3)
    except KeyboardInterrupt:
        return _emit('STOPPED', 'INTERRUPTED', 3)
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'CLAIM_FAILED'), 4)
    except Exception:
        return _emit('FAILED', 'CLAIM_FAILED', 4)

    summary: dict[str, object] = {'method': config.METHOD, 'phase': 'ADMISSION', 'arms': {},
                                  'parent_run_id': config.PARENT_RUN_ID, 'retry_count': 0}
    store._failure_evidence_key = 'arms'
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
        _execute(meter, store, summary, trial)
        committed = read_saved(root, run_id)
        if committed['status'] != 'SUCCEEDED':
            raise ArtifactError('NOT_FINALIZED')
        saved = committed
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
                # Preserve only the curves that reached the same durable snapshot.
                terminal = {**summary, 'arms': _mapping(previous['summary']).get('arms', {}),
                            'reason': reason}
                terminal.pop('test', None)
                store.finalize({'status': status, 'counts': meter.snapshot(), 'summary': terminal})
            else:
                saved = previous
        except (ArtifactError, OSError, KeyboardInterrupt):
            pass

    try:
        if not code:
            meter.check()
        if saved is None:
            saved = read_saved(root, run_id)
        if saved['status'] not in ('SUCCEEDED', 'FAILED', 'STOPPED'):
            raise ArtifactError('NOT_FINALIZED')
        files = _report(saved)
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
    parser = _Parser(prog='direct-block-present80-r3-group-diagnostic', allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', allow_abbrev=False)
    run = commands.add_parser('run', allow_abbrev=False)
    for command in (check, run):
        command.add_argument('--config', type=Path, required=True)
    run.add_argument('--root', type=Path, required=True)
    run.add_argument('--run-id', required=True)
    run.add_argument('--deadline-utc', required=True)
    try:
        args = parser.parse_args(argv)
        loaded = _load(args.config)
        run_id = loaded.get('run_id') if isinstance(loaded, dict) else None
        if type(run_id) is not str or run_id not in config.TRIALS:
            raise ValueError('INVALID_CONFIG')
        recipe = config.recipe(config.TRIALS[run_id])
        if json.dumps(loaded, sort_keys=True) != json.dumps(recipe, sort_keys=True):
            raise ValueError('INVALID_CONFIG')
        if args.command == 'check':
            print(json.dumps({'status': 'VALID', 'recipe': recipe}, sort_keys=True))
            return 0
        if args.run_id != run_id:
            return _emit('FAILED', 'INVALID_RUN_ID', 2)
        clocks = Clocks()
        policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, args.deadline_utc,
                        rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES,
                        **config.CAPS)
        if datetime.fromisoformat(policy.deadline_utc) > (
            clocks.utc() + timedelta(seconds=config.WALL_SECONDS)
        ):
            raise ValueError('INVALID_DEADLINE')
    except (OSError, ValueError, RecursionError):
        return _emit('FAILED', 'INVALID_ARGUMENTS_OR_CONFIG', 2)
    return _run(args.root, run_id, recipe, policy, clocks)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
