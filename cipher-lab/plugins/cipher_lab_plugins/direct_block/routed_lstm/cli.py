"""Bind the frozen plugin to one retained owner and its saved-only report hook."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from cipher_lab import artifacts
from cipher_lab.artifacts import ArtifactError, RunStore, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ...innovation1.source import no_reparse
from ..present_kimura.cli import _device as _device
from ..present_kimura.cli import source_identity as kimura_identity
from . import config


def source_identity() -> dict[str, str]:
    """Extend the pinned PRESENT closure with the new runtime and SIMON gate."""
    result = kimura_identity()
    plugins = Path(__file__).absolute().parents[2]
    core = Path(artifacts.__file__).absolute().parent
    inventory = {
        core: ('ciphers/simon32.py',),
        plugins: ('direct_block/present_r3_matched/__init__.py',
                  'direct_block/present_r3_matched/config.py',
                  'direct_block/present_r3_matched/runtime.py',
                  'direct_block/split8/__init__.py', 'direct_block/split8/config.py',
                  'direct_block/split8/kat.py', 'direct_block/split8/data.py',
                  *(f'direct_block/routed_lstm/{name}.py' for name in
                    ('__init__', 'cli', 'config', 'data', 'geometry', 'model', 'report', 'score',
                     'training'))),
    }
    try:
        for root, paths in inventory.items():
            for rel in paths:
                path = no_reparse(root / rel)
                result[f'{root.name}/{rel}'] = sha256(path.read_bytes()).hexdigest()
        _source(result)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from . import training

    training.production(meter, store, summary)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .report import report_files

    files = report_files(saved)
    # The saved HTML embeds both SVGs. Its controller can extract the figures
    # for the relative references in report.md after retrieving the report.
    return {name: files[name] for name in ('report.md', 'index.html', 'source.json')}


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
         clocks: Clocks) -> int:
    from ..cube_compare.resources import working_set_bytes

    try:
        meter = Meter(policy, clocks, working_set_bytes)
        store = RunStore.claim(root, run_id, output_bytes=policy.output_bytes, needs_models=True,
                               model_slots=config.SLOTS, source_supplier=source_identity)
    except Stopped as error:
        return _emit('STOPPED', error.reason, 3)
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'CLAIM_FAILED'), 4)
    except Exception:
        return _emit('FAILED', 'CLAIM_FAILED', 4)

    summary: dict[str, object] = {'method': config.METHOD, 'phase': 'ADMISSION', 'retry_count': 0,
                                 'active_slot': None, 'active_cipher': None, 'cells': {}}
    store._failure_evidence_key = 'cells'
    store._failure_counts_supplier = meter.snapshot
    status, reason, code = 'FAILED', 'RUN_FAILED', 4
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
            # A completed cell may already be on disk when an interrupt arrives.
            # Keep only the durable cells when writing a failure terminal.
            saved = read_saved(root, run_id)
            previous = artifacts._mapping(saved['summary'])
            store.finalize({'status': status, 'counts': meter.snapshot(), 'summary': {
                **summary, 'cells': previous.get('cells', {}), 'reason': reason,
            }})
        except (ArtifactError, OSError):
            # A core storage failure may already have sealed the writer.
            pass

    try:
        # Failed/stopped runs get best-effort terminal reporting. The retained
        # owner still verifies the frozen record and charges all output bytes.
        if not code:
            meter.check()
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
    return _main(argv, prog='direct-block-routed-lstm', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
