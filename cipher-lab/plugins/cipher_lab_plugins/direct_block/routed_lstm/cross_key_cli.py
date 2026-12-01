"""Owner and plugin entry for one frozen cross-key evaluation."""
from __future__ import annotations

import os
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

from cipher_lab.artifacts import ArtifactError, RunStore, _source, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

from ...innovation1.prefix_bridge.cli import _artifact_reason, _emit, _main
from ...innovation1.source import no_reparse
from . import cross_key_config as config
from .cli import _device as _device
from .cli import source_identity as routed_identity


def source_identity() -> dict[str, str]:
    result = routed_identity()
    folder = Path(__file__).absolute().parent
    prefix = 'cipher_lab_plugins/direct_block/routed_lstm'
    try:
        for kind in ('cli', 'eval', 'config', 'data', 'score', 'report'):
            name = f'cross_key_{kind}.py'
            result[f'{prefix}/{name}'] = sha256(no_reparse(folder / name).read_bytes()).hexdigest()
        _source(result)
    except (OSError, ValueError):
        raise ArtifactError('SOURCE_UNAVAILABLE') from None
    return dict(sorted(result.items()))


def _execute(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
    from ..cube_compare.engine import configure_runtime
    from ..present64_frontier.data import _sample, gate
    from . import cross_key_eval
    from .cross_key_score import measure, summarize

    def open_labels(points: cross_key_eval.Words,
                    ledger: Meter) -> Callable[[int], cross_key_eval.Labels]:
        from cipher_lab.ciphers.present_prefix import encrypt_prefixes

        from .cross_key_data import labels, read_batch

        path = Path(os.environ['PRESENT_R3_KEY_BATCH'])
        raw = read_batch(path, config.EXPECTED_KEY_BATCH_SHA256, config.KEY_COUNT)

        def label(ordinal: int) -> cross_key_eval.Labels:
            return labels(raw, ordinal=ordinal, points=points, meter=ledger,
                          encrypt=encrypt_prefixes)

        return label

    summary['runtime'] = configure_runtime()
    cross_key_eval.run(meter, store, summary, gate=gate, sample=_sample, open_labels=open_labels,
                       measure=measure, summarize=summarize)


def _report(saved: dict[str, object]) -> dict[str, bytes]:
    from .cross_key_report import report_files

    return report_files(saved)


def _run(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
         clocks: Clocks) -> int:
    if run_id != config.RUN_ID:
        return _emit('FAILED', 'INVALID_RUN_ID', 2)
    from ..cube_compare.resources import working_set_bytes

    try:
        meter = Meter(policy, clocks, working_set_bytes)
        store = RunStore.claim(root, run_id, output_bytes=policy.output_bytes, needs_models=False,
                               source_supplier=source_identity)
    except Stopped as error:
        return _emit('STOPPED', error.reason, 3)
    except ArtifactError as error:
        return _emit('FAILED', _artifact_reason(error, 'CLAIM_FAILED'), 4)
    except Exception:
        return _emit('FAILED', 'CLAIM_FAILED', 4)

    summary: dict[str, object] = {'method': config.METHOD, 'phase': 'ADMISSION', 'retry_count': 0,
                                 'key_batch_id': config.KEY_BATCH_ID}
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
            store.finalize({'status': status, 'counts': meter.snapshot(),
                            'summary': {**summary, 'reason': reason}})
        except (ArtifactError, OSError):
            # RunStore may already have sealed a storage failure.
            pass

    try:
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
    return _main(argv, prog='direct-block-routed-lstm-cross-key', recipe=config.recipe(),
                 wall=config.WALL_SECONDS, cpu=config.CPU_SECONDS, rss=config.RSS_BYTES,
                 output=config.OUTPUT_BYTES, caps=config.CAPS, clocks_factory=Clocks, runner=_run)
