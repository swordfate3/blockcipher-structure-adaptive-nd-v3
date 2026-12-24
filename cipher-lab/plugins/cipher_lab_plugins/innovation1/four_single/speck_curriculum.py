"""Fixed three-stage controller: one live M/Adam, shared stage traversal, one TEST."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from typing import Any, cast

from cipher_lab.artifacts import ArtifactError, RunStore, _encode
from cipher_lab.execution import Stopped

from ..config import canonical
from ..contracts import MAX_CHECKPOINT
from ..layout_probe.reuse import PoolSourceError
from ..resources import Resources, ResourceStop
from ..single_train.config import BACKEND
from ..single_train.data import PairBatch
from ..single_train.weights import bound_identity
from .config import PROGRESS_CHUNKS, SLOT
from .speck_config import expected_tables
from .speck_curriculum_config import (
    PROGRESS_LIMIT,
    SLOTS,
    SpeckCurriculumRecipe,
    SpeckStage,
    estimate,
    official,
    stage_recipe,
)
from .speck_curriculum_data import CurriculumPools, encode_panel
from .speck_runtime import SpeckRuntime
from .training import StageHooks, score, train_stage


def _validate_progress(progress: dict[str, Any]) -> None:
    try:
        if (len(canonical(progress).encode('ascii')) > PROGRESS_LIMIT
                or len(_encode({'progress': progress})) >= 128 * 1024):
            raise ValueError
    except (ValueError, TypeError, OverflowError):
        raise ValueError('CURRICULUM_PROGRESS_BOUND') from None


def _validate_summary(summary: dict[str, Any]) -> None:
    _validate_progress(summary['progress'])
    try:
        _encode(summary)
    except ArtifactError:
        # This is invalid proposed JSON, not an I/O fault that sealed the owner.
        raise ValueError('CURRICULUM_PROGRESS_BOUND') from None


def assemble(recipe: SpeckCurriculumRecipe, res: Resources, pools: CurriculumPools,
             counts: dict[str, Any]) -> SpeckRuntime:
    # preflight() has already verified and released every historical numeric array.
    from secrets import token_bytes

    from cipher_lab.ciphers import speck64

    pools.attach_science(speck64.encrypt_many, token_bytes)
    counts.update(models=None, initializations=None, adam=None)
    runtime = SpeckRuntime(recipe, res.check)
    counts.update(runtime.construction_counts)
    return runtime


def _run(recipe: SpeckCurriculumRecipe, store: RunStore, res: Resources,
         summary: dict[str, Any]) -> None:
    tr, totals = recipe.training, estimate(recipe)
    source = store.source_snapshot()
    progress = summary['progress']
    pending, refs = summary['pending'], summary['batch_refs']

    def check_source() -> None:
        res.check()
        try:
            current = store.current_source_identity()
        except ArtifactError:
            raise ResourceStop('SOURCE_CHANGED') from None
        if current != source:
            raise ResourceStop('SOURCE_CHANGED')
        res.check()

    def snapshot() -> None:
        progress['location'] = summary['location']
        progress['pending_count'] = len(pending)
        progress['last_batch'] = dict(pending[-1]) if pending else None
        _validate_summary(summary)
        store.write_snapshot(dict(summary=summary, counts=res.snapshot()))
        res.check()

    def audit(**expected: int) -> None:
        counts = res.snapshot()
        if any(counts[f'{kind}_{unit}'] != n for unit, n in expected.items()
               for kind in ('attempted', 'completed')):
            raise ValueError('COUNT_MISMATCH')

    def flush() -> None:
        if pending:
            check_source()
            snapshot()
            refs.append(store.write_payload(f'batches-{len(refs):04d}', pending))
            pending.clear()
            snapshot()

    def at_row(start: int) -> None:
        summary['location']['start_row'] = start

    def chunks(count: int) -> None:
        summary['location']['chunks_completed'] = count
        if count % PROGRESS_CHUNKS == 0:
            snapshot()

    def observe() -> dict[str, Any]:
        routes, tables = runtime.routes(), runtime.read_tables()
        if routes != {'SPECK': {'word': .5, 'nibble': .5}} or tables != expected_tables():
            raise ValueError('SPECK_ROUTE_IDENTITY')
        return dict(routes=routes, read_tables=tables)

    def save_panel(stage: SpeckStage, panel: PairBatch, **kwargs: Any) -> dict[str, Any]:
        summary['location'] = dict(phase='panel-save', stage=stage.key, split=panel.split)
        check_source()
        snapshot()
        raw = encode_panel(panel, recipe, stage, source, **kwargs)
        res.check()
        ref = store.write_dataset(f'{panel.split}-{stage.key}-SPECK', raw)
        return dict(origin='fresh', ref=ref, sha256=sha256(raw).hexdigest(), bytes=len(raw),
                    digest=panel.digest, groups=panel.groups, namespace=panel.namespace)

    check_source()
    pools = CurriculumPools(recipe, res)
    summary['location'] = dict(phase='r7-source-preflight')
    snapshot()
    progress['source_preflight'] = pools.preflight(lambda _: res.check())
    audit(real_blocks=0, optimizer_updates=0, forward_rows=0, null_words=0)
    snapshot()
    runtime = assemble(recipe, res, pools, progress['construction_counts'])
    summary['models'] = runtime.metadata()
    snapshot()
    upstream: str | None = None
    for index, stage in enumerate(recipe.stages):
        state = progress['stages'][stage.key]
        base = index * totals['cycles']
        view = stage_recipe(recipe, stage)
        check_source()
        runtime.select_task(stage.task)
        summary['location'] = dict(phase='stage-pool-setup', stage=stage.key,
                                   rounds=stage.task.rounds)
        state['status'] = 'PREPARING'
        snapshot()
        train, dev_panel, evidence = pools.enter(stage, chunks, lambda _: res.check())
        if train is not None:
            state['pools']['train'] = save_panel(stage, train)
            del train
            state['pools']['dev'] = save_panel(stage, dev_panel)
        else:
            state['pools'].update(evidence)
        expected_blocks = 2 * min(index + 1, 2) * (
            totals['fixed_train_rows_each'] + tr.dev_groups)
        audit(real_blocks=expected_blocks, optimizer_updates=base,
              forward_rows=index * (totals['cycles'] * tr.batch_groups + tr.epochs * tr.dev_groups),
              null_words=0)
        if set(state['pools']) != {'train', 'dev'}:
            raise ValueError('POOL_BINDING')
        state['status'] = 'READY'
        check_source()
        snapshot()
        pools.activate()
        observe()
        local_summary = dict(pending=pending, updates={'SPECK': state['updates']},
                             curves=[])  # proposed points stay private until the count audit passes
        best = state['best']

        def location(loc: dict[str, Any]) -> dict[str, Any]:
            loc = dict(loc, stage=stage.key, rounds=stage.task.rounds)
            if 'cycle' in loc:
                loc['global_cycle'] = base + loc['cycle']
            summary['location'] = loc
            return loc

        def identity(epoch: int, value: float) -> dict[str, Any]:
            return dict(bound_identity(recipe, source, BACKEND, stage.checkpoint_slot,
                epoch, value, slots=SLOTS, fixed=recipe, schema=2, method=recipe.method,
                run_id=recipe.run_id), family='speck64-curriculum-M', task=asdict(stage.task),
                stage=asdict(stage), pools=state['pools'], upstream_sha256=upstream,
                geometry=summary['models'][SLOT]['geometry'])

        def after_epoch(epoch: int, value: float, observation: dict[str, Any],
                        consumed: int) -> str | None:
            audit(real_blocks=expected_blocks, null_words=0, optimizer_updates=base + consumed,
                forward_rows=(base + consumed) * tr.batch_groups
                + (index * tr.epochs + epoch) * tr.dev_groups)
            point = dict(local_summary['curves'][-1], local_updates=consumed,
                         global_updates=base + consumed)
            state['curves'].append(point)
            state['completed_dev_epochs'] = epoch
            snapshot()
            if not best or value < best['dev_bce']:
                location(dict(phase='best-save', epoch=epoch))
                check_source()
                raw = runtime.checkpoint(SLOT, identity(epoch, value))
                res.check()
                replacing = bool(best)
                candidate = dict(slot=stage.checkpoint_slot,
                    ref=f'model/{stage.checkpoint_slot}.pt', sha256=sha256(raw).hexdigest(),
                    bytes=len(raw), epoch=epoch, local_updates=consumed,
                    global_updates=base + consumed, dev_bce=value)
                # Core commits the file before owner metadata and promises no
                # cross-file transaction. A retained old best would then lie.
                best.clear()
                snapshot()  # durable unconfirmed prefix BEFORE any file replacement
                ref = store.write_model(stage.checkpoint_slot, raw, replace=replacing)
                registered = cast(dict[str, Any], store._record['artifacts']).get(ref)
                if (ref != candidate['ref'] or registered != dict(kind='model',
                        sha256=candidate['sha256'], bytes=candidate['bytes'])):
                    raise ValueError('BEST_REGISTRATION')
                best.update(candidate)
                snapshot()
            return None

        state['status'] = 'TRAINING'
        progress['construction_counts']['stage_fits'] += 1
        completed = train_stage(view, pools, runtime, res, local_summary, {'SPECK': dev_panel},
            StageHooks(check_source, snapshot, flush, location, at_row, observe, after_epoch))
        if (completed != tr.epochs or state['completed_dev_epochs'] != tr.epochs
                or state['updates'] != dict(attempted=totals['cycles'], completed=totals['cycles'])
                or best.get('ref') != f'model/{stage.checkpoint_slot}.pt'):
            raise ValueError('STAGE_INCOMPLETE')
        state['stage_end'] = dict(local_updates=totals['cycles'],
                                 global_updates=base + totals['cycles'])
        state['status'] = 'RELOADING'
        location(dict(phase='persisted-best-live-reload'))
        check_source()
        snapshot()
        del dev_panel
        pools.release_stage(stage)
        raw = store.read_model(best['ref'], best['sha256'], MAX_CHECKPOINT)
        res.check()
        if len(raw) != best['bytes']:
            raise ValueError('BEST_BYTES')
        proof = runtime.reload_live(SLOT, raw, identity(best['epoch'], best['dev_bce']))
        del raw
        check_source()
        observation = observe()
        reload = dict(best, source_stage=stage.key, source_rounds=stage.task.rounds,
            stage_end=state['stage_end'], entering_global_updates=base + totals['cycles'],
            **observation, **proof)
        state['persisted_reload'] = reload
        state['status'] = 'COMPLETE'
        if index < 2:
            progress['transitions'].append(dict(reload, target_stage=recipe.stages[index + 1].key,
                                               target_rounds=recipe.stages[index + 1].task.rounds))
        else:
            progress['final_reload'] = reload
        upstream = best['sha256']
        snapshot()

    summary['location'] = dict(phase='test-generate', stage='r7', rounds=7, chunks_completed=0)
    check_source()
    snapshot()
    panel = pools.test(recipe.stages[2].task, chunks)
    audit(real_blocks=totals['real_blocks'])
    summary['location'] = dict(phase='test-score', stage='r7', rounds=7)
    scores, logits = score(recipe.stages[2].task, panel, runtime, tr.eval_batch_groups, res, at_row)
    entry = save_panel(recipe.stages[2], panel, logits=logits, best=progress['final_reload'])
    summary['test']['r7'] = dict(scores=scores, panel=entry)
    check_source()
    audit(real_blocks=totals['real_blocks'], null_words=0,
          optimizer_updates=totals['optimizer_updates'], forward_rows=totals['forward_rows'])
    snapshot()


def execute(recipe: SpeckCurriculumRecipe, store: RunStore, res: Resources, *,
            launch: dict[str, str]) -> None:
    official(recipe, store._run_id)
    summary: dict[str, Any] = dict(curriculum_schema=1, method=recipe.method,
        backend_identity=BACKEND, synthetic=False, scientific_validation=False, launch=launch,
        location=dict(phase='curriculum-entry'), models={}, pending=[], batch_refs=[], test={},
        test_protocol=dict(stage='r7', source='fresh', sampling_domain='test',
                           prior_test_reuse=False),
        progress=dict(construction_counts=dict(models=0, initializations=0, adam=0, stage_fits=0),
            source_preflight=None, stages={s.key: dict(stage_index=i + 1, rounds=s.task.rounds,
                status='NOT_STARTED', pools={}, updates=dict(attempted=0, completed=0),
                completed_dev_epochs=0, curves=[], best={}, stage_end=None, persisted_reload=None)
                for i, s in enumerate(recipe.stages)}, transitions=[], final_reload=None))
    status = 'FAILED'
    store._failure_evidence_key = 'progress'
    try:
        store.write_snapshot(dict(summary=summary, counts=res.snapshot()))
        if estimate(recipe)['artifact_peak_bound_bytes'] > recipe.resources.artifact_bytes:
            raise ValueError('ARTIFACT_BOUND')
        _run(recipe, store, res, summary)
        res.check()
        status, summary['reason'] = 'SUCCEEDED', 'COMPLETE'
    except ArtifactError:
        return  # store's already sealed prefix is authoritative; never retry writes
    except PoolSourceError:
        summary['reason'] = 'POOL_SOURCE_INVALID'
    except (ResourceStop, Stopped, KeyboardInterrupt) as error:
        status = 'STOPPED'
        summary['reason'] = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else error.reason
    except Exception:
        summary['reason'] = 'EXECUTION_FAILED'
    summary['counts_scope'] = 'PRE_OWNER_SEAL'
    summary['progress']['location'] = summary['location']
    summary['progress']['pending_count'] = len(summary['pending'])
    summary['progress']['last_batch'] = dict(summary['pending'][-1]) if summary['pending'] else None
    try:
        _validate_summary(summary)
    except ValueError:
        # Restore the WHOLE last valid committed prefix, not only progress:
        # pending/location/curves may alias the same invalid proposed tail.
        summary = deepcopy(cast(dict[str, Any], store._record['summary']))
        summary.update(progress_scope='LAST_COMMITTED_BEFORE_BOUND',
                       counts_scope='PRE_OWNER_SEAL', reason='CURRICULUM_PROGRESS_BOUND')
        status = 'FAILED'
    try:
        store.finalize(dict(status=status, summary=summary, counts=res.snapshot()))
    except ArtifactError:
        return
