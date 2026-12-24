"""Fixed 3+3+1 SPECK tuning controller using the shared FP32 stage traversal."""
from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime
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
from .config import PROGRESS_CHUNKS, SLOT
from .speck_config import expected_tables
from .speck_replay import SpeckReplay
from .speck_tuning_config import (
    FINAL_KEY,
    FINAL_MIN_REMAINING_SECONDS,
    FINAL_SECONDS,
    LR_CANDIDATES,
    SCREEN_MIN_REMAINING_SECONDS,
    SCREEN_SECONDS,
    FitSpec,
    SpeckTuningRecipe,
    TuningFitRecipe,
    estimate,
    final_fit,
    fit_recipe,
    learning_rate,
    official,
    optimizer_candidates,
)
from .speck_tuning_data import FinalTest, encode_panel, fit_reader
from .speck_tuning_runtime import TuningRuntime
from .speck_tuning_weights import WeightSourceError, load_weight_source
from .training import StageHooks, score, train_stage


class _InsufficientRemaining(Exception):
    pass


class _InvalidSummary(ValueError):
    pass


def _test_gate(recipe: SpeckTuningRecipe, res: Resources) -> FinalTest:
    from secrets import token_bytes

    from cipher_lab.ciphers import speck64

    return FinalTest(recipe, speck64.encrypt_many, token_bytes, res)


def _validate_summary(summary: dict[str, Any]) -> None:
    try:
        _encode(summary)
        if len(_encode({'progress': summary['progress']})) >= 128 * 1024:
            raise ValueError
    except (ArtifactError, ValueError):
        raise _InvalidSummary('TUNING_SUMMARY_INVALID') from None


def _score_valid(scores: dict[str, Any], groups: int) -> bool:
    bce: object = scores.get('bce')
    accuracy: object = scores.get('accuracy')
    return (type(scores.get('groups')) is int and scores['groups'] == groups
            and isinstance(bce, (float, int)) and not isinstance(bce, bool)
            and math.isfinite(bce) and bce >= 0
            and isinstance(accuracy, (float, int)) and not isinstance(accuracy, bool)
            and 0 <= accuracy <= 1)


def _remaining(res: Resources) -> float:
    res.check()
    # The UTC deadline inherits native entry time. Meter elapsed starts later
    # and independently limits a run if the UTC clock moves backwards.
    policy = res.meter._policy
    utc_remaining = (datetime.fromisoformat(policy.deadline_utc) - res.meter._clocks.utc()).total_seconds()
    wall_elapsed = cast(float, res.snapshot()['wall_elapsed_seconds'])
    return min(utc_remaining, policy.wall_seconds - wall_elapsed)


def _progress(summary: dict[str, Any], gate: FinalTest | None) -> None:
    pending = summary['pending']
    summary['progress'].update(location=summary['location'], pending_count=len(pending),
        last_batch=dict(pending[-1]) if pending else None,
        test_gate_consumed=gate.consumed if gate is not None else None)


class _Run:
    def __init__(self, recipe: SpeckTuningRecipe, store: RunStore, res: Resources,
                 summary: dict[str, Any]) -> None:
        self.recipe, self.store, self.res, self.summary = recipe, store, res, summary
        self.source = store.source_snapshot()
        self.gate: FinalTest | None = None

    def check_source(self) -> None:
        self.res.check()
        try:
            current = self.store.current_source_identity()
        except ArtifactError:
            raise ResourceStop('SOURCE_CHANGED') from None
        if current != self.source:
            raise ResourceStop('SOURCE_CHANGED')
        self.res.check()

    def snapshot(self) -> None:
        _progress(self.summary, self.gate)
        _validate_summary(self.summary)
        self.res.check()
        self.store.write_snapshot(dict(summary=self.summary, counts=self.res.snapshot()))
        self.res.check()

    def audit(self, *, updates: int, forwards: int, blocks: int = 0) -> None:
        self.res.check()
        counts = self.res.snapshot()
        expected = dict(optimizer_updates=updates, forward_rows=forwards, real_blocks=blocks, null_words=0)
        if any(counts[f'{kind}_{unit}'] != n for unit, n in expected.items()
               for kind in ('attempted', 'completed')):
            raise ValueError('TUNING_COUNT_MISMATCH')

    def registered(self, ref: str, expected: str, raw: bytes) -> None:
        artifacts = cast(dict[str, Any], self.store._record['artifacts'])
        if (ref != expected or artifacts.get(ref) != dict(kind=expected.split('/')[0],
                bytes=len(raw), sha256=sha256(raw).hexdigest())):
            raise ValueError('TUNING_ARTIFACT_REGISTRATION')

    def run(self) -> None:
        self.snapshot()
        totals = estimate(self.recipe)
        if totals['artifact_peak_bound_bytes'] > self.recipe.resources.artifact_bytes:
            raise ValueError('TUNING_ARTIFACT_BOUND')
        self.audit(updates=0, forwards=0)
        self.gate = _test_gate(self.recipe, self.res)
        for fit in LR_CANDIDATES:
            self.fit(fit)
        best_lr = self.select('lr', LR_CANDIDATES)
        others = optimizer_candidates(best_lr.optimizer.lr_max)
        for fit in others:
            self.fit(fit)
        winner = self.select('final', (*LR_CANDIDATES, *others))
        final = final_fit(winner)
        self.summary['final_recipe'] = final.to_dict()
        self.snapshot()
        self.fit(final)
        self.check_source()
        self.audit(updates=totals['optimizer_updates'], forwards=totals['forward_rows'], blocks=totals['real_blocks'])

    def select(self, phase: str, candidates: tuple[FitSpec, ...]) -> FitSpec:
        self.check_source()
        saved = self.summary['fits']
        if len(saved) != len(candidates):
            raise ValueError('TUNING_SELECTION_INCOMPLETE')
        eligible = []
        winner, lowest = candidates[0], math.inf
        for fit, state in zip(candidates, saved, strict=True):
            best = state['best']
            if (state['status'] != 'COMPLETE' or state['id'] != fit.key
                    or state['completed_dev_epochs'] != fit.epochs or best is None):
                raise ValueError('TUNING_SELECTION_INCOMPLETE')
            eligible.append(dict(id=fit.key, best=dict(best)))
            if best['dev_bce'] < lowest:
                winner, lowest = fit, best['dev_bce']
        self.summary['location'] = dict(phase=f'{phase}-selection')
        self.summary['selections'].append(dict(phase=phase, metric='speck-dev-bce',
            tie_rule='strict-less-than; earliest in execution order', eligible=eligible, winner=winner.key))
        self.snapshot()
        return winner

    def fit(self, fit: FitSpec) -> None:
        final = fit.key == FINAL_KEY
        cap, minimum = ((FINAL_SECONDS, FINAL_MIN_REMAINING_SECONDS) if final else
                        (SCREEN_SECONDS, SCREEN_MIN_REMAINING_SECONDS))
        remaining = _remaining(self.res)
        self.summary['location'] = dict(phase='fit-admission', fit=fit.key, remaining_seconds=remaining,
                                        min_remaining_seconds=minimum)
        if remaining < minimum:
            raise _InsufficientRemaining
        budget = self.res.meter.cumulative_budget(wall_seconds=cap,
                                                   cpu_seconds=self.recipe.resources.cpu_seconds)
        state: dict[str, Any] | None = None
        try:
            with budget:
                start = self.res.snapshot()
                state = dict(id=fit.key, recipe=fit.to_dict(), status='STARTED',
                    updates=dict(attempted=0, completed=0), completed_dev_epochs=0, curves=[], best=None,
                    persisted_reload=None, optimizer=None, start_counts=start, end_counts=None,
                    construction=dict(source_load=dict(attempted=0, completed=0),
                        model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0),
                        r6_source=None, model_ref=None),
                    budget=dict(budget.snapshot(), remaining_at_admission_seconds=remaining,
                                min_remaining_seconds=minimum, wall_seconds=None, cpu_seconds=None))
                self.summary['fits'].append(state)
                self._fit(fit, state)
                state['status'] = 'COMPLETE'
                self.snapshot()
        except (Stopped, ResourceStop, KeyboardInterrupt):
            if state is not None:
                state['status'] = 'STOPPED'
            raise
        except Exception:
            if state is not None:
                state['status'] = 'FAILED'
            raise
        finally:
            if state is not None:
                state['end_counts'] = self.res.snapshot()
                state['budget'].update(budget.snapshot())

    def _fit(self, fit: FitSpec, state: dict[str, Any]) -> None:
        recipe, res = self.recipe, self.res
        view = fit_recipe(recipe, fit)
        tr, task = view.training, view.tasks[0]
        cipher = task.cipher
        construction = state['construction']
        base = state['start_counts']['completed_optimizer_updates']
        base_forward = state['start_counts']['completed_forward_rows']

        def location(loc: dict[str, Any]) -> dict[str, Any]:
            here = dict(loc, fit=fit.key, rounds=task.rounds)
            if 'cycle' in here:
                here['global_cycle'] = base + here['cycle']
            self.summary['location'] = here
            return here

        location(dict(phase='r6-source'))
        self.check_source()
        self.snapshot()
        construction['source_load']['attempted'] = 1
        loaded = load_weight_source(res.check)
        construction.update(source_load=dict(attempted=1, completed=1), r6_source=loaded.evidence)
        location(dict(phase='r7-source'))
        self.check_source()
        self.snapshot()
        reader = fit_reader(view, res.check)
        runtime: TuningRuntime | None = None
        train_released = False
        try:
            def visit(part: str) -> None:
                location(dict(phase='r7-source', part=part))
                res.check()

            dev, pools = reader.bind(visit)
            if (set(dev) != {cipher} or (dev[cipher].split, dev[cipher].index,
                    dev[cipher].namespace, dev[cipher].groups) != ('dev', 0, view.namespace, tr.dev_groups)):
                raise ValueError('TUNING_DEV_BINDING')
            if not self.summary['pools']:
                self.summary['pools'] = deepcopy(pools)
            elif canonical(pools) != canonical(self.summary['pools']):
                raise ValueError('TUNING_POOL_BINDING')
            self.audit(updates=base, forwards=base_forward)
            self.check_source()
            location(dict(phase='construction'))
            construction.update(model=dict(attempted=None, completed=None),
                                optimizer=dict(attempted=None, completed=None))
            self.snapshot()
            runtime = TuningRuntime(recipe, fit, res.check, source_raw=loaded.raw,
                source_metadata=loaded.metadata, source_evidence=loaded.evidence, owner_source=self.source,
                pools=pools, replay_view=view)
            del loaded
            construction.update(model=dict(attempted=1, completed=1), optimizer=dict(attempted=1, completed=1))
            state['optimizer'] = runtime.optimizer_evidence()
            models = runtime.metadata()
            if set(models) != {SLOT}:
                raise ValueError('TUNING_MODEL_BINDING')
            if not self.summary['models']:
                self.summary['models'] = models
            elif canonical(models) != canonical(self.summary['models']):
                raise ValueError('TUNING_GEOMETRY_CHANGED')
            construction['model_ref'] = SLOT
            reader.activate()
            state['status'] = 'TRAINING'
            location(dict(phase='train'))
            self.snapshot()
            completed = self.train(fit, state, view, reader, runtime, dev, pools, location)
            reader.release_train()
            train_released = True
            del dev
            if fit.key == FINAL_KEY:
                self.final_test(fit, state, runtime, pools, completed, location)
        finally:
            if not train_released:
                reader.release_train()
            if runtime is not None:
                runtime.release()

    def train(self, fit: FitSpec, state: dict[str, Any], view: TuningFitRecipe, reader: SpeckReplay,
              runtime: TuningRuntime, dev: dict[str, PairBatch], pools: dict[str, Any],
              location: Callable[[dict[str, Any]], dict[str, Any]]) -> int:
        tr, cipher = view.training, view.tasks[0].cipher
        base = state['start_counts']['completed_optimizer_updates']
        base_forward = state['start_counts']['completed_forward_rows']
        pending, refs = self.summary['pending'], self.summary['batch_refs']
        local: dict[str, Any] = dict(pending=pending, updates={cipher: state['updates']}, curves=[])

        def flush() -> None:
            if pending:
                self.check_source()
                self.snapshot()
                refs.append(self.store.write_payload(f'batches-{len(refs):04d}', pending))
                pending.clear()
                self.snapshot()

        def at_row(start: int) -> None:
            self.summary['location']['start_row'] = start

        def observe() -> dict[str, Any]:
            routes, tables = runtime.routes(), runtime.read_tables()
            if routes != {'SPECK': {'word': .5, 'nibble': .5}} or tables != expected_tables():
                raise ValueError('TUNING_ROUTE_IDENTITY')
            return dict(routes=routes, read_tables=tables)

        def after_epoch(epoch: int, value: float, observation: dict[str, Any], consumed: int) -> None:
            self.check_source()
            self.audit(updates=base + consumed,
                       forwards=base_forward + consumed * tr.batch_groups + epoch * tr.dev_groups)
            point = local['curves'].pop()
            if (epoch != state['completed_dev_epochs'] + 1 or consumed != epoch * tr.batches_per_epoch
                    or state['updates'] != dict(attempted=consumed, completed=consumed)
                    or not _score_valid(point['dev'][cipher], tr.dev_groups)
                    or value != point['dev'][cipher]['bce']
                    or not math.isfinite(point['train_bce'][cipher])):
                raise ValueError('TUNING_DEV_INCOMPLETE')
            state['curves'].append(dict(point, local_updates=consumed, global_updates=base + consumed))
            state['completed_dev_epochs'] = epoch
            best = state['best']
            self.snapshot()
            if best is None or value < best['dev_bce']:
                location(dict(phase='best-save', epoch=epoch))
                self.check_source()
                raw = runtime.checkpoint(SLOT, runtime.checkpoint_identity(self.source, pools, epoch=epoch, score=value))
                if not 0 < len(raw) <= MAX_CHECKPOINT:
                    raise ValueError('TUNING_CHECKPOINT_SIZE')
                expected = f'model/{fit.checkpoint_slot}.pt'
                # Registration is a separate owner write after payload replacement.
                state['best'] = None
                self.snapshot()
                ref = self.store.write_model(fit.checkpoint_slot, raw, replace=best is not None)
                self.registered(ref, expected, raw)
                self.check_source()
                state['best'] = dict(slot=fit.checkpoint_slot, ref=ref, bytes=len(raw),
                    sha256=sha256(raw).hexdigest(), epoch=epoch, dev_bce=value,
                    local_updates=consumed, global_updates=base + consumed)
                self.snapshot()

        observe()
        completed = train_stage(view, reader, runtime, self.res, local, dev,
            StageHooks(self.check_source, self.snapshot, flush, location, at_row, observe, after_epoch),
            lr_at=lambda cycle: learning_rate(fit, cycle, batches_per_epoch=tr.batches_per_epoch))
        if (completed != fit.epochs or state['completed_dev_epochs'] != fit.epochs
                or state['best'] is None or pending):
            raise ValueError('TUNING_FIT_INCOMPLETE')
        return completed

    def final_test(self, fit: FitSpec, state: dict[str, Any], runtime: TuningRuntime,
                   pools: dict[str, Any], completed: int,
                   location: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        res, recipe = self.res, self.recipe
        tr, task = recipe.training, recipe.tasks[0]
        totals = estimate(recipe)
        best = state['best']
        location(dict(phase='persisted-best-live-reload'))
        self.check_source()
        self.snapshot()
        raw = self.store.read_model(best['ref'], best['sha256'], MAX_CHECKPOINT)
        res.check()
        if len(raw) != best['bytes']:
            raise ValueError('TUNING_BEST_BYTES')
        proof = runtime.reload_live(SLOT, raw, runtime.checkpoint_identity(self.source, pools,
                                        epoch=best['epoch'], score=best['dev_bce']))
        del raw
        if any(proof.get(witness) != best[field] for witness, field in (
                ('checkpoint_slot', 'slot'), ('checkpoint_sha256', 'sha256'),
                ('checkpoint_bytes', 'bytes'), ('epoch', 'epoch'), ('dev_bce', 'dev_bce'))):
            raise ValueError('TUNING_BEST_RELOAD')
        self.check_source()
        self.audit(updates=totals['optimizer_updates'], forwards=totals['train_rows'] + totals['dev_rows'])
        reload = dict(proof, ref=best['ref'])
        self.summary['final_reload'] = state['persisted_reload'] = reload
        location(dict(phase='test-generate', chunks_completed=0))
        self.snapshot()

        def chunks(count: int) -> None:
            self.summary['location']['chunks_completed'] = count
            if count % PROGRESS_CHUNKS == 0:
                self.snapshot()

        assert self.gate is not None
        panel = self.gate.test(fit, completed, proof, chunks)
        self.audit(updates=totals['optimizer_updates'], forwards=totals['train_rows'] + totals['dev_rows'],
                   blocks=totals['real_blocks'])
        location(dict(phase='test-score'))

        def at_row(start: int) -> None:
            self.summary['location']['start_row'] = start

        scores, logits = score(task, panel, runtime, tr.eval_batch_groups, res, at_row)
        if not _score_valid(scores, tr.test_groups):
            raise ValueError('TUNING_TEST_INCOMPLETE')
        location(dict(phase='test-save'))
        self.check_source()
        self.audit(updates=totals['optimizer_updates'], forwards=totals['forward_rows'], blocks=totals['real_blocks'])
        self.snapshot()
        raw = encode_panel(panel, recipe, fit, self.source, logits=logits, best=reload)
        res.check()
        ref = self.store.write_dataset('test-final-SPECK', raw)
        self.registered(ref, 'dataset/test-final-SPECK.npz', raw)
        self.check_source()
        self.summary['test'] = dict(scores=scores, panel=dict(origin='fresh', ref=ref,
            sha256=sha256(raw).hexdigest(), bytes=len(raw), digest=panel.digest,
            groups=panel.groups, namespace=panel.namespace))
        self.snapshot()


def execute(recipe: SpeckTuningRecipe, store: RunStore, res: Resources, *,
            launch: dict[str, str]) -> None:
    official(recipe, store._run_id)
    summary: dict[str, Any] = dict(tuning_schema=1, method=recipe.method, backend_identity=BACKEND,
        synthetic=False, scientific_validation=False, launch=launch, location=dict(phase='tuning-entry'),
        models={}, pools={}, pending=[], batch_refs=[], fits=[], selections=[], final_recipe=None,
        final_reload=None, test=None, test_protocol=dict(fit=FINAL_KEY, source='fresh', domain='test',
            namespace=recipe.namespace, prior_test_reuse=False), progress=dict(scope='CURRENT'), reason=None)
    store._failure_evidence_key = 'progress'
    run = _Run(recipe, store, res, summary)
    status = 'FAILED'
    try:
        run.run()
        status, summary['reason'] = 'SUCCEEDED', 'COMPLETE'
    except ArtifactError:
        return  # The owner's storage failure path owns the remaining evidence.
    except PoolSourceError:
        summary['reason'] = 'POOL_SOURCE_INVALID'
    except WeightSourceError:
        summary['reason'] = 'WEIGHT_SOURCE_INVALID'
    except _InsufficientRemaining:
        status, summary['reason'] = 'STOPPED', 'INSUFFICIENT_REMAINING'
    except (ResourceStop, Stopped, KeyboardInterrupt) as error:
        status = 'STOPPED'
        summary['reason'] = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else error.reason
    except Exception:
        summary['reason'] = 'EXECUTION_FAILED'
    _progress(summary, run.gate)
    try:
        _validate_summary(summary)
    except _InvalidSummary:
        summary = deepcopy(cast(dict[str, Any], store._record['summary']))
        summary['progress']['scope'] = 'LAST_COMMITTED_BEFORE_INVALID'
        status, summary['reason'] = 'FAILED', 'TUNING_SUMMARY_INVALID'
    try:
        store.finalize(dict(status=status, summary=summary, counts=res.snapshot()))
    except ArtifactError:
        return
