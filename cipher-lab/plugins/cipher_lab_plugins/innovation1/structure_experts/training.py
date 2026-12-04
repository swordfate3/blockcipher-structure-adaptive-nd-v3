"""Single owner: three full fits, frozen calibration, final router, then late TEST.

Numerics/traversal/codec/artifact ownership remain in the existing runtime,
train_stage, score and RunStore. This module owns only sequencing and evidence.
"""
from __future__ import annotations

import math
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from typing import Any, cast

import torch

from cipher_lab.artifacts import (
    ArtifactError,
    RunStore,
    _decode,
    _encode,
    _location,
    _mapping,
    _stream,
    _validate,
)
from cipher_lab.execution import CumulativeBudget, Stopped

from ..config import canonical
from ..contracts import MAX_CHECKPOINT
from ..four_single.config import SLOT, FourSingleRecipe
from ..four_single.runtime import Runtime
from ..four_single.training import StageHooks, score, train_stage
from ..layout_probe.reuse import PoolSourceError
from ..resources import Resources, ResourceStop
from ..single_train.data import PairBatch
from ..source import no_reparse
from .config import (
    BACKEND,
    EXPERTS,
    FIT_SECONDS,
    POSTPROCESS_SECONDS,
    SLOTS,
    ExpertsRecipe,
    estimate,
    fit_recipe,
    learning_rate,
    model_spec,
    official,
)
from .data import ExpertPools, FreshTests, _selection, encode_test
from .routing import choose_policies, summarize_policies
from .runtime import ExpertRuntime, RouterRuntime


def _test_gate(recipe: ExpertsRecipe, res: Resources, *, selection: dict[str, Any]) -> FreshTests:
    # These capabilities must not exist during source bind, fits, calibration or selection.
    from secrets import token_bytes

    from cipher_lab.ciphers import present, simon, speck64

    return FreshTests(recipe, dict(SPECK=speck64.encrypt_many, SIMON=simon.encrypt_many,
        PRESENT=present.encrypt_many), token_bytes, res, selection=selection)


def _valid_score(value: dict[str, Any], groups: int) -> bool:
    bce: Any = value.get('bce')
    acc: Any = value.get('accuracy')
    return (set(value) == {'groups', 'bce', 'accuracy'} and type(value['groups']) is int
        and value['groups'] == groups and type(bce) in (int, float) and math.isfinite(bce)
        and bce >= 0 and type(acc) in (int, float) and math.isfinite(acc) and 0 <= acc <= 1)


def _policy_results(matrix: dict[str, Any], policies: dict[str, dict[str, int]]) -> dict[str, Any]:
    result = summarize_policies(matrix, policies)
    values = result['policies']
    result['deltas'] = {name: {reference: dict(
        macro_bce=row['macro_bce'] - values[reference]['macro_bce'],
        macro_accuracy=row['macro_accuracy'] - values[reference]['macro_accuracy'],
        tasks={task: {metric: scores[metric] - values[reference]['tasks'][task][metric]
                      for metric in ('bce', 'accuracy')}
               for task, scores in row['tasks'].items()})
        for reference in ('best_single', 'fixed')} for name, row in values.items()}
    return result


def _criteria(dev: dict[str, Any], test: dict[str, Any] | None = None) -> dict[str, Any]:
    values = dev['policies']
    gain = values['best_single']['macro_bce'] - values['dev_lookup']['macro_bce']
    involved = len(set(values['dev_lookup']['choices'].values()))
    gap = values['learned']['macro_bce'] - values['dev_lookup']['macro_bce']
    result = dict(complementarity=dict(gain=gain, experts=involved, threshold=.001,
                                       useful=involved >= 2 and gain >= .001),
                  router=dict(dev_gap=gap, threshold=.0005, usable=gap <= .0005),
                  test_trend=None)
    if test is not None:
        rows = test['policies']
        test_gap = rows['learned']['macro_bce'] - rows['dev_lookup']['macro_bce']
        result['test_trend'] = dict(router_gap=test_gap, within_dev_gap_threshold=test_gap <= .0005,
            complementarity_gain=rows['best_single']['macro_bce'] - rows['dev_lookup']['macro_bce'])
    return result


class _SummaryInvalid(ValueError):
    pass


class _SavedArtifactInvalid(ValueError):
    pass


class _Run:
    def __init__(self, recipe: ExpertsRecipe, store: RunStore, res: Resources,
                 summary: dict[str, Any]) -> None:
        self.recipe, self.store, self.res, self.summary = recipe, store, res, summary
        self.source = store.source_snapshot()
        self.totals = estimate(recipe)
        self.runtimes: dict[str, ExpertRuntime] = {}
        self.router: RouterRuntime | None = None
        self.gate: FreshTests | None = None
        self.test_result: dict[str, Any] | None = None

    def check_source(self) -> None:
        self.res.check()
        try:
            current = self.store.current_source_identity()
        except ArtifactError:
            raise ResourceStop('SOURCE_CHANGED') from None
        if current != self.source:
            raise ResourceStop('SOURCE_CHANGED')
        self.res.check()

    def progress(self) -> None:
        for fit in self.summary['fits']:
            if 'task_updates' in fit:
                fit['updates'] = {k: sum(v[k] for v in fit['task_updates'].values())
                                  for k in ('attempted', 'completed')}
        pending = self.summary['pending']
        self.summary['progress'].update(location=deepcopy(self.summary['location']),
            pending_count=len(pending), last_batch=deepcopy(pending[-1]) if pending else None,
            test_gate_consumed=self.gate.consumed if self.gate is not None else False,
            fits=[deepcopy({k: f[k] for k in ('expert', 'slot', 'status', 'completed_dev_epochs',
                'curves', 'updates', 'best', 'construction', 'work', 'budget') if k in f})
                for f in self.summary['fits']], router=deepcopy(self.summary['router']),
            postprocess_budget=deepcopy(self.summary['postprocess_budget']),
            historical_costs=deepcopy(self.summary['historical_costs']))

    def snapshot(self) -> None:
        self.progress()
        try:
            _encode(self.summary)
            if len(_encode({'progress': self.summary['progress']})) > 128 * 1024:
                raise _SummaryInvalid
        except ArtifactError:
            raise _SummaryInvalid from None
        self.res.check()
        self.store.write_snapshot(dict(summary=self.summary, counts=self.res.snapshot()))
        self.res.check()

    def audit(self, updates: int, forwards: int, blocks: int = 0) -> None:
        self.res.check()
        counts = self.res.snapshot()
        expected = dict(optimizer_updates=updates, forward_rows=forwards,
                        real_blocks=blocks, null_words=0)
        if any(counts[f'{kind}_{unit}'] != amount for unit, amount in expected.items()
               for kind in ('attempted', 'completed')):
            raise ValueError('EXPERTS_COUNT_MISMATCH')

    def suffix(self) -> None:
        """No unknown/zero defaults: all unpaid worst-case work must fit the meter."""
        self.res.check()
        counts, policy = self.res.snapshot(), self.res.meter._policy
        for unit in ('optimizer_updates', 'forward_rows', 'real_blocks', 'null_words'):
            remaining = self.totals[unit] - counts['completed_' + unit]
            if remaining < 0 or counts['attempted_' + unit] + remaining > getattr(policy, unit):
                raise ValueError('EXPERTS_SUFFIX_BUDGET')

    def admission(self, future_phases: int) -> tuple[CumulativeBudget, dict[str, Any]]:
        self.suffix()
        meter = self.res.meter
        policy = meter._policy
        counts = self.res.snapshot()
        remaining = min(policy.wall_seconds - counts['wall_elapsed_seconds'],
            (datetime.fromisoformat(policy.deadline_utc) - meter._clocks.utc()).total_seconds())
        future = max(future_phases - 1, 0) * FIT_SECONDS + (
            POSTPROCESS_SECONDS if future_phases else 0)
        cap = FIT_SECONDS if future_phases else POSTPROCESS_SECONDS
        effective = min(cap, remaining - future)
        cpu_remaining = policy.cpu_seconds - counts['cpu_elapsed_seconds']
        if effective <= 0:
            raise Stopped('WALL_LIMIT')
        if cpu_remaining <= 0:
            raise Stopped('CPU_LIMIT')
        budget = meter.cumulative_budget(wall_seconds=effective, cpu_seconds=cpu_remaining)
        evidence = dict(remaining_global_wall_seconds=remaining,
            future_phase_wall_reserve_seconds=future, effective_wall_seconds=effective,
            cpu_remaining_seconds=cpu_remaining, phase_wall_cap_seconds=cap,
            admission='min(phase cap, remaining global - future fixed phase caps); '
                      'cooperative, not a completion guarantee or OS deadline')
        return budget, evidence

    def registered(self, ref: str, expected: str, raw: bytes) -> None:
        artifacts = cast(dict[str, Any], self.store._record['artifacts'])
        if (ref != expected or artifacts.get(ref) != dict(
                kind=expected.split('/')[0], bytes=len(raw), sha256=sha256(raw).hexdigest())):
            raise ValueError('EXPERTS_ARTIFACT_REGISTRATION')

    def verify_artifacts(self, panels: dict[str, Any] | None = None) -> None:
        """Opaque bytes only; reuse strict stream/path tooling, never load PT/NPZ."""
        self.res.check()
        try:
            artifacts = cast(dict[str, Any], self.store._record['artifacts'])
            expected = set(self.summary['batch_refs'])
            entries = [f['best'] for f in self.summary['fits']]
            entries.append(self.summary['router']['final'])
            if panels is not None:
                entries.extend(panels.values())
            for entry in entries:
                ref = entry['ref']
                expected.add(ref)
                if artifacts.get(ref) != dict(kind=ref.split('/')[0], bytes=entry['bytes'],
                                              sha256=entry['sha256']):
                    raise _SavedArtifactInvalid
            if (set(artifacts) != expected
                    or len(artifacts) > self.totals['batch_payloads'] + 7
                    or sum(a['bytes'] for a in artifacts.values())
                    > self.totals['artifact_peak_bound_bytes']):
                raise _SavedArtifactInvalid
            for ref, metadata in artifacts.items():
                self.res.check()
                _stream(no_reparse(_location(self.store._root, self.recipe.run_id, ref)),
                        metadata, collect=False)
                self.res.check()
        except (ArtifactError, OSError, ValueError, KeyError, TypeError):
            raise _SavedArtifactInvalid from None

    def persisted_selection(self) -> dict[str, Any]:
        """Read back the committed gate snapshot from this RUNNING owner."""
        store = self.store
        try:
            store._running()
            path = no_reparse(store._data / 'run.json')
            if path.parent not in store._dirs:
                raise _SavedArtifactInvalid
            # Bound collection by the committed record's encoded size, not disk metadata.
            size = len(_encode(store._record))
            raw = _stream(path, dict(bytes=size, sha256=store._files[path]), collect=True)
            saved = _validate(_decode(raw), self.recipe.run_id)
            summary = _mapping(saved['summary'])
            selection = _mapping(summary['selection'])
            if (saved['status'] != 'RUNNING' or saved != store._record
                    or saved['source'] != self.source
                    or canonical(saved['recipe']) != canonical(self.recipe.to_dict())
                    or summary['location'] != dict(phase='test-gate')
                    or canonical(selection) != canonical(self.summary['selection'])):
                raise _SavedArtifactInvalid
            _selection(self.recipe, selection)
            return selection
        except (OSError, ValueError, KeyError, TypeError):
            raise _SavedArtifactInvalid from None

    def run(self) -> None:
        self.snapshot()
        if self.totals['artifact_peak_bound_bytes'] > self.recipe.resources.artifact_bytes:
            raise ValueError('EXPERTS_ARTIFACT_BOUND')
        self.suffix()
        self.audit(0, 0)
        self.summary['location'] = dict(phase='pool-source-verify')
        self.snapshot()
        pools = ExpertPools(self.recipe, self.res.check)
        dev, self.summary['pools'] = pools.bind()
        # Separate public report evidence: never extend the strict runtime pool schema.
        self.summary['historical_costs'] = pools.historical_costs
        for task, pin in zip(self.recipe.tasks, self.recipe.sources, strict=True):
            batch = dev[task.cipher]
            if (batch.split, batch.index, batch.groups, batch.namespace, batch.digest) != (
                    'dev', 0, self.recipe.training.dev_groups, pin.namespace, pin.dev_digest):
                raise ValueError('EXPERTS_DEV_BINDING')
        self.audit(0, 0)
        self.check_source()
        self.snapshot()
        try:
            for index, expert in enumerate(EXPERTS):
                self.fit(expert, pools, dev, future_phases=3 - index)
            budget, evidence = self.admission(0)
            self.summary['postprocess_budget'] = dict(budget.snapshot(), **evidence)
            try:
                with budget:
                    self.postprocess(pools)
                    self.res.check()
                    assert budget.start is not None and budget.latest is not None
                    self.summary['postprocess_budget'] = dict(budget.snapshot(), **evidence,
                        active_wall_seconds=budget.total[0] + budget.latest[0] - budget.start[0],
                        active_cpu_seconds=budget.total[1] + budget.latest[1] - budget.start[1])
                    self.summary['location'] = dict(phase='postprocess-close')
                    self.snapshot()
                    # Include the last snapshot and byte barrier in the same
                    # active phase, not just in the global remaining budget.
                    self.assert_frozen()
                    assert self.test_result is not None
                    self.verify_artifacts(self.test_result['panels'])
                    self.check_source()
            finally:
                self.summary['postprocess_budget'] = dict(budget.snapshot(), **evidence)
        finally:
            if self.router is not None:
                self.router.release()
            for runtime in self.runtimes.values():
                runtime.release()

    def fit(self, expert: str, pools: ExpertPools, dev: dict[str, PairBatch], *,
            future_phases: int) -> None:
        self.check_source()
        budget, evidence = self.admission(future_phases)
        start = self.res.snapshot()
        state: dict[str, Any] = dict(expert=expert, slot=SLOTS[EXPERTS.index(expert)],
            status='STARTED', completed_dev_epochs=0, curves=[], best=None, persisted_reload=None,
            updates=dict(attempted=0, completed=0), construction=dict(
                model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0)),
            start_counts=start, end_counts=None, budget=dict(budget.snapshot(), **evidence))
        self.summary['fits'].append(state)
        try:
            with budget:
                reader = pools.fit_reader()
                try:
                    self._fit(expert, state, reader, dev)
                finally:
                    reader.release_train()
                state['status'] = 'COMPLETE'
                self.res.check()
                state['end_counts'] = self.res.snapshot()
                state['work'] = {f'{kind}_{unit}': state['end_counts'][f'{kind}_{unit}']
                    - start[f'{kind}_{unit}'] for kind in ('attempted', 'completed')
                    for unit in ('optimizer_updates', 'forward_rows')}
                assert budget.start is not None and budget.latest is not None
                state['budget'] = dict(budget.snapshot(), **evidence,
                    active_wall_seconds=budget.total[0] + budget.latest[0] - budget.start[0],
                    active_cpu_seconds=budget.total[1] + budget.latest[1] - budget.start[1])
                self.snapshot()  # Closing IO is expert activity, not free global-only work.
        except (Stopped, ResourceStop, KeyboardInterrupt):
            state['status'] = 'STOPPED'
            raise
        except Exception:
            state['status'] = 'FAILED'
            raise
        finally:
            state['end_counts'] = self.res.snapshot()
            state['work'] = {f'{kind}_{unit}': state['end_counts'][f'{kind}_{unit}']
                - start[f'{kind}_{unit}'] for kind in ('attempted', 'completed')
                for unit in ('optimizer_updates', 'forward_rows')}
            state['budget'] = dict(budget.snapshot(), **evidence)

    def _fit(self, expert: str, state: dict[str, Any], reader: Any,
             dev: dict[str, PairBatch]) -> None:
        view = fit_recipe(self.recipe, expert)
        tr = view.training
        base = state['start_counts']['completed_optimizer_updates']
        forward_base = state['start_counts']['completed_forward_rows']
        self.summary['location'] = dict(phase='construction', expert=expert)
        self.snapshot()
        runtime = ExpertRuntime(self.recipe, expert, self.res.check,
                                construction=state['construction'])
        self.runtimes[expert] = runtime
        state['optimizer'] = runtime.optimizer_evidence()
        self.summary['models'][expert] = model_spec(expert)
        reader.activate()
        state['status'] = 'TRAINING'
        local: dict[str, Any] = dict(pending=self.summary['pending'], curves=[],
            updates={t.cipher: dict(attempted=0, completed=0) for t in view.tasks})
        state['task_updates'] = local['updates']
        pending, refs = self.summary['pending'], self.summary['batch_refs']

        def location(loc: dict[str, Any]) -> dict[str, Any]:
            self.summary['location'] = dict(loc, expert=expert)
            return cast(dict[str, Any], self.summary['location'])

        def flush() -> None:
            state['updates'] = {k: sum(v[k] for v in local['updates'].values())
                                for k in ('attempted', 'completed')}
            if pending:
                self.check_source()
                self.snapshot()
                refs.append(self.store.write_payload(f'batches-{len(refs):04d}', pending))
                pending.clear()
                self.snapshot()

        def at_row(row: int) -> None:
            self.summary['location']['start_row'] = row

        def after_epoch(epoch: int, value: float, observation: dict[str, Any], consumed: int
                        ) -> None:
            self.check_source()
            self.audit(base + consumed, forward_base + consumed * tr.batch_groups
                       + epoch * 3 * tr.dev_groups)
            point = local['curves'].pop()
            if (epoch != state['completed_dev_epochs'] + 1
                    or consumed != epoch * tr.batches_per_epoch * 3
                    or any(v != dict(attempted=epoch * tr.batches_per_epoch,
                                     completed=epoch * tr.batches_per_epoch)
                           for v in local['updates'].values())
                    or any(not _valid_score(point['dev'][t.cipher], tr.dev_groups)
                           for t in view.tasks)
                    or value != math.fsum(point['dev'][t.cipher]['bce'] for t in view.tasks) / 3
                    or not math.isfinite(value)
                    or any(type(v) not in (float, int) or not math.isfinite(v) or v < 0
                           for v in point['train_bce'].values())):
                raise ValueError('EXPERTS_DEV_INCOMPLETE')
            state['updates'] = dict(attempted=consumed, completed=consumed)
            state['completed_dev_epochs'] = epoch
            state['curves'].append(dict(point, local_updates=consumed,
                                        global_updates=base + consumed))
            best = state['best']
            self.snapshot()
            if best is None or value < best['dev_bce']:
                location(dict(phase='best-save', epoch=epoch))
                self.check_source()
                identity = runtime.checkpoint_identity(self.source, self.summary['pools'],
                                                        epoch=epoch, score=value)
                raw = runtime.checkpoint(SLOT, identity)
                state['best'] = None  # Never retain a pointer to bytes being replaced.
                self.snapshot()
                state['best'] = dict(self.save_model(state['slot'], raw, replace=best is not None),
                    slot=state['slot'], epoch=epoch, dev_bce=value, dev=deepcopy(point['dev']),
                    local_updates=consumed, global_updates=base + consumed)
                self.snapshot()

        completed = train_stage(cast(FourSingleRecipe, view), reader, cast(Runtime, runtime),
            self.res, local, dev, StageHooks(self.check_source, self.snapshot, flush, location,
                at_row, runtime.observation, after_epoch),
            lr_at_task=lambda cycle, task_index: learning_rate(self.recipe, cycle, task_index))
        if (completed != tr.epochs or state['completed_dev_epochs'] != tr.epochs
                or state['best'] is None or pending):
            raise ValueError('EXPERTS_FIT_INCOMPLETE')

    def save_model(self, slot: str, raw: bytes, *, replace: bool = False) -> dict[str, Any]:
        if not 0 < len(raw) <= MAX_CHECKPOINT:
            raise ValueError('EXPERTS_CHECKPOINT_SIZE')
        self.res.check()
        ref = self.store.write_model(slot, raw, replace=replace)
        self.registered(ref, f'model/{slot}.pt', raw)
        self.check_source()
        return dict(ref=ref, bytes=len(raw), sha256=sha256(raw).hexdigest())

    def read_model(self, entry: dict[str, Any]) -> bytes:
        self.check_source()
        self.snapshot()
        raw = self.store.read_model(entry['ref'], entry['sha256'], MAX_CHECKPOINT)
        if len(raw) != entry['bytes'] or sha256(raw).hexdigest() != entry['sha256']:
            raise ValueError('EXPERTS_CHECKPOINT_BYTES')
        self.check_source()
        return raw

    def assert_frozen(self) -> None:
        for runtime in self.runtimes.values():
            runtime.assert_frozen()

    def postprocess(self, pools: ExpertPools) -> None:
        tr, totals = self.recipe.training, self.totals
        updates = totals['expert_optimizer_updates']
        forwards = totals['train_rows'] + totals['dev_rows']
        self.audit(updates, forwards)
        experts = {}
        dev_matrix: dict[str, Any] = {t.cipher: {} for t in self.recipe.tasks}
        for expert, state in zip(EXPERTS, self.summary['fits'], strict=True):
            if (state['status'] != 'COMPLETE' or state['completed_dev_epochs'] != tr.epochs
                    or len(state['curves']) != tr.epochs or state['best'] is None
                    or state['updates'] != dict(attempted=48000, completed=48000)):
                raise ValueError('EXPERTS_FIT_INCOMPLETE')
            self.summary['location'] = dict(phase='best-live-reload', expert=expert)
            best, runtime = state['best'], self.runtimes[expert]
            raw = self.read_model(best)
            identity = runtime.checkpoint_identity(self.source, self.summary['pools'],
                                                   epoch=best['epoch'], score=best['dev_bce'])
            proof = runtime.reload_live(raw, identity)
            if (proof['checkpoint_sha256'] != best['sha256']
                    or proof['checkpoint_bytes'] != best['bytes']
                    or proof['checkpoint_slot'] != state['slot']
                    or proof['epoch'] != best['epoch'] or proof['dev_bce'] != best['dev_bce']
                    or any(proof[k] is not True for k in ('model_preserved', 'optimizer_preserved',
                                                         'parameter_bindings_preserved'))
                    or proof['optimizer_rebuilt'] is not False
                    or proof['optimizer_rewound'] is not False
                    or proof['optimizer_signature_before'] != proof['optimizer_signature_after']):
                raise ValueError('EXPERTS_RELOAD_PROOF')
            state['persisted_reload'] = dict(proof, ref=best['ref'])
            frozen = runtime.freeze()
            if (canonical(frozen['identity']) != canonical(identity)
                    or frozen['checkpoint_sha256'] != best['sha256']
                    or frozen['checkpoint_bytes'] != best['bytes']
                    or frozen['state_sha256'] != proof['state_sha256']
                    or frozen['requires_grad'] is not False or frozen['training'] is not False):
                raise ValueError('EXPERTS_FREEZE_PROOF')
            experts[expert] = frozen
            for task in self.recipe.tasks:
                dev_matrix[task.cipher][expert] = deepcopy(best['dev'][task.cipher])
            self.snapshot()
        self.assert_frozen()
        matrix: dict[str, Any] = {}
        for task, pin in zip(self.recipe.tasks, self.recipe.sources, strict=True):
            self.suffix()
            batch = pools.calibration(task)
            if (batch.split, batch.index, batch.groups, batch.namespace, batch.digest) != (
                    'train', 0, self.recipe.calibration_groups, pin.namespace,
                    self.summary['pools'][task.cipher]['calibration']['digest']):
                raise ValueError('EXPERTS_CALIBRATION_IDENTITY')
            matrix[task.cipher] = self.score_columns(task, batch, phase='calibration')[0]
        self.assert_frozen()
        forwards += totals['calibration_forward_rows']
        self.audit(updates, forwards)
        self.summary['calibration'] = matrix
        costs = torch.tensor([[matrix[t.cipher][e]['bce'] for e in EXPERTS]
                              for t in self.recipe.tasks], dtype=torch.float64)
        state = self.summary['router']
        state['status'] = 'STARTED'
        self.summary['location'] = dict(phase='router-construction')
        self.snapshot()
        self.suffix()
        self.router = RouterRuntime(self.recipe, self.res.check, construction=state['construction'])
        state['optimizer'] = self.router.optimizer_evidence()
        state['status'] = 'TRAINING'
        for step in range(1, self.recipe.router.steps + 1):
            self.summary['location'] = dict(phase='router-train', step=step)
            self.res.reserve('optimizer_updates', 1)
            state['updates']['attempted'] += 1
            try:
                self.router.update(costs, self.res)
            finally:
                completed, loss = self.router.last_completed_update
                if completed == step:
                    self.res.complete('optimizer_updates', 1)
                    state['updates']['completed'] += 1
                    if loss is not None and math.isfinite(loss) and loss >= 0:
                        state['curve'].append(dict(step=step, calibration_objective=loss))
            if len(state['curve']) != step:
                raise ValueError('EXPERTS_ROUTER_NONFINITE')
            self.res.check()
            if step % 10 == 0:
                self.check_source()
                self.snapshot()
        self.summary['location'] = dict(phase='router-final-save')
        metadata = self.router.checkpoint_identity(self.source, self.summary['pools'], experts,
                                                   costs, step=self.recipe.router.steps)
        state['final'] = self.save_model(SLOTS[3], self.router.checkpoint(metadata))
        self.snapshot()
        proof = self.router.reload_live(self.read_model(state['final']), metadata)
        if (proof['checkpoint_sha256'] != state['final']['sha256']
                or proof['checkpoint_bytes'] != state['final']['bytes']
                or proof['checkpoint_slot'] != SLOTS[3]
                or proof['step'] != self.recipe.router.steps):
            raise ValueError('EXPERTS_ROUTER_RELOAD_PROOF')
        state['persisted_reload'] = proof
        learned = self.router.choices(self.res)  # Exactly the one cached three-card call.
        state['status'] = 'COMPLETE'
        policies = choose_policies(dev_matrix, learned)
        dev_results = _policy_results(dev_matrix, policies)
        self.summary['selection'] = dict(experts=experts, router=proof, policies=policies,
                                         dev_matrix=dev_matrix, dev=dev_results)
        self.summary['criteria'] = _criteria(dev_results)
        self.assert_frozen()
        self.audit(totals['optimizer_updates'], forwards + totals['router_forward_rows'])
        self.summary['location'] = dict(phase='selection-save')
        self.check_source()
        self.snapshot()
        self.suffix()
        self.summary['location'] = dict(phase='test-gate')
        self.snapshot()
        self.verify_artifacts()
        self.check_source()
        self.assert_frozen()
        selection = self.persisted_selection()
        self.res.check()  # Includes freeze/state hashing and the saved selection readback.
        self.gate = _test_gate(self.recipe, self.res, selection=selection)
        self.testing(selection)

    def score_columns(self, task: Any, batch: PairBatch, *, phase: str) -> tuple[Any, Any]:
        scores, columns = {}, {}
        for expert in EXPERTS:
            self.summary['location'] = dict(phase=phase + '-score', task=task.cipher, expert=expert)

            def at_row(row: int) -> None:
                self.summary['location']['start_row'] = row

            scores[expert], columns[expert] = score(task, batch,
                cast(Runtime, self.runtimes[expert]), self.recipe.training.eval_batch_groups,
                self.res, at_row)
            if not _valid_score(scores[expert], batch.groups):
                raise ValueError('EXPERTS_SCORE_INCOMPLETE')
        return scores, columns

    def testing(self, selection: dict[str, Any]) -> None:
        assert self.gate is not None
        matrix, panels = {}, {}
        for task in self.recipe.tasks:
            self.suffix()
            self.summary['location'] = dict(phase='test-generate', task=task.cipher)
            self.snapshot()

            def progress(chunks: int) -> None:
                self.summary['location']['chunks_completed'] = chunks
                if chunks % 64 == 0:
                    self.snapshot()

            batch = self.gate.test(task, progress)
            matrix[task.cipher], logits = self.score_columns(task, batch, phase='test')
            self.assert_frozen()
            self.summary['location'] = dict(phase='test-save', task=task.cipher)
            self.check_source()
            self.snapshot()
            raw = encode_test(batch, task, self.recipe, self.source, logits=logits,
                              selection=selection)
            self.res.check()
            ref = self.store.write_dataset('test-' + task.cipher, raw)
            self.registered(ref, f'dataset/test-{task.cipher}.npz', raw)
            panels[task.cipher] = dict(origin='fresh', ref=ref, bytes=len(raw),
                sha256=sha256(raw).hexdigest(), digest=batch.digest, groups=batch.groups,
                namespace=batch.namespace)
            del batch, logits, raw
        if canonical(selection) != canonical(self.summary['selection']):
            raise ValueError('EXPERTS_SELECTION_CHANGED')
        self.audit(self.totals['optimizer_updates'], self.totals['forward_rows'],
                   self.totals['real_blocks'])
        self.assert_frozen()
        self.summary['location'] = dict(phase='final-artifact-verify')
        self.snapshot()
        self.verify_artifacts(panels)
        self.check_source()
        results = _policy_results(matrix, selection['policies'])
        # Keep the candidate comparison private through all remaining phase,
        # byte, source and budget barriers. Only a successful terminal may publish it.
        self.test_result = dict(matrix=matrix, panels=panels, results=results)


def execute(recipe: ExpertsRecipe, store: RunStore, res: Resources, *,
            launch: dict[str, str]) -> None:
    official(recipe, store._run_id)
    summary: dict[str, Any] = dict(experts_schema=1, method=recipe.method, backend_identity=BACKEND,
        synthetic=False, scientific_validation=False, launch=launch,
        location=dict(phase='experts-entry'), models={}, pools={}, pending=[], batch_refs=[],
        fits=[], calibration=None, selection=None, criteria=None, test=None, reason=None,
        historical_costs=None,
        postprocess_budget=None, router=dict(status='NOT_REACHED', curve=[], final=None,
            persisted_reload=None, updates=dict(attempted=0, completed=0), construction=dict(
                model=dict(attempted=0, completed=0), optimizer=dict(attempted=0, completed=0))),
        test_protocol=dict(source='fresh-late-factory', namespace=recipe.namespace,
                           prior_test_reuse=False, scores_each=3, policies_reuse_columns=True),
        progress=dict(scope='CURRENT'))
    store._failure_evidence_key = 'progress'
    run = _Run(recipe, store, res, summary)
    status = 'FAILED'
    try:
        run.run()
        run.check_source()
        assert run.test_result is not None
        summary['test'] = run.test_result
        summary['criteria'] = _criteria(summary['selection']['dev'], run.test_result['results'])
        status, summary['reason'] = 'SUCCEEDED', 'COMPLETE'
    except ArtifactError:
        return  # RunStore alone owns the bounded storage failure seal.
    except _SavedArtifactInvalid:
        summary['reason'] = 'SAVED_ARTIFACT_INTEGRITY_FAILED'
    except PoolSourceError:
        summary['reason'] = 'POOL_SOURCE_INVALID'
    except (ResourceStop, Stopped, KeyboardInterrupt) as error:
        status = 'STOPPED'
        summary['reason'] = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else error.reason
    except Exception:
        summary['reason'] = 'EXECUTION_FAILED'
    if status != 'SUCCEEDED':
        summary['test'] = None  # Keep opaque/paid partial work, not a COMPLETE comparison.
        if summary['criteria'] is not None:
            summary['criteria']['test_trend'] = None
    run.progress()
    try:
        _encode(summary)
    except ArtifactError:
        summary = deepcopy(cast(dict[str, Any], store._record['summary']))
        summary['progress']['scope'] = 'LAST_COMMITTED_BEFORE_INVALID'
        status, summary['reason'] = 'FAILED', 'EXPERTS_SUMMARY_INVALID'
    if status == 'SUCCEEDED':
        try:
            res.check()  # Includes the last public-summary encoding cost.
        except Stopped as error:
            status, summary['reason'] = 'STOPPED', error.reason
            summary['test'] = None
            summary['criteria']['test_trend'] = None
            run.progress()
    try:
        store.finalize(dict(status=status, summary=summary, counts=res.snapshot()))
    except ArtifactError:
        return
