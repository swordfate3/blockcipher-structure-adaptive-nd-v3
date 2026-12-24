"""Fixed M then ResNet scratch fits, reusing the shared train_stage and score."""
from __future__ import annotations

import math
from copy import deepcopy
from hashlib import sha256
from typing import Any, cast

from cipher_lab.artifacts import ArtifactError, RunStore, _encode, _location, _stream
from cipher_lab.execution import Stopped

from ..config import canonical
from ..contracts import MAX_CHECKPOINT
from ..four_single.config import PROGRESS_CHUNKS, SLOT
from ..four_single.training import StageHooks, score, train_stage
from ..layout_probe.reuse import PoolSourceError
from ..resources import Resources, ResourceStop
from ..single_train.config import BACKEND
from ..source import no_reparse
from .config import ARMS, FIT_SECONDS, SLOTS, CompareRecipe, estimate, fit_recipe, official
from .data import SharedTest, encode_test, fit_reader, require_complete
from .runtime import CompareRuntime


def _test_gate(recipe: CompareRecipe, res: Resources) -> SharedTest:
    from secrets import token_bytes

    from cipher_lab.ciphers import speck64

    return SharedTest(recipe, speck64.encrypt_many, token_bytes, res)


def _valid_score(scores: dict[str, Any], groups: int) -> bool:
    bce: Any = scores.get('bce')
    acc: Any = scores.get('accuracy')
    return (type(scores.get('groups')) is int and scores['groups'] == groups
        and type(bce) in (int, float) and math.isfinite(bce) and bce >= 0
        and type(acc) in (int, float) and math.isfinite(acc) and 0 <= acc <= 1)


class _SummaryInvalid(ValueError):
    pass


class _SavedArtifactInvalid(ValueError):
    pass


class _Run:
    def __init__(self, recipe: CompareRecipe, store: RunStore, res: Resources,
                 summary: dict[str, Any]) -> None:
        self.recipe, self.store, self.res, self.summary = recipe, store, res, summary
        self.source = store.source_snapshot()
        self.runtimes: dict[str, CompareRuntime] = {}
        self.gate: SharedTest | None = None

    def progress(self) -> None:
        pending = self.summary['pending']
        self.summary['progress'].update(location=self.summary['location'],
            pending_count=len(pending),
            last_batch=dict(pending[-1]) if pending else None,
            test_gate_consumed=self.gate.consumed if self.gate is not None else False,
            # Only bounded public fit evidence, never optimizer state or a ledger copy.
            fits=[deepcopy({key: fit[key] for key in (
                'arm', 'slot', 'status', 'completed_dev_epochs', 'curves', 'updates',
                'best', 'persisted_reload', 'work', 'budget', 'construction') if key in fit})
                for fit in self.summary['fits']])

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
        self.progress()
        try:
            _encode(self.summary)
            if len(_encode({'progress': self.summary['progress']})) > 128 * 1024:
                raise _SummaryInvalid('COMPARE_SUMMARY_INVALID')
        except ArtifactError:
            # Invalid in-memory evidence is not an owner storage seal.
            raise _SummaryInvalid('COMPARE_SUMMARY_INVALID') from None
        self.res.check()
        self.store.write_snapshot(dict(summary=self.summary, counts=self.res.snapshot()))
        self.res.check()

    def audit(self, updates: int, forwards: int, blocks: int = 0) -> None:
        self.res.check()
        counts = self.res.snapshot()
        expected = dict(optimizer_updates=updates, forward_rows=forwards,
                        real_blocks=blocks, null_words=0)
        if any(counts[f'{kind}_{unit}'] != n for unit, n in expected.items()
               for kind in ('attempted', 'completed')):
            raise ValueError('COMPARE_COUNT_MISMATCH')

    def registered(self, ref: str, expected: str, raw: bytes) -> None:
        artifacts = cast(dict[str, Any], self.store._record['artifacts'])
        if (ref != expected or artifacts.get(ref) != dict(kind=expected.split('/')[0],
                bytes=len(raw), sha256=sha256(raw).hexdigest())):
            raise ValueError('COMPARE_ARTIFACT_REGISTRATION')

    def verify_artifacts(self, *, test: dict[str, Any] | None = None) -> None:
        """Opaque byte checks at the two barriers, not a cross-file transaction."""
        self.res.check()
        totals = estimate(self.recipe)
        try:
            artifacts = cast(dict[str, Any], self.store._record['artifacts'])
            expected = set(self.summary['batch_refs'])
            for fit in self.summary['fits']:
                best = fit['best']
                expected.add(best['ref'])
                if artifacts.get(best['ref']) != dict(kind='model', bytes=best['bytes'],
                                                       sha256=best['sha256']):
                    raise _SavedArtifactInvalid
            if test is not None:
                expected.add(test['ref'])
                if artifacts.get(test['ref']) != dict(kind='dataset', bytes=test['bytes'],
                                                       sha256=test['sha256']):
                    raise _SavedArtifactInvalid
            if (set(artifacts) != expected or len(artifacts) > totals['expected_payloads']
                    or any(type(meta['bytes']) is not int or meta['bytes'] < 0
                           for meta in artifacts.values())
                    or sum(meta['bytes'] for meta in artifacts.values())
                    > totals['artifact_peak_bound_bytes']):
                raise _SavedArtifactInvalid
            for ref, metadata in artifacts.items():
                self.res.check()
                _stream(no_reparse(_location(self.store._root, self.recipe.run_id, ref)),
                        metadata, collect=False)
                self.res.check()
        except (ArtifactError, OSError, ValueError, KeyError, TypeError):
            # These read-only helpers do not seal RunStore. Convert to a business
            # failure so execute finalizes FAILED rather than returning RUNNING.
            raise _SavedArtifactInvalid('SAVED_ARTIFACT_INTEGRITY_FAILED') from None

    def run(self) -> None:
        totals = estimate(self.recipe)
        self.snapshot()
        if totals['artifact_peak_bound_bytes'] > self.recipe.resources.artifact_bytes:
            raise ValueError('COMPARE_ARTIFACT_BOUND')
        self.audit(0, 0)
        try:
            for arm, slot in zip(ARMS, SLOTS, strict=True):
                self.fit(arm, slot)
            self.reload_and_test()
        finally:
            for runtime in self.runtimes.values():
                runtime.release()

    def fit(self, arm: str, slot: str) -> None:
        self.check_source()
        start = self.res.snapshot()
        state: dict[str, Any] = dict(arm=arm, slot=slot, status='STARTED', completed_dev_epochs=0,
            curves=[], best=None, persisted_reload=None, updates=dict(attempted=0, completed=0),
            construction=dict(model=dict(attempted=0, completed=0),
                              optimizer=dict(attempted=0, completed=0)),
            start_counts=start, end_counts=None, budget=None, optimizer=None)
        self.summary['fits'].append(state)
        budget = self.res.meter.cumulative_budget(wall_seconds=FIT_SECONDS,
            cpu_seconds=self.recipe.resources.cpu_seconds)
        try:
            with budget:
                self._fit(arm, slot, state)
            # Mark complete only AFTER the fit budget's closing check.
            state['status'] = 'COMPLETE'
        except (Stopped, ResourceStop, KeyboardInterrupt):
            state['status'] = 'STOPPED'
            raise
        except Exception:
            state['status'] = 'FAILED'
            raise
        finally:
            state['end_counts'] = self.res.snapshot()
            state['work'] = {f'{kind}_{unit}': state['end_counts'][f'{kind}_{unit}']
                            - start[f'{kind}_{unit}']
                            for kind in ('attempted', 'completed')
                            for unit in ('optimizer_updates', 'forward_rows')}
            state['budget'] = budget.snapshot()
        self.snapshot()

    def _fit(self, arm: str, slot: str, state: dict[str, Any]) -> None:
        view = fit_recipe(self.recipe, arm)
        tr, task = view.training, view.tasks[0]
        cipher = task.cipher
        base = state['start_counts']['completed_optimizer_updates']
        forward_base = state['start_counts']['completed_forward_rows']

        def location(loc: dict[str, Any]) -> dict[str, Any]:
            here = dict(loc, arm=arm)
            self.summary['location'] = here
            return here

        location(dict(phase='pool-source-verify'))
        self.check_source()
        self.snapshot()
        reader = fit_reader(view, self.res.check)
        try:
            def visit(part: str) -> None:
                location(dict(phase='pool-source-verify', part=part))

            dev, pools = reader.bind(visit)
            if (set(dev) != {cipher} or (dev[cipher].split, dev[cipher].index,
                    dev[cipher].namespace, dev[cipher].groups) != (
                        'dev', 0, view.namespace, tr.dev_groups)):
                raise ValueError('COMPARE_DEV_BINDING')
            if not self.summary['pools']:
                self.summary['pools'] = deepcopy(pools)
            elif canonical(pools) != canonical(self.summary['pools']):
                raise ValueError('COMPARE_POOL_BINDING')
            self.audit(base, forward_base)
            location(dict(phase='construction'))
            self.snapshot()
            runtime = CompareRuntime(self.recipe, arm, self.res.check,
                                     construction=state['construction'])
            self.runtimes[arm] = runtime
            state['optimizer'] = runtime.optimizer_evidence()
            models = runtime.metadata()
            if set(models) != {SLOT}:
                raise ValueError('COMPARE_MODEL_BINDING')
            self.summary['models'][arm] = models[SLOT]
            reader.activate()
            state['status'] = 'TRAINING'
            local = dict(pending=self.summary['pending'],
                         updates={cipher: state['updates']}, curves=[])
            pending, refs = self.summary['pending'], self.summary['batch_refs']

            def flush() -> None:
                if pending:
                    self.check_source()
                    self.snapshot()
                    refs.append(self.store.write_payload(f'batches-{len(refs):04d}', pending))
                    pending.clear()
                    self.snapshot()

            def at_row(row: int) -> None:
                self.summary['location']['start_row'] = row

            def after_epoch(epoch: int, value: float, observation: dict[str, Any],
                            consumed: int) -> None:
                self.check_source()
                self.audit(base + consumed,
                    forward_base + consumed * tr.batch_groups + epoch * tr.dev_groups)
                point = local['curves'].pop()
                if (epoch != state['completed_dev_epochs'] + 1
                        or consumed != epoch * tr.batches_per_epoch
                        or state['updates'] != dict(attempted=consumed, completed=consumed)
                        or not _valid_score(point['dev'][cipher], tr.dev_groups)
                        or value != point['dev'][cipher]['bce']
                        or not math.isfinite(point['train_bce'][cipher])
                        or point['train_bce'][cipher] < 0):
                    raise ValueError('COMPARE_DEV_INCOMPLETE')
                state['curves'].append(dict(point, local_updates=consumed,
                                            global_updates=base + consumed))
                state['completed_dev_epochs'] = epoch
                best = state['best']
                self.snapshot()
                if best is None or value < best['dev_bce']:
                    location(dict(phase='best-save', epoch=epoch))
                    self.check_source()
                    raw = runtime.checkpoint(SLOT, runtime.checkpoint_identity(self.source, pools,
                        epoch=epoch, score=value))
                    if not 0 < len(raw) <= MAX_CHECKPOINT:
                        raise ValueError('COMPARE_CHECKPOINT_SIZE')
                    # Invalidate the old pointer durably before replacing its bytes.
                    state['best'] = None
                    self.snapshot()
                    ref = self.store.write_model(slot, raw, replace=best is not None)
                    self.registered(ref, f'model/{slot}.pt', raw)
                    self.check_source()
                    state['best'] = dict(slot=slot, ref=ref, bytes=len(raw),
                        sha256=sha256(raw).hexdigest(), epoch=epoch, dev_bce=value,
                        local_updates=consumed, global_updates=base + consumed)
                    self.snapshot()

            runtime.observation()
            completed = train_stage(view, reader, runtime, self.res, local, dev,
                StageHooks(self.check_source, self.snapshot, flush, location, at_row,
                           runtime.observation, after_epoch))
            if (completed != tr.epochs or state['completed_dev_epochs'] != tr.epochs
                    or state['best'] is None or pending):
                raise ValueError('COMPARE_FIT_INCOMPLETE')
        finally:
            reader.release_train()

    def reload_and_test(self) -> None:
        recipe, tr = self.recipe, self.recipe.training
        totals = estimate(recipe)
        updates, forwards = totals['optimizer_updates'], totals['train_rows'] + totals['dev_rows']
        self.audit(updates, forwards)
        reloads = {}
        for arm, state in zip(ARMS, self.summary['fits'], strict=True):
            if (state['status'] != 'COMPLETE' or state['completed_dev_epochs'] != tr.epochs
                    or len(state['curves']) != tr.epochs or state['best'] is None):
                raise ValueError('COMPARE_FIT_INCOMPLETE')
            self.summary['location'] = dict(phase='persisted-best-live-reload', arm=arm)
            self.check_source()
            self.snapshot()
            best, runtime = state['best'], self.runtimes[arm]
            raw = self.store.read_model(best['ref'], best['sha256'], MAX_CHECKPOINT)
            if len(raw) != best['bytes']:
                raise ValueError('COMPARE_BEST_BYTES')
            proof = runtime.reload_live(raw, runtime.checkpoint_identity(
                self.source, self.summary['pools'], epoch=best['epoch'], score=best['dev_bce']))
            reloads[arm] = state['persisted_reload'] = dict(proof, ref=best['ref'])
            self.check_source()
            self.snapshot()
        require_complete(recipe, self.summary['fits'], reloads)
        self.summary['location'] = dict(phase='pre-test-artifact-verify')
        self.verify_artifacts()
        self.check_source()
        self.summary['location'] = dict(phase='test-generate', chunks_completed=0)
        self.snapshot()
        self.gate = _test_gate(recipe, self.res)

        def progress(chunks: int) -> None:
            self.summary['location']['chunks_completed'] = chunks
            if chunks % PROGRESS_CHUNKS == 0:
                self.snapshot()

        panel = self.gate.test(self.summary['fits'], reloads, progress)
        if (panel.split, panel.index, panel.namespace, panel.groups) != (
                'test', 0, recipe.namespace, tr.test_groups):
            raise ValueError('COMPARE_TEST_IDENTITY')
        self.audit(updates, forwards, totals['real_blocks'])
        scores, logits = {}, {}
        for arm in ARMS:
            self.summary['location'] = dict(phase='test-score', arm=arm)

            def at_row(start: int) -> None:
                self.summary['location']['start_row'] = start

            scores[arm], logits[arm] = score(recipe.tasks[0], panel, self.runtimes[arm],
                tr.eval_batch_groups, self.res, at_row)
            if not _valid_score(scores[arm], tr.test_groups):
                raise ValueError('COMPARE_TEST_INCOMPLETE')
        self.audit(updates, totals['forward_rows'], totals['real_blocks'])
        self.summary['location'] = dict(phase='test-save')
        self.check_source()
        self.snapshot()
        raw = encode_test(panel, recipe, self.source, logits=logits, best=reloads)
        self.res.check()
        ref = self.store.write_dataset('test-shared-SPECK', raw)
        self.registered(ref, 'dataset/test-shared-SPECK.npz', raw)
        self.check_source()
        entry = dict(origin='fresh', ref=ref, sha256=sha256(raw).hexdigest(), bytes=len(raw),
                     digest=panel.digest, groups=panel.groups, namespace=panel.namespace)
        self.summary['location'] = dict(phase='post-test-artifact-verify')
        self.verify_artifacts(test=entry)
        self.check_source()
        self.summary['test'] = dict(scores=scores, panel=entry)
        self.snapshot()


def execute(recipe: CompareRecipe, store: RunStore, res: Resources, *,
            launch: dict[str, str]) -> None:
    official(recipe, store._run_id)
    summary: dict[str, Any] = dict(compare_schema=1, method=recipe.method, backend_identity=BACKEND,
        synthetic=False, scientific_validation=False, launch=launch,
        location=dict(phase='compare-entry'),
        models={}, pools={}, pending=[], batch_refs=[], fits=[], test=None, reason=None,
        test_protocol=dict(source='fresh', shared=True, domain='test', namespace=recipe.namespace,
                           prior_test_reuse=False), progress=dict(scope='CURRENT'))
    store._failure_evidence_key = 'progress'
    run = _Run(recipe, store, res, summary)
    status = 'FAILED'
    try:
        run.run()
        run.check_source()
        status, summary['reason'] = 'SUCCEEDED', 'COMPLETE'
    except ArtifactError:
        return  # The existing RunStore storage seal owns the failure record.
    except _SavedArtifactInvalid:
        summary['reason'] = 'SAVED_ARTIFACT_INTEGRITY_FAILED'
    except PoolSourceError:
        summary['reason'] = 'POOL_SOURCE_INVALID'
    except (ResourceStop, Stopped, KeyboardInterrupt) as error:
        status = 'STOPPED'
        summary['reason'] = 'INTERRUPTED' if isinstance(error, KeyboardInterrupt) else error.reason
    except Exception:
        summary['reason'] = 'EXECUTION_FAILED'
    run.progress()
    try:
        _encode(summary)
    except ArtifactError:
        summary = deepcopy(cast(dict[str, Any], store._record['summary']))
        summary['progress']['scope'] = 'LAST_COMMITTED_BEFORE_INVALID'
        status, summary['reason'] = 'FAILED', 'COMPARE_SUMMARY_INVALID'
    try:
        store.finalize(dict(status=status, summary=summary, counts=res.snapshot()))
    except ArtifactError:
        return
