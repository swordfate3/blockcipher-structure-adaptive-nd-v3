"""Native ARX six-fit owner. No cipher arithmetic, model features or rendering here."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from typing import Any, cast

import numpy as np

from cipher_lab.artifacts import (
    ArtifactError,
    RunStore,
    _decode,
    _encode,
    _location,
    _stream,
    _validate,
)
from cipher_lab.execution import Stopped
from cipher_lab.representations.arx import Cipher, Mode, build_wiring, wiring_identity

from .arx_config import ArxRecipe, ArxTask, estimate, learning_rate, validate
from .arx_data import (
    ArxBatch,
    ArxProvider,
    ArxReplay,
    FreshTests,
    encode_panel,
    fit_ids,
    graph_sha,
    panel_metadata,
    validate_selection,
)
from .arx_runtime import ArxRuntime
from .config import canonical
from .contracts import MAX_CHECKPOINT
from .resources import Resources, ResourceStop
from .scoring import paired_scores, score_logits
from .source import no_reparse


def _provider(recipe: ArxRecipe, res: Resources) -> ArxProvider:
    from secrets import token_bytes

    from cipher_lab.ciphers import cham, lea, speck64

    return ArxProvider(recipe, dict(SPECK=speck64.encrypt_word_rows,
        LEA=lea.encrypt_word_rows, CHAM=cham.encrypt_word_rows), token_bytes, res)


def _test_gate(recipe: ArxRecipe, res: Resources, *, selection: dict[str, Any]) -> FreshTests:
    # No TEST private capability exists before this factory call.
    from secrets import token_bytes

    from cipher_lab.ciphers import cham, lea, speck64

    return FreshTests(recipe, dict(SPECK=speck64.encrypt_word_rows,
        LEA=lea.encrypt_word_rows, CHAM=cham.encrypt_word_rows), token_bytes, res,
        selection=selection)


class _Run:
    def __init__(self, recipe: ArxRecipe, store: RunStore, res: Resources,
                 summary: dict[str, Any], launch: dict[str, str]) -> None:
        self.recipe, self.store, self.res, self.summary = recipe, store, res, summary
        self.launch = deepcopy(launch)
        self.source = store.source_snapshot()
        self.runtimes: dict[str, ArxRuntime] = {}
        self.owner_dirs = set(store._dirs)
        self.panel_records: list[dict[str, Any]] = []

    def check(self) -> None:
        self.res.check()
        if self.store.current_source_identity() != self.source:
            raise ResourceStop('SOURCE_CHANGED')
        self.store._running()
        self.store._target(self.store._data / 'run.json')
        if (self.store._run_id != self.recipe.run_id
                or not self.owner_dirs <= self.store._dirs):
            raise ValueError('ARX_OWNER_CHANGED')
        for rt in self.runtimes.values():
            if rt._frozen is not None:
                rt.assert_frozen()
        self.res.check()

    def progress(self) -> dict[str, Any]:
        return deepcopy(dict(location=self.summary['location'], pending=self.summary['pending'],
            test=self.summary['test'], prediction_refs=self.summary['prediction_refs'],
            last_prediction=self.summary.get('last_prediction'),
            fits=[{k: row[k] for k in ('id', 'status', 'curves', 'updates')}
                  for row in self.summary['fits']]))

    def snapshot(self) -> None:
        # Storage failures retain a bounded committed public prefix, never proposed work.
        self.summary['progress'] = self.progress()
        self.store.write_snapshot(dict(recipe=self.recipe.to_dict(),
            policy=dict(asdict(self.recipe.resources), request=self.launch),
            summary=self.summary, counts=self.res.snapshot()))

    def registered(self, ref: str, expected: str, raw: bytes) -> dict[str, Any]:
        meta = dict(kind=expected.split('/')[0], bytes=len(raw), sha256=sha256(raw).hexdigest())
        artifacts = cast(dict[str, Any], self.store._record['artifacts'])
        if ref != expected or artifacts.get(ref) != meta:
            raise ValueError('ARX_ARTIFACT_REGISTRATION')
        actual = _stream(no_reparse(_location(self.store._root, self.recipe.run_id, ref)),
                         meta, collect=True)
        if actual != raw:
            raise ValueError('ARX_ARTIFACT_BYTES')
        return dict(ref=ref, **meta)

    def save_panel(self, panel: ArxBatch) -> None:
        self.check()
        meta = panel_metadata(panel, self.recipe, self.source)
        raw = encode_panel(panel, meta)
        name = f'{panel.task.cipher}-{panel.split}'
        self.snapshot()  # Publish completed sampling before a disk write can seal the owner.
        ref = self.store.write_dataset(name, raw)
        record = self.registered(ref, f'dataset/{name}.npz', raw)
        self.panel_records.append(dict(record, metadata=meta))
        self.summary['panels'] = deepcopy(self.panel_records)
        self.snapshot()

    def predict(self, rt: ArxRuntime, panel: ArxBatch, *, phase: str, fit: str) -> Any:
        pieces = []
        for start in range(0, panel.groups, self.recipe.training.eval_batch_groups):
            self.check()
            stop = min(start+self.recipe.training.eval_batch_groups, panel.groups)
            part = panel.slice(start, stop)
            x, _ = rt.prepare(part)
            pending = dict(phase=phase, fit=fit, start=start, rows=part.groups)
            self.summary['pending'].append(pending)
            self.res.reserve('forward_rows', part.groups)
            before = rt.last_completed_prediction
            try:
                value = rt.predict(x)
            finally:
                completed = rt.last_completed_prediction - before
                if completed not in (0, part.groups):
                    raise ValueError('ARX_PREDICTION_COMPLETION')
                if completed:
                    self.res.complete('forward_rows', completed)
                    self.summary['pending'].remove(pending)
            value = np.asarray(value, dtype=np.float64)
            if value.shape != (part.groups, 1) or not np.isfinite(value).all():
                raise ValueError('ARX_PREDICTION_INVALID')
            pieces.append(value)
            # Retain completed TEST chunks, even if the next prediction fails.
            if phase == 'test':
                self.summary['last_prediction'] = dict(fit=fit, start=start,
                    rows=part.groups, status='COMPLETED_NOT_YET_SAVED')
                self.snapshot()
                name = f'prediction-{fit}-{start}'
                ref = self.store.write_payload(name, dict(start=start, logits=value.tolist(),
                    labels=part.labels.tolist(), panel_digest=panel.digest()))
                self.summary['prediction_refs'].append(ref)
                self.summary['last_prediction']['status'] = 'SAVED'
            self.snapshot()
            self.check()
        return np.concatenate(pieces)

    def fit(self, task: ArxTask, mode: str, train: ArxBatch, dev: ArxBatch) -> None:
        self.check()
        meter, limits = self.res.meter, self.recipe.resources
        counts = self.res.snapshot()
        deadline = datetime.fromisoformat(meter._policy.deadline_utc)
        remaining = min(meter._policy.wall_seconds - float(counts['wall_elapsed_seconds']),
                        (deadline - meter._clocks.utc()).total_seconds())
        cpu = meter._policy.cpu_seconds - float(counts['cpu_elapsed_seconds'])
        if remaining <= 0:
            raise Stopped('WALL_LIMIT')
        if cpu <= 0:
            raise Stopped('CPU_LIMIT')
        budget = meter.cumulative_budget(wall_seconds=min(limits.fit_wall_seconds, remaining),
                                         cpu_seconds=cpu)
        fit = f'{task.cipher}-{mode}'
        row = next(f for f in self.summary['fits'] if f['id'] == fit)
        row['status'] = 'RUNNING'
        row['budget'] = dict(effective_wall_seconds=min(limits.fit_wall_seconds, remaining),
            remaining_global_wall_seconds=remaining, cooperative=True)
        self.summary['location'] = dict(phase='fit', fit=fit)
        with budget:
            rt = ArxRuntime(self.recipe, task, mode, self.launch['device'], self.check)
            self.runtimes[fit] = rt
            replay = ArxReplay(train, self.recipe.seeds.shuffle)
            for epoch in range(self.recipe.training.epochs):
                ordered = replay.epoch(epoch, self.recipe.training.batch_groups)
                curve: dict[str, Any] = dict(epoch=epoch+1, panel_digest=ordered.panel_digest,
                    input_digest=ordered.input_digest, order_digest=ordered.order_digest,
                    batch_size=ordered.batch_size,
                    train=dict(completed=0, loss_sum=0., unknown_losses=0,
                               first_lr=None, last_lr=None, last_bce=None), dev=None)
                row['curves'].append(curve)
                for batch in ordered:
                    self.check()
                    x, y = rt.prepare(batch)
                    u = rt.last_completed_update[0]
                    lr = learning_rate(self.recipe, u)
                    work = dict(phase='train', fit=fit, epoch=epoch+1, update=u, rows=batch.groups)
                    self.summary['pending'].append(work)
                    self.res.reserve('optimizer_updates', 1)
                    row['updates']['attempted'] += 1
                    try:
                        rt.update(x, y, lr, self.res)
                    finally:
                        done, loss = rt.last_completed_update
                        if done not in (u, u+1):
                            raise ValueError('ARX_UPDATE_COMPLETION')
                        if done == u+1:
                            self.res.complete('optimizer_updates', 1)
                            row['updates']['completed'] += 1
                            online = curve['train']
                            online['completed'] += 1
                            online['unknown_losses'] += int(loss is None)
                            if loss is not None:
                                online['loss_sum'] += loss
                            if online['first_lr'] is None:
                                online['first_lr'] = lr
                            online.update(last_lr=lr, last_bce=loss)
                            self.summary['pending'].remove(work)
                    self.snapshot()
                    self.check()
                if curve['train']['completed'] != self.recipe.training.batches_per_epoch:
                    raise ValueError('ARX_EPOCH_UPDATES')
                self.summary['location'] = dict(phase='dev', fit=fit, epoch=epoch+1)
                logits = self.predict(rt, dev, phase='dev', fit=fit)
                scores = score_logits(logits, dev.labels)
                curve['dev'] = scores
                self.snapshot()
                best = row['best']
                if best is None or scores['bce'] < best['metadata']['dev_bce']:
                    metadata = dict(schema=1, method=self.recipe.method, run_id=self.recipe.run_id,
                        namespace=self.recipe.namespace, recipe=self.recipe.to_dict(),
                        source=self.source, task=task.to_dict(), mode=mode,
                        graph_sha256=graph_sha(task, mode),
                        panels=dict(train=train.digest(), dev=dev.digest()),
                        epoch=epoch+1, dev_bce=scores['bce'])
                    raw = rt.checkpoint(metadata)
                    ref = self.store.write_model(f'{fit}-best', raw, replace=best is not None)
                    record = self.registered(ref, f'model/{fit}-best.pt', raw)
                    # Commit selection only after bytes AND registration/readback succeeded.
                    row['best'] = dict(record, metadata=metadata)
                    self.snapshot()
            best = row['best']
            self.summary['location'] = dict(phase='best-live-reload', fit=fit)
            self.snapshot()
            raw = self.store.read_model(best['ref'], best['sha256'], MAX_CHECKPOINT)
            proof = rt.reload_live(raw, best['metadata'])
            frozen = rt.freeze()
            if proof['state_sha256'] != frozen['state_sha256']:
                raise ValueError('ARX_FREEZE_PROOF')
            row['proof'] = {k: v for k, v in frozen.items() if k != 'metadata'}
            row['status'] = 'COMPLETED'
            self.snapshot()
        row['budget'].update(budget.snapshot())
        self.check()

    def barrier(self) -> dict[str, Any]:
        self.check()
        fits = []
        for row, (task, mode) in zip(self.summary['fits'],
                ((t, m) for t in self.recipe.tasks for m in self.recipe.modes), strict=True):
            best, proof = row['best'], row['proof']
            rt = self.runtimes[row['id']]
            rt.assert_frozen()
            live_proof = rt.freeze()
            if (row['status'] != 'COMPLETED' or live_proof['metadata'] != best['metadata']
                    or best['metadata']['graph_sha256'] != graph_sha(task, mode)
                    or proof['checkpoint_sha256'] != best['sha256']
                    or {k: v for k, v in live_proof.items() if k != 'metadata'} != proof):
                raise ValueError('ARX_SELECTION_PROOF')
            raw = self.store.read_model(best['ref'], best['sha256'], MAX_CHECKPOINT)
            self.registered(best['ref'], f"model/{row['id']}-best.pt", raw)
            fits.append(dict(id=row['id'], task=task.to_dict(), mode=mode,
                graph_sha256=graph_sha(task, mode), checkpoint_sha256=best['sha256'],
                state_sha256=proof['state_sha256'], reloaded=True, frozen=True, eval=True))
        selection = dict(schema=1, recipe=self.recipe.to_dict(), fits=fits)
        validate_selection(self.recipe, selection)
        self.summary['selection'] = selection
        self.summary['location'] = dict(phase='test-gate')
        self.snapshot()
        # Check persisted ownership, all registered bytes and live states AFTER commit.
        self.check()
        store = self.store
        path = no_reparse(store._data / 'run.json')
        raw = _stream(path, dict(bytes=len(_encode(store._record)), sha256=store._files[path]),
                      collect=True)
        saved = _validate(_decode(raw), self.recipe.run_id)
        if (saved != store._record or saved['status'] != 'RUNNING'
                or saved['source'] != self.source
                or canonical(saved['recipe']) != canonical(self.recipe.to_dict())
                or canonical(saved['summary']) != canonical(self.summary)
                or cast(dict[str, Any], saved['summary'])['selection'] != selection
                or cast(dict[str, Any], saved['policy'])['request'] != self.launch):
            raise ValueError('ARX_PERSISTED_SELECTION')
        for ref, meta in cast(dict[str, Any], saved['artifacts']).items():
            _stream(no_reparse(_location(store._root, self.recipe.run_id, ref)), meta)
        for row in self.summary['fits']:
            best = row['best']
            raw = self.store.read_model(best['ref'], best['sha256'], MAX_CHECKPOINT)
            self.registered(best['ref'], f"model/{row['id']}-best.pt", raw)
            runtime = self.runtimes[row['id']]
            runtime.assert_frozen()
            live_proof = runtime.freeze()
            if (live_proof['metadata'] != best['metadata']
                    or {k: v for k, v in live_proof.items() if k != 'metadata'} != row['proof']):
                raise ValueError('ARX_PERSISTED_BEST_CHANGED')
        self.check()
        return deepcopy(selection)


def execute(recipe: ArxRecipe, store: RunStore, res: Resources, *,
            launch: dict[str, str]) -> dict[str, Any]:
    """Manual geometry is injectable here; production admission belongs to application."""
    validate(recipe)
    summary: dict[str, Any] = dict(method=recipe.method, scientific_validation=False,
        fits=[dict(id=fit, status='NOT_STARTED', curves=[], best=None, proof=None,
                   updates=dict(attempted=0, completed=0)) for fit in fit_ids(recipe)],
        location=dict(phase='source'), panels=[], pending=[], test={}, prediction_refs=[],
        selection=None, wiring={}, reason=None, planned_costs=estimate(recipe),
        task_rounds={t.cipher: t.rounds for t in recipe.tasks},
        limits_note='cooperative checks, not an OS hard deadline; equal blocks != equal compute')
    status = 'FAILED'
    run = _Run(recipe, store, res, summary, launch)
    store._failure_evidence_key = 'progress'
    try:
        if store._run_id != recipe.run_id or 'device' not in launch:
            raise ValueError('ARX_OWNER_IDENTITY')
        run.check()
        summary['wiring'] = {f'{t.cipher}-{m}': wiring_identity(build_wiring(
            cast(Cipher, t.cipher), t.rounds, cast(Mode, m)))
            for t in recipe.tasks for m in recipe.modes}
        run.snapshot()
        provider = _provider(recipe, res)
        tr = recipe.training
        for task in recipe.tasks:
            summary['location'] = dict(phase='panels', task=task.cipher)
            train = provider.panel(task, 'train', tr.batch_groups*tr.batches_per_epoch)
            run.save_panel(train)
            dev = provider.panel(task, 'dev', tr.dev_groups)
            run.save_panel(dev)
            for mode in recipe.modes:
                run.fit(task, mode, train, dev)
        selection = run.barrier()
        gate = _test_gate(recipe, res, selection=selection)
        for task in recipe.tasks:
            run.check()
            summary['location'] = dict(phase='test', task=task.cipher)
            panel = gate.panel(task)
            run.save_panel(panel)
            logits = {mode: run.predict(run.runtimes[f'{task.cipher}-{mode}'], panel,
                phase='test', fit=f'{task.cipher}-{mode}') for mode in recipe.modes}
            summary['test'][task.cipher] = paired_scores(
                logits['generic'], logits['wired'], panel.labels)
            run.snapshot()
        run.check()
        counts, totals = res.snapshot(), estimate(recipe)
        for kind in ('optimizer_updates', 'forward_rows', 'real_blocks'):
            if any(counts[f'{state}_{kind}'] != totals[kind]
                   for state in ('attempted', 'completed')):
                raise ValueError('ARX_COUNT_MISMATCH')
        if (counts['attempted_null_words'] != 0 or counts['completed_null_words'] != 0
                or summary['pending']):
            raise ValueError('ARX_COUNT_MISMATCH')
        summary['location'] = dict(phase='complete')
        status = 'SUCCEEDED'
    except (Stopped, ResourceStop) as error:
        status, summary['reason'] = 'STOPPED', error.reason
    except KeyboardInterrupt:
        status, summary['reason'] = 'STOPPED', 'INTERRUPTED'
    except ArtifactError:
        summary['reason'] = 'ARX_ARTIFACT_INTEGRITY_FAILED'
    except Exception:
        summary['reason'] = 'ARX_EXECUTION_FAILED'
    except BaseException:
        status, summary['reason'] = 'STOPPED', 'INTERRUPTED'
    finally:
        # No retries or second seal. A storage-owned terminal must remain authoritative.
        for row in summary['fits']:
            if row['status'] == 'RUNNING':
                row['status'] = status if status != 'SUCCEEDED' else 'FAILED'
        summary['progress'] = run.progress()
        if not store._sealed:
            try:
                run.snapshot()
                store.finalize(dict(status=status, summary=summary, counts=res.snapshot()))
            except Exception:
                status = 'FAILED'
        else:
            status = str(store._record['status'])
        if not store._sealed or store._frozen_sha is None:
            status = 'UNKNOWN'
    return dict(status=status, summary=summary)
