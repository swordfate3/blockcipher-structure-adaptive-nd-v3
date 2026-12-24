"""Saved-only capability screen for the fixed three-arm SPN experiment."""
from __future__ import annotations

import html
import json
from dataclasses import asdict
from decimal import Decimal, localcontext
from hashlib import sha256
from typing import Any, cast

from .config import LOCAL_STRUCTURAL_METHOD, LOCAL_STRUCTURAL_MODES, PRESENT_TASK, SKINNY_TASK

# Percent units. Different selected historical runs and training budgets.
HISTORICAL = {
    'PRESENT': ('56.0287475586', '55.5287475586',
                'historical joint StructureCardM, 18 epochs, minimum equal-macro DEV BCE'),
    'SKINNY': ('56.1752319336', '55.6752319336',
               'historical single-task B-card, 36 epochs (BCE .6618567360832457), '
               'joint StructureCardM 55.7827%'),
}
UNKNOWN = 'UNKNOWN'


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _number(value: Any, *, probability: bool = False) -> Decimal | None:
    if type(value) not in (int, float):
        return None
    n = Decimal(str(value))
    return n if n.is_finite() and n >= 0 and (not probability or n <= 1) else None


def capability_screen(cipher: str, structural_test: dict[str, Any], legacy_dev: dict[str, Any],
                      structural_dev: dict[str, Any]) -> dict[str, str]:
    historical = cohort = UNKNOWN
    accuracy = _number(structural_test.get('accuracy'), probability=True)
    la = _number(legacy_dev.get('accuracy'), probability=True)
    ba = _number(structural_dev.get('accuracy'), probability=True)
    lb = _number(legacy_dev.get('bce'))
    bb = _number(structural_dev.get('bce'))
    with localcontext() as context:
        # Cover the finite float exponent range near the cutoffs.
        context.prec = 400
        if cipher in HISTORICAL and accuracy is not None:
            historical = 'PASS' if 100 * accuracy >= Decimal(HISTORICAL[cipher][1]) else 'FAIL'
        if la is not None and ba is not None and lb is not None and bb is not None:
            cohort = ('PASS' if ba >= la - Decimal('.005') and bb <= lb + Decimal('.005')
                      else 'FAIL')
    overall = UNKNOWN if UNKNOWN in (historical, cohort) else (
        'PASS' if historical == cohort == 'PASS' else 'FAIL')
    return dict(historical=historical, cohort=cohort, overall=overall)


def _task(recipe: dict[str, Any], summary: dict[str, Any]) -> str:
    if (recipe.get('method') != LOCAL_STRUCTURAL_METHOD
            or recipe.get('namespace') != LOCAL_STRUCTURAL_METHOD
            or summary.get('method') != LOCAL_STRUCTURAL_METHOD
            or recipe.get('modes') != list(LOCAL_STRUCTURAL_MODES)):
        return UNKNOWN
    for task in (PRESENT_TASK, SKINNY_TASK):
        expected = asdict(task) | {'difference': list(task.difference)}
        if recipe.get('tasks') == [expected] and recipe.get('ciphers') == [task.cipher]:
            return task.cipher
    return UNKNOWN


def _score(value: Any, groups: int) -> bool:
    return (isinstance(value, dict) and value.get('groups') == groups
            and _number(value.get('accuracy'), probability=True) is not None
            and _number(value.get('bce')) is not None)


def _selected(fit: dict[str, Any], epochs: int, groups: int, updates: int) -> dict[str, Any]:
    curves = fit.get('curves')
    if not isinstance(curves, list) or len(curves) != epochs:
        return {}
    scores = []
    for epoch, data in enumerate(curves, 1):
        curve = _mapping(data)
        score = _mapping(curve.get('dev'))
        train = _mapping(curve.get('train'))
        if (curve.get('epoch') != epoch or not _score(score, groups)
                or train.get('completed') != updates or train.get('unknown_losses') != 0):
            return {}
        scores.append(score)
    best = min(range(epochs), key=lambda index: scores[index]['bce'])
    return scores[best] if (fit.get('best_epoch') == best + 1
                            and fit.get('best_bce') == scores[best]['bce']) else {}


def _registered(artifacts: dict[str, Any], ref: str, kind: str, digest: Any) -> bool:
    item = _mapping(artifacts.get(ref))
    return isinstance(digest, str) and item.get('kind') == kind and item.get('sha256') == digest


def _completed(saved: dict[str, Any], cipher: str, recipe: dict[str, Any],
               summary: dict[str, Any], fits: list[Any]
               ) -> tuple[dict[str, dict[str, Any]], dict[str, Any], int, int] | None:
    if saved.get('status') != 'SUCCEEDED' or cipher not in HISTORICAL or len(fits) != 3:
        return None
    sizes = [recipe.get(key) for key in ('train', 'dev', 'test', 'epochs', 'batch', 'eval_batch')]
    if any(type(n) is not int or n <= 0 for n in sizes):
        return None
    train, dev, test, epochs, batch, eval_batch = cast(list[int], sizes)
    if train % batch:
        return None
    batches = train // batch
    updates = epochs * batches
    counts = _mapping(saved.get('counts'))
    per_task = dict(optimizer_updates=3 * updates,
                    forward_rows=3 * (epochs * (train + dev) + test), real_blocks=0, null_words=0)
    if any(counts.get(f'{phase}_{key}') != value for phase in ('attempted', 'completed')
           for key, value in per_task.items()):
        return None
    artifacts = _mapping(saved.get('artifacts'))
    panels = _mapping(_mapping(summary.get('reuse')).get('panels'))
    if not all(_registered(artifacts, f'dataset/{cipher}-{split}.npz', 'dataset',
                           _mapping(panels.get(split)).get('sha256'))
               for split in ('train', 'dev', 'test')):
        return None
    selected: dict[str, dict[str, Any]] = {}
    for mode, value in zip(LOCAL_STRUCTURAL_MODES, fits, strict=True):
        fit = _mapping(value)
        slot = f'{cipher}-{mode}-best'
        ref, digest = f'model/{slot}.pt', fit.get('sha256')
        graph = dict(_mapping(_mapping(summary.get('models')).get(slot)))
        graph_sha = graph.pop('sha256', None)
        if (fit.get('id') != slot or fit.get('mode') != mode or fit.get('ref') != ref
                or graph.get('mode') != mode or graph_sha != fit.get('graph_sha256')
                or graph_sha != sha256(json.dumps(graph, sort_keys=True, separators=(',', ':'))
                                       .encode()).hexdigest()
                or not _registered(artifacts, ref, 'model', digest)
                or fit.get('persisted_reload') != dict(ref=ref, sha256=digest,
                                                       epoch=fit.get('best_epoch'))):
            return None
        score = _selected(fit, epochs, dev, batches)
        if not score:
            return None
        selected[mode] = score
    result = _mapping(_mapping(summary.get('test')).get(cipher))
    scores, paired = _mapping(result.get('modes')), _mapping(result.get('paired'))
    if set(scores) != set(LOCAL_STRUCTURAL_MODES) or not all(
            _score(score, test) and isinstance(score.get('wilson95'), list)
            and len(score['wilson95']) == 2 for score in scores.values()):
        return None
    if set(paired) != {'B-L', 'B-C'}:
        return None
    for label, mode in (('B-L', 'legacy'), ('B-C', 'miswired')):
        pair = _mapping(paired[label])
        if pair.get('generic') != scores[mode] or pair.get('wired') != scores['structural']:
            return None
    dev_batches = (dev + eval_batch - 1) // eval_batch
    test_batches = (test + eval_batch - 1) // eval_batch
    return selected, result, 3 * (updates + epochs * dev_batches + test_batches), 2 * 5 * updates


def render_local_structural(saved: dict[str, Any]) -> dict[str, bytes]:
    """Render verified stored aggregates. Never open artifacts or run the model."""
    summary, recipe = _mapping(saved.get('summary')), _mapping(saved.get('recipe'))
    cipher = _task(recipe, summary)
    fits = summary['fits'] if cipher != UNKNOWN and isinstance(summary.get('fits'), list) else []
    complete = _completed(saved, cipher, recipe, summary, fits)
    title = 'Local Structural SPN saved report'
    lines = [f'# {title}', '', f'Status: {saved.get("status", UNKNOWN)}',
             f'Method: {LOCAL_STRUCTURAL_METHOD if cipher != UNKNOWN else UNKNOWN}',
             f'Task: {cipher}', '',
             'Single ciphertext pair per label. L retains the legacy public13 router '
             'and four independent computation slots. B/C share a 64-anchor local/structural graph '
             'with no router. C keeps word wiring and changes only the structure table.',
             'B/C checkpoint the structural branch only during training.', '',
             'TRAIN + DEV → earliest minimum full DEV BCE → strict reload and freeze for L/B/C '
             '→ shared late TEST.', '', '## Historical reference and same-run arms', '']
    if cipher in HISTORICAL:
        reference, floor, provenance = HISTORICAL[cipher]
        lines.append(f'Historical TEST accuracy {reference}% ({provenance}). B floor {floor}%.')
    lines.extend(['', '| Arm | Parameters | Selected epoch | DEV ACC | DEV BCE | TEST ACC | '
                  'TEST BCE |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    selected, result, calls, replay = complete if complete else ({}, {}, UNKNOWN, UNKNOWN)
    for mode, arm in zip(LOCAL_STRUCTURAL_MODES, 'LBC', strict=True):
        slot = f'{cipher}-{mode}-best'
        fit = next((_mapping(f) for f in fits if _mapping(f).get('id') == slot), {})
        graph = _mapping(_mapping(summary.get('models')).get(slot))
        dev, test = selected.get(mode, {}), result.get('modes', {}).get(mode, {})
        selected_epoch = fit['best_epoch'] if complete is not None else UNKNOWN
        cells = (graph.get('parameter_count', UNKNOWN), selected_epoch,
                 dev.get('accuracy', UNKNOWN), dev.get('bce', UNKNOWN),
                 test.get('accuracy', UNKNOWN), test.get('bce', UNKNOWN))
        lines.append(f'| {arm} `{mode}` | ' + ' | '.join(map(str, cells)) + ' |')
    screen = capability_screen(cipher, result.get('modes', {}).get('structural', {}),
                               selected.get('legacy', {}), selected.get('structural', {}))
    mech = UNKNOWN
    if selected:
        mech = ('B < C' if selected['structural']['bce'] < selected['miswired']['bce'] else
                'B ≥ C')
    public_fields = ('recipe', 'policy', 'counts', 'source', 'artifacts')
    evidence = {key: saved.get(key) for key in public_fields}
    evidence['summary'] = summary if cipher != UNKNOWN else {}
    evidence_json = json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False,
                               allow_nan=False)
    lines.extend(['', f'Capability screen: {screen["overall"]}.',
                  f'Historical B TEST floor: {screen["historical"]}. '
                  f'Cohort screen on the same selected DEV checkpoints: {screen["cohort"]}. '
                  'Limits are B−L ACC ≥ −.005 and BCE ≤ +.005.',
                  f'Directional selected DEV BCE observation: {mech}.', '',
                  f'Derived root calls: {calls}. Estimated structure recomputation '
                  f'entries: {replay}. Recomputation uses one entry per structure block per '
                  'completed B/C update. Operator counts are UNKNOWN.', '',
                  'The execution status controls fixed-matrix progression. '
                  'Capability is an exploratory promotion screen with previously observed TEST, '
                  'one seed, and historical training budgets that differ. The C comparison '
                  'isolates a change to structure wiring and allows local and word effects.', '',
                  '## Saved curves and TEST comparisons', '',
                  'DEV ACC and BCE share the same epoch and checkpoint. In paired TEST `wired` '
                  'is B and `generic` is L or C. The saved accuracy gain is B minus the '
                  'comparator. `bce_difference` is the comparator minus B.', '',
                  '```json', evidence_json, '```', ''])
    markdown = '\n'.join(lines)
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<title>{title}</title><pre>{html.escape(markdown)}</pre></html>')
    source = {key: saved.get(key, UNKNOWN) for key in ('run_id', 'run_ref', 'run_sha256')}
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(dict(schema=1, **source), sort_keys=True).encode()}
