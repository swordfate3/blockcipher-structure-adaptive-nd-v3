"""Read-only reports for the fixed SPECK tuning owner record."""
from __future__ import annotations

import json
import re
from html import escape
from typing import Any

from .speck_tuning_config import HORIZON_EPOCHS, METHOD, SCREEN_EPOCHS, SLOTS

_FITS = tuple(slot.removeprefix('M-').removesuffix('-best') for slot in SLOTS)
_FLOW = (
    'Verify the pinned r6 best and the fixed r7 TRAIN and DEV pools at each fit.',
    'Screen three Adam peak learning rates for six epochs each.',
    'Screen AMSGrad and two AdamW doses at the selected peak for six epochs each.',
    'Choose the earliest lowest full DEV BCE among the six screens.',
    'Refit from r6 for 16 epochs with a fresh optimizer, then strictly reload the saved best.',
    'Generate and score one fresh r7 TEST panel on the reloaded final model.',
)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2)


def _text(value: object) -> str:
    return escape('Unavailable' if value is None else str(value))


def _pre(value: object) -> str:
    return '<p>Unavailable</p>' if value is None else f'<pre>{escape(_json(value))}</pre>'


def _curve(fit: dict[str, Any], limit: int) -> list[tuple[int, float]]:
    points = fit.get('curves', [])
    if (type(points) is not list or len(points) > limit
            or fit.get('completed_dev_epochs', 0) != len(points)):
        raise ValueError('TUNING_REPORT_CURVE')
    result = []
    for epoch, point in enumerate(points, 1):
        if type(point) is not dict or type(point.get('epoch')) is not int or point['epoch'] != epoch:
            raise ValueError('TUNING_REPORT_CURVE')
        bce: object = point.get('macro_dev_bce')
        if not isinstance(bce, (float, int)) or isinstance(bce, bool) or bce < 0:
            raise ValueError('TUNING_REPORT_CURVE')
        result.append((epoch, float(bce)))
    return result


def _chart(points: list[tuple[int, float]], limit: int) -> str:
    if not points:
        return '<p>Full DEV observations unavailable.</p>'
    values = [bce for _, bce in points]
    low, high = min(values), max(values)
    coords = [(24 + 288 * (epoch - 1) / (limit - 1),
               20 + (58 * (high - bce) / (high - low) if high > low else 29)) for epoch, bce in points]
    line = ' '.join(f'{x:.2f},{y:.2f}' for x, y in coords)
    dots = ''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5"><title>'
                   f'Epoch {epoch}, DEV BCE {bce!r}</title></circle>'
                   for (x, y), (epoch, bce) in zip(coords, points, strict=True))
    return (f'<svg viewBox="0 0 340 106" role="img" aria-label="Full DEV BCE by fit-local epoch">'
            f'<path d="M24 12V86H312"/><polyline points="{line}"/>{dots}'
            f'<text x="24" y="102">1</text><text x="296" y="102">{limit}</text></svg>'
            f'<p>Observed DEV BCE range {_text(low)} to {_text(high)}.</p>')


def _curve_table(points: list[tuple[int, float]]) -> str:
    if not points:
        return '<p>Full DEV observations unavailable.</p>'
    rows = ''.join(f'<tr><td>{epoch}</td><td>{bce!r}</td></tr>' for epoch, bce in points)
    return ('<table><thead><tr><th>Fit-local epoch</th><th>Full DEV BCE</th></tr></thead>'
            f'<tbody>{rows}</tbody></table>')


def render(saved: dict[str, Any]) -> dict[str, bytes]:
    """Render saved data only. RUNNING and missing status render as UNKNOWN."""
    _json(saved)  # Reject nonfinite values even in evidence omitted from view.
    recipe, summary = saved.get('recipe', {}), saved.get('summary', {})
    if (type(recipe) is not dict or recipe.get('method') != METHOD or type(summary) is not dict
            or summary.get('tuning_schema', 1) != 1):
        raise ValueError('TUNING_REPORT_IDENTITY')
    run_id, ref, digest = (saved.get(key) for key in ('run_id', 'run_ref', 'run_sha256'))
    if (not isinstance(run_id, str) or ref != f'data/{run_id}/run.json'
            or not isinstance(digest, str) or re.fullmatch('[a-f0-9]{64}', digest) is None):
        raise ValueError('TUNING_REPORT_SOURCE')
    status = saved.get('status')
    if status in (None, 'RUNNING', 'UNKNOWN'):
        status = 'UNKNOWN'
    if status not in ('UNKNOWN', 'FAILED', 'STOPPED', 'SUCCEEDED'):
        raise ValueError('TUNING_REPORT_STATUS')
    fits, selections, test = summary.get('fits', []), summary.get('selections', []), summary.get('test')
    if (type(fits) is not list or len(fits) > len(_FITS) or type(selections) is not list
            or len(selections) > 2 or (test is not None and (type(test) is not dict
                or set(test) != {'scores', 'panel'} or summary.get('final_reload') is None))):
        raise ValueError('TUNING_REPORT_EVIDENCE')
    if status == 'SUCCEEDED' and (summary.get('tuning_schema') != 1 or len(fits) != len(_FITS)
            or len(selections) != 2 or summary.get('final_recipe') is None or test is None):
        raise ValueError('TUNING_REPORT_INCOMPLETE')

    title = 'SPECK64 r6-to-r7 tuning'
    shared = (f'<p>Saved status <strong>{_text(status)}</strong>. Reason {_text(summary.get("reason"))}.</p>'
              f'<p>Run {_text(run_id)}.</p>')
    flow = '<ol>' + ''.join(f'<li>{escape(step)}</li>' for step in _FLOW) + '</ol>'
    selection = []
    for phase, event in zip(('lr', 'final'), selections, strict=False):
        if type(event) is not dict or event.get('phase') != phase:
            raise ValueError('TUNING_REPORT_SELECTION')
        selection.append(f'<li>{_text(phase)} selection → <strong>{_text(event.get("winner"))}</strong>'
                         f'{_pre(event)}</li>')
    events = '<ol>' + ''.join(selection) + '</ol>' if selection else '<p>Selection evidence unavailable.</p>'
    html_fits, md_fits = [], []
    for index, fit in enumerate(fits):
        key = _FITS[index]
        limit = HORIZON_EPOCHS if key == 'final' else SCREEN_EPOCHS
        if type(fit) is not dict or fit.get('id') != key:
            raise ValueError('TUNING_REPORT_FIT_ORDER')
        points = _curve(fit, limit)
        if status == 'SUCCEEDED' and (len(points) != limit or fit.get('status') != 'COMPLETE'
                or fit.get('best') is None or fit.get('optimizer') is None):
            raise ValueError('TUNING_REPORT_INCOMPLETE')
        info = {name: fit.get(name) for name in ('recipe', 'best', 'construction', 'updates',
                                                'start_counts', 'end_counts', 'budget')}
        header = f'<h3>{escape(key)}</h3><p>{_text(fit.get("status"))} · {len(points)} saved DEV points</p>'
        details = (f'<h4>Actual optimizer</h4>{_pre(fit.get("optimizer"))}'
                   f'<h4>Fit identity, cost and limits</h4>{_pre(info)}')
        table = _curve_table(points)
        html_fits.append(f'<article>{header}{_chart(points, limit)}{table}{details}</article>')
        md_fits.append(f'{header}{table}{details}')
    fit_empty = '<p>Started fit evidence unavailable.</p>'
    testing = '<p>TEST result unavailable.</p>' if test is None else _pre(test)
    evidence = _pre({name: summary.get(name) for name in ('launch', 'models', 'pools', 'progress', 'final_recipe',
                    'final_reload', 'test_protocol')})
    counts = _pre(dict(counts=saved.get('counts'), policy=saved.get('policy'),
                       deadlines=recipe.get('deadlines')))
    html = f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title><style>
body {{ font: 1rem system-ui,sans-serif; color: #162b35; background: #f4f6f6; max-width: 70rem; margin: auto; padding: 2rem 1rem; }}
section {{ margin: 2rem 0; }} article {{ background: white; border: 1px solid #cddadb; padding: 1rem; margin: 1rem 0; border-radius: .4rem; }}
pre {{ overflow: auto; background: #e8eeef; padding: .7rem; }}
table {{ border-collapse: collapse; }} td, th {{ text-align: left; padding: .25rem 1rem; border-bottom: 1px solid #cddadb; }}
svg {{ display: block; width: min(100%, 34rem); }} svg path, polyline {{ stroke: #00666b; fill: none; }}
svg circle {{ fill: #00666b; }} svg text {{ font-size: 10px; }}
</style><main><h1>{title}</h1>{shared}
<section><h2>Method flow</h2>{flow}</section><section><h2>Selection</h2>{events}</section>
<section><h2>Fit curves</h2>{''.join(html_fits) or fit_empty}</section>
<section><h2>Final TEST</h2>{testing}</section><section><h2>Run costs and limits</h2>{counts}</section>
<section><h2>Saved evidence</h2>{evidence}</section></main></html>
'''
    markdown = '\n\n'.join((f'# {title}', shared, '## Method flow', flow, '## Selection', events,
        '## Fit curves', '\n\n'.join(md_fits) or fit_empty, '## Final TEST', testing,
        '## Run costs and limits', counts, '## Saved evidence', evidence)) + '\n'
    provenance = dict(schema=1, run_id=run_id, run_ref=ref, run_sha256=digest)
    return {'report.md': markdown.encode(), 'index.html': html.encode(),
            'source.json': (_json(provenance) + '\n').encode('ascii')}
