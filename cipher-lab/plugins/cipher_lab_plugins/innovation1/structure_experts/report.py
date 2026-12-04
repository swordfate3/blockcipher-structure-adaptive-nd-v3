"""Render only saved JSON values; no artifact IO, tensors, selection or metric evaluation."""
from __future__ import annotations

import json
import math
import re
from html import escape
from typing import Any

from .config import EXPERTS, METHOD, SLOTS, TASKS

_NAMES = tuple(t.cipher for t in TASKS)
_LIMITS = (
    '固定三任务的单 seed 探索；旧 DEV 已参与研究，不是独立确认。public13 可充当任务标识，'
    '不能排除记住三项映射，不证明结构理解、跨任务泛化或结构因果。',
    '三专家各独立一次初始化，跨任务共享各自 BN；固定 SPECK→SIMON→PRESENT 次序。'
    'W/R/S 参数 85025/85153/52897，容量与算力不等，不是等 FLOPs 比较。',
    '复用历史 TRAIN/DEV；旧采集成本另列、不计本轮新加密，不代表历史成本为零。'
    '旧 weights、旧 TEST 和其他任务二进制不读。',
    'TRAIN 在线 BCE 是更新过程均值，不是冻结模型的 TRAIN 评价。实际 TEST 研究计算三列，'
    '不是 Top1 部署耗时或 benchmark；同任务同映射的预测完全相同。',
    'DEV 查表涉及三次选择机会，不是 TEST oracle。阈值是实用判据，不是显著性检验；'
    '单 seed 不能估计训练方差。弱 SIMON 近随机、互补不足或路由选错均照实报告，不追加 fit。',
    'wall 从 native CLI 入口计，包括池核验；每 phase≤7200s，global≤28800s，CPU≤115200s。'
    '预留未来 phase 固定 cap，当前 effective=min(7200, global剩余−未来cap)；'
    '非正即停，不保证完成，不是 OS 硬截止。未保存/partial/未做不补 0 或 50%。',
)


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)


def _pre(value: object) -> str:
    return '<p>未保存</p>' if value is None else '<pre>' + escape(_json(value)) + '</pre>'


def _text(value: object) -> str:
    return escape('未保存' if value is None else str(value))


def _scalar(value: Any, upper: float = math.inf) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= upper


def _points(fit: dict[str, Any], epochs: int, groups: int) -> list[dict[str, Any]]:
    points = fit.get('curves', [])
    if (type(points) is not list or len(points) > epochs
            or len(points) != fit.get('completed_dev_epochs', 0)):
        raise ValueError('EXPERTS_REPORT_CURVE')
    result = []
    for epoch, row in enumerate(points, 1):
        if (row.get('epoch') != epoch or set(row.get('dev', {})) != set(_NAMES)
                or set(row.get('train_bce', {})) != set(_NAMES)
                or not _scalar(row.get('macro_dev_bce'))):
            raise ValueError('EXPERTS_REPORT_CURVE')
        for task in _NAMES:
            dev = row['dev'][task]
            if (dev.get('groups') != groups or not _scalar(dev.get('bce'))
                    or not _scalar(dev.get('accuracy'), 1.)
                    or not _scalar(row['train_bce'][task])):
                raise ValueError('EXPERTS_REPORT_CURVE')
        # No recomputation of metrics or macro from stored per-task scores.
        result.append(row)
    return result


def _chart(points: list[tuple[int, float]], title: str, ceiling: int) -> str:
    if not points:
        return '<p>实际曲线未保存</p>'
    low, high = min(v for _, v in points), max(v for _, v in points)
    coordinates = [(24 + 288 * (step - 1) / max(ceiling - 1, 1),
        20 + (58 * (high - value) / (high - low) if high > low else 29))
        for step, value in points]
    line = ' '.join(f'{x:.2f},{y:.2f}' for x, y in coordinates)
    dots = ''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5"><title>'
        f'{step}: {value!r}</title></circle>'
        for (x, y), (step, value) in zip(coordinates, points, strict=True))
    return (f'<h4>{escape(title)}</h4><svg viewBox="0 0 340 106" role="img" '
        f'aria-label="{escape(title)}"><path d="M24 12V86H312"/>'
        f'<polyline points="{line}"/>{dots}</svg><p>保存范围 {low!r} — {high!r}</p>')


def _matrix(matrix: Any, title: str, groups: int) -> str:
    if matrix is None:
        return f'<h3>{title}</h3><p>3×3 未保存</p>'
    if type(matrix) is not dict or set(matrix) != set(_NAMES):
        raise ValueError('EXPERTS_REPORT_MATRIX')
    cells = []
    for i, task in enumerate(_NAMES):
        if set(matrix[task]) != set(EXPERTS):
            raise ValueError('EXPERTS_REPORT_MATRIX')
        for j, expert in enumerate(EXPERTS):
            value = matrix[task][expert]
            if (value.get('groups') != groups or not _scalar(value.get('bce'))
                    or not _scalar(value.get('accuracy'), 1.)):
                raise ValueError('EXPERTS_REPORT_MATRIX')
            # Coordinates/color present saved scalars, never evaluate predictions.
            shade = round(245 - 100 * value['accuracy'])
            cells.append(f'<rect x="{95 + j * 125}" y="{30 + i * 62}" width="120" height="58" '
                f'fill="rgb({shade},230,230)" stroke="#789"/>'
                f'<text x="{100 + j * 125}" y="{52 + i * 62}">BCE {value["bce"]:.7g}</text>'
                f'<text x="{100 + j * 125}" y="{72 + i * 62}">ACC {value["accuracy"]:.7g}</text>')
    labels = ''.join(f'<text x="{100 + j * 125}" y="20">{e}</text>'
                     for j, e in enumerate(EXPERTS))
    labels += ''.join(f'<text x="5" y="{62 + i * 62}">{t}</text>'
                      for i, t in enumerate(_NAMES))
    return (f'<h3>{title} 3×3</h3><svg data-matrix="{title}" viewBox="0 0 480 225" '
        f'role="img" aria-label="{title} 3×3 专家矩阵">{labels}{"".join(cells)}</svg>'
        + _pre(matrix))


def render(saved: dict[str, Any]) -> dict[str, bytes]:
    _json(saved)
    recipe, summary = saved.get('recipe', {}), saved.get('summary', {})
    run_id, ref, digest = (saved.get(k) for k in ('run_id', 'run_ref', 'run_sha256'))
    if (type(recipe) is not dict or recipe.get('method') != METHOD
            or type(summary) is not dict or type(run_id) is not str
            or ref != f'data/{run_id}/run.json' or type(digest) is not str
            or re.fullmatch('[a-f0-9]{64}', digest) is None):
        raise ValueError('EXPERTS_REPORT_IDENTITY')
    status = saved.get('status', 'UNKNOWN')
    if status in (None, 'RUNNING'):
        status = 'UNKNOWN'
    if status not in ('UNKNOWN', 'FAILED', 'STOPPED', 'SUCCEEDED'):
        raise ValueError('EXPERTS_REPORT_STATUS')
    fallback = 'fits' not in summary and status != 'SUCCEEDED'
    progress = summary.get('progress', {})
    fits = progress.get('fits', []) if fallback else summary.get('fits', [])
    router = progress.get('router', {}) if fallback else summary.get('router', {})
    selection = summary.get('selection')
    test = summary.get('test') if status == 'SUCCEEDED' else None
    saved_criteria = summary.get('criteria')
    if status != 'SUCCEEDED' and isinstance(saved_criteria, dict):
        saved_criteria = {**saved_criteria, 'test_trend': None}
    if type(fits) is not list or len(fits) > 3:
        raise ValueError('EXPERTS_REPORT_FITS')
    epochs, groups = recipe['training']['epochs'], recipe['training']['dev_groups']
    if status == 'SUCCEEDED' and (len(fits) != 3 or selection is None or test is None
            or summary.get('reason') != 'COMPLETE' or router.get('status') != 'COMPLETE'):
        raise ValueError('EXPERTS_REPORT_INCOMPLETE')
    views = []
    if fallback and fits:
        views.append('<p>失败裁剪保留的最后已提交证据；状态不是故障后的活动状态。</p>')
    for expert, slot, fit in zip(EXPERTS, SLOTS, fits, strict=False):
        if fit.get('expert') != expert or fit.get('slot') != slot:
            raise ValueError('EXPERTS_REPORT_FIT_ORDER')
        points = _points(fit, epochs, groups)
        if status == 'SUCCEEDED' and (len(points) != epochs or fit.get('status') != 'COMPLETE'
                or fit.get('best') is None or fit.get('persisted_reload') is None):
            raise ValueError('EXPERTS_REPORT_INCOMPLETE')
        charts = ''
        for task in _NAMES:
            charts += _chart([(p['epoch'], p['train_bce'][task]) for p in points],
                             task + ' TRAIN 在线 BCE', epochs)
            charts += _chart([(p['epoch'], p['dev'][task]['bce']) for p in points],
                             task + ' DEV BCE', epochs)
            charts += _chart([(p['epoch'], p['dev'][task]['accuracy']) for p in points],
                             task + ' DEV ACC', epochs)
        evidence = {k: fit.get(k) for k in ('status', 'updates', 'construction', 'optimizer',
            'best', 'persisted_reload', 'work', 'budget', 'start_counts', 'end_counts')}
        views.append(f'<article><h3>{expert} · {len(points)} 个完整 DEV 点</h3>{charts}'
            '<h4>TRAIN 在线 BCE / DEV BCE、ACC 实际记录</h4>'
            + _pre(fit.get('curves')) + _pre(evidence) + '</article>')
    curve = router.get('curve', [])
    if (type(curve) is not list or len(curve) > recipe['router']['steps']
            or any(p.get('step') != i or not _scalar(p.get('calibration_objective'))
                   for i, p in enumerate(curve, 1))):
        raise ValueError('EXPERTS_REPORT_ROUTER_CURVE')
    # Router points are already saved too; no diagnostic forward for display.
    router_view = ('<h3>Router 实际目标曲线</h3>' + _chart(
        [(p['step'], p['calibration_objective']) for p in curve], 'Router calibration objective',
        recipe['router']['steps']) + _pre(curve) + _pre(router))
    dev_matrix = selection.get('dev_matrix') if selection is not None else None
    test_matrix = test.get('matrix') if test is not None else None
    matrices = _matrix(dev_matrix, 'DEV', groups) + _matrix(test_matrix, 'TEST',
                                                          recipe['training']['test_groups'])
    testing = ('<p>TEST 未保存；趋势未做/未保存。</p>' if test is None else _pre(test))
    choices = '<p>同映射意味着同一 task 选取同一保存列，预测完全相同；不重复 forward。</p>'
    choices += _pre(selection.get('dev') if selection is not None else None)
    criteria = ('<p>固定实用判据：DEV 最优至少涉及两专家，macro BCE gain≥.001；'
                'router DEV 距查表参考≤.0005。非显著性判断；TEST 不重新选择策略。</p>'
                + _pre(saved_criteria))
    flow = ('<svg viewBox="0 0 650 220" role="img" aria-label="方法流程">'
        '<rect x="5" y="5" width="640" height="35" fill="#eef"/>'
        '<text x="15" y="28">旧 TRAIN/DEV → W/R/S × 10 epoch → earliest strict best</text>'
        '<text x="320" y="60">↓</text><rect x="5" y="65" width="640" height="35" fill="#efe"/>'
        '<text x="15" y="88">3 strict live reload / freeze BN → 3×3 calibration → router 200</text>'
        '<text x="320" y="120">↓</text><rect x="5" y="125" width="640" height="35" fill="#eef"/>'
        '<text x="15" y="148">router final reload → 保存全部策略 → opaque byte barrier</text>'
        '<text x="320" y="180">↓</text><text x="15" y="205">'
        '迟 TEST factory → 三任务各三列一次 → freeze / bytes recheck</text></svg>')
    title = '三种公开结构完整专家与 Top1 路由'
    report_evidence = saved.get('report_evidence')
    integrity_view = ('' if report_evidence is None else
        '<h2>Artifact integrity FAILED</h2><p>仅展示 owner 封存 JSON 前缀；'
        '未读取或验证损坏 artifact，不是成功 TEST 比较。</p>' + _pre(report_evidence))
    costs = dict(counts=saved.get('counts'), policy=saved.get('policy'),
        postprocess_budget=(progress.get('postprocess_budget') if fallback
                            else summary.get('postprocess_budget')))
    history = summary.get('historical_costs', progress.get('historical_costs'))
    history_view = ('<h2>历史数据/训练成本</h2><p>仅取已核验旧 run JSON 的原始整 run 计数；'
        'SIMON/PRESENT 共用来源去重一次，不分摊旧四任务 total。数据、训练前向和 elapsed 是'
        '同一来源工作的重叠口径，不相加；上游复用数据的采集费用可能不在该 run 计数中。'
        '缺项 UNKNOWN/null，不填 0；非本轮新加密。来源 data namespace 可与训练 namespace 不同，'
        '下列来源 namespace 与本轮新 TEST namespace 分开。</p>'
        f'<p>本轮 TEST namespace：{_text(recipe.get("namespace"))}</p>' + _pre(history))
    evidence = {k: summary.get(k) for k in ('launch', 'models', 'pools', 'calibration',
                                           'test_protocol', 'progress')}
    body = (f'<h1>{title}</h1><p>保存状态 <strong>{status}</strong>；reason '
        f'{_text(summary.get("reason"))}；run {_text(run_id)}</p>{integrity_view}'
        f'<h2>方法流程</h2>{flow}'
        f'<h2>实际学习曲线</h2>{"".join(views) or "<p>fit 证据未保留/未保存</p>"}{router_view}'
        f'<h2>专家 3×3 DEV/TEST</h2>{matrices}<h2>策略、差值与同映射</h2>{choices}'
        f'<h2>固定判据</h2>{criteria}<h2>TEST</h2>{testing}<h2>实际费用</h2>{_pre(costs)}'
        f'{history_view}'
        '<h2>解释边界</h2><ul>' + ''.join(f'<li>{escape(p)}</li>' for p in _LIMITS)
        + '</ul><h2>保存来源证据</h2>' + _pre(evidence))
    html = f'''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body {{font:1rem system-ui;max-width:76rem;margin:auto;padding:2rem;background:#f4f7f7}}
pre {{overflow:auto;background:#e7eeee;padding:.7rem}} article {{background:white;padding:1rem}}
svg {{width:min(100%,42rem)}} svg text {{font-size:12px}} path,polyline {{stroke:#066;fill:none}}
circle {{fill:#066}}</style><main>{body}</main></html>\n'''
    provenance = dict(schema=1, run_id=run_id, run_ref=ref, run_sha256=digest)
    return {'report.md': ('# ' + title + '\n\n' + body + '\n').encode(),
            'index.html': html.encode(), 'source.json': (_json(provenance) + '\n').encode('ascii')}
