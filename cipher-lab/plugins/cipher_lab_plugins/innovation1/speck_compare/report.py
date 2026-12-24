"""Pure saved-result rendering; no file reads, labels, models or metric recomputation."""
from __future__ import annotations

import json
import math
import re
from html import escape
from typing import Any

from .config import ARMS, METHOD, SLOTS

_FLOW = ('只读校验历史 TRAIN/DEV owner、SHA 和 digest',
         '从 cycle0 开始从零训练 M：10 epoch，每 epoch 完整 DEV',
         '同 shuffle namespace、seed 和 cycle0 从零训练 ResNet：10 epoch',
         '各自最低完整 DEV BCE 严格 < 选 best；并列保留最早 epoch',
         '两个 fit 均完整后，在原 module 上严格重载两个磁盘 best（含 BN buffers）',
         '仅此时生成一份全新共享 TEST；两个模型各评分一次并共同保存')
_LIMITS = ('单初始化、固定两 fit，非调参；复用探索 DEV，不是独立确认。',
           '复用历史固定 900 万对 TRAIN 和 100 万对 DEV；旧采集成本不计入本次新加密数，'
           '不代表历史采集免费。旧 weights/optimizer/TEST 不读取。',
           '容量/计算不匹配：M 1,087,509 参数，ResNet 85,025 参数；等更新不是等 FLOPs 或时间。',
           '非论文复现：统一 BCE/Adam/cosine/clip/FP32，无参考 MSE/L2/cyclic LR。',
           'ResNet 为单个连通 Dense(1024,64) 再 Dense(64,1)；上游早先 Dense 分支未连通，'
           '没有静默改成双串联隐藏层。PyTorch/Keras 的 BN 方差估计细节不保证逐 bit 等价。',
           '结构、位几何、归一化、深宽、容量、readout 和初始化同时不同；不能归因为单一机制。',
           'TRAIN 在线 BCE 是更新过程均值，不是同一冻结模型上的 TRAIN 评估；'
           '一对密文一个决策，两模型重复前向不算独立样本。',
           'wall/fit 限制为协作式检查而非 OS 硬时限；partial/未启动/未保存不补 0 或 50%。')


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2)


def _pre(value: object) -> str:
    return '<p>未保存</p>' if value is None else f'<pre>{escape(_json(value))}</pre>'


def _text(value: object) -> str:
    return escape('未保存' if value is None else str(value))


def _scalar(value: Any, upper: float = math.inf) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= upper


def _curve(fit: dict[str, Any], epochs: int, groups: int) -> list[tuple[int, float, float, float]]:
    points = fit.get('curves', [])
    if (type(points) is not list or len(points) > epochs
            or fit.get('completed_dev_epochs', 0) != len(points)):
        raise ValueError('COMPARE_REPORT_CURVE')
    result = []
    for epoch, point in enumerate(points, 1):
        if type(point) is not dict or point.get('epoch') != epoch:
            raise ValueError('COMPARE_REPORT_CURVE')
        dev = point.get('dev', {}).get('SPECK', {})
        train = point.get('train_bce', {}).get('SPECK')
        bce, acc = dev.get('bce'), dev.get('accuracy')
        if (dev.get('groups') != groups or not _scalar(train) or not _scalar(bce)
                or not _scalar(acc, 1.) or point.get('macro_dev_bce') != bce):
            raise ValueError('COMPARE_REPORT_CURVE')
        result.append((epoch, float(train), float(bce), float(acc)))
    return result


def _chart(points: list[tuple[int, float, float, float]], column: int, title: str,
           epochs: int) -> str:
    if not points:
        return '<p>完整 DEV 观测未保存</p>'
    low, high = min(p[column] for p in points), max(p[column] for p in points)
    xy = [(24 + 288 * (p[0] - 1) / (epochs - 1),
           20 + (58 * (high - p[column]) / (high - low) if high > low else 29)) for p in points]
    line = ' '.join(f'{x:.2f},{y:.2f}' for x, y in xy)
    dots = ''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5"><title>'
        f'epoch {p[0]}: {p[column]!r}</title></circle>'
        for (x, y), p in zip(xy, points, strict=True))
    return (f'<h4>{title}</h4><svg viewBox="0 0 340 106" role="img" aria-label="{title}">'
        f'<path d="M24 12V86H312"/><polyline points="{line}"/>{dots}'
        f'<text x="24" y="102">1</text><text x="296" y="102">{epochs}</text></svg>'
        f'<p>保存范围 {low!r} — {high!r}</p>')


def render(saved: dict[str, Any]) -> dict[str, bytes]:
    _json(saved)  # reject nonfinite evidence even if not shown
    recipe, summary = saved.get('recipe', {}), saved.get('summary', {})
    if (type(recipe) is not dict or recipe.get('method') != METHOD or type(summary) is not dict
            or summary.get('compare_schema', 1) != 1):
        raise ValueError('COMPARE_REPORT_IDENTITY')
    run_id, ref, digest = (saved.get(k) for k in ('run_id', 'run_ref', 'run_sha256'))
    if (type(run_id) is not str or ref != f'data/{run_id}/run.json' or type(digest) is not str
            or re.fullmatch('[a-f0-9]{64}', digest) is None):
        raise ValueError('COMPARE_REPORT_SOURCE')
    status = saved.get('status')
    if status in (None, 'RUNNING', 'UNKNOWN'):
        status = 'UNKNOWN'
    if status not in ('UNKNOWN', 'FAILED', 'STOPPED', 'SUCCEEDED'):
        raise ValueError('COMPARE_REPORT_STATUS')
    # A storage seal may retain only progress. Prefer the main list whenever
    # present; fallback is explicitly last-committed evidence, not current status.
    fallback = 'fits' not in summary and status != 'SUCCEEDED'
    progress = summary.get('progress', {})
    fits = (progress.get('fits', []) if fallback and type(progress) is dict
            else summary.get('fits', []))
    test = summary.get('test')
    if type(fits) is not list or len(fits) > 2:
        raise ValueError('COMPARE_REPORT_FITS')
    epochs, groups = recipe['training']['epochs'], recipe['training']['dev_groups']
    if status == 'SUCCEEDED' and (
            len(fits) != 2 or test is None or summary.get('reason') != 'COMPLETE'):
        raise ValueError('COMPARE_REPORT_INCOMPLETE')
    fit_views = []
    if fallback and fits:
        fit_views.append('<p>以下为失败裁剪保留的最后已提交 fit 证据；'
                         '所示 fit 状态不代表故障后的活动状态。</p>')
    for arm, slot, fit in zip(ARMS, SLOTS, fits, strict=False):
        if type(fit) is not dict or fit.get('arm') != arm or fit.get('slot') != slot:
            raise ValueError('COMPARE_REPORT_FIT_ORDER')
        points = _curve(fit, epochs, groups)
        if status == 'SUCCEEDED' and (len(points) != epochs or fit.get('status') != 'COMPLETE'
                or fit.get('best') is None or fit.get('persisted_reload') is None):
            raise ValueError('COMPARE_REPORT_INCOMPLETE')
        rows = ''.join(f'<tr><td>{e}</td><td>{tr!r}</td><td>{bce!r}</td><td>{acc!r}</td></tr>'
                       for e, tr, bce, acc in points)
        table = ('<table><tr><th>epoch</th><th>TRAIN 在线 BCE</th><th>DEV BCE</th>'
                 f'<th>DEV ACC</th></tr>{rows}</table>') if points else '<p>完整 DEV 未保存</p>'
        info = {key: fit.get(key) for key in ('best', 'persisted_reload', 'updates', 'construction',
            'optimizer', 'work', 'start_counts', 'end_counts', 'budget')}
        fit_views.append(f'<article><h3>{arm}</h3><p>{_text(fit.get("status"))} · '
            f'{len(points)} 个完整 DEV 点</p>{_chart(points, 2, "DEV BCE", epochs)}'
            f'{_chart(points, 3, "DEV ACC", epochs)}{table}{_pre(info)}</article>')
    if test is None:
        testing = '<p>TEST 未保存；B−A 未保存。</p>'
    else:
        if (len(fits) != 2 or any(f.get('persisted_reload') is None for f in fits)
                or type(test) is not dict or set(test) != {'scores', 'panel'}
                or set(test['scores']) != set(ARMS)):
            raise ValueError('COMPARE_REPORT_TEST')
        for arm in ARMS:
            score = test['scores'][arm]
            if (score.get('groups') != recipe['training']['test_groups']
                    or not _scalar(score.get('bce')) or not _scalar(score.get('accuracy'), 1.)):
                raise ValueError('COMPARE_REPORT_TEST')
        delta = test['scores']['ResNet']['accuracy'] - test['scores']['M']['accuracy']
        testing = (f'<p>共享 TEST ACC 方向 B−A = {delta!r}'
                   f'（比例差，不作显著性判断）。</p>{_pre(test)}')
    flow = ('<svg viewBox="0 0 520 242" role="img" aria-label="固定双 fit TEST 屏障流程">'
        '<rect x="10" y="5" width="500" height="32" fill="white" stroke="#00666b"/>'
        '<text x="22" y="26">历史 TRAIN / DEV 只读校验，同 shuffle / cycle0</text>'
        '<text x="260" y="52">↓</text>'
        '<rect x="10" y="58" width="500" height="32" fill="white" stroke="#00666b"/>'
        '<text x="22" y="79">M scratch 10 epoch → ResNet scratch 10 epoch</text>'
        '<text x="260" y="105">↓</text>'
        '<rect x="10" y="111" width="500" height="32" fill="white" stroke="#00666b"/>'
        '<text x="22" y="132">两 fit COMPLETE + 两 best 磁盘 strict 原位重载</text>'
        '<text x="260" y="158">↓</text>'
        '<rect x="10" y="164" width="500" height="32" fill="white" stroke="#00666b"/>'
        '<text x="22" y="185">唯一新 TEST → M score + ResNet score → 一份保存</text></svg>'
        '<ol>' + ''.join(f'<li>{escape(p)}</li>' for p in _FLOW) + '</ol>')
    limits = '<ul>' + ''.join(f'<li>{escape(p)}</li>' for p in _LIMITS) + '</ul>'
    costs = _pre(dict(counts=saved.get('counts'), policy=saved.get('policy'),
                      deadlines=recipe.get('deadlines')))
    evidence = _pre({k: summary.get(k)
                     for k in ('launch', 'models', 'pools', 'progress', 'test_protocol')})
    title = 'SPECK64 七轮固定 M / ResNet 匹配诊断'
    body = (f'<h1>{title}</h1><p>保存状态 <strong>{status}</strong>；'
            f'reason {_text(summary.get("reason"))}；run {_text(run_id)}</p>'
            f'<h2>方法流程</h2>{flow}<h2>实际学习曲线</h2>'
            f'{"".join(fit_views) or "<p>fit 证据未保留/未保存</p>"}'
            f'<h2>共享 TEST</h2>{testing}<h2>实际费用与限制</h2>{costs}'
            f'<h2>解释边界</h2>{limits}<h2>保存证据</h2>{evidence}')
    html = f'''<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>body {{font:1rem system-ui;max-width:72rem;margin:auto;padding:2rem;background:#f4f6f6}}
article {{background:white;padding:1rem;margin:1rem 0;border:1px solid #ccd}}
pre {{overflow:auto;background:#e8eeef;padding:.7rem}} table {{border-collapse:collapse}}
td,th {{text-align:left;padding:.3rem 1rem;border-bottom:1px solid #ccd}}
svg {{width:min(100%,34rem)}} svg path,polyline {{stroke:#00666b;fill:none}}
svg circle {{fill:#00666b}} svg text {{font-size:10px}}</style><main>{body}</main></html>
'''
    provenance = dict(schema=1, run_id=run_id, run_ref=ref, run_sha256=digest)
    return {'report.md': (f'# {title}\n\n' + body + '\n').encode(), 'index.html': html.encode(),
            'source.json': (_json(provenance) + '\n').encode('ascii')}
