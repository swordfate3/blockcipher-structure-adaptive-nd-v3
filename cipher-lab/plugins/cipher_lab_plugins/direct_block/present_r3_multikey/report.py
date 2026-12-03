"""Render public evidence from a saved RunStore snapshot without I/O or scoring."""
from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import cast

from ..routed_lstm.cross_key_report import (
    _CSS,
    _PHASES,
    _REASONS,
    _STATUSES,
    Row,
    _count,
    _source,
    _svg,
    _table,
)
from . import config

_TITLE = 'PRESENT-80 三轮混合密钥训练'
_FLOW = (
    '通过公开 KAT 后，将互异 TRAIN 明文均分给 16 把合成钥，每条只用一把钥生成标签。',
    '单次从头拟合公开接线残差 LSTM，仅输入明文位，以 FP32 RMSprop 优化 BCE。',
    '保存第 100 轮权重并严格回读，激活模型后开放 TEST。',
    '对新共同明文前向一次，复用 logits 分别给 16 把训练钥和 16 把留出钥评分。',
)
_SCOPE = ('这是三轮单次拟合的探索证据。留出组的区间以钥为统计单位，'
          '条件于共同明文及固定模型。合成钥仅用于标签生成。')
_BASELINE = ('模型按 logit ≥ 0 判为 1。常数的硬预测使用混合 TRAIN 的逐位多数（平局取 0），'
             'BCE 使用同一混合 TRAIN 的 Jeffreys 平滑频率。'
             '目标为含末白化的 64 位绝对密文（MSB0）。')
_RUN_PHASES = (*_PHASES, 'TRAIN_LABELS', 'MODEL', 'FIT', 'TRAIN', 'FINAL_SAVE', 'FIT_COMPLETE',
               'BEST_RELOAD', 'TEST_ACTIVATE', 'TEST_ADMITTED', 'TEST_FORWARD', 'TEST_SCORE')
_RUN_REASONS = (*_REASONS, *(f'{phase}_FAILED' for phase in _RUN_PHASES), 'ENVIRONMENT_BLOCKED')
_COUNTERS = (
    ('fits', '拟合'), ('real_blocks', '标签与公开 KAT 块'), ('null_words', '空标签'),
    ('optimizer_updates', '优化器更新'), ('forward_rows', '总前向行'),
    ('train_presentations', 'TRAIN 呈现行'), ('test_forward_rows', 'TEST 共享前向行'),
)
_SERIES = (('模型', '#175e93', -4), ('TRAIN 常数', '#9a3412', 4))
_MISSING = '—'

type Record = dict[str, object]
type Point = tuple[int, float, str]


def _record(value: object) -> Record:
    return cast(Record, value) if isinstance(value, dict) else {}


def _items(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _number(value: object, lo: float = 0, hi: float = float('inf')) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not lo <= value <= hi:
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if isfinite(number) else None


def _metric(value: object, *, accuracy: bool = False) -> str:
    number = _number(value, hi=1 if accuracy else float('inf'))
    return _MISSING if number is None else format(number, '.4%' if accuracy else '.8g')


def _pp(value: object) -> str:
    number = _number(value, -2, 2)
    return _MISSING if number is None else f'{100 * number:+.4f}'


def _hits(hits: object, rows: object) -> str:
    numerator, denominator = _count(hits), _count(rows)
    return _MISSING if numerator == denominator == _MISSING else f'{numerator}/{denominator}'


def _method_svg() -> str:
    marks = []
    for i, label in enumerate(_FLOW):
        y = 6 + 54 * i
        if i:
            marks.append(f'<path d="M450 {y - 16}v12m-4 -4 4 4 4 -4" '
                         'stroke="#64748b" fill="none"/>')
        marks.extend((f'<rect x="85" y="{y}" width="730" height="37" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="450" y="{y + 24}" text-anchor="middle">{escape(label)}</text>'))
    return _svg('method-flow', '预定训练与评估流程', ' → '.join(_FLOW), 215, marks)


def _train_points(arm: Record) -> list[Point]:
    points: list[Point] = []
    for entry in _items(arm.get('train')):
        point = _record(entry)
        epoch, bce = point.get('epoch'), _number(point.get('train_bce'))
        if type(epoch) is int and 0 < epoch <= config.EPOCHS and bce is not None:
            points.append((epoch, bce, _count(point.get('step'))))
    return points


def _train_svg(points: Sequence[Point]) -> str:
    left, right, top, bottom = 85, 865, 28, 236
    first = min(epoch for epoch, _, _ in points)
    last = max(epoch for epoch, _, _ in points)
    upper = max(.70, max(bce for _, bce, _ in points))

    def x(epoch: int) -> float:
        if first == last:
            return (left + right) / 2
        return left + (epoch - first) / (last - first) * (right - left)

    def y(bce: float) -> float:
        return bottom - (bce / upper) * (bottom - top)

    marks = [f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#64748b"/>']
    for tick in range(5):
        value = upper * (tick / 4)
        height = y(value)
        marks.extend((f'<path d="M{left} {height:.3f}H{right}" stroke="#dbe4ee"/>',
                      f'<text x="{left - 8}" y="{height + 4:.3f}" text-anchor="end">'
                      f'{value:.3g}</text>'))
    for epoch in sorted({first + (last - first) * i // 4 for i in range(5)}):
        marks.append(f'<text x="{x(epoch):.3f}" y="258" text-anchor="middle">{epoch}</text>')
    marks.append('<text x="475" y="280" text-anchor="middle">训练轮次（epoch）</text>')
    for previous, current in zip(points, points[1:]):
        old_epoch, old_bce, _ = previous
        epoch, bce, _ = current
        if epoch == old_epoch + 1:
            marks.append(f'<path d="M{x(old_epoch):.3f} {y(old_bce):.3f}L{x(epoch):.3f} '
                         f'{y(bce):.3f}" fill="none" stroke="#175e93" stroke-width="2"/>')
    for epoch, bce, _ in points:
        marks.append(f'<circle cx="{x(epoch):.3f}" cy="{y(bce):.3f}" r="2.8" fill="#175e93">'
                     f'<title>第 {epoch} 轮 · BCE {bce:.8g}</title></circle>')
    return _svg('train-bce', '在线 TRAIN BCE', '按训练轮次绘制已保存的在线 BCE。', 292, marks)


def _test_keys(test: Record) -> list[tuple[str, Record, Record]]:
    ids = (*config.TRAIN_IDS, *config.HOLDOUT_IDS)
    keys = [_record(item) for item in _items(test.get('keys'))]
    if (len(keys) != len(ids) or not _record(test.get('seen'))
            or not _record(test.get('held_out'))):
        return []
    entries = []
    for name, key in zip(ids, keys, strict=True):
        model, constant = _record(key.get('model')), _record(key.get('constant'))
        if key.get('key_id') != name or not model or not constant:
            return []
        entries.append((name, model, constant))
    return entries


def _accuracy_svg(entries: Sequence[tuple[str, object, object]]) -> str:
    left, right, top = 128, 860, 62
    bottom = top + 23 * len(entries)
    marks: list[str] = []
    for tick in range(5):
        x = left + (right - left) * tick / 4
        label = '50% 参照' if tick == 2 else f'{tick * 25}%'
        line = ' id="chance-line" stroke="#64748b" stroke-dasharray="5 4"' if tick == 2 else (
            ' stroke="#dbe4ee"'
        )
        marks.extend((f'<line x1="{x}" x2="{x}" y1="{top}" y2="{bottom}"{line}/>',
                      f'<text x="{x}" y="48" text-anchor="middle">{label}</text>'))
    for i, (legend, color, _) in enumerate(_SERIES):
        x = left + 145 * i
        marks.extend((f'<circle cx="{x}" cy="17" r="3" fill="{color}"/>',
                      f'<text x="{x + 10}" y="22">{legend}</text>'))
    for i, (label, model, constant) in enumerate(entries):
        y = top + 12 + 23 * i
        marks.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{escape(label)}</text>')
        for (legend, color, offset), value in zip(_SERIES, (model, constant), strict=True):
            score = _number(value, hi=1)
            if score is not None:
                x = left + (right - left) * score
                marks.append(f'<circle cx="{x:.3f}" cy="{y + offset}" r="3.4" fill="{color}">'
                             f'<title>{escape(label)} · {legend} · {score:.4%}</title></circle>')
    return _svg('accuracy-plot', 'TEST 逐位准确率', '模型与 TRAIN 常数的逐钥和组均值。',
                bottom + 8, marks)


def _score_cells(score: Record) -> Row:
    return (_metric(score.get('accuracy'), accuracy=True), _metric(score.get('bce')),
            _hits(score.get('correct_bits'), score.get('total_bits')),
            _hits(score.get('correct_blocks'), score.get('rows')))


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Return the RunStore report trio, rendering TEST only from completed, admitted runs."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    counts, work = _record(saved.get('counts')), _record(summary.get('work'))
    arm = _record(_record(summary.get('arms')).get(config.SLOT))
    status, phase = saved.get('status'), summary.get('phase')
    if type(status) is not str or status not in _STATUSES:
        status = 'UNKNOWN'
    state = [status]
    for value, allowed in ((phase, _RUN_PHASES), (summary.get('reason'), _RUN_REASONS)):
        if type(value) is str and value in allowed:
            state.append(value)
    kat = summary.get('public_kat')
    if type(kat) is str and kat in ('PASSED', 'FAILED', 'NOT_RUN'):
        state.append(f'公开 KAT {kat}')
    admitted = summary.get('test_admitted')
    if type(admitted) is bool:
        state.append(f'TEST 准入 {"是" if admitted else "否"}')

    md = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def section(title: str) -> None:
        md.extend((f'## {title}', ''))
        page.append(f'<section><h2>{escape(title)}</h2>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    paragraph(' / '.join(state))
    section('预定训练与评估流程')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    figure('method-flow', '流程图', _method_svg())
    paragraph(_BASELINE)
    paragraph(_SCOPE)
    page.append('</section>')

    section('在线 TRAIN BCE')
    points = _train_points(arm)
    if points:
        figure('train-bce', '在线 TRAIN BCE 图', _train_svg(points))
        table(('轮次', '已完成更新', 'BCE'),
              [(_count(epoch), step, _metric(bce)) for epoch, bce, step in points])
    else:
        paragraph('未记录在线 TRAIN BCE。')
    reloaded = arm.get('best_reloaded')
    if type(reloaded) is bool:
        paragraph(f'末轮权重严格回读 {"是" if reloaded else "否"}。')
    page.append('</section>')

    section('TEST 评分')
    test: Record = {}
    if (status == 'SUCCEEDED' and admitted is True
            and type(phase) is str and phase == 'COMPLETE'):
        test = _record(summary.get('test'))
    keys = _test_keys(test)
    if keys:
        groups = [(label, _record(test.get(group))) for group, label in
                  (('seen', '训练钥'), ('held_out', '留出钥'))]
        paragraph('50% 参照为无信息逐位准确率。组内按钥等权平均，全对块数与行数跨钥累加。')
        table(('组', '模型 ACC', '常数 ACC', '模型 BCE', '常数 BCE', '模型全对块/行',
               '常数全对块/行', '模型减常数（百分点）'), [
            (label, _metric(group.get('mean_accuracy'), accuracy=True),
             _metric(group.get('mean_constant_accuracy'), accuracy=True),
             _metric(group.get('mean_bce')), _metric(group.get('mean_constant_bce')),
             _hits(group.get('correct_blocks'), group.get('rows')),
             _hits(group.get('constant_correct_blocks'), group.get('rows')),
             _pp(group.get('mean_accuracy_difference'))) for label, group in groups
        ])
        held = groups[1][1]
        lo, hi = _pp(held.get('difference_ci_lo')), _pp(held.get('difference_ci_hi'))
        if lo != _MISSING and hi != _MISSING:
            paragraph(f'留出钥的模型减常数 ACC 差，近似双侧 95% 配对 t(15) 区间 '
                      f'[{lo}, {hi}] 个百分点。区间条件于共同明文和固定模型。')
        entries = [(f'{label}均值', group.get('mean_accuracy'), group.get('mean_constant_accuracy'))
                   for label, group in groups]
        entries.extend((name, model.get('accuracy'), constant.get('accuracy'))
                       for name, model, constant in keys)
        figure('accuracy-plot', '逐钥与组均值 ACC 图及 50% 参照', _accuracy_svg(entries))
        rows = [(name, *_score_cells(model), *_score_cells(constant))
                for name, model, constant in keys]
        table(('钥编号', '模型 ACC', '模型 BCE', '模型正确位/位', '模型全对块/行',
               '常数 ACC', '常数 BCE', '常数正确位/位', '常数全对块/行'), rows)
    else:
        paragraph('TEST 未发布评分。此页仅展示已保存的执行证据。')
    page.append('</section>')

    section('保存的执行计数')
    ledger = {**counts, **work}
    table(('单位', '尝试', '完成'), [
        (label, _count(ledger.get(f'attempted_{kind}')), _count(ledger.get(f'completed_{kind}')))
        for kind, label in _COUNTERS
    ])
    for record, name, label in ((work, 'dev_selections', 'DEV 选择'),
                                (summary, 'retry_count', '重试')):
        value = _count(record.get(name))
        if value != _MISSING:
            paragraph(f'{label} {value} 次。')
    for name, label in (('wall_elapsed_seconds', '墙钟'), ('cpu_elapsed_seconds', 'CPU')):
        elapsed = _number(counts.get(name))
        if elapsed is not None:
            paragraph(f'{label} {elapsed:.2f} 秒。')
    paragraph('— 表示未记录。')
    page.append('</section>')

    section('保存来源')
    paragraph(f"运行 {source['run_id']} · RunStore 终态 SHA-256 {source['run_sha256']}")
    md.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></section></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
