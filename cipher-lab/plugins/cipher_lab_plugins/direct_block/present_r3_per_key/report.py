"""Render a public, saved-only per-key report using stdlib."""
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
from .config import EPOCHS, SLOTS, TEST_ROWS, TRAIN_ROWS
from .score import Metrics, saved_series

_TITLE = 'PRESENT-80 三轮逐钥训练'
_FLOW = (
    f'共用互斥的 TRAIN（{TRAIN_ROWS:,} 行）与 TEST（{TEST_ROWS:,} 行）明文。',
    f'各钥独立拟合公开接线残差 LSTM，以 FP32 RMSprop 训练 {EPOCHS} 轮。',
    '保存两份末轮权重并严格回读，然后开放 TEST。',
    '用各钥自己的模型和 TRAIN 常数评分，逐钥保存结果。',
)
_SCOPE = ('两把合成钥仅用于生成各自的标签。模型输入为 64 位 MSB0 明文，'
          '目标为三轮含末白化的绝对密文。结论限于所测两钥。'
          'Kimura 等报告了普通 LSTM 的百钥均值，本次采用本项目的模型结构、实现和初始化。')
_BASELINE = ('模型按 logit ≥ 0 判 1。TRAIN 常数按同钥 TRAIN 标签逐位多数判定（平局取 0），'
             'BCE 使用同钥 TRAIN 的 Jeffreys 平滑频率。')
_MEAN_LABEL = '两钥等权均值'
_RUN_PHASES = (*_PHASES, 'PANELS', 'TRAIN_LABELS', 'TRAIN_LABELS_VERIFIED', 'MODEL', 'FIT',
               'TRAIN', 'FINAL_SAVE', 'FIT_COMPLETE', 'BEST_RELOAD', 'TEST_ACTIVATE',
               'TEST_ADMITTED', 'TEST_LABELS', 'TEST_LABELS_VERIFIED', 'TEST_FORWARD',
               'TEST_SCORE', 'TEST_SCORED')
_RUN_REASONS = (*_REASONS, *(f'{phase}_FAILED' for phase in _RUN_PHASES), 'ENVIRONMENT_BLOCKED')
_COLORS = ('#175e93', '#9a3412')
_SCORE_LABELS = ('模型', 'TRAIN 常数')

type Record = dict[str, object]
type Curve = list[tuple[int, str, float]]
type TestRow = tuple[str, Metrics, Metrics]


def _record(value: object) -> Record:
    return cast(Record, value) if isinstance(value, dict) else {}


def _method_svg() -> str:
    marks: list[str] = []
    for i, label in enumerate(_FLOW):
        y = 6 + 52 * i
        if i:
            marks.append(f'<path d="M450 {y - 15}v12m-4 -4 4 4 4 -4" '
                         'stroke="#64748b" fill="none"/>')
        marks.extend((f'<rect x="85" y="{y}" width="730" height="36" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="450" y="{y + 23}" text-anchor="middle">{escape(label)}</text>'))
    return _svg('method-flow', '预定训练与评分流程', ' '.join(_FLOW), 202, marks)


def _curve(arm: Record) -> Curve:
    points: Curve = []
    entries = arm.get('train')
    if isinstance(entries, list):
        for entry in entries:
            point = _record(entry)
            epoch, bce = point.get('epoch'), point.get('train_bce')
            if (type(epoch) is int and 1 <= epoch <= EPOCHS
                    and (type(bce) is int or type(bce) is float)):
                try:
                    if isfinite(bce) and bce >= 0:
                        points.append((epoch, _count(point.get('step')), float(bce)))
                except OverflowError:
                    continue
    return points


def _legend(labels: Sequence[str]) -> list[str]:
    marks: list[str] = []
    for i, (label, color) in enumerate(zip(labels, _COLORS, strict=True)):
        x = 95 + 145 * i
        marks.extend((f'<circle cx="{x}" cy="19" r="4" fill="{color}"/>',
                      f'<text x="{x + 10}" y="24">{label}</text>'))
    return marks


def _train_svg(curves: Sequence[Curve]) -> str:
    left, right, top, bottom = 95, 855, 44, 218
    upper = max(.7, max(bce for curve in curves for _, _, bce in curve))

    def x(epoch: int) -> float:
        return left + (epoch - 1) / (EPOCHS - 1) * (right - left)

    def y(bce: float) -> float:
        return bottom - bce / upper * (bottom - top)

    marks = _legend(SLOTS)
    for tick in range(5):
        value = upper * (tick / 4)
        height = y(value)
        marks.extend((f'<path d="M{left} {height:.3f}H{right}" stroke="#dbe4ee"/>',
                      f'<text x="{left - 8}" y="{height + 4:.3f}" text-anchor="end">'
                      f'{value:.3g}</text>'))
    for epoch in (1, EPOCHS // 4, EPOCHS // 2, 3 * EPOCHS // 4, EPOCHS):
        marks.append(f'<text x="{x(epoch):.3f}" y="242" text-anchor="middle">{epoch}</text>')
    marks.append('<text x="475" y="266" text-anchor="middle">训练轮次（epoch）</text>')
    for slot, color, curve in zip(SLOTS, _COLORS, curves, strict=True):
        for (old_epoch, _, old_bce), (epoch, _, bce) in zip(curve, curve[1:]):
            if epoch == old_epoch + 1:
                marks.append(f'<path d="M{x(old_epoch):.3f} {y(old_bce):.3f}L{x(epoch):.3f} '
                             f'{y(bce):.3f}" fill="none" stroke="{color}" stroke-width="2"/>')
        for epoch, _, bce in curve:
            marks.append(f'<circle cx="{x(epoch):.3f}" cy="{y(bce):.3f}" r="3" fill="{color}">'
                         f'<title>{slot} · 第 {epoch} 轮 · BCE {bce:.8f}</title></circle>')
    return _svg('train-bce', '逐钥在线 TRAIN BCE', '按槽和轮次绘制已保存的在线 BCE。', 280, marks)


def _accuracy_svg(entries: Sequence[TestRow]) -> str:
    left, right, top = 126, 856, 66
    bottom = top + 31 * len(entries)
    marks = _legend(_SCORE_LABELS)
    for tick in range(5):
        x = left + (right - left) * tick / 4
        marks.extend((f'<path d="M{x} {top}V{bottom}" stroke="#dbe4ee"/>',
                      f'<text x="{x}" y="55" text-anchor="middle">{tick * 25}%</text>'))
    for i, (label, model, constant) in enumerate(entries):
        y = top + 15 + 31 * i
        marks.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{label}</text>')
        for j, (series, color, metrics) in enumerate(
            zip(_SCORE_LABELS, _COLORS, (model, constant), strict=True)
        ):
            rate = metrics['block_accuracy']
            x = left + (right - left) * rate
            marks.append(f'<circle cx="{x:.3f}" cy="{y - 5 + j * 10}" r="4" fill="{color}">'
                         f'<title>{label} · {series} · {rate:.4%}</title></circle>')
    return _svg('accuracy-plot', 'TEST 整块全对率', '对照模型与同钥 TRAIN 常数的整块全对率。',
                bottom + 8, marks)


def _test_rows(summary: Record, arms: Record, status: object, phase: object) -> list[TestRow]:
    test = _record(summary.get('test'))
    keys = _record(test.get('keys'))
    reason = summary.get('reason')
    fallback_activations: Record = {}
    # RunStore's write-failure fallback for this recipe keeps only reason and committed TEST.
    if (type(status) is str and status == 'FAILED' and summary.keys() == {'reason', 'test'}
            and type(reason) is str
            and reason in ('WRITE_FAILED', 'OUTPUT_LIMIT', 'OCCUPIED', 'OWNERSHIP_LOST',
                           'UNSAFE_PATH')):
        fallback_activations = _record(test.get('activated'))
    rows = []
    for slot in SLOTS:
        if (_record(arms.get(slot)).get('test_activated') is True
                or fallback_activations.get(slot) is True):
            metrics = saved_series(keys.get(slot))
            if metrics is not None:
                rows.append((slot, *metrics))
    if (type(status) is str and status == 'SUCCEEDED' and type(phase) is str and phase == 'COMPLETE'
            and len(rows) == len(SLOTS) and set(keys) == set(SLOTS)):
        mean = _record(test.get('mean'))
        key_count = mean.get('key_count')
        metrics = saved_series(mean)
        if type(key_count) is int and key_count == len(SLOTS) and metrics is not None:
            rows.append((_MEAN_LABEL, *metrics))
    return rows


def _score_cells(label: str, series: str, metrics: Metrics) -> Row:
    return (label, series, f"{metrics['block_accuracy']:.4%}",
            f"{metrics['correct_blocks']:,}/{metrics['rows']:,}", f"{metrics['accuracy']:.4%}",
            f"{metrics['correct_bits']:,}/{metrics['total_bits']:,}", f"{metrics['bce']:.8f}")


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render the report trio from public fields of the provided snapshot."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    arms = _record(summary.get('arms'))
    status, phase = saved.get('status'), summary.get('phase')
    state = [status if type(status) is str and status in _STATUSES else 'UNKNOWN']
    for value, allowed in ((phase, _RUN_PHASES), (summary.get('reason'), _RUN_REASONS)):
        if type(value) is str and value in allowed:
            state.append(value)

    md = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def section(title: str) -> None:
        md.extend((f'## {title}', ''))
        page.append(f'<section><h2>{title}</h2>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    paragraph(' / '.join(state))
    section('预定训练与评分流程')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    figure('method-flow', '流程图', _method_svg())
    paragraph(_BASELINE)
    paragraph(_SCOPE)
    page.append('</section>')

    section('TEST 评分')
    results = _test_rows(summary, arms, status, phase)
    if results:
        paragraph('整块全对率要求 64 位同时正确。')
        if results[-1][0] == _MEAN_LABEL:
            paragraph('比率与 BCE 按钥等权平均，正确数和分母跨钥合计。')
        figure('accuracy-plot', 'TEST 整块全对率图', _accuracy_svg(results))
        table(('槽或组', '预测', '整块全对率', '全对块/行', '逐位准确率', '正确位/位', 'BCE'), [
            _score_cells(label, series, metrics) for label, model, constant in results
            for series, metrics in zip(_SCORE_LABELS, (model, constant), strict=True)
        ])
    else:
        paragraph('暂无已激活且完成的逐钥 TEST 评分。')
    page.append('</section>')

    section('在线 TRAIN BCE')
    curves = [_curve(_record(arms.get(slot))) for slot in SLOTS]
    if any(curves):
        figure('train-bce', '逐钥在线 TRAIN BCE 图', _train_svg(curves))
        table(('槽', '轮次', '已完成更新', 'BCE'), [
            (slot, str(epoch), step, f'{bce:.8f}')
            for slot, curve in zip(SLOTS, curves, strict=True) for epoch, step, bce in curve
        ])
    else:
        paragraph('未记录在线 TRAIN BCE。')
    page.append('</section>')

    section('来源')
    paragraph(f"保存记录 {source['run_ref']}，SHA-256 {source['run_sha256']}。")
    page.append('</section></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
