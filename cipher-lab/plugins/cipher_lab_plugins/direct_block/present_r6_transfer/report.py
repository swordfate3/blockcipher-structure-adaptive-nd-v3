"""Render the public R6 transfer report using only the saved RunStore snapshot."""
from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape

from ..present_r45_transfer.report import (
    _MISSING,
    Curve,
    Record,
    _bit_table,
    _curve,
    _digest,
    _flag,
    _label,
    _metric,
    _number,
    _record,
    _score_row,
    _token,
)
from ..routed_lstm.cross_key_report import _CSS, Row, _count, _source, _svg, _table
from . import config

_TITLE = 'PRESENT-80 同钥五轮至六轮迁移'
_DEPTH, = config.ROUNDS
_NAMES = (*config.SLOTS, 'constant')
_COLORS = dict(zip(_NAMES, ('#175e93', '#a14a18', '#5b6472'), strict=True))
_FLOW = (
    '沿用同钥 TRAIN 明文和原批序，目标为含末白化的六轮绝对密文。',
    '两臂同种子独立拟合。warm 仅载入经核验的 r5-warm 前五块，第六块与读出初值配平。',
    '两臂均严格回读末轮权重并激活后，才生成新 TEST 标签。',
    '在同一 TEST 明文面板比较 warm、cold 和 TRAIN 常数，并保存配对差及边界判定。',
)


def _method_svg() -> str:
    marks = []
    for i, step in enumerate(_FLOW):
        y = 4 + i * 48
        if i:
            marks.append(f'<path d="M450 {y - 13}v10m-4 -4 4 4 4 -4" '
                         'fill="none" stroke="#64748b"/>')
        marks.extend((f'<rect x="25" y="{y}" width="850" height="34" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="450" y="{y + 22}" text-anchor="middle">{escape(step)}</text>'))
    return _svg('method-flow', '计划流程', ' '.join(_FLOW), 188, marks)


def _curve_svg(curves: dict[str, Curve]) -> str:
    last = max(epoch for curve in curves.values() for epoch, _ in curve)
    upper = max(.01, max(bce for curve in curves.values() for _, bce in curve))

    def x(epoch: int) -> float:
        return 75 + 780 * ((epoch - 1) / max(last - 1, 1))

    def y(bce: float) -> float:
        return 210 - 176 * (bce / upper)

    marks = ['<text x="75" y="20">TRAIN BCE</text>',
             '<text x="465" y="257" text-anchor="middle">epoch</text>']
    for i in range(5):
        tick = upper * (i / 4)
        marks.extend((f'<path d="M75 {y(tick):.3f}H855" stroke="#dbe4ee"/>',
                      f'<text x="68" y="{y(tick) + 5:.3f}" text-anchor="end">{tick:.4g}</text>'))
    for epoch in sorted({1 + (last - 1) * i // 4 for i in range(5)}):
        marks.append(f'<text x="{x(epoch):.3f}" y="232" text-anchor="middle">{epoch}</text>')
    for i, (slot, curve) in enumerate(curves.items()):
        color = _COLORS[slot]
        coords = ' '.join(f'{x(epoch):.3f},{y(bce):.3f}' for epoch, bce in curve)
        dash = ' stroke-dasharray="6 4"' if slot.endswith('-cold') else ''
        marks.extend((f'<text x="{240 + 155 * i}" y="20" fill="{color}">{slot}</text>',
                      f'<polyline points="{coords}" fill="none" stroke="{color}" '
                      f'stroke-width="2"{dash}/>'))
        for epoch, bce in curve:
            marks.append(f'<circle data-arm="{slot}" cx="{x(epoch):.3f}" cy="{y(bce):.3f}" '
                         f'r="3" fill="{color}"><title>{slot} · epoch {epoch} · BCE {bce:.8g}'
                         '</title></circle>')
    return _svg('train-curves', '在线 TRAIN BCE', '每个点对应一个已保存的 epoch。', 268, marks)


def _interval(lo: object, hi: object, minimum: float) -> tuple[float, float] | None:
    lower, upper = _number(lo), _number(hi)
    if lower is not None and upper is not None and minimum <= lower <= upper <= 1:
        return lower, upper
    return None


def _ci(entry: Record, minimum: float = 0.) -> tuple[float, float] | None:
    return _interval(entry.get('ci_lo'), entry.get('ci_hi'), minimum)


def _interval_text(interval: tuple[float, float] | None) -> str:
    return f'[{interval[0]}, {interval[1]}]' if interval else _MISSING


def _band_text(band: tuple[float, float] | None) -> str:
    return f'[{100 * band[0]:.8g}%, {100 * band[1]:.8g}%]' if band else _MISSING


def _results_svg(entries: dict[str, Record], band: tuple[float, float] | None) -> str | None:
    marks: list[str] = []
    rows = []
    values: list[float] = list(band or ())
    for name, entry in entries.items():
        ci = _ci(entry)
        point = _number(entry.get('accuracy'))
        if point is not None and not 0 <= point <= 1:
            point = None
        if ci or point is not None:
            rows.append((name, ci, point))
            values.extend(ci or ())
            if point is not None:
                values.append(point)
    if not rows:
        return None
    lo, hi = min(values), max(values)
    if hi - lo < .02:
        lo, hi = max(0., lo - .01), min(1., hi + .01)
    bottom = 43 + 33 * len(rows)

    def x(value: float) -> float:
        return 120 + 730 * ((value - lo) / (hi - lo))

    if band:
        left, right = map(x, band)
        marks.extend((f'<rect id="near-random-band" x="{left:.4f}" y="30" '
                      f'width="{right - left:.4f}" height="{bottom - 30}" fill="#d9f1e5"/>',
                      f'<text x="120" y="20">近随机带 {_band_text(band)}</text>'))
    for i in range(5):
        tick = lo + (hi - lo) * i / 4
        marks.extend((f'<path d="M{x(tick):.4f} 30V{bottom}" stroke="#dbe4ee"/>',
                      f'<text x="{x(tick):.4f}" y="{bottom + 20}" text-anchor="middle">'
                      f'{tick:.2%}</text>'))
    for i, (name, ci, point) in enumerate(rows):
        y, color = 50 + 33 * i, _COLORS[name]
        marks.append(f'<text x="12" y="{y + 4}">{_label(name)}</text>')
        if ci:
            marks.append(f'<line data-arm="{name}" x1="{x(ci[0]):.4f}" x2="{x(ci[1]):.4f}" '
                         f'y1="{y}" y2="{y}" stroke="{color}" stroke-width="3">'
                         f'<title>{_interval_text(ci)}</title></line>')
        if point is not None:
            marks.append(f'<circle data-arm="{name}" cx="{x(point):.4f}" cy="{y}" r="4" '
                         f'fill="{color}"><title>{point:.8%}</title></circle>')
    return _svg('r6-results', 'R6 TEST 总体逐位准确率', '点和线段分别为保存的估计和同时区间。',
                bottom + 32, marks)


def _state(saved: Record, summary: Record) -> str:
    items = [_token(saved.get('status'))]
    for field, label in (('phase', ''), ('reason', ''), ('public_kat', '公开 KAT '),
                         ('key_id', '密钥 ')):
        value = _token(summary.get(field))
        if value != _MISSING:
            items.append(label + value)
    active = summary.get('active_slot')
    if active in config.SLOTS:
        items.append(f'当前臂 {active}')
    panel = _record(summary.get('active_panel'))
    if panel.get('rounds') == _DEPTH and panel.get('split') in ('train', 'test'):
        items.append(f"当前面板 R{_DEPTH} {panel['split'].upper()}")
    admission = _flag(summary.get('test_admitted'), '是', '否')
    if admission != _MISSING:
        items.append(f'TEST 准入 {admission}')
    return ' / '.join(items)


def _arm_row(slot: str, arm: Record, scored: bool) -> Row:
    train_state = _token(arm.get('train_status'))
    if train_state == _MISSING:
        train_state = ('未开始' if arm.get('fit_attempted') is False
                       else _flag(arm.get('fit_completed'), '完成', '未完成'))
    test_state = _token(arm.get('test_status'))
    if test_state == _MISSING:
        test_state = '已计分' if scored else _flag(arm.get('test_activated'), '已激活', '未激活')
    prepared = _record(arm.get('prepared_counts'))
    return (slot, train_state, test_state, _count(arm.get('init_seed')),
            _count(arm.get('epochs_completed')), _flag(arm.get('best_reloaded'), '通过', '未回读'),
            *(_count(prepared.get(key)) for key in ('attempted_optimizer_updates',
                                                   'completed_optimizer_updates',
                                                   'completed_forward_rows')))


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Return report.md, index.html and source.json from the committed R6 evidence."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    state = _state(saved, summary)
    md = [f'# {_TITLE}', '', state, '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main>',
            f'<h1>{_TITLE}</h1><p>{escape(state)}</p>']

    def heading(title: str) -> None:
        md.extend((f'## {title}', ''))
        page.append(f'<h2>{escape(title)}</h2>')

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    heading('计划方法')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    figure('method-flow', '训练与评分流程图', _method_svg())
    paragraph('新 TEST 用 SHAKE256 生成，并排除原 TRAIN 和既有 R3、R45 TEST 明文。'
              '按 MSB0 计位，logit ≥ 0 判为 1。'
              'TRAIN 硬预测取逐位多数（平局取 0），BCE 使用 TRAIN Jeffreys 频率。')
    paragraph('每条 TEST 明文贡献一个 [0, 1] 的逐位准确率或一个 [−1, 1] 的 warm − cold 差。'
              '双侧 Hoeffding–Bonferroni 同时区间覆盖三项总体准确率和一项配对差。'
              '绝对半径为 √(ln(2k/α)/(2n))，配对半径为其两倍。n 为实际 TEST 行数，k 为区间数。'
              '覆盖范围条件于本次密钥、初始化种子与已拟合模型的明文抽样。')
    paragraph('可预测要求某模型的准确率下界严格高于近随机带上限且 BCE 小于 TRAIN 频率基线。'
              '近随机要求三条准确率区间完整落在含端点的带内且两项 BCE 改善均不超过上限。'
              'BCE 改善为 TRAIN 频率基线的 TEST BCE 减模型 TEST BCE，与配对 BCE 差一样均为点估计。')

    test = _record(_record(summary.get('test')).get(str(_DEPTH)))
    entries = {name: entry for name in _NAMES if (entry := _record(test.get(name)))}
    heading(f'R{_DEPTH} TEST')
    if not test:
        paragraph(f'R{_DEPTH} TEST 未提交。')
    else:
        boundary = _record(test.get('boundary'))
        decision = _token(boundary.get('decision'))
        paragraph(f'保存的边界判定 · {decision}' if decision != _MISSING else '未保存边界判定。')
        band = _interval(boundary.get('equiv_low'), boundary.get('equiv_high'), 0.)
        if boundary:
            alpha = _number(boundary.get('alpha'))
            level = f'{100 * (1 - alpha):.6g}%' if alpha is not None and 0 < alpha < 1 else _MISSING
            table(('TEST 明文数', '同时置信水平', '区间数', '绝对半径', '配对半径',
                   '近随机带', 'BCE 改善上限'), [
                (_count(boundary.get('test_rows')), level, _count(boundary.get('ci_family')),
                 _metric(boundary.get('absolute_radius')), _metric(boundary.get('paired_radius')),
                 _band_text(band), _metric(boundary.get('max_bce_gain'))),
            ])
        if entries:
            evidence = {key: _record(boundary.get(key)) for key in (
                'bce_gain_point_estimates', 'interval_in_band', 'predictable_by_slot',
                'bce_gain_within_limit')}
            table(('方法', '逐位准确率', '正确位数', '整块全对数', '整块全对率', 'BCE',
                   *(f'模 4 余 {i}' for i in range(4)), '总体同时区间（比例）',
                   'BCE 改善（点估计）', '区间完整落入带内', '满足单臂可预测条件',
                   'BCE 改善在上限内'), [
                (*_score_row(name, entry), _interval_text(_ci(entry)),
                 _metric(evidence['bce_gain_point_estimates'].get(name)),
                 *(_flag(evidence[key].get(name), '是', '否') for key in (
                     'interval_in_band', 'predictable_by_slot', 'bce_gain_within_limit')))
                for name, entry in entries.items()
            ])
            if svg := _results_svg(entries, band):
                figure('r6-results', '总体准确率与同时区间图', svg)
            if any(isinstance(entry.get('per_bit_correct'), list) for entry in entries.values()):
                page.append(f'<div id="per-bit">{_bit_table(entries)}</div>')
                md.extend(('[MSB0 逐位命中计数](index.html#per-bit)', ''))
        pair = _record(_record(test.get('paired')).get('warm-cold'))
        if pair:
            overall = _record(pair.get('overall'))
            table(('配对比较', '准确率差', '同时区间（比例）', 'BCE 差（点估计）'), [
                ('warm − cold', _metric(overall.get('difference')),
                 _interval_text(_ci(overall, -1.)), _metric(pair.get('bce_difference'))),
            ])

    heading('TRAIN 与各臂执行状态')
    arms = {slot: _record(_record(summary.get('arms')).get(slot)) for slot in config.SLOTS}
    curves = {slot: curve for slot, arm in arms.items() if (curve := _curve(arm))}
    if curves:
        figure('train-curves', '在线 TRAIN BCE 图', _curve_svg(curves))
    table(('臂', 'TRAIN 状态', 'TEST 状态', '初始化种子', '完成 epoch', '严格回读',
           '尝试更新', '完成更新', '完成训练前向行'),
          [_arm_row(slot, arm, slot in entries) for slot, arm in arms.items()])

    heading('保存的执行计数')
    counts = {**_record(saved.get('counts')), **_record(summary.get('work'))}
    table(('单位', '尝试', '完成'), [
        (label, _count(counts.get(f'attempted_{kind}')), _count(counts.get(f'completed_{kind}')))
        for kind, label in (('fits', '拟合'), ('real_blocks', '标签与公开 KAT 块'),
                            ('null_words', '空标签'), ('optimizer_updates', '优化器更新'),
                            ('train_presentations', 'TRAIN 呈现'), ('forward_rows', '前向行'),
                            ('test_forward_rows', 'TEST 前向行'))
    ])
    for kind, label in (('retry_count', '重试次数'), ('dev_selections', 'DEV 选择次数')):
        count = _count(summary.get(kind, counts.get(kind)))
        if count != _MISSING:
            paragraph(f'{label} {count}')
    paragraph('— 表示该项未记录或不适用。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    warm_source = _record(summary.get('warm_source'))
    source_sha = _digest(warm_source.get('sha256'))
    source_label = 'R5 源权重（已核验）' if warm_source.get('verified') is True else 'R5 源权重'
    if source_sha == _MISSING:
        source_label = 'R5 源权重（配方）'
        source_sha = _digest(_record(_record(saved.get('recipe')).get('warm_source')).get('sha256'))
    if source_sha != _MISSING:
        paragraph(f'{source_label} SHA-256 {source_sha}')
    panel = _record(_record(summary.get('panel_identities')).get(str(_DEPTH)))
    identities = []
    for split in ('train', 'test'):
        rows = _count(panel.get(f'{split}_rows'))
        field = f'{split}_plaintext_sha256'
        plaintext = _digest(panel.get(field, summary.get(field)))
        label = _digest(panel.get(f'{split}_label_sha256'))
        digest = _digest(panel.get(f'{split}_panel_sha256'))
        if any(value != _MISSING for value in (rows, plaintext, label, digest)):
            identities.append((f'R{_DEPTH} {split.upper()}', rows, plaintext, label, digest))
    if identities:
        table(('面板', '行数', '明文 SHA-256', '标签 SHA-256', '面板 SHA-256'), identities)
    for slot, arm in arms.items():
        sha = _digest(_record(arm.get('selected')).get('sha256'))
        if sha != _MISSING:
            paragraph(f'{slot} 末轮权重 SHA-256 {sha}')
    md.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
