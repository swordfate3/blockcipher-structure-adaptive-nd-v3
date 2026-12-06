"""Render Routed64 reports from a persisted RunStore snapshot."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from typing import cast

from ..routed_lstm.cross_key_report import _CSS, _STATUSES, Row, _count, _source, _svg, _table
from . import config
from .score import CI_FAMILY_SIZE, DECISIONS, Metrics, finite_number, group_limits, saved_test_score

_TITLE = 'Routed64 三算法 R3 密文预测'
_MISSING = '—'
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_SERIES = ('模型', 'TRAIN 常数')
_COLORS = ('#175e93', '#9a3412')
_WORK = (('fits', '拟合'), ('real_blocks', '标签与公开 KAT 块'),
         ('optimizer_updates', '优化器更新'), ('train_presentations', 'TRAIN 呈现'),
         ('test_forward_rows', 'TEST 前向行'), ('forward_rows', '总前向行'))
_FLOW = ('只读重开上一批 R4 的私有合成钥档并验证固定 SHA-256。',
         '核对分域且互不重叠的 TRAIN、TEST 明文 SHA-256 后，才开放标签。',
         '每槽独立拟合，保存并严格回读 e100 检查点后激活该槽。',
         '本槽同钥 TEST 评分与激活证据原子提交后，才开始下一槽。',
         '6 槽全部成功才汇总 R3 的双钥判定。')

type Record = dict[str, object]
type TestRow = tuple[str, Metrics, Metrics, int | float]
type Point = tuple[int, str, float]


def _record(value: object) -> Record:
    return cast(Record, value) if isinstance(value, dict) else {}


def _format(value: object, fmt: str) -> str:
    return format(value, fmt) if finite_number(value) else _MISSING


def _fraction(hits: object, total: object) -> str:
    numerator, denominator = _count(hits), _count(total)
    if _MISSING in (numerator, denominator):
        return _MISSING
    return f'{numerator}/{denominator}'


def _boundary_rows(value: object) -> list[Row]:
    boundary = _record(value)
    grid = boundary.get('tested_rounds')
    ciphers = _record(boundary.get('ciphers'))
    if (not isinstance(grid, list) or any(type(r) is not int for r in grid)
            or grid != list(config.ROUNDS) or set(ciphers) != set(config.CIPHERS)):
        return []
    result: list[Row] = []
    for cipher in config.CIPHERS:
        entry = _record(ciphers[cipher])
        rounds = _record(entry.get('rounds'))
        names = tuple(str(r) for r in config.ROUNDS)
        if set(rounds) != set(names) or 'first_near_random_round' not in entry:
            return []
        decisions: list[str] = []
        for name in names:
            decision = rounds[name]
            if type(decision) is not str or decision not in DECISIONS:
                return []
            decisions.append(decision)
        first = entry['first_near_random_round']
        expected_first = min((r for r in config.ROUNDS if rounds[str(r)] == 'NEAR_RANDOM'),
                             default=None)
        if (first is not None and type(first) is not int) or first != expected_first:
            return []
        result.append((cipher.upper(), *decisions))
    return result


def _test_rows(keys: Record, activated: Record) -> list[TestRow]:
    rows: list[TestRow] = []
    for slot in config.SLOTS:
        # RunStore may retain only reason and the committed test field after a write failure.
        # That field contains the per-slot activation paired with the score at TEST_SCORED.
        if activated.get(slot) is True and (score := saved_test_score(keys.get(slot))) is not None:
            rows.append((slot, *score))
    return rows


def _score_row(slot: str, series: str, metric: Metrics) -> Row:
    return (slot, series, _fraction(metric['correct_bits'], metric['total_bits']),
            f"{metric['accuracy']:.4%}", _fraction(metric['correct_blocks'], metric['rows']),
            f"{metric['block_accuracy']:.4%}", f"{metric['bce']:.8f}",
            f"[{metric['ci_lo']:.4%}, {metric['ci_hi']:.4%}]")


def _diagnostics(slot: str, entry: Record, groups: list[Row], bits: list[Row]) -> None:
    cipher, _, _ = config.CELLS[slot]
    saved_groups = _record(entry.get('groups'))
    for name, (start, stop) in group_limits(cipher).items():
        group = _record(saved_groups.get(name))
        if group.get('start') != start or group.get('stop') != stop:
            continue
        for series, label in zip(('model', 'constant'), _SERIES, strict=True):
            metric = _record(group.get(series))
            if metric:
                groups.append((slot, name, f'{start}–{stop - 1}', label,
                               _fraction(metric.get('correct_bits'), metric.get('total_bits')),
                               _format(metric.get('accuracy'), '.4%')))

    per_bit = _record(entry.get('per_bit'))
    arrays = [per_bit.get(field) for field in
              ('model_correct', 'constant_correct', 'train_ones', 'majority', 'jeffreys_frequency')]
    columns = [array for array in arrays if isinstance(array, list) and len(array) == 64]
    if len(columns) != len(arrays):
        return
    for bit, (model, constant, ones, majority, freq) in enumerate(zip(*columns, strict=True)):
        bits.append((slot, str(bit), _fraction(model, per_bit.get('rows')),
                     _fraction(constant, per_bit.get('rows')),
                     _fraction(ones, per_bit.get('train_rows')), _count(majority),
                     str(freq) if finite_number(freq) else _MISSING))


def _curve(arm: Record) -> list[Point]:
    train = arm.get('train')
    result: list[Point] = []
    if isinstance(train, list):
        for item in train:
            record = _record(item)
            epoch, bce = record.get('epoch'), record.get('train_bce')
            if type(epoch) is int and epoch > 0 and finite_number(bce) and bce >= 0:
                result.append((epoch, _count(record.get('step')), float(bce)))
    return result


def _method_svg() -> str:
    marks = []
    for i, step in enumerate(_FLOW):
        y = 6 + i * 48
        if i:
            marks.append(f'<path d="M450 {y - 14}v10m-4 -4 4 4 4 -4" '
                         'stroke="#64748b" fill="none"/>')
        marks.extend((f'<rect x="60" y="{y}" width="780" height="32" rx="6" fill="#eff6ff"/>',
                      f'<text x="450" y="{y + 22}" text-anchor="middle">{escape(step)}</text>'))
    return _svg('method-flow', '训练与评分流程', ' '.join(_FLOW), 48 * len(_FLOW) - 2, marks)


def _accuracy_svg(rows: Sequence[TestRow]) -> str:
    left, span, top = 150, 710, 52
    bottom = top + 27 * len(rows)
    marks = [f'<text x="{left}" y="20" fill="{_COLORS[0]}">模型</text>',
             f'<text x="{left + 60}" y="20" fill="{_COLORS[1]}">TRAIN 常数</text>']
    for tick in (0, 25, 50, 75, 100):
        x = left + span * tick / 100
        marks.extend((f'<path d="M{x} {top}V{bottom}" stroke="#dbe4ee"/>',
                      f'<text x="{x}" y="45" text-anchor="middle">{tick}%</text>'))
    for i, (slot, model, constant, _) in enumerate(rows):
        mid = top + 13 + 27 * i
        marks.append(f'<text x="{left - 8}" y="{mid + 4}" text-anchor="end">{slot}</text>')
        for j, (metric, label, color) in enumerate(zip((model, constant), _SERIES, _COLORS,
                                                       strict=True)):
            y = mid - 5 + 10 * j
            lo, hi, center = (left + span * metric[f] for f in ('ci_lo', 'ci_hi', 'accuracy'))
            marks.extend((f'<path d="M{lo:.3f} {y}H{hi:.3f}" stroke="{color}"/>',
                          f'<circle cx="{center:.3f}" cy="{y}" r="3.5" fill="{color}">'
                          f'<title>{slot} · {label} · {metric["accuracy"]:.4%}</title></circle>'))
    return _svg('test-accuracy', 'TEST 逐位准确率与同时区间',
                '点和横线表示保存的准确率和区间端点。', bottom + 6, marks)


def _train_svg(curves: dict[str, list[Point]]) -> str:
    left, right, top, bottom = 92, 873, 34, 236
    last = max(epoch for curve in curves.values() for epoch, _, _ in curve)
    upper = max(.01, max(bce for curve in curves.values() for _, _, bce in curve))

    def x(epoch: int) -> float:
        return left + (right - left) * ((epoch - 1) / max(last - 1, 1))

    def y(bce: float) -> float:
        return bottom - (bottom - top) * (bce / upper)

    marks = ['<text x="92" y="23">TRAIN BCE</text>',
             '<text x="475" y="286" text-anchor="middle">epoch</text>']
    for i in range(5):
        value = upper * (i / 4)
        marks.extend((f'<path d="M{left} {y(value):.3f}H{right}" stroke="#dbe4ee"/>',
                      f'<text x="{left - 7}" y="{y(value) + 4:.3f}" text-anchor="end">'
                      f'{value:.4g}</text>'))
    for epoch in sorted({1 + (last - 1) * i // 4 for i in range(5)}):
        marks.append(f'<text x="{x(epoch):.3f}" y="258" text-anchor="middle">{epoch}</text>')
    for row, (slot, curve) in enumerate(curves.items()):
        color = f'hsl({config.SLOTS.index(slot) * 137 % 360} 65% 35%)'
        legend_x = 86 + row % 6 * 133
        legend_y = 301 + row // 6 * 19
        marks.extend((f'<circle cx="{legend_x}" cy="{legend_y}" r="3" fill="{color}"/>',
                      f'<text x="{legend_x + 8}" y="{legend_y + 4}" font-size="12">'
                      f'{slot}</text>'))
        for (old, _, prev_bce), (epoch, _, bce) in zip(curve, curve[1:]):
            if epoch == old + 1:
                marks.append(f'<path d="M{x(old):.3f} {y(prev_bce):.3f}L{x(epoch):.3f} '
                             f'{y(bce):.3f}" fill="none" stroke="{color}"/>')
        for epoch, _, bce in curve:
            marks.append(f'<circle cx="{x(epoch):.3f}" cy="{y(bce):.3f}" r="2.5" '
                         f'fill="{color}"><title>{slot} · epoch {epoch} · BCE {bce}</title>'
                         '</circle>')
    height = 300 + 19 * ((len(curves) + 5) // 6)
    return _svg('train-curves', '在线 TRAIN BCE', '每个点为保存的 epoch 读数。', height, marks)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render saved decisions, committed TEST diagnostics, and online TRAIN curves."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    test, arms = _record(summary.get('test')), _record(summary.get('arms'))
    keys, activated = _record(test.get('keys')), _record(test.get('activated'))
    status, phase = saved.get('status'), summary.get('phase')
    state = [status if type(status) is str and status in _STATUSES else 'UNKNOWN']
    for value in (phase, summary.get('reason')):
        if type(value) is str and _TOKEN.fullmatch(value):
            state.append(value)

    md = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def heading(title: str) -> None:
        md.extend((f'## {title}', ''))
        page.append(f'<h2>{escape(title)}</h2>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    paragraph(' / '.join(state))
    paragraph(f'配方 {config.METHOD} · 运行标识 {config.RUN_ID}')
    paragraph('本次仅评估 R3（三轮），每种算法使用两把合成钥并从头拟合。')
    paragraph(f'本次补测根据上一批 R4（{config.R4_RUN_ID}）的结果安排，'
              '是同钥、同明文面板的探索性对照。判定范围限于本次 R3。')
    heading('训练与评分流程')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    figure('method-flow', '流程图', _method_svg())
    paragraph('模型按 logit ≥ 0 判 1。TRAIN 常数按同钥 TRAIN 标签逐位多数判定（平局取 0），'
              '基线 BCE 使用同钥 TRAIN 的 Jeffreys 频率。整块全对要求 64 位同时正确。')
    paragraph(f'计划每槽 {config.TEST_ROWS:,} 条 TEST 明文。模型与常数共 {CI_FAMILY_SIZE} 个'
              '双侧 95% Hoeffding–Bonferroni 同时区间，以每条 TEST 明文的正确位比例为单位。'
              '区间条件于固定钥与单次拟合。逐位与分组仅作诊断。')
    paragraph('两钥模型区间各自完整落入 [49%, 51%] 且 BCE 增益各自 ≤ 0.005 时判近随机。'
              '两钥模型区间下界各自 > 51% 且 BCE 增益各自 > 0 时判可预测。'
              '其余情形判不确定。BCE 增益 = 常数 BCE − 模型 BCE。')

    heading('R3 双钥判定')
    results = _test_rows(keys, activated)
    boundary: list[Row] = []
    if (status == 'SUCCEEDED' and phase == 'COMPLETE' and len(results) == len(config.SLOTS)
            and set(keys) == set(activated) == set(config.SLOTS)):
        boundary = _boundary_rows(test.get('boundary'))
    if boundary:
        table(('算法', 'R3 判定'), boundary)
    else:
        paragraph('未记录完整成功矩阵的 R3 判定。')

    heading('已提交 TEST 诊断')
    if status in ('STOPPED', 'FAILED'):
        paragraph('中止或失败时，仅展示已提交的逐槽 TEST 评分。')
    if results:
        table(('槽', '预测', '正确位/总位', '逐位准确率', '全对块/明文', '整块全对率', 'BCE',
               '95% 同时区间'),
              [_score_row(slot, series, metric) for slot, model, constant, _ in results
               for series, metric in zip(_SERIES, (model, constant), strict=True)])
        table(('槽', 'BCE 增益'), [(s, f'{gain:.8f}') for s, _, _, gain in results])
        figure('test-accuracy', 'TEST 逐位准确率图', _accuracy_svg(results))
        group_rows: list[Row] = []
        bit_rows: list[Row] = []
        for slot, *_ in results:
            _diagnostics(slot, _record(keys[slot]), group_rows, bit_rows)
        if group_rows:
            table(('槽', '诊断组', 'MSB0 位范围', '预测', '正确位/总位', '准确率'), group_rows)
        if bit_rows:
            table(('槽', 'MSB0 位', '模型命中/明文', '常数命中/明文', 'TRAIN 1 数/明文',
                   '多数', 'Jeffreys 频率'), bit_rows)
    else:
        paragraph('暂无已激活且完成的逐钥 TEST 评分。')

    heading('在线 TRAIN BCE')
    curves = {slot: curve for slot in config.SLOTS if (curve := _curve(_record(arms.get(slot))))}
    if curves:
        figure('train-curves', '在线 TRAIN BCE 图', _train_svg(curves))
        table(('槽', 'epoch', '已完成更新', 'BCE'), [
            (slot, str(epoch), step, f'{bce:.8f}') for slot, curve in curves.items()
            for epoch, step, bce in curve
        ])
    else:
        paragraph('未记录在线 TRAIN BCE。')

    heading('保存的执行计数')
    work = {**_record(test.get('work')), **_record(saved.get('counts')),
            **_record(summary.get('work'))}
    if work:
        table(('单位', '尝试', '完成'), [
            (label, _count(work.get(f'attempted_{field}')), _count(work.get(f'completed_{field}')))
            for field, label in _WORK
        ])
        for field, label in (('retry_count', '重试次数'), ('dev_selections', 'DEV 选择次数')):
            if (number := _count(work.get(field, summary.get(field)))) != _MISSING:
                paragraph(f'{label} {number}')
        paragraph('— 表示计数未记录。')
    else:
        paragraph('未记录执行计数。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    page.append('</main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
