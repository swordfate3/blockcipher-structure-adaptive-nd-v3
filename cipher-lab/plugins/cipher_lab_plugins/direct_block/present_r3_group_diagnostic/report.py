"""Render a single saved PRESENT-80 group diagnostic without I/O or training imports."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import cast

from ..routed_lstm.cross_key_report import _CSS, _count, _source, _svg, _table

_TITLE = 'PRESENT-80 三轮训练分组诊断'
_FLOW = (
    '核对公开 KAT 与确定性回放，使用冻结且互斥的 TRAIN 和 TEST 明文。',
    '用单个初始化种子拟合 K01，只记录常规训练前向得到的预测。',
    '按输出位编号模 4 汇总四组，每个训练轮次记录 BCE、准确率和命中数。',
    '严格回读末轮权重后，在同一 TEST 上评分模型和 TRAIN 常数。',
)
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_COLORS = ('#245d99', '#9a3412', '#08705c', '#743d90')
_DASHES = ('', '8 4', '3 3', '9 3 2 3')
_THRESHOLD = .65
_MISSING = '—'
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}')
_SLOT = re.compile(r'k01-s[0-9]{1,10}')
_SHA = re.compile(r'[0-9a-f]{64}')

Record = dict[str, object]
Row = tuple[str, ...]
Point = tuple[int, float]


def _record(value: object) -> Record:
    return cast(Record, value) if isinstance(value, dict) else {}


def _items(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _epochs(value: object) -> dict[int, Record]:
    points: dict[int, Record] = {}
    repeated: set[int] = set()
    for item in _items(value):
        point = _record(item)
        epoch = point.get('epoch')
        if type(epoch) is not int or epoch <= 0:
            continue
        if epoch in points:
            repeated.add(epoch)
        points[epoch] = point
    return {epoch: points[epoch] for epoch in sorted(points.keys() - repeated)}


def _number(value: object, *, unit: bool = False) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    if not isfinite(number) or number < 0 or (unit and number > 1):
        return None
    return number


def _metric(value: object, *, percent: bool = False) -> str:
    number = _number(value, unit=percent)
    return _MISSING if number is None else format(number, '.4%' if percent else '.8g')


def _counts(record: Record, hits: str, total: str) -> str:
    numerator, denominator = _count(record.get(hits)), _count(record.get(total))
    if numerator == denominator == _MISSING:
        return _MISSING
    return f'{numerator}/{denominator}'


def _public(value: object, pattern: re.Pattern[str] = _TOKEN) -> str:
    return value if isinstance(value, str) and pattern.fullmatch(value) else _MISSING


def _flag(value: object) -> str:
    if type(value) is bool:
        return '是' if value else '否'
    return _public(value)


def _first_pair(points: Sequence[Point]) -> int | None:
    for (epoch, bce), (next_epoch, next_bce) in zip(points, points[1:]):
        if next_epoch == epoch + 1 and bce < _THRESHOLD and next_bce < _THRESHOLD:
            return epoch
    return None


def _group_cell(group: Record) -> str:
    values = (_metric(group.get('bce')), _metric(group.get('accuracy'), percent=True),
              _counts(group, 'correct_bits', 'bits'))
    return ' · '.join(values) if any(value != _MISSING for value in values) else _MISSING


def _score_row(label: str, score: Record) -> Row:
    groups = _record(score.get('groups'))
    return (label, _count(score.get('rows')), _metric(score.get('bce')),
            _metric(score.get('accuracy'), percent=True),
            _counts(score, 'correct_bits', 'total_bits'),
            _metric(score.get('block_accuracy'), percent=True),
            _counts(score, 'correct_blocks', 'rows'),
            *(_metric(_record(groups.get(group)).get('accuracy'), percent=True)
              for group in _GROUPS))


def _method_svg() -> str:
    marks: list[str] = []
    for index, step in enumerate(_FLOW):
        at = 8 + index * 54
        if index:
            marks.append(f'<path d="M450 {at - 16}v12m-4 -4 4 4 4 -4" '
                         'stroke="#64748b" fill="none"/>')
        marks.extend((f'<rect x="120" y="{at}" width="660" height="38" rx="8" fill="#eff6ff" '
                      'stroke="#9cbbd7"/>',
                      f'<text x="450" y="{at + 24}" text-anchor="middle">{escape(step)}</text>'))
    return _svg('method-flow', '训练与评分流程', ' '.join(_FLOW), 218, marks)


def _curve_svg(name: str, title: str, curves: Sequence[Sequence[Point]], *, percent: bool) -> str:
    left, right, top, bottom = 85, 810, 42, 274
    first = min(epoch for curve in curves for epoch, _ in curve)
    last = max(epoch for curve in curves for epoch, _ in curve)
    ceiling = 1. if percent else max(.70, max(value for curve in curves for _, value in curve))

    def x(epoch: int) -> float:
        if first == last:
            return (left + right) / 2
        return left + (epoch - first) / (last - first) * (right - left)

    def y(value: float) -> float:
        return bottom - value / ceiling * (bottom - top)

    marks: list[str] = []
    for step in range(5):
        tick = ceiling * (step / 4)
        height = y(tick)
        label = format(tick, '.0%' if percent else '.3g')
        marks.extend((f'<path d="M{left} {height:.3f}H{right}" stroke="#dbe4ee"/>',
                      f'<text x="{left - 8}" y="{height + 5:.3f}" text-anchor="end">'
                      f'{label}</text>'))
    for epoch in sorted({first + (last - first) * step // 4 for step in range(5)}):
        marks.append(f'<text x="{x(epoch):.3f}" y="296" text-anchor="middle">{epoch}</text>')
    marks.extend(('<text x="448" y="320" text-anchor="middle">训练轮次（epoch）</text>',
                  f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#64748b"/>'))
    if not percent:
        threshold = y(_THRESHOLD)
        marks.extend((f'<line id="bce-threshold" x1="{left}" x2="{right}" y1="{threshold:.3f}" '
                      f'y2="{threshold:.3f}" stroke="#64748b" stroke-dasharray="4 4"/>',
                      f'<text x="{right + 8}" y="{threshold + 5:.3f}">BCE 0.65</text>'))

    for group, (curve, color, dash) in enumerate(zip(curves, _COLORS, _DASHES, strict=True)):
        pattern = f' stroke-dasharray="{dash}"' if dash else ''
        key = left + 180 * group
        marks.extend((f'<path d="M{key} 18h28" stroke="{color}" stroke-width="2"{pattern}/>',
                      f'<text x="{key + 36}" y="23">余 {group}</text>',
                      f'<g data-group="{group}">'))
        runs: list[list[Point]] = []
        for epoch, value in curve:
            if not runs or epoch != runs[-1][-1][0] + 1:
                runs.append([])
            runs[-1].append((epoch, value))
        for run in runs:
            if len(run) > 1:
                coords = ' '.join(f'{x(epoch):.3f},{y(value):.3f}' for epoch, value in run)
                marks.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                             f'stroke-width="2"{pattern}/>')
        for epoch, value in curve:
            detail = _metric(value, percent=percent)
            marks.append(f'<circle cx="{x(epoch):.3f}" cy="{y(value):.3f}" r="2.5" '
                         f'fill="{color}"><title>余 {group} · 第 {epoch} 轮 · {detail}</title>'
                         '</circle>')
        marks.append('</g>')
    return _svg(name, title, '四组中已保存的指标按训练轮次绘制，缺失处断线。', 330, marks)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Return the RunStore report trio from a saved snapshot, including partial evidence."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    counts = _record(saved.get('counts'))
    recipe = _record(saved.get('recipe'))
    arms = _record(summary.get('arms'))
    slots = [name for name in arms if isinstance(name, str) and _SLOT.fullmatch(name)]
    slot = slots[0] if len(slots) == 1 else _MISSING
    arm = _record(arms.get(slot)) if slot != _MISSING else {}
    overall = _epochs(arm.get('train'))
    group_train = _epochs(arm.get('group_train'))
    grouped: dict[int, list[object]] = {epoch: _items(point.get('groups'))
                                        for epoch, point in group_train.items()}

    def group_record(epoch: int, group: int) -> Record:
        groups = grouped.get(epoch, [])
        return _record(groups[group]) if group < len(groups) else {}

    def curves(metric: str) -> list[list[Point]]:
        result: list[list[Point]] = [[], [], [], []]
        for epoch in grouped:
            for group, points in enumerate(result):
                value = _number(group_record(epoch, group).get(metric), unit=metric == 'accuracy')
                if value is not None:
                    points.append((epoch, value))
        return result

    markdown = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def heading(label: str) -> None:
        markdown.extend((f'## {label}', ''))
        page.append(f'<h2>{escape(label)}</h2>')

    def paragraph(text: str) -> None:
        markdown.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        md, html = _table(columns, rows)
        markdown.extend((*md, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        markdown.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}'
                    f'<figcaption>{escape(label)}</figcaption></figure>')

    heading('方法')
    markdown.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    figure('method-flow', '训练与评分流程', _method_svg())
    paragraph('输出为含末白化的三轮绝对密文。位编号从最高位开始（MSB0），每组含 16 位，'
              'logit ≥ 0 时模型预测 1。')
    paragraph('这些记录仅支持描述本次训练中各组达到阈值的时间先后。'
              '机制因果与全轮 PRESENT-80 的表现均超出本报告的证据范围。')

    heading('分组曲线与起步轮次')
    paragraph('重点查看第 20 至 60 轮。起步轮次是连续两个 epoch 的分组 BCE '
              '均严格低于 0.65 时的第一个 epoch。缺失或不连续的记录会中断判断。')
    bce_curves = curves('bce')
    starts = [_first_pair(points) for points in bce_curves]
    earliest = min((epoch for epoch in starts if epoch is not None), default=None)
    paragraph('未达标表示已保存的记录中未见满足条件的一对轮次。差值以最早达标轮次为基准，'
              '差值为 0 的组并列最早。')
    table(('组', '起步轮次', '比最早组晚的轮数'), [
        (f'余 {g}', str(epoch) if epoch is not None else '未达标',
         str(epoch - earliest) if epoch is not None and earliest is not None else _MISSING)
        for g, epoch in enumerate(starts)
    ])
    if any(bce_curves):
        figure('group-bce', '四组在线 TRAIN BCE',
               _curve_svg('group-bce', '在线 TRAIN BCE', bce_curves, percent=False))
    accuracy_curves = curves('accuracy')
    if any(accuracy_curves):
        figure('group-accuracy', '四组在线 TRAIN 逐位准确率',
               _curve_svg('group-accuracy', '在线 TRAIN 逐位准确率', accuracy_curves, percent=True))
    if not any(bce_curves) and not any(accuracy_curves):
        paragraph('分组曲线未记录。')

    epochs = sorted(overall.keys() | group_train.keys())
    if epochs:
        heading('逐轮 TRAIN 记录')
        paragraph('每组单元格依次列出 BCE、逐位准确率和正确位数 / 总位数。')
        table(('轮次', 'TRAIN 行数', '整体 BCE', *(f'余 {g}' for g in range(4))), [
            (str(epoch), _count(group_train.get(epoch, {}).get('rows')),
             _metric(overall.get(epoch, {}).get('train_bce')),
             *(_group_cell(group_record(epoch, group)) for group in range(4)))
            for epoch in epochs
        ])

    heading('末轮 TEST')
    test = _record(summary.get('test'))
    scores = [(label, score) for key, label in (('model', '模型'), ('constant', 'TRAIN 常数'))
              if (score := _record(test.get(key)))]
    if not scores:
        paragraph('TEST 未记录。')
    else:
        paragraph('TRAIN 常数用各位在 TRAIN 中的多数值判位，平局取 0。'
                  '常数 BCE 使用 TRAIN 逐位频率，经 Jeffreys 平滑。')
        table(('方法', 'TEST 行数', 'BCE', '逐位准确率', '正确位数 / 总位数',
               '整块全对率', '全对块数 / 总块数', *(f'余 {g} 准确率' for g in range(4))),
              [_score_row(label, score) for label, score in scores])

    heading('状态、标识与回读记录')
    preflight = _record(summary.get('preflight'))
    panel = _record(summary.get('panel'))
    selected = _record(arm.get('selected'))
    table(('记录', '保存值'), [
        ('运行状态', _public(saved.get('status'))), ('阶段', _public(summary.get('phase'))),
        ('终止原因', _public(summary.get('reason'))), ('方法', _public(summary.get('method'))),
        ('对照运行标识', _public(summary.get('parent_run_id'))),
        ('重试次数', _count(summary.get('retry_count'))),
        ('运行臂', slot), ('密钥编号', _public(arm.get('key_id'))),
        ('初始化种子', _count(arm.get('init_seed', recipe.get('init_seed', recipe.get('seed'))))),
        ('已完成训练轮次', _count(arm.get('epochs_completed'))),
        ('公开 KAT', _flag(summary.get('public_kat'))),
        ('密钥校验', _flag(arm.get('key_verification'))),
        ('人工回放状态', _flag(preflight.get('status'))),
        ('人工回放状态一致', _flag(preflight.get('state_equal'))),
        ('人工回放输出一致', _flag(preflight.get('output_equal'))),
        ('末轮权重严格回读', _flag(arm.get('best_reloaded'))),
        ('保存权重轮次', _count(selected.get('epoch'))),
        ('保存权重路径', f'model/{slot}.pt' if slot != _MISSING and
         selected.get('ref') == f'model/{slot}.pt' else _MISSING),
        ('保存权重 SHA-256', _public(selected.get('sha256'), _SHA)),
        ('接线 SHA-256', _public(arm.get('wiring_sha'), _SHA)),
        ('密钥批次', _public(summary.get('key_batch_id', arm.get('key_batch_id')))),
        ('密钥批次 SHA-256',
         _public(summary.get('key_batch_sha256', arm.get('key_batch_sha256')), _SHA)),
        ('明文面板 SHA-256', _public(panel.get('sha256'), _SHA)),
        ('TRAIN 明文 SHA-256', _public(panel.get('train_sha256'), _SHA)),
        ('TEST 明文 SHA-256', _public(panel.get('test_sha256'), _SHA)),
        ('TRAIN 标签 SHA-256', _public(arm.get('train_label_sha256'), _SHA)),
        ('TEST 标签 SHA-256', _public(arm.get('test_label_sha256'), _SHA)),
        ('TRAIN 明文及标签 SHA-256', _public(arm.get('train_panel_sha256'), _SHA)),
        ('TEST 明文及标签 SHA-256', _public(arm.get('test_panel_sha256'), _SHA)),
    ])
    heading('执行计数')
    table(('单位', '尝试', '完成'), [
        (label, _count(counts.get(f'attempted_{kind}')), _count(counts.get(f'completed_{kind}')))
        for kind, label in (('real_blocks', '真实块（含公开 KAT）'), ('null_words', '空标签'),
                            ('optimizer_updates', '优化器更新'), ('forward_rows', '前向行'))
    ])
    paragraph('— 表示缺少可展示的记录。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    markdown.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></main></body></html>')
    return {'report.md': '\n'.join(markdown).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
