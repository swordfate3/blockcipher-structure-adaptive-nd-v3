"""Render the public R4/R5 report from the supplied RunStore snapshot."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import Any

from ..routed_lstm.cross_key_report import _CSS, Row, _count, _source, _svg, _table

SavedRun = dict[str, object]
Record = dict[str, Any]
Curve = list[tuple[int, float]]

_TITLE = 'PRESENT-80 同钥三轮至四、五轮迁移'
_ROUNDS = ('4', '5')
_SLOTS = tuple(f'r{depth}-{arm}' for depth in _ROUNDS for arm in ('warm', 'cold'))
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_MISSING = '—'
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_COLORS = {'r4-warm': '#18745b', 'r4-cold': '#a14a18', 'r5-warm': '#245d99',
           'r5-cold': '#833c81', 'constant': '#5b6472'}
_FLOW = (
    '按原批序使用 K01 的留存 TRAIN 明文，各轮只学习本轮含末白化的密文。',
    '每轮 warm 只继承同一 R3 残差模型的前三个块。cold 从头初始化。',
    '同轮共享新增块、读出初始化与 FP32 RMSprop 设置，全部参数可更新。',
    '四臂计划各拟合 100 epoch。全部严格回读末轮权重后才生成两轮 TEST 标签。',
    '四臂使用同一新 TEST 明文面板，按同一明文比较各轮的 warm 与 cold。',
)


def _record(value: object) -> Record:
    return value if isinstance(value, dict) else {}


def _number(value: object) -> float | None:
    if isinstance(value, int) and not isinstance(value, bool):
        # Finite floats are required by the saved schema. Metrics also sometimes use ints.
        if value.bit_length() < 1024:
            return float(value)
    elif isinstance(value, float) and isfinite(value):
        return value
    return None


def _metric(value: object, fmt: str = '') -> str:
    number = _number(value)
    return format(number, fmt) if number is not None else _MISSING


def _token(value: object) -> str:
    return value if isinstance(value, str) and _TOKEN.fullmatch(value) else _MISSING


def _flag(value: object, yes: str, no: str) -> str:
    return yes if value is True else no if value is False else _MISSING


def _digest(value: object) -> str:
    return value if isinstance(value, str) and _SHA256.fullmatch(value) else _MISSING


def _fraction(numerator: object, denominator: object) -> str:
    hits, total = _count(numerator), _count(denominator)
    return f'{hits}/{total}' if hits != _MISSING or total != _MISSING else _MISSING


def _group(entry: Record, group: str) -> Record:
    return _record(_record(entry.get('groups')).get(group))


def _label(name: str) -> str:
    return 'TRAIN 常数' if name == 'constant' else name


def _method_svg() -> str:
    marks = []
    for i, step in enumerate(_FLOW):
        y = 2 + i * 52
        if i:
            marks.append(f'<path d="M450 {y - 15}v12m-4 -4 4 4 4 -4" '
                         'fill="none" stroke="#64748b"/>')
        marks.extend((f'<rect x="70" y="{y}" width="760" height="36" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="450" y="{y + 23}" text-anchor="middle">{escape(step)}</text>'))
    return _svg('method-flow', '训练与评分流程', ' '.join(_FLOW), 252, marks)


def _curve(arm: Record) -> Curve:
    points: Curve = []
    raw = arm.get('train')
    if isinstance(raw, list):
        for value in raw:
            point = _record(value)
            epoch, bce = point.get('epoch'), _number(point.get('train_bce'))
            if type(epoch) is int and epoch > 0 and bce is not None and bce >= 0:
                points.append((epoch, bce))
    return points


def _curve_svg(curves: dict[str, Curve]) -> str:
    left, right, top, bottom = 80, 860, 38, 240
    last = max(epoch for curve in curves.values() for epoch, _ in curve)
    upper = max(.01, max(bce for curve in curves.values() for _, bce in curve))

    def x(epoch: int) -> float:
        return left + (right - left) * (epoch - 1) / max(last - 1, 1)

    def y(bce: float) -> float:
        return bottom - (bottom - top) * (bce / upper)

    marks = ['<text x="80" y="20">TRAIN BCE</text>',
             '<text x="470" y="286" text-anchor="middle">epoch</text>']
    for i in range(5):
        value = upper * (i / 4)
        height = y(value)
        marks.extend((f'<path d="M{left} {height:.3f}H{right}" stroke="#dbe4ee"/>',
                      f'<text x="72" y="{height + 5:.3f}" text-anchor="end">{value:.4g}</text>'))
    for epoch in sorted({1 + (last - 1) * i // 4 for i in range(5)}):
        marks.append(f'<text x="{x(epoch):.3f}" y="262" text-anchor="middle">{epoch}</text>')
    for i, (slot, curve) in enumerate(curves.items()):
        color = _COLORS[slot]
        dash = ' stroke-dasharray="6 4"' if slot.endswith('cold') else ''
        legend = 220 + i * 155
        marks.extend((f'<path d="M{legend} 16h22" stroke="{color}"{dash}/>',
                      f'<text x="{legend + 28}" y="21">{slot}</text>'))
        coords = ' '.join(f'{x(epoch):.3f},{y(bce):.3f}' for epoch, bce in curve)
        marks.append(f'<polyline data-arm="{slot}" points="{coords}" fill="none" '
                     f'stroke="{color}" stroke-width="2"{dash}/>')
        for epoch, bce in curve:
            marks.append(f'<circle cx="{x(epoch):.3f}" cy="{y(bce):.3f}" r="2" fill="{color}">'
                         f'<title>{slot} · epoch {epoch} · BCE {bce:.8g}</title></circle>')
    return _svg('train-curves', '在线 TRAIN BCE', '每个点对应一个已保存的完整 epoch。', 300, marks)


def _results_svg(depth: str, entries: dict[str, Record]) -> str:
    marks: list[str] = []
    y = 30
    for group, title in zip(('overall', *_GROUPS), ('总体', *(f'模 4 余 {i}' for i in range(4))),
                            strict=True):
        marks.append(f'<text x="20" y="{y}" font-weight="bold">{title}</text>')
        y += 22
        for arm, entry in entries.items():
            values = entry if group == 'overall' else _group(entry, group)
            accuracy = _number(values.get('accuracy'))
            if accuracy is None or not 0 <= accuracy <= 1:
                continue
            label, percent = _label(arm), f'{accuracy:.4%}'
            marks.extend((f'<text x="20" y="{y}">{label}</text>',
                          f'<rect x="160" y="{y - 13}" width="500" height="15" fill="#eef3f9"/>',
                          f'<rect x="160" y="{y - 13}" width="{500 * accuracy:.6f}" height="15" '
                          f'fill="{_COLORS[arm]}" data-arm="{arm}" data-group="{group}">'
                          f'<title>{title} · {label} · {percent}</title></rect>',
                          f'<text x="680" y="{y}">{percent}</text>'))
            y += 22
        y += 12
    return _svg(f'r{depth}-results', f'R{depth} TEST 逐位准确率',
                '以 0% 至 100% 绘制保存的准确率。分组按 MSB0 位编号模 4。', y, marks)


def _entries(test: Record, depth: str) -> dict[str, Record]:
    entries = {}
    for arm in ('warm', 'cold', 'constant'):
        name = arm if arm == 'constant' else f'r{depth}-{arm}'
        entry = _record(test.get(name)) or _record(test.get(arm))
        if entry:
            entries[name] = entry
    return entries


def _score_row(name: str, entry: Record) -> Row:
    groups = [_group(entry, group) for group in _GROUPS]
    return (_label(name), _metric(entry.get('accuracy'), '.4%'),
            _fraction(entry.get('correct_bits'), entry.get('total_bits')),
            _fraction(entry.get('correct_blocks'), entry.get('rows')),
            _metric(entry.get('block_accuracy'), '.4%'), _metric(entry.get('bce'), '.8g'),
            *(f"{_fraction(g.get('correct_bits'), g.get('total_bits'))} · "
              f"{_metric(g.get('accuracy'), '.4%')}" if g else _MISSING for g in groups))


def _bit_table(entries: dict[str, Record]) -> str:
    def bit_value(entry: Record, key: str, bit: int) -> object:
        values = entry.get(key)
        return values[bit] if isinstance(values, list) and len(values) == 64 else None

    baseline = entries.get('constant', {})
    cols = ('MSB0 位', *(_label(arm) for arm in entries), 'TRAIN 1 数', '多数', 'Jeffreys 频率')
    rows = []
    for bit in range(64):
        hits = [bit_value(entry, 'per_bit_correct', bit) for entry in entries.values()]
        hit_counts = [_fraction(hit, entry.get('rows')) if hit is not None else _MISSING
                      for hit, entry in zip(hits, entries.values(), strict=True)]
        rows.append((str(bit), *hit_counts,
                     _fraction(bit_value(baseline, 'train_ones', bit), baseline.get('train_rows')),
                     _count(bit_value(baseline, 'majority', bit)),
                     _metric(bit_value(baseline, 'jeffreys_frequency', bit), '.8g')))
    _, html = _table(cols, rows)
    return f'<details><summary>MSB0 逐位命中计数与 TRAIN 常数</summary>{html}</details>'


def report_files(saved: SavedRun) -> dict[str, bytes]:
    """Render only saved evidence, including a single scored round on a partial run."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    recovery = _record(summary.get('recovery'))
    status = [_token(saved.get('status'))]
    for field in ('phase', 'reason', 'public_kat'):
        value = _token(summary.get(field, recovery.get(field)))
        if value != _MISSING:
            status.append(f'公开 KAT {value}' if field == 'public_kat' else value)
    active = summary.get('active_slot', recovery.get('active_slot'))
    if active in _SLOTS:
        status.append(f'当前臂 {active}')
    panel = _record(summary.get('active_panel', recovery.get('active_panel')))
    if panel.get('rounds') in (4, 5) and panel.get('split') in ('train', 'test'):
        status.append(f"当前面板 R{panel['rounds']} {panel['split'].upper()}")
    admission = _flag(summary.get('test_admitted', recovery.get('test_admitted')), '是', '否')
    if admission != _MISSING:
        status.append(f'TEST 准入 {admission}')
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

    paragraph(' / '.join(status))
    heading('方法')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    figure('method-flow', '训练与评分流程图', _method_svg())
    paragraph('输入为 16 × 4 的 MSB0 明文位。每轮增加一块两层、宽度 300 的单向 LSTM，'
              '块间沿用 PRESENT 接线，自第三块起逐 token 加残差。'
              '批量 250，保留尾批，以末轮权重评分。')
    paragraph('logit ≥ 0 判为 1。TRAIN 常数以当轮 TRAIN 逐位多数为硬预测（平局取 0），'
              'BCE 使用 Jeffreys 频率 (1 的个数 + 0.5) / (TRAIN 行数 + 1)。')
    paragraph('结论范围为单把合成钥 K01、单次初始化、本次明文面板和固定训练预算。')
    paragraph('每条共同 TEST 明文贡献一个 [−1, 1] 内的逐位准确率差。两项预设 warm − cold '
              '比较采用双侧 95% 同时 Hoeffding–Bonferroni 区间，半径 √(2 ln(80)/n)，'
              'n 为当轮 TEST 明文数。BCE 差为点估计。')

    records = _record(summary.get('test', recovery.get('test')))
    tests = {depth: _record(records.get(depth)) or _record(records.get(f'r{depth}'))
             for depth in _ROUNDS}
    reports = {depth: _entries(test, depth) for depth, test in tests.items()}
    for depth, entries in reports.items():
        label = f'R{depth} TEST'
        heading(label)
        if not entries:
            paragraph(f'{label} 未提交。')
            continue
        table(('方法', '逐位准确率', '正确位数', '整块全对数', '整块全对率', 'BCE',
               *(f'模 4 余 {i}' for i in range(4))),
              [_score_row(name, entry) for name, entry in entries.items()])
        figure(f'r{depth}-results', '总体与分组准确率图', _results_svg(depth, entries))
        if any(isinstance(entry.get('per_bit_correct'), list) for entry in entries.values()):
            page.append(_bit_table(entries))
        pair = _record(_record(tests[depth].get('paired')).get('warm-cold'))
        overall = _record(pair.get('overall'))
        lo, hi = _number(overall.get('ci_lo')), _number(overall.get('ci_hi'))
        if overall and lo is not None and hi is not None:
            table(('配对比较', '准确率差', '95% 同时区间（比例）', 'BCE 差'), [
                ('warm − cold', _metric(overall.get('difference')), f'[{lo}, {hi}]',
                 _metric(pair.get('bce_difference'))),
            ])
            if lo > 0:
                paragraph('区间支持本次 warm 的逐位准确率较高。')
            elif hi < 0:
                paragraph('区间支持本次 cold 的逐位准确率较高。')
            else:
                paragraph('区间含 0，本次比较的方向尚未建立。')

    heading('TRAIN 与各臂执行状态')
    arms = _record(summary.get('arms', recovery.get('arms')))
    curves = {slot: curve for slot in _SLOTS if (curve := _curve(_record(arms.get(slot))))}
    if curves:
        figure('train-curves', '在线 TRAIN BCE 图', _curve_svg(curves))
    fit_rows: list[Row] = []
    for slot in _SLOTS:
        arm = _record(arms.get(slot))
        fit = _record(arm.get('prepared_counts'))
        curve = curves.get(slot, [])
        test_state = _token(arm.get('test_status'))
        if test_state == _MISSING:
            test_state = ('已计分' if slot in reports[slot[1]]
                          else _flag(arm.get('test_activated'), '已激活', '未激活'))
        train_state = _token(arm.get('train_status'))
        if train_state == _MISSING:
            train_state = _flag(arm.get('fit_completed'), '完成', '未完成')
            if arm.get('fit_attempted') is False:
                train_state = '未开始'
        raw = arm.get('train')
        last_step = _record(raw[-1]).get('step') if isinstance(raw, list) and raw else None
        fit_rows.append((slot, train_state, test_state, _count(arm.get('epochs_completed')),
                         _metric(curve[0][1]) if curve else _MISSING,
                         _metric(curve[-1][1]) if curve else _MISSING,
                         _count(last_step), _count(fit.get('attempted_optimizer_updates')),
                         _count(fit.get('completed_optimizer_updates')),
                         _count(fit.get('completed_forward_rows')),
                         _flag(arm.get('best_reloaded'), '通过', '未回读')))
    table(('臂', 'TRAIN 状态', 'TEST 状态', '完成 epoch', '首个 BCE', '末个 BCE',
           '末次保存更新', '尝试更新', '完成更新', '完成训练前向行', '严格回读'), fit_rows)

    heading('保存的执行计数')
    counts = {**_record(saved.get('counts')), **_record(summary.get('work', recovery.get('work')))}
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
    paragraph('— 表示该项未记录。')
    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    warm_source = _record(summary.get('warm_source'))
    recipe_source = _record(_record(saved.get('recipe')).get('warm_source'))
    source_label = 'R3 源权重（已核验）' if warm_source.get('verified') is True else 'R3 源权重'
    source_digest = _digest(warm_source.get('sha256', summary.get('source_checkpoint_sha256')))
    if source_digest == _MISSING:
        source_label = 'R3 源权重（配方）'
        source_digest = _digest(recipe_source.get('sha256'))
    for label, digest in (
        (source_label, source_digest),
        ('TRAIN 明文', _digest(summary.get('train_plaintext_sha256'))),
        ('TEST 明文', _digest(summary.get('test_plaintext_sha256'))),
    ):
        if digest != _MISSING:
            paragraph(f'{label} SHA-256 {digest}')
    panels = _record(summary.get('panel_identities'))
    identities = []
    for depth in _ROUNDS:
        ident = _record(panels.get(f'r{depth}')) or _record(panels.get(depth))
        for split in ('train', 'test'):
            rows = _count(ident.get(f'{split}_rows'))
            hashes = tuple(_digest(ident.get(f'{split}_{field}_sha256'))
                           for field in ('plaintext', 'label', 'panel'))
            if any(value != _MISSING for value in (rows, *hashes)):
                identities.append((f'r{depth} {split.upper()}', rows, *hashes))
    if identities:
        table(('面板', '行数', '明文 SHA-256', '标签 SHA-256', '面板 SHA-256'), identities)
    for slot in _SLOTS:
        digest = _digest(_record(_record(arms.get(slot)).get('selected')).get('sha256'))
        if digest != _MISSING:
            paragraph(f'{slot} 末轮权重 SHA-256 {digest}')
    md.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
