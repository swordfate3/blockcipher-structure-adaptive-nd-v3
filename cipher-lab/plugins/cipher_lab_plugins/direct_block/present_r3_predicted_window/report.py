"""Render the predicted-window report from the committed RunStore snapshot."""
from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape

from ..present_r45_transfer.report import (
    _digest,
    _flag,
    _fraction,
    _metric,
    _number,
    _record,
    _token,
)
from ..routed_lstm.cross_key_report import _CSS, _REASONS, Row, _count, _source, _svg, _table

_TITLE = 'PRESENT-80 三轮预测窗口区分'
_SLOTS = (('true', 'A'), ('predicted', 'B'))
_ARMS = ('A', 'B', 'C')
_CONTRASTS = ('B-A', 'C-A')
_SPLITS = ('train', 'dev', 'test')
_PHASES = (
    'ADMISSION', 'DEVICE', 'RUNTIME', 'KAT', 'PREDICTOR_SOURCE', 'PANELS', 'MODEL', 'FIT',
    'TRAIN', 'FINAL_SAVE',
    'FIT_COMPLETE', 'BEST_RELOAD', 'DEV', 'DEV_FORWARD', 'DEV_SCORE', 'DEV_SCORED',
    'TEST_A_FORWARD', 'TEST_B_FORWARD', 'TEST_C_FORWARD', 'TEST_SCORE', 'FINALIZE', 'COMPLETE',
    *(f'{split.upper()}_{stage}' for split in _SPLITS
      for stage in ('LABELS', 'WINDOWS', 'WINDOWS_READY')),
)
_PUBLIC_REASONS = (*_REASONS, 'RELOAD_FAILED', 'CLAIM_FAILED',
                   *(f'{phase}_FAILED' for phase in _PHASES if phase != 'COMPLETE'))
_FLOW = (
    '配对面板：固定一把合成钥，构造真窗与预测窗。每行左、右端各取 MSB0 第 0–15 位。',
    '冻结预测器：每次只读一个端点的明文位，以 logit ≥ 0 生成硬位。',
    '两次拟合：A 用真窗，B 用预测窗。严格回读两份末轮权重，DEV 仅作诊断。',
    '同序 TEST：A 读真窗，B 和 C 读预测窗，C 复用 A 权重。',
)


def _method_svg() -> str:
    marks = []
    for i, step in enumerate(_FLOW):
        y = i * 50 + 2
        if i:
            marks.append(f'<path d="M450 {y - 14}v12m-4 -4 4 4 4 -4" '
                         'fill="none" stroke="#64748b"/>')
        marks.extend((f'<rect x="2" y="{y}" width="896" height="35" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="22" y="{y + 23}">{escape(step)}</text>'))
    return _svg('method-flow', '训练与评分流程', ' '.join(_FLOW), 189, marks)


def _interval_svg(entries: Sequence[tuple[str, object, object, object]]) -> str:
    marks = []

    def x(value: float) -> float:
        return 480 + 360 * value

    for y, (name, mean, left, right) in enumerate(entries, 1):
        point, lo, hi = _number(mean), _number(left), _number(right)
        level = y * 26
        marks.append(f'<text x="12" y="{level + 5}">{escape(name)}</text>')
        if lo is not None and hi is not None and -1. <= lo <= hi <= 1.:
            marks.append(f'<path d="M{x(lo):.3f} {level}H{x(hi):.3f}" stroke="#175e93" '
                         'stroke-width="3"/>')
        if point is not None and -1. <= point <= 1.:
            marks.append(f'<circle cx="{x(point):.3f}" cy="{level}" r="4" fill="#14253a"/>')
    axis = (len(entries) + 1) * 26
    marks.append(f'<path d="M120 {axis}H840" stroke="#64748b"/>')
    for tick in (-1., -.5, 0., .5, 1.):
        marks.append(f'<text x="{x(tick):.3f}" y="{axis + 20}" text-anchor="middle">'
                     f'{tick:.0%}</text>')
    return _svg('test-intervals', 'TEST 点估计与同时区间', '圆点与线段分别为保存的估计与区间。',
                axis + 30, marks)


def _counts(entry: dict[str, object], *fields: str) -> list[int] | None:
    counts = []
    for field in fields:
        value = entry.get(field)
        if type(value) is not int or value < 0:
            return None
        counts.append(value)
    return counts


def _valid_interval(entry: dict[str, object], field: str, minimum: float = 0.) -> bool:
    lo, point, hi = (_number(entry.get(name)) for name in ('ci_lo', field, 'ci_hi'))
    return (lo is not None and point is not None and hi is not None
            and minimum <= lo <= point <= hi <= 1.)


def _valid_arm(arm: dict[str, object], rows: int) -> bool:
    counts = _counts(arm, 'rows', 'correct', 'tp', 'tn', 'fp', 'fn')
    bce = _number(arm.get('bce'))
    if counts is None or bce is None or bce < 0 or not _valid_interval(arm, 'accuracy'):
        return False
    n, correct, tp, tn, fp, fn = counts
    return (n == rows and correct == tp + tn and tp + fn == tn + fp == rows // 2
            and _number(arm.get('accuracy')) == correct / rows
            and _number(arm.get('positive_recall')) == tp / (tp + fn)
            and _number(arm.get('negative_recall')) == tn / (tn + fp))


def _valid_window(window: dict[str, object], rows: int) -> bool:
    counts = _counts(window, 'rows', 'correct_bits', 'total_bits', 'correct_ends',
                     'total_ends', 'correct_pairs')
    if counts is None or not _valid_interval(window, 'pair_accuracy'):
        return False
    n, bits, total_bits, ends, total_ends, pairs = counts
    if not (n == rows and total_bits == 32 * rows and total_ends == 2 * rows
            and bits <= total_bits and ends <= total_ends and pairs <= rows
            and _number(window.get('pair_accuracy')) == pairs / rows):
        return False
    per_bit = window.get('per_bit_correct')
    if (not isinstance(per_bit, list) or len(per_bit) != 32
            or any(type(count) is not int or not 0 <= count <= rows for count in per_bit)
            or sum(per_bit) != bits):
        return False
    groups = _record(window.get('groups'))
    errors = [0, 0, 0]
    for name in ('positive', 'negative'):
        counts = _counts(_record(groups.get(name)), 'rows', 'bit_errors', 'end_errors',
                         'pair_errors')
        if counts is None:
            return False
        n, bit_errors, end_errors, pair_errors = counts
        if not (n == rows // 2 and pair_errors <= n and pair_errors <= end_errors <= 2 * pair_errors
                and end_errors <= bit_errors <= 16 * end_errors):
            return False
        errors = [a + b for a, b in zip(errors, counts[1:], strict=True)]
    return errors == [total_bits - bits, total_ends - ends, rows - pairs]


def _committed_test(status: object, summary: dict[str, object],
                    recipe: dict[str, object]) -> dict[str, object]:
    # The owner commits TEST atomically with the successful terminal snapshot.
    if (status != 'SUCCEEDED' or summary.get('phase') != 'COMPLETE'
            or summary.get('test_admitted') is not True):
        return {}
    sizes = _counts(_record(recipe.get('split_rows')), *_SPLITS)
    if sizes is None or not all(sizes) or sizes[-1] % 2:
        return {}
    rows = sizes[-1]
    test = _record(summary.get('test'))
    arms, paired, window, decision = (_record(test.get(name))
                                      for name in ('arms', 'paired', 'window', 'decision'))
    arm = {name: _record(arms.get(name)) for name in _ARMS}
    if (not all(_valid_arm(entry, rows) for entry in arm.values())
            or not _valid_window(window, rows)):
        return {}
    lo = _number(arm['A'].get('ci_lo'))
    assert lo is not None  # Checked by _valid_arm.
    above_chance = lo > .5
    if (decision.get('a_above_chance') is not above_chance
            or any(_number(decision.get(field)) != expected for field, expected in
                   (('alpha', .05), ('ci_family', 6), ('chance', .5), ('margin', .02)))):
        return {}
    band = _record(decision.get('within_band'))
    for name in _CONTRASTS:
        entry = _record(paired.get(name))
        counts = _counts(entry, 'wins', 'losses', 'ties')
        if counts is None or not _valid_interval(entry, 'difference', -1.):
            return {}
        wins, losses, ties = counts
        baseline, candidate = arm['A']['correct'], arm[name[0]]['correct']
        if (wins + losses + ties != rows or wins > rows - baseline or losses > baseline
                or wins - losses != candidate - baseline
                or _number(entry.get('difference')) != (wins - losses) / rows
                or (name == 'C-A' and wins + losses > rows - window['correct_pairs'])):
            return {}
        lo, hi = _number(entry.get('ci_lo')), _number(entry.get('ci_hi'))
        assert lo is not None and hi is not None  # Checked by _valid_interval.
        expected_band = -.02 <= lo <= hi <= .02 if above_chance else None
        if name not in band or band[name] is not expected_band:
            return {}
    return test


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render committed metrics and available execution evidence without I/O or rescoring."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    recipe = _record(saved.get('recipe'))
    status = [_token(saved.get('status'))]
    for field in ('phase', 'reason', 'public_kat', 'active_slot'):
        value = _token(summary.get(field))
        if field == 'reason' and value not in _PUBLIC_REASONS:
            continue
        if field == 'active_slot' and summary.get(field) in ('true', 'predicted'):
            value = str(summary[field])
        if value != '—':
            status.append(value)
    md = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def heading(text: str) -> None:
        md.extend((f'## {text}', ''))
        page.append(f'<h2>{escape(text)}</h2>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, text: str, svg: str) -> None:
        md.extend((f'[{text}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    paragraph(' / '.join(status))
    heading('方法')
    md.extend((*(f'- {step}' for step in _FLOW), ''))
    figure('method-flow', '训练与评分流程图', _method_svg())
    paragraph('真实窗口来自含末白化的三轮密文。分类器输入为拼接后的 32 个硬位，'
              '分类 logit ≥ 0 判为正。两次拟合均使用 32→128→128→1 FP32 ReLU MLP。')
    paragraph('六项双侧 95% Hoeffding–Bonferroni 同时参考区间覆盖三臂准确率、两项逐对差'
              '与双端全对率。观测单位为配对行，取值宽度分别为 1、2、1。区间为条件于单把合成钥、'
              '本次采样（含端点无放回约束）和已拟合模型的探索性参考。')
    paragraph('探索性判据：A 的区间下界高于平衡标签的 50% 参照时，分别检查两项差异的区间'
              '是否完整落在 ±2 个百分点内。')

    heading('TEST')
    test = _committed_test(saved.get('status'), summary, recipe)
    arms = _record(test.get('arms'))
    paired = _record(test.get('paired'))
    window = _record(test.get('window'))
    intervals: list[tuple[str, object, object, object]] = []
    arm_rows = []
    for name in _ARMS:
        if entry := _record(arms.get(name)):
            arm_rows.append((name, _fraction(entry.get('correct'), entry.get('rows')),
                             _metric(entry.get('accuracy'), '.4%'),
                             _metric(entry.get('bce'), '.8g'),
                             _metric(entry.get('positive_recall'), '.4%'),
                             _metric(entry.get('negative_recall'), '.4%'),
                             *(_count(entry.get(field)) for field in ('tp', 'tn', 'fp', 'fn'))))
            intervals.append((name, entry.get('accuracy'), entry.get('ci_lo'), entry.get('ci_hi')))
    if arm_rows:
        table(('臂', '正确对数', '准确率', 'BCE', '正类召回', '负类召回', 'TP', 'TN', 'FP', 'FN'),
              arm_rows)
    pair_rows = []
    for name in _CONTRASTS:
        if entry := _record(paired.get(name)):
            pair_rows.append((name, _metric(entry.get('difference'), '+.4%'),
                              *(_count(entry.get(field)) for field in ('wins', 'losses', 'ties'))))
            intervals.append((name, entry.get('difference'),
                              entry.get('ci_lo'), entry.get('ci_hi')))
    if pair_rows:
        table(('配对差', '准确率差', '+1 对数', '−1 对数', '0 对数'), pair_rows)
    if window:
        table(('窗口命中', '命中/总数'), [
            ('逐位', _fraction(window.get('correct_bits'), window.get('total_bits'))),
            ('单端全对', _fraction(window.get('correct_ends'), window.get('total_ends'))),
            ('双端全对', _fraction(window.get('correct_pairs'), window.get('rows'))),
        ])
        groups = _record(window.get('groups'))
        if groups:
            table(('标签分组', '对数', '误位数', '误端数', '误对数'), [
                (label, *(_count(entry.get(field)) for field in
                          ('rows', 'bit_errors', 'end_errors', 'pair_errors')))
                for name, label in (('positive', '正类'), ('negative', '负类'))
                if (entry := _record(groups.get(name)))
            ])
        intervals.append(('双端全对', window.get('pair_accuracy'),
                          window.get('ci_lo'), window.get('ci_hi')))
    if intervals:
        table(('指标', '估计', '95% 同时下界', '95% 同时上界'), [
            (name, _metric(mean, '.4%'), _metric(lo, '.4%'), _metric(hi, '.4%'))
            for name, mean, lo, hi in intervals
        ])
        figure('test-intervals', 'TEST 同时区间图', _interval_svg(intervals))
    else:
        paragraph('TEST 未提交。')
    decision = _record(test.get('decision'))
    if decision.get('a_above_chance') is False:
        paragraph('A 的下界未超过 50% 参照，等效带判定不适用。')
    elif decision.get('a_above_chance') is True:
        paragraph('探索性判据中的 50% 参考条件已满足。')
        band = _record(decision.get('within_band'))
        table(('配对差', '区间完全位于等效带内'), [
            (name, _flag(band.get(name), '是', '否')) for name in _CONTRASTS
        ])

    heading('训练、配方与计量')
    training_arms = _record(summary.get('arms'))
    fit_rows = []
    for slot, name in _SLOTS:
        if arm := _record(training_arms.get(slot)):
            train = arm.get('train')
            final = _record(train[-1]) if isinstance(train, list) and train else {}
            selected = _record(arm.get('selected'))
            dev = _record(arm.get('dev'))
            fit_rows.append((f'{name} / {slot}', _flag(arm.get('fit_completed'), '是', '否'),
                             _count(arm.get('epochs_completed')),
                             _metric(final.get('train_bce'), '.8g'), _metric(dev.get('bce'), '.8g'),
                             _flag(arm.get('best_reloaded'), '通过', '未通过'),
                             _digest(selected.get('sha256'))))
    if fit_rows:
        table(('拟合槽', '拟合完成', '完成 epoch', '末个 TRAIN BCE', 'DEV BCE', '严格回读',
               '末轮权重 SHA-256'), fit_rows)
    splits = _record(recipe.get('split_rows'))
    if splits:
        table(('面板', '配方对数'), [
            (split.upper(), _count(splits.get(split))) for split in _SPLITS
        ])
    counts = {**_record(saved.get('counts')), **_record(summary.get('work'))}
    caps = {**_record(recipe.get('count_caps')), **_record(recipe.get('work_caps'))}
    work_rows = []
    for kind, label in (
        ('fits', '拟合'), ('optimizer_updates', '优化器更新'),
        ('train_presentations', 'TRAIN 对次'), ('dev_forward_pairs', 'DEV 对次'),
        ('test_forward_pairs', 'TEST 对次'), ('frozen_predictor_endpoints', '冻结预测端点前向'),
        ('forward_rows', '总前向计量'), ('real_blocks', '标签与公开 KAT 块'),
        ('null_words', '空标签'),
    ):
        row = (_count(counts.get(f'attempted_{kind}')), _count(counts.get(f'completed_{kind}')),
               _count(caps.get(kind)))
        if any(value != '—' for value in row):
            work_rows.append((label, *row))
    if work_rows:
        table(('单位', '尝试', '完成', '配方上限'), work_rows)
    paragraph('— 表示该项未记录或不适用。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    md.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
