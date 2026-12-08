"""Render PRESENT W(3,10) evidence from a saved RunStore snapshot only."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite, log, sqrt
from typing import cast

_TITLE = 'PRESENT-80 W(3,10) 三轮分数与十轮差分'
_ARMS = ('diff10', 'score3-only', 'joint')
_SLOTS = ('score3', *_ARMS)
_PAIRS = (('joint-score3-only', 'joint', 'score3-only'),
          ('joint-diff10', 'joint', 'diff10'))
_ALPHA = .05
_FAMILY = 6
_CHANCE = .5
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_MODEL_REF = re.compile(r'model/[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.pt')
_STATUSES = ('SUCCEEDED', 'FAILED', 'STOPPED', 'ALARM', 'RUNNING')
_OUTCOMES = {
    'JOINT_INPUTS': (
        '正向联合证据：joint 相对 score3-only 与 diff10 的两个配对差参考下界均大于零；'
        '支持同时使用三轮分数与十轮差分。'
    ),
    'SCORE3_ONLY': (
        '三轮分数辅助证据：joint 相对 diff10 的参考下界大于零，而相对 score3-only '
        '的参考下界未大于零；支持三轮分数在十轮差分之外的辅助收益。'
    ),
    'DIFF10_ONLY': (
        '十轮差分增量证据：joint 相对 score3-only 的参考下界大于零，而相对 diff10 '
        '的参考下界未大于零；只报告十轮差分的增量，不宣称三轮分数增益。'
    ),
    'INCONCLUSIVE': '结论不确定：两个配对差参考下界均未大于零；保留估计与不确定性。',
}
_FLOW = (
    '固定合成钥 K01；绝对三轮预测器保持冻结，source_train 只用于拟合三轮差分打分器 score3。',
    '冻结绝对预测器和 score3 后，为下游 TRAIN/DEV/TEST 逐对生成预测三轮硬窗 XOR、'
    '十轮真实输出 XOR 与原始平衡标签。',
    '四槽各拟合一次：score3，以及下游 diff10、score3-only、joint；输入几何固定为 '
    '[D10, 0]、[0, s3]、[D10, s3]。',
    '四份 e20 检查点严格回读后，三个下游槽各作一次 DEV 诊断；随后在同一 TEST 行序上评分。',
    '主比较 joint−score3-only，次比较 joint−diff10；6 项同时区间覆盖三臂准确率、'
    '两项配对差与整窗一致率。',
)
_CSS = (
    'body{margin:0;font:16px/1.6 system-ui,sans-serif;color:#14253a;background:#f1f5f9}'
    'main{max-width:1060px;margin:auto;padding:24px}h1,h2{line-height:1.25}'
    'section{background:white;border:1px solid #dbe4ee;border-radius:10px;'
    'padding:clamp(12px,3vw,24px);margin:20px 0}figure{margin:20px 0}'
    '.scroll{overflow-x:auto}svg{display:block;width:100%;min-width:620px;height:auto}'
    'table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}'
    'th,td{border-bottom:1px solid #dbe4ee;padding:6px 10px;text-align:right;white-space:nowrap}'
    'th:first-child{text-align:left}thead th{background:#eef3f9}tbody tr:nth-child(even)'
    '{background:#f8fafc}'
)

Row = tuple[str, ...]
Record = dict[str, object]


def _record(value: object) -> Record:
    return cast(Record, value) if isinstance(value, dict) else {}


def _number(value: object) -> float | None:
    if type(value) is int:
        return float(value) if abs(value).bit_length() < 1024 else None
    if type(value) is float and isfinite(value):
        return value
    return None


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _counts(entry: Record, *fields: str) -> list[int] | None:
    values = [_count(entry.get(field)) for field in fields]
    return None if any(value is None for value in values) else cast(list[int], values)


def _token(value: object) -> str:
    return value if isinstance(value, str) and _TOKEN.fullmatch(value) else '—'


def _public_string(value: object, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError('invalid public report provenance')
    return value


def _source(saved: Record) -> Record:
    run_id = _public_string(saved.get('run_id'), _TOKEN)
    run_ref = f'data/{run_id}/run.json'
    if saved.get('run_ref') != run_ref:
        raise ValueError('invalid public report provenance')
    return {'schema': 1, 'run_id': run_id, 'run_ref': run_ref,
            'run_sha256': _public_string(saved.get('run_sha256'), _SHA256)}


def _metric(value: object, fmt: str = '') -> str:
    number = _number(value)
    return format(number, fmt) if number is not None else '—'


def _fraction(numerator: object, denominator: object) -> str:
    hits, total = _count(numerator), _count(denominator)
    return f'{hits:,}/{total:,}' if hits is not None and total is not None else '—'


def _flag(value: object, yes: str, no: str) -> str:
    return yes if value is True else no if value is False else '—'


def _radius(rows: int) -> float:
    return sqrt(log(2 * _FAMILY / _ALPHA) / (2 * rows))


def _valid_metrics(entry: Record, rows: int | None = None, *, interval: bool) -> bool:
    values = _counts(entry, 'rows', 'correct', 'tp', 'tn', 'fp', 'fn')
    if values is None:
        return False
    actual, correct, tp, tn, fp, fn = values
    if (not actual or actual % 2 or (rows is not None and actual != rows)
            or tp + fn != actual // 2 or tn + fp != actual // 2
            or correct != tp + tn or actual != correct + fp + fn):
        return False
    accuracy, bce = _number(entry.get('accuracy')), _number(entry.get('bce'))
    positive_recall = _number(entry.get('positive_recall'))
    negative_recall = _number(entry.get('negative_recall'))
    if (accuracy != correct / actual or positive_recall != tp / (tp + fn)
            or negative_recall != tn / (tn + fp) or bce is None or bce < 0):
        return False
    if not interval:
        return True
    radius = _radius(actual)
    return ((_number(entry.get('ci_lo')), _number(entry.get('ci_hi')))
            == (max(0., accuracy - radius), min(1., accuracy + radius)))


def _valid_pair(entry: Record, arms: Record, candidate: str, baseline: str) -> bool:
    values = _counts(entry, 'wins', 'losses', 'ties')
    if values is None:
        return False
    wins, losses, ties = values
    candidate_arm, baseline_arm = _record(arms.get(candidate)), _record(arms.get(baseline))
    rows = _count(candidate_arm.get('rows'))
    candidate_correct = _count(candidate_arm.get('correct'))
    baseline_correct = _count(baseline_arm.get('correct'))
    if rows is None or not rows or candidate_correct is None or baseline_correct is None:
        return False
    both_correct = candidate_correct - wins
    both_wrong = rows - candidate_correct - baseline_correct + both_correct
    difference = _number(entry.get('difference'))
    if (wins + losses + ties != rows or wins > candidate_correct
            or losses > baseline_correct or both_correct < 0 or both_wrong < 0
            or wins - losses != candidate_correct - baseline_correct
            or both_correct != baseline_correct - losses
            or both_correct + both_wrong != ties
            or difference != (wins - losses) / rows):
        return False
    radius = 2 * _radius(rows)
    assert difference is not None
    return ((_number(entry.get('ci_lo')), _number(entry.get('ci_hi')))
            == (max(-1., difference - radius), min(1., difference + radius)))


def _expected_decision(paired: Record) -> Record:
    lower = {}
    for name, _, _ in _PAIRS:
        value = _number(_record(paired.get(name)).get('ci_lo'))
        if value is None:
            raise ValueError('invalid paired lower bound')
        lower[name] = value
    primary = lower['joint-score3-only'] > 0
    secondary = lower['joint-diff10'] > 0
    classification = ('JOINT_INPUTS' if primary and secondary
                      else 'SCORE3_ONLY' if secondary
                      else 'DIFF10_ONLY' if primary else 'INCONCLUSIVE')
    return {
        'alpha': _ALPHA, 'ci_family': _FAMILY, 'chance': _CHANCE,
        'primary': 'joint-score3-only', 'secondary': 'joint-diff10',
        'primary_positive': primary, 'secondary_positive': secondary,
        'joint_inputs_supported': primary and secondary,
        'score3_benefit_supported': secondary,
        'diff10_benefit_supported': primary,
        'classification': classification,
    }


def _valid_window(window: Record, rows: int) -> bool:
    values = _counts(window, 'rows', 'total_bits', 'correct_bits', 'wrong_bits',
                     'correct_windows', 'wrong_windows')
    if values is None:
        return False
    actual, total_bits, correct_bits, wrong_bits, correct_windows, wrong_windows = values
    if (actual != rows or total_bits != rows * 16
            or correct_bits + wrong_bits != total_bits
            or correct_windows + wrong_windows != rows
            or not wrong_windows <= wrong_bits <= 16 * wrong_windows):
        return False
    agreement = _number(window.get('agreement'))
    if agreement != correct_windows / rows:
        return False
    radius = _radius(rows)
    if ((_number(window.get('ci_lo')), _number(window.get('ci_hi')))
            != (max(0., agreement - radius), min(1., agreement + radius))):
        return False
    per_bit = window.get('per_bit_correct')
    if (not isinstance(per_bit, list) or len(per_bit) != 16
            or any(_count(value) is None or cast(int, _count(value)) > rows
                   for value in per_bit)
            or sum(cast(list[int], per_bit)) != correct_bits):
        return False
    groups = _record(window.get('groups'))
    group_correct_bits = group_correct_windows = 0
    for name in ('positive', 'negative'):
        group = _record(groups.get(name))
        values = _counts(group, 'rows', 'correct_bits', 'wrong_bits',
                         'correct_windows', 'wrong_windows')
        if values is None:
            return False
        group_rows, group_bits, group_wrong_bits, group_windows, group_wrong_windows = values
        if (group_rows != rows // 2 or group_bits + group_wrong_bits != group_rows * 16
                or group_windows + group_wrong_windows != group_rows
                or not group_wrong_windows <= group_wrong_bits <= 16 * group_wrong_windows):
            return False
        group_correct_bits += group_bits
        group_correct_windows += group_windows
    if group_correct_bits != correct_bits or group_correct_windows != correct_windows:
        return False
    raw = _record(window.get('raw_score3'))
    predicted, actual_score = _record(raw.get('predicted')), _record(raw.get('true'))
    if (not _valid_metrics(predicted, rows, interval=False)
            or not _valid_metrics(actual_score, rows, interval=False)):
        return False
    comparison = _record(raw.get('comparison'))
    values = _counts(comparison, 'wins', 'losses', 'ties')
    if values is None:
        return False
    wins, losses, ties = values
    predicted_correct = _count(predicted.get('correct'))
    true_correct = _count(actual_score.get('correct'))
    if (predicted_correct is None or true_correct is None
            or wins + losses + ties != rows or wins + losses > wrong_windows
            or wins - losses != predicted_correct - true_correct):
        return False
    return True


def _valid_test(value: object, recipe: Record) -> Record | None:
    test = _record(value)
    if set(test) != {'arms', 'paired', 'window', 'decision'}:
        return None
    arms, paired, window, decision = (_record(test.get(name)) for name in
                                      ('arms', 'paired', 'window', 'decision'))
    if set(arms) != set(_ARMS) or set(paired) != {name for name, _, _ in _PAIRS}:
        return None
    rows = _count(_record(arms.get(_ARMS[0])).get('rows'))
    if rows is None or not rows or any(not _valid_metrics(
            _record(arms.get(name)), rows, interval=True) for name in _ARMS):
        return None
    splits = _record(recipe.get('split_rows'))
    # The successful report requires an explicitly persisted TEST denominator.
    if _count(splits.get('test')) != rows:
        return None
    if any(not _valid_pair(_record(paired.get(name)), arms, candidate, baseline)
           for name, candidate, baseline in _PAIRS):
        return None
    if not _valid_window(window, rows):
        return None
    try:
        expected = _expected_decision(paired)
    except ValueError:
        return None
    for field, wanted in expected.items():
        actual = decision.get(field)
        matches = (actual == wanted if isinstance(wanted, str)
                   else actual is wanted if type(wanted) is bool
                   else _number(actual) == wanted)
        if not matches:
            return None
    return test


def _durable_training(summary: Record, recipe: Record, artifacts: Record) -> bool:
    arms = _record(summary.get('arms'))
    epochs = _count(recipe.get('epochs'))
    refs: set[str] = set()
    for slot in _SLOTS:
        arm = _record(arms.get(slot))
        if arm.get('fit_completed') is not True or arm.get('best_reloaded') is not True:
            return False
        completed = _count(arm.get('epochs_completed'))
        if completed is None or completed <= 0 or (epochs is not None and completed != epochs):
            return False
        selected = _record(arm.get('selected'))
        ref, digest = selected.get('ref'), selected.get('sha256')
        if (not isinstance(ref, str) or _MODEL_REF.fullmatch(ref) is None
                or not isinstance(digest, str) or _SHA256.fullmatch(digest) is None
                or ref in refs):
            return False
        refs.add(ref)
        metadata = _record(artifacts.get(ref))
        if (metadata.get('kind') != 'model' or metadata.get('sha256') != digest
                or not (_count(metadata.get('bytes')) or 0)):
            return False
    for slot in _ARMS:
        if not _valid_metrics(_record(_record(arms.get(slot)).get('dev')), interval=False):
            return False
    return True


def _test_state(saved: Record, summary: Record, recipe: Record) -> tuple[str, Record | None]:
    if saved.get('status') != 'SUCCEEDED' or summary.get('phase') != 'COMPLETE':
        return 'MISSING', None
    test = summary.get('test')
    if not isinstance(test, dict) or not test:
        return 'MISSING', None
    if summary.get('test_admitted') is not True:
        return 'INVALID', None
    if (not _durable_training(summary, recipe, _record(saved.get('artifacts')))
            or (valid := _valid_test(test, recipe)) is None):
        return 'INVALID', None
    return 'COMMITTED', valid


def _slot_names(arms: Record) -> tuple[str, ...]:
    preferred = tuple(name for name in _SLOTS if name in arms)
    extras = tuple(sorted(name for name in arms
                          if isinstance(name, str) and name not in preferred
                          and _TOKEN.fullmatch(name)))
    return (*preferred, *extras)


def _fit_rows(arms: Record) -> list[Row]:
    rows: list[Row] = []
    for name in _slot_names(arms):
        arm = _record(arms.get(name))
        if not arm:
            continue
        selected = _record(arm.get('selected'))
        rows.append((name, _flag(arm.get('fit_completed'), '是', '否'),
                     _flag(arm.get('best_reloaded'), '通过', '未通过'),
                     _metric(arm.get('epochs_completed'), '.0f'),
                     _token(selected.get('ref')), _metric(selected.get('train_bce'), '.8f')))
    return rows


def _curve_rows(arms: Record) -> list[Row]:
    rows: list[Row] = []
    for name in _slot_names(arms):
        points = _record(arms.get(name)).get('train')
        if not isinstance(points, list):
            continue
        for point in points:
            entry = _record(point)
            epoch, bce = _count(entry.get('epoch')), _number(entry.get('train_bce'))
            if epoch is not None and epoch > 0 and bce is not None and bce >= 0:
                rows.append((name, str(epoch), f'{bce:.8f}'))
    return rows


def _dev_rows(arms: Record) -> list[Row]:
    rows: list[Row] = []
    for name in _slot_names(arms):
        dev = _record(_record(arms.get(name)).get('dev'))
        if not _valid_metrics(dev, interval=False):
            continue
        rows.append((name, _fraction(dev.get('correct'), dev.get('rows')),
                     _metric(dev.get('accuracy'), '.4%'), _metric(dev.get('bce'), '.8g'),
                     _metric(dev.get('positive_recall'), '.4%'),
                     _metric(dev.get('negative_recall'), '.4%')))
    return rows


def _split_rows(recipe: Record) -> list[Row]:
    splits = _record(recipe.get('split_rows'))
    return [(name.upper(), _metric(splits.get(name), ',.0f'))
            for name in ('source_train', 'train', 'dev', 'test') if name in splits]


def _table(columns: Row, rows: Sequence[Row]) -> tuple[list[str], str]:
    def md_row(row: Row) -> str:
        return '| ' + ' | '.join(row) + ' |'

    header = ''.join(f'<th scope="col">{escape(value)}</th>' for value in columns)
    body = ''.join(f'<tr><th scope="row">{escape(label)}</th>'
                   + ''.join(f'<td>{escape(value)}</td>' for value in values) + '</tr>'
                   for label, *values in rows)
    return ([md_row(columns), md_row(('---',) * len(columns)), *map(md_row, rows)],
            '<div class="scroll"><table>'
            f'<thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>')


def _svg(name: str, title: str, description: str, height: int, content: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" id="{name}" viewBox="0 0 900 {height}" '
            f'role="img" aria-labelledby="{name}-title {name}-desc" '
            'font-family="system-ui,sans-serif" font-size="14" fill="#14253a">'
            f'<title id="{name}-title">{escape(title)}</title>'
            f'<desc id="{name}-desc">{escape(description)}</desc>'
            '<rect width="100%" height="100%" fill="white"/>'
            f'{"".join(content)}</svg>')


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
    return _svg('method-flow', '训练与评分流程', ' '.join(_FLOW), 252, marks)


def _interval_svg(entries: Sequence[tuple[str, float, float, float]]) -> str:
    marks = []

    def x(value: float) -> float:
        return 480 + 360 * value

    for y, (name, point, lo, hi) in enumerate(entries, 1):
        level = y * 27
        marks.append(f'<g class="interval-row"><text x="12" y="{level + 5}">'
                     f'{escape(name)}</text>'
                     f'<path d="M{x(lo):.3f} {level}H{x(hi):.3f}" stroke="#175e93" '
                     'stroke-width="3"/>'
                     f'<circle cx="{x(point):.3f}" cy="{level}" r="4" fill="#14253a"/></g>')
    axis = (len(entries) + 1) * 27
    marks.append(f'<path d="M120 {axis}H840" stroke="#64748b"/>')
    for tick in (-1., -.5, 0., .5, 1.):
        marks.append(f'<text x="{x(tick):.3f}" y="{axis + 20}" text-anchor="middle">'
                     f'{tick:.0%}</text>')
    return _svg('test-intervals', 'TEST 六项同时参考区间',
                '圆点为保存的估计，线段为 6 项双侧 95% Hoeffding–Bonferroni 参考区间。',
                axis + 30, marks)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render only persisted evidence; distinguish missing from invalid TEST evidence."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    recipe = _record(saved.get('recipe'))
    status = _token(saved.get('status'))
    state_index, test = _test_state(saved, summary, recipe)
    arms = _record(test.get('arms')) if test is not None else {}
    paired = _record(test.get('paired')) if test is not None else {}
    window = _record(test.get('window')) if test is not None else {}
    decision = _record(test.get('decision')) if test is not None else {}
    rows = _count(_record(arms.get(_ARMS[0])).get('rows')) if arms else None

    md = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main>'
            f'<h1>{_TITLE}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def heading(text: str) -> None:
        md.extend((f'## {text}', ''))
        page.append(f'<h2>{escape(text)}</h2>')

    def table(columns: Row, values: Sequence[Row]) -> None:
        markdown, html = _table(columns, values)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    heading('实际保存状态')
    phase, reason = _token(summary.get('phase')), _token(summary.get('reason'))
    admitted = _flag(summary.get('test_admitted'), '是', '否')
    public_kat = _token(summary.get('public_kat'))
    predictor = _record(summary.get('predictor_source'))
    verified = _flag(predictor.get('verified'), '通过', '未通过')
    paragraph(f'保存状态 {status if status in _STATUSES else "UNKNOWN"}；实际阶段 {phase}；'
              f'原因 {reason}；TEST 准入 {admitted}；公开 KAT {public_kat}；'
              f'预测源身份 {verified}。')
    paragraph('以下流程是配置的方法顺序，不代表本次运行实际到达的阶段。')
    if (method := _token(recipe.get('method'))) != '—':
        paragraph(f'配方 {method}')
    metadata = []
    for field, label in (('cipher', '密码'), ('rounds', '轮数'),
                         ('key_id', '标签侧密钥标识')):
        value = recipe.get(field)
        if isinstance(value, str) and _TOKEN.fullmatch(value):
            metadata.append(f'{label} {value}')
        elif field == 'rounds' and type(value) is int and value > 0:
            metadata.append(f'{label} {value}')
    if metadata:
        paragraph(' · '.join(metadata))

    heading('方法与范围')
    md.extend((*(f'- {step}' for step in _FLOW), ''))
    figure('method-flow', '训练与评分流程图', _method_svg())
    paragraph('source_train 只用于拟合三轮差分打分器 score3；绝对三轮预测器在此阶段保持'
              '冻结，不从下游标签更新。下游三槽共享同一批平衡配对、标签和行序。')
    paragraph('范围限于单把合成密钥、累计十轮的新配对和本批固定训练设置。三轮分数 s3 由'
              '同一对明文计算并进入 downstream 输入，因此本实验不是仅密文协议'
              '（not ciphertext-only）；标签由原始明文对确定性构造，不是留出密钥或跨密钥结论。')
    paragraph('历史背景：既有七轮留出钥对照（64 钥、131,072 对）为 55.6290%–55.8144%，'
              '仅作历史参照，不能与本批同一面板的三臂直接相减或合并。')
    paragraph('主比较为 joint−score3-only，次比较为 joint−diff10。6 项双侧 95% '
              'Hoeffding–Bonferroni 同时参考区间覆盖三臂准确率、两项配对差与三轮整窗'
              '一致率；配对差每行取 +1/−1/0，半径加倍。区间条件于单把合成钥、本次配对'
              '采样和已拟合模型。')
    paragraph('判读只用参考下界是否大于零：两项均为正支持联合使用两种输入；仅次比较为正'
              '支持三轮分数的辅助收益；仅主比较为正只报告十轮差分的增量；其余保留估计与'
              '不确定性。')

    heading('TEST 留出结果')
    if state_index == 'COMMITTED' and rows is not None:
        paragraph(f'TEST 留出配对分母：{rows:,}；两类各 {rows // 2:,} 对。')
        arm_rows = []
        intervals: list[tuple[str, float, float, float]] = []
        for name in _ARMS:
            entry = _record(arms.get(name))
            accuracy, lo, hi = (_number(entry.get(key)) for key in
                                ('accuracy', 'ci_lo', 'ci_hi'))
            assert accuracy is not None and lo is not None and hi is not None
            arm_rows.append((name, _fraction(entry.get('correct'), entry.get('rows')),
                             _metric(accuracy, '.4%'), _metric(lo, '.4%'),
                             _metric(hi, '.4%'), _metric(entry.get('bce'), '.8g'),
                             _metric(entry.get('positive_recall'), '.4%'),
                             _metric(entry.get('negative_recall'), '.4%'),
                             *(_metric(entry.get(field), '.0f') for field in
                               ('tp', 'tn', 'fp', 'fn'))))
            intervals.append((name, accuracy, lo, hi))
        table(('臂', '正确/分母', '准确率', '95% 下界', '95% 上界', 'BCE',
               '正类召回', '负类召回', 'TP', 'TN', 'FP', 'FN'), arm_rows)
        pair_rows = []
        for name, _, _ in _PAIRS:
            entry = _record(paired.get(name))
            difference, lo, hi = (_number(entry.get(key)) for key in
                                  ('difference', 'ci_lo', 'ci_hi'))
            assert difference is not None and lo is not None and hi is not None
            pair_rows.append((name, _metric(difference, '+.4%'), _metric(lo, '+.4%'),
                              _metric(hi, '+.4%'), _metric(entry.get('wins'), '.0f'),
                              _metric(entry.get('losses'), '.0f'),
                              _metric(entry.get('ties'), '.0f')))
            intervals.append((name, difference, lo, hi))
        table(('配对差', '差值', '95% 下界', '95% 上界', '+1 对数', '−1 对数', '0 对数'),
              pair_rows)

        agreement, lo, hi = (_number(window.get(key)) for key in
                             ('agreement', 'ci_lo', 'ci_hi'))
        assert agreement is not None and lo is not None and hi is not None
        intervals.append(('整窗一致率', agreement, lo, hi))
        table(('三轮窗口诊断', '命中/分母', '估计', '95% 下界', '95% 上界'), [
            ('整窗一致', _fraction(window.get('correct_windows'), window.get('rows')),
             _metric(agreement, '.4%'), _metric(lo, '.4%'), _metric(hi, '.4%')),
            ('逐位一致', _fraction(window.get('correct_bits'), window.get('total_bits')),
             _metric(_safe_ratio(window.get('correct_bits'), window.get('total_bits')), '.4%'),
             '—', '—'),
            ('误位', _fraction(window.get('wrong_bits'), window.get('total_bits')),
             '—', '—', '—'),
            ('误窗', _fraction(window.get('wrong_windows'), window.get('rows')),
             '—', '—', '—'),
        ])
        raw = _record(window.get('raw_score3'))
        raw_predicted, raw_true = _record(raw.get('predicted')), _record(raw.get('true'))
        comparison = _record(raw.get('comparison'))
        table(('固定 score3 诊断', '正确/分母', 'BCE', '+1 对数', '−1 对数', '0 对数'), [
            ('预测 XOR', _fraction(raw_predicted.get('correct'), raw_predicted.get('rows')),
             _metric(raw_predicted.get('bce'), '.8g'), '—', '—', '—'),
            ('真实 XOR', _fraction(raw_true.get('correct'), raw_true.get('rows')),
             _metric(raw_true.get('bce'), '.8g'), _metric(comparison.get('wins'), '.0f'),
             _metric(comparison.get('losses'), '.0f'), _metric(comparison.get('ties'), '.0f')),
        ])
        groups = _record(window.get('groups'))
        table(('标签分组', '对数', '误位数', '误窗数'), [
            (label, _metric(_record(groups.get(name)).get('rows'), '.0f'),
             _metric(_record(groups.get(name)).get('wrong_bits'), '.0f'),
             _metric(_record(groups.get(name)).get('wrong_windows'), '.0f'))
            for name, label in (('positive', '正类'), ('negative', '负类'))
        ])
        classification = _token(decision.get('classification'))
        paragraph(_OUTCOMES.get(classification, _OUTCOMES['INCONCLUSIVE']))
        figure('test-intervals', 'TEST 六项同时参考区间图', _interval_svg(intervals))
    elif state_index == 'INVALID':
        paragraph('TEST 证据不一致，已隐藏。保存的 TEST 载荷与持久化训练证据、分母、'
                  '计数、判定标记或区间互相冲突。')
    else:
        paragraph('TEST 未提交。未显示不完整、失败或陈旧的评分与判定。')

    heading('训练、检查点与 DEV')
    training_arms = _record(summary.get('arms'))
    fit_rows, curve_rows = _fit_rows(training_arms), _curve_rows(training_arms)
    if fit_rows:
        table(('槽', '拟合完成', '严格回读', '完成 epoch', '检查点', '末轮 TRAIN BCE'),
              fit_rows)
    if curve_rows:
        table(('槽', 'epoch', 'TRAIN BCE'), curve_rows)
    dev_rows = _dev_rows(training_arms)
    if dev_rows:
        table(('槽', 'DEV 正确/分母', '准确率', 'BCE', '正类召回', '负类召回'), dev_rows)
    if not fit_rows and not curve_rows and not dev_rows:
        paragraph('未记录在线 TRAIN BCE 或 DEV 诊断。')
    if splits := _split_rows(recipe):
        table(('面板', '配方行数'), splits)
    paragraph('— 表示该项未记录或不适用。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    md.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}


def _safe_ratio(numerator: object, denominator: object) -> float | None:
    hits, total = _count(numerator), _count(denominator)
    return hits / total if hits is not None and total else None
