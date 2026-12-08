"""Render the paired PRESENT W(3,10) evidence from a finalized public snapshot only."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isclose, isfinite, log, sqrt
from typing import cast

from ..routed_lstm.cross_key_report import _CSS, Row, _count, _source, _svg, _table
from .score import valid_metrics

_TITLE = 'PRESENT-80 W(3,10) 完整十轮密文对辅助评分'
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
_SHA = re.compile(r'[0-9a-f]{64}')
_STATUSES = ('SUCCEEDED', 'FAILED', 'STOPPED', 'ALARM', 'RUNNING')
_ARMS = ('baseline', 'assisted', 'frozen-source')
_LABELS = {'baseline': '纯十轮密文对', 'assisted': '十轮对 + 冻结三轮分数',
           'frozen-source': '冻结三轮分数直判（描述）'}
_FLOW = (
    '公开门禁通过后，冻结绝对三轮预测器与旧 B e20 打分器；两者只读，不新增拟合。',
    '同一真实十轮密文对与原始配对标签按同一行序进入两组：'
    '[C10, C10′, 0] 与 [C10, C10′, s3]。',
    '两个独立 129→128→128→1 FP32 ReLU 分类器共享相同批序，各完成固定 e20。',
    '两份末轮权重严格保存并回读，两个 DEV 诊断分别完成后再次核验权重与源码摘要。',
    '只在核验之后领取一次共用 TEST，按配对 assisted−baseline 作唯一推断比较。',
)
_WORK = (
    ('fits', '拟合'), ('train_presentations', 'TRAIN 呈现'),
    ('dev_forward_pairs', 'DEV 前向对'), ('test_forward_pairs', 'TEST 前向对'),
    ('frozen_predictor_endpoints', '冻结预测器端点'),
    ('frozen_score_pairs', '冻结打分器配对'),
    ('label_blocks', '标签与 KAT 块'),
)
_SOURCE_FIELDS = ('key_id', 'key_batch_sha256', 'split_seed', 'split_domain',
                  'difference', 'window_bits', 'width', 'cipher_bits', 'kat_blocks')


def _record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _number(value: object) -> float | None:
    if type(value) is int:
        return float(value) if abs(value).bit_length() < 1024 else None
    if type(value) is float and isfinite(value):
        return value
    return None


def _integer(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _safe(value: object) -> object:
    if type(value) in (str, bool, int):
        return value
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, dict):
        return {str(key): _safe(child) for key, child in value.items() if isinstance(key, str)}
    if isinstance(value, (list, tuple)):
        return [_safe(child) for child in value]
    return None


def _binding_rows(value: object, prefix: str = 'source') -> list[Row]:
    safe = _safe(value)
    if isinstance(safe, dict):
        rows: list[Row] = []
        for key in sorted(safe):
            rows.extend(_binding_rows(safe[key], f'{prefix}.{key}'))
        return rows
    if type(safe) in (str, int) or type(safe) is float:
        return [(prefix, str(safe))]
    return []


def _valid_dev(summary: dict[str, object], recipe: dict[str, object]) -> bool:
    rows = _integer(_record(recipe.get('split_rows')).get('dev'))
    arms = _record(summary.get('arms'))
    if rows is None or not rows or rows % 2 or not {'baseline', 'assisted'} <= set(arms):
        return False
    return all(valid_metrics(_record(arms[name]).get('dev'), rows) is not None
               for name in ('baseline', 'assisted'))


def _valid_test(value: object, recipe: dict[str, object]) -> dict[str, object] | None:
    test = _record(value)
    if set(test) != {'arms', 'paired', 'decision'}:
        return None
    sizes = _record(recipe.get('split_rows'))
    rows = _integer(sizes.get('test'))
    arms, paired, decision = (_record(test.get(name))
                              for name in ('arms', 'paired', 'decision'))
    if rows is None or not rows or set(arms) != set(_ARMS):
        return None
    valid = {name: valid_metrics(arms.get(name), rows) for name in _ARMS}
    if any(entry is None for entry in valid.values()):
        return None
    counts = [(_integer(paired.get(name))) for name in ('rows', 'wins', 'losses', 'ties')]
    if any(value is None for value in counts):
        return None
    paired_rows, wins, losses, ties = cast(list[int], counts)
    difference, radius = _number(paired.get('difference')), _number(paired.get('radius'))
    lo, hi = _number(paired.get('ci_lo')), _number(paired.get('ci_hi'))
    candidate = cast(dict[str, object], valid['assisted'])
    baseline = cast(dict[str, object], valid['baseline'])
    if (paired_rows != rows or wins + losses + ties != rows
            or difference != (wins - losses) / rows or radius is None
            or not isclose(radius, sqrt(2 * log(40) / rows), rel_tol=1e-12, abs_tol=1e-15)
            or difference is None or lo is None or hi is None
            or wins - losses != cast(int, candidate['correct']) - cast(int, baseline['correct'])
            or (lo, hi) != (max(-1., difference - radius), min(1., difference + radius))):
        return None
    supported = decision.get('supported')
    if (not {'alpha', 'supported', 'primary'} <= set(decision)
            or type(supported) is not bool
            or supported is not (lo > 0) or decision.get('primary') != 'assisted-baseline'):
        return None
    return test


def _flow_svg() -> str:
    marks: list[str] = []
    for index, step in enumerate(_FLOW):
        top = index * 54 + 2
        if index:
            marks.append(f'<path d="M450 {top - 16}v12m-4 -4 4 4 4 -4" '
                         'fill="none" stroke="#64748b"/>')
        marks.extend((f'<rect x="2" y="{top}" width="896" height="38" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="20" y="{top + 24}">{escape(step)}</text>'))
    return _svg('method-flow', '方法与门禁流程', ' '.join(_FLOW), len(_FLOW) * 54 + 2, marks)


def _result_svg(test: dict[str, object]) -> str:
    arms = _record(test.get('arms'))
    paired = _record(test.get('paired'))
    marks: list[str] = []
    for index, name in enumerate(_ARMS):
        accuracy = cast(float, _record(arms[name])['accuracy'])
        top = 38 + index * 46
        color = '#245d99' if name == 'baseline' else '#a44a20' if name == 'assisted' else '#64748b'
        marks.extend((f'<text x="14" y="{top + 15}">{escape(_LABELS[name])}</text>',
                      f'<rect x="238" y="{top}" width="560" height="22" fill="#eef3f9"/>',
                      f'<rect data-arm="{name}" x="238" y="{top}" width="{560 * accuracy:.6f}" '
                      f'height="22" fill="{color}"/>',
                      f'<text x="810" y="{top + 16}">{accuracy:.4%}</text>'))
    difference = cast(float, paired['difference'])
    lo, hi = cast(float, paired['ci_lo']), cast(float, paired['ci_hi'])
    axis = 194
    marks.extend((f'<text x="14" y="{axis + 5}">assisted − baseline</text>',
                  f'<path d="M150 {axis}H850" stroke="#94a3b8"/>',
                  f'<text x="500" y="{axis + 20}" text-anchor="middle">0</text>',
                  f'<path d="M{500 + 330 * lo:.3f} {axis}h{330 * (hi - lo):.3f}" '
                  'stroke="#175e93" stroke-width="4"/>',
                  f'<circle cx="{500 + 330 * difference:.3f}" cy="{axis}" r="5" fill="#14253a"/>',
                  f'<text x="500" y="{axis + 40}" text-anchor="middle">'
                  f'差 {difference:+.4%} · 95% 区间 [{lo:+.4%}, {hi:+.4%}]</text>'))
    return _svg('test-results', 'TEST 准确率与配对差',
                '三臂准确率与唯一的 assisted−baseline 配对差区间。', 252, marks)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Return only the three RunStore report files from saved public evidence."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    recipe = _record(saved.get('recipe'))
    counts = _record(saved.get('counts'))
    status = saved.get('status')
    status_text = status if status in _STATUSES else 'UNKNOWN'
    state = [str(status_text)]
    for name in ('phase', 'reason', 'public_kat'):
        value = summary.get(name)
        if isinstance(value, str) and _TOKEN.fullmatch(value):
            state.append(value)
    state_line = ' / '.join(state)
    test = _valid_test(summary.get('test'), recipe) if status_text == 'SUCCEEDED' else None
    if status_text == 'SUCCEEDED' and (
            summary.get('phase') != 'COMPLETE' or summary.get('public_kat') != 'PASSED'
            or summary.get('test_admitted') is not True or test is None
            or not _valid_dev(summary, recipe)):
        raise ValueError('complete paired PRESENT result required')

    md = [f'# {_TITLE}', '', state_line]
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main>',
            f'<h1>{_TITLE}</h1><p>{escape(state_line)}</p>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def heading(title: str) -> None:
        md.extend(('', f'## {title}', ''))
        page.append(f'<h2>{escape(title)}</h2>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    heading('方法')
    md.extend((*(f'{index}. {step}' for index, step in enumerate(_FLOW, 1)), ''))
    page.append('<ol>' + ''.join(f'<li>{escape(step)}</li>' for step in _FLOW) + '</ol>')
    figure('method-flow', '方法与门禁流程图', _flow_svg())
    paragraph('标签来自原始明文配对规则，正负各半；十轮输出为含末白化的完整密文对，'
              '两列各 64 位 MSB0。分类器只在第 129 列（零基 128）不同：baseline 为 0，'
              'assisted 为冻结旧 B '
              'logit。主比较为配对 assisted−baseline，双侧 95% Hoeffding 参考半径 '
              '√(2 ln 40 / N)；参考下界 > 0 才报告辅助收益。冻结三轮直判只作描述性参照。')
    paragraph('报告只展示聚合指标、执行计量与摘要，不公开特征列、端点或样本数据。'
              '结论条件于固定合成钥、测试阶段同时可见的同对明文派生分数、当前面板及已拟合模型。')

    heading('来源绑定')
    audit = _record(summary.get('panel_audit'))
    binding: list[Row] = [('run.json SHA-256', cast(str, source['run_sha256'])),
                          ('run_id', cast(str, source['run_id']))]
    for field in _SOURCE_FIELDS:
        value = audit.get(field)
        if type(value) in (str, int) or type(value) is float and isfinite(value):
            binding.append((field, str(value)))
    sources = _record(summary.get('sources'))
    binding.extend(_binding_rows(sources))
    if binding:
        table(('绑定项', '值'), binding)
    else:
        paragraph('未提交额外来源摘要；仅保留 run.json 自身绑定。')

    heading('已保存 TEST 结果')
    if test is None:
        paragraph('TEST 未提交或未形成完整结果。')
    else:
        arms = _record(test['arms'])
        rows: list[Row] = []
        for name in _ARMS:
            arm = _record(arms[name])
            rows.append((_LABELS[name], _count(arm.get('correct')), _count(arm.get('rows')),
                         f"{cast(float, arm['accuracy']):.4%}",
                         f"{cast(float, arm['positive_recall']):.4%}",
                         f"{cast(float, arm['negative_recall']):.4%}",
                         f"{cast(float, arm['bce']):.8g}"))
        table(('方法', '正确', '行', '准确率', '正类召回', '负类召回', 'BCE'), rows)
        paired = _record(test['paired'])
        table(('配对', '胜', '负', '平', '差', '95% 下界', '95% 上界'), [(
            'assisted − baseline', _count(paired.get('wins')), _count(paired.get('losses')),
            _count(paired.get('ties')), f"{cast(float, paired['difference']):+.4%}",
            f"{cast(float, paired['ci_lo']):+.4%}", f"{cast(float, paired['ci_hi']):+.4%}")])
        decision = _record(test['decision'])
        paragraph('辅助收益支持。' if decision.get('supported') is True
                  else '未观察到参考下界大于零的辅助收益。')
        figure('test-results', 'TEST 结果图', _result_svg(test))

    heading('训练、DEV 与部分证据')
    arms_summary = _record(summary.get('arms'))
    dev_rows = _integer(_record(recipe.get('split_rows')).get('dev'))
    progress: list[Row] = []
    for name in ('baseline', 'assisted'):
        arm = _record(arms_summary.get(name))
        dev = valid_metrics(arm.get('dev'), dev_rows) if dev_rows else None
        progress.append((
            _LABELS[name], _count(arm.get('epochs_completed')),
            '通过' if arm.get('fit_completed') is True else '—',
            '通过' if arm.get('best_reloaded') is True else '—',
            f"{cast(float, dev['accuracy']):.4%}" if dev is not None else '—',
            f"{cast(float, dev['bce']):.8g}" if dev is not None else '—',
        ))
    if any(any(value != '—' for value in row[1:]) for row in progress):
        table(('臂', '完成 epoch', '拟合', '严格回读', 'DEV 准确率', 'DEV BCE'), progress)
    else:
        paragraph('尚未提交拟合或 DEV 证据。')
    if status_text != 'SUCCEEDED':
        paragraph(f"运行未形成成功终态。TEST 准入 = {summary.get('test_admitted')!r}；"
                  '已提交阶段保留如下，未提交字段不以推算值补齐。')

    heading('执行计量')
    work = {**_record(summary.get('work')), **counts}
    table(('单位', '尝试', '完成'), [
        (label, _count(work.get(f'attempted_{unit}')),
         _count(work.get(f'completed_{unit}'))) for unit, label in _WORK
    ])
    table(('计数单位', '尝试', '完成'), [
        (label, _count(counts.get(f'attempted_{kind}')),
         _count(counts.get(f'completed_{kind}')))
        for kind, label in (('real_blocks', '实块'), ('null_words', '空标签'),
                            ('optimizer_updates', '优化器更新'), ('forward_rows', '前向行'))
    ])
    if 'wall_elapsed_seconds' in counts:
        paragraph(f"协作墙钟 {cast(float, counts['wall_elapsed_seconds']):.2f} 秒；"
                  f"CPU {cast(float, counts['cpu_elapsed_seconds']):.2f} 秒。")

    page.append('</main></body></html>')
    source_json = json.dumps(source, ensure_ascii=True, sort_keys=True).encode('ascii')
    return {'report.md': '\n'.join(md).encode('utf-8'),
            'index.html': '\n'.join(page).encode('utf-8'), 'source.json': source_json}
