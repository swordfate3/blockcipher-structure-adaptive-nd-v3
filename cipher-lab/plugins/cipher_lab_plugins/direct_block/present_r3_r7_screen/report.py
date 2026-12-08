"""Render the PRESENT R3-screen to R7 evidence from a finalized public snapshot only.

The renderer never recomputes labels, metrics or forward passes. It consumes the
saved aggregate arms, the TRAIN screening audit and the shared direct-R7 panel
digests, and fails closed when a claimed success is internally inconsistent.
"""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import cast

from ..routed_lstm.cross_key_report import _CSS, Row, _count, _source, _svg, _table
from .score import ARMS, valid_metrics, valid_test

_TITLE = 'PRESENT-80 三轮筛错续算至七轮的训练对照'
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
_SHA = re.compile(r'[0-9a-f]{64}')
_STATUSES = ('SUCCEEDED', 'FAILED', 'STOPPED', 'ALARM', 'RUNNING')
_CLASSES = ('positive', 'negative')
_CLASS_FIELDS = ('candidates', 'correct_endpoints', 'correct_pairs', 'consistent_r7_pairs',
                 'baseline_selected', 'screened_selected', 'selected_overlap')
_CLASS_LABELS = {'positive': '正类（固定差分）', 'negative': '负类（排除该差分）'}
_LABELS = {'baseline': '不筛错（按类内顺序）', 'screened': '筛错（双端全对优先）'}
_FLOW = (
    '固定合成钥 K01 与固定明文差分。公开门禁先核对真实第三轮状态续算至第七轮'
    '与直接七轮逐块一致。',
    '每类先固定候选顺序，再按类领取。筛错只改变 TRAIN 对的选择，'
    '规则为左右两个预测三轮端点全部正确。',
    '两臂用同一流程生成 TRAIN 输入。由预测第三轮状态续算第 4–7 轮，'
    '按左、右顺序拼接两个 64 位 MSB0 块为 128 位 C7 ‖ C7′。',
    'DEV 与 TEST 使用各自未筛选的新面板。两臂都只看到直接加密得到的'
    '完整七轮密文对 C7 ‖ C7′ 与原始标签。',
    '两组 128→128→128→1 ReLU 学生（33,153 参数）共享初值、批序、batch 256 与固定 e20。'
    'DEV 只作等预算诊断。',
    '两份末轮权重严格回读且各有一项有效 DEV 后，复验权重与源码摘要，'
    '才领取一次共用 TEST 并作唯一的 screened−baseline 配对比较。',
)
_WORK = (
    ('fits', '拟合'), ('train_presentations', 'TRAIN 呈现'),
    ('dev_forward_pairs', 'DEV 前向对'), ('test_forward_pairs', 'TEST 前向对'),
    ('frozen_predictor_endpoints', '冻结预测器端点'),
    ('reference_r3_blocks', '真实三轮块'), ('direct_r7_blocks', '直接七轮块'),
    ('resumed_r7_blocks', '续算七轮块'), ('kat_blocks', '公开 KAT 块'),
)
_SOURCE_FIELDS = ('key_id', 'key_batch_sha256', 'split_seed', 'split_domain', 'difference',
                  'rounds', 'cipher_bits', 'kat_blocks')
_REFERENCE_KEYS = frozenset(('run_id', 'run_sha256', 'arms', 'test_endpoints_sha256'))


def _record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _integer(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _public_digest(value: object) -> str | None:
    return value if isinstance(value, str) and _SHA.fullmatch(value) else None


def _safe(value: object) -> object:
    if type(value) in (str, bool, int):
        return value
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, dict):
        return {str(key): _safe(child) for key, child in value.items()
                if isinstance(key, str)}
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


def _class_evidence(value: object) -> dict[str, dict[str, int]] | None:
    if not isinstance(value, dict) or set(value) != set(_CLASSES):
        return None
    classes: dict[str, dict[str, int]] = {}
    for name in _CLASSES:
        entry = value.get(name)
        if not isinstance(entry, dict) or set(entry) != set(_CLASS_FIELDS):
            return None
        counts: dict[str, int] = {}
        for field in _CLASS_FIELDS:
            count = _integer(entry.get(field))
            if count is None:
                return None
            counts[field] = count
        candidates = counts['candidates']
        correct_pairs = counts['correct_pairs']
        baseline_selected = counts['baseline_selected']
        screened_selected = counts['screened_selected']
        overlap_min = max(0, baseline_selected + screened_selected - candidates)
        overlap_max = min(baseline_selected, screened_selected)
        if (counts['correct_endpoints'] < 2 * correct_pairs
                or counts['correct_endpoints'] > candidates + correct_pairs
                or counts['consistent_r7_pairs'] != correct_pairs
                or correct_pairs > candidates
                or baseline_selected > candidates
                or screened_selected > correct_pairs
                or not overlap_min <= counts['selected_overlap'] <= overlap_max):
            return None
        classes[name] = counts
    return classes


def _screening_evidence(value: object) -> tuple[
        dict[str, dict[str, int]] | None, dict[str, str], str | None]:
    """Return the renderable TRAIN screening evidence, omitting unverifiable digests."""
    raw = _record(value)
    classes = _class_evidence(raw.get('classes'))
    digests = _record(raw.get('train_endpoints_sha256'))
    train: dict[str, str] = {}
    for name in ARMS:
        digest = _public_digest(digests.get(name))
        if digest is not None:
            train[name] = digest
    return classes, train, _public_digest(raw.get('candidate_endpoints_sha256'))


def _panel_digests(value: object) -> tuple[str | None, str | None]:
    digests = _record(_record(value).get('split_endpoints_sha256'))
    return _public_digest(digests.get('dev')), _public_digest(digests.get('test'))


def _public_token(value: object) -> str | None:
    return value if isinstance(value, str) and _TOKEN.fullmatch(value) else None


def _reference_evidence(value: object, rows: int | None) -> tuple[
        dict[str, dict[str, object]], str, str, str] | None:
    """Validate the optional aggregate-only historical MLP reference for rendering."""
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != _REFERENCE_KEYS
            or type(rows) is not int or rows <= 0):
        raise ValueError('invalid historical MLP reference')
    run_id = _public_token(value.get('run_id'))
    run_sha256 = _public_digest(value.get('run_sha256'))
    test_digest = _public_digest(value.get('test_endpoints_sha256'))
    arms = _record(value.get('arms'))
    if (run_id is None or run_sha256 is None or test_digest is None
            or set(arms) != set(ARMS)):
        raise ValueError('invalid historical MLP reference')
    metrics: dict[str, dict[str, object]] = {}
    for name in ARMS:
        valid = valid_metrics(arms.get(name), rows)
        if valid is None:
            raise ValueError('invalid historical MLP reference')
        metrics[name] = valid
    return metrics, run_id, run_sha256, test_digest


def _caps_match(actual: dict[str, object], caps: dict[str, object]) -> bool:
    """Require every recipe-fixed production count when the recipe supplies it."""
    if not caps:
        return True
    for key, cap in caps.items():
        value = _integer(cap)
        if value is None:
            return False
        if (_integer(actual.get(f'attempted_{key}')) != value
                or _integer(actual.get(f'completed_{key}')) != value):
            return False
    return True


def _valid_dev(summary: dict[str, object], recipe: dict[str, object]) -> bool:
    rows = _integer(_record(recipe.get('split_rows')).get('dev'))
    arms = _record(summary.get('arms'))
    if rows is None or not rows or rows % 2 or not set(ARMS) <= set(arms):
        return False
    return all(valid_metrics(_record(arms[name]).get('dev'), rows) is not None
               for name in ARMS)


def _valid_test(value: object, recipe: dict[str, object]) -> dict[str, object] | None:
    rows = _integer(_record(recipe.get('split_rows')).get('test'))
    return valid_test(value, rows) if rows is not None else None


def _flow_svg(flow: Sequence[str]) -> str:
    marks: list[str] = []
    for index, step in enumerate(flow):
        top = index * 54 + 2
        if index:
            marks.append(f'<path d="M450 {top - 16}v12m-4 -4 4 4 4 -4" '
                         'fill="none" stroke="#64748b"/>')
        marks.extend((f'<rect x="2" y="{top}" width="896" height="38" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="20" y="{top + 24}">{escape(step)}</text>'))
    return _svg('method-flow', '方法与门禁流程', ' '.join(flow), len(flow) * 54 + 2, marks)


def _coverage_svg(classes: dict[str, dict[str, int]]) -> str:
    marks: list[str] = [
        '<text x="14" y="16">背景 = 候选　浅蓝 = 双端全对配对　'
        '橙 = 筛错领取　竖线 = 不筛错领取</text>'
    ]
    for index, name in enumerate(_CLASSES):
        entry = classes[name]
        candidates = entry['candidates']
        top = 36 + index * 92
        marks.append(f'<g data-class="{name}">')
        marks.append(f'<text x="14" y="{top + 26}">{escape(_CLASS_LABELS[name])}</text>')
        marks.append(f'<rect x="196" y="{top}" width="560" height="26" fill="#eef3f9"/>')
        if candidates:
            for field, color, height in (('correct_pairs', '#c9d8e8', 22),
                                         ('screened_selected', '#a44a20', 14)):
                width = 560 * entry[field] / candidates
                marks.append(f'<rect data-field="{field}" x="196" y="{top + (26 - height) / 2:.3f}"'
                             f' width="{width:.3f}" height="{height}" fill="{color}"/>')
            marker = 196 + 560 * entry['baseline_selected'] / candidates
            marks.append(f'<path d="M{marker:.3f} {top - 4}v34" stroke="#245d99" '
                         'stroke-width="2"/>')
        marks.append(
            f'<text x="196" y="{top + 50}">候选 {candidates:,} · 双端全对端点 '
            f"{entry['correct_endpoints']:,} · 双端全对配对 {entry['correct_pairs']:,} · "
            f"七轮一致配对 {entry['consistent_r7_pairs']:,} · 不筛错领取 "
            f"{entry['baseline_selected']:,} · 筛错领取 {entry['screened_selected']:,} · "
            f"领取重合 {entry['selected_overlap']:,}</text>")
        marks.append('</g>')
    description = '；'.join(
        f"{_CLASS_LABELS[name]}候选 {classes[name]['candidates']:,}、"
        f"筛错领取 {classes[name]['screened_selected']:,}、"
        f"不筛错领取 {classes[name]['baseline_selected']:,}、"
        f"重合 {classes[name]['selected_overlap']:,}" for name in _CLASSES)
    return _svg('screening-coverage', 'TRAIN 候选覆盖与领取重合', description, 214, marks)


def _result_svg(test: dict[str, object]) -> str:
    arms = _record(test.get('arms'))
    paired = _record(test.get('paired'))
    marks: list[str] = []
    for index, name in enumerate(ARMS):
        accuracy = cast(float, _record(arms[name])['accuracy'])
        top = 38 + index * 46
        color = '#245d99' if name == 'baseline' else '#a44a20'
        marks.extend((f'<text x="14" y="{top + 15}">{escape(_LABELS[name])}</text>',
                      f'<rect x="238" y="{top}" width="560" height="22" fill="#eef3f9"/>',
                      f'<rect data-arm="{name}" x="238" y="{top}" width="{560 * accuracy:.6f}" '
                      f'height="22" fill="{color}"/>',
                      f'<text x="810" y="{top + 16}">{accuracy:.4%}</text>'))
    difference = cast(float, paired['difference'])
    lo, hi = cast(float, paired['ci_lo']), cast(float, paired['ci_hi'])
    axis = 194
    marks.extend((f'<text x="14" y="{axis + 5}">screened − baseline</text>',
                  f'<path d="M150 {axis}H850" stroke="#94a3b8"/>',
                  f'<text x="500" y="{axis + 20}" text-anchor="middle">0</text>',
                  f'<path d="M{500 + 330 * lo:.3f} {axis}h{330 * (hi - lo):.3f}" '
                  'stroke="#175e93" stroke-width="4"/>',
                  f'<circle cx="{500 + 330 * difference:.3f}" cy="{axis}" r="5" fill="#14253a"/>',
                  f'<text x="500" y="{axis + 40}" text-anchor="middle">'
                  f'差 {difference:+.4%} · 95% 区间 [{lo:+.4%}, {hi:+.4%}]</text>'))
    return _svg('test-results', 'TEST 准确率与配对差',
                '两臂准确率与唯一的 screened−baseline 配对差区间。', 252, marks)


def report_files(saved: dict[str, object], *, title: str | None = None,
                 model_description: str | None = None,
                 mlp_reference: dict[str, object] | None = None) -> dict[str, bytes]:
    """Return only the three RunStore report files from saved public evidence.

    The optional title and model description replace the default MLP-facing text.
    The optional historical reference is aggregate-only and is rendered beside the
    current shared TEST panel; it never recomputes historical weights or metrics.
    """
    render_title = _TITLE if title is None else title
    if not isinstance(render_title, str) or not render_title or '\n' in render_title:
        raise ValueError('invalid report title')
    flow = list(_FLOW)
    if model_description is not None:
        if (not isinstance(model_description, str) or not model_description
                or '\n' in model_description):
            raise ValueError('invalid model description')
        flow[4] = model_description
    source = _source(saved)
    summary = _record(saved.get('summary'))
    recipe = _record(saved.get('recipe'))
    counts = _record(saved.get('counts'))
    audit = _record(summary.get('panel_audit'))
    status = saved.get('status')
    status_text = status if status in _STATUSES else 'UNKNOWN'
    state = [str(status_text)]
    for name in ('phase', 'reason', 'public_kat'):
        value = summary.get(name)
        if isinstance(value, str) and _TOKEN.fullmatch(value):
            state.append(value)
    state_line = ' / '.join(state)
    test = _valid_test(summary.get('test'), recipe) if status_text == 'SUCCEEDED' else None
    test_rows = _integer(_record(recipe.get('split_rows')).get('test'))
    reference = (_reference_evidence(mlp_reference, test_rows)
                 if test is not None else None)
    dev_digest, test_digest = _panel_digests(audit)
    train_panel_digest = _public_digest(
        _record(audit.get('split_endpoints_sha256')).get('train'))
    classes, train_digests, candidate_digest = _screening_evidence(
        summary.get('screening'))
    screening_ok = (
        set(_record(summary.get('screening'))) == {
            'classes', 'train_endpoints_sha256', 'candidate_endpoints_sha256'}
        and classes is not None and set(train_digests) == set(ARMS)
        and candidate_digest is not None)
    recipe_candidates = _integer(recipe.get('train_candidates'))
    audit_candidates = _integer(audit.get('train_candidates'))
    candidate_rows = (recipe_candidates if recipe_candidates is not None
                      else audit_candidates)
    train_rows = _integer(_record(recipe.get('split_rows')).get('train'))
    if status_text == 'SUCCEEDED' and (
            summary.get('phase') != 'COMPLETE' or summary.get('public_kat') != 'PASSED'
            or summary.get('test_admitted') is not True or test is None
            or not screening_ok or dev_digest is None or test_digest is None
            or not _valid_dev(summary, recipe) or train_rows is None or classes is None
            or candidate_rows is None or train_panel_digest is None
            or candidate_digest != train_panel_digest
            or candidate_rows != sum(classes[name]['candidates'] for name in _CLASSES)
            or (recipe_candidates is not None and audit_candidates is not None
                and recipe_candidates != audit_candidates)
            or not _caps_match(_record(summary.get('work')),
                               _record(recipe.get('work_caps')))
            or not _caps_match(counts, _record(recipe.get('count_caps')))
            or train_rows % 2 or candidate_rows % 2
            or any(classes[name]['candidates'] != candidate_rows // 2
                   or classes[name]['baseline_selected'] != train_rows // 2
                   or classes[name]['screened_selected'] != train_rows // 2
                   for name in _CLASSES)):
        raise ValueError('complete screened PRESENT result required')

    md = [f'# {render_title}', '', state_line]
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{escape(render_title)}</title><style>{_CSS}</style></head><body><main>',
            f'<h1>{escape(render_title)}</h1><p>{escape(state_line)}</p>']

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
    md.extend((*(f'{index}. {step}' for index, step in enumerate(flow, 1)), ''))
    page.append('<ol>' + ''.join(f'<li>{escape(step)}</li>' for step in flow) + '</ol>')
    figure('method-flow', '方法与门禁流程图', _flow_svg(flow))
    paragraph('标签由明文配对规则决定，正负各半。每个端点取完整七轮输出 64 位 MSB0，'
              '左端点块在前、右端点块在后，组成 128 位输入。筛选仅在 TRAIN 生效：'
              '不筛错按类内既有顺序领取，筛错按同一验对规则领取双端全对样本；'
              '任一类不足固定配额即停止并保存覆盖，不改变每类预算。'
              '两臂 TRAIN 特征都由同钥预测第三轮状态续算生成；DEV 与 TEST 都使用'
              '直接加密得到的完整七轮密文对与原始标签。')
    paragraph('主比较为配对 screened-baseline 的 TEST 准确率差，双侧 95% Hoeffding '
              '参考半径 √(2 ln 40 / N)；参考下界 > 0 才报告当前筛选训练配方的收益。'
              '差异同时反映被替换的训练对及其预测误差；结论限定于固定合成钥 K01、'
              '固定初始化与批序、当前候选池及已拟合模型，不外推到真实部署或其他钥。')
    paragraph('报告只展示聚合指标、执行计量与摘要，不公开端点、样本或行级结果，'
              '也不重算标签、指标或做模型前向。')

    heading('筛选覆盖与 TRAIN 预算')
    if classes is None:
        paragraph('未提交可校验的筛错覆盖证据。')
    else:
        rows: list[Row] = []
        for name in _CLASSES:
            entry = classes[name]
            rows.append((_CLASS_LABELS[name], _count(entry['candidates']),
                         _count(entry['correct_endpoints']), _count(entry['correct_pairs']),
                         _count(entry['consistent_r7_pairs']),
                         _count(entry['baseline_selected']),
                         _count(entry['screened_selected']),
                         _count(entry['selected_overlap'])))
        table(('类', '候选', '三轮双端全对端点', '双端全对配对', '七轮一致配对',
               '不筛错领取', '筛错领取', '领取重合'), rows)
        digests: list[Row] = []
        for name, label in (('baseline', '不筛错 TRAIN 选中行'),
                            ('screened', '筛错 TRAIN 选中行')):
            if name in train_digests:
                digests.append((label, _count(train_rows), train_digests[name]))
        if digests:
            table(('摘要项', '行', 'SHA-256'), digests)
        figure('screening-coverage', '候选覆盖与领取重合图', _coverage_svg(classes))
        paragraph('两类使用同一候选生成、同一三轮验对规则与同一续算拼接流程，'
                  '按相同每类配额与相同 TRAIN 呈现预算训练，只在领取集合上不同。'
                  '重合数衡量两臂实际共享的训练对；筛选规则不作用于 DEV 或 TEST。')

    heading('来源绑定与 DEV/TEST 直接七轮面板')
    binding: list[Row] = [('run.json SHA-256', cast(str, source['run_sha256'])),
                          ('run_id', cast(str, source['run_id'])),
                          ('run_ref', cast(str, source['run_ref']))]
    for field in _SOURCE_FIELDS:
        value = audit.get(field, recipe.get(field))
        if type(value) in (str, int) or type(value) is float and isfinite(value):
            binding.append((field, str(value)))
    sources = _record(recipe.get('source_binding'))
    binding.extend(_binding_rows(sources, 'source_binding'))
    if binding:
        table(('绑定项', '值'), binding)
    else:
        paragraph('未提交额外来源摘要；仅保留 run.json 自身绑定。')
    sizes = _record(recipe.get('split_rows')) or _record(audit.get('split_rows'))
    panel_rows: list[Row] = []
    for label, role, digest, row_count in (
            ('TRAIN 候选', '预测 R3 续算至七轮（全部候选配对）',
             train_panel_digest, candidate_rows),
            ('DEV', '直接七轮（未筛选）', dev_digest, _integer(sizes.get('dev'))),
            ('TEST', '直接七轮（未筛选，两臂共用）', test_digest,
             _integer(sizes.get('test')))):
        if row_count is not None:
            panel_rows.append((label, role, _count(row_count), digest or '—'))
        elif digest is not None:
            panel_rows.append((label, role, '—', digest))
    if panel_rows:
        table(('面板', '输入来源', '行', '端点 SHA-256'), panel_rows)
    paragraph('TRAIN 候选摘要同时绑定筛选审计与面板审计，但只对应全部候选配对；'
              '两臂各自选中的 TRAIN 摘要与行数另列。DEV 与 TEST 是分别生成、'
              '未筛选的直接七轮面板，且 TEST 是两臂共同领取的一次面板。')

    heading('已保存 TEST 结果')
    if test is None:
        paragraph('TEST 未提交或未形成完整结果。')
    else:
        arms = _record(test['arms'])
        rows = []
        for name in ARMS:
            arm = _record(arms[name])
            rows.append((_LABELS[name], _count(arm.get('correct')), _count(arm.get('rows')),
                         f"{cast(float, arm['accuracy']):.4%}",
                         f"{cast(float, arm['positive_recall']):.4%}",
                         f"{cast(float, arm['negative_recall']):.4%}",
                         f"{cast(float, arm['bce']):.8g}"))
        table(('方法', '正确', '行', '准确率', '正类召回', '负类召回', 'BCE'), rows)
        paired = _record(test['paired'])
        table(('配对', '胜', '负', '平', '差', '95% 下界', '95% 上界'), [(
            'screened − baseline', _count(paired.get('wins')),
            _count(paired.get('losses')), _count(paired.get('ties')),
            f"{cast(float, paired['difference']):+.4%}",
            f"{cast(float, paired['ci_lo']):+.4%}",
            f"{cast(float, paired['ci_hi']):+.4%}")])
        decision = _record(test['decision'])
        paragraph('筛错训练收益支持。' if decision.get('supported') is True
                  else '未观察到参考下界大于零的筛错训练收益。')
        if reference is not None:
            reference_arms, reference_id, reference_sha, reference_digest = reference
            reference_rows: list[Row] = []
            for name in ARMS:
                arm = _record(reference_arms[name])
                current = _record(arms[name])
                change = (cast(float, current['accuracy'])
                          - cast(float, arm['accuracy'])) * 100
                reference_rows.append((
                    f'{_LABELS[name]}（历史 MLP）', _count(arm.get('correct')),
                    _count(arm.get('rows')), f"{cast(float, arm['accuracy']):.4%}",
                    f"{cast(float, arm['bce']):.8g}", f'{change:+.4f} 百分点'))
            paragraph(f'同面板历史 MLP 参考 {reference_id}（run.json SHA-256 '
                      f'{reference_sha}，TEST 端点 SHA-256 {reference_digest}）'
                      '只作描述性点对照。')
            table(('参考臂', '正确', '行', '准确率', 'BCE', '当前模型 − 参考（百分点）'),
                  reference_rows)
            paragraph('点变化 = 当前模型准确率 − 同面板历史 MLP 准确率；正值为当前模型更高。'
                      '参考聚合来自已保存记录，本报告不重评历史权重、不重算指标，'
                      '也不为参考提供新的推断区间。')
        figure('test-results', 'TEST 结果图', _result_svg(test))

    heading('训练、DEV 与部分证据')
    arms_summary = _record(summary.get('arms'))
    dev_rows = _integer(_record(recipe.get('split_rows')).get('dev'))
    progress: list[Row] = []
    for name in ARMS:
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
    work_caps, count_caps = _record(recipe.get('work_caps')), _record(recipe.get('count_caps'))
    work = {**_record(summary.get('work')), **counts}
    table(('单位', '尝试', '完成', '配方固定'), [
        (label, _count(work.get(f'attempted_{unit}')),
         _count(work.get(f'completed_{unit}')), _count(work_caps.get(unit)))
        for unit, label in _WORK
    ])
    table(('计数单位', '尝试', '完成', '配方固定'), [
        (label, _count(counts.get(f'attempted_{kind}')),
         _count(counts.get(f'completed_{kind}')), _count(count_caps.get(kind)))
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
