"""Render the saved PRESENT R3 state-pair experiment as public aggregate evidence."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from math import isfinite
from typing import Literal, cast

from ..present_r3_r7_screen.report import (
    _flow_svg,
    _integer,
    _public_digest,
    _public_token,
    _record,
)
from ..routed_lstm.cross_key_report import _CSS, Row, _count, _source, _svg, _table
from . import config
from .score import ARMS, valid_metrics, valid_test

_TITLE = 'PRESENT-80 第三轮状态配对与四轮后缀区分'
_SPLIT_ROWS = config.SPLIT_ROWS
_LABELS = {'true': '真状态训练', 'predicted': '预测状态训练'}
_COLORS = {'true': '#245d99', 'predicted': '#a44a20', 'paired': '#175e93'}
_EPOCHS = config.EPOCHS
_STEPS = config.steps_per_fit() // _EPOCHS
_DOMAIN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}')
_WORK_LABELS = {
    'fits': '拟合', 'train_presentations': 'TRAIN 呈现',
    'dev_forward_pairs': 'DEV 前向对', 'test_forward_pairs': 'TEST 前向对',
    'frozen_predictor_endpoints': '冻结预测器锚点',
    'reference_r3_blocks': '真实 R3 前缀块', 'kat_blocks': '公开 KAT 块',
}
_COUNT_LABELS = {
    'real_blocks': '密码处理块（含 KAT）', 'null_words': '空标签',
    'optimizer_updates': '优化器更新', 'forward_rows': '前向总行',
}
_WORK_CAPS = config.work_caps()
_COUNT_CAPS = cast(dict[str, int], dict(config.CAPS))
_FIT_CAPS = {'forward_rows': _EPOCHS * _SPLIT_ROWS['train'],
             'optimizer_updates': _EPOCHS * _STEPS}
_DIGEST_FIELDS = ('anchor_sha256', 'mask_sha256')


def _flow(output_round: int, round_name: str) -> tuple[str, ...]:
    return (
        f'固定合成钥 K01。公开 KAT 核对真实第三轮状态续算至第{round_name}轮。',
        'TRAIN 两臂按行共享明文锚点、掩码、标签与批序。预测臂用冻结三轮残差 LSTM。',
        f'从含末白化的第三轮锚状态及其 XOR 配对状态续算第 4–{output_round} 轮。错误锚同样保留。',
        f'Shared-M 单对结构卡只接收完整{round_name}轮密文对，卡内计算 XOR，每对输出一个 logit。',
        '两臂从头拟合，使用 FP32 RMSprop、初值 73、批序 20261201、batch 256、固定 e20。',
        'DEV 和 TEST 都来自真实状态配对。两份 e20 严格回读且 DEV 有效后才领取共享 TEST。',
    )


@dataclass(frozen=True)
class _R7Reference:
    binding: Sequence[Row]
    arms: dict[str, dict[str, object]]


def _bce(value: object) -> float | None:
    if type(value) is int and 0 <= value and value.bit_length() < 1024:
        return float(value)
    return value if type(value) is float and isfinite(value) and value >= 0 else None


def _curve(arm: dict[str, object]) -> dict[int, float]:
    points: dict[int, float] = {}
    raw = arm.get('train')
    if isinstance(raw, list):
        for entry in raw:
            point = _record(entry)
            epoch = _integer(point.get('epoch'))
            bce = _bce(point.get('train_bce'))
            if (epoch is not None and 1 <= epoch <= _EPOCHS and bce is not None
                    and _integer(point.get('step')) == epoch * _STEPS):
                points[epoch] = bce
    return dict(sorted(points.items()))


def _pairing(value: object, pair_fields: tuple[str, ...]) -> dict[str, int] | None:
    audit = _record(value)
    counts = {key: _integer(audit.get(key)) for key in pair_fields}
    if any(item is None for item in counts.values()):
        return None
    rows, correct, consistent, pos, neg = cast(tuple[int, ...], tuple(counts.values()))
    if (not 0 < rows <= _SPLIT_ROWS['train'] or pos != neg or pos + neg != rows
            or correct > rows or consistent != correct):
        return None
    return cast(dict[str, int], counts)


def _split_rows_ok(value: object) -> bool:
    rows = _record(value)
    return set(rows) == set(_SPLIT_ROWS) and all(
        _integer(rows[name]) == expected for name, expected in _SPLIT_ROWS.items())


def _domain(value: object) -> str | None:
    return value if isinstance(value, str) and _DOMAIN.fullmatch(value) else None


def _difference(value: object) -> bool:
    return (_integer(value) == config.DIFFERENCE or
            (isinstance(value, str)
             and re.fullmatch(r'0[xX][0-9a-fA-F_]{1,19}', value) is not None
             and value[2:].replace('_', '').lower().lstrip('0') == f'{config.DIFFERENCE:x}'))


def _panel_ok(audit: dict[str, object], recipe: dict[str, object],
              suffix: list[int], *, require_state_digests: bool) -> bool:
    rounds = audit.get('suffix_rounds')
    if (not _split_rows_ok(audit.get('split_rows')) or audit.get('key_id') != 'K01'
            or _integer(audit.get('split_seed')) is None
            or _domain(audit.get('split_domain')) is None
            or not _difference(audit.get('difference')) or audit.get('label_boundary') != 'r3-state'
            or type(rounds) is not list or rounds != suffix
            or any(type(item) is not int for item in rounds)):
        return False
    for field in ('key_id', 'split_seed', 'split_domain'):
        if field in recipe and (type(recipe[field]) is not type(audit[field])
                                or recipe[field] != audit[field]):
            return False
    if 'domain' in recipe and recipe['domain'] != audit['split_domain']:
        return False
    if 'difference' in recipe and not _difference(recipe['difference']):
        return False
    for field in _DIGEST_FIELDS:
        digests = _record(audit.get(field))
        if set(digests) != set(_SPLIT_ROWS) or any(
                _public_digest(item) is None for item in digests.values()):
            return False
    if 'state_pair_sha256' not in audit:
        return not require_state_digests
    state_digests = _record(audit['state_pair_sha256'])
    if set(state_digests) != set(_SPLIT_ROWS):
        return False
    for split, value in state_digests.items():
        digests = _record(value)
        if set(digests) != (set(ARMS) if split == 'train' else {'true'}) or any(
                _public_digest(item) is None for item in digests.values()):
            return False
    return True


def _recipe_ok(recipe: dict[str, object], run_id: str, method: str,
               output_round: Literal[7, 10]) -> bool:
    expected: dict[str, object] = {
        'batch_size': config.BATCH_SIZE, 'epochs': _EPOCHS, 'dtype': 'FP32',
        'init_seed': config.INIT_SEED, 'order_seed': config.ORDER_SEED,
        'count_caps': _COUNT_CAPS, 'work_caps': _WORK_CAPS,
    }
    if output_round == 10:
        if (_integer(recipe.get('rounds')) != output_round
                or any(type(recipe.get(key)) is not type(value) for key, value in expected.items())
                or any(type(cap) is not int for key in ('count_caps', 'work_caps')
                       for cap in _record(recipe[key]).values())):
            return False
    optimizer = _record(recipe.get('optimizer'))
    return (_split_rows_ok(recipe.get('split_rows'))
            and recipe.get('run_id') == run_id and recipe.get('method') == method
            and recipe.get('slots') == list(ARMS)
            and _integer(recipe.get('parameters')) == config.PARAMETERS
            and all(recipe.get(key, value) == value for key, value in expected.items())
            and optimizer.get('name') == 'RMSprop')


def _complete_ledger(actual: object, caps: dict[str, int]) -> bool:
    ledger = _record(actual)
    return all(_integer(ledger.get(f'{phase}_{unit}')) == expected
               for unit, expected in caps.items() for phase in ('attempted', 'completed'))


def _arm_ok(name: str, arm: dict[str, object], curve: dict[int, float],
            artifacts: dict[str, object], method: str) -> bool:
    params = _integer(arm.get('parameters'))
    trainable = _integer(arm.get('trainable_parameters'))
    raw = arm.get('train')
    selected = _record(arm.get('selected'))
    ref = f'model/{name}.pt'
    metadata = _record(artifacts.get(ref))
    size, digest = _integer(metadata.get('bytes')), _public_digest(metadata.get('sha256'))
    return (arm.get('slot') == name and _integer(arm.get('input_bits')) == config.INPUT_BITS
            and arm.get('checkpoint_identity') == f'{method}/{name}/e{_EPOCHS}'
            and all(arm.get(key) is True for key in ('fit_attempted', 'fit_completed',
                                                     'best_reloaded'))
            and _integer(arm.get('epochs_completed')) == _EPOCHS
            and params == config.PARAMETERS and trainable is not None and 0 < trainable <= params
            and valid_metrics(arm.get('dev'), _SPLIT_ROWS['dev']) is not None
            and list(curve) == list(range(1, _EPOCHS + 1))
            and isinstance(raw, list) and len(raw) == _EPOCHS
            and [point.get('epoch') for point in map(_record, raw)] == list(curve)
            and _integer(selected.get('epoch')) == _EPOCHS
            and _integer(selected.get('step')) == _EPOCHS * _STEPS
            and _bce(selected.get('train_bce')) == curve[_EPOCHS]
            and selected.get('ref') == ref and selected.get('sha256') == digest
            and digest is not None and metadata.get('kind') == 'model'
            and size is not None and 0 < size <= config.CHECKPOINT_BYTES
            and _complete_ledger(arm.get('meter'), _FIT_CAPS))


def _curve_svg(curves: dict[str, dict[int, float]]) -> str:
    max_epoch = max(epoch for curve in curves.values() for epoch in curve)
    upper = max(.01, *(bce for curve in curves.values() for bce in curve.values()))
    marks = ['<text x="80" y="20">TRAIN BCE</text>',
             '<text x="470" y="246" text-anchor="middle">epoch</text>']
    for scale in (0., .25, .5, .75, 1.):
        height = 200 - 155 * scale
        marks.extend((f'<path d="M80 {height:.3f}H850" stroke="#dbe4ee"/>',
                      f'<text x="72" y="{height + 5:.3f}" text-anchor="end">'
                      f'{upper * scale:.4g}</text>'))
    for epoch in sorted({1 + (max_epoch - 1) * i // 4 for i in range(5)}):
        x = 80 + 770 * (epoch - 1) / max(1, max_epoch - 1)
        marks.append(f'<text x="{x:.3f}" y="224" text-anchor="middle">{epoch}</text>')
    for i, (name, points) in enumerate(curves.items()):
        if not points:
            continue
        color = _COLORS[name]
        coords = [(80 + 770 * (epoch - 1) / max(1, max_epoch - 1), 200 - 155 * (bce / upper))
                  for epoch, bce in points.items()]
        trail = ' '.join(f'{x:.3f},{y:.3f}' for x, y in coords)
        marks.extend((f'<text x="{240 + 250 * i}" y="20" fill="{color}">{_LABELS[name]}</text>',
                      f'<polyline data-arm="{name}" points="{trail}" fill="none" '
                      f'stroke="{color}" stroke-width="2"/>'))
        for (epoch, bce), (x, y) in zip(points.items(), coords, strict=True):
            marks.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{color}">'
                         f'<title>{name} · epoch {epoch} · BCE {bce:.8g}</title></circle>')
    return _svg('train-curves', '在线 TRAIN BCE', '每个点对应一个已保存的完整 epoch。', 260, marks)


def _pct(value: object) -> str:
    return f'{cast(float, value):.4%}'


def _points(value: object) -> str:
    return f'{100 * cast(float, value):+.4f}'


def _result_svg(result: dict[str, object]) -> str:
    arms, intervals = _record(result['arms']), _record(result['accuracy_intervals'])
    paired = _record(result['paired'])
    marks: list[str] = []
    for i, name in enumerate((*ARMS, 'paired')):
        is_paired = name == 'paired'
        bounds = paired if is_paired else _record(intervals[name])
        point = paired['difference'] if is_paired else _record(arms[name])['accuracy']
        lo, hi = bounds['ci_lo'], bounds['ci_hi']
        left, span = (-1., 2.) if is_paired else (0., 1.)

        def x(value: object) -> float:
            return 240 + 580 * (cast(float, value) - left) / span

        y = 34 + i * 74
        color = _COLORS[name]
        label = '预测 − 真实（配对差）' if is_paired else _LABELS[name]
        fmt = _points if is_paired else _pct
        unit = ' 百分点' if is_paired else ''
        reference = '0' if is_paired else '50%'
        marks.extend((f'<g data-series="{name}">',
                      f'<text x="14" y="{y + 5}">{label}</text>',
                      f'<path d="M240 {y}H820" stroke="#9cbbd7"/>',
                      f'<path d="M530 {y - 12}v24" stroke="#64748b" stroke-dasharray="3 2"/>',
                      f'<text x="530" y="{y - 16}" text-anchor="middle">{reference}</text>',
                      f'<path d="M{x(lo):.3f} {y}H{x(hi):.3f}" '
                      f'stroke="{color}" stroke-width="4"/>',
                      f'<circle cx="{x(point):.3f}" cy="{y}" r="5" fill="{color}"/>',
                      f'<text x="240" y="{y + 27}">{fmt(point)}{unit} · 95% '
                      f'[{fmt(lo)}, {fmt(hi)}]{unit}</text></g>'))
    return _svg('test-results', '共享 TEST 准确率与配对差',
                '上两行量程为 0% 至 100%，虚线为 50%。配对差量程为 ±100 百分点，'
                '虚线为零。点和线段均取自保存的结果。', 225, marks)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Bind reports to the saved run and present only verifiable aggregate evidence."""
    return _report_files(saved, run_id=config.RUN_ID, method=config.METHOD, output_round=7)


def _report_files(saved: dict[str, object], *, run_id: str, method: str,
                  output_round: Literal[7, 10],
                  r7_reference: _R7Reference | None = None) -> dict[str, bytes]:
    is_r10 = output_round == 10
    suffix = list(range(4, output_round + 1))
    round_name = '十' if is_r10 else '七'
    pairing_key = f'consistent_r{output_round}_pairs'
    pair_fields = ('rows', 'correct_anchors', pairing_key, 'positive_rows', 'negative_rows')
    title = 'PRESENT-80 第三轮状态配对与十轮输出区分' if is_r10 else _TITLE
    flow = _flow(output_round, round_name)
    work_labels = {**_WORK_LABELS, 'direct_r7_blocks': f'直接{round_name}轮块',
                   'resumed_r7_blocks': f'第 4–{output_round} 轮续算块'}
    if not {'run_id', 'run_ref', 'run_sha256'} <= saved.keys():
        raise ValueError('missing public report provenance')
    source = _source(saved)
    if is_r10 and source['run_id'] != run_id:
        raise ValueError('invalid public R10 report provenance')
    status = saved.get('status')
    if status not in ('SUCCEEDED', 'FAILED', 'STOPPED', 'ALARM'):
        raise ValueError('invalid terminal report status')
    success = status == 'SUCCEEDED'
    summary, recipe = _record(saved.get('summary')), _record(saved.get('recipe'))
    audit, arm_records = _record(summary.get('panel_audit')), _record(summary.get('arms'))
    arms = {name: _record(arm_records.get(name)) for name in ARMS}
    curves = {name: _curve(arm) for name, arm in arms.items()}
    pairing = _pairing(summary.get('state_pairing'), pair_fields)
    result = valid_test(summary.get('test'), _SPLIT_ROWS['test']) if success else None
    artifacts = _record(saved.get('artifacts'))
    if success and (summary.get('phase') != 'COMPLETE' or summary.get('public_kat') != 'PASSED'
                    or summary.get('test_admitted') is not True or result is None
                    or source['run_id'] != run_id or summary.get('run_id') != run_id
                    or summary.get('method') != method or (is_r10 and r7_reference is None)
                    or not _recipe_ok(recipe, run_id, method, output_round)
                    or not _panel_ok(audit, recipe, suffix, require_state_digests=is_r10)
                    or pairing is None or pairing['rows'] != _SPLIT_ROWS['train']
                    or set(arm_records) != set(ARMS)
                    or not all(_arm_ok(name, arms[name], curves[name], artifacts, method)
                               for name in ARMS)
                    or not _complete_ledger(summary.get('work'), _WORK_CAPS)
                    or not _complete_ledger(saved.get('counts'), _COUNT_CAPS)):
        raise ValueError('complete PRESENT R3 state-pair evidence required')

    state = ' / '.join([str(status), *filter(None, (
        _public_token(summary.get(key)) for key in ('phase', 'reason', 'public_kat')))])
    md = [f'# {title}', '', state, '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{title}</title><style>{_CSS}</style></head><body><main>',
            f'<h1>{title}</h1><p>{escape(state)}</p>']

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

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    heading('方法与预定判据')
    paragraph(f'方法标识 {method}。状态层正类掩码 Δ3 = 0x0000_0000_00D0_0000。'
              '负类掩码均匀采样并排除零和 Δ3。各划分正负各半，明文锚点与完整状态端点跨划分隔离，'
              f'并排除冻结预测器已知明文。按序拼接两个 64 位输出为 128 位 C{output_round} ‖ '
              f'C{output_round}′。')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(flow, 1)), ''))
    page.append('<ol>' + ''.join(f'<li>{escape(step)}</li>' for step in flow) + '</ol>')
    figure('method-flow', '方法与门禁流程图', _flow_svg(flow))
    paragraph('两项绝对准确率和一项配对差使用三个同时双侧 95% Hoeffding 参考区间。'
              '准确率半径 √(ln 120 / (2N))，配对差半径为其两倍。'
              '只有准确率下界高于 50% 才支持分类优势，'
              '只有预测 − 真实的配对差下界高于零才支持额外收益。'
              '结论限于这把固定合成钥、本次已拟合模型及抽样口径。本轮没有独立新钥或训练种子复验。')

    heading('来源绑定、训练覆盖与共享面板')
    binding = [(label, cast(str, source[key])) for label, key in (
        ('run_id', 'run_id'), ('run_ref', 'run_ref'), ('run.json SHA-256', 'run_sha256'))]
    for key, checked in (
        ('key_id', 'K01' if audit.get('key_id') == 'K01' else None),
        ('key_batch_sha256', _public_digest(audit.get('key_batch_sha256'))),
        ('split_seed', _integer(audit.get('split_seed'))),
        ('split_domain', _domain(audit.get('split_domain'))),
        ('difference', '0x0000_0000_00D0_0000' if _difference(audit.get('difference')) else None),
        ('label_boundary', 'r3-state' if audit.get('label_boundary') == 'r3-state' else None),
        ('suffix_rounds', str(suffix) if audit.get('suffix_rounds') == suffix else None),
    ):
        if checked is not None:
            binding.append((key, str(checked)))
    table(('绑定项', '保存值'), binding)
    splits = _record(audit.get('split_rows'))
    state_digests = _record(audit.get('state_pair_sha256'))
    panel_rows: list[Row] = []
    for name in _SPLIT_ROWS:
        rows = _count(splits.get(name))
        panel_digests = tuple(_public_digest(_record(audit.get(field)).get(name)) or '—'
                              for field in _DIGEST_FIELDS)
        states = _record(state_digests.get(name))
        true = _public_digest(states.get('true')) or '—'
        predicted = _public_digest(states.get('predicted')) or '—'
        if any(item != '—' for item in (rows, *panel_digests, true, predicted)):
            panel_rows.append((name.upper(), rows, *panel_digests, true, predicted))
    if panel_rows:
        table(('面板', '保存行数', '锚点 SHA-256', '掩码 SHA-256', '真状态对 SHA-256',
               '预测状态对 SHA-256'), panel_rows)
    if pairing is not None:
        table(('TRAIN 配对行', '正类', '负类', '预测锚正确', '锚准确率', f'{round_name}轮一致对'),
              [(_count(pairing['rows']), _count(pairing['positive_rows']),
                _count(pairing['negative_rows']), _count(pairing['correct_anchors']),
                _pct(pairing['correct_anchors'] / pairing['rows']), _count(pairing[pairing_key]))])
    else:
        paragraph('尚无完整 TRAIN 状态配对审计。')
        partial = _record(summary.get('state_pairing'))
        pairing_rows = [(key, _count(partial[key])) for key in pair_fields
                        if _integer(partial.get(key)) is not None]
        if pairing_rows:
            table(('TRAIN 审计项', '已保存数值'), pairing_rows)
    pair_audit = _record(summary.get('state_pairing'))
    failure = _record(summary.get('state_pairing_failure'))
    endpoint = _record(failure.get('state_endpoint_failure')) or _record(
        pair_audit.get('state_endpoint_failure'))
    if is_r10 and not success:
        mismatch = _record(failure.get('replay_digest_failure')) or _record(
            pair_audit.get('replay_digest_failure'))
        split, field = _public_token(mismatch.get('split')), _public_token(mismatch.get('field'))
        expected = _public_digest(mismatch.get('expected_sha256'))
        actual = _public_digest(mismatch.get('actual_sha256'))
        if (split is not None and split in _SPLIT_ROWS
                and field is not None and field in (*_DIGEST_FIELDS, 'state_pair_sha256')
                and expected is not None and actual is not None and expected != actual):
            mismatch_rows: list[Row] = [
                ('split', split), ('field', field), ('expected_sha256', expected),
                ('actual_sha256', actual),
            ]
            slot = _public_token(mismatch.get('slot'))
            if slot is not None and slot in ARMS:
                mismatch_rows.append(('slot', slot))
            table(('R3 面板重放摘要不符', '已保存值'), mismatch_rows)
    if not success and endpoint:
        conflict: list[Row] = []
        for key, choices in (('split', _SPLIT_ROWS), ('prior_split', _SPLIT_ROWS),
                             ('slot', ARMS), ('prior_slot', ARMS)):
            item = _public_token(endpoint.get(key))
            if item is not None and item in choices:
                conflict.append((key, item))
        split = _public_token(endpoint.get('split')) or ''
        row_cap = _SPLIT_ROWS.get(split, max(_SPLIT_ROWS.values()))
        endpoint_rows = _integer(endpoint.get('rows'))
        if endpoint_rows is not None and 0 < endpoint_rows <= row_cap:
            conflict.append(('rows', _count(endpoint_rows)))
            row_cap = endpoint_rows
        unique = _integer(endpoint.get('unique_endpoints'))
        if unique is not None and 0 < unique <= 2 * row_cap:
            conflict.append(('unique_endpoints', _count(unique)))
        prior = _public_token(endpoint.get('prior_split')) or ''
        overlap = _integer(endpoint.get('overlapping_endpoints'))
        if (overlap is not None and 0 < overlap <= min(2 * row_cap, unique or 2 * row_cap,
                                                       2 * _SPLIT_ROWS.get(prior, row_cap))):
            conflict.append(('overlapping_endpoints', _count(overlap)))
        digest = _public_digest(endpoint.get('state_pair_sha256'))
        if digest is not None:
            conflict.append(('state_pair_sha256', digest))
        if conflict:
            table(('状态端点冲突审计', '已保存值'), conflict)

    heading('训练、权重与 DEV')
    fit_rows: list[Row] = []
    for name, arm in arms.items():
        if not arm:
            continue
        dev = valid_metrics(arm.get('dev'), _SPLIT_ROWS['dev']) or {}
        selected = _record(arm.get('selected'))
        fit_rows.append((
            _LABELS[name], _count(arm.get('epochs_completed')), _count(arm.get('parameters')),
            _count(arm.get('trainable_parameters')),
            '通过' if arm.get('fit_completed') is True else '—',
            '通过' if arm.get('best_reloaded') is True else '—',
            _count(dev.get('correct')), _pct(dev['accuracy']) if dev else '—',
            f"{cast(float, dev['bce']):.8g}" if dev else '—',
            _public_digest(selected.get('sha256')) or '—',
        ))
    if fit_rows:
        table(('臂', '完成 epoch', '总参数', '可训练参数', '拟合', '严格回读', 'DEV 正确',
               'DEV 准确率', 'DEV BCE', '权重 SHA-256'), fit_rows)
    if any(curves.values()):
        figure('train-curves', '已保存的 TRAIN BCE 曲线', _curve_svg(curves))
        table(('epoch', '真状态 TRAIN BCE', '预测状态 TRAIN BCE'), [
            (str(epoch), *(f'{curves[name][epoch]:.8g}' if epoch in curves[name] else '—'
                           for name in ARMS))
            for epoch in sorted(curves['true'].keys() | curves['predicted'].keys())
        ])

    heading('共享 TEST 结果')
    if result is None:
        paragraph('TEST 未提交或未形成完整结果。')
        admitted = summary.get('test_admitted')
        if type(admitted) is bool:
            paragraph(f'TEST 准入 = {admitted}。')
    else:
        intervals, metrics = map(_record, (result['accuracy_intervals'], result['arms']))
        decision = _record(result['decision'])
        supported = _record(decision['accuracy_advantage_supported'])
        test_rows: list[Row] = []
        for name in ARMS:
            arm, ci = _record(metrics[name]), _record(intervals[name])
            test_rows.append((
                _LABELS[name], _count(arm['rows']), _count(arm['correct']), _pct(arm['accuracy']),
                _pct(ci['ci_lo']), _pct(ci['ci_hi']), _pct(arm['positive_recall']),
                _pct(arm['negative_recall']), f"{cast(float, arm['bce']):.8g}",
                '支持' if supported[name] is True else '未达判据',
            ))
        table(('臂', '对数', '正确', '准确率', '95% 下界', '95% 上界', '正类召回', '负类召回',
               'BCE', '分类优势'), test_rows)
        paired = _record(result['paired'])
        table(('配对方向', '胜', '负', '平', '差（百分点）', '95% 下界', '95% 上界', '额外收益'), [(
            'predicted − true', _count(paired['wins']), _count(paired['losses']),
            _count(paired['ties']), _points(paired['difference']), _points(paired['ci_lo']),
            _points(paired['ci_hi']),
            '支持' if decision['predicted_benefit_supported'] is True else '未达判据',
        )])
        figure('test-results', '共享 TEST 结果图', _result_svg(result))
        if r7_reference is not None:
            heading('C7 与 C10 的 TEST 点估计比较')
            paragraph('C7 与 C10 的共享 TEST 使用相同的有序真 R3 状态对。下表仅比较保存的点估计，'
                      '属于已观察 C7 面板上的探索比较。三项参考区间仅适用于 C10 的 TEST 结果。')
            table(('R7 参考绑定项', '保存值'), r7_reference.binding)
            comparison_rows: list[Row] = []
            for name in ARMS:
                old, current = r7_reference.arms[name], _record(metrics[name])
                old_acc, new_acc = cast(float, old['accuracy']), cast(float, current['accuracy'])
                old_bce, new_bce = cast(float, old['bce']), cast(float, current['bce'])
                comparison_rows.append((
                    _LABELS[name], _pct(old_acc), _pct(new_acc), _points(new_acc - old_acc),
                    f'{old_bce:.8g}', f'{new_bce:.8g}', f'{new_bce - old_bce:+.8g}',
                ))
            table(('臂', 'C7 准确率', 'C10 准确率', 'C10 − C7 准确率（百分点）',
                   'C7 BCE', 'C10 BCE', 'C10 − C7 BCE'), comparison_rows)

    heading('执行计量')
    work = _record(summary.get('work'))
    counts = _record(saved.get('counts'))
    table(('单位', '尝试', '完成', '配方固定'), [
        (label, _count(ledger.get(f'attempted_{unit}')), _count(ledger.get(f'completed_{unit}')),
         _count(expected))
        for ledger, caps, labels in ((work, _WORK_CAPS, work_labels),
                                     (counts, _COUNT_CAPS, _COUNT_LABELS))
        for unit, expected in caps.items() for label in (labels[unit],)
    ])
    page.append('</main></body></html>')
    return {'report.md': '\n'.join(md).encode('utf-8'),
            'index.html': '\n'.join(page).encode('utf-8'),
            'source.json': json.dumps(source, ensure_ascii=True, sort_keys=True).encode('ascii')}
