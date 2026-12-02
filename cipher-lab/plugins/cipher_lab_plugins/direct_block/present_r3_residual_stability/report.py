"""Render only saved terminal evidence; optional native exit comes from the collector."""
from __future__ import annotations

import json
import re
from base64 import b64decode
from collections.abc import Sequence
from hashlib import sha256
from html import escape
from math import isfinite
from typing import Any
from zlib import decompressobj
from zlib import error as ZlibError

from cipher_lab.artifacts import _MAX_FAILURE_EVIDENCE, _decode

from ..routed_lstm.cross_key_report import _CSS, Row, _count, _source, _svg, _table
from . import config

_TITLE = 'PRESENT-80 三轮同钥训练稳定性对照'
_FLOW = (
    '固定 TRAIN 明文与两钥标签，核对归档指纹',
    '四个钥／种子组合，依次拟合原版与固定残差版',
    '原版读出 h，残差版读出 h + x[:,15,:]，记录原生批探针',
    '固定第 100 轮，八臂严格回读后生成两份 TEST 标签',
    '等权评分，计算残差减原版的配对差与预定判据',
)
_SCOPE = ('结论限于预选的四对、固定明文面板与公开减轮合成输入。'
          '残差同时改变读出特征和反传路径，探针提供时序证据，不能单独识别作用机制。')
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_COLORS = ('#124c76', '#438bc5', '#8e381b', '#d77c34', '#2b624b', '#58a183', '#641d7e', '#ae62b4')
_MISSING = '—'


def _record(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _points(value: object) -> list[dict[str, Any]]:
    return [_record(point) for point in value] if isinstance(value, list) else []


def _number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and isfinite(value) else None


def _metric(value: object, fmt: str = '.9g') -> str:
    number = _number(value)
    return format(number, fmt) if number is not None else _MISSING


def _text(value: object) -> str:
    if isinstance(value, bool):
        return '是' if value else '否'
    if isinstance(value, list):
        return ', '.join(_text(item) for item in value) or '无'
    return (escape(value).replace('|', '&#124;').replace('\n', ' ')
            if isinstance(value, str) else _MISSING)


def _method_svg() -> str:
    boxes = []
    for i, label in enumerate(_FLOW):
        y = 6 + i * 51
        if i:
            boxes.append(f'<path d="M450 {y-15}v12m-4 -4 4 4 4 -4" stroke="#64748b" '
                         'fill="none"/>')
        boxes.append(f'<rect x="110" y="{y}" width="680" height="35" rx="8" '
                     'fill="#eff6ff" stroke="#9cbbd7"/>')
        boxes.append(f'<text x="450" y="{y+23}" text-anchor="middle">{escape(label)}</text>')
    return _svg('method-flow', '训练与评分流程', ' → '.join(_FLOW), 250, boxes)


def _curve_svg(curves: dict[str, list[dict[str, Any]]]) -> str:
    points: dict[str, list[tuple[int, float]]] = {}
    for slot, records in curves.items():
        points[slot] = [(p['step'], number) for p in records
                        if type(p.get('step')) is int and p['step'] > 0
                        and (number := _number(p.get('train_bce'))) is not None and number >= 0]
    if not any(points.values()):
        return ''
    end = max(step for curve in points.values() for step, _ in curve)
    ceiling = max(.70, max(bce for curve in points.values() for _, bce in curve))
    marks = ['<path d="M62 25V230H710" fill="none" stroke="#64748b"/>',
             '<text x="54" y="25" text-anchor="end">BCE</text>']
    for i in range(5):
        level = ceiling * i / 4
        y = 230 - 200 * i / 4
        marks.append(f'<text x="54" y="{y+4}" text-anchor="end">{level:.2f}</text>')
        marks.append(f'<path d="M62 {y}H710" stroke="#dbe4ee"/>')
        tick = end * i // 4
        marks.append(f'<text x="{62+648*i/4}" y="249" text-anchor="middle">{tick:,}</text>')
    marks.append('<text x="386" y="272" text-anchor="middle">累计已完成更新</text>')
    for i, (slot, curve) in enumerate(points.items()):
        if not curve:
            continue
        color = _COLORS[i]
        coords = [(62 + 648 * step/end, 230 - 200 * bce/ceiling) for step, bce in curve]
        dash = ' stroke-dasharray="4 3"' if slot.endswith('-residual') else ''
        poly = ' '.join(f'{x:.2f},{y:.2f}' for x, y in coords)
        marks.append(f'<polyline points="{poly}" fill="none" stroke="{color}"{dash}/>')
        marks.append(f'<text x="727" y="{41+25*i}" fill="{color}">{slot}</text>')
        for (step, bce), (x, y) in zip(curve, coords, strict=True):
            marks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.8" fill="{color}">'
                         f'<title>{slot} · {step:,} · {bce:.9g}</title></circle>')
    return _svg('train-bce', '全程在线 TRAIN BCE', '按已完成更新数绘制已保存的轮末记录。',
                280, marks)


def _test_svg(arms: dict[str, Any]) -> str:
    marks = ['<path d="M175 21V230H825" fill="none" stroke="#64748b"/>']
    for j in range(5):
        x = 175 + j*162.5
        marks.append(f'<path d="M{x} 21V230" stroke="#dbe4ee"/>')
        marks.append(f'<text x="{x}" y="250" text-anchor="middle">{j*25}%</text>')
    count = 0
    for i, slot in enumerate(config.SLOTS):
        value = _number(_record(arms.get(slot)).get('accuracy'))
        if value is None or not 0 <= value <= 1:
            continue
        count += 1
        y = 24 + 25*i
        marks.append(f'<text x="166" y="{y+13}" text-anchor="end">{slot}</text>')
        marks.append(f'<rect x="175" y="{y}" width="{650*value:.3f}" height="16" '
                     f'fill="{_COLORS[i]}"><title>{value:.6%}</title></rect>')
        marks.append(f'<text x="{min(775, 179+650*value):.2f}" y="{y+13}" '
                     f'fill="#14253a">{value:.4%}</text>')
    return (_svg('test-accuracy', 'TEST 逐位准确率', '仅绘制终态已保存的 TEST 指标。', 260, marks)
            if count else '')


def _score_row(label: str, metrics: dict[str, Any]) -> Row:
    groups = _record(metrics.get('groups'))
    return (label, _metric(metrics.get('accuracy'), '.6%'), _metric(metrics.get('bce')),
            f"{_count(metrics.get('correct_blocks'))}/{_count(metrics.get('rows'))}",
            *(_metric(_record(groups.get(g)).get('accuracy'), '.6%') for g in _GROUPS))


def _native(record: bytes | None) -> dict[str, object]:
    if record is None:
        return {'state': 'UNKNOWN'}
    if re.fullmatch(rb'(?:0|[1-9][0-9]{0,9})\r?\n?', record) is None:
        raise ValueError('invalid collector native exit record')
    return {'state': 'RECORDED', 'exit_code': int(record), 'ref': 'exit.txt',
            'sha256': sha256(record).hexdigest()}


def recover_fit(recovery: dict[str, Any], slot: str) -> dict[str, Any]:
    """Read a bounded copy of an already committed fit from the fallback terminal."""
    pending = _record(recovery.get('pending_fit'))
    encoded = pending.get('data')
    if (pending.get('slot') != slot or pending.get('encoding') != config.RECOVERY_ENCODING
            or not isinstance(encoded, str) or len(encoded) > _MAX_FAILURE_EVIDENCE):
        return {}
    try:
        decoder = decompressobj()
        compressed = b64decode(encoded, validate=True)
        raw = decoder.decompress(compressed, config.RECOVERY_MAX_RAW_BYTES + 1)
        if len(raw) > config.RECOVERY_MAX_RAW_BYTES or not decoder.eof or decoder.unused_data:
            return {}
        fit = _record(_decode(raw))
    except (ValueError, ZlibError):
        return {}
    return fit if fit.get('slot') == slot else {}


def report_files(saved: dict[str, object], *,
                 native_record: bytes | None = None) -> dict[str, bytes]:
    """Use a RunStore read and, if collected, the exact native exit record bytes."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    recovery = _record(summary.get('recovery'))
    recipe = _record(saved.get('recipe'))
    historical = _record(summary.get('historical')) or _record(recipe.get('historical'))
    native = _native(native_record)
    provenance = (f"原始终态 `{source['run_ref']}`，SHA-256 `{source['run_sha256']}`。"
                  f"原生退出记录 {_text(native['state'])} {_count(native.get('exit_code'))}。")
    phase = summary.get('phase', recovery.get('phase'))
    active = summary.get('active_slot', recovery.get('active_slot'))
    admitted = summary.get('test_admitted', recovery.get('test_admitted'))
    status = (f"保存状态 {_text(saved.get('status'))}，阶段 {_text(phase)}，"
              f"当前臂 {_text(active)}，原因 {_text(summary.get('reason'))}，"
              f"TEST 准入 {_text(admitted)}。")
    markdown = [f'# {_TITLE}', '', provenance, '', status, '', '## 方法流程', '',
                ' → '.join(_FLOW), '', '[方法图](index.html#method-flow)', '']
    html = [f'<h1>{_TITLE}</h1><p>{provenance.replace("`", "")}</p><p>{status}</p>',
            f'<section><h2>方法流程</h2>{_method_svg()}</section>']

    def section(heading: str, columns: Row, rows: Sequence[Row], *, chart: str = '') -> None:
        markdown.extend((f'## {heading}', ''))
        if rows:
            table_md, table_html = _table(columns, rows)
            markdown.extend((*table_md, ''))
        else:
            markdown.extend(('暂无保存记录。', ''))
            table_html = '<p>暂无保存记录。</p>'
        html.append(f'<section><h2>{heading}</h2>{chart}{table_html}</section>')

    arms = _record(summary.get('arms', recovery.get('arms')))
    payloads = _record(saved.get('payloads'))
    fits = {slot: (_record(payloads.get(f'payload/{slot}.json')) or recover_fit(recovery, slot)
                   or _record(arms.get(slot))) for slot in config.SLOTS}
    if (recovery.get('pending_fit_omitted') == 'SIZE_LIMIT' and isinstance(active, str)
            and not _record(fits.get(active)).get('train')):
        omission = '当前臂的训练曲线和探针超出失败证据大小上限，已保存阶段、轮数和计量。'
        markdown.extend((omission, ''))
        html.append(f'<p>{omission}</p>')
    curves = {slot: _points(fit.get('train')) for slot, fit in fits.items()}
    train_rows: list[Row] = []
    groups: list[Row] = []
    history: list[Row] = []
    invalid_probes: list[Row] = []
    for slot, fit in fits.items():
        arm = _record(arms.get(slot)) or _record(fit.get('identity'))
        if not arm and not fit:
            continue
        curve = curves[slot]
        probes = _points(fit.get('probes'))
        probe_rows = fit.get('probe_rows')
        if probe_rows is None and probes:
            probe_rows = sum(p['rows'] for p in probes if type(p.get('rows')) is int)
        for point in probes:
            if point.get('status') == 'INVALID':
                invalid_probes.append((slot, _count(point.get('step')), _count(point.get('rows')),
                                       _text(point.get('reason')),
                                       _text(point.get('input_sha256'))))
        short = [p for p in probes if type(p.get('rows')) is int
                 and type(recipe.get('batch_size')) is int and p['rows'] < recipe['batch_size']]
        train_rows.append((slot, _count(arm.get('epochs_completed')),
                           _metric(curve[0].get('train_bce') if curve else None),
                           _metric(curve[-1].get('train_bce') if curve else None),
                           _count(len(probes)) if 'probes' in fit else _MISSING, _count(probe_rows),
                           ', '.join(f"{p['step']} ({p['rows']} 行)" for p in short) or _MISSING,
                           _text(arm.get('best_reloaded'))))
        curve_groups = _points(fit.get('group_train'))
        if curve_groups:
            endpoints = curve_groups[:1] + (curve_groups[-1:] if len(curve_groups) > 1 else [])
            for point in endpoints:
                groups.append((slot, _count(point.get('epoch')),
                               *(f"{_metric(g.get('bce'))} / {_metric(g.get('accuracy'), '.4%')}"
                                 for g in _points(point.get('groups')))))
        prior = _record(arm.get('historical'))
        if prior:
            history.append((slot, _text(prior.get('expected')),
                            _metric(prior.get('first_train_bce')),
                            _metric(prior.get('last_train_bce')),
                            _metric(prior.get('test_accuracy'), '.6%'),
                            _metric(prior.get('test_bce')), _text(prior.get('train_curve_sha256'))))
    train_chart = _curve_svg(curves)
    section('同期 TRAIN 与回读', ('臂', '完成轮数', '首轮 BCE', '末次保存 BCE', '探针批数',
                               '探针行数', '短探针（更新前步数）', '已回读'), train_rows,
            chart=train_chart)
    if train_chart:
        markdown.extend(('[全程在线 TRAIN BCE](index.html#train-bce)', ''))
    if invalid_probes:
        section('无效探针', ('臂', '更新前步数', '行数', '原因', '批输入 SHA-256'), invalid_probes)
    section('TRAIN 四组首末记录', ('臂', '轮次', *(f'余 {i} BCE / ACC' for i in range(4))), groups)
    section('历史原版摘要', ('对应同期臂', '历史状态', 'TRAIN 首轮 BCE', 'TRAIN 末轮 BCE',
                            'TEST ACC', 'TEST BCE', '历史曲线 SHA-256'), history)

    test = _record(summary.get('test')) if saved.get('status') == 'SUCCEEDED' else {}
    test_arms, constant = _record(test.get('arms')), _record(test.get('constant'))
    evaluation = _record(test.get('verdict'))
    scores = [_score_row(slot, _record(test_arms[slot]))
              for slot in config.SLOTS if slot in test_arms]
    scores += [_score_row(f'{key} TRAIN 常数', _record(constant[key]))
               for key in config.KEYS if key in constant]
    test_chart = _test_svg(test_arms)
    section('TEST', ('臂', '逐位 ACC', 'BCE', '全对块数 / 行', *(f'余 {i} ACC' for i in range(4))),
            scores, chart=test_chart)
    if test_chart:
        markdown.extend(('[TEST 逐位准确率图](index.html#test-accuracy)', ''))
    paired, statuses = _record(test.get('paired')), _record(evaluation.get('arm_status'))
    deltas = [(pair, _metric(_record(paired[pair]).get('accuracy_difference'), '+.6%'),
               _metric(_record(paired[pair]).get('bce_difference'), '+.9g'),
               _text(statuses.get(f'{pair}-original')), _text(statuses.get(f'{pair}-residual')))
              for pair in config.PAIRS if pair in paired]
    section('配对差（残差减原版）',
            ('组合', 'ACC 差（百分点）', 'BCE 差', '原版状态', '残差状态'), deltas)
    fractions = _record(evaluation.get('passed_fraction'))
    decision = (f"判读 {_text(evaluation.get('outcome'))}。原版达标比例 "
                f"{_metric(fractions.get('original'), '.0%')}，残差版达标比例 "
                f"{_metric(fractions.get('residual'), '.0%')}。"
                f"原版复现偏差 {_text(evaluation.get('baseline_mismatches'))}，"
                f"挽救组合 {_text(evaluation.get('rescued'))}，退化组合 "
                f"{_text(evaluation.get('regressions'))}。")
    markdown.extend((decision, ''))
    html.append(f'<p>{decision}</p>')
    saved_counts = _record(saved.get('counts'))
    work = _record(summary.get('work'))
    if (recovery and not work and all(type(saved_counts.get(f'{stage}_forward_rows')) is int
                                      for stage in ('attempted', 'completed'))):
        work = config.work_summary(saved_counts, arms)
    counts = {**saved_counts, **work}
    count_rows = [(name, _count(counts.get(f'attempted_{name}')),
                   _count(counts.get(f'completed_{name}'))) for name in (
                       'fits', 'real_blocks', 'null_words', 'optimizer_updates', 'forward_rows',
                       'train_presentations', 'test_forward_rows')]
    section('正式累计计量', ('计量单位', '尝试', '完成'), count_rows)
    preflight = _record(summary.get('preflight'))
    if preflight:
        preflight_counts = _record(preflight.get('counts'))
        section('人工确定性预检计量', ('计量单位', '尝试', '完成'), [
            (unit, _count(preflight_counts.get(f'attempted_{unit}')),
             _count(preflight_counts.get(f'completed_{unit}')))
            for unit in ('optimizer_updates', 'forward_rows')
        ])
        replay_status = (f"人工预检状态 {_text(preflight.get('status'))}，"
                         f"墙钟 {_metric(preflight.get('wall_seconds'))} 秒。")
        markdown.extend((replay_status, ''))
        html.append(f'<p>{replay_status}</p>')
    limits = (f"实际墙钟 {_metric(counts.get('wall_elapsed_seconds'))} 秒，CPU "
              f"{_metric(counts.get('cpu_elapsed_seconds'))} 秒，采样 RSS "
              f"{_count(counts.get('rss_bytes'))} 字节，DEV 选择 "
              f"{_count(counts.get('dev_selections'))} 次。")
    markdown.extend((limits, '', _SCOPE, '', '[终态索引](source.json)', ''))
    html.extend((f'<p>{limits}</p><p>{_SCOPE}</p>', '<p><a href="source.json">终态索引</a></p>'))
    evidence = [(f'历史 {name}', _text(historical.get(name))) for name in (
        'run_id', 'run_ref', 'run_sha256', 'receipt_ref', 'receipt_sha256', 'commit',
    )]
    if native_record is not None:
        evidence.append(('原生退出记录 SHA-256', _text(native['sha256'])))
    for ref, artifact in _record(saved.get('artifacts')).items():
        evidence.append((_text(ref), _text(_record(artifact).get('sha256'))))
    section('来源与工件 SHA-256', ('来源', '身份'), evidence)
    source_rows = [(_text(ref), _text(digest))
                   for ref, digest in sorted(_record(saved.get('source')).items())]
    if source_rows:
        src_md, src_html = _table(('源码文件', 'SHA-256'), source_rows)
        markdown.extend(('## 源码清单', '', *src_md, ''))
        html.append(f'<details><summary>源码清单</summary>{src_html}</details>')
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{_TITLE}</title><style>{_CSS}</style><main>{"".join(html)}</main></html>')
    return {'report.md': '\n'.join(markdown).encode(), 'index.html': page.encode(),
            'source.json': (json.dumps(source, sort_keys=True, ensure_ascii=False) + '\n').encode()}
