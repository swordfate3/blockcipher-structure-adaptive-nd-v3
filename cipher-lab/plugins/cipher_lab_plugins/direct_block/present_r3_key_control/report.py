"""Render the native report trio from saved training and TEST aggregates."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import Any, cast

from ..routed_lstm.cross_key_report import _CSS, _count, _source, _svg, _table
from .config import ARMS, KEY_BATCH_ID, METHOD, SLOTS

Record = dict[str, Any]
Row = tuple[str, ...]
Curve = list[tuple[int, float]]

_TITLE = 'PRESENT-80 三轮固定明文换钥对照'
_FLOW = (
    '核对公开 KAT、确定性回放和冻结明文面板，TRAIN 与 TEST 互斥。',
    '按 K01 / 71、K02 / 71、K02 / 73、K01 / 73 从头拟合。四臂使用同一明文、'
    '批序、正确接线 LSTM 和 FP32 RMSprop。同一种子内只更换标签密钥。',
    '严格回读四份末轮权重，再生成两钥的 TEST 标签并各预测一次。'
    '按同一明文配对，每臂用自己的密钥标签计分。',
)
_KEYS = tuple(sorted({key for key, _ in ARMS.values()}))
_LABELS = {slot: f'{key} / {seed}' for slot, (key, seed) in ARMS.items()}
_LABELS.update({key: f'{key} TRAIN 常数' for key in _KEYS})
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_COLORS = {'K01': '#245d99', 'K02': '#a44a20'}
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_SHA = re.compile(r'[0-9a-f]{64}')
_RUNTIME_STRING = re.compile(r'[A-Za-z0-9:][A-Za-z0-9 ._+():-]{0,95}')


def _train_curves(arms: Record) -> dict[str, Curve]:
    curves: dict[str, Curve] = {}
    for slot in SLOTS:
        points: Curve = []
        for point in arms.get(slot, {}).get('train', []):
            epoch, bce = point['epoch'], point['train_bce']
            if (type(epoch) is int and epoch > 0 and type(bce) in (int, float)
                    and 0 <= bce and isfinite(bce)):
                points.append((epoch, bce))
        if points:
            curves[slot] = points
    return curves


def _curve_svg(curves: dict[str, Curve]) -> str:
    left, right, top, bottom = 80, 868, 38, 272
    last = max(epoch for curve in curves.values() for epoch, _ in curve)
    upper = max(.01, max(bce for curve in curves.values() for _, bce in curve))

    def x(epoch: int) -> float:
        return left + (epoch - 1) / max(last - 1, 1) * (right - left)

    def y(bce: float) -> float:
        return bottom - bce / upper * (bottom - top)

    marks: list[str] = []
    for step in range(5):
        value = upper * step / 4
        height = y(value)
        marks.extend((f'<path d="M{left} {height:.3f}H{right}" stroke="#dbe4ee"/>',
                      f'<text x="{left - 8}" y="{height + 5:.3f}" text-anchor="end">'
                      f'{value:.4g}</text>'))
    for epoch in sorted({1, last, *(1 + (last - 1) * i // 4 for i in range(1, 4))}):
        marks.append(f'<text x="{x(epoch):.3f}" y="294" text-anchor="middle">{epoch}</text>')
    marks.extend(('<text x="474" y="320" text-anchor="middle">epoch</text>',
                  '<text x="80" y="20">TRAIN BCE</text>'))
    for index, (slot, curve) in enumerate(curves.items()):
        key, seed = ARMS[slot]
        color = _COLORS[key]
        dash = ' stroke-dasharray="6 4"' if seed == 73 else ''
        legend = 184 + 175 * index
        marks.extend((f'<path d="M{legend} 17h24" stroke="{color}"{dash}/>',
                      f'<text x="{legend + 30}" y="22">{_LABELS[slot]}</text>'))
        coords = ' '.join(f'{x(epoch):.3f},{y(bce):.3f}' for epoch, bce in curve)
        marks.append(f'<polyline data-arm="{slot}" points="{coords}" fill="none" '
                     f'stroke="{color}" stroke-width="2"{dash}/>')
        for epoch, bce in curve:
            marks.append(f'<circle cx="{x(epoch):.3f}" cy="{y(bce):.3f}" r="2.2" fill="{color}">'
                         f'<title>{_LABELS[slot]} · epoch {epoch} · BCE {bce:.8g}</title></circle>')
    return _svg('train-curves', '在线 TRAIN BCE', '每个点对应一次已保存的完整 epoch。', 334, marks)


def _accuracy_svg(entries: Sequence[tuple[str, Record]]) -> str:
    marks: list[str] = []
    for i, (name, entry) in enumerate(entries):
        y = 35 + 30 * i
        accuracy = entry['accuracy']
        color = _COLORS[ARMS[name][0]] if name in ARMS else '#64748b'
        marks.extend((f'<text x="18" y="{y}">{_LABELS[name]}</text>',
                      f'<rect x="185" y="{y - 13}" width="600" height="16" fill="#eef3f9"/>',
                      f'<rect data-arm="{name}" x="185" y="{y - 13}" height="16" '
                      f'width="{600 * accuracy:.6f}" fill="{color}">'
                      f'<title>{_LABELS[name]} · {accuracy:.4%}</title></rect>',
                      f'<text x="800" y="{y}">{accuracy:.4%}</text>'))
    for tick in range(5):
        marks.append(f'<text x="{185 + 150 * tick}" y="208" '
                     f'text-anchor="middle">{tick * 25}%</text>')
    return _svg('test-accuracy', 'TEST 逐位准确率',
                '显示四次拟合与两个同钥 TRAIN 常数。', 222, marks)


def _score_rows(entries: Sequence[tuple[str, Record]]) -> list[Row]:
    return [(_LABELS[name], f"{entry['accuracy']:.4%}",
             f"{entry['correct_bits']:,}/{entry['total_bits']:,}",
             f"{entry['correct_blocks']:,}/{entry['rows']:,}", f"{entry['block_accuracy']:.4%}",
             f"{entry['bce']:.8g}", *(f"{entry['groups'][group]['accuracy']:.4%}"
                                      for group in _GROUPS)) for name, entry in entries]


def _bit_rows(entries: Sequence[tuple[str, Record]], constant: Record) -> list[Row]:
    def training(key: str, bit: int) -> tuple[str, str]:
        entry = constant[key]
        ones, rows = entry['train_ones'][bit], entry['train_rows']
        return str(int(2 * ones > rows)), f'{(ones + .5) / (rows + 1):.8f}'

    return [(str(bit), str(bit % 4),
             *(f"{entry['per_bit_correct'][bit] / entry['rows']:.4%}" for _, entry in entries),
             *(value for key in _KEYS for value in training(key, bit))) for bit in range(64)]


def _contrast_rows(paired: Record) -> list[Row]:
    rows: list[Row] = []
    for seed in (71, 73):
        contrast = paired[f's{seed}']
        stats = contrast['overall']
        lo, hi = stats['ci_lo'], stats['ci_hi']
        verdict = 'K02 较高' if lo > 0 else 'K01 较高' if hi < 0 else '区间含 0'
        rows.append((str(seed), f"{100 * stats['difference']:+.4f}",
                     f'[{100 * lo:+.4f}, {100 * hi:+.4f}]',
                     f"{contrast['bce_difference']:+.8g}", verdict))
    return rows


def _metadata_rows(record: Record, fields: Sequence[str]) -> list[Row]:
    rows: list[Row] = []
    for field in fields:
        value = record.get(field)
        if type(value) in (bool, int) or type(value) is float and isfinite(value):
            rows.append((field, str(value)))
        elif isinstance(value, str) and _RUNTIME_STRING.fullmatch(value):
            rows.append((field, value))
    return rows


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render only terminal evidence, including saved TRAIN curves on a stopped run."""
    source = _source(saved)
    summary = cast(Record, saved['summary'])
    counts = cast(Record, saved['counts'])
    status = saved['status']
    if status not in ('SUCCEEDED', 'FAILED', 'STOPPED'):
        raise ValueError('terminal key control run required')
    test = summary.get('test') if status == 'SUCCEEDED' else None
    if status == 'SUCCEEDED' and (summary.get('method') != METHOD or
                                  summary.get('phase') != 'COMPLETE' or
                                  summary.get('public_kat') != 'PASSED' or not test):
        raise ValueError('complete key control result required')
    state = ' / '.join(value for value in (status, summary.get('phase'), summary.get('reason'))
                       if isinstance(value, str) and _TOKEN.fullmatch(value))
    if summary.get('public_kat') == 'PASSED':
        state += ' / 公开 KAT PASSED'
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

    paragraph(state)
    heading('方法')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    page.append('<ol>' + ''.join(f'<li>{escape(step)}</li>' for step in _FLOW) + '</ol>')
    paragraph('目标为含末白化的三轮绝对密文（MSB0）。logit ≥ 0 判为 1。'
              '常数的硬预测取各钥 TRAIN 逐位多数（平局取 0），BCE 使用同一 TRAIN 的 '
              'Jeffreys 平滑频率 (1 的个数 + 0.5) / (TRAIN 行数 + 1)。')

    heading('TRAIN 学习曲线')
    arms = summary.get('arms', {})
    curves = _train_curves(arms)
    if curves:
        figure('train-curves', '在线 TRAIN BCE 图', _curve_svg(curves))
        table(('密钥 / 种子', '已保存 epoch', '首个 BCE', '末个 BCE', '末轮权重严格回读'), [
            (_LABELS[slot], str(curve[-1][0]), f'{curve[0][1]:.8g}', f'{curve[-1][1]:.8g}',
             '通过' if arms[slot].get('best_reloaded') is True else '—')
            for slot, curve in curves.items()
        ])
    else:
        paragraph('TRAIN 曲线未提交。')

    heading('TEST 逐位准确率和 BCE')
    if test is None:
        paragraph('TEST 未提交。')
    else:
        entries = [(slot, test['arms'][slot]) for slot in SLOTS]
        entries.extend((key, test['constant'][key]) for key in _KEYS)
        figure('test-accuracy', 'TEST 准确率图', _accuracy_svg(entries))
        table(('方法', '逐位准确率', '正确位数', '整块全对数', '整块全对率', 'BCE',
               *(f'模 4 余 {i}' for i in range(4))), _score_rows(entries))
        heading('同种子配对比较（K02 − K01）')
        paragraph('每条共同 TEST 明文贡献一个 [−1, 1] 内的逐位命中率差。针对两个固定种子，'
                  '双侧 95% 同时 Hoeffding–Bonferroni 区间的半径为 √(2 ln(80)/n)，'
                  'n 为 TEST 明文数。BCE 差为点估计。')
        table(('初始化种子', '逐位差（百分点）', '95% 同时区间（百分点）', 'BCE 差', '方向'),
              _contrast_rows(test['paired']))
        heading('MSB0 各位准确率和 TRAIN 常数')
        table(('MSB0 位', '组（模 4）', *(_LABELS[name] for name, _ in entries),
               *(f'{key} TRAIN {stat}' for key in _KEYS for stat in ('多数', '频率'))),
              _bit_rows(entries, test['constant']))

    heading('结论范围')
    paragraph('结论限于两把合成密钥、两次初始化、三轮 PRESENT-80、固定明文面板及训练预算。'
              '同钥两种子的结果分化反映本次拟合的初始化依赖。区间量化 TEST 明文层面的差异，'
              '跨密钥、跨面板及更高轮数的表现仍待独立检验。历史运行的 CUDA 确定性设置不同。')

    heading('执行计数与环境')
    table(('运行单位', '尝试', '完成'), [
        (label, _count(counts.get(f'attempted_{kind}')), _count(counts.get(f'completed_{kind}')))
        for kind, label in (('real_blocks', '标签与公开 KAT 块'),
                            ('optimizer_updates', '优化器更新'), ('forward_rows', '前向行'),
                            ('null_words', '空标签'))
    ])
    for key, label in (('wall_elapsed_seconds', '协作墙钟'), ('cpu_elapsed_seconds', 'CPU 时间')):
        seconds = counts.get(key)
        if (isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
                and isfinite(seconds)):
            paragraph(f'{label} {seconds:.2f} 秒（终态快照）')
    recipe = cast(Record, saved.get('recipe', {}))
    policy = cast(Record, saved.get('policy', {}))
    limits = _metadata_rows(recipe, ('epochs', 'batch_size', 'train_rows', 'test_rows'))
    limits.extend(_metadata_rows(policy, ('wall_seconds', 'cpu_seconds', 'rss_stop_bytes',
                                          'output_bytes')))
    if limits:
        table(('保存配方与资源限额', '值'), limits)
    evidence = _metadata_rows(summary.get('runtime', {}), (
        'python', 'torch', 'cuda', 'cudnn', 'device', 'cublas_workspace_config',
        'dtype', 'amp', 'matmul_precision', 'matmul_tf32', 'cudnn_tf32', 'cudnn_benchmark',
        'cudnn_deterministic', 'deterministic_algorithms', 'deterministic_warn_only',
        'cpu_threads', 'interop_threads',
    ))
    evidence.extend((f'device.{name}', value) for name, value in _metadata_rows(
        summary.get('device', {}), ('name', 'uuid', 'physical_gpu_index', 'entry_free_bytes'),
    ))
    evidence.extend((f'preflight.{name}', value) for name, value in _metadata_rows(
        summary.get('preflight', {}), ('status', 'wall_seconds', 'cpu_seconds', 'replays',
                                     'init_seed', 'batch_rows', 'state_equal', 'output_equal',
                                     'attempted_optimizer_updates', 'completed_optimizer_updates',
                                     'attempted_forward_rows', 'completed_forward_rows'),
    ))
    if evidence:
        table(('环境与人工回放', '实测记录'), evidence)
    paragraph('— 表示该项未记录。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    if summary.get('key_batch_id') == KEY_BATCH_ID:
        digest = summary.get('key_batch_sha256')
        batch = f'合成密钥批次 {KEY_BATCH_ID}'
        if isinstance(digest, str) and _SHA.fullmatch(digest):
            batch += f' · SHA-256 {digest}'
        paragraph(batch)
    for field in ('sha256', 'train_sha256', 'test_sha256'):
        digest = summary.get('panel', {}).get(field)
        if isinstance(digest, str) and _SHA.fullmatch(digest):
            paragraph(f'明文面板 {field} · {digest}')
    md.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
