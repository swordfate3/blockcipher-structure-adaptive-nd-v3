"""Render the cross-key report from a saved RunStore snapshot, without I/O."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import ceil
from typing import Any, cast

_TITLE = 'PRESENT-80 三轮跨密钥评估'
_FLOW = (
    ('公开门禁与冻结预测器', '通过公开 KAT 后，严格回读一个按同一密钥标签训练的 routed LSTM。'),
    ('共享明文面板', '无放回抽取 65,536 条新明文，每条仅输入模型一次，复用 FP32 logits。'),
    ('逐钥生成参照', '64 把新抽合成密钥在批内互异，均未为该 checkpoint 提供训练标签。'),
    ('比较绝对密文', '三轮 PRESENT-80 含末白化，按 MSB0 计位，logit ≥ 0 判为 1。'),
)
_SCOPE = ('评估范围限于这一冻结模型、合成 PRESENT-80 三轮绝对密文与共享明文面板。'
          '模型参数保持冻结，密钥仅用于标签侧。')
_CI_NOTE = '区间以 64 把密钥为统计单位，条件于共同的明文面板及固定模型。'
_REFERENCE = '无信息参照为 50% 逐位 ACC，等概率预测的 BCE 为 ln(2) ≈ 0.69314718。'
_HISTORY = ('上一运行 innovation2-routed-lstm-20261201 的同密钥测试逐位准确率为 '
            '99.9979%。此数值仅作历史背景。')
_KEY_IDS = tuple(f'K{i:02d}' for i in range(1, 65))
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_METRICS = (('accuracy', '逐位准确率 (ACC)'), ('block_accuracy', '整块全对率'), ('bce', 'BCE'))
_COUNTERS = (('forward_rows', '前向行'), ('real_blocks', '计量块（含公开 KAT）'),
             ('optimizer_updates', '优化器更新'))
_STATUSES = ('SUCCEEDED', 'FAILED', 'STOPPED', 'RUNNING')
_PHASES = ('ADMISSION', 'DEVICE', 'RUNTIME', 'KAT', 'CHECKPOINT', 'PLAINTEXT', 'FORWARD',
           'KEY_BATCH', 'LABELS', 'SCORE', 'AGGREGATE', 'FINALIZE', 'COMPLETE')
_REASONS = (
    'INTERRUPTED', 'DEADLINE', 'WALL_LIMIT', 'CPU_LIMIT', 'RSS_LIMIT', 'RSS_UNAVAILABLE',
    'RSS_UNSUPPORTED', 'CLOCK_UNAVAILABLE', 'REAL_BLOCKS_LIMIT', 'FORWARD_ROWS_LIMIT',
    'OPTIMIZER_UPDATES_LIMIT', 'DOMAIN_REUSED', 'RANDOM_UNAVAILABLE', 'OUTPUT_LIMIT',
    'OCCUPIED', 'FINALIZED', 'WRITE_FAILED', 'READ_FAILED', 'OWNERSHIP_LOST',
    'SOURCE_CHANGED', 'SOURCE_UNAVAILABLE', 'HASH_MISMATCH', 'RUN_FAILED', 'ARTIFACT_FAILED',
    *(f'{phase}_FAILED' for phase in _PHASES if phase != 'COMPLETE'),
)
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
_SHA256 = re.compile(r'[0-9a-f]{64}')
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
Record = dict[str, Any]


def _public_string(value: object, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError('invalid public report provenance')
    return value


def _source(saved: dict[str, object]) -> dict[str, object]:
    run_id = _public_string(saved['run_id'], _TOKEN)
    run_ref = f'data/{run_id}/run.json'
    if saved['run_ref'] != run_ref:
        raise ValueError('invalid public report provenance')
    return {'schema': 1, 'run_id': run_id, 'run_ref': run_ref,
            'run_sha256': _public_string(saved['run_sha256'], _SHA256)}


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
    boxes = []
    for i, (title, detail) in enumerate(_FLOW):
        y = i * 78 + 2
        if i:
            boxes.append(f'<path d="M450 {y - 17}v14m-4 -4 4 4 4 -4" '
                         'fill="none" stroke="#64748b" stroke-width="1.5"/>')
        boxes.extend((f'<rect x="2" y="{y}" width="896" height="60" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="22" y="{y + 24}" font-weight="bold">{escape(title)}</text>',
                      f'<text x="22" y="{y + 46}">{escape(detail)}</text>'))
    return _svg('method-flow', '评估流程', ' '.join(detail for _, detail in _FLOW), 300, boxes)


def _accuracy_svg(keys: Sequence[Record]) -> str:
    scores: list[float] = [key['accuracy'] for key in keys]
    # Symmetric about the 50% reference, with a minimum span of one percentage point.
    radius = max(1, ceil(max(abs(score - .5) for score in scores) * 200)) / 200
    left, right, top, bottom = 76, 808, 18, 224

    def x(i: int) -> float:
        return left + 8 + (right - left - 16) * i / (len(scores) - 1)

    def y(score: float) -> float:
        return (top + bottom) / 2 - (score - .5) * (bottom - top) / (2 * radius)

    marks: list[str] = []
    for step in (-1, -.5, .5, 1):
        tick = .5 + radius * step
        height = y(tick)
        marks.extend((f'<line x1="{left}" x2="{right}" y1="{height:.3f}" y2="{height:.3f}" '
                      'stroke="#dbe4ee"/>',
                      f'<text x="{left - 8}" y="{height + 5:.3f}" text-anchor="end">'
                      f'{tick:.2%}</text>'))
    mid = y(.5)
    marks.extend((f'<line id="chance-line" x1="{left}" x2="{right}" '
                  f'y1="{mid:.3f}" y2="{mid:.3f}" stroke="#9a3412" stroke-dasharray="6 4"/>',
                  f'<text x="{right + 6}" y="{mid + 5:.3f}" fill="#9a3412">50% 参照</text>',
                  f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#64748b"/>'))
    for i, (key_id, score) in enumerate(zip(_KEY_IDS, scores, strict=True)):
        center = x(i)
        marks.append(f'<circle cx="{center:.3f}" cy="{y(score):.3f}" r="3.6" fill="#175e93">'
                     f'<title>{key_id} · {score:.4%}</title></circle>')
        if i == 0 or (i + 1) % 8 == 0:
            marks.append(f'<text x="{center:.3f}" y="245" text-anchor="middle">{key_id}</text>')
    marks.append('<text x="442" y="272" text-anchor="middle">密钥编号（批次顺序）</text>')
    return _svg('accuracy-plot', '逐钥逐位准确率 (ACC)',
                '64 个点按密钥序号排列，虚线为 50% 无信息参照。', 284, marks)


def _count(value: object) -> str:
    return f'{value:,}' if type(value) is int and value >= 0 else '—'


def _score_rows(keys: Sequence[Record]) -> list[Row]:
    return [(key['key_id'], f"{key['accuracy']:.4%}",
             f"{key['correct_bits']:,}/{key['total_bits']:,}",
             f"{key['correct_blocks']:,}/{key['rows']:,}", f"{key['block_accuracy']:.4%}",
             f"{key['bce']:.8f}", *(f"{key['groups'][group]['accuracy']:.4%}" for group in _GROUPS))
            for key in keys]


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Return the three RunStore report files using only the committed snapshot."""
    source = _source(saved)
    summary = cast(Record, saved['summary'])
    counts = cast(Record, saved['counts'])
    status, phase = saved['status'], summary.get('phase')
    reason, kat = summary.get('reason'), summary.get('public_kat')
    state = [status if isinstance(status, str) and status in _STATUSES else 'UNKNOWN']
    if isinstance(phase, str) and phase in _PHASES:
        state.append(phase)
    if isinstance(reason, str) and reason in _REASONS:
        state.append(reason)
    if isinstance(kat, str) and kat in ('PASSED', 'FAILED', 'NOT_RUN'):
        state.append(f'公开 KAT {kat}')
    state_line = ' / '.join(state)
    markdown = [f'# {_TITLE}', '', state_line]
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main>',
            f'<h1>{_TITLE}</h1><p>{escape(state_line)}</p>']

    def section(title: str) -> None:
        markdown.extend(('', f'## {title}', ''))
        page.append(f'<section><h2>{escape(title)}</h2>')

    def paragraph(text: str) -> None:
        markdown.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        md, html = _table(columns, rows)
        markdown.extend((*md, ''))
        page.append(html)

    section('方法')
    markdown.extend([*(f'{i}. **{title}**　{detail}'
                       for i, (title, detail) in enumerate(_FLOW, 1)), '',
                     '[评估流程图](index.html#method-flow)', ''])
    page.append(f'<figure class="scroll">{_method_svg()}</figure>')
    paragraph(_SCOPE)
    page.append('</section>')

    if status == 'SUCCEEDED':
        keys = summary.get('keys')
        if (phase != 'COMPLETE' or kat != 'PASSED' or not isinstance(keys, list)
                or len(keys) != len(_KEY_IDS) or any(
                    not isinstance(key, dict) or key.get('key_id') != key_id
                    for key, key_id in zip(keys, _KEY_IDS, strict=True))):
            raise ValueError('complete cross-key result required')
        aggregate = summary['aggregate']
        accuracy = aggregate['accuracy']
        whole_hits = sum(key['correct_blocks'] for key in keys)
        total_blocks = sum(key['rows'] for key in keys)
        section('跨密钥结果')
        paragraph(f'共享面板 {keys[0]["rows"]:,} 条明文，评估 {len(keys)} 把密钥，'
                  f'整块全对合计 {whole_hits:,}/{total_blocks:,}。')
        paragraph(f'整体 ACC 近似双侧 95% t 区间 [{accuracy["ci_lo"]:.4%}, '
                  f'{accuracy["ci_hi"]:.4%}]。{_CI_NOTE}')
        paragraph(_REFERENCE)
        table(('指标', '密钥均值', '最小值', '最大值'), [
            (label, *(format(aggregate[key][field], '.8f' if key == 'bce' else '.4%')
                      for field in ('mean', 'min', 'max'))) for key, label in _METRICS
        ])
        markdown.extend(('[逐钥 ACC 图及 50% 参照线](index.html#accuracy-plot)', ''))
        page.append(f'<figure class="scroll">{_accuracy_svg(keys)}'
                    '<figcaption>每个点为一个密钥保存的逐位准确率 (ACC)。</figcaption></figure>')
        paragraph('分组准确率按 MSB0 位编号模 4，依次为余 0、余 1、余 2、余 3。')
        table(('密钥编号', '逐位准确率', '正确位数', '整块全对数', '整块全对率', 'BCE',
               '余 0', '余 1', '余 2', '余 3'), _score_rows(keys))
        page.append('</section>')
        section('历史同密钥结果')
        paragraph(_HISTORY)
        page.append('</section>')
    else:
        section('执行状态')
        paragraph('未发布评分。以下仅列保存的执行证据。')
        page.append('</section>')

    section('保存的执行计数')
    table(('单位', '尝试', '完成'), [
        (label, _count(counts.get(f'attempted_{kind}')), _count(counts.get(f'completed_{kind}')))
        for kind, label in _COUNTERS
    ])
    paragraph('— 表示未记录。')
    page.append('</section>')

    section('保存来源')
    paragraph(f'运行 {source["run_id"]} · RunStore 记录 SHA-256 {source["run_sha256"]}')
    if status == 'SUCCEEDED':
        batch = _public_string(summary.get('key_batch_id'), _TOKEN)
        plaintext = _public_string(summary.get('plaintext_sha256'), _SHA256)
        checkpoint = _public_string(summary.get('checkpoint_sha256'), _SHA256)
        paragraph(f'合成密钥批次 {batch}')
        paragraph(f'明文面板 SHA-256 {plaintext}')
        paragraph(f'冻结 checkpoint SHA-256 {checkpoint}')
    markdown.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></section></main></body></html>')
    return {'report.md': '\n'.join(markdown).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
