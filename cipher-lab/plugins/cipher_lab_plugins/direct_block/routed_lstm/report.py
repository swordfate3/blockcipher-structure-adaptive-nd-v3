"""Render the routed LSTM report and SVGs from a saved run snapshot."""
from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape
from math import ceil
from typing import Any, cast

_TITLE = '公开接线 LSTM 同面板对照'
_CIPHERS = {'present': 'PRESENT-80 三轮', 'simon': 'SIMON32/64 四轮'}
_ARMS = {'baseline': '普通 LSTM', 'routed': '正确接线',
         'scrambled': '打乱接线', 'constant': 'TRAIN 常数'}
_GROUPS = {
    'present': {'group0': '模 4 余 0', 'other48': '其余 48 位',
                'mod1': '模 4 余 1', 'mod2': '模 4 余 2', 'mod3': '模 4 余 3'},
    'simon': {'high': '高 16 位', 'low': '低 16 位'},
}
_CONTRASTS = (
    ('routed-baseline', '正确接线 − 普通 LSTM', '#1d4ed8'),
    ('routed-scrambled', '正确接线 − 打乱接线', '#a6440c'),
)
_FLOW = (
    ('划分样本', '每种密码共用一把合成密钥，TRAIN 与 TEST 明文无放回且互斥。'),
    ('拟合三臂', '仅输入明文。普通 LSTM 为对照，两个结构臂只替换层间公开接线索引。'),
    ('严格回读与评分', '严格回读该密码三个最终权重，再对同一 TEST 面板评分。'),
    ('配对分析', '按明文比较正确接线与普通 LSTM，以及正确接线与打乱接线。'),
)
_NOTE = (
    '第一项比较估计整套结构模型与普通 LSTM 的差异。第二项保持结构、参数量和初始化一致，'
    '估计替换公开接线的效应。PRESENT 按公开 P 层接线，输出含末白化，分组按 MSB0 位编号模 4。'
    'SIMON 按公开旋转和跨字复制接线，按高低半字分组。零 logit 预测 1。'
    '常数预测取 TRAIN 逐位多数，平局取 0，'
    'BCE 使用 TRAIN Jeffreys 频率。逐位准确率配对区间按明文聚类，'
    '覆盖两种密码共 12 项双侧同时 95% Hoeffding–Bonferroni 区间。'
    'BCE 差为测试集点估计，负值表示正确接线的 BCE 更低。'
)
_SCOPE = '结论仅限各自的固定合成密钥、本次初始化与训练配方，以及指定的减轮设置。'
_CSS = (
    'body{font:16px/1.6 system-ui,sans-serif;color:#14253a;background:#f1f5f9;margin:0}'
    'main{max-width:1040px;margin:auto;padding:24px}section{background:white;padding:20px;'
    'border:1px solid #dbe4ee;border-radius:10px;margin:20px 0}'
    '.scroll{overflow-x:auto}svg{display:block;width:100%;min-width:600px;height:auto}'
    'table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}'
    'th,td{border-bottom:1px solid #dbe4ee;padding:7px 10px;text-align:right;white-space:nowrap}'
    'th:first-child,td:first-child{text-align:left}th{background:#eef3f9}'
    'code{overflow-wrap:anywhere}h2,h3{line-height:1.25}'
)

Cell = dict[str, Any]
Row = tuple[str, ...]


def _markdown_text(value: str) -> str:
    return escape(value, quote=False).replace('\\', '\\\\').replace('|', r'\|')


def _table(columns: Row, rows: Sequence[Row]) -> tuple[list[str], str]:
    def md_row(row: Row) -> str:
        return '| ' + ' | '.join(map(_markdown_text, row)) + ' |'

    md = [md_row(columns), md_row(('---',) * len(columns)), *map(md_row, rows)]
    header = ''.join(f'<th scope="col">{escape(value)}</th>' for value in columns)
    body = ''.join('<tr>' + ''.join(f'<td>{escape(value)}</td>' for value in row) + '</tr>'
                   for row in rows)
    return md, (f'<div class="scroll"><table><thead><tr>{header}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>')


def _measures(cipher: str) -> tuple[str, ...]:
    return ('overall', *tuple(_GROUPS[cipher])[:2])


def _group_label(cipher: str, key: str) -> str:
    return '整体' if key == 'overall' else _GROUPS[cipher][key]


def _arm_table(cipher: str, test: Cell) -> tuple[list[str], str]:
    rows = []
    for arm, name in _ARMS.items():
        entry = test[arm]
        blocks, n = entry['correct_blocks'], entry['rows']
        rows.append((name, f"{entry['accuracy']:.4%}",
                     f"{entry['block_accuracy']:.4%} ({blocks:,}/{n:,})", f"{entry['bce']:.8g}",
                     *(f"{entry['groups'][key]['accuracy']:.4%}" for key in _GROUPS[cipher])))
    return _table(('方法', '整体逐位准确率', '整块全对', 'BCE', *_GROUPS[cipher].values()), rows)


def _paired_table(cipher: str, test: Cell) -> tuple[list[str], str]:
    rows = []
    for key, label, _ in _CONTRASTS:
        contrast = test['paired'][key]
        for group in _measures(cipher):
            stats = contrast[group]
            lo, hi = stats['ci_lo'], stats['ci_hi']
            rows.append((label, _group_label(cipher, group),
                         f"{100 * stats['difference']:+.4f}",
                         f'[{100 * lo:+.4f}, {100 * hi:+.4f}]',
                         f"{contrast['bce_difference']:+.8g}" if group == 'overall' else '—'))
    return _table(('配对比较', '逐位指标', '差值（百分点）', '同时 95% 区间（百分点）',
                   '整体 BCE 差'), rows)


def _text(x: int, y: int, label: str, *, size: int = 14, attrs: str = '') -> str:
    return (f'<text x="{x}" y="{y}" font-size="{size}" {attrs}>'
            f'{escape(label)}</text>')


def _svg(title: str, height: int, reference: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 {height}" role="img" '
        f'aria-label="{escape(title)}" font-family="system-ui,sans-serif" fill="#14253a">'
        f'<title>{escape(title)}</title><desc>{escape(reference)}</desc>'
        '<rect width="100%" height="100%" fill="white"/>'
        f'{"".join(body)}</svg>'
    )


def _method_svg(reference: str) -> str:
    body = []
    for i, (title, detail) in enumerate(_FLOW):
        y = 8 + i * 83
        if i:
            body.append(f'<path d="M410 {y - 20}v16m-4 -4 4 4 4 -4" fill="none" '
                        'stroke="#64748b" stroke-width="2"/>')
        body.extend((f'<rect x="20" y="{y}" width="780" height="62" rx="8" '
                     'fill="#eff6ff" stroke="#a7bfd8"/>',
                     _text(38, y + 24, title, size=16, attrs='font-weight="bold"'),
                     _text(38, y + 45, detail)))
    return _svg('实验流程', 329, reference, body)


def _results_svg(tests: dict[str, Cell], reference: str) -> str:
    body: list[str] = []
    y = 30
    # A common symmetric percentage-point axis across both ciphers, rounded up to 1 pp.
    limit = max((ceil(100 * abs(test['paired'][contrast][key][end]))
                 for cipher, test in tests.items() for contrast, _, _ in _CONTRASTS
                 for key in _measures(cipher) for end in ('ci_lo', 'ci_hi')), default=1)
    limit = max(limit, 1)

    def x(fraction: float) -> float:
        return 530 + 240 * (100 * fraction / limit)

    for cipher, title in _CIPHERS.items():
        if cipher not in tests:
            body.append(_text(20, y, f'{title} · TEST 未测', size=17))
            y += 42
            continue
        paired = tests[cipher]['paired']
        body.append(_text(20, y, f"{title} · 配对 TEST {paired['rows']:,} 条", size=17,
                          attrs='font-weight="bold"'))
        top = y + 12
        end_y = top + 192
        body.append(f'<path d="M530 {top}V{end_y}" stroke="#64748b" stroke-dasharray="4 4"/>')
        y = top + 16
        for contrast, label, color in _CONTRASTS:
            body.append(_text(20, y, label, attrs=f'fill="{color}" font-weight="bold"'))
            for key in _measures(cipher):
                y += 23
                stats = paired[contrast][key]
                lo, hi = x(stats['ci_lo']), x(stats['ci_hi'])
                center = x(stats['difference'])
                body.extend((_text(40, y + 5, _group_label(cipher, key)),
                             f'<path d="M{lo:.3f} {y}H{hi:.3f}M{lo:.3f} {y - 4}v8'
                             f'M{hi:.3f} {y - 4}v8" stroke="{color}" stroke-width="2"/>',
                             f'<circle cx="{center:.3f}" cy="{y}" r="4" fill="{color}"/>'))
            y += 21
        body.append(f'<path d="M290 {end_y}H770" stroke="#64748b"/>')
        for tick, text in ((290, f'−{limit}'), (530, '0'), (770, f'+{limit}')):
            body.append(_text(tick, end_y + 17, text, attrs='text-anchor="middle"'))
        body.append(_text(530, end_y + 37, '准确率差（百分点） · 同时 95% 区间',
                          attrs='text-anchor="middle"'))
        y = end_y + 66
    return _svg('同明文配对准确率差', y - 10, reference, body)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render available cells, including committed TEST results in compact failures."""
    summary = cast(Cell, saved['summary'])
    cells = summary.get('cells', {})
    tests = {cipher: cells[cipher]['test'] for cipher in _CIPHERS
             if cipher in cells and cells[cipher].get('test')}
    source = {'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')}}
    reference = f"{source['run_ref']} · SHA-256 {source['run_sha256']}"
    state = ' / '.join(str(value) for value in (saved['status'], summary.get('reason'))
                       if value is not None)
    method_svg = _method_svg(reference)
    results_svg = _results_svg(tests, reference)
    md = [f'# {_TITLE}', '', _markdown_text(state), '', '## 方法', '',
          *[f'- **{title}**　{detail}' for title, detail in _FLOW], '',
          '![实验流程](method.svg)', '', _NOTE, '', _SCOPE, '', '## TEST 结果', '',
          '![同明文配对准确率差](results.svg)']
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style><main><h1>{_TITLE}</h1>',
            f'<p>{escape(state)}</p><section><h2>方法</h2>',
            f'<div class="scroll">{method_svg}</div><p>{_NOTE}</p><p>{_SCOPE}</p></section>',
            f'<section><h2>TEST 结果</h2><div class="scroll">{results_svg}</div>']
    for cipher, title in _CIPHERS.items():
        if cipher not in tests:
            md.extend(('', f'### {title} · TEST 未测'))
            page.append(f'<h3>{title} · TEST 未测</h3>')
            continue
        test = tests[cipher]
        md.extend(('', f'### {title}', ''))
        page.append(f'<h3>{title}</h3>')
        for markdown_table, html_table in (_arm_table(cipher, test), _paired_table(cipher, test)):
            md.extend((*markdown_table, ''))
            page.append(html_table)
    md.extend(('', '## 保存来源', '', _markdown_text(reference), ''))
    page.append(f'</section><p>保存来源 <code>{escape(reference)}</code></p></main></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode(),
            'method.svg': method_svg.encode(), 'results.svg': results_svg.encode()}
