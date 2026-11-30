"""Render round scores already saved by the experiment owner."""
from __future__ import annotations

import json
from html import escape
from typing import Any, cast

TITLE = 'SIMON32/64 五、六轮单比特预测'
METHOD = (
    '两轮共用一把固定合成密钥和一套互斥的 TRAIN、DEV、TEST 明文。',
    '每轮从同一初值训练{model}，使用 1,000 万条 TRAIN，各更新 39,063 步。',
    '七次 DEV 中取 BCE 最低的权重，平局取最早步。',
    '两份权重严格回读后再构造 TEST 标签，比较准确率和 BCE。',
)
HEADERS = ('轮数', 'TEST 命中', 'TEST 准确率', 'TEST BCE', '多数准确率',
           '频率 BCE', 'TRAIN 标签 1 频率（平滑）', '选中步')


def report_files(saved: dict[str, object], *, model_name: str = '普通 MLP') -> dict[str, bytes]:
    method = tuple(line.format(model=model_name) for line in METHOD)
    summary = cast('dict[str, Any]', saved['summary'])
    rows: list[tuple[str, ...]] = []
    for slot, scores in sorted(summary['test'].items()):
        model, base = scores['model'], scores['constant']
        step = summary['arms'][slot]['selected']['step']
        rows.append((slot, f"{model['correct']:,}/{model['rows']:,}", f"{model['accuracy']:.4%}",
                     f"{model['bce']:.8f}", f"{base['accuracy']:.4%}", f"{base['bce']:.8f}",
                     f"{base['probability']:.8f}", f'{step:,}'))
    source = {'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')}}
    scope = '预测目标为绝对密文的 MSB0 第 0 位。结果覆盖本次单面板和固定更新预算。'
    timing = (f"训练流程用时 {summary['elapsed_seconds']:.2f} 秒。"
              if 'elapsed_seconds' in summary else '')
    newline = chr(10)
    markdown = newline.join([
        f'# {TITLE}', '', *(f'- {x}' for x in method), '',
        '| ' + ' | '.join(HEADERS) + ' |', '| ' + ' | '.join('---' for _ in HEADERS) + ' |',
        *('| ' + ' | '.join(row) + ' |' for row in rows), '', scope, timing, '',
        f"运行记录 {source['run_ref']}。", f"SHA-256 {source['run_sha256']}。", '',
    ])

    def row_html(row: tuple[str, ...], tag: str) -> str:
        return '<tr>' + ''.join(f'<{tag}>{escape(cell)}</{tag}>' for cell in row) + '</tr>'

    flow = ''.join(f'<li>{escape(item)}</li>' for item in method)
    table = (f'<table><thead>{row_html(HEADERS, "th")}</thead><tbody>'
             + ''.join(row_html(row, 'td') for row in rows) + '</tbody></table>')
    page = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{TITLE}</title><style>body{{max-width:1040px;margin:2rem auto;padding:0 1rem;'
            'font:16px/1.55 system-ui;color:#183044}th,td{padding:.5rem;text-align:right;'
            'border-bottom:1px solid #d0dce3}th,li{background:#e7f0f4}'
            'table{border-collapse:collapse;white-space:nowrap}li{padding:.5rem;margin:.25rem}'
            'div{overflow:auto}</style>'
            f'<main><h1>{TITLE}</h1><ol>{flow}</ol><div>{table}</div>'
            f'<p>{scope} {timing}</p><a href="source.json">结果来源</a></main></html>')
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
