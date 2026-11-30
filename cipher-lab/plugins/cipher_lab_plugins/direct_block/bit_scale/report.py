"""Present existing aggregates and source identity without opening labels or models."""
from __future__ import annotations

import html
import json
from typing import Any, cast

from . import config

TITLE = 'SIMON32/64 四轮单比特预测的训练样本量对照'
METHOD = ('每套面板共用合成密钥、初始化和 DEV／TEST',
          '从 1,000 万条 TRAIN 中取 65,536 条作为小组训练集',
          '两组各更新 39,063 次，按相同更新步的 DEV BCE 选模',
          '严格回读四份权重，再在同面板 TEST 上配对计分')


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    summary = cast('dict[str, Any]', saved['summary'])
    lines = [f'# {TITLE}', '', '## 方法', '', *(f'- {step}' for step in METHOD), '',
             '输入是 32 位明文，目标是绝对密文的 MSB0 第 0 位。',
             '每组 TEST 有 32,768 条明文，准确率以猜对单个位的明文数计。', '',
             '| 面板 | TRAIN 条数 | TEST 命中 | TEST 准确率 | BCE |'
             ' 多数准确率 | 频率 BCE | 选中步 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    paired = ['', '| 面板 | 大组−小组（百分点） | BCE 差 | 仅大组正确 | 仅小组正确 |',
              '| --- | ---: | ---: | ---: | ---: |']
    sizes = {'small': config.TRAIN_SMALL, 'large': config.TRAIN_LARGE}
    for panel, row in sorted(summary['test'].items()):
        for arm in config.ARMS:
            score, base = row['arms'][arm], row['constants'][arm]
            step = summary['arms'][f'{panel}-{arm}']['selected']['step']
            lines.append(f"| {panel} | {sizes[arm]:,} | {score['correct']:,}/{score['rows']:,} | "
                         f"{score['accuracy']:.4%} | {score['bce']:.8f} | "
                         f"{base['accuracy']:.4%} | {base['bce']:.8f} | {step:,} |")
        big, small = (row['arms'][arm] for arm in ('large', 'small'))
        delta = 100 * (big['accuracy'] - small['accuracy'])
        losses = big['bce'] - small['bce']
        pair = row['paired_large_minus_small']
        paired.append(f"| {panel} | {delta:+.4f} | {losses:+.8f} | "
                      f"{pair['left_only']:,} | {pair['right_only']:,} |")
    source = {'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')}}
    markdown = '\n'.join([*lines, *paired, '',
                          f"训练流程用时 {summary['elapsed_seconds']:.2f} 秒。",
                          '结果适用于两套面板、普通 MLP 和固定更新预算。', '',
                          f"保存的运行记录为 {source['run_ref']}。",
                          f"SHA-256 为 {source['run_sha256']}。", ''])
    flow = ''.join(f'<li>{html.escape(step)}</li>' for step in METHOD)
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8">'
            f'<title>{TITLE}</title><style>body{{max-width:960px;margin:32px auto;padding:0 16px;'
            'font:16px system-ui;color:#172c3a}pre{white-space:pre-wrap}'
            'li{padding:8px 12px;background:#e1eef3;margin:6px}</style>'
            f'<main><h1>{TITLE}</h1><ol>{flow}</ol><pre>{html.escape(markdown)}</pre></main></html>')
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
