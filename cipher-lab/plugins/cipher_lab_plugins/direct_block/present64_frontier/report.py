"""Render the saved PRESENT panel aggregates and their provenance."""
from __future__ import annotations

import html
import json
from typing import Any, cast

from .config import LSTM_METHOD

TITLE = 'PRESENT-80 完整 64 位密文预测'
METHOD = ('明文 → 公开小块与字取数表等权融合 → Shared-M 残差主干 → 64 位绝对密文预测',
          '两套固定合成密钥面板 → 每轮训练 → DEV BCE 选模',
          '两份权重均严格回读 → 创建该轮 TEST 标签 → 汇总 64 位命中数',
          '第 1 轮正控 → 通过后测至第 7 轮 → 记录首次达标轮')


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    record = cast('dict[str, Any]', saved)
    summary = record['summary']
    title, steps = TITLE, METHOD
    if summary.get('method') == LSTM_METHOD:
        title += '（LSTM 对照）'
        steps = ('MSB0 明文逐位输入 → 双层单向 LSTM → 末隐藏态线性预测 64 位绝对密文', *METHOD[1:])
    rounds = summary['rounds']
    first = summary['first_near_random_round']
    reason = summary['stop_reason']
    if reason == 'POSITIVE_CONTROL_FAILED':
        result = '一轮正控未达门槛，后续轮数未启动。近随机轮数未确定。'
    elif first is None:
        result = '受测轮数内未达到近随机判据。'
    else:
        near = '、'.join(str(r) for r in sorted(rounds, key=int) if rounds[r]['near_random'])
        result = f'首次达到近随机判据的是第 {first} 轮。达标轮数为 {near}。'
    body = [f'# {title}', '', result, '', '## 方法', '',
            *(f'- {step}' for step in steps), '',
            '每套面板使用一把固定合成密钥和 65,536 条测试明文。'
            '标签为含末轮白化的缩减轮密文。逐比特准确率为命中位数除以全部测试位数。'
            '两套面板的同时 95% 区间均落入 49%–51% 时记为达标。'
            '区间按每条明文的 64 位平均命中率计算。结论限于所测模型、两把合成密钥和预算。',
            '', '## 逐轮结果', '',
            '| 轮数 | 面板 | 准确率 | 同时 95% 区间 | 多数基线 | BCE |',
            '| ---: | --- | ---: | --- | ---: | ---: |']
    bars = []
    bits = []
    for depth in sorted(rounds, key=int):
        for label, panel in sorted(rounds[depth]['test'].items()):
            stats, baseline = panel['model'], panel['constant']
            acc = stats['accuracy']
            body.append(f"| {depth} | {label} | {acc:.4%} | "
                        f"[{stats['ci_lo']:.4%}, {stats['ci_hi']:.4%}] | "
                        f"{baseline['accuracy']:.4%} | {stats['bce']:.8f} |")
            bars.append(f'<div>{int(depth)} 轮 {html.escape(label)} '
                        f'<meter min="0" max="1" value="{acc:.9f}"></meter> {acc:.4%}</div>')
            bits.extend(['', f'### 第 {depth} 轮 {label}', ''])
            n = stats['rows']
            bits.extend(f'- {idx:02d} · {hits}/{n}（{hits / n:.4%}）'
                        for idx, hits in enumerate(stats['per_bit_correct']))
    completed = summary.get('matrix_completed')
    body.extend(['', f"程序计时 {summary['elapsed_seconds']:.2f} 秒。",
                 f"固定矩阵{'完整完成' if completed else '未完成'}。", '',
                 f"结果来源为运行 {record['run_id']} 保存的 {record['run_ref']}。", '',
                 f"来源 SHA-256 为 \x60{record['run_sha256']}\x60。", '',
                 '## 逐位命中（MSB0，描述统计）', *bits, ''])
    flow = ''.join(f'<li>{html.escape(step)}</li>' for step in steps)
    markdown = '\n'.join(body)
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8">'
            f'<title>{title}</title><style>body{{max-width:1000px;margin:36px auto;padding:0 20px;'
            'font:16px system-ui;color:#13243a}pre{white-space:pre-wrap}meter{width:320px}'
            '.flow{display:grid;gap:8px;padding:0;list-style:none}'
            '.flow li{padding:10px 14px;background:#e5edf7;border-left:3px solid #255aa4}'
            '.flow li+li::before{content:"↓ ";color:#255aa4}</style>'
            f'<main><h1>{title}</h1><p>{html.escape(result)}</p>'
            f'<ol class="flow">{flow}</ol><h2>逐轮逐比特准确率</h2>'
            + ''.join(bars) + f'<pre>{html.escape(markdown)}</pre></main></html>')
    source = {key: record[key] for key in ('run_id', 'run_ref', 'run_sha256')}
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps({'schema': 1, **source}, sort_keys=True).encode()}
