"""Render the saved Kimura run and its provenance using only stdlib."""
from __future__ import annotations

import html
import json
from collections.abc import Sequence
from typing import Any, cast

from .config import METHOD, ROUNDS

TITLE = 'PRESENT-80 Kimura LSTM 复现'
FLOW = (
    '均匀无放回取样 → 互斥的 TRAIN / TEST 明文 → 固定合成密钥仅在标签侧使用',
    '64 位 MSB0 明文 → 16 步 × 每步 4 位 → 单向 LSTM 末隐藏态 → 64 个 logits',
    'TRAIN BCE，100 个完整 epoch → 写入最终权重 → 验 SHA-256 并严格回读',
    '生成当前轮的 TEST 标签 → 汇总整块、逐位与 BCE → 保存该轮结果',
)
NOTES = (
    '配方参考 Kimura 等 ePrint 2021/401 表 7、表 12 和附录 C.2。'
    '输入布局、BCE 和最终 epoch 用于补足论文未披露的细节。采用 PyTorch 初始化与 '
    'Keras 风格的优化器参数，RMSprop 的 epsilon 放置可能有差异。'
    '各轮训练独立初始化，使用共享 TRAIN 前缀、同一份 TEST 明文及同一把合成密钥。'
    '目标为含末白化的绝对密文，无 DEV，三轮结果不改变四轮的启动。',
    '整块准确率要求 64 位同时正确。论文整块门槛 1/(2^64−q) 在此面板等价于至少命中一块。'
    '零整块命中表示本次面板未命中。逐位准确率以全部 TEST 位为分母，'
    '同时 95% 区间以每条明文的平均位命中率为观测单位，对三轮做 Hoeffding–Bonferroni 校正。'
    '预测按 logits ≥ 0 取 1。常数基线按 TRAIN 逐位多数预测，平局取 0，'
    'BCE 使用 TRAIN Jeffreys 频率。',
    '结果适用于所测配置、单把合成密钥和冻结面板。此实验未复做 Optuna 搜索或百密钥实验。',
)
COLUMNS = ('轮数', '状态', '模型整块', '模型逐位', '同时 95% 区间', '模型 BCE',
           '基线整块', '基线逐位', '基线 BCE')
CSS = ('body{max-width:1100px;margin:36px auto;padding:0 20px;'
       'font:16px/1.5 system-ui;color:#13243a}h2{margin-top:1.9em} '
       '.flow{display:grid;gap:8px;padding:0;list-style:none}'
       '.flow li{padding:10px 14px;background:#e5edf7;border-left:3px solid #255aa4}'
       '.flow li+li::before{content:"↓ ";color:#255aa4}'
       '.chart{display:grid;grid-template-columns:minmax(9rem,max-content) minmax(8rem,1fr) auto;'
       'gap:6px 12px;align-items:center;max-width:44rem}meter{width:100%}'
       'table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}'
       'th,td{border-bottom:1px solid #c7d3e3;padding:.5em;text-align:left}'
       '.table{overflow-x:auto}code{overflow-wrap:anywhere}')


def _rates(score: dict[str, Any]) -> tuple[str, str]:
    return (f"{score['correct_blocks']}/{score['rows']} ({score['block_accuracy']:.4%})",
            f"{score['correct_bits']}/{score['total_bits']} ({score['accuracy']:.4%})")


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    record = cast('dict[str, Any]', saved)
    recipe, summary = record['recipe'], record['summary']
    if (recipe['method'] != METHOD or record['status'] == 'RUNNING'
            or recipe['rounds'] != list(ROUNDS)):
        raise ValueError('terminal Kimura run required')
    rounds = summary.get('rounds', {})
    phase = summary.get('phase')
    highest: int | None = None
    rows: list[tuple[str, ...]] = []
    bars: list[str] = []
    details_md: list[str] = []
    details_html: list[str] = []
    for depth in ROUNDS:
        if str(depth) not in rounds:
            rows.append((str(depth), '未测', *('—',) * 7))
            continue
        test = rounds[str(depth)]['test']
        model, base = test['model'], test['constant']
        if model['paper_hit']:
            highest = depth  # ROUNDS is ordered from lowest to highest.
        block, bit = _rates(model)
        base_block, base_bit = _rates(base)
        interval = f"[{model['ci_lo']:.4%}, {model['ci_hi']:.4%}]"
        rows.append((str(depth), '整块命中' if model['paper_hit'] else '零整块命中', block, bit,
                     interval, f"{model['bce']:.8f}", base_block, base_bit, f"{base['bce']:.8f}"))
        bars.append(f'<h3>{depth} 轮</h3><div class="chart">')
        for label, score in (('模型', model), ('基线', base)):
            for metric, name in (('block_accuracy', '整块'), ('accuracy', '逐位')):
                value = score[metric]
                bars.append(f'<span>{label}{name}</span><meter min="0" max="1" '
                            f'value="{value:.12g}" aria-label="{depth} 轮{label}{name}"></meter>'
                            f'<span>{value:.4%}</span>')
        bars.append('</div>')
        details_md.extend(('', f'### 第 {depth} 轮', '', '| 位 | 模型命中 | 基线命中 |',
                           '| ---: | ---: | ---: |'))
        bit_rows = [(f'{i:02d}', f"{m}/{model['rows']}", f"{b}/{base['rows']}")
                    for i, (m, b) in enumerate(zip(model['per_bit_correct'],
                                                   base['per_bit_correct'], strict=True))]
        details_md.extend(_md_row(row) for row in bit_rows)
        details_html.append(f'<details><summary>第 {depth} 轮</summary>'
                            + _table(('位', '模型命中', '基线命中'), bit_rows) + '</details>')

    if highest is not None:
        result = f'已观测到的最高整块命中轮数为 {highest}。'
    elif bars:
        result = '已保存的测试结果中无整块命中。'
    else:
        result = '暂无已保存的测试结果。'
    if phase == 'CONTROL_STOP':
        result += '一轮正控零整块命中，后续未测。'
    elif any(str(depth) not in rounds for depth in ROUNDS):
        result += '固定矩阵尚未保存全部 TEST 结果。'

    counts = record['counts']
    status = f"保存状态 {record['status']} / {phase or summary.get('reason', '—')}。"
    if counts:
        status += (f" 已完成标签与门禁块 {counts['completed_real_blocks']:,}，"
                   f"更新 {counts['completed_optimizer_updates']:,}，"
                   f"前向 {counts['completed_forward_rows']:,} 行。"
                   f" 协作计时 {counts['wall_elapsed_seconds']:.2f} 秒。")
    source = {key: record[key] for key in ('run_id', 'run_ref', 'run_sha256')}
    reference = f"结果来自 {source['run_ref']}，SHA-256 为 {source['run_sha256']}。"
    markdown = '\n'.join([
        f'# {TITLE}', '', result, '', '## 方法', '', *(f'- {step}' for step in FLOW), '',
        *NOTES, '', '## 逐轮结果', '', _md_row(COLUMNS), _md_row(('---',) * len(COLUMNS)),
        *map(_md_row, rows), '', status, '', reference, '', '## 各输出位命中数（MSB0）',
        *details_md, '',
    ])
    flow = ''.join(f'<li>{html.escape(step)}</li>' for step in FLOW)
    notes = ''.join(f'<p>{html.escape(note)}</p>' for note in NOTES)
    chart = ''.join(bars) or '<p>暂无已保存的测试结果。</p>'
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{TITLE}</title><style>{CSS}</style>'
            f'<main><h1>{TITLE}</h1><p>{html.escape(result)}</p>'
            f'<h2>方法</h2><ol class="flow">{flow}</ol>{notes}'
            f'<h2>整块与逐位准确率</h2>{chart}{_table(COLUMNS, rows)}'
            f'<h2>各输出位命中数（MSB0）</h2>{"".join(details_html)}'
            f'<p>{html.escape(status)}</p><p>{html.escape(reference)}</p></main></html>')
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps({'schema': 1, **source}, sort_keys=True).encode()}


def _md_row(cells: tuple[str, ...]) -> str:
    return '| ' + ' | '.join(cells) + ' |'


def _table(columns: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    def line(cells: tuple[str, ...], tag: str) -> str:
        return '<tr>' + ''.join(f'<{tag}>{html.escape(cell)}</{tag}>' for cell in cells) + '</tr>'

    return ('<div class="table"><table><thead>' + line(columns, 'th') + '</thead><tbody>'
            + ''.join(line(row, 'td') for row in rows) + '</tbody></table></div>')
