"""Render the committed R3/R4 cells and execution evidence from RunStore."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from typing import Any, cast

from ..routed_lstm.cross_key_report import _CSS, _count, _source, _svg, _table
from .config import KEY_BATCH_ID, KEY_ID, SLOTS

_TITLE = 'PRESENT-80 同钥三轮至四轮迁移'
_FLOW = (
    f'同一把合成钥 {KEY_ID} 生成三轮和四轮绝对密文标签（含末白化，MSB0）。'
    '两轮共用明文划分，TRAIN 和 TEST 互斥。',
    '从头拟合正确接线的 R3 LSTM，严格回读末轮权重并进行一次 TEST 前向。'
    'R4 直接预测复用该 logits，额外前向为 0。',
    'R4 微调臂载入完整 R3 权重并重建 RMSprop。随机初始化臂使用同一 R4 TRAIN 和批序。'
    '两臂严格回读后才生成 R4 TEST 标签。',
)
_SCOPE = f'结论限于一把合成钥 {KEY_ID}、一次初始化、本次面板及训练预算。'
_GROUPS = ('group0', 'mod1', 'mod2', 'mod3')
_ARMS = {'pretrain': ('R3 预训练', '#2a62a4'), 'direct': ('R4 直接预测', '#2a62a4'),
         'warm': ('R4 微调', '#18745b'), 'cold': ('R4 随机初始化', '#aa4e18'),
         'constant': ('TRAIN 常数', '#5b6472')}
_SCORES = {'r3': ('pretrain', 'constant'), 'r4': ('direct', 'warm', 'cold', 'constant')}
_FIT_LABELS = ('R3 额外预训练', 'R4 微调', 'R4 随机初始化')
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_SHA256 = re.compile(r'[0-9a-f]{64}')

Record = dict[str, Any]
Row = tuple[str, ...]


def _groups_svg(round_name: str, test: Record) -> str:
    y = 25
    marks: list[str] = []
    for offset, group in enumerate(_GROUPS):
        marks.append(f'<text x="20" y="{y}" font-weight="bold">模 4 余 {offset}</text>')
        y += 24
        for arm in _SCORES[round_name]:
            label, color = _ARMS[arm]
            value = test[arm]['groups'][group]['accuracy']
            percent = f'{value:.4%}'
            marks.extend((f'<text x="20" y="{y}">{label}</text>',
                          f'<rect x="180" y="{y - 13}" width="500" height="15" fill="#eef3f9"/>',
                          f'<rect x="180" y="{y - 13}" width="{500 * value:.6f}" height="15" '
                          f'fill="{color}" data-arm="{arm}" data-group="{group}">'
                          f'<title>模 4 余 {offset} · {label} · {percent}</title></rect>',
                          f'<text x="700" y="{y}">{percent}</text>'))
            y += 21
        y += 12
    return _svg(f'{round_name}-groups', f'{round_name.upper()} TEST 分组逐位准确率',
                '以保存的准确率按 0% 至 100% 绘制，分组为 MSB0 位编号模 4。', y, marks)


def _score_rows(round_name: str, test: Record) -> list[Row]:
    rows = []
    for arm in _SCORES[round_name]:
        entry = test[arm]
        rows.append((_ARMS[arm][0], f"{entry['accuracy']:.4%}",
                     f"{entry['correct_bits']:,}/{entry['total_bits']:,}",
                     f"{entry['correct_blocks']:,}/{entry['rows']:,}",
                     f"{entry['block_accuracy']:.4%}", f"{entry['bce']:.8g}",
                     *(f"{entry['groups'][group]['accuracy']:.4%}" for group in _GROUPS)))
    return rows


def _signed(value: float, places: int) -> str:
    return f'{value:+.{places}f}'.replace('-', '−')


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Use committed cells even when RunStore retained only the R3 prefix."""
    source = _source(saved)
    summary = cast(Record, saved['summary'])
    counts = cast(Record, saved['counts'])
    cells = summary.get('cells', {})
    state = ' / '.join(str(value) for value in (saved['status'], summary.get('phase'),
                                               summary.get('reason'))
                       if isinstance(value, str) and _TOKEN.fullmatch(value))
    if summary.get('public_kat') == 'PASSED':
        state += ' / 公开 KAT PASSED'
    md = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def paragraph(text: str) -> None:
        md.append(f'{text}\n')
        page.append(f'<p>{escape(text)}</p>')

    def heading(title: str) -> None:
        md.append(f'\n## {title}\n')
        page.append(f'<h2>{escape(title)}</h2>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    paragraph(state)
    heading('方法')
    md.extend([*(f'{index}. {step}' for index, step in enumerate(_FLOW, 1)), ''])
    page.append('<ol>' + ''.join(f'<li>{escape(step)}</li>' for step in _FLOW) + '</ol>')
    paragraph('logit ≥ 0 判为 1。TRAIN 常数取当轮 TRAIN 逐位多数（平局取 0），'
              'BCE 使用 TRAIN Jeffreys 频率。')
    paragraph(_SCOPE)

    # The producer commits a cell only after strict reload and complete TEST scoring.
    for round_name in _SCORES:
        label = round_name.upper()
        heading(f'{label} TEST')
        cell = cells.get(round_name, {})
        test = cell.get('test')
        if not test:
            paragraph(f'{label} TEST 未提交。')
            continue
        table(('方法', '逐位准确率', '正确位数', '整块全对数', '整块全对率', 'BCE',
               '模 4 余 0', '模 4 余 1', '模 4 余 2', '模 4 余 3'), _score_rows(round_name, test))
        md.extend((f'[MSB0 分组准确率图](index.html#{round_name}-groups)', ''))
        page.append(f'<figure class="scroll">{_groups_svg(round_name, test)}</figure>')
        for split in ('train', 'test'):
            digest = cell.get(f'{split}_hash')
            if isinstance(digest, str) and _SHA256.fullmatch(digest):
                paragraph(f'{label} {split.upper()} 面板 SHA-256 {digest}')
        if round_name == 'r4':
            contrast = test['paired']['warm-cold']
            stats = contrast['overall']
            lo, hi = stats['ci_lo'], stats['ci_hi']
            heading('预设配对比较（微调 − 随机初始化）')
            paragraph('以同一 TEST 明文为单位，逐行逐位命中率差在 [−1, 1] 内。'
                      '仅此一项使用双侧 95% Hoeffding 区间，半径为 √(2 ln(40)/n)。'
                      'BCE 差为点估计。')
            table(('逐位差（百分点）', '95% 区间（百分点）', 'BCE 差'), [
                (_signed(100 * stats['difference'], 4),
                 f'[{_signed(100 * lo, 4)}, {_signed(100 * hi, 4)}]',
                 _signed(contrast['bce_difference'], 8)),
            ])
            if lo > 0:
                paragraph('本次设置下，四轮微调优势得到配对区间支持。')
            elif hi < 0:
                paragraph('本次设置下，四轮随机初始化的逐位准确率较高。')
            else:
                paragraph('四轮迁移优势尚未建立。')

    heading('执行计数')
    arms = summary.get('arms', {})
    if arms:
        rows = []
        for slot, label in zip(SLOTS, _FIT_LABELS, strict=True):
            arm = arms.get(slot, {})
            fit = arm.get('prepared_counts', {})
            rows.append((label, _count(arm.get('epochs_completed')),
                         _count(fit.get('completed_optimizer_updates')),
                         _count(fit.get('completed_forward_rows')),
                         '通过' if arm.get('best_reloaded') is True else '—'))
        table(('拟合', '完成 epoch', '完成更新', '训练前向行', '严格回读'), rows)
    table(('全运行单位', '尝试', '完成'), [
        (label, _count(counts.get(f'attempted_{kind}')), _count(counts.get(f'completed_{kind}')))
        for kind, label in (('real_blocks', '标签与公开 KAT 块'), ('null_words', '空标签'),
                            ('optimizer_updates', '优化器更新'), ('forward_rows', '前向行'))
    ])
    paragraph('— 表示该项未记录。')
    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    if summary.get('key_batch_id') == KEY_BATCH_ID:
        paragraph(f'合成密钥批次 {KEY_BATCH_ID}')
    md.extend(('[RunStore 来源记录](source.json)', ''))
    page.append('<p><a href="source.json">RunStore 来源记录</a></p></main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
