"""Render the saved matched results, provenance and grouped bit-accuracy chart."""
from __future__ import annotations

import html
import json
from collections.abc import Sequence
from typing import Any, cast

from ..present_kimura.report import CSS, _md_row, _rates, _table
from .config import ARMS, METHOD

_TITLE = 'PRESENT-80 三轮同面板预测'
_FLOW = (
    '均匀无放回抽取互斥的 TRAIN / TEST 明文，标签侧共用一把新合成密钥。',
    '依次拟合 Shared-M 和 LSTM，两个模型使用同一 TRAIN、批序和 FP32 RMSprop 配方。',
    '保存并严格回读两份最终权重，随后生成同一 TEST 的含末白化绝对密文标签，各模型预测一次。',
)
_NOTE = (
    '常数基线按 TRAIN 逐位多数预测（平局取 0），BCE 使用 TRAIN Jeffreys 频率。'
    'MSB0 分组按位编号模 4。配对差为 Shared-M 减 LSTM，'
    '两项同时 95% Hoeffding–Bonferroni 区间以明文为单位，范围为 [−1, 1]。'
    '结论限于三轮、单把合成密钥、单次初始化及固定训练配方。'
)
_LABELS = {'sharedm': 'Shared-M', 'lstm': 'LSTM', 'constant': 'TRAIN 常数'}
_SCORE_COLUMNS = ('方法', '总逐位', '整块全对', 'BCE', '组 0', '组 1', '组 2', '组 3')
_PAIRED_COLUMNS = ('配对指标', '差值（百分点）', '同时 95% 区间（百分点）')
_FIT_COLUMNS = ('模型', '完成 epoch', '每 epoch 平均秒数', '准备秒数', '严格回读')
_COUNT_COLUMNS = ('单位', '尝试', '完成')


Cells = tuple[str, ...]


def _result_tables(test: dict[str, Any]) -> tuple[list[Cells], list[Cells], str]:
    models = []
    paired: list[Cells] = []
    bars = []
    for name, label in _LABELS.items():
        result = test[name]
        model_groups = result['groups']
        blocks, bits = _rates(result)
        models.append((label, bits, blocks, f"{result['bce']:.8f}",
                       *(f"{model_groups[str(i)]['accuracy']:.4%}" for i in range(4))))
    for group in range(4):
        for name, label in _LABELS.items():
            value = test[name]['groups'][str(group)]['accuracy']
            title = f'组 {group} · {label}'
            bars.append(f'<span>{title}</span><meter min="0" max="1" value="{value:.12g}" '
                        f'aria-label="{title}"></meter><span>{value:.4%}</span>')
    for key, label in (('overall', '整体'), ('group0', '组 0')):
        contrast = test['paired'][key]
        paired.append((label, f"{100 * contrast['difference']:+.4f}",
                       f"[{100 * contrast['ci_lo']:+.4f}, {100 * contrast['ci_hi']:+.4f}]"))
    return models, paired, '<div class="chart">' + ''.join(bars) + '</div>'


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    record = cast('dict[str, Any]', saved)
    recipe, summary = record['recipe'], record['summary']
    status = record['status']
    if recipe.get('method') != METHOD or status not in ('SUCCEEDED', 'STOPPED', 'FAILED'):
        raise ValueError('terminal matched PRESENT run required')
    test = summary.get('test') if status == 'SUCCEEDED' else None
    if status == 'SUCCEEDED' and (summary.get('phase') != 'COMPLETE' or test is None):
        raise ValueError('incomplete matched result')

    progress = summary.get('fit_progress', {})
    fits = []
    for name in ARMS:
        arm = progress.get('arms', {}).get(name, {})
        times = arm.get('epoch_wall_seconds', [])
        prepared = arm.get('prepared_wall_seconds')
        fits.append((_LABELS[name], str(arm.get('epochs_completed', '—')),
                     f'{sum(times) / len(times):.2f}' if times else '—',
                     f'{prepared:.2f}' if prepared is not None else '—',
                     '通过' if arm.get('best_reloaded') else '—'))
    counts = record['counts']
    accounting = []
    for kind, label in (('real_blocks', '标签与 KAT 块'), ('null_words', '空标签'),
                        ('optimizer_updates', '优化器更新'), ('forward_rows', '前向行')):
        if f'attempted_{kind}' in counts:
            accounting.append((label, f"{counts[f'attempted_{kind}']:,}",
                               f"{counts[f'completed_{kind}']:,}"))
    state = f"{status} / {summary.get('phase', '—')}"
    if 'reason' in summary:
        state += f" / {summary['reason']}"
    fitting = (f"拟合尝试 {progress.get('attempted', '—')}，完成 {progress.get('completed', '—')}。"
               '准备时间从构建模型开始，到最终 checkpoint 保存结束。')
    if 'wall_elapsed_seconds' in counts:
        fitting += f"总协作计时 {counts['wall_elapsed_seconds']:.2f} 秒。"
    source = {key: record[key] for key in ('run_id', 'run_ref', 'run_sha256')}
    reference = f"{source['run_ref']} · SHA-256 {source['run_sha256']}"
    markdown = [f'# {_TITLE}', '', state, '', '## 方法', '',
                *(f'- {step}' for step in _FLOW), '', _NOTE]
    page = ['<!doctype html><html lang="zh"><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<title>{_TITLE}</title><style>{CSS}</style><main><h1>{_TITLE}</h1>',
            f'<p>{html.escape(state)}</p><h2>方法</h2><ol class="flow">',
            *(f'<li>{step}</li>' for step in _FLOW), f'</ol><p>{_NOTE}</p>']

    def table(title: str, columns: Cells, rows: Sequence[Cells]) -> None:
        markdown.extend(('', f'## {title}', '', _md_row(columns),
                         _md_row(('---',) * len(columns)), *map(_md_row, rows)))
        page.extend((f'<h2>{title}</h2>', _table(columns, rows)))

    if test is None:
        markdown.extend(('', 'TEST 未测或未形成完整结果。'))
        page.append('<p>TEST 未测或未形成完整结果。</p>')
    else:
        models, paired, chart = _result_tables(test)
        table('TEST 准确率与 BCE', _SCORE_COLUMNS, models)
        page.extend(('<h2>MSB0 分组准确率</h2>', chart))
        table('预定配对差（Shared-M − LSTM）', _PAIRED_COLUMNS, paired)
    table('拟合进度与耗时', _FIT_COLUMNS, fits)
    markdown.extend(('', fitting))
    page.append(f'<p>{fitting}</p>')
    table('实际计数', _COUNT_COLUMNS, accounting)
    markdown.extend(('', reference, ''))
    page.append(f'<p><code>{html.escape(reference)}</code></p></main></html>')
    return {'report.md': '\n'.join(markdown).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps({'schema': 1, **source}, sort_keys=True).encode()}
