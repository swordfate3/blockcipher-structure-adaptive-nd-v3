"""Render the saved held-out key summary through the original RunStore owner."""
from __future__ import annotations

import json
from html import escape
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .score import Interval, Result

_TITLE = 'PRESENT-80 七轮留出密钥复验'
_FLOW = (
    '共享 TRAIN 明文对与标签 → 固定钥 / 逐对换钥 TRAIN',
    '三个种子各先固定臂后换钥臂 → 共享原序 DEV BCE 选模',
    '六份最佳权重逐一严格回读并激活 → 生成一次共享分组 TEST',
    '同序单对评分 → 逐钥汇总 → 种子内配对比较',
)
_COUNTS = {
    'real_blocks': '标签块（含公开 KAT）', 'null_words': '空标签',
    'optimizer_updates': '优化器更新', 'forward_rows': '前向密文对',
}
_STYLE = '''
body {color:#192831; background:#f7fafb; font:16px system-ui,sans-serif;
      margin:2rem auto; padding:0 1rem; max-width:66rem}
figure, pre {margin:1rem 0; padding:1rem; background:white; border:1px solid #cbd6dc}
figcaption {font-weight:700; margin-bottom:.75rem}
li {margin:.3rem 0}
.flow {padding:0; list-style:none}
.flow li {padding:.55rem .8rem; background:#eef3f6; border-left:3px solid #0b6274}
.flow li + li {position:relative; margin-top:1.5rem}
.flow li + li::before {content:'↓'; position:absolute; left:.8rem; top:-1.5rem; color:#0b6274}
pre {overflow:auto; white-space:pre; font-size:.85rem}
.track {position:relative; height:1.15rem; background:#eef3f6; margin:.15rem .5rem .8rem}
.track i {position:absolute; display:block}
.ref {height:100%; border-left:2px dashed #626e74}
.ci {top:50%; border-top:2px solid #0b6274}
.dot {top:50%; width:.6rem; height:.6rem; border-radius:50%; background:#0b6274;
      transform:translate(-50%,-50%)}
.scale {display:flex; justify-content:space-between; margin:0 .5rem}
'''


def _signed(value: float, digits: int = 4) -> str:
    return f'{value:+.{digits}f}'.replace('-', '−')


def _verdict(passed: bool) -> str:
    return '通过' if passed else '未定'


def _results(lines: list[str], test: Result, fits: dict[str, Any]) -> None:
    lines += [
        '## 共享 TEST 结果', '',
        f"{test['test_keys']:,} 把匿名留出钥，每钥 {test['rows_per_key']:,} 对，合计 "
        f"{test['test_keys'] * test['rows_per_key']:,} 对。每钥正负各半。"
        '多数类参照为 50%，等概率 BCE 为 `ln 2`。', '',
        '[查看流程图和保存结果图](index.html#results)', '',
        '| 训练槽 | 判对数 / 总数 | 等权准确率 | 逐臂 95% 区间 | BCE | '
        '负类召回 | 正类召回 | TN / FP / FN / TP | 最佳轮 / 完成轮 | 拟合秒数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for slot in test['slots']:
        arm, fit = test['arms'][slot], fits.get(slot, {})
        ci, c, recall = arm['accuracy_ci95'], arm['confusion'], arm['recall']
        epoch = fit.get('selected', {}).get('epoch', '—')
        wall = fit.get('fit_elapsed_seconds')
        elapsed = f'{wall:.2f}' if type(wall) in (int, float) else '—'
        confusion = ' / '.join(f'{c[key]:,}' for key in ('tn', 'fp', 'fn', 'tp'))
        lines.append(
            f"| {slot} | {arm['correct_pairs']:,} / {arm['pairs']:,} | {arm['accuracy']:.4%} | "
            f"[{ci['lower']:.4%}, {ci['upper']:.4%}] | {arm['bce']:.8f} | "
            f"{recall['0']:.4%} | {recall['1']:.4%} | {confusion} | "
            f"{epoch} / {fit.get('epochs_completed', '—')} | {elapsed} |"
        )
    lines += [
        '', '## 种子内配对', '', '准确率差与 BCE 差均为逐对换钥臂减固定臂。', '',
        '| 种子 | 均正确 | 仅逐对臂正确 | 仅固定臂正确 | 均错误 | 准确率差（百分点） | '
        '95% 同时配对区间（百分点） | BCE 差 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for seed in test['seeds']:
        pair = test['paired'][str(seed)]
        ci = pair['accuracy_delta_ci95_simultaneous']
        lines.append(
            f"| {seed} | {pair['both_correct']:,} | {pair['per_pair_only_correct']:,} | "
            f"{pair['fixed_only_correct']:,} | {pair['both_wrong']:,} | "
            f"{_signed(100 * pair['accuracy_delta'])} | "
            f"[{_signed(100 * ci['lower'])}, {_signed(100 * ci['upper'])}] | "
            f"{_signed(pair['bce_delta'], 8)} |"
        )
    ranges = test['seed_ranges']
    fixed, per_pair, delta = (ranges[key] for key in (
        'fixed_key_accuracy', 'per_pair_key_accuracy', 'accuracy_delta'))
    lines += [
        '', f"三个种子间的点估计范围为固定臂 {fixed['min']:.4%} 至 {fixed['max']:.4%}，"
        f"逐对臂 {per_pair['min']:.4%} 至 {per_pair['max']:.4%}，"
        f"差值 {_signed(100 * delta['min'])} 至 {_signed(100 * delta['max'])} 个百分点。",
    ]


def _acceptance(lines: list[str], test: Result) -> None:
    cross, training = test['acceptance']['cross_key'], test['acceptance']['training_advantage']
    inf = test['inference']
    t = inf['critical_values']
    dp = inf['decimal_places']
    lines += [
        '', '## 验收', '',
        f"- 逐对臂跨钥优势 **{_verdict(cross['all_pass'])}**。"
        '每个种子的单侧同时下界都须严格高于 50%。',
        f"- 逐对换钥训练优势 **{_verdict(training['all_pass'])}**。"
        '每个种子的双侧同时配对区间下界都须严格高于 0。', '',
        '| 种子 | 逐对臂单侧下界 | 跨钥优势 | 换钥训练优势 |',
        '|---|---:|---|---|',
    ]
    for seed in test['seeds']:
        lower = cross['by_seed'][str(seed)]
        lines.append(f"| {seed} | {lower['lower']:.4%} | {_verdict(lower['passed'])} | "
                     f"{_verdict(training['by_seed'][str(seed)])} |")
    lines += [
        '', '## 区间与适用范围', '',
        f"每钥等权，以 {test['test_keys']} 把钥为独立聚类单位。标准误为逐钥样本标准差"
        f"除以 √{test['test_keys']}。使用近似 Student t 区间（df={inf['df']}）。"
        '配对区间使用逐钥准确率差的标准误，BCE 逐钥配对差用作辅助指标。',
        '逐臂区间为边际双侧 95%。两个验收分别按三个种子做 Bonferroni 调整，'
        '各自的共同覆盖率近似 95%。计算保留未裁剪的区间端点，以未格式化的数值判断。',
        f"冻结分位点为逐臂 t(0.975)={t['arm_two_sided']:.{dp}f}，"
        f"跨钥 t(1−0.05/3)={t['cross_key_one_sided']:.{dp}f}，"
        f"配对 t(1−0.05/6)={t['paired_two_sided']:.{dp}f}。"
        f"来源为 {inf['source']}，四舍五入至小数点后 {dp} 位（舍入误差至多 5×10⁻¹³）。",
        '三个种子共用这 64 把 TEST 钥和训练面板。结论限于公开七轮合成单对任务、'
        '本批训练面板、三次初始化和测试协议。向新训练面板推广需另批独立确认。',
    ]


def _key_tables(lines: list[str], test: Result) -> None:
    lines += ['', '## 逐钥表', '', '匿名组编号按保存的 TEST 行顺序从 0 起计。']
    for slot in test['slots']:
        lines += ['', f'### {slot}', '', '| 匿名组 | 判对数 | 准确率 | BCE |',
                  '|---:|---:|---:|---:|']
        for row in test['arms'][slot]['by_key']:
            lines.append(f"| {row['group']} | {row['correct_pairs']:,} | {row['accuracy']:.4%} | "
                         f"{row['bce']:.8f} |")
    for seed in test['seeds']:
        lines += ['', f'### {seed} 配对', '', '| 匿名组 | 准确率差（百分点） | BCE 差 |',
                  '|---:|---:|---:|']
        for paired_row in test['paired'][str(seed)]['by_key']:
            lines.append(f"| {paired_row['group']} | {_signed(100 * paired_row['accuracy_delta'])} "
                         f"| {_signed(paired_row['bce_delta'], 8)} |")


def _audit(lines: list[str], summary: dict[str, Any]) -> None:
    audit = summary.get('key_audit')
    if not isinstance(audit, dict):
        return
    lines += ['## 密钥集合审计', '', '| 划分 | 唯一钥数 | 匿名集合 SHA-256 |', '|---|---:|---|']
    for split in ('train', 'dev', 'test'):
        entry = audit.get(split)
        if isinstance(entry, dict):
            unique, digest = entry['unique_keys'], entry['sha256']
            lines.append(f'| {split.upper()} | {unique:,} | `{digest}` |')
        elif split in audit:
            lines.append(f'| {split.upper()} | — | — |')
    intersections = audit.get('intersections', {})
    counts = []
    for name in ('train_dev', 'train_test', 'dev_test'):
        if name in intersections:
            count = intersections[name]
            shown = '未登记' if count is None else f'{count:,}'
            counts.append(f"{name.replace('_', '∩').upper()} {shown}")
    if counts:
        lines += ['', '交集计数为 ' + '，'.join(counts) + '。']
    if 'test_status' in audit:
        lines.append(f"TEST 面板状态为 `{audit['test_status']}`。")
    if 'test_blocks' in audit:
        blocks = audit['test_blocks']
        lines.append(f"TEST 标签块完成 {blocks['completed']:,}，尝试 {blocks['attempted']:,}。")
    lines.append('')


def _plot(rows: list[tuple[str, float, Interval]], *, reference: float, paired: bool) -> str:
    lower = min(reference, *(ci['lower'] for _, _, ci in rows))
    upper = max(reference, *(ci['upper'] for _, _, ci in rows))
    pad = max((upper - lower) * 0.05, 0.0025)
    lower -= pad
    upper += pad

    def pos(value: float) -> float:
        return 100 * (value - lower) / (upper - lower)

    def label(value: float) -> str:
        return _signed(100 * value) if paired else f'{value:.4%}'

    body = [f'<div class="scale"><span>{label(lower)}</span><span>{label(upper)}</span></div>']
    for name, value, ci in rows:
        start, end = pos(ci['lower']), pos(ci['upper'])
        body.append(
            f'<div>{escape(name)} {label(value)} [{label(ci["lower"])}, {label(ci["upper"])}]'
            '<div class="track" aria-hidden="true">'
            f'<i class="ref" style="left:{pos(reference):.6f}%"></i>'
            f'<i class="ci" style="left:{start:.6f}%;width:{end - start:.6f}%"></i>'
            f'<i class="dot" style="left:{pos(value):.6f}%"></i></div></div>'
        )
    return ''.join(body)


def _plots(test: Result) -> str:
    arms = [(slot, test['arms'][slot]['accuracy'], test['arms'][slot]['accuracy_ci95'])
            for slot in test['slots']]
    pairs = [(str(seed), test['paired'][str(seed)]['accuracy_delta'],
              test['paired'][str(seed)]['accuracy_delta_ci95_simultaneous'])
             for seed in test['seeds']]
    return (
        '<figure id="results"><figcaption>TEST 逐钥等权准确率与逐臂 95% 区间（虚线 50%）'
        '</figcaption>' + _plot(arms, reference=0.5, paired=False) + '</figure>'
        '<figure><figcaption>种子内配对准确率差与 95% 同时区间（百分点，虚线 0）'
        '</figcaption>' + _plot(pairs, reference=0.0, paired=True) + '</figure>'
    )


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Use saved aggregations and provenance, with all graphics embedded in HTML."""
    summary = cast('dict[str, Any]', saved['summary'])
    source = {key: saved[key] for key in ('run_ref', 'run_sha256', 'run_id')}
    lines = [f'# {_TITLE}', '', f"运行 `{source['run_id']}`，状态 `{saved['status']}`。", '',
             '## 实验方法', '', *[f'{i}. {step}' for i, step in enumerate(_FLOW, 1)], '',
             '每对的两个端点使用同一把合成钥。种子内匹配初值、批序及 50% 整端交换规则。'
             '模型只接收单对密文与公开结构。', '']
    _audit(lines, summary)
    plots = ''
    if summary.get('test') is None:
        lines += ['TEST 评分未保存。']
        if 'reason' in summary:
            lines.append(f"保存的终态原因 `{summary['reason']}`。")
    else:
        test = cast('Result', summary['test'])
        if type(test['schema']) is not int or test['schema'] != 1:
            raise ValueError('INVALID_TEST_RESULT_SCHEMA')
        _results(lines, test, summary.get('arms', {}))
        _acceptance(lines, test)
        _key_tables(lines, test)
        plots = _plots(test)
    lines += ['', '## 来源', '', '[校验记录](source.json)', '']
    counts = cast('dict[str, object]', saved.get('counts', {}))
    for unit, name in _COUNTS.items():
        completed, attempted = counts.get(f'completed_{unit}'), counts.get(f'attempted_{unit}')
        if type(completed) is int:
            attempts = f'，尝试 {attempted:,}' if type(attempted) is int else ''
            lines.append(f'- {name}完成 {completed:,}{attempts}。')
    for clock, name in (('wall_elapsed_seconds', '墙钟'), ('cpu_elapsed_seconds', 'CPU')):
        elapsed = counts.get(clock)
        if type(elapsed) in (int, float):
            lines.append(f'- {name} {elapsed:.2f} 秒。')
    markdown = '\n'.join(lines) + '\n'
    flow = ''.join(f'<li>{escape(step)}</li>' for step in _FLOW)
    page = (
        '<!doctype html><html lang="zh"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{_TITLE}</title><style>{_STYLE}</style></head><body><main><h1>{_TITLE}</h1>'
        f'<figure id="flow"><figcaption>实验流程</figcaption><ol class="flow">{flow}</ol></figure>'
        f'{plots}<pre>{escape(markdown)}</pre></main></body></html>'
    )
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps({'schema': 1, **source}).encode()}
