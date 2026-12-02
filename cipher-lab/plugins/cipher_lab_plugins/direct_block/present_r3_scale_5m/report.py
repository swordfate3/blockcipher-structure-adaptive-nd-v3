"""Render the 5M TRAIN comparison from saved evidence and pinned parent report rows."""
from __future__ import annotations

import json
from collections.abc import Sequence
from html import escape

from ..present_r3_group_diagnostic.report import (
    _COLORS,
    _DASHES,
    _MISSING,
    _SHA,
    _SLOT,
    _THRESHOLD,
    Point,
    Record,
    _epochs,
    _first_pair,
    _flag,
    _group_cell,
    _items,
    _metric,
    _number,
    _public,
    _record,
    _score_row,
)
from ..routed_lstm.cross_key_report import _CSS, Row, _count, _source, _svg, _table

_TITLE = 'PRESENT-80 三轮 500 万 TRAIN 明文对照'
_PARENT = 'innovation2-present80-r3-group-diagnostic-20261202'
_FLOW = (
    '核验旧 TRAIN 前缀和独立 TEST，构建 500 万条训练明文',
    '依次洗牌遍历大面板，按同一批大小更新模型',
    '按更新数记录四组 TRAIN 指标',
    '回读末权重后评估 TEST',
)
_SCORE_COLUMNS = ('方法', 'TEST 行数', 'BCE', '逐位准确率', '正确位数 / 总位数',
                  '整块全对率', '全对块数 / 总块数', *(f'余 {g} 准确率' for g in range(4)))
# Verbatim summary cells from the published seed-specific reports. The digests
# bind those results to each report's RunStore source.json. No parent I/O at render time.
_PARENT_RUNS: dict[int, tuple[str, Row, Row]] = {
    73: ('95df51c951ff74e99faa932ed76eec7472b3b78023f617c5e86e979e8c8d090f',
         ('未达标',) * 4,
         ('模型', '65,536', '0.6931517', '50.0480%', '2,099,167/4,194,304',
          '0.0000%', '0/65,536', '50.0298%', '50.1150%', '50.0628%', '49.9846%')),
    71: ('3af985711d72c375b5cba937454e10b60116c278c45deec458c540246f813252',
         ('27', '50', '55', '46'),
         ('模型', '65,536', '0.00018477586', '99.9967%', '4,194,167/4,194,304',
          '99.8550%', '65,441/65,536', '99.9974%', '99.9955%', '99.9958%', '99.9982%')),
}
_PARENT_CONSTANT = ('TRAIN 常数', '65,536', '0.69314802', '50.0119%', '2,097,653/4,194,304',
                    '0.0000%', '0/65,536', '50.0137%', '50.0450%', '50.0289%', '49.9601%')


def _method_svg() -> str:
    marks: list[str] = []
    for index, label in enumerate(_FLOW):
        y = 8 + index * 54
        if index:
            marks.append(f'<path d="M450 {y - 16}v12m-4 -4 4 4 4 -4" '
                         'stroke="#64748b" fill="none"/>')
        marks.extend((f'<rect x="120" y="{y}" width="660" height="38" rx="8" '
                      'fill="#eff6ff" stroke="#9cbbd7"/>',
                      f'<text x="450" y="{y + 24}" text-anchor="middle">{escape(label)}</text>'))
    return _svg('method-flow', '训练与评分流程', ' '.join(_FLOW), 218, marks)


def _positive(value: object) -> int | None:
    return value if type(value) is int and value > 0 else None


def _slot(arms: Record) -> str:
    slots = [key for key in arms if isinstance(key, str) and _SLOT.fullmatch(key)]
    return slots[0] if len(slots) == 1 else _MISSING


def _coverage(updates: object, *, train_rows: int | None, window_rows: int | None,
              batch_size: int | None, update_cap: int | None) -> list[Row]:
    presentations = passes = remainder = unique = None
    if (type(updates) is int and update_cap is not None and 0 <= updates <= update_cap
            and window_rows is not None and batch_size is not None):
        steps = (window_rows + batch_size - 1) // batch_size
        whole_windows, batches = divmod(updates, steps)
        # A tail batch ends a window and is counted with that whole window.
        presentations = whole_windows * window_rows + batches * batch_size
        if train_rows is not None:
            passes, remainder = divmod(presentations, train_rows)
            unique = min(presentations, train_rows)
    return [(label, _count(value)) for label, value in (
        ('实际 TRAIN 呈现', presentations), ('实际完整遍历', passes),
        ('实际余段行数', remainder), ('实际覆盖的不同 TRAIN 行', unique),
    )]


def _curve_svg(name: str, title: str, curves: Sequence[Sequence[Point]], steps: dict[int, int],
               planned_steps: int | None, *, percent: bool) -> str:
    left, right, top, bottom = 85, 810, 42, 274
    end = max(planned_steps or 0, max(steps.values()))
    ceiling = 1. if percent else max(.70, max(value for curve in curves for _, value in curve))

    def x(step: int) -> float:
        return left + step / end * (right - left)

    def y(value: float) -> float:
        return bottom - value / ceiling * (bottom - top)

    marks: list[str] = []
    for tick in range(5):
        value = ceiling * (tick / 4)
        height = y(value)
        label = format(value, '.0%' if percent else '.3g')
        marks.extend((f'<path d="M{left} {height:.3f}H{right}" stroke="#dbe4ee"/>',
                      f'<text x="{left - 8}" y="{height + 5:.3f}" text-anchor="end">'
                      f'{label}</text>'))
    for step in sorted({end * tick // 4 for tick in range(5)}):
        center = x(step)
        marks.extend((f'<path d="M{center:.3f} {bottom}v4" stroke="#64748b"/>',
                      f'<text x="{center:.3f}" y="296" text-anchor="middle">{step:,}</text>'))
    marks.extend(('<text x="448" y="320" text-anchor="middle">累计优化器更新步</text>',
                  f'<path d="M{left} {top}V{bottom}H{right}" fill="none" stroke="#64748b"/>'))
    if not percent:
        threshold = y(_THRESHOLD)
        marks.extend((f'<line id="bce-threshold" x1="{left}" x2="{right}" y1="{threshold:.3f}" '
                      f'y2="{threshold:.3f}" stroke="#64748b" stroke-dasharray="4 4"/>',
                      f'<text x="{right + 8}" y="{threshold + 5:.3f}">BCE 0.65</text>'))

    for group, (curve, color, dash) in enumerate(zip(curves, _COLORS, _DASHES, strict=True)):
        pattern = f' stroke-dasharray="{dash}"' if dash else ''
        key = left + 180 * group
        marks.extend((f'<path d="M{key} 18h28" stroke="{color}" stroke-width="2"{pattern}/>',
                      f'<text x="{key + 36}" y="23">余 {group}</text>',
                      f'<g data-group="{group}">'))
        runs: list[list[Point]] = []
        for window, value in curve:
            if not runs or window != runs[-1][-1][0] + 1:
                runs.append([])
            runs[-1].append((window, value))
        for run in runs:
            if len(run) > 1:
                coords = ' '.join(f'{x(steps[w]):.3f},{y(value):.3f}' for w, value in run)
                marks.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                             f'stroke-width="2"{pattern}/>')
        for window, value in curve:
            step = steps[window]
            detail = _metric(value, percent=percent)
            marks.append(f'<circle cx="{x(step):.3f}" cy="{y(value):.3f}" r="2.5" '
                         f'fill="{color}"><title>余 {group} · 第 {window} 窗口 · {step:,} 步 '
                         f'· {detail}</title></circle>')
        marks.append('</g>')
    return _svg(name, title, '四组的保存指标按记录窗口结束时的累计优化器更新步绘制，缺失处断线。',
                330, marks)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Return the RunStore report trio for a saved success, stop or partial snapshot."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    counts = _record(saved.get('counts'))
    recipe = _record(saved.get('recipe'))
    arms = _record(summary.get('arms'))
    recipe_arms = _record(recipe.get('arms'))
    slot = _slot(arms if arms else recipe_arms)
    arm = _record(arms.get(slot))
    seed = _positive(arm.get('init_seed', _record(recipe_arms.get(slot)).get(
        'init_seed', recipe.get('init_seed', recipe.get('seed')))))
    parent_id = summary.get('parent_run_id', recipe.get('parent_run_id'))
    parent = _PARENT_RUNS.get(seed) if seed is not None and parent_id == _PARENT else None
    window_rows = _positive(recipe.get('window_rows'))
    batch_size = _positive(recipe.get('batch_size'))
    planned_windows = _positive(recipe.get('epochs'))
    train_rows = _positive(recipe.get('train_rows'))
    window_steps = ((window_rows + batch_size - 1) // batch_size
                    if window_rows is not None and batch_size is not None else None)
    planned_steps = (planned_windows * window_steps
                     if planned_windows is not None and window_steps is not None else None)
    overall = _epochs(arm.get('train'))
    grouped = _epochs(arm.get('group_train'))
    windows = sorted(overall.keys() | grouped.keys())
    steps: dict[int, int] = {}
    for window in windows:
        step = _positive(overall.get(window, {}).get('step'))
        if (step is None and window_steps is not None and window in grouped
                and grouped[window].get('rows') == window_rows
                and (planned_windows is None or window <= planned_windows)):
            step = window * window_steps
        if step is not None:
            steps[window] = step

    def group_record(window: int, group: int) -> Record:
        groups = _items(grouped.get(window, {}).get('groups'))
        return _record(groups[group]) if group < len(groups) else {}

    def curves(metric: str) -> list[list[Point]]:
        result: list[list[Point]] = [[], [], [], []]
        for window in grouped:
            for group, points in enumerate(result):
                value = _number(group_record(window, group).get(metric), unit=metric == 'accuracy')
                if value is not None:
                    points.append((window, value))
        return result

    markdown = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def heading(label: str) -> None:
        markdown.extend((f'## {label}', ''))
        page.append(f'<h2>{escape(label)}</h2>')

    def paragraph(text: str) -> None:
        markdown.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def link(label: str, href: str) -> None:
        markdown.extend((f'[{label}]({href})', ''))
        page.append(f'<p><a href="{escape(href)}">{escape(label)}</a></p>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        md, html = _table(columns, rows)
        markdown.extend((*md, ''))
        page.append(html)

    heading('方法与训练进度')
    markdown.extend(('[训练与评分流程](index.html#method-flow)', ''))
    page.append(f'<figure class="scroll">{_method_svg()}</figure>')
    paragraph('固定合成密钥 K01。大面板保留小面板 TRAIN，在旧 TEST 区段之后追加明文。'
              '配方沿用相同的 TEST、更新预算和批大小序列。训练流由各次全板洗牌首尾相接组成。'
              '保存字段 epoch 在本报告中表示记录窗口。')
    panel = _record(summary.get('panel'))
    recipe_rows = (
        ('计划 TRAIN 行数', train_rows), ('计划 TEST 行数', recipe.get('test_rows')),
        ('记录窗口行数', window_rows), ('完整批大小', batch_size),
        ('每窗口更新数', window_steps), ('计划记录窗口', planned_windows),
        ('计划更新数', planned_steps),
        ('计划 TRAIN 呈现', recipe.get('train_presentations_per_fit')),
        ('计划完整遍历', recipe.get('complete_passes')),
        ('计划余段行数', recipe.get('partial_pass_rows')), ('批序种子', recipe.get('order_seed')),
        ('已完成记录窗口', arm.get('epochs_completed')),
        ('已保存分组窗口', len(grouped) if 'group_train' in arm else None),
        ('保存的 TRAIN 面板行数', panel.get('train_rows')),
        ('保存的 TEST 面板行数', panel.get('test_rows')),
    )
    table(('记录', '值'), [(label, _count(value)) for label, value in recipe_rows] + _coverage(
        counts.get('completed_optimizer_updates'), train_rows=train_rows, window_rows=window_rows,
        batch_size=batch_size, update_cap=planned_steps,
    ))
    paragraph('实际覆盖按已完成的优化器更新与配方的批大小序列换算，包含窗口尚未记完时已完成的批次。'
              '覆盖行数为第一次遍历中已经呈现的不同 TRAIN 行数。')

    heading('分组曲线与起步窗口')
    paragraph('输出位从最高位开始编号（MSB0），按模 4 分为四组，每组 16 位。'
              '分组指标来自已保存的在线 TRAIN 记录。起步取连续两个记录窗口的组 BCE '
              '均严格低于 0.65 时的第一个窗口。缺失或不连续的组 BCE 会中断判断。')
    bce = curves('bce')
    starts: list[Row] = []
    for group, points in enumerate(bce):
        start = _first_pair(points)
        start_label = str(start) if start is not None else '未见达标' if points else '未记录'
        starts.append((f'余 {group}', start_label, _count(steps.get(start))
                       if start is not None else _MISSING,
                       parent[1][group] if parent else _MISSING))
    table(('组', '起步窗口', '窗口结束步', '小面板起步轮次'), starts)
    paragraph('图中横坐标为窗口结束时的累计优化器更新步。完整分组窗口缺少保存步数时，'
              '按配方的每窗口更新数定位。未见达标只描述已保存的 BCE。')
    accuracy = curves('accuracy')
    for name, title, group_series, percent in (
        ('group-bce', '四组在线 TRAIN BCE', bce, False),
        ('group-accuracy', '四组在线 TRAIN 逐位准确率', accuracy, True),
    ):
        series = [[point for point in group if point[0] in steps] for group in group_series]
        if any(series):
            markdown.extend((f'[{title}](index.html#{name})', ''))
            svg = _curve_svg(name, title, series, steps, planned_steps, percent=percent)
            page.append(f'<figure class="scroll">{svg}<figcaption>{title}</figcaption></figure>')
        if any(len(drawn) != len(group) for drawn, group in zip(series, group_series, strict=True)):
            paragraph(f'{title}中缺少更新步坐标的指标见窗口表。')
    if not (any(bce) or any(accuracy)):
        paragraph('分组曲线未记录。')
    if windows:
        heading('逐窗口 TRAIN 记录')
        paragraph('各组依次显示 BCE、逐位准确率和正确位数 / 总位数。')
        table(('窗口', '窗口结束步', 'TRAIN 行数', '整体 BCE', *(f'余 {g}' for g in range(4))), [
            (str(w), _count(steps.get(w)), _count(grouped.get(w, {}).get('rows')),
             _metric(overall.get(w, {}).get('train_bce')),
             *(_group_cell(group_record(w, group)) for group in range(4)))
            for w in windows
        ])

    heading('末权重 TEST')
    test = _record(summary.get('test'))
    model, constant = (_record(test.get(key)) for key in ('model', 'constant'))
    if model or constant:
        paragraph('TRAIN 常数按 TRAIN 各位多数值判位，平局取 0。'
                  '常数 BCE 使用 Jeffreys 平滑后的频率。')
        table(_SCORE_COLUMNS, [_score_row('模型', model), _score_row('TRAIN 常数', constant)])
    else:
        paragraph('TEST 未记录。')

    heading('同种子小面板对照')
    paragraph('此对照限于三轮任务、一个固定 K01、一个扩展面板与两个初始化种子。'
              'TEST 与起步时间用于描述性比较。')
    if parent:
        digest, _, model_row = parent
        parent_run = f'{_PARENT}-s{seed}'
        parent_url = f'/{_PARENT}/s{seed}'
        paragraph('小面板包含 524,288 条 TRAIN 明文，完成 209,800 步更新。'
                  '小面板每轮与大面板每个记录窗口均含 2,098 次更新。'
                  f'对应运行 {parent_run} 的 run.json SHA-256 为 {digest}。')
        link('同种子小面板报告及分组曲线', f'{parent_url}/index.html')
        link('同种子小面板来源记录', f'{parent_url}/source.json')
        table(_SCORE_COLUMNS, [model_row, _PARENT_CONSTANT])
    else:
        paragraph('同种子小面板来源未匹配。')

    heading('状态、面板身份与回读')
    preflight = _record(summary.get('preflight'))
    selected = _record(arm.get('selected'))
    pins = _record(recipe.get('label_sha256'))
    panel_pins = _record(recipe.get('labeled_panel_sha256'))
    ref = f'model/{slot}.pt'
    table(('记录', '保存值'), [
        ('运行状态', _public(saved.get('status'))), ('阶段', _public(summary.get('phase'))),
        ('终止原因', _public(summary.get('reason'))),
        ('方法', _public(summary.get('method', recipe.get('method')))),
        ('对照批次', _public(parent_id)), ('重试次数', _count(summary.get('retry_count'))),
        ('运行臂', slot), ('密钥编号', 'K01' if arm.get('key_id') == 'K01' else _MISSING),
        ('初始化种子', _count(seed)),
        ('公开 KAT', _flag(summary.get('public_kat'))),
        ('密钥校验', _flag(arm.get('key_verification'))),
        ('人工回放状态', _flag(preflight.get('status'))),
        ('人工回放状态一致', _flag(preflight.get('state_equal'))),
        ('人工回放输出一致', _flag(preflight.get('output_equal'))),
        ('末权重严格回读', _flag(arm.get('best_reloaded'))),
        ('保存权重窗口', _count(selected.get('epoch'))),
        ('保存权重结束步', _count(selected.get('step'))),
        ('保存权重路径', ref if slot != _MISSING and selected.get('ref') == ref else _MISSING),
        ('保存权重 SHA-256', _public(selected.get('sha256'), _SHA)),
        ('接线 SHA-256', _public(arm.get('wiring_sha'), _SHA)),
        ('密钥批次', _public(summary.get('key_batch_id', arm.get('key_batch_id')))),
        ('密钥批次 SHA-256',
         _public(summary.get('key_batch_sha256', arm.get('key_batch_sha256')), _SHA)),
        ('面板编码', 'little-endian uint64' if panel.get('encoding') == 'little-endian uint64'
         else _MISSING), ('明文全体唯一', _flag(panel.get('unique'))),
        ('旧 TRAIN 前缀行数', _count(panel.get('prefix_rows'))),
        ('旧 TRAIN 前缀明文 SHA-256', _public(panel.get('prefix_sha256'), _SHA)),
        ('配方固定的 TRAIN 前缀标签 SHA-256', _public(pins.get('train_prefix'), _SHA)),
        ('配方固定的 TRAIN 前缀明文及标签 SHA-256', _public(panel_pins.get('train_prefix'), _SHA)),
        ('明文面板 SHA-256', _public(panel.get('sha256'), _SHA)),
        ('TRAIN 明文 SHA-256', _public(panel.get('train_sha256'), _SHA)),
        ('TEST 明文 SHA-256', _public(panel.get('test_sha256'), _SHA)),
        ('TRAIN 标签 SHA-256', _public(arm.get('train_label_sha256'), _SHA)),
        ('TEST 标签 SHA-256', _public(arm.get('test_label_sha256'), _SHA)),
        ('TRAIN 明文及标签 SHA-256', _public(arm.get('train_panel_sha256'), _SHA)),
        ('TEST 明文及标签 SHA-256', _public(arm.get('test_panel_sha256'), _SHA)),
    ])
    heading('执行计量')
    table(('单位', '尝试', '完成'), [
        (label, _count(counts.get(f'attempted_{kind}')), _count(counts.get(f'completed_{kind}')))
        for kind, label in (('real_blocks', '标签及公开 KAT 块'), ('null_words', '空标签'),
                            ('optimizer_updates', '优化器更新'), ('forward_rows', '前向行'))
    ])
    table(('单位', '保存值'), [
        ('运行时间（秒）', _metric(counts.get('wall_elapsed_seconds'))),
        ('CPU 时间（秒）', _metric(counts.get('cpu_elapsed_seconds'))),
        ('RSS（字节）', _count(counts.get('rss_bytes'))),
    ])
    paragraph('— 表示缺少可展示的记录。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    link('RunStore 来源记录', 'source.json')
    page.append('</main></body></html>')
    return {'report.md': '\n'.join(markdown).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
