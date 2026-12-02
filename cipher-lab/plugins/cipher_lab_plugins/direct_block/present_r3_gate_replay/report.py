"""Render saved PRESENT-80 TRAIN gate replay evidence without I/O."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import NamedTuple, cast

_TITLE = 'PRESENT-80 三轮早期门控回放'
_PARENT_RELEASE = '6ed8a8d3e283ea2765400ccf5c6a294df0bc125f'
_MISSING = '—'
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')
_SHA256 = re.compile(r'[0-9a-f]{64}')
_SOURCE_PATH = re.compile(r'(?:[A-Za-z_][A-Za-z0-9_-]*/)+[A-Za-z_][A-Za-z0-9_-]*'
                          r'\.(?:py|ps1|cmd|bat|sh)')
_FLOW = (
    '沿用冻结父批的 TRAIN、批序与 FP32 配方，从各自随机初始化开始。',
    '每批使用原生前向和 BCE 反传。记录窗口汇总在线 TRAIN 的整体 BCE 与四组 BCE。',
    '选定批次以当步参数和输入做无梯度门重建，核对原生输出与 h/c 终态。',
    '读取当批原生隐藏梯度与读出权重。更新成功后保存该批观测。',
)
_COUNTERS = (('real_blocks', '真实块（含 KAT）'), ('null_words', '空标签'),
             ('optimizer_updates', '优化器更新'), ('forward_rows', '前向行'))
_COLORS = ('#245d99', '#a54518', '#08705c', '#743d90')
_GROUPS = ('mod0', 'mod1', 'mod2', 'mod3')
_PANELS = (
    ('layer1-gates', '选定 TRAIN 批 · Layer 1 重建门值均值', ('i', 'o')),
    ('native-hidden-grad', '选定 TRAIN 批 · 原生隐藏梯度 RMS', ('rms',)),
    ('head-weight', '选定 TRAIN 批 · 读出权重 RMS', _GROUPS),
    ('train-group-bce', '在线 TRAIN 窗口 · 分组 BCE', _GROUPS),
)
_CSS = (
    'body{margin:0;background:#f1f5f9;color:#14253a;font:16px/1.6 system-ui,sans-serif}'
    'main{max-width:1100px;margin:auto;padding:24px}figure{margin:16px 0}'
    '.scroll{overflow:auto}svg{display:block;width:100%;min-width:720px;height:auto}'
    'table{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}'
    'th,td{border-bottom:1px solid #dbe4ee;padding:6px 10px;text-align:left;white-space:nowrap}'
    'thead{background:#e2e8f0}'
)

Record = dict[str, object]
Row = tuple[str, ...]
Number = int | float


class _Mark(NamedTuple):
    arm: str
    series: str
    step: int
    value: Number
    short_batch: tuple[int, int] | None = None


def _record(value: object) -> Record:
    return cast(Record, value) if isinstance(value, dict) else {}


def _items(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _at(value: object, index: int) -> Record:
    items = _items(value)
    return _record(items[index]) if index < len(items) else {}


def _int(value: object, minimum: int = 0) -> int | None:
    return value if type(value) is int and value >= minimum else None


def _number(value: object, *, unit: bool = False) -> Number | None:
    if type(value) is int and value >= 0 and (not unit or value <= 1):
        return value
    if type(value) is float and isfinite(value) and value >= 0 and (not unit or value <= 1):
        return value
    return None


def _fmt(value: Number | None) -> str:
    if value is None:
        return _MISSING
    return f'{value:,}' if isinstance(value, int) else f'{value:.8g}'


def _counter_rows(counts: Record, labels: Sequence[tuple[str, str]]) -> list[Row]:
    return [(label, *(_fmt(_int(counts.get(f'{phase}_{key}')))
                      for phase in ('attempted', 'completed'))) for key, label in labels]


def _public(value: object, pattern: re.Pattern[str] = _TOKEN) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _indexed(value: object, key: str, minimum: int = 0) -> dict[int, Record]:
    records: dict[int, Record] = {}
    for item in _items(value):
        row = _record(item)
        index = _int(row.get(key), minimum)
        if index is not None:
            records[index] = row
    return dict(sorted(records.items()))


def _svg(name: str, title: str, height: int, marks: Sequence[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" id="{name}" viewBox="0 0 900 {height}" '
            f'role="img" aria-labelledby="{name}-title" font-size="14" fill="#14253a">'
            f'<title id="{name}-title">{escape(title)}</title>'
            '<rect width="100%" height="100%" fill="white"/>'
            f'{"".join(marks)}</svg>')


def _method_svg() -> str:
    marks = []
    for index, label in enumerate(_FLOW):
        y = 8 + index * 51
        if index:
            marks.append(f'<path d="M450 {y - 14}v10m-4 -4 4 4 4 -4" stroke="#64748b" '
                         'fill="none"/>')
        marks.extend((f'<rect x="20" y="{y}" width="860" height="36" rx="6" fill="#eff6ff"/>',
                      f'<text x="450" y="{y + 23}" text-anchor="middle">{escape(label)}</text>'))
    return _svg('method-flow', '回放方法', 206, marks)


def _step_svg(panels: dict[str, list[_Mark]], arms: Sequence[str], end: int) -> str:
    left, right = 96, 864
    ticks = sorted({end * tick // 4 for tick in range(5)})

    def x(step: int) -> float:
        return left + (step / end if end else 0.) * (right - left)

    def marker(arm: str, color: str) -> str:
        index = arms.index(arm)
        fill = color if not index else 'none'
        return f'r="{3 if not index else index + 4}" fill="{fill}" stroke="{color}"'

    marks: list[str] = []
    for index, arm in enumerate(arms):
        at = left + index * 190
        marks.extend((f'<circle cx="{at}" cy="22" {marker(arm, "#334155")}/>',
                      f'<text x="{at + 12}" y="27">{escape(arm)}</text>'))
    if not any(panels.values()):
        marks.append('<text x="450" y="48" text-anchor="middle">未保存可绘制的观测</text>')

    for index, (panel, title, series) in enumerate(_PANELS):
        start = 62 + index * 150
        top, bottom = start + 39, start + 126
        points = panels.get(panel, [])
        ceiling = (1 if panel == 'layer1-gates' else
                   max((point.value for point in points), default=0) or 1)
        marks.extend((f'<g data-panel="{panel}">',
                      f'<text x="{left}" y="{start}" font-weight="bold">{title}</text>'))
        for series_index, label in enumerate(series):
            at = left + series_index * 94
            color = _COLORS[series_index]
            marks.extend((f'<rect x="{at}" y="{start + 13}" width="9" height="9" fill="{color}"/>',
                          f'<text x="{at + 15}" y="{start + 22}">{label}</text>'))
        if any(point.short_batch is not None for point in points):
            marks.append(f'<text x="210" y="{start + 22}">橙色外环标示短批</text>')
        if points:
            for fraction in (0., .5, 1.):
                y = bottom - fraction * (bottom - top)
                label = _fmt(ceiling * fraction)
                marks.extend((f'<path d="M{left} {y}H{right}" stroke="#dbe4ee"/>',
                              f'<text x="{left - 8}" y="{y + 5}" text-anchor="end">{label}</text>'))
        else:
            marks.append(f'<text x="{(left + right) / 2}" y="{(top + bottom) / 2}" '
                         'text-anchor="middle">该指标未保存可绘制的值</text>')
        for step in ticks:
            marks.append(f'<path d="M{x(step):.3f} {top}V{bottom}" stroke="#dbe4ee"/>')
        for arm, label, step, value, short_batch in points:
            cx = x(step)
            y = bottom - value / ceiling * (bottom - top)
            color = _COLORS[series.index(label)]
            detail = f'{arm} · {label} · {_fmt(step)} 步 · {value}'
            flag = ''
            if short_batch is not None:
                rows, full_batch_rows = short_batch
                detail += f' · 短批 {_fmt(rows)} / {_fmt(full_batch_rows)} 行'
                flag = ' data-short-batch="true"'
                marks.append('<g aria-hidden="true" pointer-events="none">'
                             f'<circle cx="{cx:.3f}" cy="{y:.3f}" r="8" fill="none" '
                             'stroke="#b45309" stroke-width="2"/></g>')
            marks.append(f'<circle cx="{cx:.3f}" cy="{y:.3f}" {marker(arm, color)} '
                         f'data-arm="{escape(arm)}" data-series="{label}" data-step="{step}" '
                         f'data-value="{value}"{flag}><title>{escape(detail)}</title></circle>')
        marks.append('</g>')
    for step in ticks:
        marks.append(f'<text x="{x(step):.3f}" y="658" text-anchor="middle">{_fmt(step)}</text>')
    marks.append('<text x="480" y="686" text-anchor="middle">已完成优化器更新数（线性）</text>')
    return _svg('step-aligned', '按已完成优化器更新数对齐的 TRAIN 观测', 702, marks)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Return the RunStore report trio for either partial or complete saved evidence."""
    run_id = _public(saved.get('run_id'))
    expected_ref = f'data/{run_id}/run.json' if run_id else None
    run_ref = expected_ref if saved.get('run_ref') == expected_ref else None
    run_sha = _public(saved.get('run_sha256'), _SHA256)
    # RunStore.write_report_files checks these four fields exactly. The referenced
    # run binds the full source inventory, which is listed in the two documents.
    source = {'schema': 1, 'run_id': run_id, 'run_ref': run_ref, 'run_sha256': run_sha}
    summary = _record(saved.get('summary'))
    recipe = _record(saved.get('recipe'))
    counts = _record(saved.get('counts'))
    arms = {name: _record(arm) for name, arm in _record(summary.get('arms')).items()
            if _public(name) is not None}
    window_rows = _int(recipe.get('window_rows'), 1)
    batch_size = _int(recipe.get('batch_size'), 1)
    epochs = _int(recipe.get('epochs'), 1)
    window_steps = ((window_rows + batch_size - 1) // batch_size
                    if window_rows is not None and batch_size is not None else None)
    planned_steps = _int(recipe.get('updates_per_fit'), 1)
    if planned_steps is None and epochs is not None and window_steps is not None:
        planned_steps = epochs * window_steps
    end = planned_steps or 0
    panels: dict[str, list[_Mark]] = {panel: [] for panel, _, _ in _PANELS}
    probe_counts: list[Row] = []
    arm_rows: list[tuple[str, list[Row], list[Row]]] = []

    for name, arm in arms.items():
        trace = _indexed(arm.get('trace'), 'step')
        row_counts = [_int(row.get('rows'), 1) for row in trace.values()]
        total_rows = (sum(count for count in row_counts if count is not None)
                      if None not in row_counts else None)
        saved_trace = isinstance(arm.get('trace'), list)
        probe_counts.append((name, _fmt(len(trace) if saved_trace else None),
                             _fmt(total_rows if saved_trace else None)))
        probes: list[Row] = []
        for step, row in trace.items():
            end = max(end, step)
            gates = _record(row.get('gates'))
            layer = _at(gates.get('layers'), 1)
            means = tuple(_number(_record(layer.get(gate)).get('mean'), unit=True)
                          for gate in ('i', 'o'))
            values = (
                means,
                (_number(row.get('native_hidden_grad_rms')),),
                tuple(_number(_at(row.get('groups'), g).get('weight_rms')) for g in range(4)),
            )
            probe_rows = _int(row.get('rows'))
            short_batch = (probe_rows, batch_size) if (
                probe_rows is not None and batch_size is not None and 0 < probe_rows < batch_size
            ) else None
            for (panel, _, series), metrics in zip(_PANELS[:3], values, strict=True):
                batch_annotation = short_batch if panel == 'native-hidden-grad' else None
                panels[panel].extend(_Mark(name, label, step, value, batch_annotation)
                                     for label, value in zip(series, metrics, strict=True)
                                     if value is not None)
            errors = _record(gates.get('native_max_abs_error'))
            max_errors = (_fmt(_number(errors.get(key))) for key in ('output', 'hidden', 'cell'))
            probes.append((_fmt(step), _fmt(probe_rows),
                           *(_fmt(value) for metrics in values for value in metrics), *max_errors))

        train = _indexed(arm.get('train'), 'epoch', 1)
        grouped = _indexed(arm.get('group_train'), 'epoch', 1)
        windows: list[Row] = []
        for epoch in sorted(train.keys() | grouped.keys()):
            overall, group_row = train.get(epoch, {}), grouped.get(epoch, {})
            window_end = _int(overall.get('step'), 1)
            rows = _int(group_row.get('rows'))
            if (window_end is None and rows is not None and rows == window_rows
                    and window_steps is not None and (epochs is None or epoch <= epochs)):
                window_end = epoch * window_steps
            if window_end is not None:
                end = max(end, window_end)
            cells = []
            for index, label in enumerate(_GROUPS):
                group = _at(group_row.get('groups'), index)
                bce = _number(group.get('bce'))
                if bce is not None and window_end is not None:
                    panels['train-group-bce'].append(_Mark(name, label, window_end, bce))
                bce_cell = _fmt(bce)
                hits, bits = _int(group.get('correct_bits')), _int(group.get('bits'))
                if hits is not None or bits is not None:
                    bce_cell += f' · {_fmt(hits)}/{_fmt(bits)}'
                cells.append(bce_cell)
            windows.append((_fmt(epoch), _fmt(window_end), _fmt(rows),
                            _fmt(_number(overall.get('train_bce'))), *cells))
        arm_rows.append((name, probes, windows))

    markdown = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def heading(label: str, level: int = 2) -> None:
        markdown.extend((f'{"#" * level} {label}', ''))
        page.append(f'<h{level}>{escape(label)}</h{level}>')

    def text(value: str) -> None:
        markdown.extend((value, ''))
        page.append(f'<p>{escape(value)}</p>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        for row in (columns, ('---',) * len(columns), *rows):
            markdown.append('| ' + ' | '.join(row) + ' |')
        markdown.append('')
        head = ''.join(f'<th scope="col">{escape(cell)}</th>' for cell in columns)
        body = ''.join('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in row) + '</tr>'
                       for row in rows)
        page.append(f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
                    f'<tbody>{body}</tbody></table></div>')

    def figure(name: str, caption: str, svg: str) -> None:
        markdown.extend((f'[{caption}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}'
                    f'<figcaption>{escape(caption)}</figcaption></figure>')

    heading('状态与保存计量')
    fields = (('状态', saved.get('status')), ('阶段', summary.get('phase')),
              ('原因', summary.get('reason')), ('轨迹复核', summary.get('trajectory_status')))
    table(('记录', '值'), [(label, _public(value) or _MISSING) for label, value in fields])
    table(('原生运行计量', '尝试', '完成'), _counter_rows(counts, _COUNTERS))
    native_keys = {f'{phase}_{key}' for key, _ in _COUNTERS for phase in ('attempted', 'completed')}
    extra = [(key, _fmt(number)) for key, value in sorted(counts.items())
             if key not in native_keys and _public(key) is not None
             and (number := _number(value)) is not None]
    if extra:
        table(('其他保存计量', '值'), extra)
    preflight = _record(summary.get('preflight'))
    if preflight:
        status = _public(preflight.get('status')) or _MISSING
        text(f'人工确定性门禁保存状态为 {status}。')
        table(('人工门禁计量', '尝试', '完成'), _counter_rows(preflight, (
            ('optimizer_updates', '人工门禁优化器更新'), ('forward_rows', '人工门禁前向行'),
        )))
    planned = (
        ('每臂计划更新', planned_steps),
        ('每臂计划 TRAIN 呈现', _int(recipe.get('train_presentations_per_fit'))),
        ('每臂计划探针批次', _int(recipe.get('probe_batches'))),
        ('每臂计划探针行', _int(recipe.get('probe_rows'))),
    )
    if any(value is not None for _, value in planned):
        table(('配方计划', '值'), [(label, _fmt(value)) for label, value in planned])
    if probe_counts:
        table(('训练臂', '已保存探针批次', '已保存探针行'), probe_counts)
        progress = []
        for name, arm in arms.items():
            reloaded = arm.get('best_reloaded')
            progress.append((name, _fmt(_int(arm.get('epochs_completed'))),
                             '是' if reloaded is True else '否' if reloaded is False else _MISSING))
        table(('训练臂', '已完成窗口', '末权重严格回读'), progress)
    else:
        text('未保存训练臂记录。')
    text('重建探针行取自保存的批次观测。原生前向行与重建探针行分别计量。'
         '部分回执的运行计数可能比已持久保存的观测更新。')

    heading('方法')
    for index, line in enumerate(_FLOW, 1):
        markdown.append(f'{index}. {line}')
    markdown.append('')
    figure('method-flow', '原生训练与门值探针流程', _method_svg())
    text('Layer 1 指末块从 0 开始编号的第二层。读出权重和分组 BCE 均按 MSB0 位编号模 4 分组。'
         '回放的时间顺序只支持描述性比较。因果判断需要干预实验。')

    heading('按更新步对齐的 TRAIN 观测')
    text('前三图取选定 TRAIN 批。探针 step 表示该批更新前已经完成的更新数，0 表示初始化。'
         '第四图取窗口内各批的在线 TRAIN 汇总，标在窗口末次更新完成时。'
         '窗口步优先取保存的 train.step，完整分组窗口也可按配方批大小换算。'
         '横轴覆盖配方计划和可定位的保存记录。每个标记代表一个保存值，缺少步或指标时留空。')
    text('原生隐藏梯度和分组隐藏梯度贡献均基于均值 BCE，分母随批行数变化。'
         '若未归约的逐行梯度相同，仅分母就会使短批相对满批放大，比例为满批行数 / 短批行数。'
         '图表保留保存的原始值。满批与短批之间的变化本身不足以说明训练动态改变。')
    figure('step-aligned', '同一更新步轴上的门值、隐藏梯度、读出权重与分组 BCE',
           _step_svg(panels, tuple(arms), end))
    if not any(panels.values()):
        text('未保存可绘制的观测。')
    for arm_name, probes, windows in arm_rows:
        heading(arm_name, 3)
        if probes:
            table(('更新前步', '批行数', 'Layer 1 i 均值', 'Layer 1 o 均值', '原生隐藏梯度 RMS',
                   *(f'{group} 权重 RMS' for group in _GROUPS),
                   '输出最大绝对误差', '隐藏最大绝对误差', '细胞最大绝对误差'), probes)
        if windows:
            text('在线 TRAIN 窗口记录。分组单元格给出 BCE 与正确位数 / 总位数。')
            table(('窗口', '窗口末步', 'TRAIN 行数', '整体 BCE', *_GROUPS), windows)
        if not probes and not windows:
            text('未保存该臂的探针或窗口记录。')

    heading('来源')
    identity = [('运行', run_id or _MISSING), ('保存记录', run_ref or _MISSING),
                ('run.json SHA-256', run_sha or _MISSING), ('设计父批发布', _PARENT_RELEASE)]
    for label, metadata in (('配方', recipe), ('摘要', summary),
                            ('配方元数据', _record(recipe.get('metadata'))),
                            ('摘要元数据', _record(summary.get('metadata')))):
        for key in ('parent_release', 'parent_commit', 'parent_revision', 'parent_run_id',
                    'parent_run_sha256'):
            value = _public(metadata.get(key))
            if value is not None:
                identity.append((f'{label} {key}', value))
    table(('标识', '值'), identity)
    inventory = [(name, digest) for name, value in sorted(_record(saved.get('source')).items())
                 if _public(name, _SOURCE_PATH) is not None
                 and (digest := _public(value, _SHA256)) is not None]
    if inventory:
        table(('保存的源码文件', 'SHA-256'), inventory)
    markdown.extend(('[source.json](source.json)', ''))
    page.append('<p><a href="source.json">source.json</a></p></main></body></html>')
    return {'report.md': '\n'.join(markdown).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': (json.dumps(source, sort_keys=True) + '\n').encode()}
