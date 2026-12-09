"""Render the terminal cross-structure report from saved public aggregates only."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import cast

from . import config, score

_TITLE = '五算法第三轮真状态配对 · C7 与 C10'
_NAMES = dict(zip(config.CIPHERS, ('SIMON64/128', 'SKINNY-64/64', 'SIMECK64/128',
                                   'SPECK64/128', 'CHAM64/128 原版'), strict=True))
_FLOW = (
    '公开 KAT 核对算法版本与状态续算。每算法使用一把固定合成钥。',
    '在第三轮结束处抽取真状态锚点。正类用固定异或差分，负类排除零掩码和正类掩码。',
    '同一算法共享有序的状态对与类别。C7 续算第 4–7 轮，C10 续算第 4–10 轮。',
    '每臂只接收两个 64 位输出块的拼接。WordResNet(2) 输出一个按对分类 logit。',
    '两臂独立从头拟合，初值和批序一致。FP32 RMSprop，batch 256，固定第 20 轮。',
    '严格回读两份 e20 权重并完成 DEV 后，才领取同一算法的共享 TEST 并做配对比较。',
)
_HISTORY = ('PRESENT-80 的 C7/C10 真状态配对属于 Shared-M 历史参照'
            '（innovation2-present-r3-state-pair-r10-20261209）。'
            '本次同一算法内的配对比较使用 WordResNet，两臂共享该算法的面板。')
_SCOPE = ('结论限于各算法的固定合成钥、公开差分、模型和训练预算。'
          '各算法的结果分别解释，区间只涵盖固定条件下的 TEST 抽样变异。')
_INTERVAL = ('均衡分类的无信息参照是准确率 50%，常数概率 0.5 的 BCE 为 ln 2。'
             '双侧 Hoeffding–Bonferroni 同时 95% 区间族预定为 15 项'
             '（10 项准确率和 5 项 C10 − C7）。'
             '准确率区间下界高于 50% 支持分类优势，配对差区间上界低于 0 支持准确率下降。')
_COLORS = ('#246592', '#a64c26', '#477834', '#80589a', '#894265')
_ROUNDS = ('c7', 'c10')
_ROUND_NAMES = {'c7': 'C7', 'c10': 'C10'}
_COUNTER_PHASES = ('attempted', 'completed')
_SHA = re.compile(r'[0-9a-f]{64}')
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_SOURCE_PATH = re.compile(r'(?:[A-Za-z_][A-Za-z0-9_-]*/)*[A-Za-z_][A-Za-z0-9_-]*\.[a-z]+')
_PHASES = frozenset(('ADMISSION', 'DEVICE', 'RUNTIME', 'KAT', 'PANELS', 'TRAIN_PANEL', 'DEV_PANEL',
                     'TEST_PANEL', 'FIT', 'TRAIN', 'FINAL_SAVE', 'BEST_RELOAD', 'DEV', 'TEST',
                     'TEST_READBACK', 'CIPHER_COMPLETE', 'ACCOUNTING', 'COMPLETE'))
_RESOURCES = {'wall_elapsed_seconds': config.WALL_SECONDS,
              'cpu_elapsed_seconds': config.CPU_SECONDS, 'rss_bytes': config.RSS_BYTES}
_REPORT_SOURCE = 'plugins/cipher_lab_plugins/direct_block/cross_structure_state_pair/report.py'

Record = dict[str, object]
Row = tuple[str, ...]
Curve = list[tuple[int, float]]


def _require(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(f'invalid saved {field}')


def _record(value: object) -> Record:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ValueError('invalid saved mapping')
    return cast(Record, value)


def _int(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError('invalid saved counter')
    return value


def _number(value: object) -> float:
    if type(value) is not float and type(value) is not int:
        raise ValueError('invalid saved number')
    if value < 0 or (type(value) is int and value.bit_length() > 1023):
        raise ValueError('invalid saved number')
    number = float(value)
    _require(isfinite(number), 'number')
    return number


def _digest(value: object) -> str:
    if type(value) is not str or _SHA.fullmatch(value) is None:
        raise ValueError('invalid saved SHA-256')
    return value


def _same(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same(actual[key], item) for key, item in expected.items())
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same(left, right) for left, right in zip(actual, expected, strict=True))
    return bool(actual == expected)


def _binding(saved: Record) -> Record:
    ref = f'data/{config.RUN_ID}/run.json'
    _require(_int(saved.get('schema')) == 2 and saved.get('run_id') == config.RUN_ID
             and saved.get('run_ref') == ref, 'terminal reference')
    _require(_same(saved.get('recipe'), config.recipe()), 'recipe')
    sources = _record(saved.get('source'))
    _require(_REPORT_SOURCE in sources and all(_SOURCE_PATH.fullmatch(key) for key in sources),
             'source inventory')
    for entry in sources.values():
        _digest(entry)
    _require(not _record(saved.get('payloads')), 'payloads')
    return {'schema': 1, 'run_id': config.RUN_ID, 'run_ref': ref,
            'run_sha256': _digest(saved.get('run_sha256'))}


def _ledger(value: object, caps: dict[str, int], *, counts: bool = False,
            succeeded: bool = False) -> dict[str, int]:
    recorded = _record(value)
    fields = {f'{phase}_{unit}' for phase in _COUNTER_PHASES for unit in caps}
    optional = set(_RESOURCES) if counts else set()
    _require(fields <= recorded.keys() <= fields | optional, 'ledger shape')
    result = {field: _int(recorded[field]) for field in fields}
    for unit, cap in caps.items():
        _require(result[f'completed_{unit}'] <= result[f'attempted_{unit}'] <= cap, f'{unit} cap')
    for field in optional & recorded.keys():
        if field == 'rss_bytes' and recorded[field] is None and not succeeded:
            continue
        actual = _int(recorded[field]) if field == 'rss_bytes' else _number(recorded[field])
        _require(not succeeded or actual <= _RESOURCES[field], f'{field} cap')
    return result


def _panel(value: object, *, complete: bool) -> Record:
    audit = _record(value)
    sizes = _record(audit.get('split_rows'))
    splits = tuple(config.SPLIT_ROWS)
    _require(len(sizes) <= len(splits) and set(sizes) == set(splits[:len(sizes)])
             and (not complete or len(sizes) == len(splits)), 'panel splits')
    digests = {'state_pair_sha256', 'label_sha256'}
    _require(audit.keys() == sizes.keys() | {'rows', 'split_rows'} | digests
             and _int(audit.get('rows')) == sum(config.SPLIT_ROWS[split] for split in sizes),
             'panel totals')
    for key in ('state_pair_sha256', 'label_sha256'):
        _digest(audit.get(key))
    for split, size in sizes.items():
        rows = config.SPLIT_ROWS[split]
        entry = _record(audit.get(split))
        _require(_int(size) == rows and _int(entry.get('rows')) == rows
                 and entry.keys() == {'rows', 'state_pair_sha256', 'label_sha256',
                                     'output_sha256', 'coverage'}, 'panel split')
        outputs = _record(entry.get('output_sha256'))
        admitted = set(_ROUNDS) if complete or split != splits[len(sizes) - 1] else None
        _require(outputs.keys() <= set(_ROUNDS) and (admitted is None or outputs.keys() == admitted)
                 and ('c10' not in outputs or 'c7' in outputs), 'panel output slots')
        for digest in (*outputs.values(), *(entry[key] for key in digests)):
            _digest(digest)
        coverage = _record(entry.get('coverage'))
        rejects = {'prior_endpoint_rejections', 'mask_rejections',
                   'within_split_endpoint_rejections'}
        _require(coverage.keys() == rejects | {'positive_rows', 'negative_rows', 'candidate_rows'},
                 'panel coverage shape')
        rejected = sum(_int(coverage[key]) for key in rejects)
        _require(_int(coverage['positive_rows']) == _int(coverage['negative_rows']) == rows // 2
                 and _int(coverage['candidate_rows']) == rows + rejected and rejected <= 8192
                 and (split != 'test' or coverage['within_split_endpoint_rejections'] == 0),
                 'panel coverage')
    return audit


def _archives(value: object) -> dict[str, str]:
    refs = _record(value)
    slots = {f'model/{slot}.pt': slot for slot in config.SLOTS}
    _require(refs.keys() <= slots.keys(), 'checkpoint slot')
    digests: dict[str, str] = {}
    for ref, metadata in refs.items():
        entry = _record(metadata)
        _require(entry.keys() == {'kind', 'bytes', 'sha256'} and entry['kind'] == 'model'
                 and 0 < _int(entry['bytes']) <= config.CHECKPOINT_BYTES, 'checkpoint metadata')
        digests[slots[ref]] = _digest(entry['sha256'])
    return digests


def _arm(slot: str, value: object, digest: str | None, *, complete: bool) -> Curve:
    arm = _record(value)
    identity = {'checkpoint_identity': f'{config.METHOD}/{slot}/e{config.EPOCHS}',
                'parameters': config.PARAMETERS, 'trainable_parameters': config.PARAMETERS,
                'input_bits': config.INPUT_BITS}
    lifecycle = {'train', 'epochs_completed', 'selected', 'best_reloaded', 'dev'}
    _require(arm.keys() <= identity.keys() | lifecycle, 'fit shape')
    _require(all(_same(arm.get(key), item) for key, item in identity.items())
             if complete or identity.keys() & arm.keys() else True, 'fit identity')
    train = arm.get('train', [])
    epochs = _int(arm.get('epochs_completed', 0))
    _require(type(train) is list and len(train) == epochs <= config.EPOCHS, 'training epochs')
    steps = config.steps_per_fit() // config.EPOCHS
    points: Curve = []
    for epoch, entry in enumerate(cast(list[object], train), 1):
        point = _record(entry)
        _require(point.keys() == {'epoch', 'step', 'train_bce'}
                 and _int(point['epoch']) == epoch and _int(point['step']) == epoch * steps,
                 'training curve')
        points.append((epoch, _number(point['train_bce'])))
    selected = arm.get('selected')
    if complete or 'selected' in arm:
        _require(epochs == config.EPOCHS and digest is not None and _same(selected, {
            **_record(cast(list[object], train)[-1]), 'ref': f'model/{slot}.pt', 'sha256': digest,
        }), 'selected e20 checkpoint')
    if complete or 'best_reloaded' in arm or 'dev' in arm:
        _require(arm.get('best_reloaded') is True and selected is not None, 'checkpoint reload')
    if complete or 'dev' in arm:
        _require(score.valid_metrics(arm.get('dev'), config.SPLIT_ROWS['dev']), 'DEV aggregate')
    return points


def _account(counts: dict[str, int], work: dict[str, int], minimum: dict[str, int],
             *, exact: bool, fallback: bool) -> None:
    for phase in _COUNTER_PHASES:
        def observed(unit: str) -> int:
            return work[f'{phase}_{unit}']

        for unit, floor in minimum.items():
            if not fallback:
                actual = observed(unit)
                _require(actual == floor if exact else actual >= floor, f'{unit} work')
        categories = {
            'forward_rows': ('train_presentations', 'dev_forward_pairs', 'test_forward_pairs'),
            'real_blocks': ('suffix_endpoints', 'kat_blocks'),
        }
        for unit, units in categories.items():
            expected = sum(minimum[name] if fallback else observed(name) for name in units)
            actual = counts[f'{phase}_{unit}']
            _require(actual >= expected if fallback else actual == expected, f'{unit} accounting')
        updates = minimum['fits'] * config.steps_per_fit()
        actual_updates = counts[f'{phase}_optimizer_updates']
        _require(actual_updates == updates if exact else actual_updates >= updates,
                 'update accounting')


def _status(saved: Record, summary: Record, completed: tuple[str, ...]) -> tuple[str, str, bool]:
    status, reason = saved.get('status'), summary.get('reason')
    if type(status) is not str or status not in ('SUCCEEDED', 'FAILED', 'STOPPED'):
        raise ValueError('invalid saved terminal status')
    if type(reason) is not str or _TOKEN.fullmatch(reason) is None:
        raise ValueError('invalid saved terminal reason')
    phase = summary.get('phase')
    fallback = status == 'FAILED' and summary.keys() <= {'reason', 'ciphers'}
    if fallback:
        return status, f'{status} / {reason}', True
    _require(summary.get('method') == config.METHOD and summary.get('run_id') == config.RUN_ID
             and _int(summary.get('retry_count')) == _int(summary.get('dev_selections')) == 0
             and type(phase) is str and phase in _PHASES, 'summary identity')
    active, slot, panel = (summary.get(f'active_{name}') for name in ('cipher', 'slot', 'panel'))
    eligible = config.CIPHERS[max(0, len(completed) - 1):len(completed) + 1]
    _require((active is None or active in eligible)
             and (slot is None or slot in tuple(f'{active}-{arm}' for arm in _ROUNDS))
             and (panel is None or (type(panel) is str and panel in config.SPLIT_ROWS))
             and type(summary.get('test_admitted')) is bool, 'active scope')
    if status == 'SUCCEEDED':
        _require(completed == config.CIPHERS and (phase, reason) == ('COMPLETE', 'COMPLETE')
                 and active is slot is panel is None and summary['test_admitted'] is True,
                 'completion status')
    else:
        _require(reason != 'COMPLETE', 'failure reason')
    return status, f'{status} / {phase} / {reason}', False


def _completed(summary: Record, commits: Record, archives: dict[str, str], *, exact: bool,
               fallback: bool) -> tuple[dict[str, Record], dict[str, Curve], dict[str, int]]:
    ciphers = tuple(cipher for cipher in config.CIPHERS if cipher in commits)
    arms = {} if fallback else _record(summary.get('arms'))
    panels = {} if fallback else _record(summary.get('panel_audit'))
    kat = {} if fallback else _record(summary.get('kat'))
    allowed = config.CIPHERS[:len(ciphers) + (not exact)]
    allowed_slots = {f'{cipher}-{arm}' for cipher in allowed for arm in _ROUNDS}
    finished_slots = {f'{cipher}-{arm}' for cipher in ciphers for arm in _ROUNDS}
    _require(arms.keys() <= allowed_slots and archives.keys() <= allowed_slots
             and panels.keys() <= set(allowed) and kat.keys() <= set(allowed)
             and finished_slots <= archives.keys(), 'algorithm slots')
    for cipher, audit in panels.items():
        _panel(audit, complete=cipher in commits)
    receipts: dict[str, int] = {}
    for cipher, entry in kat.items():
        receipt = _record(entry)
        expected = _int(receipt.get('expected_blocks'))
        verified = receipt.get('verified_blocks')
        _require(receipt.keys() == {'expected_blocks', 'verified_blocks'}
                 and 0 < expected <= config.KAT_BLOCK_LIMIT, 'KAT receipt')
        if cipher in commits or verified is not None:
            _require(_int(verified) == expected, 'verified KAT blocks')
            receipts[cipher] = expected
    results: dict[str, Record] = {}
    for cipher in ciphers:
        entry = _record(commits[cipher])
        _require(entry.keys() == {'panel_audit', 'test'}, 'committed algorithm')
        audit = _panel(entry['panel_audit'], complete=True)
        _require(fallback or (_same(audit, panels.get(cipher)) and cipher in receipts),
                 'committed panel and KAT binding')
        _require(score.valid_test(entry['test'], config.SPLIT_ROWS['test']), 'TEST aggregate')
        results[cipher] = _record(entry['test'])
    _require(fallback or finished_slots <= arms.keys(), 'committed fit evidence')
    curves = {slot: _arm(slot, arms[slot], archives.get(slot), complete=slot in finished_slots)
              for slot in config.SLOTS if slot in arms}
    minimum = {unit: (cap // len(config.CIPHERS)) * len(ciphers)
               for unit, cap in config.work_caps().items()}
    minimum['kat_blocks'] = sum(receipts.values())
    return results, curves, minimum


def _svg(name: str, title: str, height: int, marks: list[str]) -> str:
    return (f'<svg id="{name}" viewBox="0 0 900 {height}" xmlns="http://www.w3.org/2000/svg" '
            f'role="img" aria-label="{title}"><title>{title}</title>{"".join(marks)}</svg>')


def _flow_svg() -> str:
    marks: list[str] = []
    for index, line in enumerate(_FLOW):
        y = 8 + 54 * index
        if index:
            marks.append(f'<path d="M450 {y - 14}v11m-4 -4 4 4 4 -4" fill="none" stroke="#456"/>')
        marks.append(f'<rect x="4" y="{y}" width="892" height="38" rx="7" fill="#eaf1f8"/>'
                     f'<text x="20" y="{y + 24}">{escape(line)}</text>')
    return _svg('method-flow', '方法与门禁流程', len(_FLOW) * 54, marks)


def _test_svg(results: dict[str, Record]) -> str:
    left, width = 195, 500
    marks = [f'<text x="{left}" y="24">TEST 准确率</text>',
             f'<text x="{left + width // 2}" y="24" text-anchor="middle">50% 参照</text>',
             f'<text x="{left + width}" y="24" text-anchor="end">100%</text>']
    bottom = 42 + len(results) * 72
    for index, (cipher, outcome) in enumerate(results.items()):
        y = 42 + 72 * index
        marks.append(f'<text x="8" y="{y + 28}">{_NAMES[cipher]}</text>')
        for i, arm in enumerate(_ROUNDS):
            y0 = y + 26 * i
            metric = _record(_record(outcome['arms'])[arm])
            interval = _record(_record(outcome['accuracy_intervals'])[arm])
            value = _number(metric['accuracy'])
            lo, hi = (_number(interval[key]) for key in ('ci_lo', 'ci_hi'))
            xlo, xhi = left + width * lo, left + width * hi
            label = _ROUND_NAMES[arm]
            tooltip = f'{_NAMES[cipher]} {label} · {value:.4%} [{lo:.4%}, {hi:.4%}]'
            marks.append(f'<g data-series="{cipher}-{arm}"><title>{tooltip}</title>'
                         f'<text x="{left - 13}" y="{y0 + 13}" text-anchor="end">{label}</text>'
                         f'<rect x="{left}" y="{y0}" width="{width * value:.3f}" height="17" '
                         f'fill="{_COLORS[i]}"/><path d="M{xlo:.3f} {y0 + 8}H{xhi:.3f}'
                         f'M{xlo:.3f} {y0 + 3}v10M{xhi:.3f} {y0 + 3}v10" stroke="#151d28" '
                         f'stroke-width="2"/><text x="{left + width + 12}" y="{y0 + 13}">'
                         f'{value:.4%} [{lo:.4%}, {hi:.4%}]</text></g>')
    marks.append(f'<line x1="{left + width // 2}" x2="{left + width // 2}" y1="36" '
                 f'y2="{bottom - 18}" stroke="#172334" stroke-dasharray="4 4"/>')
    return _svg('test-results', 'TEST 准确率及同时区间', bottom, marks)


def _curve_svg(curves: dict[str, Curve]) -> str:
    upper = max(.01, *(bce for points in curves.values() for _, bce in points))
    marks = ['<text x="60" y="20">TRAIN BCE</text>',
             '<path d="M60 32V236H652" stroke="#456" fill="none"/>',
             f'<text x="60" y="259">1</text><text x="625" y="259">{config.EPOCHS} epoch</text>']
    for scale in (0., .25, .5, .75, 1.):
        y = 236 - 200 * scale
        marks.append(f'<path d="M60 {y:.1f}H647" stroke="#dae2eb"/>'
                     f'<text x="55" y="{y + 5:.1f}" text-anchor="end">{upper * scale:.3g}</text>')
    for index, (slot, points) in enumerate(curves.items()):
        cipher, arm = slot.split('-')
        color = _COLORS[config.CIPHERS.index(cipher)]
        coords = [(60 + (epoch - 1) * 592 / (config.EPOCHS - 1), 236 - 200 * (bce / upper))
                  for epoch, bce in points]
        polyline = ' '.join(f'{x:.3f},{y:.3f}' for x, y in coords)
        dash = ' stroke-dasharray="5 4"' if arm == 'c10' else ''
        marks.append(f'<polyline points="{polyline}" fill="none" stroke="{color}" '
                     f'stroke-width="2"{dash}/>'
                     f'<text x="675" y="{40 + 20 * index}" fill="{color}">{slot}</text>')
        for (x, y), (epoch, bce) in zip(coords, points, strict=True):
            marks.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="2.7" fill="{color}">'
                         f'<title>{slot} · epoch {epoch} · BCE {bce:.8g}</title></circle>')
    return _svg('train-curves', '保存的 TRAIN BCE 曲线（C7 实线，C10 虚线）', 278, marks)


class _Page:
    def __init__(self) -> None:
        self.md = [f'# {_TITLE}', '']
        self.html = [f'<h1>{_TITLE}</h1>']

    def heading(self, text: str) -> None:
        self.md.extend((f'## {text}', ''))
        self.html.append(f'<h2>{escape(text)}</h2>')

    def text(self, text: str) -> None:
        self.md.extend((text, ''))
        self.html.append(f'<p>{escape(text)}</p>')

    def graph(self, name: str, label: str, svg: str) -> None:
        self.md.extend((f'[{label}](index.html#{name})', ''))
        self.html.append(f'<figure class="scroll">{svg}'
                         f'<figcaption>{escape(label)}</figcaption></figure>')

    def table(self, columns: Row, rows: Sequence[Row]) -> None:
        self.md.extend(('| ' + ' | '.join(row) + ' |')
                       for row in (columns, ('---',) * len(columns), *rows))
        self.md.append('')
        header = ''.join(f'<th scope="col">{escape(item)}</th>' for item in columns)
        body = ''.join(f'<tr><th scope="row">{escape(label)}</th>' + ''.join(
            f'<td>{escape(item)}</td>' for item in rest) + '</tr>' for label, *rest in rows)
        self.html.append(f'<div class="scroll"><table><thead><tr>{header}</tr></thead>'
                         f'<tbody>{body}</tbody></table></div>')

    def files(self, source: Record) -> dict[str, bytes]:
        html = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                f'<title>{_TITLE}</title><style>body{{margin:auto;max-width:1080px;'
                'padding:1.2rem;font:16px/1.6 system-ui;color:#182637}'
                '.scroll{overflow-x:auto}figure{margin:0 0 1em}svg{width:100%;min-width:720px}'
                'table{border-collapse:collapse;font-variant-numeric:tabular-nums}'
                'td,th{border-bottom:1px solid #d8e0eb;padding:.35em .6em;text-align:left}'
                'thead{background:#edf2f7}p{overflow-wrap:anywhere}</style><main>'
                + '\n'.join(self.html) + '</main></html>\n')
        binding = json.dumps(source, sort_keys=True, indent=2) + '\n'
        return {'report.md': '\n'.join(self.md).encode('utf-8'), 'index.html': html.encode('utf-8'),
                'source.json': binding.encode('utf-8')}


def _results(page: _Page, results: dict[str, Record]) -> None:
    page.heading('共享 TEST 分类结果')
    page.text(_INTERVAL)
    if results:
        page.graph('test-results', 'TEST 准确率及同时区间', _test_svg(results))
    accuracies: list[Row] = []
    contrasts: list[Row] = []
    for cipher, outcome in results.items():
        flags = _record(outcome['decision'])
        advantage = _record(flags['accuracy_advantage_supported'])
        for arm in _ROUNDS:
            metrics = _record(_record(outcome['arms'])[arm])
            interval = _record(_record(outcome['accuracy_intervals'])[arm])
            lo, hi = (_number(interval[key]) for key in ('ci_lo', 'ci_hi'))
            accuracies.append((_NAMES[cipher], _ROUND_NAMES[arm],
                               f"{_int(metrics['correct']):,}/{_int(metrics['rows']):,}",
                               f"{_number(metrics['accuracy']):.4%}", f'[{lo:.4%}, {hi:.4%}]',
                               f"{_number(metrics['bce']):.8g}",
                               f"{_number(metrics['positive_recall']):.4%}",
                               f"{_number(metrics['negative_recall']):.4%}",
                               '支持' if advantage[arm] is True else '未获支持'))
        paired = _record(outcome['paired'])
        delta, low, high = (cast(float, paired[key]) * 100
                            for key in ('difference', 'ci_lo', 'ci_hi'))
        counts = tuple(f'{_int(paired[key]):,}' for key in ('wins', 'losses', 'ties'))
        contrasts.append((_NAMES[cipher], *counts,
                          f'{delta:+.4f}', f'[{low:+.4f}, {high:+.4f}]',
                          '支持' if flags['decline_supported'] is True else '未获支持'))
    if accuracies:
        page.table(('算法', '输出', '正确对/总对', '准确率', '同时区间', 'BCE',
                    '正类召回', '负类召回', '分类优势'), accuracies)
        page.table(('算法', 'C10 胜', 'C10 负', '平', 'C10 − C7（百分点）', '同时区间（百分点）',
                    '准确率下降'), contrasts)
    if len(results) != len(config.CIPHERS):
        page.text('TEST 未提交或未形成完整结果的算法：' + '、'.join(
            _NAMES[cipher] for cipher in config.CIPHERS if cipher not in results) + '。')


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Validate and render a terminal snapshot. The caller verifies its source inventory."""
    source = _binding(saved)
    summary = _record(saved.get('summary'))
    commits = _record(summary.get('ciphers', {}))
    completed = config.CIPHERS[:len(commits)]
    _require(commits.keys() == set(completed), 'ordered committed algorithms')
    status, status_text, fallback = _status(saved, summary, completed)
    exact = status == 'SUCCEEDED'
    archives = _archives(saved.get('artifacts'))
    count_caps = cast(dict[str, int], dict(config.count_caps()))
    counts = _ledger(saved.get('counts'), count_caps, counts=True, succeeded=exact)
    work = {} if fallback else _ledger(summary.get('work'), config.work_caps())
    results, curves, minimum = _completed(summary, commits, archives, exact=exact,
                                          fallback=fallback)
    _account(counts, work, minimum, exact=exact, fallback=fallback)

    page = _Page()
    page.text(status_text)
    page.text(f'保存来源 {source["run_ref"]} · SHA-256 {source["run_sha256"]}')
    page.text(_SCOPE)
    page.heading('方法与历史参照')
    page.graph('method-flow', '方法与门禁流程', _flow_svg())
    for line in _FLOW:
        page.text(line)
    page.text(_HISTORY)
    rows = config.SPLIT_ROWS
    page.text(f'每臂 TRAIN {rows["train"]:,} 对，DEV {rows["dev"]:,} 对，'
              f'TEST {rows["test"]:,} 对。')
    _results(page, results)
    curves = {slot: points for slot, points in curves.items() if points}
    if curves:
        page.heading('已保存的训练曲线')
        page.graph('train-curves', 'TRAIN BCE 曲线（C7 实线，C10 虚线）', _curve_svg(curves))
        train_rows = [(slot, str(len(points)), f'{points[-1][1]:.8g}')
                      for slot, points in curves.items()]
        page.table(('训练槽位', '保存 epoch 数', '末个保存 epoch 的 BCE'), train_rows)
    page.heading('计量与权重来源')
    units = {'optimizer_updates': '优化器更新', 'forward_rows': '分类器前向行',
             'real_blocks': '续算端点及公开门禁块', 'null_words': '空标签',
             'fits': '拟合', 'train_presentations': 'TRAIN 呈现', 'dev_forward_pairs': 'DEV 前向对',
             'test_forward_pairs': 'TEST 前向对', 'suffix_endpoints': '续算端点',
             'kat_blocks': '公开 KAT 块'}
    page.table(('计量项', '尝试', '完成', '上限'), [
        (units[unit], *(f'{ledger[f"{phase}_{unit}"]:,}' for phase in _COUNTER_PHASES), f'{cap:,}')
        for ledger, caps in ((counts, count_caps), (work, config.work_caps()))
        if ledger for unit, cap in caps.items()
    ])
    if archives:
        if fallback:
            page.text('存储失败回退记录保留已提交的 TEST。'
                      '权重摘要取自终态清单，e20 选择与回读记录缺失。')
        page.table(('权重引用', 'SHA-256'), [(f'model/{slot}.pt', archives[slot])
                                          for slot in config.SLOTS if slot in archives])
    return page.files(source)
