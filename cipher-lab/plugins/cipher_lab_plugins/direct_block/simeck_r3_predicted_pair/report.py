"""Render the terminal predicted-pair report from saved public aggregates only."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape
from math import isfinite
from typing import cast

from . import config, score

_TITLE = 'SIMECK 第三轮预测锚点 · d 轮后缀扫描'
_FLOW = (
    '公开 KAT 核对 SIMECK 版本与后缀续算；两把固定合成钥各跑一遍。',
    '固定 SHAKE 明文锚点；真锚点用固定钥实际加密三轮，预测锚点取预测器 raw logits。',
    '预测器输出 64 个 raw logit，按 logit >= 0 判定、MSB0 打包；两臂共享明文、掩码与标签。',
    '每对状态按固定差分构造正负类；续算第 4 到 3+d 轮，d 从 2 到 16 仅取偶数。',
    'plaintext 臂从第零轮直接加密 3+d 轮；shuffled 臂把真锚点按固定 17 位行移位后同上。',
    '分类器只接收两个 64 位输出块；WordResNet(2) 输出一个按对 logit。',
    '每臂独立从头拟合，固定第 20 轮；全部严格回读后才领取同钥 TEST 并配对计分。',
)
_SCOPE_ONE = ('r+d 不是 r+d 轮密码的区分：前 3 轮由学到的替代物承担，'
              '这里只测量"给定 R3 状态锚点后，d 轮后缀还能被区分的长度"。')
_SCOPE_TWO = ('同钥是硬前提：预测器只在训练钥上逼近 R3 置换，锚点钥必须就是预测器训练钥，'
              '本报告的任何数字都不跨钥。')
_SCOPE_THREE = ('预测误差不剔除、不补值：预测臂的错误锚点照常参与训练、DEV 与 TEST，'
                '真锚点与预测锚点的差别直接体现在同一同钥面板的配对差上。')
_HISTORICAL = ('预测器本身来自上一批 run '
               'innovation2-routed64-prediction-completion-20261211；那一批的整块命中数'
               '属于另一个批次与另一份证据，不在本报告里冒充本批数字。')
_INTERVAL = ('均衡分类的无信息参照是准确率 50%。双侧 Hoeffding–Bonferroni 同时 95% 区间族'
             f'在配置里冻结为双钥合计 {config.CI_FAMILY} 项：每钥 28 项'
             f'（16 项锚点准确率、4 项对照准确率、8 项配对差），二钥合计 {config.CI_FAMILY} 项。'
             '配对差为 predicted − true，半径为准确率半径的两倍。'
             '准确率区间下界高于 50% 支持分类优势；配对差区间上界低于 0 支持预测代价。')
_COLORS = {'k01': '#246592', 'k02': '#a64c26'}
_ARM_NAMES = {'true': '真锚点', 'predicted': '预测锚点', 'plaintext': '明文', 'shuffled': '置换'}
_COUNTER_PHASES = ('attempted', 'completed')
_SHA = re.compile(r'[0-9a-f]{64}')
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_SOURCE_PATH = re.compile(r'(?:[A-Za-z_][A-Za-z0-9_-]*/)*[A-Za-z_][A-Za-z0-9_-]*\.[a-z]+')
_PHASES = frozenset(('ADMISSION', 'DEVICE', 'RUNTIME', 'KAT', 'PANELS', 'TRAIN_PANEL', 'DEV_PANEL',
                     'TEST_PANEL', 'FIT', 'TRAIN', 'FINAL_SAVE', 'BEST_RELOAD', 'DEV', 'TEST',
                     'TEST_READBACK', 'KEY_COMPLETE', 'ACCOUNTING', 'COMPLETE'))
_RESOURCES = {'wall_elapsed_seconds': config.WALL_SECONDS,
              'cpu_elapsed_seconds': config.CPU_SECONDS, 'rss_bytes': config.RSS_BYTES}
_REPORT_SOURCE = 'plugins/cipher_lab_plugins/direct_block/simeck_r3_predicted_pair/report.py'
_UNITS = {'optimizer_updates': '优化器更新', 'forward_rows': '分类器前向行',
          'real_blocks': '续算端点及公开门禁块', 'null_words': '空标签', 'fits': '拟合',
          'train_presentations': 'TRAIN 呈现', 'dev_forward_pairs': 'DEV 前向对',
          'test_forward_pairs': 'TEST 前向对', 'anchor_blocks': 'R3 锚点块',
          'predictor_rows': '预测器前向行', 'suffix_blocks': '后缀续算块',
          'kat_blocks': '公开 KAT 块'}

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


def _by_round(value: object) -> dict[int, dict[str, object]]:
    """Index rebuilt saved entries by their round count."""
    entries: dict[int, dict[str, object]] = {}
    for item in cast(list[object], value):
        entry = cast(dict[str, object], item)
        entries[cast(int, entry['d'])] = entry
    return entries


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


def _slot_arms(rounds: int) -> tuple[str, ...]:
    if rounds in config.CONTROL_D:
        return config.ANCHOR_ARMS + config.CONTROL_ARMS
    if rounds in config.D_ROUNDS:
        return config.ANCHOR_ARMS
    raise ValueError('invalid saved endpoint')


def _panel(value: object, *, complete: bool) -> Record:
    audit = _record(value)
    _require(audit.get('key_id') in config.KEY_IDS, 'panel key')
    _digest(audit.get('key_sha256'))
    _require(audit.get('difference') == config.DIFFERENCE
             and audit.get('anchor_round') == config.ANCHOR_ROUND
             and audit.get('d_rounds') == list(config.D_ROUNDS)
             and audit.get('control_d') == list(config.CONTROL_D), 'panel recipe')
    sizes = _record(audit.get('split_rows'))
    splits = ('train', 'dev', 'test')
    _require(len(sizes) <= len(splits) and set(sizes) == set(splits[:len(sizes)])
             and (not complete or len(sizes) == len(splits)), 'panel splits')
    _require(audit.keys() == {
        'rows', 'key_id', 'key_sha256', 'difference', 'anchor_round', 'd_rounds', 'control_d',
        'split_rows', 'plaintext_sha256', 'mask_sha256', 'label_sha256',
        'state_pair_sha256'}, 'panel shape')
    _require(_int(audit.get('rows')) == sum(config.SPLIT_ROWS[split] for split in sizes),
             'panel totals')
    for key in ('plaintext_sha256', 'mask_sha256', 'label_sha256'):
        digests = _record(audit.get(key))
        _require(digests.keys() == sizes.keys(), 'panel split digests')
        for entry in digests.values():
            _digest(entry)
    pairs = _record(audit.get('state_pair_sha256'))
    _require(pairs.keys() == sizes.keys(), 'panel pair digests')
    # Every admitted split owns all twenty slots: sixteen anchor and four control.
    expected = {f'd{rounds}-{arm}' for rounds in config.D_ROUNDS
                for arm in _slot_arms(rounds)}
    for split, entry in sizes.items():
        _require(_int(entry) == config.SPLIT_ROWS[split], 'panel split size')
        admitted = set(cast(dict[str, object], pairs[split]))
        _require(admitted <= expected, 'panel arm slots')
        for digest in cast(dict[str, str], pairs[split]).values():
            _digest(digest)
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
            **_record(cast(list[object], train)[-1]), 'ref': f'model/{slot}.pt',
            'sha256': digest,
        }), 'selected e20 checkpoint')
    if complete or 'best_reloaded' in arm or 'dev' in arm:
        _require(arm.get('best_reloaded') is True and selected is not None, 'checkpoint reload')
    if complete or 'dev' in arm:
        _require(score.valid_metrics(arm.get('dev'), config.SPLIT_ROWS['dev']), 'DEV aggregate')
    return points


def _account(counts: dict[str, int], work: dict[str, int], minimum: dict[str, int], *,
             exact: bool, fallback: bool) -> None:
    forwards = ('train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
                'predictor_rows')
    blocks = ('anchor_blocks', 'suffix_blocks', 'kat_blocks')
    for phase in _COUNTER_PHASES:
        def observed(unit: str) -> int:
            return work[f'{phase}_{unit}']

        for unit, floor in minimum.items():
            if not fallback:
                actual = observed(unit)
                _require(actual == floor if exact else actual >= floor, f'{unit} work')
        for unit, units in (('forward_rows', forwards), ('real_blocks', blocks)):
            expected = sum(minimum[name] if fallback else observed(name) for name in units)
            actual = counts[f'{phase}_{unit}']
            _require(actual >= expected if fallback else actual == expected, f'{unit} accounting')
        updates = minimum['fits'] * config.steps_per_fit()
        actual_updates = counts[f'{phase}_optimizer_updates']
        _require(actual_updates == updates if exact else actual_updates >= updates,
                 'update accounting')
        _require(counts[f'{phase}_null_words'] == 0, 'null word accounting')


def _status(saved: Record, summary: Record, completed: tuple[str, ...]) -> tuple[str, str, bool]:
    status, reason = saved.get('status'), summary.get('reason')
    if type(status) is not str or status not in ('SUCCEEDED', 'FAILED', 'STOPPED'):
        raise ValueError('invalid saved terminal status')
    if type(reason) is not str or _TOKEN.fullmatch(reason) is None:
        raise ValueError('invalid saved terminal reason')
    phase = summary.get('phase')
    fallback = status == 'FAILED' and summary.keys() <= {'reason', 'keys'}
    if fallback:
        return status, f'{status} / {reason}', True
    _require(summary.get('method') == config.METHOD and summary.get('run_id') == config.RUN_ID
             and _int(summary.get('retry_count')) == _int(summary.get('dev_selections')) == 0
             and type(phase) is str and phase in _PHASES, 'summary identity')
    active, slot, panel = (summary.get(f'active_{name}') for name in ('key', 'slot', 'panel'))
    # A key whose panels were claimed is already in scope even if it never commits, so the
    # reach comes from the committed and claimed keys together.
    claimed = tuple(key for key in config.KEY_IDS
                    if key in _record(summary.get('panel_audit', {})))
    reached = max(len(completed), len(claimed))
    eligible = config.KEY_IDS[max(0, len(completed) - 1):reached + 1]
    allowed_slots = tuple(item for key in eligible for item in config.SLOTS
                          if item.startswith(f'{key}-'))
    _require((active is None or active in eligible)
             and (slot is None or slot in allowed_slots)
             and (panel is None or (type(panel) is str and panel in config.SPLIT_ROWS))
             and type(summary.get('test_admitted')) is bool, 'active scope')
    if status == 'SUCCEEDED':
        _require(completed == config.KEY_IDS and (phase, reason) == ('COMPLETE', 'COMPLETE')
                 and active is slot is panel is None and summary['test_admitted'] is True,
                 'completion status')
    else:
        _require(reason != 'COMPLETE', 'failure reason')
    return status, f'{status} / {phase} / {reason}', False


def _keys(summary: Record, commits: Record, archives: dict[str, str], *, exact: bool,
          fallback: bool) -> tuple[dict[str, Record], dict[str, Curve], dict[str, int]]:
    keys = tuple(key for key in config.KEY_IDS if key in commits)
    arms = {} if fallback else _record(summary.get('arms'))
    panels = {} if fallback else _record(summary.get('panel_audit'))
    kat = {} if fallback else _record(summary.get('kat'))
    panel_keys = tuple(key for key in config.KEY_IDS if key in panels)
    _require(panel_keys == config.KEY_IDS[:len(panel_keys)]
             and (not exact or len(panel_keys) == len(config.KEY_IDS)), 'ordered panel audits')
    # Every fit precedes the single global TEST claim, so an arm may belong to any key
    # whose panels were admitted; committing is not required for that.
    allowed = tuple(key for key in config.KEY_IDS if key in keys or key in panel_keys)
    # A fallback record lost the summary, so the surviving artifact ledger is the only
    # evidence of which slots ran; accept any real slot there instead of an empty scope.
    scope = config.KEY_IDS if fallback else allowed
    allowed_slots = {slot for key in scope for slot in config.SLOTS
                     if slot.startswith(f'{key}-')}
    finished = {slot for key in keys for slot in config.SLOTS if slot.startswith(f'{key}-')}
    _require(arms.keys() <= allowed_slots and archives.keys() <= allowed_slots
             and (not kat or kat.keys() == {'expected_blocks', 'verified_blocks'})
             and finished <= archives.keys(), 'key slots')
    for audit in panels.values():
        _panel(audit, complete=False)
    receipts = 0
    if kat:
        expected = _int(kat.get('expected_blocks'))
        verified = kat.get('verified_blocks')
        _require(0 < expected <= config.KAT_BLOCK_LIMIT, 'KAT receipt')
        if keys or verified is not None:
            _require(_int(verified) == expected, 'verified KAT blocks')
            receipts = expected
    else:
        _require(not keys, 'missing KAT receipt')
    results: dict[str, Record] = {}
    for key in keys:
        entry = _record(commits[key])
        _require(entry.keys() == {'panel_audit', 'test'}, 'committed key')
        audit = _panel(entry['panel_audit'], complete=True)
        _require(fallback or (_same(audit, panels.get(key)) and bool(receipts)),
                 'committed panel and KAT binding')
        _require(score.valid_test(entry['test'], config.SPLIT_ROWS['test']), 'TEST aggregate')
        results[key] = _record(entry['test'])
    _require(fallback or finished <= arms.keys(), 'committed fit evidence')
    curves = {slot: _arm(slot, arms[slot], archives.get(slot), complete=slot in finished)
              for slot in config.SLOTS if slot in arms}
    minimum = {unit: (cap // len(config.KEY_IDS)) * len(keys)
               for unit, cap in config.work_caps().items()}
    minimum['kat_blocks'] = receipts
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


def _scan_svg(results: dict[str, Record]) -> str:
    left, width, top, bottom = 150, 620, 40, 300
    d_rounds = tuple(config.D_ROUNDS)
    low, high = .45, 1.

    def x(index: int) -> float:
        return left + width * index / max(1, len(d_rounds) - 1)

    def y(value: float) -> float:
        return bottom - (bottom - top) * (min(high, max(low, value)) - low) / (high - low)

    marks = ['<text x="24" y="24">TEST 按对准确率</text>',
             f'<path d="M{left} {top}v{bottom - top}H{left + width}" stroke="#456" fill="none"/>']
    for step in (0., .25, .5, .75, 1.):
        value = low + (high - low) * step
        marks.append(f'<path d="M{left} {y(value):.1f}H{left + width}" stroke="#dae2eb"/>'
                     f'<text x="{left - 10}" y="{y(value) + 5:.1f}" '
                     f'text-anchor="end">{value:.0%}</text>')
    marks.append(f'<line x1="{left}" x2="{left + width}" y1="{y(.5):.1f}" '
                 f'y2="{y(.5):.1f}" stroke="#172334" stroke-dasharray="4 4"/>')
    for index, rounds in enumerate(d_rounds):
        marks.append(f'<text x="{x(index):.1f}" y="{bottom + 20}" '
                     f'text-anchor="middle">d={rounds}</text>')
    for key, outcome in results.items():
        entries = _by_round(outcome['anchor'])
        for arm, dash in (('true', ''), ('predicted', ' stroke-dasharray="6 4"')):
            coords: list[tuple[float, float]] = []
            for index, rounds in enumerate(d_rounds):
                metric = _record(_record(_record(entries[rounds])['arms'])[arm])
                coords.append((x(index), y(_number(metric['accuracy']))))
            polyline = ' '.join(f'{px:.3f},{py:.3f}' for px, py in coords)
            marks.append(f'<polyline points="{polyline}" fill="none" '
                         f'stroke="{_COLORS[key]}" stroke-width="2"{dash}/>')
            for index, rounds in enumerate(d_rounds):
                px, py = coords[index]
                entry = _record(entries[rounds])
                metric = _record(_record(entry['arms'])[arm])
                interval = _record(_record(entry['accuracy_intervals'])[arm])
                lo, hi = (_number(interval[name]) for name in ('ci_lo', 'ci_hi'))
                value = _number(metric['accuracy'])
                marks.append(f'<path d="M{px:.1f} {y(lo):.1f}v{y(hi) - y(lo):.1f}" '
                             f'stroke="{_COLORS[key]}" stroke-width="1"/>')
                marks.append(f'<circle cx="{px:.3f}" cy="{py:.3f}" r="3" '
                             f'fill="{_COLORS[key]}"><title>{key} d={rounds} '
                             f'{_ARM_NAMES[arm]} · {value:.4%} [{lo:.4%}, {hi:.4%}]'
                             f'</title></circle>')
    legend = [f'<text x="16" y="{26 + 22 * index}" fill="{_COLORS[key]}">'
              f'{key} 实线真锚点 / 虚线预测锚点</text>'
              for index, key in enumerate(results)]
    return _svg('d-scan', 'd 扫描：真锚点与预测锚点准确率', bottom + 46, marks + legend)


def _control_svg(results: dict[str, Record]) -> str:
    left, width, height = 150, 620, 34
    arms = config.CONTROL_ARMS
    marks: list[str] = []
    rows = len(results) * len(config.CONTROL_D) * len(arms)
    bottom = 30 + rows * height
    marks.append('<text x="24" y="20">TEST 按对准确率（对照组）</text>')
    marks.append(f'<line x1="{left + width / 2}" x2="{left + width / 2}" y1="24" '
                 f'y2="{bottom - 8}" stroke="#172334" stroke-dasharray="4 4"/>')
    for index, (key, outcome) in enumerate(results.items()):
        entries = _by_round(outcome['controls'])
        for offset, rounds in enumerate(config.CONTROL_D):
            for arm_index, arm in enumerate(arms):
                y = 30 + height * (index * len(config.CONTROL_D) * len(arms)
                                   + offset * len(arms) + arm_index)
                metric = _record(_record(_record(entries[rounds])['arms'])[arm])
                value = _number(metric['accuracy'])
                label = f'{key} d={rounds} {_ARM_NAMES[arm]}'
                marks.append(f'<text x="{left - 12}" y="{y + 13}" '
                             f'text-anchor="end">{escape(label)}</text>'
                             f'<rect x="{left}" y="{y}" width="{width * value:.3f}" '
                             f'height="17" fill="{_COLORS[key]}" '
                             f'opacity="{1. if arm == "plaintext" else .62}">'
                             f'<title>{escape(label)} · {value:.4%}</title></rect>'
                             f'<text x="{left + width + 10}" y="{y + 13}">{value:.4%}</text>')
    return _svg('controls', '对照组准确率', bottom, marks)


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
    page.heading('共享 TEST 配对结果')
    page.text(_INTERVAL)
    if results:
        page.graph('d-scan', 'd 扫描：真锚点与预测锚点准确率', _scan_svg(results))
    scan: list[Row] = []
    for key, outcome in results.items():
        entries = _by_round(outcome['anchor'])
        for rounds in config.D_ROUNDS:
            entry = _record(entries[rounds])
            cells: list[str] = [key, f'd={rounds}']
            for arm in config.ANCHOR_ARMS:
                metric = _record(_record(entry['arms'])[arm])
                interval = _record(_record(entry['accuracy_intervals'])[arm])
                lo, hi = (_number(interval[name]) for name in ('ci_lo', 'ci_hi'))
                cells.extend((f"{_number(metric['accuracy']):.4%}",
                              f'[{lo:.4%}, {hi:.4%}]'))
            paired = _record(entry['paired'])
            change = 100 * _number(paired['difference'])
            low, high = (100 * _number(paired[name]) for name in ('ci_lo', 'ci_hi'))
            flags = _record(entry['decision'])
            cells.extend((f'{change:+.4f}', f'[{low:+.4f}, {high:+.4f}]',
                          '支持' if flags['predicted_decline_supported'] is True else '未获支持'))
            scan.append(tuple(cells))
    if scan:
        page.table(('钥', '端点', '真锚点准确率', '同时区间', '预测锚点准确率', '同时区间',
                    '预测−真（百分点）', '配对区间（百分点）', '预测代价'), scan)
    if results:
        page.graph('controls', '对照组准确率', _control_svg(results))
    controls: list[Row] = []
    for key, outcome in results.items():
        entries = _by_round(outcome['controls'])
        for rounds in config.CONTROL_D:
            entry = _record(entries[rounds])
            cells = [key, f'd={rounds}']
            for arm in config.CONTROL_ARMS:
                metric = _record(_record(entry['arms'])[arm])
                interval = _record(_record(entry['accuracy_intervals'])[arm])
                lo, hi = (_number(interval[name]) for name in ('ci_lo', 'ci_hi'))
                cells.extend((f"{_number(metric['accuracy']):.4%}",
                              f'[{lo:.4%}, {hi:.4%}]'))
            controls.append(tuple(cells))
    if controls:
        page.table(('钥', '端点', '明文准确率', '同时区间', '置换准确率', '同时区间'), controls)
    if len(results) != len(config.KEY_IDS):
        page.text('TEST 未提交或未形成完整结果的钥：' + '、'.join(
            key for key in config.KEY_IDS if key not in results) + '。')


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Validate and render a terminal snapshot. The caller verifies its source inventory."""
    source = _binding(saved)
    summary = _record(saved.get('summary'))
    commits = _record(summary.get('keys', {}))
    completed = config.KEY_IDS[:len(commits)]
    _require(commits.keys() == set(completed), 'ordered committed keys')
    status, status_text, fallback = _status(saved, summary, completed)
    exact = status == 'SUCCEEDED'
    archives = _archives(saved.get('artifacts'))
    count_caps = cast(dict[str, int], dict(config.count_caps()))
    counts = _ledger(saved.get('counts'), count_caps, counts=True, succeeded=exact)
    work = {} if fallback else _ledger(summary.get('work'), config.work_caps())
    results, curves, minimum = _keys(summary, commits, archives, exact=exact, fallback=fallback)
    _account(counts, work, minimum, exact=exact, fallback=fallback)

    page = _Page()
    page.text(status_text)
    page.text(f'保存来源 {source["run_ref"]} · SHA-256 {source["run_sha256"]}')
    page.heading('口径与限制')
    page.text(_SCOPE_ONE)
    page.text(_SCOPE_TWO)
    page.text(_SCOPE_THREE)
    page.text(_HISTORICAL)
    page.heading('方法与门禁')
    page.graph('method-flow', '方法与门禁流程', _flow_svg())
    for line in _FLOW:
        page.text(line)
    rows = config.SPLIT_ROWS
    page.text(f'每臂 TRAIN {rows["train"]:,} 对，DEV {rows["dev"]:,} 对，'
              f'TEST {rows["test"]:,} 对；d 为 {", ".join(str(d) for d in config.D_ROUNDS)}，'
              f'对照端点 {", ".join(str(d) for d in config.CONTROL_D)}。')
    _results(page, results)
    curves = {slot: points for slot, points in curves.items() if points}
    if curves:
        page.heading('已保存的训练曲线')
        page.table(('训练槽位', '保存 epoch 数', '末个保存 epoch 的 BCE'),
                   [(slot, str(len(points)), f'{points[-1][1]:.8g}')
                    for slot, points in curves.items()])
    page.heading('计量与权重来源')
    page.table(('计量项', '尝试', '完成', '上限'), [
        (_UNITS[unit], *(f'{ledger[f"{phase}_{unit}"]:,}' for phase in _COUNTER_PHASES),
         f'{cap:,}')
        for ledger, caps in ((counts, count_caps), (work, config.work_caps()))
        if ledger for unit, cap in caps.items() if unit in _UNITS
    ])
    if archives:
        if fallback:
            page.text('存储失败回退记录保留已提交的 TEST。'
                      '权重摘要取自终态清单，e20 选择与回读记录缺失。')
        page.table(('权重引用', 'SHA-256'), [(f'model/{slot}.pt', archives[slot])
                                             for slot in config.SLOTS if slot in archives])
    return page.files(source)
