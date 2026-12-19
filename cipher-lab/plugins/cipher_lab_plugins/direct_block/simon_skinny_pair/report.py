"""Validate and render saved three-arm aggregates and receipts."""
from __future__ import annotations

import json
import re
from html import escape
from math import isfinite
from typing import cast

from . import audit, config, score

_TITLE = 'SIMON R3+12 与 SKINNY R1+7 预测状态差分对照'
_REPORT_SOURCE = f'plugins/{__package__.replace(".", "/")}/report.py'
_SPLITS = ('train', 'dev', 'test')
_SHA = re.compile(r'[0-9a-f]{64}')
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_SOURCE_PATH = re.compile(r'(?:[A-Za-z_][A-Za-z0-9_-]*/)*[A-Za-z_][A-Za-z0-9_-]*\.[a-z]+')
_PHASES = frozenset(('ADMISSION', 'DEVICE', 'RUNTIME', 'KAT', 'PANELS', 'TRAIN_PANEL',
                     'DEV_PANEL', 'TEST_PANEL', 'FIT', 'TRAIN', 'FINAL_SAVE', 'BEST_RELOAD',
                     'DEV', 'TEST', 'TEST_READBACK', 'KEY_COMPLETE', 'ACCOUNTING', 'COMPLETE'))
_COLORS = {'true': '#246592', 'predicted': '#a64c26', 'predicted-correct': '#257568'}
_FLOW = (
    '公开 KAT 核对 SIMON64/128 与 SKINNY64/64，并核对前缀/后缀端点一致性',
    '两算法各两把固定旧 80B 合成钥；SIMON R3 锚点与 SKINNY R1 锚点分开采样域',
    '冻结预测器仅在 CPU 上读取 64 位明文，输出 raw logits；≥0 阈值、MSB0 打包',
    '固定 Δ：SIMON 0x40、SKINNY 0x2000；负掩码非零且排除正 Δ，两臂共享标签',
    'SIMON 续算 [3,15) 共 12 轮；SKINNY 显式续算 [1,8) 共 7 轮，不用 start=3 接口',
    '仅 predicted-correct 的 TRAIN 按 64 位整块相等筛选，保留原序并同步标签投影',
    '每槽固定 e20；全部 12 权重严格恢复且 DEV 验证成功后才领取 TEST',
)
_FILTER_SCOPE = ('筛臂成绩仅代表「预测正确子集」训练出的模型在全量 TEST 上的表现。'
                 '筛选条件与样本质量相关，存在选择偏差。与不筛臂的配对差只作描述，'
                 '不可作因果相减。')
_BOUNDARY_SCOPE = ('历史 innovation2-direct-boundary-20261216 属原始明文差分协议；'
                   '本批是模拟状态差分协议，TEST 面板不同，不作跨批逐行配对，'
                   '也不将差异作因果解释。边界扫描尚未正式夹住 SIMON r13 / SKINNY r9，'
                   '本批仅为已批准候选组合，不声称边界已确认。')

Record = dict[str, object]
Row = tuple[str, ...]
type RowsByCell = dict[str, dict[str, int]]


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


def _svg(name: str, title: str, height: int, marks: list[str]) -> str:
    return (f'<svg id="{name}" viewBox="0 0 900 {height}" xmlns="http://www.w3.org/2000/svg" '
            f'role="img" aria-label="{title}"><title>{title}</title>{"".join(marks)}</svg>')


def _binding(saved: Record) -> Record:
    ref = f'data/{config.RUN_ID}/run.json'
    _require(_int(saved.get('schema')) == 2 and saved.get('run_id') == config.RUN_ID
             and saved.get('run_ref') == ref and _same(saved.get('recipe'), config.recipe()),
             'terminal identity')
    sources = _record(saved.get('source'))
    _require(_REPORT_SOURCE in sources and all(_SOURCE_PATH.fullmatch(key) for key in sources),
             'source inventory')
    for value in sources.values():
        _digest(value)
    _require(not _record(saved.get('payloads')), 'payloads')
    return {'schema': 1, 'run_id': config.RUN_ID, 'run_ref': ref,
            'run_sha256': _digest(saved.get('run_sha256'))}


def _ledger(value: object, caps: dict[str, int], *, counts: bool = False,
            succeeded: bool = False) -> dict[str, int]:
    resources = {'wall_elapsed_seconds': config.WALL_SECONDS,
                 'cpu_elapsed_seconds': config.CPU_SECONDS, 'rss_bytes': config.RSS_BYTES}
    recorded = _record(value)
    fields = {f'{status}_{unit}' for status in ('attempted', 'completed') for unit in caps}
    optional = set(resources) if counts else set()
    _require(fields <= recorded.keys() <= fields | optional, 'ledger shape')
    result = {field: _int(recorded[field]) for field in fields}
    for unit, cap in caps.items():
        _require(result[f'completed_{unit}'] <= result[f'attempted_{unit}'] <= cap, f'{unit} cap')
    for field in optional & recorded.keys():
        if field == 'rss_bytes' and recorded[field] is None and not succeeded:
            continue
        actual = _int(recorded[field]) if field == 'rss_bytes' else _number(recorded[field])
        _require(actual >= 0, field)
        within = actual <= resources[field] if field == 'rss_bytes' else actual < resources[field]
        _require(not succeeded or within, f'{field} cap')
    return result


def _panel(value: object, cell: str, *, complete: bool) -> tuple[Record, dict[str, int]]:
    panel = _record(value)
    spec = config.CELL_SPECS[cell]
    fields = ('plaintext_sha256', 'mask_sha256', 'label_sha256', 'state_pair_sha256')
    _require(panel.keys() == {
        'cell_id', 'cipher', 'key_id', 'key_sha256', 'difference', 'anchor_round', 'd_rounds',
        'suffix_round_range', 'split_rows', 'filtered_train_rows',
        'filtered_train_rows_sha256', 'rows', *fields,
    }, 'panel shape')
    _require(_same(panel['cell_id'], cell)
             and _same(panel['cipher'], spec['cipher'])
             and _same(panel['key_id'], spec['key_id'])
             and _same(panel['difference'], spec['difference'])
             and _same(panel['anchor_round'], spec['anchor_round'])
             and _same(panel['d_rounds'], [spec['d']])
             and _same(panel['suffix_round_range'], list(spec['suffix_round_range'])),
             'panel recipe')
    rows = audit.train_rows(panel, cell, admit=complete)
    splits = _record(panel['split_rows'])
    _require(splits.keys() == set(_SPLITS[:len(splits)])
             and (not complete or len(splits) == len(_SPLITS)), 'panel splits')
    _require(_same(splits, {split: config.SPLIT_ROWS[split] for split in splits})
             and _int(panel['rows']) == sum(config.SPLIT_ROWS[split] for split in splits),
             'panel sizes')
    for name in fields:
        split_digests = _record(panel[name])
        _require(split_digests.keys() == splits.keys(), 'split digests')
        if name != 'state_pair_sha256':
            for digest in split_digests.values():
                _digest(digest)
    expected = {f'd{spec["d"]}-{arm}' for arm in config.ANCHOR_ARMS}
    for split, value_ in _record(panel['state_pair_sha256']).items():
        pairs = _record(value_)
        _require(pairs.keys() <= expected and (not complete or pairs.keys() == expected),
                 'panel arm slots')
        for digest in pairs.values():
            _digest(digest)
        filtered = pairs.get(f'd{spec["d"]}-{config.FILTER_ARM}')
        peer = pairs.get(f'd{spec["d"]}-{"true" if split == "train" else "predicted"}')
        if filtered is not None and peer is not None:
            equal = split != 'train' or rows[config.FILTER_ARM] == config.SPLIT_ROWS['train']
            _require((filtered == peer) == equal, 'filtered state pair binding')
    return panel, rows


def _archives(value: object) -> dict[str, str]:
    entries = _record(value)
    declared = {f'model/{slot}.pt': slot for slot in config.SLOTS}
    _require(entries.keys() <= declared.keys(), 'checkpoint slot')
    result: dict[str, str] = {}
    for ref, entry in entries.items():
        record = _record(entry)
        _require(record.keys() == {'kind', 'bytes', 'sha256'} and record['kind'] == 'model'
                 and 0 < _int(record['bytes']) <= config.CHECKPOINT_BYTES, 'checkpoint metadata')
        result[declared[ref]] = _digest(record['sha256'])
    return result


def _fit(slot: str, value: object, rows: int, digest: str | None, *, complete: bool) -> None:
    arm = _record(value)
    identity = {'parameters': config.PARAMETERS, 'trainable_parameters': config.PARAMETERS,
                'input_bits': config.INPUT_BITS,
                'checkpoint_identity': f'{config.METHOD}/{slot}/e{config.EPOCHS}'}
    _require(arm.keys() <= identity.keys() | {'train', 'epochs_completed', 'selected',
                                            'best_reloaded', 'dev'}, 'fit shape')
    if complete or identity.keys() & arm.keys():
        _require(all(_same(arm.get(name), value) for name, value in identity.items()),
                 'fit identity')
    train = arm.get('train', [])
    epochs = _int(arm.get('epochs_completed', 0))
    if type(train) is not list or len(train) != epochs or epochs > config.EPOCHS:
        raise ValueError('invalid saved training epochs')
    steps = config.steps_per_fit(rows) // config.EPOCHS
    for epoch, value in enumerate(train, 1):
        point = _record(value)
        _require(point.keys() == {'epoch', 'step', 'train_bce'} and _int(point['epoch']) == epoch
                 and _int(point['step']) == epoch * steps and _number(point['train_bce']) >= 0.,
                 'training curve')
    if complete or 'selected' in arm:
        _require(epochs == config.EPOCHS and digest is not None and _same(arm.get('selected'), {
            **_record(train[-1]), 'ref': f'model/{slot}.pt', 'sha256': digest,
        }), 'selected final checkpoint')
    if complete or arm.keys() & {'best_reloaded', 'dev'}:
        _require(arm.get('best_reloaded') is True and 'selected' in arm, 'checkpoint reload')
    if complete or 'dev' in arm:
        _require(score.valid_metrics(arm.get('dev'), config.SPLIT_ROWS['dev']), 'DEV aggregate')


def _account(counts: dict[str, int], work: dict[str, int], rows: RowsByCell, *,
             kat_blocks: int, exact: bool) -> None:
    minimum, totals_by_kind = config.accounting(rows, kat_blocks=kat_blocks)
    expected = cast(dict[str, int], dict(totals_by_kind))
    for status in ('attempted', 'completed'):
        def observed(unit: str) -> int:
            return work[f'{status}_{unit}']

        for unit, value in minimum.items():
            if work:
                _require(observed(unit) == value if exact else observed(unit) >= value,
                         f'{unit} work')
        updates = counts[f'{status}_optimizer_updates']
        _require(updates == expected['optimizer_updates'] if exact
                 else updates >= expected['optimizer_updates'], 'update accounting')
        totals = {
            'real_blocks': ('anchor_blocks', 'suffix_blocks', 'kat_blocks'),
            'forward_rows': ('train_presentations', 'dev_forward_pairs', 'test_forward_pairs',
                             'predictor_rows'),
            'null_words': (),
        }
        for unit, components in totals.items():
            count = counts[f'{status}_{unit}']
            if work or unit == 'null_words':
                _require(count == sum(observed(name) for name in components), f'{unit} accounting')
            else:
                _require(count >= expected[unit], f'{unit} accounting')


def _evidence(summary: Record, archives: dict[str, str], *, complete: bool, fallback: bool
              ) -> tuple[RowsByCell, dict[str, Record], RowsByCell, int]:
    commits = _record(summary.get('keys', {}))
    _require(commits.keys() == set(config.CELL_IDS[:len(commits)])
             and (not complete or len(commits) == len(config.CELL_IDS)), 'committed keys')
    panels = _record(summary.get('panel_audit', {}))
    _require(panels.keys() == set(config.CELL_IDS[:len(panels)])
             and (not complete or panels.keys() == commits.keys()), 'ordered panel audits')
    claimed_rows = {cell: _panel(value, cell, complete=False)[1]
                    for cell, value in panels.items()}
    arms = {} if fallback else _record(summary.get('arms'))
    for cell, rows in claimed_rows.items():
        if rows[config.FILTER_ARM] <= 1:
            slots = set(config.cell_slots(cell))
            _require(not slots & (arms.keys() | archives.keys()) and cell not in commits,
                     'inadmissible key artifacts')
    kat = {} if fallback else _record(summary.get('kat'))
    kat_blocks = 0
    if kat:
        expected = _int(kat.get('expected_blocks'))
        _require(kat.keys() == {'expected_blocks', 'verified_blocks'}
                 and expected == config.KAT_BLOCK_LIMIT, 'KAT receipt')
        if kat['verified_blocks'] is not None:
            _require(_int(kat['verified_blocks']) == expected, 'verified KAT blocks')
            kat_blocks = expected
    _require(not complete or kat_blocks == config.KAT_BLOCK_LIMIT, 'complete KAT binding')
    _require(fallback or not commits or kat_blocks == config.KAT_BLOCK_LIMIT,
             'committed KAT binding')

    outcomes: dict[str, Record] = {}
    committed_rows: dict[str, dict[str, int]] = {}
    for cell in config.CELL_IDS:
        if cell not in commits:
            continue
        entry = _record(commits[cell])
        _require(entry.keys() == {'panel_audit', 'test'}, 'committed key')
        panel, committed_rows[cell] = _panel(entry['panel_audit'], cell, complete=True)
        _require(fallback or _same(panel, panels.get(cell)), 'committed panel binding')
        d = int(config.CELL_SPECS[cell]['d'])
        _require(score.valid_test(entry['test'], config.SPLIT_ROWS['test'], d),
                 'TEST aggregate')
        outcomes[cell] = _record(entry['test'])
    allowed = {slot for slot in config.SLOTS
               if config.SLOT_META[slot][0] in panels or fallback}
    finished = {slot for slot in config.SLOTS if config.SLOT_META[slot][0] in commits}
    _require(arms.keys() <= allowed and archives.keys() <= allowed and finished <= archives.keys()
             and (fallback or finished <= arms.keys()), 'key slots')
    for slot, value in arms.items():
        cell, arm_name = config.SLOT_META[slot]
        _fit(slot, value, claimed_rows[cell][arm_name], archives.get(slot),
             complete=slot in finished)
    selected_rows = claimed_rows if panels or not fallback else committed_rows
    return selected_rows, outcomes, committed_rows, kat_blocks


class _Page:
    def __init__(self) -> None:
        self.md = [f'# {_TITLE}', '']
        self.html = [f'<h1>{_TITLE}</h1>']

    def heading(self, value: str) -> None:
        self.md.extend((f'## {value}', ''))
        self.html.append(f'<h2>{escape(value)}</h2>')

    def text(self, value: str) -> None:
        self.md.extend((value, ''))
        self.html.append(f'<p>{escape(value)}</p>')

    def table(self, columns: Row, rows: list[Row]) -> None:
        for row in (columns, ('---',) * len(columns), *rows):
            self.md.append('| ' + ' | '.join(row) + ' |')
        self.md.append('')
        header = ''.join(f'<th>{escape(cell)}</th>' for cell in columns)
        body = ''.join('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in row) + '</tr>'
                       for row in rows)
        self.html.append(f'<div class="scroll"><table><thead><tr>{header}</tr></thead>'
                         f'<tbody>{body}</tbody></table></div>')

    def graph(self, name: str, label: str, svg: str) -> None:
        self.md.extend((f'[{label}](index.html#{name})', ''))
        self.html.append(f'<figure class="scroll">{svg}<figcaption>{escape(label)}</figcaption>'
                         '</figure>')

    def files(self, binding: Record) -> dict[str, bytes]:
        header = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                  '<meta name="viewport" content="width=device-width,initial-scale=1">'
                  f'<title>{_TITLE}</title><style>body{{max-width:1080px;margin:auto;'
                  'padding:1rem;font:16px/1.6 system-ui;color:#182637}p{overflow-wrap:anywhere}'
                  '.scroll{overflow-x:auto}svg{width:100%;min-width:640px}'
                  'table{border-collapse:collapse;font-variant-numeric:tabular-nums}'
                  'td,th{border-bottom:1px solid #d8e0eb;padding:.35em .6em;text-align:left}'
                  'thead{background:#edf2f7}</style><main>')
        return {'report.md': '\n'.join(self.md).encode('utf-8'),
                'index.html': (header + '\n'.join(self.html) + '</main></html>\n').encode('utf-8'),
                'source.json': (json.dumps(binding, sort_keys=True, indent=2) + '\n').encode()}


def _flow_svg() -> str:
    marks: list[str] = []
    for index, step in enumerate(_FLOW):
        top = 8 + 52 * index
        if index:
            marks.append(f'<path d="M450 {top - 13}v10l-4 -4m4 4l4 -4" '
                         'fill="none" stroke="#456"/>')
        marks.append(f'<rect x="10" y="{top}" width="880" height="38" rx="6" fill="#eaf1f8"/>'
                     f'<text x="22" y="{top + 24}">{escape(step)}</text>')
    return _svg('method-flow', '方法与门禁流程', 52 * len(_FLOW), marks)


def _results(page: _Page, outcomes: dict[str, Record]) -> None:
    page.heading('共享 TEST 计分')
    if not outcomes:
        page.text('暂无已提交的 TEST 聚合。')
        return
    accuracy: list[Row] = []
    paired: list[Row] = []
    joint_rows: list[Row] = []
    bars: list[str] = []
    left, width, top, pitch = 300, 460, 20, 28
    for cell, outcome in outcomes.items():
        for endpoint in cast(list[Record], outcome['endpoints']):
            location = cell, str(endpoint['d'])
            for target, cells in enumerate(cast(list[list[int]], endpoint['joint_correctness'])):
                joint_rows.append((*location, str(target), *(str(count) for count in cells)))
            for arm in config.ANCHOR_ARMS:
                metric = _record(_record(endpoint['arms'])[arm])
                interval = _record(_record(endpoint['accuracy_intervals'])[arm])
                value = _number(metric['accuracy'])
                lo, hi = (_number(interval[k]) for k in ('ci_lo', 'ci_hi'))
                y = top + pitch * len(accuracy)
                label = f'{cell} d={location[1]} {arm}'
                bars.append(f'<text x="12" y="{y + 14}">{escape(label)}</text>'
                            f'<rect x="{left}" y="{y}" width="{width * value:.3f}" '
                            f'height="18" fill="{_COLORS[arm]}"/>'
                            f'<text x="{left + width + 12}" y="{y + 14}">{value:.4%}</text>')
                accuracy.append((*location, arm, str(_int(metric['correct'])),
                                 str(_int(metric['rows'])), f'{value:.4%}',
                                 f'[{lo:.4%}, {hi:.4%}]'))
            for value_ in _record(endpoint['paired']).values():
                pair = _record(value_)
                change, lo, hi = (100 * _number(pair[k]) for k in ('difference', 'ci_lo', 'ci_hi'))
                paired.append((*location, f'{pair["candidate"]} − {pair["baseline"]}',
                               str(_int(pair['wins'])), str(_int(pair['losses'])),
                               f'{change:+.4f}', f'[{lo:+.4f}, {hi:+.4f}]'))
    end = top + pitch * len(accuracy)
    middle = left + width / 2
    bars.append(f'<path d="M{middle} 8V{end}" stroke="#182637" stroke-dasharray="4 4"/>'
                f'<text x="{middle - 16}" y="{end + 17}">50%</text>')
    page.text(f'全局 Hoeffding–Bonferroni 同时 95% 区间族共 {config.CI_FAMILY} 项'
              '（两算法×两钥×三臂+三对）。')
    page.graph('accuracy-chart', 'TEST 准确率',
               _svg('accuracy-chart', 'TEST 准确率', end + 28, bars))
    page.table(('算法钥槽', 'd', '臂', '命中数', 'TEST 对数', '准确率', '同时区间'), accuracy)
    page.table(('算法钥槽', 'd', '配对对比', '胜', '负', '百分点差', '同时区间（百分点）'), paired)
    page.text('TEST 聚合 schema=2：按标签 0/1 各保存八格三臂联合正确性计数。'
              '列 000…111 的三位依次为 true、predicted、predicted-correct，1 表示猜对；'
              '每行合计 TEST/2，可同时反推各臂 TP/TN 和三对胜负，不保存逐样本结果。')
    page.table(('算法钥槽', 'd', '标签', *(f'{cell:03b}' for cell in range(8))), joint_rows)


def report_files(saved: Record) -> dict[str, bytes]:
    binding = _binding(saved)
    summary = _record(saved.get('summary'))
    status, reason = saved.get('status'), summary.get('reason')
    _require(status in ('SUCCEEDED', 'FAILED', 'STOPPED')
             and type(reason) is str and bool(_TOKEN.fullmatch(reason)), 'terminal status')
    complete = status == 'SUCCEEDED'
    fallback = status == 'FAILED' and summary.keys() <= {'reason', 'keys', 'panel_audit'}
    if not fallback:
        phase = summary.get('phase')
        _require(summary.get('method') == config.METHOD and summary.get('run_id') == config.RUN_ID
                 and _int(summary.get('retry_count')) == _int(summary.get('dev_selections')) == 0
                 and type(phase) is str and phase in _PHASES
                 and type(summary.get('test_admitted')) is bool, 'summary identity')
    _require((reason == 'COMPLETE') == complete, 'terminal reason')
    if complete:
        inactive = all(summary.get(f'active_{name}') is None for name in ('key', 'slot', 'panel'))
        _require(summary.get('phase') == 'COMPLETE' and summary.get('test_admitted') is True
                 and inactive, 'completion status')
    archives = _archives(saved.get('artifacts'))
    claimed, outcomes, rows, kat = _evidence(summary, archives, complete=complete,
                                             fallback=fallback)
    if outcomes and not fallback:
        _require(summary.get('test_admitted') is True, 'TEST admission')
    count_caps = cast(dict[str, int], dict(config.count_caps()))
    counts = _ledger(saved.get('counts'), count_caps, counts=True, succeeded=complete)
    work = {} if fallback else _ledger(summary.get('work'), config.work_caps())
    if not fallback:
        _account(counts, work, rows, kat_blocks=kat, exact=complete)

    page = _Page()
    page.text(f'{status} / {reason} · 保存来源 {binding["run_ref"]} '
              f'· SHA-256 {binding["run_sha256"]}')
    page.heading('方法与范围')
    page.text('SIMON 槽位基于真实 R3 锚点续算 [3,15) 共 12 轮（d=12）；'
              'SKINNY 槽位基于真实 R1 锚点显式续算 [1,8) 共 7 轮（d=7）。')
    page.graph('method-flow', '方法与门禁流程', _flow_svg())
    page.text('true 使用实际锚点状态。predicted 使用冻结预测器锚点，保留错误行。'
              'predicted-correct 使用同一预测锚点，仅 TRAIN 按 64 位整块相等筛选。'
              '筛选与标签无关，按原顺序保留全部通过行并同步投影标签和 epoch order。')
    page.text(_FILTER_SCOPE)
    page.text('本结果限于同钥、给定锚点轮数（SIMON R3 / SKINNY R1）和对应后缀，'
              '不能外推至完整密码或跨钥。')
    page.text('SIMON 后缀使用从零编号的半开轮区间 [3,15)，SKINNY 使用 [1,8)；'
              '禁止把仅支持 start=3 的 suffix64 续算接口用于 SKINNY R1。'
              '冻结预测器仅在 CPU 上读取 64 位明文，标签绝不进入预测器；'
              '分类器读取两块共 128 位输入。')
    page.text(_BOUNDARY_SCOPE)
    split = config.SPLIT_ROWS
    page.text(f'每钥筛前 TRAIN {split["train"]:,} 对。三臂均使用全量 DEV {split["dev"]:,} 对'
              f'与同序 TEST {split["test"]:,} 对；预测器每钥每 split 只前向一次。')
    if claimed:
        page.heading('每钥 TRAIN 实际行数')
        page.table(('算法钥槽', *config.ANCHOR_ARMS), [
            (cell, *(f'{claimed[cell][arm]:,}' for arm in config.ANCHOR_ARMS))
            for cell in config.CELL_IDS if cell in claimed])
    _results(page, outcomes)
    page.heading('计量与权重')
    page.table(('计量项', '尝试', '完成', '上限'), [
        (unit, f'{ledger[f"attempted_{unit}"]:,}', f'{ledger[f"completed_{unit}"]:,}', f'{cap:,}')
        for ledger, caps in ((counts, count_caps), (work, config.work_caps()))
        if ledger for unit, cap in caps.items()])
    if archives:
        page.table(('权重', 'SHA-256'), [(f'model/{slot}.pt', archives[slot])
                                         for slot in config.SLOTS if slot in archives])
    return page.files(binding)
