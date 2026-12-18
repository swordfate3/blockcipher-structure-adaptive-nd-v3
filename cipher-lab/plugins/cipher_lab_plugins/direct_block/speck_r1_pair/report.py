"""Validate and render only saved three-arm aggregates and receipts."""
from __future__ import annotations

import json
from html import escape
from typing import cast

from ..simeck_r3_predicted_pair.report import (
    _PHASES,
    _SOURCE_PATH,
    _TOKEN,
    Record,
    Row,
    _digest,
    _int,
    _number,
    _record,
    _require,
    _same,
    _svg,
)
from . import audit, config, score

_TITLE = 'SPECK R1 预测锚点与 TRAIN 筛选'
_REPORT_SOURCE = f'plugins/{__package__.replace(".", "/")}/report.py'
_SPLITS = ('train', 'dev', 'test')
_FLOW = (
    '公开 KAT 与同钥 R1 真实锚点',
    '冻结预测器的 64 个 logit 按 ≥0 阈值和 MSB0 顺序打包',
    '三臂共享固定 Δ=0x0000008080000000／随机非零非 Δ 掩码与标签',
    '仅 predicted-correct 的 TRAIN 以 64 位整块相等筛选',
    f'两侧续算 d={config.D_ROUNDS[0]}，拼接两块作为 WordResNet(2) 输入',
    '每槽固定 e20，全部权重严格回读且 DEV 验证成功后才领取 TEST',
)
_FILTER_SCOPE = ('筛臂成绩仅代表「预测正确子集」训练出的模型在全量 TEST 上的表现。'
                 '筛选条件与样本质量相关，存在选择偏差。与不筛臂的配对差只作描述，'
                 '不可作因果相减。')
_COLORS = {'true': '#246592', 'predicted': '#a64c26', 'predicted-correct': '#257568'}

type RowsByKey = dict[str, dict[str, int]]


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
    """Validate this plugin's ceilings, never the imported owner's 48h resources."""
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


def _panel(value: object, key: str, *, complete: bool) -> tuple[Record, dict[str, int]]:
    panel = _record(value)
    fields = ('plaintext_sha256', 'mask_sha256', 'label_sha256', 'state_pair_sha256')
    _require(panel.keys() == {'rows', 'key_id', 'key_sha256', 'difference', 'anchor_round',
                             'd_rounds', 'split_rows', 'filtered_train_rows',
                             'filtered_train_rows_sha256', *fields}, 'panel shape')
    _require(_same(panel['difference'], config.DIFFERENCE)
             and _same(panel['anchor_round'], config.ANCHOR_ROUND)
             and _same(panel['d_rounds'], list(config.D_ROUNDS)), 'panel recipe')
    rows = audit.train_rows(panel, key, admit=complete)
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
    expected = {f'd{d}-{arm}' for d in config.D_ROUNDS for arm in config.ANCHOR_ARMS}
    for split, value_ in _record(panel['state_pair_sha256']).items():
        pairs = _record(value_)
        _require(pairs.keys() <= expected and (not complete or pairs.keys() == expected),
                 'panel arm slots')
        for digest in pairs.values():
            _digest(digest)
        for d in config.D_ROUNDS:
            filtered = pairs.get(f'd{d}-{config.FILTER_ARM}')
            peer = pairs.get(f'd{d}-{"true" if split == "train" else "predicted"}')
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


def _account(counts: dict[str, int], work: dict[str, int], rows: RowsByKey, *,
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
              ) -> tuple[RowsByKey, dict[str, Record], RowsByKey, int]:
    commits = _record(summary.get('keys', {}))
    _require(commits.keys() == set(config.KEY_IDS[:len(commits)])
             and (not complete or len(commits) == len(config.KEY_IDS)), 'committed keys')
    panels = {} if fallback else _record(summary.get('panel_audit'))
    _require(panels.keys() == set(config.KEY_IDS[:len(panels)])
             and (not complete or panels.keys() == commits.keys()), 'ordered panel audits')
    claimed_rows = {key: _panel(value, key, complete=False)[1] for key, value in panels.items()}
    arms = {} if fallback else _record(summary.get('arms'))
    for key, rows in claimed_rows.items():
        if rows[config.FILTER_ARM] <= 1:
            slots = {slot for slot in config.SLOTS if slot.startswith(f'{key}-')}
            _require(not slots & (arms.keys() | archives.keys()) and key not in commits,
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
    for key in config.KEY_IDS:
        if key not in commits:
            continue
        entry = _record(commits[key])
        _require(entry.keys() == {'panel_audit', 'test'}, 'committed key')
        panel, committed_rows[key] = _panel(entry['panel_audit'], key, complete=True)
        _require(fallback or _same(panel, panels.get(key)), 'committed panel binding')
        _require(score.valid_test(entry['test'], config.SPLIT_ROWS['test']), 'TEST aggregate')
        outcomes[key] = _record(entry['test'])
    allowed = {slot for slot in config.SLOTS if slot.split('-', 1)[0] in panels or fallback}
    finished = {slot for slot in config.SLOTS if slot.split('-', 1)[0] in commits}
    _require(arms.keys() <= allowed and archives.keys() <= allowed and finished <= archives.keys()
             and (fallback or finished <= arms.keys()), 'key slots')
    for slot, value in arms.items():
        key, _, arm_name = slot.split('-', 2)
        _fit(slot, value, claimed_rows[key][arm_name], archives.get(slot),
             complete=slot in finished)
    return (committed_rows if fallback else claimed_rows), outcomes, committed_rows, kat_blocks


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
    left, width, top, pitch = 285, 460, 20, 28
    for key, outcome in outcomes.items():
        for endpoint in cast(list[Record], outcome['endpoints']):
            location = key, str(endpoint['d'])
            for target, cells in enumerate(cast(list[list[int]], endpoint['joint_correctness'])):
                joint_rows.append((*location, str(target), *(str(count) for count in cells)))
            for arm in config.ANCHOR_ARMS:
                metric = _record(_record(endpoint['arms'])[arm])
                interval = _record(_record(endpoint['accuracy_intervals'])[arm])
                value = _number(metric['accuracy'])
                lo, hi = (_number(interval[k]) for k in ('ci_lo', 'ci_hi'))
                y = top + pitch * len(accuracy)
                label = f'{key} d={location[1]} {arm}'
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
    page.text(f'双钥 Hoeffding–Bonferroni 同时 95% 区间族共 {config.CI_FAMILY} 项。')
    page.graph('accuracy-chart', 'TEST 准确率',
               _svg('accuracy-chart', 'TEST 准确率', end + 28, bars))
    page.table(('钥', 'd', '臂', '命中数', 'TEST 对数', '准确率', '同时区间'), accuracy)
    page.table(('钥', 'd', '配对对比', '胜', '负', '百分点差', '同时区间（百分点）'), paired)
    page.text('TEST 聚合 schema=2：按标签 0/1 各保存八格三臂联合正确性计数。'
              '列 000…111 的三位依次为 true、predicted、predicted-correct，1 表示猜对；'
              '每行合计 TEST/2，可同时反推各臂 TP/TN 和三对胜负，不保存逐样本结果。')
    page.table(('钥', 'd', '标签', *(f'{cell:03b}' for cell in range(8))), joint_rows)


def report_files(saved: Record) -> dict[str, bytes]:
    binding = _binding(saved)
    summary = _record(saved.get('summary'))
    status, reason = saved.get('status'), summary.get('reason')
    _require(status in ('SUCCEEDED', 'FAILED', 'STOPPED')
             and type(reason) is str and bool(_TOKEN.fullmatch(reason)), 'terminal status')
    complete = status == 'SUCCEEDED'
    fallback = status == 'FAILED' and summary.keys() <= {'reason', 'keys'}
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
    _account(counts, work, rows, kat_blocks=kat, exact=complete)

    page = _Page()
    page.text(f'{status} / {reason} · 保存来源 {binding["run_ref"]} '
              f'· SHA-256 {binding["run_sha256"]}')
    page.heading('方法与范围')
    page.text(f'方案 A 的独立配置仅包含 d={config.D_ROUNDS[0]}，'
              f'每钥 {len(config.ANCHOR_ARMS)} 槽。')
    page.graph('method-flow', '方法与门禁流程', _flow_svg())
    page.text('true 使用实际第一轮状态。predicted 使用预测第一轮状态，保留错误行。'
              'predicted-correct 使用同一预测锚点，仅 TRAIN 按 64 位整块相等筛选。'
              '筛选与标签无关，按原顺序保留全部通过行。')
    page.text(_FILTER_SCOPE)
    page.text('本结果限于同钥和给定第一轮锚点的 d 轮后缀，不能外推至完整密码或跨钥。')
    page.text('后缀使用从零编号的半开轮区间 [1,8)，不是固定 R3 续算接口。'
              '冻结预测器仅在 CPU 上读取 64 位明文，分类器读取两块共 128 位输入；标签不进预测器。')
    page.text('历史 direct-r8 baseline 来源 innovation2-direct-boundary-20261216：'
              'k01 命中 131072/262144，k02 命中 131002/262144，属于已观测结果。'
              '本批是 R1 状态差分分布，历史批是明文差分分布，TEST 面板也不同；'
              '不作跨批逐行配对，不将两者差异作因果解释。')
    split = config.SPLIT_ROWS
    page.text(f'每钥筛前 TRAIN {split["train"]:,} 对。三臂均使用全量 DEV {split["dev"]:,} 对'
              f'与同序 TEST {split["test"]:,} 对。')
    if claimed:
        page.heading('每钥 TRAIN 实际行数')
        page.table(('钥', *config.ANCHOR_ARMS), [
            (key, *(f'{claimed[key][arm]:,}' for arm in config.ANCHOR_ARMS))
            for key in config.KEY_IDS if key in claimed])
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
