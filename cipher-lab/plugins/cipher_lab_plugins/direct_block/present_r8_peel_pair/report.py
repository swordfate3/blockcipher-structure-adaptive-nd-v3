"""Validate and render only saved six-arm PRESENT peel-pair aggregates and receipts."""
from __future__ import annotations

import json
import re
from html import escape
from typing import cast

from ..simeck_r3_predicted_pair.report import (
    _SOURCE_PATH,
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
from . import config, score

_TITLE = 'PRESENT-80 R8 多轮密文逆剥离配对 · 六臂对照'
_REPORT_SOURCE = f'plugins/{__package__.replace(".", "/")}/report.py'
_SPLITS = ('train', 'dev', 'test')
_STATUSES = ('attempted', 'completed')
_RESOURCES = {'wall_elapsed_seconds': config.WALL_SECONDS,
              'cpu_elapsed_seconds': config.CPU_SECONDS, 'rss_bytes': config.RSS_BYTES}
_FORBIDDEN_PANEL_KEYS = frozenset({
    'state_pair_sha256', 'ciphertext_sha256', 'c8_sha256', 's7_sha256', 's6_sha256', 's5_sha256',
    'state_sha256', 'peeled_sha256', 'unmix_sha256', 's_hat_sha256', 'pair_sha256',
    'output_sha256',
})
_PANEL_KEYS = frozenset({
    'rows', 'key_id', 'key_sha256', 'difference', 'source_round', 'target_rounds',
    'oracle_round', 'split_rows', 'plaintext_sha256', 'mask_sha256', 'label_sha256',
    'peel_exact_blocks',
})
_PEEL_KEYS = frozenset({'total_blocks', 'exact_blocks', 'half0_exact', 'half1_exact',
                        'both_exact_pairs'})
_FLOW = (
    '公开 KAT 核对 4 组官方 31 轮向量双路径、3 点 R5/6/7/8 交叉一致性与 InvPLayer 代数阶；共 23 块',
    '两把固定合成 80 位密钥（routed64-v1 切片）共享固定 SHAKE 明文锚点、平衡掩码与标签',
    '单次 encrypt_prefixes 同步产出标准白化态 (S_5, S_6, S_7, C_8)；每半计 1 真实块',
    'public-unmix-r8 对 C_8 每半做零密钥 InvPLayer（末轮 K_9 白化阻断零密钥逆 S 盒）',
    'peeled-inv-1r/2r/3r 分别用冻结 Stage P1 逆剥离器独立作用于 C_8^0 与 C_8^1（不读标签）',
    'oracle-true-r5 用真实 S_5；六臂各以 WordResNet(2) 固定训练 20 轮',
    f'全部 {len(config.SLOTS)} 份权重严格回读且 DEV 通过后一次性开放共享 TEST 计分',
)
_SCOPE_ARMS = (
    '六臂共享同一组明文对、掩码、标签与 TEST 行索引。direct-r8 输入真实 8 轮含 K_9 白化密文 C_8；'
    'public-unmix-r8 对每半施加零密钥 InvPLayer；peeled-inv-1r/2r/3r 分别用冻结 Stage P1 逆剥离器'
    '将 C_8 逆剥 1/2/3 轮至 S_hat_7/S_hat_6/S_hat_5（左右半独立推理、误差原样保留）；'
    'oracle-true-r5 提供真实 5 轮状态 S_5 作为三轮剥离的经验上界参照。'
)
_SCOPE_LIMIT = ('本结果限于公开减轮 PRESENT-80（R8→R7/R6/R5）、固定合成两钥、给定差分与模型配方；'
                '不外推至完整 31 轮密码或跨密钥场景。')
_COLORS = {
    'direct-r8': '#246592',
    'public-unmix-r8': '#a64c26',
    'peeled-inv-1r': '#0d9488',
    'peeled-inv-2r': '#059669',
    'peeled-inv-3r': '#15803d',
    'oracle-true-r5': '#6b4f9e',
}
_TOKEN = re.compile(r'[A-Z][A-Z0-9_]{0,63}')
_PHASES = frozenset(('ADMISSION', 'DEVICE', 'RUNTIME', 'KAT', 'PANELS', 'TRAIN_PANEL', 'DEV_PANEL',
                     'TEST_PANEL', 'FIT', 'TRAIN', 'FINAL_SAVE', 'BEST_RELOAD', 'DEV', 'RELEASE',
                     'TEST', 'TEST_READBACK', 'KEY_COMPLETE', 'ACCOUNTING', 'COMPLETE'))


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
    recorded = _record(value)
    fields = {f'{status}_{unit}' for status in _STATUSES for unit in caps}
    optional = set(_RESOURCES) if counts else set()
    _require(fields <= recorded.keys() <= fields | optional, 'ledger shape')
    result = {field: _int(recorded[field]) for field in fields}
    for unit, cap in caps.items():
        _require(result[f'completed_{unit}'] <= result[f'attempted_{unit}'] <= cap, f'{unit} cap')
    for field in optional & recorded.keys():
        if field == 'rss_bytes' and recorded[field] is None and not succeeded:
            continue
        actual = _int(recorded[field]) if field == 'rss_bytes' else _number(recorded[field])
        _require(actual >= 0, field)
        within = actual <= _RESOURCES[field] if field == 'rss_bytes' else actual < _RESOURCES[field]
        _require(not succeeded or within, f'{field} cap')
    return result


def _panel(value: object, key: str, *,
           complete: bool) -> tuple[Record, dict[str, dict[str, Record]]]:
    panel = _record(value)
    _require(not (_FORBIDDEN_PANEL_KEYS & panel.keys()), 'keyed digest in panel audit')
    _require(panel.keys() == _PANEL_KEYS, 'panel shape')
    _require(_same(panel['key_id'], key) and key in config.KEY_IDS, 'panel key')
    _digest(panel['key_sha256'])
    _require(_same(panel['difference'], config.DIFFERENCE)
             and _same(panel['source_round'], config.SOURCE_ROUND)
             and _same(panel['target_rounds'], list(config.TARGET_ROUNDS))
             and _same(panel['oracle_round'], config.ORACLE_ROUND), 'panel recipe')
    splits = _record(panel['split_rows'])
    _require(splits.keys() == set(_SPLITS[:len(splits)])
             and (not complete or len(splits) == len(_SPLITS)), 'panel splits')
    _require(_same(splits, {split: config.SPLIT_ROWS[split] for split in splits})
             and _int(panel['rows']) == sum(config.SPLIT_ROWS[split] for split in splits),
             'panel sizes')
    for name in ('plaintext_sha256', 'mask_sha256', 'label_sha256'):
        split_digests = _record(panel[name])
        _require(split_digests.keys() == splits.keys(), 'split digests')
        for digest in split_digests.values():
            _digest(digest)
    peel = _record(panel['peel_exact_blocks'])
    _require(peel.keys() == splits.keys(), 'peel splits')
    claimed: dict[str, dict[str, Record]] = {}
    for split, split_val in peel.items():
        rows = config.SPLIT_ROWS[split]
        arm_map = _record(split_val)
        _require(arm_map.keys() == set(config.PEEL_ARMS), 'peel arm set')
        claimed[split] = {}
        for arm_name, entry_val in arm_map.items():
            entry = _record(entry_val)
            _require(entry.keys() == _PEEL_KEYS, 'peel shape')
            total, exact = _int(entry['total_blocks']), _int(entry['exact_blocks'])
            h0, h1, both = (_int(entry[name]) for name in ('half0_exact', 'half1_exact',
                                                            'both_exact_pairs'))
            _require(total == 2 * rows and exact == h0 + h1 and 0 <= h0 <= rows
                     and 0 <= h1 <= rows and max(0, h0 + h1 - rows) <= both <= min(h0, h1),
                     'peel exact bounds')
            claimed[split][arm_name] = entry
    return panel, claimed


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


def _fit(slot: str, value: object, digest: str | None, *, complete: bool) -> None:
    arm = _record(value)
    identity = {'parameters': config.PARAMETERS, 'trainable_parameters': config.PARAMETERS,
                'input_bits': config.INPUT_BITS,
                'checkpoint_identity': f'{config.METHOD}/{slot}/e{config.EPOCHS}'}
    _require(arm.keys() <= identity.keys() | {'train', 'epochs_completed', 'selected',
                                              'best_reloaded', 'dev'}, 'fit shape')
    if complete or identity.keys() & arm.keys():
        _require(all(_same(arm.get(name), item) for name, item in identity.items()),
                 'fit identity')
    train = arm.get('train', [])
    epochs = _int(arm.get('epochs_completed', 0))
    if type(train) is not list or len(train) != epochs or epochs > config.EPOCHS:
        raise ValueError('invalid saved training epochs')
    steps = config.steps_per_fit() // config.EPOCHS
    for epoch, value_ in enumerate(train, 1):
        point = _record(value_)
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


def _account(counts: dict[str, int], work: dict[str, int], *, committed_keys: int,
             kat_blocks: int, exact: bool) -> None:
    if exact:
        minimum, totals_by_kind = config.accounting(kat_blocks=kat_blocks)
        expected = cast(dict[str, int], dict(totals_by_kind))
    else:
        n_keys = committed_keys
        n_fits = n_keys * len(config.ARMS)
        total_pairs = n_keys * sum(config.SPLIT_ROWS.values())
        train_pres = n_fits * config.EPOCHS * config.SPLIT_ROWS['train']
        dev_pairs = n_fits * config.SPLIT_ROWS['dev']
        test_pairs = n_fits * config.SPLIT_ROWS['test']
        prefix = 2 * total_pairs
        pred_rows = len(config.PEEL_ARMS) * prefix
        minimum = {
            'fits': n_fits, 'train_presentations': train_pres,
            'dev_forward_pairs': dev_pairs, 'test_forward_pairs': test_pairs,
            'prefix_blocks': prefix, 'predictor_rows': pred_rows, 'kat_blocks': kat_blocks,
        }
        expected = {
            'real_blocks': prefix + kat_blocks, 'null_words': 0,
            'optimizer_updates': n_fits * config.steps_per_fit(),
            'forward_rows': train_pres + dev_pairs + test_pairs + pred_rows,
        }
    for status in _STATUSES:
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
            'real_blocks': ('prefix_blocks', 'kat_blocks'),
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


def _test_gate(summary: Record, archives: dict[str, str], counts: dict[str, int],
               work: dict[str, int], *, committed_keys: int, claimed_test_panels: int,
               complete: bool) -> None:
    arms = _record(summary.get('arms'))
    _require(arms.keys() == set(config.SLOTS) and archives.keys() == set(config.SLOTS),
             'admitted TEST slot set')
    for slot in config.SLOTS:
        arm = _record(arms[slot])
        _require(_int(arm.get('epochs_completed', 0)) == config.EPOCHS
                 and arm.get('best_reloaded') is True and 'selected' in arm
                 and score.valid_metrics(arm.get('dev'), config.SPLIT_ROWS['dev']),
                 f'admitted TEST fit {slot}')
    expected_updates = len(config.SLOTS) * config.steps_per_fit()
    pre_blocks = 2 * len(config.KEY_IDS) * (
        config.SPLIT_ROWS['train'] + config.SPLIT_ROWS['dev'])
    pre_pred = len(config.PEEL_ARMS) * pre_blocks
    test_blocks = 2 * max(committed_keys, claimed_test_panels) * config.SPLIT_ROWS['test']
    test_pred = len(config.PEEL_ARMS) * test_blocks
    test_forward_min = committed_keys * len(config.ARMS) * config.SPLIT_ROWS['test']
    test_forward_max = claimed_test_panels * len(config.ARMS) * config.SPLIT_ROWS['test']
    for status in _STATUSES:
        _require(counts[f'{status}_optimizer_updates'] == expected_updates,
                 'admitted TEST optimizer updates')
        minimum = {
            'fits': len(config.SLOTS),
            'train_presentations': len(config.SLOTS) * config.EPOCHS * config.SPLIT_ROWS['train'],
            'dev_forward_pairs': len(config.SLOTS) * config.SPLIT_ROWS['dev'],
            'test_forward_pairs': test_forward_min,
            'prefix_blocks': pre_blocks + test_blocks,
            'predictor_rows': pre_pred + test_pred,
            'kat_blocks': config.KAT_BLOCK_LIMIT,
        }
        for unit, value in minimum.items():
            _require(work[f'{status}_{unit}'] >= value, f'admitted TEST minimum {unit}')
        _require(work[f'{status}_test_forward_pairs'] <= test_forward_max,
                 'admitted TEST forward upper bound')
    if complete:
        _require(summary.get('phase') == 'COMPLETE', 'admitted TEST phase')


def _device(summary: Record, *, complete: bool) -> None:
    if 'device' not in summary:
        _require(not complete, 'device record')
        return
    device = _record(summary['device'])
    _require(device.keys() == {'logical_device', 'physical_gpu_index', 'uuid', 'name',
                               'total_bytes', 'visible_count', 'free_bytes'}, 'device shape')
    _require(_same(device['logical_device'], config.GPU_DEVICE)
             and _same(device['physical_gpu_index'], config.GPU_PHYSICAL_INDEX)
             and _same(device['uuid'], config.GPU_UUID)
             and _same(device['name'], config.GPU_NAME)
             and _same(device['visible_count'], 1)
             and _int(device['total_bytes']) > 0
             and _int(device['free_bytes']) >= config.GPU_FREE_BYTES, 'device identity')


def _evidence(summary: Record, archives: dict[str, str], *, complete: bool, fallback: bool
              ) -> tuple[dict[str, dict[str, dict[str, Record]]], dict[str, Record],
                         dict[str, dict[str, dict[str, Record]]], int, dict[str, Record]]:
    commits = _record(summary.get('keys', {}))
    _require(commits.keys() == set(config.KEY_IDS[:len(commits)])
             and (not complete or len(commits) == len(config.KEY_IDS)), 'committed keys')
    panels = {} if fallback else _record(summary.get('panel_audit'))
    _require(panels.keys() == set(config.KEY_IDS[:len(panels)])
             and (not complete or panels.keys() == commits.keys()), 'ordered panel audits')
    claimed_peel: dict[str, dict[str, dict[str, Record]]] = {}
    claimed_panels: dict[str, Record] = {}
    for key, value in panels.items():
        claimed_panels[key], claimed_peel[key] = _panel(value, key, complete=False)
    arms = {} if fallback else _record(summary.get('arms'))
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
    committed_peel: dict[str, dict[str, dict[str, Record]]] = {}
    for key in config.KEY_IDS:
        if key not in commits:
            continue
        entry = _record(commits[key])
        _require(entry.keys() == {'panel_audit', 'test'}, 'committed key')
        panel, committed_peel[key] = _panel(entry['panel_audit'], key, complete=True)
        _require(fallback or _same(panel, panels.get(key)), 'committed panel binding')
        _require(score.valid_test(entry['test'], config.SPLIT_ROWS['test']), 'TEST aggregate')
        outcomes[key] = _record(entry['test'])
    allowed = {slot for slot in config.SLOTS if slot.split('-', 1)[0] in panels or fallback}
    finished = {slot for slot in config.SLOTS if slot.split('-', 1)[0] in commits}
    _require(arms.keys() <= allowed and archives.keys() <= allowed and finished <= archives.keys()
             and (fallback or finished <= arms.keys()), 'key slots')
    for slot, value in arms.items():
        _fit(slot, value, archives.get(slot), complete=slot in finished)
    return ((committed_peel if fallback else claimed_peel), outcomes, committed_peel, kat_blocks,
            claimed_panels)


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


def _results(page: _Page, outcomes: dict[str, Record]) -> None:
    page.heading('共享 TEST 计分')
    if not outcomes:
        page.text('暂无已提交的 TEST 聚合。')
        return
    accuracy: list[Row] = []
    paired: list[Row] = []
    bars: list[str] = []
    left, width, top, pitch = 285, 460, 20, 28
    for key, outcome in outcomes.items():
        for arm in config.ARMS:
            metric = _record(_record(outcome['arms'])[arm])
            interval = _record(_record(outcome['accuracy_intervals'])[arm])
            value = _number(metric['accuracy'])
            lo, hi = (_number(interval[k]) for k in ('ci_lo', 'ci_hi'))
            y = top + pitch * len(accuracy)
            bars.append(f'<text x="12" y="{y + 14}">{escape(f"{key} {arm}")}</text>'
                        f'<rect x="{left}" y="{y}" width="{width * value:.3f}" '
                        f'height="18" fill="{_COLORS[arm]}"/>'
                        f'<text x="{left + width + 12}" y="{y + 14}">{value:.4%}</text>')
            accuracy.append((key, arm, str(_int(metric['correct'])), str(_int(metric['rows'])),
                             f'{value:.4%}', f'[{lo:.4%}, {hi:.4%}]'))
        for value_ in _record(outcome['paired']).values():
            pair = _record(value_)
            change, lo, hi = (100 * _number(pair[k]) for k in ('difference', 'ci_lo', 'ci_hi'))
            paired.append((key, f'{pair["candidate"]} − {pair["baseline"]}',
                           str(_int(pair['wins'])), str(_int(pair['losses'])),
                           f'{change:+.4f}', f'[{lo:+.4f}, {hi:+.4f}]'))
    end = top + pitch * len(accuracy)
    middle = left + width / 2
    bars.append(f'<path d="M{middle} 8V{end}" stroke="#182637" stroke-dasharray="4 4"/>'
                f'<text x="{middle - 16}" y="{end + 17}">50%</text>')
    page.text(f'双钥 Hoeffding–Bonferroni 同时 95% 区间族共 {config.CI_FAMILY} 项。')
    page.graph('accuracy-chart', 'TEST 准确率',
               _svg('accuracy-chart', 'TEST 准确率', end + 28, bars))
    page.table(('钥', '臂', '命中数', 'TEST 对数', '准确率', '同时区间'), accuracy)
    page.table(('钥', '配对对比', '胜', '负', '百分点差', '同时区间（百分点）'), paired)


def _peel_table(page: _Page, peel: dict[str, dict[str, dict[str, Record]]]) -> None:
    rows: list[Row] = []
    for key in config.KEY_IDS:
        for split in _SPLITS:
            split_map = peel.get(key, {}).get(split)
            if split_map is None:
                continue
            for arm in config.PEEL_ARMS:
                entry = split_map.get(arm)
                if entry is not None:
                    total = _int(entry['total_blocks'])
                    exact = _int(entry['exact_blocks'])
                    rows.append((key, split, arm, str(total), str(exact),
                                 str(_int(entry['half0_exact'])), str(_int(entry['half1_exact'])),
                                 str(_int(entry['both_exact_pairs'])), f'{exact / total:.4%}'))
    if rows:
        page.heading('冻结逆剥离器整块命中（聚合）')
        page.text('整块命中指冻结 Stage P1 逆剥离器输出与真实中间态（S_7/S_6/S_5）64 位完全相等；'
                  '左右半独立推理，误差按块保留。')
        page.table(('钥', '划分', '剥离臂', '总块数', '整块命中', '半 0 命中', '半 1 命中',
                    '双半命中对', '命中率'), rows)


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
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
    _device(summary, complete=complete)
    archives = _archives(saved.get('artifacts'))
    if complete:
        _require(archives.keys() == set(config.SLOTS), 'complete checkpoint set')
    claimed, outcomes, _, kat, claimed_panels = _evidence(
        summary, archives, complete=complete, fallback=fallback)
    if outcomes and not fallback:
        _require(summary.get('test_admitted') is True, 'TEST admission')
    count_caps = cast(dict[str, int], dict(config.count_caps()))
    counts = _ledger(saved.get('counts'), count_caps, counts=True, succeeded=complete)
    work = {} if fallback else _ledger(summary.get('work'), config.work_caps())
    claimed_test_panels = sum(
        1 for panel in claimed_panels.values() if 'test' in _record(panel.get('split_rows')))
    if not fallback and summary.get('test_admitted') is True:
        _require(kat == config.KAT_BLOCK_LIMIT, 'admitted TEST KAT binding')
        _test_gate(summary, archives, counts, work, committed_keys=len(outcomes),
                   claimed_test_panels=claimed_test_panels, complete=complete)
    elif not fallback:
        pre_blocks = 2 * len(config.KEY_IDS) * (
            config.SPLIT_ROWS['train'] + config.SPLIT_ROWS['dev'])
        pre_pred = len(config.PEEL_ARMS) * pre_blocks
        _require(not outcomes and claimed_test_panels == 0
                 and summary.get('phase') not in ('TEST_PANEL', 'TEST', 'KEY_COMPLETE',
                                                  'ACCOUNTING', 'COMPLETE')
                 and summary.get('active_panel') != 'test', 'unadmitted TEST state')
        for status_key in _STATUSES:
            _require(work[f'{status_key}_test_forward_pairs'] == 0
                     and work[f'{status_key}_prefix_blocks'] <= pre_blocks
                     and work[f'{status_key}_predictor_rows'] <= pre_pred,
                     'unadmitted TEST work')
    if fallback and outcomes:
        _require(archives.keys() == set(config.SLOTS), 'fallback TEST slot set')
        pre_real = 2 * len(config.KEY_IDS) * (
            config.SPLIT_ROWS['train'] + config.SPLIT_ROWS['dev'])
        pre_updates = len(config.SLOTS) * config.steps_per_fit()
        pre_forward = len(config.SLOTS) * (
            config.EPOCHS * config.SPLIT_ROWS['train'] + config.SPLIT_ROWS['dev'])
        pre_predictor = len(config.PEEL_ARMS) * pre_real
        test_blocks = 2 * len(outcomes) * config.SPLIT_ROWS['test']
        test_forward = len(outcomes) * len(config.ARMS) * config.SPLIT_ROWS['test']
        test_predictor = len(config.PEEL_ARMS) * test_blocks
        for status_key in _STATUSES:
            _require(counts[f'{status_key}_real_blocks']
                     >= pre_real + test_blocks + config.KAT_BLOCK_LIMIT,
                     'fallback TEST real_blocks')
            _require(counts[f'{status_key}_optimizer_updates'] >= pre_updates,
                     'fallback TEST updates')
            _require(counts[f'{status_key}_forward_rows']
                     >= pre_forward + test_forward + pre_predictor + test_predictor,
                     'fallback TEST forward_rows')
    _account(counts, work, committed_keys=len(outcomes), kat_blocks=kat, exact=complete)

    page = _Page()
    page.text(f'{status} / {reason} · 保存来源 {binding["run_ref"]} '
              f'· SHA-256 {binding["run_sha256"]}')
    page.heading('方法与范围')
    page.text(f'每钥 {len(config.ARMS)} 臂，端点固定为 R{config.SOURCE_ROUND}→'
              f'R7/R6/R5（差分 0x{config.DIFFERENCE:X}）。')
    page.graph('method-flow', '方法与门禁流程', _flow_svg())
    page.text(_SCOPE_ARMS)
    page.text(_SCOPE_LIMIT)
    split = config.SPLIT_ROWS
    page.text(f'每臂 TRAIN {split["train"]:,} 对，DEV {split["dev"]:,} 对，'
              f'TEST {split["test"]:,} 对；六臂共用同一组行索引。')
    _peel_table(page, claimed)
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


def validate_complete(saved: dict[str, object]) -> None:
    record = _record(saved)
    _require(record.get('status') == 'SUCCEEDED', 'completion status')
    report_files(record)
