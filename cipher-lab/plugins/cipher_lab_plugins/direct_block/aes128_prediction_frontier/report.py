"""Render phase-one aggregates from the saved RunStore snapshot in memory."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from typing import TypedDict, cast

from . import config
from .score import valid_metrics

_TITLE = 'AES-128 第 1–4 轮绝对输出预测'
_SHA = re.compile(r'[0-9a-f]{64}')
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
_STATUSES = ('SUCCEEDED', 'FAILED', 'STOPPED', 'ALARM', 'RUNNING')
_NEAR_LO, _NEAR_HI, _GAIN_LIMIT = .49, .51, .005
_SPLITS = ('train', 'dev', 'test')
_FLOW = '''公开 NIST KAT 核对初始 AddRoundKey、第 1–4 轮结束状态与 10 轮密文
  ↓
每把合成钥的 128 位明文（同钥跨轮复用划分）
  ├─ 模型侧 → 字节 MLP → 公开 ShiftRows 接线 → 列 MLP 与全局残差 → 128 logits
  └─ 标签侧 → 明文 + 合成钥 → 完整非末轮（含 MixColumns）→ 128 位真实状态
  ↓
TRAIN 拟合与常量基线 → 保存并严格回读 e20 → DEV 验证 → TEST → 保存每槽聚合'''
_CSS = '''
body{margin:0;background:#f1f5f9;color:#172c42;font:16px/1.6 Geist,system-ui,sans-serif}
main{margin:auto;max-width:1160px;padding:clamp(12px,3vw,32px)}
h1,h2,h3{line-height:1.3} a{color:#174987} code,td{font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto} table{border-collapse:collapse;width:100%;background:white}
caption,th,td{text-align:left} th,td{border-bottom:1px solid #dbe4ee;padding:.4rem .65rem}
thead th{background:#e2ebf5} td{white-space:nowrap} pre{overflow:auto;padding:16px;background:white}
figure{margin:0 0 1rem;padding:1rem;background:white} figcaption{margin-top:.5rem}
.plot{display:grid;grid-template-columns:max-content minmax(110px,1fr) max-content;
 align-items:center;gap:.35rem .7rem;font-variant-numeric:tabular-nums}
.track{position:relative;height:1rem;background:#f1f5f9}
.band,.interval,.dot{position:absolute;display:block} .band{height:100%;background:#dce9db}
.interval{top:calc(50% - 1px);height:2px;background:#21598a}
.dot{top:50%;width:.55rem;height:.55rem;border-radius:50%;background:#123759;
 transform:translate(-50%,-50%)}
'''


class _Bits(TypedDict):
    correct_bits: int
    total_bits: int
    accuracy: float


class _Counts(_Bits):
    rows: int
    correct_blocks: int
    block_accuracy: float
    bce: float
    bytes: list[_Bits]


class _Model(_Counts):
    ci_lo: float
    ci_hi: float


class _Metrics(TypedDict):
    model: _Model
    constant: _Counts
    bce_gain: float


class _Panel(TypedDict):
    rows: int
    plaintext_sha256: str


@dataclass(frozen=True, slots=True)
class _Cell:
    dev: _Metrics
    test: _Metrics
    audit: dict[str, _Panel]
    model_sha: str


def _record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if type(value) is dict else {}


def _digest(value: object) -> bool:
    return type(value) is str and _SHA.fullmatch(value) is not None


def _source(saved: dict[str, object]) -> dict[str, object]:
    run_id, ref, digest = (saved.get(key) for key in ('run_id', 'run_ref', 'run_sha256'))
    if (type(run_id) is not str or not _TOKEN.fullmatch(run_id)
            or type(ref) is not str or ref != f'data/{run_id}/run.json' or not _digest(digest)):
        raise ValueError('invalid public report provenance')
    return dict(schema=1, run_id=run_id, run_ref=ref, run_sha256=digest)


def _model_ref(slot: str) -> str:
    return f'model/{slot}.pt'


def _model_sha(slot: str, artifacts: dict[str, object], arms: dict[str, object], *,
               checkpoint_bytes: int = config.CHECKPOINT_BYTES,
               expected_method: str | None = None) -> str | None:
    ref = _model_ref(slot)
    meta = _record(artifacts.get(ref))
    size, sha = meta.get('bytes'), meta.get('sha256')
    if (meta.get('kind') != 'model' or type(size) is not int
            or not 0 < size <= checkpoint_bytes or not _digest(sha)):
        return None
    if expected_method is not None and _record(arms.get(slot)).get(
        'checkpoint_identity'
    ) != f'{expected_method}/{slot}/e20':
        return None
    # RunStore may preserve committed cells but drop arms on an artifact failure.
    if arms:
        arm = _record(arms.get(slot))
        selected = _record(arm.get('selected'))
        epoch, step = selected.get('epoch'), selected.get('step')
        if (arm.get('best_reloaded') is not True or selected.get('ref') != ref
                or selected.get('sha256') != sha or type(epoch) is not int
                or epoch != config.EPOCHS or type(step) is not int
                or step != config.steps_per_fit()):
            return None
    return cast(str, sha)


def _cell(value: object, model_sha: str | None) -> _Cell | None:
    cell = _record(value)
    audit = _record(cell.get('panel_audit'))
    if (model_sha is None or set(cell) != {'dev', 'test', 'panel_audit'}
            or set(audit) != set(_SPLITS)):
        return None
    for split in _SPLITS:
        panel = _record(audit[split])
        rows = panel.get('rows')
        if (type(rows) is not int or rows != config.SPLIT_ROWS[split]
                or not _digest(panel.get('plaintext_sha256'))):
            return None
    dev, test = cell['dev'], cell['test']
    if not valid_metrics(dev, config.SPLIT_ROWS['dev']):
        return None
    if not valid_metrics(test, config.SPLIT_ROWS['test']):
        return None
    return _Cell(cast(_Metrics, dev), cast(_Metrics, test),
                 cast(dict[str, _Panel], audit), model_sha)


def _key_audit(summary: dict[str, object]) -> dict[str, object] | None:
    if 'key_audit' not in summary:
        return None
    audit = _record(summary['key_audit'])
    if (set(audit) != {'key_ids', 'key_batch_sha256'}
            or type(audit['key_ids']) is not list or audit['key_ids'] != ['K01', 'K02']
            or not _digest(audit['key_batch_sha256'])):
        raise ValueError('invalid public key audit')
    return audit


def _identity(summary: dict[str, object], expected_method: str | None,
              expected_model_identity: str | None) -> None:
    if expected_method is None and expected_model_identity is None:
        if (summary.get('model_identity') is not None
                or 'method' in summary and summary['method'] != config.METHOD):
            raise ValueError('invalid AES-128 model identity')
    if (expected_method is not None and summary.get('method') != expected_method
            or expected_model_identity is not None
            and summary.get('model_identity') != expected_model_identity):
        raise ValueError('invalid AES-128 model identity')


def validate_complete(saved: dict[str, object], *, expected_method: str | None = None,
                      expected_model_identity: str | None = None,
                      checkpoint_bytes: int = config.CHECKPOINT_BYTES) -> None:
    """Require complete persisted cells, fixed-final checkpoints, and exact work.

    Used before the owner finalizes success as well as by the saved-only renderer.
    No scientific computation or checkpoint decoding occurs here.
    """
    summary = _record(saved.get('summary'))
    _identity(summary, expected_method, expected_model_identity)
    cells, arms = (_record(summary.get(field)) for field in ('cells', 'arms'))
    artifacts = _record(saved.get('artifacts'))
    if set(cells) != set(config.SLOTS) or any(
        _cell(cells[slot], _model_sha(slot, artifacts, arms, checkpoint_bytes=checkpoint_bytes,
                                    expected_method=expected_method)) is None
        for slot in config.SLOTS
    ):
        raise ValueError('successful AES-128 report requires eight valid saved cells')
    if (set(arms) != set(config.SLOTS) or summary.get('phase') != 'COMPLETE'
            or 'active_slot' not in summary or summary['active_slot'] is not None
            or summary.get('public_kat') != 'PASSED'
            or type(summary.get('kat_blocks')) is not int
            or summary['kat_blocks'] != config.KAT_BLOCKS
            or not _digest(summary.get('source_sha256'))
            or any(type(summary.get(field)) is not int or summary[field] != 0
                   for field in ('retry_count', 'dev_selections'))
            or summary.get('key_audit') is None):
        raise ValueError('successful AES-128 report requires complete execution evidence')
    _key_audit(summary)
    source = _record(saved.get('source'))
    canonical = json.dumps(source, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    if not source or sha256(canonical.encode()).hexdigest() != summary['source_sha256']:
        raise ValueError('successful AES-128 report requires complete source binding')
    for slot in config.SLOTS:
        arm = _record(arms[slot])
        if (type(arm.get('epochs_completed')) is not int
                or arm['epochs_completed'] != config.EPOCHS):
            raise ValueError('successful AES-128 report requires complete e20 fits')
    recipe, policy, counts = (_record(saved.get(field)) for field in ('recipe', 'policy', 'counts'))
    if (expected_model_identity is not None or expected_method is not None) and (
        type(recipe.get('checkpoint_bytes')) is not int
        or recipe['checkpoint_bytes'] != checkpoint_bytes
    ):
        raise ValueError('invalid AES-128 checkpoint byte limit')
    caps = config.count_caps(kat_blocks=config.KAT_BLOCKS)
    if (recipe.get('count_caps') != config.count_caps()
            or type(recipe.get('kat_blocks')) is not int
            or recipe['kat_blocks'] != config.KAT_BLOCKS
            or any(type(policy.get(unit)) is not int or policy[unit] != amount
                   or any(type(counts.get(f'{stage}_{unit}')) is not int
                          or counts[f'{stage}_{unit}'] != amount
                          for stage in ('attempted', 'completed'))
                   for unit, amount in caps.items())):
        raise ValueError('successful AES-128 report requires complete exact work counts')


def _boundary(cells: dict[str, _Cell]) -> str:
    for rounds in config.ROUNDS:
        scores = [cells[slot].test for key in config.KEYS
                  if (slot := f'r{rounds}-k{key:02d}') in cells]
        if len(scores) == len(config.KEYS) and all(
            _NEAR_LO <= score['model']['ci_lo'] <= score['model']['ci_hi'] <= _NEAR_HI
            and score['bce_gain'] <= _GAIN_LIMIT for score in scores
        ):
            return f'本配置首个满足近随机条件的已测轮为第 {rounds} 轮。'
    if len(cells) < len(config.SLOTS):
        return '已保存的 TEST 证据不足以确定本配置的近随机边界。'
    return '本配置已测各轮均未同时满足两把钥的近随机条件。'


def _bits(value: _Bits) -> str:
    return (f"{value['correct_bits']:,} / {value['total_bits']:,}"
            f" ({value['accuracy']:.4%})")


def _blocks(value: _Counts) -> str:
    return (f"{value['correct_blocks']:,} / {value['rows']:,}"
            f" ({value['block_accuracy']:.4%})")


def _interval(value: _Model) -> str:
    return f"[{value['ci_lo']:.4%}, {value['ci_hi']:.4%}]"


def _result_row(slot: str, metrics: _Metrics) -> tuple[str, ...]:
    model, constant = metrics['model'], metrics['constant']
    return (slot, '已保存', _bits(model), _blocks(model), _interval(model),
            f"{model['bce']:.9g}", _bits(constant), _blocks(constant),
            f"{constant['bce']:.9g}", f"{metrics['bce_gain']:+.9g}")


def _plot(cells: dict[str, _Cell]) -> str:
    """Plot saved TEST intervals, with the exact-block counts beside each interval."""
    models = [cell.test['model'] for cell in cells.values()]
    if not models:
        return ''
    left = min(_NEAR_LO, *(model['ci_lo'] for model in models))
    right = max(_NEAR_HI, *(model['ci_hi'] for model in models))

    def x(value: float) -> float:
        return 100 * (value - left) / (right - left)

    band = f'left:{x(_NEAR_LO):.6f}%;width:{x(_NEAR_HI) - x(_NEAR_LO):.6f}%'
    rows = []
    for slot, cell in cells.items():
        model = cell.test['model']
        lo, hi, center = (x(model[field]) for field in ('ci_lo', 'ci_hi', 'accuracy'))
        rows.append(
            f'<span>{slot}</span><div class="track" role="img" '
            f'aria-label="TEST 逐位区间 {_interval(model)}">'
            f'<span class="band" style="{band}"></span>'
            f'<span class="interval" style="left:{lo:.6f}%;width:{hi - lo:.6f}%"></span>'
            f'<span class="dot" style="left:{center:.6f}%"></span></div>'
            f'<span>{model["correct_blocks"]:,} / {model["rows"]:,}</span>'
        )
    return ('<figure id="test-plot" class="scroll"><div class="plot"><strong>槽</strong>'
            '<strong>逐位准确率及区间</strong><strong>整块全对</strong>'
            + ''.join(rows) + '</div><figcaption>'
            f'横轴范围 {left:.4%}–{right:.4%}。阴影标出 49%–51%。</figcaption></figure>')


def report_files(saved: dict[str, object], *, expected_method: str | None = None,
                 expected_model_identity: str | None = None, title: str = _TITLE,
                 flow: str = _FLOW, model_description: str = '相同轻量字节接线 MLP',
                 checkpoint_bytes: int = config.CHECKPOINT_BYTES) -> dict[str, bytes]:
    """Validate and render only committed evidence, with RunStore schema-1 binding."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    _identity(summary, expected_method, expected_model_identity)
    status = saved.get('status')
    status = status if type(status) is str and status in _STATUSES else 'UNKNOWN'
    raw_cells = _record(summary.get('cells'))
    if set(raw_cells) - set(config.SLOTS):
        raise ValueError('unknown AES-128 report slot')
    artifacts = _record(saved.get('artifacts'))
    arms = _record(summary.get('arms'))
    cells: dict[str, _Cell] = {}
    for slot in config.SLOTS:
        if slot not in raw_cells:
            continue
        cell = _cell(raw_cells[slot], _model_sha(slot, artifacts, arms,
                     checkpoint_bytes=checkpoint_bytes, expected_method=expected_method))
        if cell is not None:
            cells[slot] = cell
    if status == 'SUCCEEDED':
        validate_complete(saved, expected_method=expected_method,
                          expected_model_identity=expected_model_identity,
                          checkpoint_bytes=checkpoint_bytes)
    key_audit = _key_audit(summary)

    md = [f'# {title}', '']
    page = ['<!doctype html>', '<html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{escape(title)}</title><style>{_CSS}</style></head><body><main>'
            f'<h1>{escape(title)}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def heading(text: str, *, anchor: str = '', level: int = 2) -> None:
        md.extend((f'{"#" * level} {text}', ''))
        attr = f' id="{anchor}"' if anchor else ''
        page.append(f'<h{level}{attr}>{escape(text)}</h{level}>')

    def table(columns: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
        for row in (columns, ('---',) * len(columns), *rows):
            md.append('| ' + ' | '.join(row) + ' |')
        md.append('')
        head = ''.join(f'<th scope="col">{escape(label)}</th>' for label in columns)
        body = ''.join(f'<tr><th scope="row">{escape(label)}</th>'
                       + ''.join(f'<td>{escape(value)}</td>' for value in values) + '</tr>'
                       for label, *values in rows)
        page.append(f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
                    f'<tbody>{body}</tbody></table></div>')

    paragraph(f'运行状态 {status}。有效已保存槽 {len(cells)} / {len(config.SLOTS)}。')
    details = [value for field in ('phase', 'reason')
               if type(value := summary.get(field)) is str and _TOKEN.fullmatch(value)]
    if details:
        paragraph('执行记录 · ' + ' · '.join(details))
    paragraph(_boundary(cells))
    heading('方法')
    md.extend(('```text', flow, '```', ''))
    page.append(f'<figure id="method-flow"><pre>{escape(flow)}</pre></figure>')
    sizes = config.SPLIT_ROWS
    paragraph(f"每槽使用 {sizes['train']:,} 条 TRAIN、{sizes['dev']:,} 条 DEV、"
              f"{sizes['test']:,} 条 TEST。字节采用 NIST 顺序，字节内为 MSB0。"
              '每个输出位按 logit ≥ 0 判为 1，128 位均正确才计一次整块全对。')
    paragraph(f'所有槽采用{model_description}、FP32 RMSprop、batch {config.BATCH_SIZE}、'
              f'初始化 {config.INIT_SEED}、批序 {config.ORDER_SEED} 与固定 e{config.EPOCHS}。'
              'DEV 用于核查固定末轮权重的表现。TRAIN 逐位多数作为准确率基线（平票取 0），'
              'Jeffreys 平滑的 TRAIN 逐位频率作为 BCE 基线。BCE 单位为纳特，改善量为基线减模型。')
    paragraph('每条明文的正确位比例构成一个观测。对 TEST 的八槽构造 Hoeffding 同时双侧 95% '
              '区间。按轮次查看两把钥，二者的逐位区间均完全落入 49%–51% 且 BCE 改善均 ≤ 0.005 '
              '时，该轮满足近随机条件。判断使用未格式化的保存值。')
    paragraph('解释范围限于这两把固定合成钥、当前输入划分、模型与训练配方。'
              '整块命中数供第二阶段估计候选覆盖，第二阶段需要独立的新样本。')

    columns = ('槽（轮次 / 钥）', '状态', '模型正确位', '模型整块全对', '逐位区间', '模型 BCE',
               '基线正确位', '基线整块全对', '基线 BCE', 'BCE 改善')
    for split in ('test', 'dev'):
        heading(f'{split.upper()} 逐位与整块结果', anchor=f'{split}-results')
        if split == 'test' and cells:
            md.extend(('[TEST 结果图](index.html#test-plot)', ''))
            page.append(_plot(cells))
        if split == 'dev':
            paragraph('DEV 区间供诊断，近随机条件只使用 TEST。')
        rows = []
        for slot in config.SLOTS:
            if slot in cells:
                metrics = cells[slot].test if split == 'test' else cells[slot].dev
                rows.append(_result_row(slot, metrics))
            else:
                label = '证据无效' if slot in raw_cells else '未保存'
                rows.append((slot, label, *('—',) * (len(columns) - 2)))
        table(columns, rows)

    heading('字节组准确率')
    if not cells:
        paragraph('暂无有效的字节组结果。')
    for slot, cell in cells.items():
        heading(slot, level=3)
        table(('字节（0–15）', 'TEST 模型', 'TEST 基线', 'DEV 模型', 'DEV 基线'), [
            (f'{index:02d}', *(_bits(metrics[arm]['bytes'][index])
                               for metrics in (cell.test, cell.dev)
                               for arm in ('model', 'constant')))
            for index in range(config.BLOCK_BYTES)
        ])

    heading('执行量与来源')
    work = config.work_caps()
    caps = config.count_caps()
    paragraph(f"计划 {work['fits']} 次拟合、{caps['optimizer_updates']:,} 次更新与 "
              f"{caps['forward_rows']:,} 条前向（TRAIN {work['train_presentations']:,}、"
              f"DEV {work['dev_forward_rows']:,}、TEST {work['test_forward_rows']:,}）。"
              f"预测标签预算 {work['label_blocks']:,} 块。recipe.count_caps 为预测工作上限，"
              f"不含公开 KAT；执行 policy.real_blocks 加入 {config.KAT_BLOCKS} 块 KAT，"
              f"总上限为 {caps['real_blocks'] + config.KAT_BLOCKS:,} 块。")
    counts = _record(saved.get('counts'))
    units = [('optimizer_updates', '优化器更新'), ('forward_rows', '前向行'),
             ('real_blocks', '标签与公开 KAT 计量块')]

    def count(value: object) -> str:
        return f'{value:,}' if type(value) is int and 0 <= value < 2**63 else '—'

    if counts:
        table(('计量项', '尝试', '完成'), [
            (label, count(counts.get(f'attempted_{unit}')), count(counts.get(f'completed_{unit}')))
            for unit, label in units
        ])
    kat = summary.get('kat_blocks')
    if type(kat) is int and kat == config.KAT_BLOCKS and summary.get('public_kat') == 'PASSED':
        paragraph(f'公开 KAT 已保存通过记录（{kat} 块）。')
    if key_audit is not None:
        paragraph('私有归档的公开身份：K01、K02 · key_batch_sha256 '
                  f"{key_audit['key_batch_sha256']}。原始钥及归档文件内容不进入报告。")
    if expected_model_identity is not None:
        paragraph(f'模型身份 {expected_model_identity}')
        paragraph(f'模型工件大小上限 {checkpoint_bytes:,} bytes；不是实际模型大小。')
        if cells:
            table(('槽', '模型工件实际 bytes', '上限 bytes'), [
                (slot, f"{_record(artifacts[_model_ref(slot)])['bytes']:,}",
                 f'{checkpoint_bytes:,}') for slot in cells
            ])
    paragraph(f"保存记录 {source['run_ref']} · SHA-256 {source['run_sha256']}")
    release = summary.get('source_sha256')
    if _digest(release):
        paragraph(f'保存的发布源码 SHA-256 {release}')
    md.extend(('[来源 JSON](source.json)', ''))
    page.append('<p><a href="source.json">来源 JSON</a></p>')
    if cells:
        table(('槽', f'e{config.EPOCHS} 模型引用', '模型 SHA-256'), [
            (slot, _model_ref(slot), cell.model_sha) for slot, cell in cells.items()
        ])
        table(('槽', '划分', '行数', '明文 SHA-256'), [
            (slot, split.upper(), f"{cell.audit[split]['rows']:,}",
             cell.audit[split]['plaintext_sha256'])
            for slot, cell in cells.items() for split in _SPLITS
        ])
    paragraph('报告读取已保存的聚合指标和摘要。')
    page.append('</main></body></html>')
    return {
        'report.md': '\n'.join(md).encode(),
        'index.html': ('\n'.join(page) + '\n').encode(),
        'source.json': (json.dumps(source, sort_keys=True, separators=(',', ':')) + '\n').encode(),
    }
