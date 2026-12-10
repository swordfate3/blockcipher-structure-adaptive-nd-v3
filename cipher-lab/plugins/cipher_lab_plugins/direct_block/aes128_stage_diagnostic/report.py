"""Two-target saved-only validation and Chinese report; no runtime/CLI/data imports."""
from __future__ import annotations

import json
import re
from hashlib import sha256
from html import escape
from math import isfinite
from typing import Any, cast

from cipher_lab.config import Policy

from ..cube_compare import config as hardware
from . import config, reference, score

_SPLITS = ('train', 'dev', 'test')
_SHA = re.compile(r'[0-9a-f]{64}')
_FLOW = '''公开 KAT（3 块）→ K01 原有序明文面板
  ├─ A 标签侧：P XOR K0（initial_ark）
  ├─ B 标签侧：S(P XOR K0)，原字节序，未 SR/MC/K1（subbytes）
  └─ 模型侧：只有 P → 32×4-bit tokens → 3×2×300 残差 LSTM → 128 logits
每目标独立 build(73)，不加载旧权重、不做教师／课程
TRAIN → durable e20 SHA／严格回读 → 保留的完整 TRAIN 评价
→ DEV 有效评分 → 再核 SHA → 一次 TEST → 再核 SHA → 原子提交
C：历史完整 R1，仅引用已保存聚合，不训练、不补算。'''
_CSS = '''body{font:16px/1.6 system-ui;background:#f1f5f9;color:#172c42}
main{max-width:1200px;margin:auto;padding:20px}table{border-collapse:collapse;background:white}
th,td{padding:5px 9px;border:1px solid #ddd;white-space:nowrap}.scroll{overflow:auto}
pre{white-space:pre-wrap}svg{width:100%;height:auto;background:white}figure{margin:1em 0}'''


def _record(value: object) -> dict[str, object]:
    return cast(dict[str, object], value) if type(value) is dict else {}


def _digest(value: object) -> bool:
    return type(value) is str and _SHA.fullmatch(value) is not None


def _integer(value: object, expected: int) -> bool:
    return type(value) is int and value == expected


def _loss(value: object) -> bool:
    return type(value) is float and isfinite(value) and value >= 0.


def _identity(saved: dict[str, object]) -> dict[str, object]:
    summary = _record(saved.get('summary'))
    if (summary.get('method') != config.METHOD
            or summary.get('model_identity') != config.MODEL_IDENTITY):
        raise ValueError('invalid stage diagnostic method/model identity')
    source = _record(saved.get('source'))
    canonical = json.dumps(source, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    if (not source or any(not _digest(v) for v in source.values())
            or sha256(canonical.encode()).hexdigest() != summary.get('source_sha256')):
        raise ValueError('invalid stage diagnostic source binding')
    return summary


def _history() -> dict[str, object]:
    value = reference.public_reference()
    if (value.get('run_id') != config.HISTORICAL_RUN_ID
            or value.get('run_sha256') != config.HISTORICAL_RUN_SHA256
            or value.get('key_batch_sha256') != config.KEY_BATCH_SHA256
            or value.get('plaintext_sha256') != config.PLAINTEXT_SHA256):
        raise ValueError('invalid historical reference pins')
    return value


def _key(summary: dict[str, object], *, required: bool) -> None:
    if not required and 'key_audit' not in summary:
        return
    if summary.get('key_audit') != {'key_ids': ['K01'],
                                   'key_batch_sha256': config.KEY_BATCH_SHA256}:
        raise ValueError('invalid stage diagnostic public key audit')


def _curve(arm: dict[str, object]) -> list[dict[str, object]] | None:
    curve = arm.get('train')
    if type(curve) is not list or len(curve) != config.EPOCHS:
        return None
    steps = config.steps_per_fit() // config.EPOCHS
    for epoch, point in enumerate(curve, 1):
        fields = _record(point)
        if (set(fields) != {'epoch', 'step', 'train_bce'}
                or not _integer(fields['epoch'], epoch)
                or not _integer(fields['step'], epoch * steps) or not _loss(fields['train_bce'])):
            return None
    return cast(list[dict[str, object]], curve)


def _cell(saved: dict[str, object], summary: dict[str, object],
          target: str) -> dict[str, object] | None:
    arm = _record(_record(summary.get('arms')).get(target))
    cell = _record(_record(summary.get('cells')).get(target))
    audit = _record(cell.get('panel_audit'))
    ref = f'model/{target}.pt'
    meta = _record(_record(saved.get('artifacts')).get(ref))
    selected = _record(arm.get('selected'))
    size = meta.get('bytes')
    curve = _curve(arm)
    if (arm.get('target') != target or not _integer(arm.get('key_slot'), 1)
            or arm.get('checkpoint_identity') != f'{config.METHOD}/{target}/e20'
            or arm.get('model_identity') != config.MODEL_IDENTITY
            or any(not _integer(arm.get(k), v) for k, v in (
                ('input_bits', 128), ('output_bits', 128), ('parameters', 4_017_728),
                ('trainable_parameters', 4_017_728), ('epochs_completed', config.EPOCHS)))
            or arm.get('best_reloaded') is not True or curve is None
            or set(selected) != {'epoch', 'step', 'train_bce', 'ref', 'sha256'}
            or any(selected.get(k) != v for k, v in curve[-1].items())
            or not _integer(selected.get('epoch'), config.EPOCHS)
            or not _integer(selected.get('step'), config.steps_per_fit())
            or selected.get('ref') != ref or not _digest(meta.get('sha256'))
            or selected.get('sha256') != meta.get('sha256') or meta.get('kind') != 'model'
            or type(size) is not int or not 0 < size <= config.CHECKPOINT_BYTES
            or set(cell) != {*_SPLITS, 'panel_audit'} or set(audit) != set(_SPLITS)):
        return None
    for split in _SPLITS:
        rows = config.SPLIT_ROWS[split]
        panel = _record(audit[split])
        if (set(panel) != {'rows', 'plaintext_sha256'} or not _integer(panel['rows'], rows)
                or panel['plaintext_sha256'] != config.PLAINTEXT_SHA256[split]
                or not score.valid_metrics(cell[split], rows)):
            return None
    return cell


def validate_complete(saved: dict[str, object]) -> None:
    """Strict success admission, deliberately independent of current saved status."""
    summary = _identity(saved)
    _history()
    _key(summary, required=True)
    if (set(_record(summary.get('cells'))) != set(config.TARGETS)
            or set(_record(summary.get('arms'))) != set(config.TARGETS)
            or any(_cell(saved, summary, target) is None for target in config.TARGETS)
            or summary.get('phase') != 'COMPLETE' or 'active_slot' not in summary
            or summary['active_slot'] is not None or summary.get('public_kat') != 'PASSED'
            or not _integer(summary.get('kat_blocks'), config.KAT_BLOCKS)
            or any(not _integer(summary.get(k), 0) for k in ('retry_count', 'dev_selections'))):
        raise ValueError('complete two-target e20 execution evidence required')
    artifacts = _record(saved.get('artifacts'))
    if len({_record(artifacts[f'model/{target}.pt'])['sha256']
            for target in config.TARGETS}) != 2:
        raise ValueError('distinct target checkpoint bytes required')
    recipe, policy, counts = (_record(saved.get(k)) for k in ('recipe', 'policy', 'counts'))
    try:
        parsed = Policy(**cast(dict[str, Any], policy))
    except (TypeError, ValueError):
        raise ValueError('invalid complete stage diagnostic policy') from None
    if (parsed.wall_seconds != config.WALL_SECONDS or parsed.cpu_seconds != config.WALL_SECONDS
            or parsed.rss_stop_bytes != hardware.RSS_BYTES
            or parsed.output_bytes != hardware.OUTPUT_BYTES):
        raise ValueError('invalid fixed stage diagnostic resource policy')
    # Exact canonical recipe binds optimizer, architecture, history, panels and all budgets.
    if json.dumps(recipe, sort_keys=True) != json.dumps(config.recipe(), sort_keys=True):
        raise ValueError('invalid stage diagnostic recipe')
    caps = config.count_caps(kat_blocks=config.KAT_BLOCKS)
    if any(not _integer(policy.get(kind), cast(int, n))
           or any(not _integer(counts.get(f'{stage}_{kind}'), cast(int, n))
                  for stage in ('attempted', 'completed')) for kind, n in caps.items()):
        raise ValueError('complete exact stage diagnostic counts required')


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Render only valid committed cells; do not decode models or regenerate metrics."""
    summary = _identity(saved)  # Also on FAILED/STOPPED; never infer missing identity.
    history = _history()
    _key(summary, required=bool(_record(summary.get('cells'))))
    if (saved.get('run_id') != config.RUN_ID
            or saved.get('run_ref') != f'data/{config.RUN_ID}/run.json'
            or not _digest(saved.get('run_sha256'))):
        raise ValueError('invalid saved run provenance')
    raw_cells = _record(summary.get('cells'))
    if set(raw_cells) - set(config.TARGETS):
        raise ValueError('unknown diagnostic target')
    status = saved.get('status')
    if status == 'SUCCEEDED':
        validate_complete(saved)
    cells = {target: cell for target in config.TARGETS if target in raw_cells
             and (cell := _cell(saved, summary, target)) is not None}
    if len(cells) == 2:
        artifacts = _record(saved.get('artifacts'))
        if len({_record(artifacts[f'model/{target}.pt'])['sha256'] for target in cells}) != 2:
            raise ValueError('distinct target checkpoint bytes required')
    title = 'AES-128 一轮分阶段诊断 · 原接线残差 LSTM'
    md = [f'# {title}', '']
    page = [f'<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{title}</title><style>{_CSS}</style><body><main><h1>{title}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def heading(text: str) -> None:
        md.extend((f'## {text}', ''))
        page.append(f'<h2>{escape(text)}</h2>')

    def table(columns: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
        for row in (columns, ('---',) * len(columns), *rows):
            md.append('| ' + ' | '.join(row) + ' |')
        md.append('')
        page.append('<div class="scroll"><table><thead><tr>' + ''.join(
            f'<th>{escape(c)}</th>' for c in columns) + '</tr></thead><tbody>' + ''.join(
            '<tr>' + ''.join(f'<td>{escape(c)}</td>' for c in row) + '</tr>' for row in rows)
            + '</tbody></table></div>')

    def plot(anchor: str, values: list[tuple[str, float]], *, loss: bool = False) -> None:
        if not values:
            return
        ceiling = max(1., *(v for _, v in values)) if loss else 1.
        height = 35 + 24 * len(values)
        bars = []
        for i, (label, value) in enumerate(values):
            y = 20 + 24 * i
            bars.append(f'<text x="4" y="{y + 12}" font-size="12">{escape(label)}</text>'
                        f'<rect x="210" y="{y}" height="15" width="{600 * value / ceiling:.6f}" '
                        'fill="#21598a"/>'
                        f'<text x="820" y="{y + 12}" font-size="12">{value:.9g}</text>')
        page.append(f'<figure id="{anchor}"><svg role="img" aria-label="{anchor}" '
                    f'viewBox="0 0 960 {height}">' + ''.join(bars) + '</svg></figure>')
        md.extend((f'[保存结果图](index.html#{anchor})', ''))

    displayed_status = status if status in (
        'RUNNING', 'SUCCEEDED', 'FAILED', 'STOPPED', 'ALARM') else 'UNKNOWN'
    paragraph(f'运行状态 {displayed_status}。有效已保存目标 {len(cells)} / 2。'
              '未完成不补 0 或 50%。')
    heading('方法与解释边界')
    md.extend(('```text', _FLOW, '```', ''))
    page.append(f'<figure id="method-flow"><pre>{escape(_FLOW)}</pre></figure>')
    paragraph('3×2×300 LSTM，4,017,728 参数；两次公开 hidden 桥为归一化实数和，'
              '不是真 AES/GF(2) XOR，三块不对应三轮。FP32 RMSprop，e20／batch256／init73。'
              'TRAIN 多数基线（平票取 0），BCE 用 TRAIN 频率 Jeffreys 平滑；'
              'BCE 单位纳特，改善=基线−模型。')
    paragraph('NIST 字节序、字节内 MSB0，bit 0..127 固定顺序。整体 family=2、位置 family=256 '
              '的双侧 95% Hoeffding 同时区间，以明文行为观察单位；位置统计描述性，不挑最好位。'
              '完整块要求全部 128 位正确，字节项是字节内部位准确率。')
    paragraph('仅单把本机合成 K01、公开算法初始层／缩减轮数、有限复用面板的探索诊断；'
              '历史 TEST 已见，非独立确认、非逐样本配对检验，不外推跨 key 或现实 AES 可破解。'
              'A 不拟合不能归因 S 盒；A 好 B 差不唯一证明 S 盒原因；'
              'B 好历史 C 差不唯一定位 SR/MC/K1。')

    heading('e20 TRAIN／DEV／TEST 完整聚合')
    result_rows: list[tuple[str, ...]] = []
    overall: list[tuple[str, float]] = []

    def result(label: str, metrics: dict[str, object]) -> tuple[str, ...]:
        model, constant = (_record(metrics[k]) for k in ('model', 'constant'))
        return (label, f"{model['correct_bits']}/{model['total_bits']}",
                f"{cast(float, model['accuracy']):.6%}",
                f"[{cast(float, model['ci_lo']):.6%}, {cast(float, model['ci_hi']):.6%}]",
                f"{model['correct_blocks']}/{model['rows']} "
                f"({cast(float, model['block_accuracy']):.6%})",
                f"{model['bce']}", f"{constant['correct_bits']}/{constant['total_bits']}",
                f"{constant['correct_blocks']}/{constant['rows']}", f"{constant['bce']}",
                f"{metrics['bce_gain']}")

    for target in config.TARGETS:
        for split in _SPLITS:
            label = f'{target} / {"e20 TRAIN" if split == "train" else split.upper()}'
            if target in cells:
                value = _record(cells[target][split])
                result_rows.append(result(label, value))
                overall.append((label, cast(float, _record(value['model'])['accuracy'])))
            else:
                label += ' / 证据无效' if target in raw_cells else ' / 未保存'
                result_rows.append((label, *('—',) * 9))
    table(('目标/划分', '正确位', '准确率', '同时区间', '完整块', 'BCE',
           '基线正确位', '基线完整块', '基线 BCE', 'BCE 改善'), result_rows)
    plot('overall-e20', overall)

    heading('128 位置与 16 字节')
    for target, cell in cells.items():
        for split in _SPLITS:
            value = _record(cell[split])
            model, constant = (_record(value[k]) for k in ('model', 'constant'))
            positions = cast(list[dict[str, object]], model['positions'])
            paragraph(f'{target} / {split.upper()}：全部位置，分母 {config.SPLIT_ROWS[split]}。')
            plot(f'positions-{target}-{split}', [(f'bit {i}', cast(float, p['accuracy']))
                                               for i, p in enumerate(positions)])
            table(('位置', '正确/总位', '准确率', 'family256 区间'), [
                (f'bit {i}', f"{p['correct_bits']}/{p['total_bits']}",
                 f"{cast(float, p['accuracy']):.6%}", f"[{p['ci_lo']}, {p['ci_hi']}]")
                for i, p in enumerate(positions)])
            by_model = cast(list[dict[str, object]], model['bytes'])
            by_constant = cast(list[dict[str, object]], constant['bytes'])
            table(('字节', '模型正确/总位', '模型准确率', '基线正确/总位', '基线准确率'), [
                (str(i), f"{m['correct_bits']}/{m['total_bits']}",
                 f"{cast(float, m['accuracy']):.6%}", f"{c['correct_bits']}/{c['total_bits']}",
                 f"{cast(float, c['accuracy']):.6%}")
                for i, (m, c) in enumerate(zip(by_model, by_constant, strict=True))])

    heading('在线 TRAIN BCE（不是 e20 TRAIN 评价）')
    arms = _record(summary.get('arms'))
    for target in cells:
        curve = cast(list[dict[str, object]], _curve(_record(arms[target])))
        plot(f'online-{target}', [(f"epoch {p['epoch']}", cast(float, p['train_bce']))
                                 for p in curve], loss=True)
        table(('目标', '在线 TRAIN first', '在线 TRAIN last'), [
            (target, str(curve[0]['train_bce']), str(curve[-1]['train_bce']))])

    heading('历史 C · 完整 R1（仅保存结果）')
    paragraph('历史 C 无 e20 TRAIN、128 positions 或逐样本错误：未保存，不读取旧模型补算。'
              '历史区间仍为原 family=8；仅描述性比较 DEV／TEST／在线 TRAIN。')
    table(('目标/划分', '正确位', '准确率', '原区间', '完整块', 'BCE', '基线正确位',
           '基线完整块', '基线 BCE', 'BCE 改善'), [
        result(f'C / {split.upper()}', _record(history[split])) for split in ('dev', 'test')])
    first, last = (_record(history[k]) for k in ('online_first', 'online_last'))
    table(('在线 TRAIN first', '在线 TRAIN last', 'e20 TRAIN', '128 positions'), [
        (str(first['train_bce']), str(last['train_bce']), '未保存', '未保存')])
    plot('online-historical-endpoints', [
        ('epoch 1 (saved)', cast(float, first['train_bce'])),
        ('epoch 20 (saved)', cast(float, last['train_bce']))], loss=True)
    paragraph(f"历史 run {history['run_id']} · SHA-256 {history['run_sha256']} · "
              f"checkpoint SHA-256 {history['checkpoint_sha256']}")

    heading('计量、模型与来源')
    counts = _record(saved.get('counts'))
    table(('单位', 'attempted', 'completed', '固定总上限'), [
        (kind, str(counts.get(f'attempted_{kind}', '未保存')),
         str(counts.get(f'completed_{kind}', '未保存')), str(n))
        for kind, n in config.count_caps(kat_blocks=3).items()])
    paragraph('两 fresh fits；20480 更新、5652480 前向行、409600 标签块 + 3 公开 KAT = 409603；'
              'null0／DEV选模0／retry0。3600s 为协作预算，不是 OS 硬 kill。')
    paragraph(f"模型身份 {config.MODEL_IDENTITY}；公开 KAT {summary.get('public_kat', '未保存')}。")
    if 'key_audit' in summary:
        paragraph(f'K01；原钥批次 SHA-256 {config.KEY_BATCH_SHA256}。不输出原始钥或秘密路径。')
    artifacts = _record(saved.get('artifacts'))
    table(('目标', 'checkpoint identity', 'SHA-256', '实际 bytes / 上限'), [
        (target, f'{config.METHOD}/{target}/e20', str(meta['sha256']),
         f"{meta['bytes']} / {config.CHECKPOINT_BYTES}") for target in cells
        for meta in [_record(artifacts[f'model/{target}.pt'])]])
    table(('目标', '划分', '行数', '明文 SHA-256'), [
        (target, split, str(config.SPLIT_ROWS[split]), config.PLAINTEXT_SHA256[split])
        for target in cells for split in _SPLITS])
    paragraph(f"保存记录 {saved['run_ref']} · SHA-256 {saved['run_sha256']}")
    paragraph(f"发布源码 canonical SHA-256 {summary['source_sha256']}。报告仅消费保存聚合。")
    page.append('<p><a href="source.json">来源 JSON</a></p></main></body></html>')
    md.extend(('[来源 JSON](source.json)', ''))
    provenance = {k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}
    provenance['schema'] = 1
    source_json = json.dumps(provenance, sort_keys=True, separators=(',', ':')) + '\n'
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': source_json.encode()}
