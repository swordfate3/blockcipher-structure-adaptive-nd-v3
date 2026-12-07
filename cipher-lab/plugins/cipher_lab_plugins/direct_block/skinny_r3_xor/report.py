"""Render the fixed-XOR comparison from a finalized public RunStore snapshot."""
from __future__ import annotations

import json
import re
from collections.abc import Sequence
from html import escape

from ..routed64_frontier.report import (
    _accuracy_svg,
    _curve,
    _format,
    _fraction,
    _record,
    _score_row,
    _train_svg,
)
from ..routed64_frontier.score import group_limits, saved_test_score
from ..routed_lstm.cross_key_report import _CSS, _STATUSES, Row, _count, _source, _svg, _table
from . import config

_TITLE = 'SKINNY-64/64 三轮固定异或桥'
_TOKEN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
_SHA = re.compile(r'[0-9a-f]{64}')
_DECISIONS = ('IMPROVED', 'NEAR_RANDOM', 'INCONCLUSIVE')
_FLOW = (
    '公开 KAT → 核对钥档与共享 TRAIN / TEST 明文',
    '逐槽核对 TRAIN 标签 → 独立拟合 → 保存并严格在 CPU 回读 e100',
    '激活该槽 → 生成并核对 TEST 标签 → 每行前向一次 → 提交分数',
    '保留每槽分数 → 复核两槽检查点 → 提交双钥判定',
)
_BRIDGE = (
    '逐位置 300 → 4 仿射投影 → tanh 的四位软值',
    '固定 ShiftRows → 固定 MixColumns（同列、同位软值相乘）',
    '逐位置 4 → 300 仿射升维 → 下一块 LSTM',
)
_WORK = (('fits', '拟合'), ('real_blocks', '标签与公开 KAT 块'),
         ('optimizer_updates', '优化器更新'), ('train_presentations', 'TRAIN 呈现'),
         ('test_forward_rows', 'TEST 前向行'), ('forward_rows', '总前向行'))


def _flow_svg(name: str, title: str, steps: Sequence[str]) -> str:
    marks: list[str] = []
    for i, step in enumerate(steps):
        y = 6 + i * 48
        if i:
            marks.append(f'<path d="M450 {y - 14}v10m-4 -4 4 4 4 -4" '
                         'stroke="#64748b" fill="none"/>')
        marks.extend((f'<rect x="60" y="{y}" width="780" height="32" rx="6" fill="#eff6ff"/>',
                      f'<text x="450" y="{y + 22}" text-anchor="middle">{escape(step)}</text>'))
    return _svg(name, title, ' '.join(steps), 48 * len(steps) - 2, marks)


def _soft_rows(arms: dict[str, object]) -> list[Row]:
    rows: list[Row] = []
    for slot in config.SLOTS:
        samples = _record(_record(arms.get(slot)).get('soft_xor'))
        for timing in ('first', 'last'):
            sample = _record(samples.get(timing))
            bridges = sample.get('bridges')
            if not isinstance(bridges, list):
                continue
            for index, value in enumerate(bridges[:2], 1):
                bridge = _record(value)
                if not bridge:
                    continue
                shape = bridge.get('shape')
                dimensions = ('×'.join(str(n) for n in shape)
                              if isinstance(shape, list) and len(shape) == 3
                              and all(type(n) is int and n > 0 for n in shape) else '—')
                soft, grad = (_record(bridge.get(key)) for key in ('abs_soft', 'abs_grad'))
                rows.append((slot, timing, _count(sample.get('step')), str(index), dimensions,
                             _count(soft.get('finite_count')), _format(soft.get('mean'), '.6g'),
                             _format(soft.get('max'), '.6g'), _count(grad.get('finite_count')),
                             _format(grad.get('mean'), '.6g'), _format(grad.get('max'), '.6g')))
    return rows


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    """Format already committed scores, diagnostics, and accounting without I/O."""
    source = _source(saved)
    summary = _record(saved.get('summary'))
    test, arms = _record(summary.get('test')), _record(summary.get('arms'))
    keys, activated = _record(test.get('keys')), _record(test.get('activated'))
    comparison = _record(_record(saved.get('recipe')).get('comparison'))
    reference_id, reference_sha = comparison.get('run_id'), comparison.get('run_sha256')
    status, phase = saved.get('status'), summary.get('phase')
    state = [status if type(status) is str and status in _STATUSES else 'UNKNOWN']
    for value in (phase, summary.get('reason')):
        if type(value) is str and _TOKEN.fullmatch(value):
            state.append(value)

    md = [f'# {_TITLE}', '']
    page = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>{_TITLE}</title><style>{_CSS}</style></head><body><main><h1>{_TITLE}</h1>']

    def paragraph(text: str) -> None:
        md.extend((text, ''))
        page.append(f'<p>{escape(text)}</p>')

    def heading(title: str) -> None:
        md.extend((f'## {title}', ''))
        page.append(f'<h2>{escape(title)}</h2>')

    def table(columns: Row, rows: Sequence[Row]) -> None:
        markdown, html = _table(columns, rows)
        md.extend((*markdown, ''))
        page.append(html)

    def figure(name: str, label: str, svg: str) -> None:
        md.extend((f'[{label}](index.html#{name})', ''))
        page.append(f'<figure class="scroll">{svg}</figure>')

    paragraph(' / '.join(state))
    paragraph(f"配方 {config.METHOD} · 运行标识 {source['run_id']}")
    paragraph('同钥同明文的探索性对照使用已见 TEST。范围限于两把合成钥、三轮和本批训练设置。'
              '参数量和表示随新桥共同改变，结果归属于整座新桥。')
    if (type(reference_id) is str and _TOKEN.fullmatch(reference_id)
            and type(reference_sha) is str and _SHA.fullmatch(reference_sha)):
        paragraph(f'旧线性桥参照 {reference_id} · run.json SHA-256 {reference_sha}。'
                  '对照范围为该运行已保存的两槽 SKINNY R3 TEST 模型聚合量。')

    heading('训练与评分流程')
    md.extend((*(f'{i}. {step}' for i, step in enumerate(_FLOW, 1)), ''))
    figure('method-flow', '流程图', _flow_svg('method-flow', '训练与评分流程', _FLOW))
    paragraph('输入仅为明文。三块双层宽 300 LSTM 与末 token 读出旁路保留，两个桥独立训练投影。'
              '按位使用 0 ↦ +1、1 ↦ −1 的端点表示，固定接线的乘积等于异或。')
    md.extend((*(f'- {step}' for step in _BRIDGE), ''))
    figure('fixed-xor', '固定异或桥示意', _flow_svg('fixed-xor', '固定异或桥', _BRIDGE))
    paragraph('模型按 logit ≥ 0 判 1。TRAIN 常数按同钥 TRAIN 逐位多数判定，平局取 0，'
              '基线 BCE 使用 Jeffreys 平滑频率。整块命中要求 64 位全对。')
    paragraph('两钥的模型、常数和新减旧差共 6 个双侧 95% Hoeffding–Bonferroni 同时区间，'
              '以每条 TEST 明文的正确位比例为单位。两钥的新桥准确率下界均 > 51%、'
              '差值下界均 > 0 且 BCE 均优于频率基线时判改善。两钥的模型区间均落入 '
              '[49%, 51%] 且频率基线 BCE 减模型 BCE 均 ≤ 0.005 时判近随机。其余判不确定。')

    results = [(slot, *score) for slot in config.SLOTS if activated.get(slot) is True
               and (score := saved_test_score(keys.get(slot))) is not None]
    decision = _record(test.get('boundary')).get('decision')
    heading('双钥判定')
    if (status == 'SUCCEEDED' and phase == 'COMPLETE' and len(results) == len(config.SLOTS)
            and set(keys) == set(activated) == set(config.SLOTS) and decision in _DECISIONS):
        paragraph(str(decision))
    else:
        paragraph('未记录完整成功终态的双钥判定。')

    heading('已提交 TEST 评分')
    if results:
        scores: list[Row] = []
        deltas: list[Row] = []
        groups: list[Row] = []
        for slot, model, constant, gain in results:
            scores.extend((_score_row(slot, '固定异或桥', model),
                           _score_row(slot, 'TRAIN 常数 / 频率', constant)))
            entry = _record(keys[slot])
            old = _record(entry.get('comparison'))
            if (old and old.get('run_id') == reference_id and old.get('run_sha256') == reference_sha
                    and type(reference_id) is str and type(reference_sha) is str):
                scores.append((slot, '旧线性桥', _fraction(old.get('correct_bits'),
                                                          old.get('total_bits')),
                               _format(old.get('accuracy'), '.4%'),
                               _fraction(old.get('correct_blocks'), old.get('rows')),
                               _format(old.get('block_accuracy'), '.4%'),
                               _format(old.get('bce'), '.8f'), '—'))
            else:
                old = {}
            deltas.append((slot, _format(old.get('accuracy_delta'), '+.4%'),
                           _format(old.get('delta_ci_lo'), '+.4%'),
                           _format(old.get('delta_ci_hi'), '+.4%'), f'{gain:+.8f}'))
            for name, (start, stop) in group_limits('skinny').items():
                group = _record(_record(entry.get('groups')).get(name))
                if group.get('start') != start or group.get('stop') != stop:
                    continue
                current, baseline = (_record(group.get(field)) for field in ('model', 'constant'))
                groups.append((slot, name, f'{start}–{stop - 1}',
                               _fraction(current.get('correct_bits'), current.get('total_bits')),
                               _format(current.get('accuracy'), '.4%'),
                               _fraction(baseline.get('correct_bits'), baseline.get('total_bits')),
                               _format(baseline.get('accuracy'), '.4%')))
        table(('槽', '预测', '正确位/总位', '逐位准确率', '全对块/明文', '整块全对率', 'BCE',
               '95% 同时区间'), scores)
        table(('槽', '新减旧准确率差', '95% 下界', '95% 上界', 'TRAIN 频率 BCE − 模型 BCE'), deltas)
        figure('test-accuracy', '模型与 TRAIN 常数准确率图', _accuracy_svg(results))
        if groups:
            table(('槽', '行', 'MSB0 位范围', '模型正确位/总位', '模型准确率',
                   '常数正确位/总位', '常数准确率'), groups)
    else:
        paragraph('暂无已提交的逐槽 TEST 分数。')

    heading('在线 TRAIN BCE')
    curves = {slot: curve for slot in config.SLOTS if (curve := _curve(_record(arms.get(slot))))}
    if curves:
        figure('train-curves', '在线 TRAIN BCE 图', _train_svg(curves))
        table(('槽', 'epoch', '已完成更新', 'BCE'), [
            (slot, str(epoch), step, f'{bce:.8f}') for slot, curve in curves.items()
            for epoch, step, bce in curve
        ])
    else:
        paragraph('未记录在线 TRAIN BCE。')

    heading('TRAIN 前向软值诊断')
    if soft := _soft_rows(arms):
        paragraph('仅列出已保存的首个和预定末个 TRAIN 前向样本。优化器更新以执行计量为准。'
                  '梯度栏中的 — 表示该值未记录。')
        table(('槽', '采样', 'TRAIN 前向序号', '桥', '形状', '软值有限数',
               '软值平均幅度', '软值最大幅度', '梯度有限数', '梯度平均幅度', '梯度最大幅度'), soft)
    else:
        paragraph('未记录软值诊断。')

    heading('实际执行计量')
    work = {**_record(test.get('work')), **_record(summary.get('work')),
            **_record(saved.get('counts'))}
    table(('单位', '尝试', '完成'), [
        (label, _count(work.get(f'attempted_{field}')), _count(work.get(f'completed_{field}')))
        for field, label in _WORK
    ])
    table(('墙钟秒', 'CPU 秒', '末次采样 RSS 字节', '重试次数', 'DEV 选择次数'), [
        (_format(work.get('wall_elapsed_seconds'), '.2f'),
         _format(work.get('cpu_elapsed_seconds'), '.2f'), _count(work.get('rss_bytes')),
         _count(work.get('retry_count', summary.get('retry_count'))),
         _count(work.get('dev_selections', summary.get('dev_selections'))))
    ])
    artifacts = _record(saved.get('artifacts'))
    model_rows = [(slot, _count(meta.get('bytes'))) for slot in config.SLOTS
                  if (meta := _record(artifacts.get(f'model/{slot}.pt')))]
    if model_rows:
        table(('保存槽', '检查点字节'), model_rows)
    paragraph('— 表示该项未记录或不适用。')

    heading('保存来源')
    paragraph(f"{source['run_ref']} · SHA-256 {source['run_sha256']}")
    page.append('</main></body></html>')
    return {'report.md': '\n'.join(md).encode(), 'index.html': '\n'.join(page).encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
