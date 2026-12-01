"""Pure stdlib presentation of saved curriculum owner fields. No binary/file reads."""
from __future__ import annotations

from html import escape
from typing import Any

from ..config import canonical
from .speck_curriculum_config import SLOTS


def render(saved: dict[str, Any]) -> dict[str, bytes]:
    summary = saved['summary']
    progress = summary.get('progress', {})
    stages = progress.get('stages', {})
    title = '创新1 · SPECK64/128 5→6→7 固定池课程'
    flow = ('只读七轮来源预检并释放数组 → 一个新 M / 一个 Adam → '
            '五轮固定池 20 epoch → 严格 live 重载五轮 DEV best → '
            '六轮新固定池 20 epoch → 严格 live 重载六轮 DEV best → '
            '重新校验七轮原池、训练 20 epoch → 严格 live 重载七轮 best → '
            '唯一新七轮 TEST。每阶段局部余弦 .001→.0001 重启；Adam 状态连续不回滚。')
    text = (f'# {title}\n\n保存状态：{saved["status"]}；'
            f'原因：{summary.get("reason", "未保存")}。\n\n{flow}\n\n'
            'best weights + stage-end live optimizer 是刻意选择，不是 best 完整训练状态恢复。'
            '每阶段 900 万 TRAIN / 100 万 DEV、每阶段 20 次 DEV 选择；'
            '严格改善、并列取早，不把不同轮数 DEV BCE 合并排名；不早停，不用 TEST 升轮。\n\n'
            '## 已保存阶段进度\n\n'
            '|阶段|状态|完整 DEV epoch|完成更新|best epoch|best DEV BCE|\n'
            '|---|---|---:|---:|---:|---:|\n')
    curves = []
    for key, slot in zip(('r5', 'r6', 'r7'), SLOTS, strict=True):
        stage = stages.get(key, {})
        best = stage.get('best', {})
        if best:
            artifact = saved['artifacts'].get(best.get('ref'))
            if (best.get('slot') != slot or best.get('ref') != f'model/{slot}.pt'
                    or type(best.get('bytes')) is not int or best['bytes'] <= 0
                    or artifact != dict(kind='model', sha256=best.get('sha256'),
                                        bytes=best['bytes'])):
                raise ValueError('CURRICULUM_BEST_EVIDENCE')
        value = best.get('dev_bce')
        shown = '未保存' if value is None else f'{value:.8g}'
        text += (f'|{key}|{stage.get("status", "未保存")}|'
                 f'{stage.get("completed_dev_epochs", "未保存")}|'
                 f'{stage.get("updates", {}).get("completed", "未保存")}|'
                 f'{best.get("epoch", "未保存")}|{shown}|\n')
        for point in stage.get('curves', []):
            curves.append((key, point))
    text += ('\n## 保存的 DEV 曲线\n\n'
             '|阶段|局部 epoch|局部更新|全局更新|TRAIN 在线 BCE|DEV BCE|DEV ACC %|\n'
             '|---|---:|---:|---:|---:|---:|---:|\n')
    for key, point in curves:
        dev = point['dev']['SPECK']
        text += (f'|{key}|{point["epoch"]}|{point["local_updates"]}|{point["global_updates"]}|'
                 f'{point["train_bce"]["SPECK"]:.8g}|{dev["bce"]:.8g}|'
                 f'{dev["accuracy"] * 100:.4f}|\n')
    if not curves:
        text += '|未保存|—|—|—|—|—|—|\n'
    test = summary.get('test', {}).get('r7')
    text += '\n## 唯一七轮 TEST（不参与选择）\n\n'
    if test is not None:
        s = test['scores']
        text += (f'已保存 {s["groups"]:,} 对；BCE {s["bce"]:.8g}；'
                 f'ACC {100 * s["accuracy"]:.4f}%。\n\n')
    else:
        text += '未保存；不补零，不把未访问当阴性或执行成功。\n\n'
    text += ('## 描述性历史参照与限制\n\n'
             '已完成七轮随机初始化 10 epoch：ACC 0.6838607788085938 / BCE 0.5858425833372025；'
             '40 epoch：ACC 0.6854400634765625 / BCE 0.5848349614758646（best epoch 8）。'
             '历史值仅为已接受参照，不由本报告重读旧 TEST 或模型。'
             '新链总 60 epoch、40 epoch 低轮预训练、LR 重启和上游 DEV 选择共同变化；'
             '没有等更新量直接七轮 60 epoch 对照，不能唯一归因于课程。'
             '单 seed 探索，无初始化方差估计，不是严格文献复现或跨 key 保证。'
             '七轮共享旧 TRAIN/DEV，新旧 TEST 独立、不配对。\n\n'
             '计数只取保存记录；缺失为未知。PRE_OWNER_SEAL 是科学封存前计数，'
             '协作截止不是 OS 硬停，正式完成还须独立原生 exit / 同步 / 传输证据。'
             '只报告保存值，绝不重新评价或生成标签。\n\n')
    evidence = canonical({key: saved[key] for key in ('summary', 'counts', 'source', 'artifacts')})
    text += f'## 保存证据\n\n```json\n{evidence}\n```\n'
    polylines: list[str] = []
    for key, color in (('r5', '#2463eb'), ('r6', '#c45b11'), ('r7', '#19854a')):
        points = [(point['epoch'], point['dev']['SPECK']['bce'])
                  for stage_key, point in curves if stage_key == key]
        if points:
            # Fixed axis, never infer missing points or perform metric recomputation.
            xy = ' '.join(f'{30 + 18 * (epoch - 1):.3f},{180 - 140 * min(1., value):.3f}'
                          for epoch, value in points)
            polylines.append(f'<polyline points="{xy}" stroke="{color}" fill="none"/>'
                             f'<text x="410" y="{30 + 22 * len(polylines)}" '
                             f'fill="{color}">{key}</text>')
    chart = ('<svg viewBox="0 0 480 200" role="img" aria-label="保存 DEV BCE 曲线，局部 epoch">'
             + ''.join(polylines) + '</svg>') if polylines else ''
    html = ('<!doctype html><html lang="zh"><meta charset="utf-8">'
            f'<title>{title}</title><h1>{title}</h1><p aria-label="方法流程">{escape(flow)}</p>'
            f'{chart}<pre>{escape(text)}</pre></html>')
    provenance = dict(schema=1, run_id=saved['run_id'], run_ref=saved['run_ref'],
                      run_sha256=saved['run_sha256'])
    return {'report.md': text.encode(), 'index.html': html.encode(),
            'source.json': canonical(provenance).encode()}
