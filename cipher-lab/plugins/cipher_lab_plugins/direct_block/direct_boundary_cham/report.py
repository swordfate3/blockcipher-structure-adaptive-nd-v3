"""Publish the saved diagnostics and CHAM boundary conclusion without rescoring."""
from __future__ import annotations

import json
from html import escape

from cipher_lab.artifacts import ArtifactError, _mapping

from . import config

_TITLE = 'CHAM 原版80轮公开减轮原始明文差分边界扩展'


def _metric(value: object, split: str) -> tuple[str, str]:
    if value is None:
        return '—', '—'
    metric = _mapping(value)
    rows, correct = metric['rows'], metric['correct']
    if type(rows) is not int or type(correct) is not int or not (
            rows == config.SPLIT_ROWS[split] and 0 <= correct <= rows):
        raise ArtifactError('INVALID_METRICS')
    accuracy = metric['accuracy']
    if type(accuracy) is not float or not 0. <= accuracy <= 1.:
        raise ArtifactError('INVALID_METRICS')
    return f'{correct:,} / {rows:,}', f'{accuracy:.4%}'


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    if (saved.get('status') not in ('SUCCEEDED', 'STOPPED', 'FAILED')
            or saved['run_id'] != config.RUN_ID or saved['recipe'] != config.recipe()):
        raise ArtifactError('INVALID_REPORT_INPUT')
    summary = _mapping(saved['summary'])
    arms = _mapping(summary.get('arms', {}))
    decisions = _mapping(summary.get('boundary', {}))
    succeeded = saved['status'] == 'SUCCEEDED'
    if succeeded and (arms.keys() != set(config.SLOTS) or decisions.keys() != config.ROUNDS.keys()
                      or summary.get('test_admitted') is not True):
        raise ArtifactError('INCOMPLETE_REPORT_INPUT')
    table: list[tuple[str, ...]] = []
    for slot in config.SLOTS:
        arm = _mapping(arms.get(slot, {}))
        dev, test = arm.get('dev'), arm.get('test')
        if succeeded and (dev is None or test is None):
            raise ArtifactError('INCOMPLETE_REPORT_INPUT')
        if test is None:
            ci = '—'
        else:
            metric = _mapping(test)
            low, high = metric['ci_lo'], metric['ci_hi']
            if type(low) is not float or type(high) is not float or not 0. <= low <= high <= 1.:
                raise ArtifactError('INVALID_METRICS')
            ci = f'[{low:.4%}, {high:.4%}]'
        table.append((slot, *_metric(dev, 'dev'), *_metric(test, 'test'), ci))

    heading = ('槽位', 'DEV 命中 / 分母', 'DEV 准确率', 'TEST 命中 / 分母', 'TEST 准确率',
               'TEST 同时 95% 区间')
    status = f'{saved["status"]} / {summary.get("reason", "UNKNOWN")}'
    lines = [f'运行 {config.RUN_ID} · {status}',
             '每槽固定末轮进行一次 DEV 诊断。全部权重严格恢复、DEV 完成并全局复核后开放 TEST。',
             f'按 {len(config.SLOTS)} 项同时 95% Hoeffding–Bonferroni 区间判定。'
             '结论仅限 CHAM 原版80轮 r27–32、双钥和本次面板。']
    for cipher in config.ROUNDS:
        decision = _mapping(decisions.get(cipher, {}))
        boundary = decision.get('boundary') if succeeded else None
        if type(boundary) is int:
            offset = decision['suggested_predictor_offset']
            lines.append(f'{cipher.upper()} 边界 r{boundary}，后续仅建议预测轮数 + {offset}。')
        else:
            reason = decision.get('reason', 'INCOMPLETE') if succeeded else 'INCOMPLETE'
            lines.append(f'{cipher.upper()} 待定（{reason}）。')
    lines.append('执行计量（attempted / completed）')
    counts = _mapping(saved['counts'])
    for kind in config.CAPS:
        attempted = counts.get(f'attempted_{kind}')
        completed = counts.get(f'completed_{kind}')
        lines.append(f'{kind}  {attempted} / {completed}')

    md = [f'# {_TITLE}', '', *lines, '', '| ' + ' | '.join(heading) + ' |',
          '| ' + ' | '.join('---' for _ in heading) + ' |']
    md.extend('| ' + ' | '.join(row) + ' |' for row in table)
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
            f'<title>{_TITLE}</title><main><h1>{_TITLE}</h1>',
            *(f'<p>{escape(line)}</p>' for line in lines),
            '<table><thead><tr>', *(f'<th>{escape(col)}</th>' for col in heading),
            '</tr></thead><tbody>']
    html.extend('<tr>' + ''.join(f'<td>{escape(cell)}</td>' for cell in row) + '</tr>'
                for row in table)
    html.append('</tbody></table></main></html>')
    binding = {'schema': 1, 'run_id': saved['run_id'], 'run_ref': saved['run_ref'],
               'run_sha256': saved['run_sha256']}
    return {'report.md': ('\n'.join(md) + '\n').encode(),
            'index.html': ('\n'.join(html) + '\n').encode(),
            'source.json': (json.dumps(binding, sort_keys=True, indent=2) + '\n').encode()}
