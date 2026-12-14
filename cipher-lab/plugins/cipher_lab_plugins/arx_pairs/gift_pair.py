"""Trainable-state matching and saved-only GIFT-64 evidence."""
from __future__ import annotations

import math
import re
from hashlib import sha256
from html import escape
from typing import Any

import numpy as np
from cipher_lab_plugins.innovation1.checkpoint import canonical

from . import config
from .led_pair import Record, verify_pair


def initial_parameters(model: Any, fits: list[Record]) -> str:
    """Hash the named FP32 parameters before optimization, never the layout buffers."""
    digest = sha256()
    count = 0
    for name, parameter in model.named_parameters():
        value = parameter.detach().cpu().contiguous().numpy()
        if not parameter.requires_grad or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('GIFT_INITIAL_STATE')
        count += value.size
        digest.update(canonical([name, value.shape, str(value.dtype)]).encode())
        digest.update(value.tobytes())
    result = digest.hexdigest()
    if count != 1072166 or (fits and fits[0]['initial_parameters_sha256'] != result):
        raise ValueError('GIFT_INITIAL_MISMATCH')
    return result


def _verify(saved: Record) -> None:
    cfg = config.GIFT_CONFIG
    verify_pair(saved, cfg)
    summary = saved['summary']
    first, second = summary['fits']
    initial = first['initial_parameters_sha256']
    if (set(summary['test']) != {'GIFT64'}
            or initial != second['initial_parameters_sha256']
            or not re.fullmatch('[0-9a-f]{64}', initial)
            or not {'cipher_lab/ciphers/gift64.py', 'cipher_lab/representations/gift64.py',
                    'cipher_lab_plugins/arx_pairs/gift_pair.py'} <= saved['source'].keys()):
        raise ValueError('GIFT_IDENTITY')
    for fit in (first, second):
        graph = summary['models'][fit['id']]
        if (graph['rounds'] != config.GIFT_TASK.rounds
                or graph['mutable_state'] != summary['models'][first['id']]['mutable_state']):
            raise ValueError('GIFT_GRAPH')
        for curve in fit['curves']:
            dev = curve['dev']
            if (not re.fullmatch('[0-9a-f]{64}', curve['order_sha256'])
                    or not math.isfinite(dev['bce']) or dev['bce'] < 0
                    or not 0 <= dev['accuracy'] <= 1):
                raise ValueError('GIFT_CURVE')
        score = summary['test']['GIFT64']['modes'][fit['mode']]
        lo, hi = score['wilson95']
        if not -1e-12 <= lo <= score['accuracy'] <= hi <= 1+1e-12:
            raise ValueError('GIFT_INTERVAL')


def render_gift_pair(saved: Record) -> dict[str, bytes]:
    status, summary = saved['status'], saved['summary']
    source = {k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}
    lines = ['# GIFT-64/128 前五轮：横扫与位排列',
             f'训练状态：{status}；记录：{source["run_ref"]}；SHA256：{source["run_sha256"]}',
             'SUCCEEDED 只表示训练阶段完成。须另核对报告写入后的 GIFT_FINAL_BUDGET_OK、'
             '记录摘要、原生 CLI exit=0 与外部限时 21,600 秒。']
    bars = ''
    if status == 'SUCCEEDED':
        try:
            _verify(saved)
        except (KeyError, TypeError, IndexError, ValueError, OverflowError) as error:
            raise ValueError('GIFT_REPORT_MISMATCH') from error
        cfg = config.GIFT_CONFIG
        test = summary['test']['GIFT64']
        lines += ['大端差分 0x0000000000000001；对内同钥、逐对独立合成密钥，正负均衡。',
                  'C0、C1、异或 → 九槽横扫 / 公开位排列 → 27×64 → 残差网络 → 单对判别。'
                  '每组 1,072,166 参数，无路由或公开回退。只迁移 PRESENT 构造规则，不迁移权重。',
                  f'共享 TRAIN/DEV/TEST：{cfg.train}/{cfg.dev}/{cfg.test}；'
                  f'呈现行：{summary["rows"]}。',
                  f'加密块 {saved["counts"]["completed_real_blocks"]}，'
                  f'更新 {saved["counts"]["completed_optimizer_updates"]}。',
                  f'独立初始化、初始参数及逐轮顺序摘要一致。FP32 Adam 余弦调度，{cfg.epochs} 轮，'
                  f'批量 {cfg.batch}，评估 {cfg.eval_batch}。最低全量 DEV BCE（同值最早）'
                  '→ 两组重载冻结 → 共享 TEST 各一次。']
        for fit, label in zip(summary['fits'], ('横扫', '位排列'), strict=True):
            score = test['modes'][fit['mode']]
            acc = 100*score['accuracy']
            lo, hi = score['wilson95']
            lines += [f'## {label}：选中第 {fit["best_epoch"]} 轮，'
                      f'耗时 {fit["active_time"]["wall_seconds"]:.3f} 秒',
                      f'TEST ACC {acc:.6f}%（Wilson 95%：{100*lo:.6f}%–{100*hi:.6f}%），'
                      f'BCE {score["bce"]:.10f}',
                      f'表 SHA256：{summary["models"][fit["id"]]["table_sha256"]}；'
                      f'图 SHA256：{fit["graph_sha256"]}',
                      f'权重：{fit["ref"]}；SHA256：{fit["sha256"]}',
                      'DEV 曲线（轮次：ACC，BCE）']
            lines.extend(f'{c["epoch"]}：{100*c["dev"]["accuracy"]:.6f}%，{c["dev"]["bce"]:.10f}'
                         for c in fit['curves'])
            bars += f'<p>{label} TEST ACC <meter max="100" value="{acc}"></meter> {acc:.6f}%</p>'
        delta = test['permutation_minus_row']
        a, b = delta['accuracy_pp'], delta['bce']
        lines += [f'位排列减横扫：TEST ACC {a:+.6f} 个百分点，BCE {b:+.10f}。',
                  '两组均接近随机或饱和时保留判断。单种子探索无法估计训练方差，'
                  '未排除连接方式本身的影响，不外推至完整 28 轮或实际系统。']
    else:
        lines.append(f'原因：{summary["reason"]}。配对结果未知，不作比较。')
    text = '\n\n'.join(lines)+'\n'
    html = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>GIFT-64 配对</title>'
            f'<pre style="white-space:pre-wrap">{escape(text)}</pre>{bars}</html>')
    return {'report.md': text.encode(), 'index.html': html.encode(),
            'source.json': canonical(dict(schema=1, **source)).encode()}
