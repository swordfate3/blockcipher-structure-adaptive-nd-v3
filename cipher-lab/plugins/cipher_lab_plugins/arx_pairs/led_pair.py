"""Shared fresh SPN pair gates and saved-only LED report."""
from __future__ import annotations

import math
from hashlib import sha256
from html import escape
from typing import Any

import numpy as np
from cipher_lab_plugins.innovation1.checkpoint import canonical
from cipher_lab_plugins.innovation1.scoring import score_logits

from . import config, led_device
from .config import GIFT_METHOD, Config
from .raw_capacity import CHECKED_TABLES, INPUT_VIEWS

FIT_SECONDS = 10200
Record = dict[str, Any]


def protocol(cfg: Config) -> Record:
    return dict(precision='FP32', tf32=False, optimizer='Adam', schedule='update cosine',
                start=cfg.lr, stop=cfg.lr * .1, gradient_clip_norm=1., retry=0,
                fit_wall_seconds=FIT_SECONDS, selection='minimum full DEV BCE; earliest tie',
                shuffle='SeedSequence([shuffle_seed,1,epoch])', init='independent from scratch',
                test='shared once after both persisted reloads and freezes')


def validate_run(cfg: Config, saved_panels: object) -> None:
    expected = config.GIFT_CONFIG if cfg.method == GIFT_METHOD else config.LED_CONFIG
    if saved_panels is not None or canonical(cfg.to_dict()) != canonical(expected.to_dict()):
        raise ValueError('INVALID_GIFT_CONFIG' if cfg.method == GIFT_METHOD
                         else 'INVALID_LED_CONFIG')


def _ledger(cfg: Config, counts: Record, epochs: int, pairs: int, tests: int = 0) -> None:
    expected = dict(real_blocks=2*pairs, null_words=0,
                    optimizer_updates=epochs*cfg.train//cfg.batch,
                    forward_rows=epochs*(cfg.train+cfg.dev) + tests*cfg.test)
    for prefix in ('attempted_', 'completed_'):
        if any(type(counts.get(prefix+k)) is not int or counts[prefix+k] != n
               for k, n in expected.items()):
            raise ValueError('LED_ACCOUNTING')


def bind_panel(cfg: Config, summary: Record, split: str, bits: Any, labels: Any,
               digest: str, counts: Record) -> None:
    n = getattr(cfg, split)
    if (bits.shape != (n, 1, 2, 64) or bits.dtype != np.uint8 or labels.shape != (n, 1)
            or labels.dtype != np.uint8 or labels.max() != 1 or labels.sum() != n//2
            or split in summary['panels']):
        raise ValueError('LED_PANEL')
    bits.flags.writeable = labels.flags.writeable = False
    summary['panels'][split] = digest
    pairs = sum(getattr(cfg, key) for key in summary['panels'])
    _ledger(cfg, counts, 2*cfg.epochs if split == 'test' else 0, pairs)
    if split == 'test':
        for fit in summary['fits']:
            fit['panels'][split] = digest


def bind_order(summary: Record, curve: Record, order: Any) -> None:
    digest = sha256(order).hexdigest()
    first = summary['fits'][0]['curves']
    if len(summary['fits']) == 2 and first[curve['epoch']-1]['order_sha256'] != digest:
        raise ValueError('LED_SHUFFLE')
    curve['order_sha256'] = digest


def check_epoch(cfg: Config, summary: Record, counts: Record, epoch: int) -> None:
    _ledger(cfg, counts, (len(summary['fits'])-1)*cfg.epochs+epoch, cfg.train+cfg.dev)


def _delta(row: Record, column: Record) -> Record:
    return dict(accuracy_pp=100*(column['accuracy']-row['accuracy']),
                bce=column['bce']-row['bce'])


def finish(cfg: Config, summary: Record, counts: Record,
           row: Any, column: Any, labels: Any) -> None:
    _ledger(cfg, counts, 2*cfg.epochs, cfg.train+cfg.dev+cfg.test, 2)
    baseline, treatment = cfg.modes
    scores = {baseline: score_logits(row, labels), treatment: score_logits(column, labels)}
    key = 'permutation_minus_row' if cfg.method == GIFT_METHOD else 'column_minus_row'
    summary['test'][cfg.tasks[0].cipher] = {
        'modes': scores, key: _delta(scores[baseline], scores[treatment])}
    summary['rows'] = dict(train=2*cfg.train*cfg.epochs, dev=2*cfg.dev*cfg.epochs, test=2*cfg.test)


def verify_pair(saved: Record, cfg: Config) -> None:
    summary = saved['summary']
    cipher = cfg.tasks[0].cipher
    baseline, treatment = cfg.modes
    pairs = cfg.train+cfg.dev+cfg.test
    _ledger(cfg, saved['counts'], 2*cfg.epochs, pairs, 2)
    if (canonical(saved['recipe']) != canonical(cfg.to_dict()) or summary['method'] != cfg.method
            or summary['matched_policy'] != protocol(cfg) or len(summary['fits']) != 2
            or len(summary['device_checks']) != 2 or len(summary['models']) != 2
            or summary['rows'] != dict(train=2*cfg.train*cfg.epochs, dev=2*cfg.dev*cfg.epochs,
                                       test=2*cfg.test)):
        raise ValueError('LED_RECIPE')
    policy = saved['policy']
    limits = dict(real_blocks=2*pairs, null_words=0, optimizer_updates=2*cfg.epochs*cfg.train
                  // cfg.batch, forward_rows=2*(cfg.epochs*(cfg.train+cfg.dev)+cfg.test),
                  wall_seconds=cfg.wall_seconds, cpu_seconds=cfg.cpu_seconds,
                  rss_stop_bytes=cfg.rss_bytes, output_bytes=cfg.output_bytes)
    if (any(policy[k] != v for k, v in limits.items())
            or summary['source_sha256'] != sha256(canonical(saved['source']).encode()).hexdigest()):
        raise ValueError('LED_PROVENANCE')
    artifacts = saved['artifacts']
    panels = {s: artifacts[f'dataset/{cipher}-{s}.npz']['sha256']
              for s in ('train', 'dev', 'test')}
    test = summary['test'][cipher]
    for i, mode in enumerate(cfg.modes):
        slot = f'{cipher}-{mode}-best'
        graph = summary['models'][slot]
        fit = summary['fits'][i]
        led_device.validate_record(summary['device_checks'][i])
        led_device.validate_record(fit['device_check'])
        ref = f'model/{slot}.pt'
        digest = artifacts[ref]['sha256']
        table, pin, _ = CHECKED_TABLES[mode]
        expected = dict(mode=mode, cipher=cipher, structure_table=table, table_sha256=pin,
                        input_view=INPUT_VIEWS[mode], architecture='raw-capacity-resnet-v1',
                        base_table_sha256=CHECKED_TABLES[baseline][1], raw_shape=[1, 2, 64],
                        xor=True, pair_count=1, precision='FP32', tf32=False, channels_in=27,
                        channels=96, block_bits=64, head_hidden=66, routing=False,
                        backstep_count=0, backstep_rounds=0, skinny_backstep=False,
                        xor_after_backstep=False, parameter_count=1072166,
                        executed_parameter_count=1072166, center_slot=4, padding_count=116,
                        sentinel=64, residual_blocks=5, suffix_kernels=[3, 5, 7, 9, 11],
                        fixed_buffers={'indices': dict(shape=[64, 9], dtype='torch.int64')})
        body = {k: v for k, v in graph.items() if k != 'sha256'}
        if (canonical({k: graph[k] for k in expected}) != canonical(expected)
                or graph['sha256'] != sha256(canonical(body).encode()).hexdigest()
                or fit['graph_sha256'] != graph['sha256'] or fit['id'] != slot
                or fit['mode'] != mode or fit['ref'] != ref or fit['sha256'] != digest
                or fit['persisted_reload'] != dict(ref=ref, sha256=digest, epoch=fit['best_epoch'])
                or fit['panels'] != panels or summary['panels'] != panels
                or fit['device_check'] != summary['device_checks'][i]
                or fit['active_time']['wall_limit_seconds'] != FIT_SECONDS
                or not 0 <= fit['active_time']['wall_seconds'] < FIT_SECONDS):
            raise ValueError('LED_IDENTITY')
        curves = fit['curves']
        if len(curves) != cfg.epochs:
            raise ValueError('LED_EPOCHS')
        for j, curve in enumerate(curves):
            if (curve['epoch'] != j+1 or curve['dev']['groups'] != cfg.dev
                    or curve['train']['completed'] != cfg.train//cfg.batch
                    or curve['train']['unknown_losses'] != 0
                    or curve['order_sha256'] != summary['fits'][0]['curves'][j]['order_sha256']):
                raise ValueError('LED_CURVE')
        best = min(curves, key=lambda c: c['dev']['bce'])
        score = test['modes'][mode]
        if (fit['best_epoch'] != best['epoch'] or fit['best_bce'] != best['dev']['bce']
                or score['groups'] != cfg.test or not 0 <= score['accuracy'] <= 1
                or not math.isfinite(score['bce']) or score['bce'] < 0):
            raise ValueError('LED_SCORE')
    key = 'permutation_minus_row' if cfg.method == GIFT_METHOD else 'column_minus_row'
    scores = test['modes']
    if set(scores) != set(cfg.modes) or test[key] != _delta(scores[baseline], scores[treatment]):
        raise ValueError('LED_DELTA')


def render_led_pair(saved: Record) -> dict[str, bytes]:
    status, summary = saved['status'], saved['summary']
    source = {k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}
    lines = ['# LED64/128 前四轮：横扫与列扫', f'训练状态：{status}；记录：{source["run_ref"]}',
             'SUCCEEDED 仅表示训练阶段完成，不代表原生进程成功。必须核对报告写入后的'
             ' LED_FINAL_BUDGET_OK 凭据与本次记录一致，并以最终 CLI exit=0 和外部限时为准。',
             f'记录 SHA256：{source["run_sha256"]}']
    bars = ''
    if status == 'SUCCEEDED':
        try:
            verify_pair(saved, config.LED_CONFIG)
        except (KeyError, TypeError, IndexError, ValueError) as error:
            raise ValueError('LED_REPORT_MISMATCH') from error
        cfg = config.LED_CONFIG
        test = summary['test']['LED']
        lines += ['差分 0x0000000000002000；每对独立合成密钥，对内同钥，正负均衡。',
                  '原始密文对 → C0、C1、异或 → 九槽横扫 / 列扫 → 27×64 → 残差骨干 → 单对判别。',
                  '每组 1,072,166 参数，无路由、无公开回退；列扫逐槽匹配 SKINNY 列扫。',
                  f'共用 TRAIN/DEV/TEST：{cfg.train}/{cfg.dev}/{cfg.test}；'
                  f'呈现行：{summary["rows"]}',
                  f'加密块 {saved["counts"]["completed_real_blocks"]}；'
                  f'更新 {saved["counts"]["completed_optimizer_updates"]}。',
                  f'独立初始化、同序打乱，FP32 Adam 余弦日程，{cfg.epochs} 轮，批量 {cfg.batch}。',
                  '全量 DEV BCE 最低（平局取最早）→ 两组严格重载冻结 → 同一 TEST 各一次。']
        for fit, label in zip(summary['fits'], ('横扫', '列扫'), strict=True):
            score = test['modes'][fit['mode']]
            graph = summary['models'][fit['id']]
            acc = 100*score['accuracy']
            lines += [f'{label}：选中第 {fit["best_epoch"]} 轮；DEV BCE {fit["best_bce"]:.10f}；'
                      f'TEST ACC {acc:.6f}%，BCE {score["bce"]:.10f}',
                      f'表 SHA256：{graph["table_sha256"]}；图 SHA256：{graph["sha256"]}',
                      f'权重：{fit["ref"]}；SHA256：{fit["sha256"]}']
            bars += f'<p>{label} TEST ACC <meter max="100" value="{acc}"></meter> {acc:.6f}%</p>'
        delta = test['column_minus_row']
        a, b = delta['accuracy_pp'], delta['bce']
        direction = '列扫较优' if a > 0 > b else '横扫较优' if a < 0 < b else '方向不明确'
        lines += [f'列扫减横扫：ACC {a:+.6f} 个百分点，BCE {b:+.10f}。观察方向：{direction}。',
                  '单种子探索；饱和或均接近随机时保留结论，不外推至完整 48 轮或实际系统。']
    else:
        lines.append(f'原因：{summary["reason"]}。配对结果未知，不作比较。')
    text = '\n\n'.join(lines)+'\n'
    html = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>LED 配对</title>'
            f'<pre style="white-space:pre-wrap">{escape(text)}</pre>{bars}</html>')
    return {'report.md': text.encode(), 'index.html': html.encode(),
            'source.json': canonical(dict(schema=1, **source)).encode()}
