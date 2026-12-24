"""Matched Feistel arms: public input binding, pairing evidence and saved-only report."""
from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from html import escape
from typing import Any

import numpy as np
from cipher_lab_plugins.innovation1.checkpoint import canonical
from cipher_lab_plugins.innovation1.four_single.structure_cards import WORD_ROTATIONS

from . import led_device
from .config import FEISTEL_CONFIGS, Config, Task

FIT_SECONDS = 1800
Record = dict[str, Any]


def protocol(cfg: Config) -> Record:
    return dict(precision='FP32', tf32=False, optimizer='Adam', schedule='update cosine',
                start=cfg.lr, stop=cfg.lr*.1, gradient_clip_norm=1., retry=0,
                fit_wall_seconds=FIT_SECONDS, selection='minimum full DEV BCE; earliest tie',
                shuffle_domain=('SIMON', 'SIMECK').index(cfg.ciphers[0]),
                shuffle='SeedSequence([shuffle_seed,domain,epoch])', init='scratch per arm',
                test='once per arm after all strict persisted reloads and freezes',
                new_cipher_blocks=0, new_null_words=0)


def graph(mode: str, task: Task) -> Record:
    value = dict(architecture='FeistelPairResNet', parameter_count=85121,
                 cipher=task.cipher, rounds=task.rounds, mode=mode, pair_count=1,
                 rotations=list(WORD_ROTATIONS[task.cipher]), input_shape=[7, 32],
                 last_channel={'A': 'zero', 'B': 'D', 'C': 'ROL16(D)'}[mode])
    return dict(value, sha256=sha256(canonical(value).encode()).hexdigest())


def initialize_arm(mode: str, task: Task, seed: int) -> tuple[Any, Callable[..., Any], Record]:
    import torch

    from cipher_lab.models.feistel_pair import FeistelPairResNet
    from cipher_lab.representations.feistel_pair import features
    from cipher_lab.training.steps import initialized_network

    with torch.device('cpu'):
        model = initialized_network(FeistelPairResNet, seed)
    rotations = WORD_ROTATIONS[task.cipher]

    def forward(bits: torch.Tensor) -> Any:
        return model(features(bits, rotations, mode))

    return model, forward, graph(mode, task)


def initial_parameters(model: Any) -> str:
    digest = sha256()
    count = 0
    for name, parameter in model.named_parameters():
        if parameter.device.type != 'cpu':
            raise ValueError('FEISTEL_CPU_REQUIRED')
        value = parameter.detach().contiguous().numpy()
        if not parameter.requires_grad or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError('FEISTEL_INITIAL_STATE')
        count += value.size
        digest.update(canonical([name, value.shape, str(value.dtype)]).encode())
        digest.update(value.tobytes())
    if count != 85121:
        raise ValueError('FEISTEL_INITIAL_MISMATCH')
    return digest.hexdigest()


def order_plan(cfg: Config, domain: int, policy: Record, check: Callable[[], None]) -> list[str]:
    """Commit to every epoch before A; only retain hashes, not full permutations."""
    if domain != policy['shuffle_domain']:
        raise ValueError('FEISTEL_SHUFFLE_DOMAIN')
    plan = []
    for epoch in range(1, cfg.epochs+1):
        check()
        seed = np.random.SeedSequence([cfg.shuffle_seed, domain, epoch])
        order = np.random.default_rng(seed).permutation(np.arange(cfg.train))
        plan.append(sha256(order).hexdigest())
        del order
    return plan


def validate_run(cfg: Config, summary: Record) -> None:
    led_device.validate_record(summary['admission'])
    reuse = summary['reuse']
    if (not any(canonical(cfg.to_dict()) == canonical(c.to_dict()) for c in FEISTEL_CONFIGS)
            or reuse['source_run_id'] != cfg.source_run_id
            or reuse['source_run_sha256'] != cfg.source_run_sha256
            or canonical(reuse['task']) != canonical(asdict(cfg.tasks[0]))
            or reuse['test_previously_observed'] is not True):
        raise ValueError('FEISTEL_SOURCE')


def bind_panel(summary: Record, split: str, digest: str, rows: int) -> None:
    pin = summary['reuse']['panels'][split]
    if (split in summary['panels'] or digest != pin['sha256'] or rows != pin['groups']
            or (split == 'test' and len(summary.get('frozen_before_test', [])) != 3)):
        raise ValueError('FEISTEL_PANEL')
    summary['panels'][split] = digest


def bind_order(fits: list[Record], curve: Record, order: Any, expected: str) -> None:
    digest = sha256(order).hexdigest()
    if digest != expected:
        raise ValueError('FEISTEL_SHUFFLE_PLAN')
    if any(f['curves'][curve['epoch']-1]['order_sha256'] != digest for f in fits[:-1]):
        raise ValueError('FEISTEL_SHUFFLE')
    curve['order_sha256'] = digest


def ledger(cfg: Config, counts: Record, epochs: int, tests: int = 0) -> None:
    expected = dict(real_blocks=0, null_words=0, optimizer_updates=epochs*cfg.train//cfg.batch,
                    forward_rows=epochs*(cfg.train+cfg.dev)+tests*cfg.test)
    for prefix in ('attempted_', 'completed_'):
        if any(type(counts.get(prefix+k)) is not int or counts[prefix+k] != n
               for k, n in expected.items()):
            raise ValueError('FEISTEL_ACCOUNTING')


def verify_fits(cfg: Config, summary: Record) -> None:
    fits = summary['fits']
    task = cfg.tasks[0]
    if (len(fits) != 3 or len(summary['device_checks']) != 3 or len(summary['models']) != 3
            or len(summary['order_plan_sha256']) != cfg.epochs):
        raise ValueError('FEISTEL_FITS')
    for i, mode in enumerate(cfg.modes):
        fit = fits[i]
        slot = f'{task.cipher}-{mode}-best'
        ref = f'model/{slot}.pt'
        timing = fit['active_time']
        led_device.validate_record(fit['device_check'])
        expected = graph(mode, task)
        if (fit['id'] != slot or fit['mode'] != mode or fit['ref'] != ref
                or summary['models'][slot] != expected or fit['graph_sha256'] != expected['sha256']
                or fit['device_check'] != summary['device_checks'][i]
                or timing['wall_limit_seconds'] != FIT_SECONDS
                or not 0 <= timing['wall_seconds'] <= FIT_SECONDS
                or fit['panels'] != {s: summary['panels'][s] for s in ('train', 'dev')}
                or not re.fullmatch('[0-9a-f]{64}', fit['initial_parameters_sha256'])
                or fit['initial_parameters_sha256'] != summary['initial_parameters_sha256'][mode]
                or fit['initial_parameters_sha256'] != fits[0]['initial_parameters_sha256']
                or len(fit['curves']) != cfg.epochs):
            raise ValueError('FEISTEL_FIT_IDENTITY')
        for j, curve in enumerate(fit['curves']):
            if (curve['epoch'] != j+1 or curve['dev']['groups'] != cfg.dev
                    or curve['train']['completed'] != cfg.train//cfg.batch
                    or curve['train']['unknown_losses'] != 0
                    or not re.fullmatch('[0-9a-f]{64}', curve['order_sha256'])
                    or curve['order_sha256'] != summary['order_plan_sha256'][j]
                    or curve['order_sha256'] != fits[0]['curves'][j]['order_sha256']):
                raise ValueError('FEISTEL_CURVE')
        selected = min(fit['curves'], key=lambda c: c['dev']['bce'])
        if (fit['best_epoch'] != selected['epoch'] or fit['best_bce'] != selected['dev']['bce']
                or fit['persisted_reload'] != dict(ref=ref, sha256=fit['sha256'],
                                                  epoch=selected['epoch'])):
            raise ValueError('FEISTEL_RELOAD')


def delta(pair: Record) -> Record:
    """B minus comparator. Legacy paired_scores uses the reverse sign for BCE."""
    diff, hits = pair['bce_difference'], pair['correctness']
    n = diff['n']
    gain = pair['accuracy_gain']
    discordant = hits['generic_only'] + hits['wired_only']
    se = math.sqrt(max(0., discordant-n*gain**2)/(n*(n-1)))

    def interval(mean: float, error: float) -> list[float]:
        return [mean-1.959963984540054*error, mean+1.959963984540054*error]

    return dict(accuracy_pp=100*gain, accuracy_pp_ci95=interval(100*gain, 100*se),
                bce=-diff['mean'], bce_ci95=interval(-diff['mean'], diff['paired_mean_se']))


def finish(cfg: Config, summary: Record, counts: Record, ba: Record, bc: Record) -> None:
    ledger(cfg, counts, 3*cfg.epochs, 3)
    if ba['wired'] != bc['wired'] or any(p['bce_difference']['n'] != cfg.test for p in (ba, bc)):
        raise ValueError('FEISTEL_TEST')
    summary['test'][cfg.ciphers[0]] = dict(
        modes=dict(A=ba['generic'], B=ba['wired'], C=bc['generic']),
        paired={'B-A': delta(ba), 'B-C': delta(bc)})
    summary['rows'] = dict(train=3*cfg.epochs*cfg.train, dev=3*cfg.epochs*cfg.dev, test=3*cfg.test)


def render_feistel(saved: Record) -> dict[str, bytes]:
    source = {k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}
    summary = saved['summary']
    lines = [f'# Feistel 单对差分：{saved["status"]}', f'记录 SHA256：{source["run_sha256"]}']
    if saved['status'] == 'SUCCEEDED':
        cfg, = [c for c in FEISTEL_CONFIGS if canonical(c.to_dict()) == canonical(saved['recipe'])]
        validate_run(cfg, summary)
        verify_fits(cfg, summary)
        ledger(cfg, saved['counts'], 3*cfg.epochs, 3)
        task = cfg.tasks[0]
        test = summary['test'][task.cipher]
        artifacts = saved['artifacts']
        if (summary['method'] != cfg.method or summary['matched_policy'] != protocol(cfg)
                or summary['frozen_before_test'] != [f['id'] for f in summary['fits']]):
            raise ValueError('FEISTEL_REPORT')
        for split in ('train', 'dev', 'test'):
            digest = artifacts[f'dataset/{task.cipher}-{split}.npz']['sha256']
            if (digest != summary['panels'][split]
                    or digest != summary['reuse']['panels'][split]['sha256']):
                raise ValueError('FEISTEL_PANEL')
        lines += [f'{task.variant}，{task.rounds} 轮，输入差分 (0, 0x40)，来源 {cfg.source_run_id}',
                  '固定前六通道 → A 零 / B 上一轮右字差分 D / C 左旋 16 位 D → 同构网络。',
                  '每组独立初始化；完整 DEV 最小 BCE（平局取最早），三组严格重载冻结后各测一次。',
                  '区间为固定模型、面板行配对差的正态近似 95% 区间，不含训练方差。',
                  '已观察面板、单种子探索，仅限缩减轮合成数据，不外推真实系统。']
        for fit in summary['fits']:
            if artifacts[fit['ref']]['sha256'] != fit['sha256']:
                raise ValueError('FEISTEL_MODEL')
            mode = fit['mode']
            score = test['modes'][mode]
            lines.append(f'## {mode}：epoch {fit["best_epoch"]}，TEST ACC {score["accuracy"]:.4%}，'
                         f'BCE {score["bce"]:.8f}，权重 SHA256 {fit["sha256"]}')
            lo, hi = score['wilson95']
            lines.append(f'TEST ACC Wilson 95% [{lo:.4%}, {hi:.4%}]；'
                         f'拟合 {fit["active_time"]["wall_seconds"]:.2f} 秒。')
            lines.append('DEV epoch / ACC / BCE\n' + '\n'.join(
                f'{c["epoch"]} / {c["dev"]["accuracy"]:.4%} / {c["dev"]["bce"]:.8f}'
                for c in fit['curves']))
        lines += ['## TEST 配对差（B 减对照）',
                  '仅 ACC 上升且 BCE 下降记为同向；冲突或接近随机时保留判断。']
        for key in ('B-A', 'B-C'):
            d = test['paired'][key]
            b, other = test['modes']['B'], test['modes'][key[-1]]
            if (b['groups'] != cfg.test or other['groups'] != cfg.test
                    or d['accuracy_pp'] != 100*(b['accuracy']-other['accuracy'])
                    or not math.isclose(d['bce'], b['bce']-other['bce'], abs_tol=1e-12)
                    or any(not d[k+'_ci95'][0] <= d[k] <= d[k+'_ci95'][1]
                           for k in ('accuracy_pp', 'bce'))):
                raise ValueError('FEISTEL_DELTA')
            lines.append(f'{key}：ACC {d["accuracy_pp"]:+.4f} 百分点 {d["accuracy_pp_ci95"]}；'
                         f'BCE {d["bce"]:+.8f} {d["bce_ci95"]}')
    else:
        lines.append(f'原因：{summary["reason"]}。未完成配对，不作比较。')
    text = '\n\n'.join(lines)+'\n'
    html = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>Feistel</title>'
            f'<pre style="white-space:pre-wrap">{escape(text)}</pre></html>')
    return {'report.md': text.encode(), 'index.html': html.encode(),
            'source.json': canonical(dict(schema=1, **source)).encode()}
