"""Saved-only strict verification and three-file report renderer for cross_rep."""
from __future__ import annotations

import json
import math
import re
from hashlib import sha256
from html import escape
from itertools import combinations
from typing import Any, TypeGuard

from cipher_lab_plugins.innovation1.checkpoint import canonical

from . import device_gate
from .config import Config, is_dbitnet_method, is_mlp_method, model_slot, projection_flat_for_method
from .model import (
    DBITNET_ADD_FILTERS,
    DBITNET_BASE_FILTERS,
    DBITNET_HEAD_DIMS,
    dbitnet_dilation_rates,
    dbitnet_effective_shape,
)
from .representations import REPRESENTATION_SHAPES, representation_identity
from .training import (
    _detect_ln2_lock,
    _representation_args,
    expected_parameter_count,
    protocol,
    verify_final_counts,
)

Record = dict[str, Any]
_HEX64 = re.compile(r'^[a-f0-9]{64}$', re.ASCII)
_Z95 = 1.959963984540054


def _is_hex64(value: object) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _close(actual: object, expected: float, tol: float = 1e-9) -> bool:
    return _is_finite_number(actual) and math.isclose(
        float(actual), expected, rel_tol=tol, abs_tol=tol
    )


def verify_saved(saved: Record, cfg: Config) -> None:
    """Strictly verify all saved scientific and audit invariants without model forwards."""
    summary = saved.get('summary')
    artifacts = saved.get('artifacts')
    counts = saved.get('counts')
    if (not isinstance(summary, dict) or not isinstance(artifacts, dict)
            or not isinstance(counts, dict)):
        raise ValueError('CROSS_REP_MISSING_REQUIRED_BLOCKS')

    if (saved.get('status') != 'SUCCEEDED'
            or summary.get('status') != 'SUCCEEDED'
            or canonical(saved.get('recipe')) != canonical(cfg.to_dict())
            or summary.get('method') != cfg.method
            or summary.get('matched_policy') != protocol(cfg)):
        raise ValueError('CROSS_REP_RECIPE_MISMATCH')

    verify_final_counts(cfg, counts)
    admission = summary.get('admission')
    device_gate.validate_record(admission)
    assert isinstance(admission, dict)

    saved_run_id = saved.get('run_id')
    expected_recipe_sha = sha256(canonical(cfg.to_dict()).encode('ascii')).hexdigest()
    expected_task = dict(
        cipher=cfg.task.cipher,
        variant=cfg.task.variant,
        family=cfg.task.family,
        rounds=cfg.task.rounds,
        difference=list(cfg.task.difference),
        word_bits=cfg.task.word_bits,
    )
    if (type(saved_run_id) is not str or not saved_run_id
            or summary.get('run_id') != saved_run_id
            or summary.get('recipe_sha256') != expected_recipe_sha
            or summary.get('backend') not in ('ciphers', 'artificial')
            or summary.get('task') != expected_task):
        raise ValueError('CROSS_REP_IDENTITY_MISMATCH')

    source = saved.get('source')
    expected_src_sha = (
        sha256(canonical(source).encode('ascii')).hexdigest() if isinstance(source, dict) else ''
    )
    if not isinstance(source, dict) or summary.get('source_sha256') != expected_src_sha:
        raise ValueError('CROSS_REP_SOURCE_MISMATCH')

    cipher = cfg.task.cipher
    panels = summary.get('panels')
    if not isinstance(panels, dict) or set(panels.keys()) != {'train', 'dev', 'test'}:
        raise ValueError('CROSS_REP_PANELS_MISSING')
    for split in ('train', 'dev', 'test'):
        ref = f'dataset/{cipher}-{split}.npz'
        art = artifacts.get(ref)
        digest = panels.get(split)
        if not _is_hex64(digest) or not isinstance(art, dict) or art.get('sha256') != digest:
            raise ValueError('CROSS_REP_PANEL_ARTIFACT_MISMATCH')

    fits = summary.get('fits')
    models = summary.get('models')
    device_checks = summary.get('device_checks')
    order_plan = summary.get('order_plan_sha256')
    frozen = summary.get('frozen_before_test')
    expected_slots = [model_slot(cipher, mode) for mode in cfg.modes]
    if (not isinstance(fits, list) or len(fits) != len(cfg.modes)
            or not isinstance(models, dict) or set(models.keys()) != set(expected_slots)
            or not isinstance(device_checks, list) or len(device_checks) != len(cfg.modes)
            or not isinstance(order_plan, list) or len(order_plan) != cfg.epochs
            or any(not _is_hex64(item) for item in order_plan)
            or frozen != expected_slots):
        raise ValueError('CROSS_REP_FIT_CONTRACT_MISMATCH')

    trunk_hashes: set[str] = set()
    for index, mode in enumerate(cfg.modes):
        fit = fits[index]
        slot = expected_slots[index]
        ref = f'model/{slot}.pt'
        device_gate.validate_record(device_checks[index])
        device_gate.validate_record(fit.get('device_check'))
        if (fit.get('device_check') != device_checks[index]
                or device_checks[index]['physical_index'] != admission['physical_index']
                or device_checks[index]['uuid'] != admission['uuid']):
            raise ValueError('CROSS_REP_DEVICE_CHECK_MISMATCH')

        graph = models.get(slot)
        art = artifacts.get(ref)
        if not isinstance(graph, dict) or not isinstance(art, dict):
            raise ValueError('CROSS_REP_MISSING_GRAPH_OR_ARTIFACT')
        body = {k: v for k, v in graph.items() if k != 'sha256'}
        expected_graph_sha = sha256(canonical(body).encode('ascii')).hexdigest()
        channels_in, length = REPRESENTATION_SHAPES[mode]
        perm, rotations, backstep_rounds = _representation_args(mode, cfg.task)
        expected_rep = representation_identity(
            mode, permutation=perm, rotations=rotations, backstep_rounds=backstep_rounds
        )
        trunk_sha = fit.get('trunk_readout_sha256')
        if is_dbitnet_method(cfg.method):
            eff_c, eff_l = dbitnet_effective_shape(channels_in, length)
            arch_ok = (
                graph.get('architecture') == 'unified-rep-dbitnet-v1'
                and graph.get('effective_input_shape') == [eff_c, eff_l]
                and graph.get('dilation_rates') == list(dbitnet_dilation_rates(eff_l))
                and graph.get('base_filters') == DBITNET_BASE_FILTERS
                and graph.get('add_filters') == DBITNET_ADD_FILTERS
                and graph.get('head_dims') == list(DBITNET_HEAD_DIMS)
                and graph.get('norm') == 'BatchNorm1d'
            )
        elif is_mlp_method(cfg.method):
            arch_ok = (
                graph.get('architecture') == 'unified-rep-mlp-v1'
                and graph.get('input_dim') == channels_in * length
                and graph.get('stem_dim') == 96
                and graph.get('trunk_width') == 128
                and graph.get('trunk_blocks') == 2
                and graph.get('norm') == 'LayerNorm'
            )
        else:
            expected_proj_flat = projection_flat_for_method(cfg.method)
            arch_ok = (
                graph.get('architecture') == 'unified-rep-resnet-v1'
                and graph.get('projection_channels') == expected_proj_flat // length
                and graph.get('projection_flat') == expected_proj_flat
                and graph.get('trunk_channels') == 64
                and graph.get('trunk_blocks') == 3
                and graph.get('norm') == 'GroupNorm(8)'
            )
        if (not _is_hex64(trunk_sha)
                or graph.get('sha256') != expected_graph_sha
                or not arch_ok
                or graph.get('variant') != cfg.task.variant
                or graph.get('family') != cfg.task.family
                or graph.get('pair_count') != 1
                or graph.get('mode') != mode
                or graph.get('cipher') != cipher
                or graph.get('rounds') != cfg.rounds
                or graph.get('input_shape') != [channels_in, length]
                or graph.get('parameter_count') != expected_parameter_count(mode, cfg.method)
                or graph.get('representation') != expected_rep
                or not _is_hex64(graph.get('all_parameters_init_sha256'))
                or graph.get('trunk_readout_init_sha256') != trunk_sha
                or fit.get('graph_sha256') != expected_graph_sha
                or fit.get('id') != slot
                or fit.get('mode') != mode
                or fit.get('ref') != ref
                or not _is_hex64(fit.get('sha256'))
                or fit.get('sha256') != art.get('sha256')
                or fit.get('panels') != panels):
            raise ValueError('CROSS_REP_GRAPH_MISMATCH')
        trunk_hashes.add(str(trunk_sha))

        curves = fit.get('curves')
        if not isinstance(curves, list) or len(curves) != cfg.epochs:
            raise ValueError('CROSS_REP_CURVE_MISMATCH')
        best_epoch = -1
        best_bce = math.inf
        for epoch_idx, row in enumerate(curves, 1):
            if (not isinstance(row, dict)
                    or row.get('epoch') != epoch_idx
                    or row.get('order_sha256') != order_plan[epoch_idx - 1]):
                raise ValueError('CROSS_REP_ORDER_MISMATCH')
            train_bce = row.get('train_bce')
            dev_bce = row.get('dev_bce')
            dev_acc = row.get('dev_accuracy')
            if (not _is_finite_number(train_bce) or float(train_bce) < 0.0
                    or not _is_finite_number(dev_bce) or float(dev_bce) < 0.0
                    or not _is_finite_number(dev_acc)
                    or not 0.0 <= float(dev_acc) <= 1.0):
                raise ValueError('CROSS_REP_CURVE_MISMATCH')
            if float(dev_bce) < best_bce:
                best_bce = float(dev_bce)
                best_epoch = epoch_idx
        if (type(fit.get('loss_locked_ln2')) is not bool
                or fit['loss_locked_ln2'] != _detect_ln2_lock(curves)):
            raise ValueError('CROSS_REP_CURVE_MISMATCH')
        if (fit.get('best_epoch') != best_epoch
                or not _close(fit.get('best_dev_bce'), best_bce)
                or fit.get('persisted_reload') != dict(
                    ref=ref, sha256=fit['sha256'], epoch=best_epoch
                )):
            raise ValueError('CROSS_REP_SELECTION_MISMATCH')

    if len(trunk_hashes) != 1:
        raise ValueError('CROSS_REP_TRUNK_INIT_MISMATCH')

    test_root = summary.get('test')
    test_section = test_root.get(cipher) if isinstance(test_root, dict) else None
    if not isinstance(test_section, dict):
        raise ValueError('CROSS_REP_MISSING_TEST')

    modes_block = test_section.get('modes')
    pairwise_block = test_section.get('pairwise')
    expected_pairs = {f'{b}_minus_{a}' for a, b in combinations(cfg.modes, 2)}
    if (not isinstance(modes_block, dict) or set(modes_block.keys()) != set(cfg.modes)
            or not isinstance(pairwise_block, dict)
            or set(pairwise_block.keys()) != expected_pairs):
        raise ValueError('CROSS_REP_TEST_SCHEMA_MISMATCH')

    for mode in cfg.modes:
        score = modes_block[mode]
        if not isinstance(score, dict) or score.get('groups') != cfg.test:
            raise ValueError('CROSS_REP_TEST_DENOMINATOR_MISMATCH')
        acc_raw = score.get('accuracy')
        bce_raw = score.get('bce')
        tpr_raw = score.get('tpr')
        tnr_raw = score.get('tnr')
        wilson = score.get('wilson95')
        if (not _is_finite_number(acc_raw) or not _is_finite_number(bce_raw)
                or not _is_finite_number(tpr_raw) or not _is_finite_number(tnr_raw)
                or not isinstance(wilson, list) or len(wilson) != 2
                or not _is_finite_number(wilson[0]) or not _is_finite_number(wilson[1])):
            raise ValueError('CROSS_REP_TEST_METRIC_INVALID')
        acc_val = float(acc_raw)
        bce_val = float(bce_raw)
        tpr_val = float(tpr_raw)
        tnr_val = float(tnr_raw)
        w_lo, w_hi = float(wilson[0]), float(wilson[1])
        n_f = float(cfg.test)
        zz = _Z95 * _Z95
        w_center = (acc_val + zz / (2.0 * n_f)) / (1.0 + zz / n_f)
        w_half = (
            _Z95 * math.sqrt(acc_val * (1.0 - acc_val) / n_f + zz / (4.0 * n_f * n_f))
            / (1.0 + zz / n_f)
        )
        if (not 0.0 <= acc_val <= 1.0 or bce_val < 0.0
                or not 0.0 <= tpr_val <= 1.0 or not 0.0 <= tnr_val <= 1.0
                or not _close(0.5 * (tpr_val + tnr_val), acc_val, tol=1e-9)
                or w_lo > w_hi
                or not _close(w_lo, w_center - w_half, tol=1e-9)
                or not _close(w_hi, w_center + w_half, tol=1e-9)):
            raise ValueError('CROSS_REP_TEST_METRIC_INVALID')

    for base_mode, treat_mode in combinations(cfg.modes, 2):
        key = f'{treat_mode}_minus_{base_mode}'
        item = pairwise_block[key]
        if not isinstance(item, dict) or item.get('n') != cfg.test:
            raise ValueError('CROSS_REP_PAIRWISE_INTEGRITY')
        corr = item.get('correctness')
        if not isinstance(corr, dict):
            raise ValueError('CROSS_REP_PAIRWISE_INTEGRITY')
        both_raw = corr.get('both')
        n01_raw = corr.get('baseline_only')
        n10_raw = corr.get('treatment_only')
        neither_raw = corr.get('neither')
        if (type(both_raw) is not int or type(n01_raw) is not int
                or type(n10_raw) is not int or type(neither_raw) is not int
                or both_raw < 0 or n01_raw < 0 or n10_raw < 0 or neither_raw < 0
                or both_raw + n01_raw + n10_raw + neither_raw != cfg.test):
            raise ValueError('CROSS_REP_PAIRWISE_COUNTS')
        both, n01, n10 = both_raw, n01_raw, n10_raw
        n = cfg.test
        if (not _close(modes_block[base_mode]['accuracy'], (both + n01) / n, tol=1e-9)
                or not _close(modes_block[treat_mode]['accuracy'], (both + n10) / n, tol=1e-9)):
            raise ValueError('CROSS_REP_PAIRWISE_ACCURACY_MISMATCH')
        exp_acc_pp = 100.0 * (n10 - n01) / n
        var_acc = max(0.0, (n10 + n01 - ((n10 - n01) ** 2) / n) / (n * (n - 1))) if n >= 2 else 0.0
        exp_half = 100.0 * _Z95 * math.sqrt(var_acc)
        exp_mcnemar = (
            ((max(0.0, abs(n10 - n01) - 1.0)) ** 2) / (n10 + n01) if (n10 + n01) > 0 else 0.0
        )
        exp_bce = float(modes_block[treat_mode]['bce']) - float(modes_block[base_mode]['bce'])
        bce_sum_raw = item.get('bce_sum')
        bce_m2_raw = item.get('bce_m2')
        bce_se_raw = item.get('bce_paired_mean_se')
        if not _is_finite_number(bce_sum_raw) or not _is_finite_number(bce_m2_raw):
            raise ValueError('CROSS_REP_PAIRWISE_BCE_STATS')
        bce_m2 = float(bce_m2_raw)
        if bce_m2 < 0.0 or not _close(float(bce_sum_raw) / n, exp_bce, tol=1e-7):
            raise ValueError('CROSS_REP_PAIRWISE_BCE_STATS')
        if n >= 2:
            exp_bce_se = math.sqrt(bce_m2 / (n * (n - 1)))
            if not _close(bce_se_raw, exp_bce_se, tol=1e-7):
                raise ValueError('CROSS_REP_PAIRWISE_BCE_STATS')
        else:
            exp_bce_se = 0.0
            if bce_se_raw is not None:
                raise ValueError('CROSS_REP_PAIRWISE_BCE_STATS')
        exp_bce_half = _Z95 * exp_bce_se
        ci_acc = item.get('accuracy_pp_ci95')
        ci_bce = item.get('bce_ci95')
        if (not _close(item.get('accuracy_pp'), exp_acc_pp, tol=1e-7)
                or not _close(item.get('bce'), exp_bce, tol=1e-7)
                or not _close(item.get('mcnemar_chi2_cc'), exp_mcnemar, tol=1e-7)
                or not isinstance(ci_acc, list) or len(ci_acc) != 2
                or not _close(ci_acc[0], exp_acc_pp - exp_half, tol=1e-7)
                or not _close(ci_acc[1], exp_acc_pp + exp_half, tol=1e-7)
                or not isinstance(ci_bce, list) or len(ci_bce) != 2
                or not _close(ci_bce[0], exp_bce - exp_bce_half, tol=1e-7)
                or not _close(ci_bce[1], exp_bce + exp_bce_half, tol=1e-7)):
            raise ValueError('CROSS_REP_PAIRWISE_INTEGRITY')

    exp_no_signal = all(
        abs(float(modes_block[m]['accuracy']) - 0.5) <= 0.003
        and float(modes_block[m]['bce']) >= 0.6930
        for m in cfg.modes
    )
    if (type(test_section.get('no_signal_flag')) is not bool
            or test_section['no_signal_flag'] != exp_no_signal):
        raise ValueError('CROSS_REP_NO_SIGNAL_MISMATCH')

    expected_corr_ref = f'dataset/{cipher}-test-correctness.npz'
    corr_ref = test_section.get('correctness_ref')
    corr_sha = test_section.get('correctness_sha256')
    corr_art = artifacts.get(expected_corr_ref)
    if (corr_ref != expected_corr_ref
            or not _is_hex64(corr_sha)
            or not isinstance(corr_art, dict)
            or corr_art.get('sha256') != corr_sha):
        raise ValueError('CROSS_REP_CORRECTNESS_ARTIFACT_MISMATCH')


def render_report(saved: Record, cfg: Config) -> str:
    """Render a read-only Chinese Markdown summary from verified saved results."""
    verify_saved(saved, cfg)
    summary = saved['summary']
    task = summary['task']
    cipher = task['cipher']
    test_block = summary['test'][cipher]
    modes = test_block['modes']
    pairwise = test_block['pairwise']

    baseline_mode = cfg.modes[0]
    section_title = (
        '## 一、五组输入表示 TEST 结果'
        if len(cfg.modes) == 5
        else f'## 一、{len(cfg.modes)} 组输入表示 TEST 结果'
    )
    lines = [
        f"# 跨输入表示统一骨干对照报告：{task['variant']}（r{task['rounds']}）",
        '',
        f"- **方法**：`{summary['method']}`",
        f"- **密码家族与测点**：{task['family']} / {task['variant']} / r{task['rounds']} / "
        f"差分 `{task['difference']}`",
        f"- **数据规模**：TRAIN {cfg.train:,}、DEV {cfg.dev:,}、TEST {cfg.test:,}，"
        f"{cfg.epochs} epochs（batch {cfg.batch}）",
        f"- **无信号标记**：`{test_block['no_signal_flag']}`",
        '',
        section_title,
        '',
        (
            '| 表示 | 参数量 | 选中周期 | TEST ACC (%) | TEST BCE | '
            f'相对 {baseline_mode} (pp) | 95% CI (pp) |'
        ),
        '|---|---:|---:|---:|---:|---:|---|',
    ]

    fits_by_mode = {fit['mode']: fit for fit in summary['fits']}
    models = summary['models']
    for mode in cfg.modes:
        score = modes[mode]
        fit = fits_by_mode[mode]
        params = models[model_slot(cipher, mode)]['parameter_count']
        acc_pct = 100.0 * float(score['accuracy'])
        bce_val = float(score['bce'])
        if mode == baseline_mode:
            delta_str, ci_str = '0.0000', '基准'
        else:
            pair = pairwise[f'{mode}_minus_{baseline_mode}']
            lo, hi = pair['accuracy_pp_ci95']
            delta_str = f"{float(pair['accuracy_pp']):+.4f}"
            ci_str = f'[{float(lo):+.4f}, {float(hi):+.4f}]'
        lines.append(
            f'| {mode} | {params:,} | {fit["best_epoch"]} | {acc_pct:.4f} | '
            f'{bce_val:.6f} | {delta_str} | {ci_str} |'
        )

    lines.extend([
        '',
        '## 二、全两两配对统计（McNemar 与配对 95% CI）',
        '',
        '| 对比项 | ACC 差 (pp) | ACC 95% CI (pp) | BCE 差 | McNemar $\\chi^2_{cc}$ |',
        '|---|---:|---|---:|---:|',
    ])
    for key in sorted(pairwise):
        item = pairwise[key]
        lo, hi = item['accuracy_pp_ci95']
        lines.append(
            f'| `{key}` | {float(item["accuracy_pp"]):+.4f} | '
            f'[{float(lo):+.4f}, {float(hi):+.4f}] | '
            f'{float(item["bce"]):+.6f} | {float(item["mcnemar_chi2_cc"]):.4f} |'
        )

    lines.extend([
        '',
        '## 三、限制说明',
        '',
        '- 配对置信区间与 McNemar 统计量仅量化给定模型在当前 TEST 面板上的抽样波动，'
        '训练方差需结合多随机种子独立重复评估。',
        '- 结论限于指定减轮、指定明文差分及合成单对样本。',
        '',
    ])
    return '\n'.join(lines)


def render_bundle(saved: Record, cfg: Config, *, run_sha256: str) -> dict[str, bytes]:
    """Render the exact three-file report bundle required by RunStore.write_report_files."""
    if not _is_hex64(run_sha256):
        raise ValueError('CROSS_REP_INVALID_RUN_SHA256')
    markdown = render_report(saved, cfg)
    summary = saved['summary']
    task = summary['task']
    title = f"跨输入表示统一骨干对照报告：{task['variant']}（r{task['rounds']}）"
    html = (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        f'<title>{escape(title)}</title>'
        '<style>body{font-family:sans-serif;max-width:960px;margin:2rem auto;line-height:1.6;}'
        'pre{white-space:pre-wrap;background:#f7f7f7;padding:1rem;border-radius:6px;}</style>'
        f'</head><body><h1>{escape(title)}</h1>'
        f'<pre>{escape(markdown)}</pre></body></html>\n'
    )
    run_id = saved.get('run_id')
    if type(run_id) is not str or not run_id:
        raise ValueError('CROSS_REP_INVALID_RUN_ID')
    source_meta = {
        'schema': 1,
        'run_id': run_id,
        'run_ref': f'data/{run_id}/run.json',
        'run_sha256': run_sha256,
    }
    source_json = json.dumps(source_meta, ensure_ascii=False, sort_keys=True) + '\n'
    return {
        'report.md': markdown.encode('utf-8'),
        'index.html': html.encode('utf-8'),
        'source.json': source_json.encode('utf-8'),
    }
