"""Strict saved-only stage P1 validation and Chinese public reports (stdlib)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from html import escape
from typing import Any, cast

from cipher_lab.config import Policy

from . import config, identity, score
from .score import equal, integer, number, record


@dataclass(frozen=True)
class _Settings:
    """Explicit typed artificial-fixture seam; production always uses config.recipe()."""

    recipe: dict[str, object]


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _identity(value: object, source_sha: str) -> dict[str, object]:
    v = record(value)
    if (
        v.get('method') != config.METHOD
        or v.get('model_identity') != config.MODEL_IDENTITY
        or v.get('source_sha256') != source_sha
    ):
        raise ValueError('wrong stage P1 identity')
    return v


def _audit(test: dict[str, object], recipe: dict[str, object]) -> None:
    for split in ('train', 'test'):
        if integer(test.get(f'{split}_rows')) != integer(recipe[f'{split}_rows']):
            raise ValueError('wrong public panel rows')
        expected = record(recipe['panel'])[f'{split}_plaintext_sha256']
        if test.get(f'{split}_plaintext_sha256') != expected:
            raise ValueError('wrong ordered plaintext identity')
    if test.get('key_archive_sha256') != config.KEY_ARCHIVE_SHA256:
        raise ValueError('wrong original archive identity')
    keys = record(test.get('key_sha256'), {config.CIPHER})
    if record(test.get('key_archive_ids'), {config.CIPHER}) != {config.CIPHER:
                                                               config.KEY_ARCHIVE_ID}:
        raise ValueError('wrong key archive identity')
    archives = record(test.get('key_archives'), {config.KEY_ARCHIVE_ID})
    if record(archives[config.KEY_ARCHIVE_ID], {'bytes', 'sha256'}) != {
        'bytes': config.KEY_ARCHIVE_BYTES, 'sha256': config.KEY_ARCHIVE_SHA256
    }:
        raise ValueError('wrong key archive format')
    pair = record(keys[config.CIPHER], {'k01', 'k02'})
    if identity.digest(pair['k01']) == identity.digest(pair['k02']):
        raise ValueError('duplicate public key identity')
    for slot in config.SLOTS:
        identity.key_digest(test, slot)


def _cells(
    saved: dict[str, object], settings: _Settings
) -> tuple[dict[str, object], dict[str, object]]:
    summary = record(saved['summary'])
    source = record(saved['source'])
    if not source:
        raise ValueError('missing source inventory')
    for digest in source.values():
        identity.digest(digest)
    source_sha = identity.canonical_sha(source)
    test = _identity(summary.get('test'), source_sha)
    if set(summary) != {'reason', 'test'}:
        _identity(summary, source_sha)
    keys, activated, bindings = (
        record(test.get(k), None) for k in ('keys', 'activated', 'bindings')
    )
    if (
        not set(keys) <= set(config.SLOTS)
        or set(activated) != set(keys)
        or not set(keys) <= set(bindings) <= set(config.SLOTS)
        or any(v is not True for v in activated.values())
    ):
        raise ValueError('invalid committed TEST matrix')
    if keys or bindings or 'key_archives' in test:
        _audit(test, settings.recipe)
    artifacts = record(saved.get('artifacts'))
    rows = integer(settings.recipe['test_rows'], 1)
    epochs = integer(settings.recipe['epochs'], 1)
    steps = epochs * (
        (integer(settings.recipe['train_rows'], 1) + integer(settings.recipe['batch_size'], 1) - 1)
        // integer(settings.recipe['batch_size'], 1)
    )
    seen_digests: set[str] = set()
    for slot, binding in bindings.items():
        b = record(binding, {'descriptor', 'checkpoint_identity', 'selected'})
        expected = identity.descriptor(
            slot, key_sha256=identity.key_digest(test, slot), source_sha256=source_sha
        )
        actual = record(b['descriptor'])
        if _canonical(actual) != _canonical(expected) or b[
            'checkpoint_identity'
        ] != identity.literal(actual):
            raise ValueError('wrong per-key checkpoint identity')
        selected = record(b['selected'], {'epoch', 'step', 'train_bce', 'ref', 'sha256'})
        if (
            integer(selected['epoch']) != epochs
            or integer(selected['step']) != steps
            or number(selected['train_bce']) < 0
            or selected['ref'] != f'model/{slot}.pt'
        ):
            raise ValueError('not a fixed-final checkpoint')
        artifact = record(artifacts.get(f'model/{slot}.pt'), {'kind', 'bytes', 'sha256'})
        if (
            artifact['kind'] != 'model'
            or not 0 < integer(artifact['bytes']) <= integer(settings.recipe['checkpoint_bytes'])
            or identity.digest(artifact['sha256']) != identity.digest(selected['sha256'])
        ):
            raise ValueError('wrong checkpoint artifact')
        digest = identity.digest(selected['sha256'])
        if digest in seen_digests:
            raise ValueError('duplicate per-key checkpoint bytes')
        seen_digests.add(digest)
    for slot, value in keys.items():
        score.validate(value, config.CIPHER, rows=rows)
    boundary = test.get('boundary')
    if boundary is not None:
        expected_boundary = score.aggregate(keys) if set(keys) == set(config.SLOTS) else None
        if (
            expected_boundary is None
            or type(boundary) is not dict
            or type(boundary.get('stage_p1_any_gate_passed')) is not bool
            or _canonical(boundary) != _canonical(expected_boundary)
        ):
            raise ValueError('wrong saved boundary')
    _arms(summary, test, settings.recipe, source_sha)
    return test, keys


def _arms(
    summary: dict[str, object], test: dict[str, object], recipe: dict[str, object], source_sha: str
) -> None:
    arms = record(summary.get('arms', {}))
    if not set(arms) <= set(config.SLOTS):
        raise ValueError('unknown partial arm')
    bindings, keys = record(test['bindings']), record(test['keys'])
    if arms and not set(keys) <= set(arms):
        raise ValueError('missing committed arm')
    batch = integer(recipe['batch_size'], 1)
    steps = (integer(recipe['train_rows'], 1) + batch - 1) // batch
    for slot, value in arms.items():
        arm = record(value)
        cipher, target_round, key = config.CELLS[slot]
        # The retained runner writes ``rounds`` (the CELLS target round).
        for name, expected in dict(
            slot=slot, cipher=cipher, rounds=target_round, key=key,
            init_seed=config.INIT_SEED
        ).items():
            if type(arm.get(name)) is not type(expected) or arm[name] != expected:
                raise ValueError('wrong partial arm identity')
        if any(
            type(arm.get(k)) is not bool
            for k in ('fit_attempted', 'fit_completed', 'best_reloaded', 'test_activated')
        ):
            raise ValueError('wrong partial stage flags')
        completed = integer(arm.get('epochs_completed'))
        curve = arm.get('train', [])
        if (
            type(curve) is not list
            or len(curve) != completed
            or completed > integer(recipe['epochs'])
        ):
            raise ValueError('wrong partial curve length')
        for epoch, point in enumerate(curve, 1):
            p = record(point, {'epoch', 'step', 'train_bce'})
            if (
                integer(p['epoch']) != epoch
                or integer(p['step']) != epoch * steps
                or number(p['train_bce']) < 0
            ):
                raise ValueError('wrong partial curve point')
        if slot in keys and (
            completed != integer(recipe['epochs'])
            or any(
                arm[k] is not True
                for k in ('fit_attempted', 'fit_completed', 'best_reloaded', 'test_activated')
            )
        ):
            raise ValueError('committed TEST requires a complete strictly restored fit')
        if 'descriptor' in arm or arm['fit_attempted']:
            desc = identity.descriptor(
                slot, key_sha256=identity.key_digest(test, slot), source_sha256=source_sha
            )
            actual = record(arm.get('descriptor'))
            if (
                _canonical(actual) != _canonical(desc)
                or arm.get('checkpoint_identity') != identity.literal(actual)
                or arm.get('encoding_sha') != desc['encoding_sha256']
                or integer(arm.get('parameters')) != config.PARAMETERS
            ):
                raise ValueError('wrong partial model binding')
        if slot in bindings and any(
            _canonical(arm.get(k)) != _canonical(v) for k, v in record(bindings[slot]).items()
        ):
            raise ValueError('partial arm disagrees with committed binding')
        if arm['test_activated'] is not (slot in keys):
            raise ValueError('wrong partial TEST stage')


def _validate_complete(saved: dict[str, object], settings: _Settings) -> None:
    if saved.get('status') != 'SUCCEEDED' or _canonical(saved.get('recipe')) != _canonical(
        settings.recipe
    ):
        raise ValueError('not the exact stage P1 recipe')
    test, keys = _cells(saved, settings)
    if set(keys) != set(config.SLOTS) or test.get('boundary') is None:
        raise ValueError('incomplete two-slot TEST matrix')
    summary = record(saved['summary'])
    if (
        summary.get('phase') != 'COMPLETE'
        or summary.get('active_slot', 'absent') is not None
        or summary.get('public_kat') != 'PASSED'
        or summary.get('test_admitted') is not True
        or any(integer(summary.get(k)) != 0 for k in ('retry_count', 'dev_selections'))
    ):
        raise ValueError('incomplete execution evidence')
    recipe = settings.recipe
    policy = record(
        saved.get('policy'),
        {
            'schema',
            'wall_seconds',
            'cpu_seconds',
            'deadline_utc',
            'rss_stop_bytes',
            'output_bytes',
            *config.CAPS,
        },
    )
    Policy(**cast(dict[str, Any], policy))
    device = record(summary.get('device'))
    for field, expected in dict(
        uuid=config.GPU_UUID, physical_gpu_index=config.GPU_PHYSICAL_INDEX,
        logical_device=config.GPU_DEVICE, name=config.GPU_NAME
    ).items():
        if type(device.get(field)) is not type(expected) or device[field] != expected:
            raise ValueError('wrong admitted device identity')
    if integer(device.get('free_bytes')) < config.GPU_FREE_BYTES:
        raise ValueError('insufficient admitted free device memory')
    for field, recipe_field in (
        ('wall_seconds', 'wall_seconds'),
        ('cpu_seconds', 'cpu_seconds'),
        ('rss_stop_bytes', 'rss_bytes'),
        ('output_bytes', 'output_bytes'),
    ):
        equal(policy[field], number(recipe[recipe_field]))
    counts, caps = record(saved['counts']), record(recipe['count_caps'])
    for field, limit in (
        ('wall_elapsed_seconds', 'wall_seconds'),
        ('cpu_elapsed_seconds', 'cpu_seconds'),
    ):
        actual = number(counts.get(field))
        if not 0 <= actual <= number(policy[limit]):
            raise ValueError('invalid actual resource count')
    if integer(counts.get('rss_bytes')) > integer(policy['rss_stop_bytes']):
        raise ValueError('invalid actual RSS count')
    for unit, amount in caps.items():
        n = integer(amount)
        if integer(policy[unit]) != n or any(
            integer(counts.get(f'{stage}_{unit}')) != n for stage in ('attempted', 'completed')
        ):
            raise ValueError('incomplete exact counts')
    arms = record(summary.get('arms'), set(config.SLOTS))
    bindings = record(test['bindings'], set(config.SLOTS))
    steps_per_epoch = (
        integer(recipe['train_rows']) + integer(recipe['batch_size']) - 1
    ) // integer(recipe['batch_size'])
    for slot, value in arms.items():
        arm = record(value)
        cipher, target_round, key = config.CELLS[slot]
        for name, expected in dict(
            slot=slot,
            cipher=cipher,
            rounds=target_round,
            key=key,
            init_seed=config.INIT_SEED,
            parameters=config.PARAMETERS,
            encoding_sha=record(record(bindings[slot])['descriptor'])['encoding_sha256'],
            epochs_completed=recipe['epochs'],
            **record(bindings[slot]),
        ).items():
            if type(arm.get(name)) is not type(expected) or _canonical(arm[name]) != _canonical(
                expected
            ):
                raise ValueError('wrong fit/checkpoint binding')
        if any(
            arm.get(name) is not True
            for name in ('fit_attempted', 'fit_completed', 'best_reloaded', 'test_activated')
        ):
            raise ValueError('missing strict restore evidence')
        curve = arm.get('train')
        if type(curve) is not list or len(curve) != recipe['epochs']:
            raise ValueError('missing online TRAIN points')
        for epoch, value in enumerate(curve, 1):
            point = record(value, {'epoch', 'step', 'train_bce'})
            if (
                integer(point['epoch']) != epoch
                or integer(point['step']) != epoch * steps_per_epoch
                or number(point['train_bce']) < 0
            ):
                raise ValueError('wrong online TRAIN curve')
        if record(arm['selected'])['train_bce'] != record(curve[-1])['train_bce']:
            raise ValueError('wrong final TRAIN point')
        panel_pins = record(recipe['panel'])
        for split in ('train', 'test'):
            panel_record = record(arm.get(f'{split}_panel'), {'rows', 'plaintext_sha256'})
            if (integer(panel_record['rows']) != integer(recipe[f'{split}_rows'])
                    or panel_record['plaintext_sha256'] != panel_pins[f'{split}_plaintext_sha256']):
                raise ValueError('wrong per-slot panel record')
    forwards = dict.fromkeys(
        ('attempted', 'completed'), len(config.SLOTS) * integer(recipe['test_rows'])
    )
    expected_work = config.work_summary(counts, arms, test_forwards=forwards)
    if test.get('work') != expected_work or summary.get('work') != expected_work:
        raise ValueError('wrong work attribution')
    public = record(summary.get('panel'))
    if any(test.get(k) != v for k, v in public.items()) or not public:
        raise ValueError('wrong panel audit')
    panel = record(recipe['panel'])
    for split in ('train', 'test'):
        if summary.get(f'{split}_plaintext_sha256') != panel[f'{split}_plaintext_sha256']:
            raise ValueError('wrong ordered plaintext identity')


def validate_complete(saved: dict[str, object]) -> None:
    _validate_complete(saved, _Settings(config.recipe()))


def _pct(value: object) -> str:
    return f'{number(value):.5%}'


def _report_files(saved: dict[str, object], settings: _Settings) -> dict[str, bytes]:
    if saved.get('status') not in ('SUCCEEDED', 'FAILED', 'STOPPED'):
        raise ValueError('invalid saved status')
    test, keys = _cells(saved, settings)
    if saved['status'] == 'SUCCEEDED':
        _validate_complete(saved, settings)
    run_id = saved.get('run_id')
    if run_id != config.RUN_ID or saved.get('run_ref') != f'data/{run_id}/run.json':
        raise ValueError('wrong saved run provenance')
    identity.digest(saved.get('run_sha256'))
    provenance = dict(
        schema=1, run_id=run_id, run_ref=saved['run_ref'], run_sha256=saved['run_sha256']
    )
    summary = record(saved['summary'])
    arms = record(summary.get('arms', {}))
    artifacts = record(saved.get('artifacts', {}))
    boundary = test.get('boundary')
    n = len(config.SLOTS)
    lines = [
        '# PRESENT-80 R10→R7 逆预测阶段 P1',
        '',
        f'状态：{saved["status"]}；已保存 {len(keys)}/{n} 槽。',
        '仅公开缩减轮数、本机合成两钥；不外推现实或跨 key 安全。',
        '',
        '## 方法与时序',
        '```text',
        'S_target = prefix(target)(P,k), C_10 = prefix(10)(P,k)  ← 同钥同明文，逐行一块实付',
        '公开结构 + MSB0 C_10 逆 P 层 gather → 16 个 4-bit token',
        '→ 3 个 2 层 w300 LSTM（首块输入 4，其余输入 300）+ 两处固定逆 P 路由',
        '→ head(hidden[-1] + final_inputs[:, -1, :])（Linear 300→64）→ 64 logits',
        '标签侧独占原钥 → TRAIN → online TRAIN 轨迹 → 固定末 epoch model-only',
        '→ durable SHA → CPU strict restore → activate → 再核文件 SHA → 一次性 TEST',
        f'→ 逐位/整块/BCE/{config.CI_FAMILY_SIZE} 项族行单位 CI → 保存 → RUNNING 时完整校验 '
        '→ 唯一 finalize',
        '```',
        '编码：' + config.ENCODING,
        'online TRAIN 是训练批次在线损失，不是固定模型的严格 TRAIN 评价；未增加 TRAIN 前向。',
        'TEST 逐位区间用于 near-random/predictable；64 位置计数仅描述性，不挑最好位。',
        f'阶段 P1 门禁：剥离深度 k∈{{{config.SOURCE_ROUND - config.TARGET_ROUNDS[0]}}} '
        f'中至少一个深度双钥 TEST 整块 point accuracy 均 ≥'
        f'{config.USABLE_BLOCK_ACCURACY:.0%}。',
        '',
        '## 保存 TEST',
        '| 槽 | 系列 | 位命中 | 整块命中 | BCE | 行单位 CI |',
        '|---|---|---|---|---|---|',
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="190" '
        'viewBox="0 0 1000 190"><title>保存 TEST 位准确率</title>'
    ]
    y = 22
    for slot, value in keys.items():
        v = record(value)
        for series in score.SERIES:
            m = record(v[series])
            lines.append(
                f'| {slot} | {series} | {m["correct_bits"]}/{m["total_bits"]} | '
                f'{m["correct_blocks"]}/{m["rows"]} | {number(m["bce"]):.9g} | '
                f'[{_pct(m["ci_lo"])}, {_pct(m["ci_hi"])}] |'
            )
        m = record(v['model'])
        svg.append(
            f'<text x="0" y="{y}">{escape(slot)}</text><rect x="290" y="{y - 12}" '
            f'width="{600 * number(m["accuracy"]):.3f}" height="10" fill="#246"/>'
        )
        y += 25
    svg.append('</svg>')
    lines += ['', '## high(位 0..31)/low(位 32..63) 分组准确率（MSB0；描述性）',
              '| 槽 | 组 | 模型 | 常数 |', '|---|---|---|---|']
    for slot, value in keys.items():
        groups = record(record(value)['groups'])
        for name in ('high', 'low'):
            g = record(groups[name])
            lines.append(
                f'| {slot} | {name} [{g["start"]}, {g["stop"]}) | '
                f'{_pct(record(g["model"])["accuracy"])} | '
                f'{_pct(record(g["constant"])["accuracy"])} |'
            )
    lines += ['', '## 64 位置正确计数（MSB0；描述性）']
    for slot, value in keys.items():
        per_bit = record(record(value)['per_bit'])
        lines.append(f'- {slot}: rows={per_bit["rows"]}; {per_bit["model_correct"]}')
    lines += ['', '## online TRAIN 曲线（保存点，非严格 TRAIN eval）']
    curves = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="220">'
        '<title>online TRAIN BCE</title>'
    ]
    for slot, value in arms.items():
        arm = record(value)
        curve = arm.get('train', [])
        if type(curve) is list and curve:
            points = [record(p) for p in curve]
            lines.append(
                f'- {slot}: '
                + ', '.join(f'{p["epoch"]}:{number(p["train_bce"]):.7g}' for p in points)
            )
            coords = ' '.join(
                f'{10 + 9 * integer(p["epoch"])},{200 - min(180.0, number(p["train_bce"]) * 100)}'
                for p in points
            )
            curves.append(f'<polyline fill="none" stroke="#246" points="{coords}"/>')
    curves.append('</svg>')
    lines += ['', '## 判定', '| 槽 | 判定 | ci_lo | ci_hi | BCE gain | 整块准确率 |',
              '|---|---|---|---|---|---|']
    for slot in config.SLOTS:
        if slot not in keys:
            lines.append(f'| {slot} | UNKNOWN | — | — | — | — |')
            continue
        v = record(keys[slot])
        m = record(v['model'])
        d = score.decide([v])
        lines.append(
            f'| {slot} | {d} | {_pct(m["ci_lo"])} | {_pct(m["ci_hi"])} | '
            f'{number(v["bce_gain"]):.9g} | {_pct(m["block_accuracy"])} |'
        )
    lines += ['', '## 阶段 P1 门禁']
    if boundary is not None:
        b = record(boundary)
        if saved['status'] == 'SUCCEEDED':
            gate_text = '通过' if b['stage_p1_any_gate_passed'] is True else '未通过'
        else:
            gate_text = (
                f'未通过（运行状态为 {saved["status"]}，'
                '仅 SUCCEEDED 且通过完整校验方可作为阶段 P1 准入）'
            )
        per = record(b['per_depth'])
        lines += [
            '| 深度 k | 目标轮 | k01 整块 | k02 整块 | 最小整块 | 通过 |',
            '|---|---|---|---|---|---|',
        ]
        for depth, _ in score._DEPTHS:
            entry = record(per[str(depth)])
            lines.append(
                f'| {depth} | r{entry["target_round"]} | '
                f'{_pct(entry["k01_block_accuracy"])} | '
                f'{_pct(entry["k02_block_accuracy"])} | '
                f'{_pct(entry["min_block_accuracy"])} | '
                f'{"是" if entry["passed"] is True else "否"} |'
            )
        lines += [
            f'- k_usable：{b["k_usable"]}',
            f'- 门禁（至少一个剥离深度双钥整块 ≥{config.USABLE_BLOCK_ACCURACY:.0%}）：'
            + gate_text,
        ]
    else:
        lines.append('逐深度联合判定未提交（缺任一槽为 UNKNOWN，不补全保存 boundary）。')
        lines.append('单钥判定仅描述性；阶段 P1 门禁要求某一深度双钥同时满足。')
    lines += [
        '',
        '## 原钥与全部权重可续接状态',
        f'已保存 {len(keys)} 份 strict-restore/TEST 证据；未完成/不可恢复槽阻塞阶段 P1。',
        '私档与全部 e100 weights 保留；公开仅 SHA/ID，不含 raw、私档位置或任何 '
        'C_10/S_target 面板哈希。',
        '新档用 load_predictor(raw, device_, slot=slot, key_sha256=key_sha256, '
        'source_sha256=source_sha256, expected_checkpoint_sha256=frozen_sha256)，'
        '先核可信 exact checkout；收件 complete_and_verified 仅证实传输完整与退出码一致，'
        '进入下一阶段前仍须通过 validate_complete() 与冻结权重 SHA-256 校验。',
        '',
        '## 权重',
        '| 槽 | 字节数 | SHA-256 |',
        '|---|---|---|',
    ]
    for slot in config.SLOTS:
        artifact = artifacts.get(f'model/{slot}.pt')
        if type(artifact) is dict and set(artifact) == {'kind', 'bytes', 'sha256'}:
            lines.append(f'| {slot} | {artifact["bytes"]} | `{artifact["sha256"]}` |')
        else:
            lines.append(f'| {slot} | — | — |')
    markdown = '\n'.join(lines) + '\n'
    html = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<title>PRESENT-80 R10→R7 逆预测阶段 P1</title>'
        '<style>body{max-width:1200px;margin:auto;font:16px/1.6 sans-serif}'
        'pre{white-space:pre-wrap;overflow-wrap:anywhere}'
        'svg{max-width:100%;height:auto}</style>'
        + ''.join(svg)
        + ''.join(curves)
        + '<pre>'
        + escape(markdown)
        + '</pre></html>'
    )
    return {
        'report.md': markdown.encode(),
        'index.html': html.encode(),
        'source.json': json.dumps(provenance, sort_keys=True).encode(),
    }


def report_files(saved: dict[str, object]) -> dict[str, bytes]:
    return _report_files(saved, _Settings(config.recipe()))
