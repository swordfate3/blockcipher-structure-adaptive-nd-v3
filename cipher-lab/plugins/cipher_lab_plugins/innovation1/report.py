"""Pure saved-only report: no model, metrics, numpy, data generation or file I/O."""
from __future__ import annotations

import html
import json
import math
import re
from decimal import Decimal
from typing import Any

# Saved report identities are local so the shared innovation1 closure is self-contained.
PUBLIC_RELATIONS_METHOD = 'public-relations-resnet-src-v1'
TYPED_RELATIONS_METHOD = 'public-relations-resnet-src-v2'
TYPED_TASKS = (('SPECK', 7), ('PRESENT', 7), ('SKINNY', 8))


def render_arx(saved: dict[str, Any]) -> dict[str, bytes]:
    """Render saved public JSON only; no binary reads or science/metric imports."""
    summary = saved.get('summary', {})
    summary = summary.get('progress', summary) if 'fits' not in summary else summary
    tests, fits = summary.get('test') or {}, summary.get('fits') or []
    rows, bars, points, graphs = [], [], [], []
    recipe = saved.get('recipe')
    src_method = isinstance(recipe, dict) and recipe.get('method') == 'arx-pairs-src-v1'
    tasks = tuple(task['cipher'] for task in recipe['tasks']) if (
        src_method and isinstance(recipe, dict) and isinstance(recipe.get('tasks'), list)
    ) else ('SPECK', 'LEA', 'CHAM')
    subset = src_method and tasks != ('SPECK', 'LEA', 'CHAM')
    complete = (not subset and saved.get('status') == 'SUCCEEDED'
                and set(tests) == {'SPECK', 'LEA', 'CHAM'})
    promote = None
    if complete:
        promote = (all(v['wired']['accuracy'] >= .55 and
                       v['wired']['bce'] < v['generic']['bce'] for v in tests.values())
                   and sum(v['accuracy_gain'] >= .005 for v in tests.values()) >= 2)
    for i, task in enumerate(tasks):
        pair = tests.get(task)
        if pair is None:
            rows.append(f'|{task}|UNKNOWN|UNKNOWN|UNKNOWN|UNKNOWN|')
            continue
        g, w = pair['generic'], pair['wired']
        rows.append(f"|{task}|{g['accuracy']:.6f}|{w['accuracy']:.6f}|"
                    f"{g['bce']:.6f}|{w['bce']:.6f}|")
        for arm, score in enumerate((g, w)):
            bars.append(f'<text x="0" y="{30+i*50+arm*20}">{task} '
                f'{("generic", "wired")[arm]}</text><rect x="140" '
                f'y="{18+i*50+arm*20}" width="{300*score["accuracy"]:.3f}" height="12" '
                f'fill="{("#2463eb", "#d97706")[arm]}"/>')
    for i, fit in enumerate(fits):
        for curve in fit.get('curves', []):
            values = []
            if curve.get('dev') is not None:
                values.append(('DEV BCE', curve['dev']['bce']))
            online = curve.get('train', {})
            if online.get('completed', 0) and online.get('unknown_losses') == 0:
                values.append(('TRAIN 在线 BCE', online['loss_sum']/online['completed']))
            for label, value in values:
                epoch = curve['epoch']
                points.append(f'<circle cx="{30+epoch*35}" cy="{30+i*40+min(value, 2.)*15}" '
                    f'r="3"><title>{html.escape(fit["id"])} epoch={epoch} '
                    f'{label}={value}</title></circle>')
    # Draw actual saved seven-slot indices, not an invented cipher diagram.
    for name, graph in (summary.get('wiring') or {}).items():
        indices = graph.get('indices', [])
        valid = graph.get('valid', [])
        target = next((j*32+b for j, word in enumerate(valid)
                       for b, yes in enumerate(word) if yes), None)
        if target is None or not indices:
            continue
        edges = []
        for slot, source in enumerate(indices[0][target]):
            if source != 128:
                token = html.escape(str(source))
                edges.append(f'<text x="0" y="{25+slot*20}">slot{slot}: token {token}</text>'
                    f'<line x1="150" y1="{20+slot*20}" x2="280" y2="80" stroke="black"/>')
        graphs.append('<h3>'+html.escape(name)+'</h3><svg viewBox="0 0 450 180" '
            'role="img" aria-label="真实保存第0层首有效token七槽">'+''.join(edges)+
            f'<text x="285" y="80">target {target}</text></svg><p>graph SHA256: '+
            html.escape(str(graph.get('sha256')))+
            '；图示为第0层首有效token，完整图身份见保存JSON。</p>')
    # Disclose the historical adaptation only when this saved record identifies it.
    # Never consult today's FORMAL_RECIPE to infer what an archived run executed.
    formal_adaptation = (isinstance(recipe, dict)
        and saved.get('run_id') == recipe.get('run_id')
        == 'innovation1-arx-public-adapter-20261204-01'
        and recipe.get('method') == 'innovation1-arx-public-adapter-v1'
        and recipe.get('namespace') == 'innovation1-arx-public-adapter-v1-20261204'
        and recipe.get('tasks') == [
            dict(cipher='SPECK', variant='SPECK64/128', rounds=7,
                 difference=[0x80, 0x80000000]),
            dict(cipher='LEA', variant='LEA128/128', rounds=10,
                 difference=[0x80000000, 0x80000000, 0x80000000, 0x80000004]),
            dict(cipher='CHAM', variant='CHAM64/128-80', rounds=25,
                 difference=[0x8000, 0x4000, 0, 0]),
        ])
    adaptation = (' Saved formal task: original CHAM64/128-80 r25, i=0..24, '
        'Delta=(0x8000,0x4000,0,0), local X0..X3 left-to-right, '
        'each word big-endian/MSB0; literature-inspired local adaptation.'
        if formal_adaptation else '')
    limitations = ('whole-wiring 比较；等参数≠等compute/effective capacity；单seed≠稳定。'
        '配对SE条件于两份已训练模型，不是seed variance；无bootstrap。'
        '缩减轮synthetic不等于real break；不证明跨key/新密码泛化。'
        '历史ResNet 71.13%仅unmatched reference，不是公平baseline。'
        '时间门禁为协作停止，不是OS硬截止；GPU/RSS/现场能力未经本次验证。'
        'FAILED/STOPPED/UNKNOWN不是科学阴性；null未知不补0；无automatic fit。'
        '当前仅native owner支持ARX，generic evaluate不支持。')
    if formal_adaptation:
        limitations += (' NOT exact thesis reproduction or matching published accuracy; '
            'full-text key sampling/start-round/word-mapping conventions remain unresolved.')
    if src_method:
        fit_count = ('two' if len(tasks) == 1 else str(2 * len(tasks))) if subset else 'six'
        adaptation = (' src single-pair sampling / compact uint8 split encoding; independent '
            f'{fit_count} fits with registered best reload on original instances '
            'before late TEST. ')
        if 'CHAM' in tasks:
            adaptation += ('CHAM64/128-80 r25 Delta=(0x8000,0x4000,0,0) is a literature-inspired '
                'local adaptation, NOT exact thesis reproduction; published conventions remain '
                'unresolved.')
        limitations = limitations.replace('当前仅native owner支持ARX，generic evaluate不支持。',
            'New src-assembled plugin; generic evaluate is unsupported. '
            'Hard crash: unflushed in-memory progress is UNKNOWN, never zero. '
            'No per-batch source scans or durable snapshots; no measured speed claim. '
            'Static future capability is not running authorization.')
    decision = ('UNKNOWN' if promote is None else 'worth independent followup' if promote
                else 'not promoted under this finite recipe')
    evidence = json.dumps(dict(status=saved.get('status'), recipe=recipe, summary=summary,
        counts=saved.get('counts'), source=saved.get('source'), artifacts=saved.get('artifacts'),
        report_evidence=saved.get('report_evidence')),
        ensure_ascii=False, indent=2, allow_nan=False)
    markdown = ('# ARX公开接线对照\n\nRun: '+str(saved.get('run_id'))+
        '\n\n## 方法\n\n同task TRAIN/DEV panel与行序 → generic/wired各独立初始化/Adam → '
        '完整DEV严格<最早tie → 保存注册best → 原实例strict reload/freeze → '
        '六项持久RUNNING/source/owner复核 → 晚TEST各一次预测 → saved-only报告。'+adaptation+
        '\n\n|task|generic ACC|wired ACC|generic BCE|wired BCE|\n|---|---:|---:|---:|---:|\n'+
        '\n'.join(rows)+'\n\n晋级：'+decision+
        '（三wired ACC≥.55、全部BCE更好、至少两task ACCgain≥.005；不自动确认）。'
        '\n\n## 成本与限制\n\n'+limitations+'\n\n## 保存证据\n\n```json\n'+evidence+'\n```\n')
    if src_method:
        markdown = markdown.replace('六项持久RUNNING/source/owner复核',
                                    '六项完成/source/固定buffer边界复核')
    if subset:
        markdown = markdown.replace('六项完成', f'{2 * len(tasks)}项完成').replace(
            '晋级：'+decision+
            '（三wired ACC≥.55、全部BCE更好、至少两task ACCgain≥.005；不自动确认）。',
            'task ACC/BCE comparison only; original three-task promotion rule is not applicable.')
    charts = (('<svg viewBox="0 0 500 200" aria-label="保存TEST ACC">'+''.join(bars)+'</svg>')
              if bars else '<p>TEST 未保存：UNKNOWN</p>')
    charts += (('<svg viewBox="0 0 500 320" aria-label="保存TRAIN在线与完整DEV曲线点">'+
                ''.join(points)+'</svg>') if points else '<p>无保存曲线，不画假点。</p>')
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>ARX保存报告</title>'
        '<h1>ARX保存报告</h1><p>TRAIN/DEV → 6best → strict reload/freeze → '
        '持久门控 → late TEST → saved report</p>'+''.join(graphs)+charts+
        '<pre>'+html.escape(markdown)+'</pre></html>')
    if src_method:
        page = page.replace('持久门控 → late TEST', '边界复核 → late TEST')
    if subset:
        page = page.replace('6best', f'{2 * len(tasks)}best')
    source = dict(schema=1, run_id=saved['run_id'], run_ref=saved['run_ref'],
                  run_sha256=saved['run_sha256'])
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}


def render_card_m_pairs(saved: dict[str, Any]) -> dict[str, bytes]:
    """Card-M saved JSON only; diagrams describe hints, never scientific completion."""
    summary = saved.get('summary') or {}
    summary = summary.get('progress', summary) if 'fits' not in summary else summary
    recipe = saved.get('recipe') or {}
    tasks = recipe.get('tasks') or []
    tests = summary.get('test') or {}
    rows, bars, points, diagrams = [], [], [], []
    for i, task in enumerate(tasks):
        cipher = str(task['cipher'])
        score = tests.get(cipher)
        label = html.escape(cipher)
        if score is None:
            rows.append(f'|{cipher}|UNKNOWN|UNKNOWN|')
        else:
            rows.append(f'|{cipher}|{score["accuracy"]:.6f}|{score["bce"]:.6f}|')
            bars.append(f'<text x="0" y="{30+i*25}">{label} card</text>'
                f'<rect x="140" y="{18+i*25}" width="{300*score["accuracy"]:.3f}" '
                'height="12" fill="#2463eb"/>')
    for i, fit in enumerate(summary.get('fits') or []):
        for curve in fit.get('curves') or []:
            values = []
            if curve.get('dev') is not None:
                values.append(('DEV BCE', curve['dev']['bce']))
            online = curve.get('train') or {}
            if online.get('completed', 0) and online.get('unknown_losses') == 0:
                values.append(('TRAIN online BCE', online['loss_sum']/online['completed']))
            for label, value in values:
                points.append(f'<circle cx="{30+curve["epoch"]*35}" '
                    f'cy="{30+i*40+min(value, 2.)*15}" r="3"><title>'
                    f'{html.escape(str(fit["id"]))} epoch={curve["epoch"]} '
                    f'{label}={value}</title></circle>')
    for slot, identity in (summary.get('models') or {}).items():
        examples, edges = [], []
        for name, table in identity.get('tables') or []:
            if table:
                examples.append(f'{name} target0: {table[0]}')
                for j, source in enumerate(table[0]):
                    y = 20+j*18
                    edges.append(f'<text x="0" y="{y}">{html.escape(str(name))} '
                        f'slot{j}: {source}</text><line x1="190" y1="{y}" x2="280" '
                        'y2="85" stroke="gray"/>')
                break  # One illustrative saved entry; all tables remain in the JSON evidence.
        diagrams.append('<h3>'+html.escape(str(slot))+'</h3><p>Saved table entry (9-slot): '+
            html.escape('; '.join(examples) or 'UNKNOWN')+'</p><p>identity SHA256: '+
            html.escape(str(identity.get('sha256', 'UNKNOWN')))+
            '; actual parameter count: '+
            html.escape(str(identity.get('parameter_count', 'UNKNOWN')))+
            '</p><p>public13: '+html.escape(str(identity.get('public13', 'UNKNOWN')))+
            '</p><svg viewBox="0 0 450 190" aria-label="saved 9-slot illustrative entry">'+
            ''.join(edges)+'<text x="285" y="85">target0 input hint</text></svg>')
    method = ('card-m-pairs-src-v1 / structure-card-M-v1: one independent model per cipher; '
        'compact single pair [N,1,2,L] + public13 → local/word/nibble 9-slot entries → '
        'learned stable top2 router → M residual convolutional trunk → '
        'affine base + nonlinear residual readout → one logit. '
        'TRAIN/DEV → registered best → original strict reload/freeze for ALL fits → late TEST. '
        'This method description is NOT completion evidence; missing results are UNKNOWN.')
    limits = ('single initialization; independent key per pair, same key on both sides; '
        'no secret key or real intermediate state enters the model. '
        'reduced-round synthetic classification and local adaptation, not an exact paper '
        'reproduction, full-round break, cross-key guarantee or stability result. '
        'No automatic retry or promotion rule. Static future capability is not authorization. '
        'GPU/RSS/performance and scientific numerics were not verified by fake engineering. '
        'FAILED/STOPPED/UNKNOWN is not scientific negative evidence; '
        'hard crash unflushed progress is UNKNOWN, never zero.')
    evidence = json.dumps(dict(status=saved.get('status'), recipe=recipe, summary=summary,
        counts=saved.get('counts'), source=saved.get('source'), artifacts=saved.get('artifacts')),
        ensure_ascii=False, indent=2, allow_nan=False)
    markdown = ('# Card-M single-pair saved report\n\nRun: '+str(saved.get('run_id'))+
        '\nStatus: '+str(saved.get('status', 'UNKNOWN'))+'\n\n## Method\n\n'+method+
        '\n\n|task|card TEST ACC|card TEST BCE|\n|---|---:|---:|\n'+'\n'.join(rows)+
        '\n\nModel identity / tables / public13: '+
        ('saved below' if summary.get('models') else 'UNKNOWN')+
        '\n\n## Limits\n\n'+limits+'\n\n## Saved evidence\n\n```json\n'+evidence+'\n```\n')
    flow = ('<svg viewBox="0 0 1000 100" role="img" aria-label="illustrative model layer">'
        '<text x="0" y="25">illustrative layer, not real state: '
        'C0/C1/XOR → 3 × 9-slot hints + public13 → top2 → M → logit</text>'
        '<text x="0" y="55">Tables are input hints, not round simulation or complete '
        'modular-add/MDS dependencies.</text></svg>')
    charts = ('<svg viewBox="0 0 500 200" aria-label="saved TEST ACC">'+''.join(bars)+
              '</svg>' if bars else '<p>TEST: UNKNOWN</p>')
    charts += ('<svg viewBox="0 0 500 320" aria-label="saved DEV and TRAIN online BCE">'+
               ''.join(points)+'</svg>' if points else '<p>DEV / TRAIN online BCE: UNKNOWN</p>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Card-M saved report'
            '</title><h1>Card-M saved report</h1>'+flow+''.join(diagrams)+charts+
            '<pre>'+html.escape(markdown)+'</pre></html>')
    source = dict(schema=1, run_id=saved['run_id'], run_ref=saved['run_ref'],
                  run_sha256=saved['run_sha256'])
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}


def render_lea_resnet_pairs(saved: dict[str, Any]) -> dict[str, bytes]:
    """Matched LEA / CHAM panels; pure saved JSON, never evaluate historical models."""
    cham = (saved.get('recipe') or {}).get('method') == 'cham-resnet-pairs-src-v1'
    cipher = 'CHAM' if cham else 'LEA'
    summary = saved.get('summary') or {}
    reuse = summary.get('reuse') or {}
    baseline = reuse.get('baseline') or {}
    models = summary.get('models') or {}
    identity = models.get(cipher+'-resnet-best') or {}
    rows, bars, points = [], [], []
    baselines = reuse.get('baselines') or {}
    scores = ([(mode+' ArxNet source', (baselines.get(mode) or {}).get('test'))
               for mode in ('generic', 'wired')] if cham else
              [('Card-M source', baseline.get('test'))])
    scores += [('ResNet', (summary.get('test') or {}).get(cipher))]
    for i, (label, score) in enumerate(scores):
        if score is None:
            rows.append(f'|{label}|UNKNOWN|UNKNOWN|')
        else:
            rows.append(f'|{label}|{100*score["accuracy"]:.10f}%|{score["bce"]:.12f}|')
            bars.append(f'<text x="0" y="{30+i*30}">{label}</text>'
                f'<rect x="150" y="{18+i*30}" width="{300*score["accuracy"]:.3f}" '
                'height="12" fill="#2463eb"/>')
    fits = ([(mode, (baselines.get(mode) or {}).get('fit') or {})
             for mode in ('generic', 'wired')] if cham else
            [('source', baseline.get('fit') or {})])
    fits += [('ResNet', f) for f in summary.get('fits') or []]
    for i, (arm, fit) in enumerate(fits):
        for curve in fit.get('curves') or []:
            values = []
            if curve.get('dev') is not None:
                values.append(('DEV BCE', curve['dev']['bce']))
            online = curve.get('train') or {}
            if online.get('completed', 0) and online.get('unknown_losses') == 0:
                values.append(('TRAIN online BCE', online['loss_sum']/online['completed']))
            for label, value in values:
                points.append(f'<circle cx="{30+curve["epoch"]*35}" '
                    f'cy="{30+i*50+min(value, 2.)*20}" r="3"><title>'
                    f'{html.escape(arm)} epoch={curve["epoch"]} {label}={value}</title></circle>')
    method = ('lea-resnet-pairs-src-v1: full-width MSB0 C0/C1 [N,1,2,128] → '
        '8×32 word channels → Conv1(8→32)/BN/ReLU → depth3 residual '
        '(Conv3/BN/ReLU ×2) → position-major flatten1024 → Dense64/BN/ReLU → logit. '
        'author-resnet-connected-lea-v1; expected 85153 parameters, filters32; '
        'BN eps=.001 momentum=.01. TRAIN/DEV strict earliest best → '
        'registered original-instance strict reload/freeze → late TEST. '
        'Method description is not execution evidence; actual saved identity: ' +
        json.dumps(identity, ensure_ascii=False, sort_keys=True))
    limits = ('Matched panels exploratory, not blind: source TEST previously observed. '
        'Original Card-M metrics are copied from source JSON only, no old weights/logits '
        'or paired significance recomputation. Missing values are UNKNOWN, never zero. '
        'Single initialization, reduced-round synthetic LEA10, independent key per pair '
        'in source sampling; no full-round break, cross-key guarantee or exact paper reproduction. '
        'No new cipher blocks/private entropy; old source is read-only. '
        'No automatic promotion/retry. GPU/RSS/numerics not validated by fake engineering. '
        'Hard crash unflushed progress UNKNOWN; '
        'FAILED/STOPPED is not scientific negative evidence.')
    if cham:
        recipe = saved.get('recipe') or {}
        epochs = recipe.get('epochs', 'UNKNOWN')
        updates: int | str = 'UNKNOWN'
        forward_rows: int | str = 'UNKNOWN'
        if all(type(recipe.get(k)) is int and recipe[k] > 0
               for k in ('epochs', 'train', 'dev', 'test', 'batch')):
            updates = recipe['epochs'] * (recipe['train'] // recipe['batch'])
            forward_rows = recipe['epochs'] * (recipe['train'] + recipe['dev']) + recipe['test']
        budget = ('non-matched training budget; cosine-period change. ' if type(epochs) is int
                  and epochs != 10 else 'Matched epoch budget. ' if epochs == 10 else
                  'Training budget comparison UNKNOWN. ')
        method = ('cham-resnet-pairs-src-v1: CHAM64/128-80 original 80-round variant, '
            'reduced r25 Δ(32768,16384,0,0). Natural 4×16 MSB0 C0/C1 retains all 64 bits; '
            'remove only encoder padding → raw [N,1,2,64] → repartition 2×32 words '
            '(4×32 pair channels) → original WordResNet(block_words=2). '
            'Conv1(4→32)/BN/ReLU → depth3 residual (Conv3/BN/ReLU ×2) → '
            'position-major flatten1024 → Dense64/BN/ReLU → logit; '
            'author-resnet-connected-cham-v1, expected 85025 parameters; '
            'BN eps=.001 momentum=.01, all 24 buffers mutable. No XOR, backstep, '
            'relations or public card. Original initialization/Adam/cosine/train_step; '
            'strict earliest DEV best → original-instance persisted strict reload/freeze '
            '→ late TEST. Actual saved identity: '+json.dumps(identity, sort_keys=True))
        limits = ('Matched panels exploratory, not blind: TEST previously observed. '
            'Saved generic/wired ArxNet scores and curves copied only from pinned public JSON; '
            'no old weights/logits or paired significance recomputation. Same CHAM panels; '
            f'historical generic/wired ArxNet: 10 epochs; current ResNet: {epochs} epochs. '
            +budget+'Single initialization, but different networks/parameter counts '
            '(ArxNet 306049 versus ResNet 85025) and natural word layout: '
            'not pure wiring ablation. '
            f'TRAIN{recipe.get("train", "UNKNOWN")}/DEV{recipe.get("dev", "UNKNOWN")}/'
            f'TEST{recipe.get("test", "UNKNOWN")}, batch{recipe.get("batch", "UNKNOWN")}/'
            f'eval{recipe.get("eval_batch", "UNKNOWN")}: '
            f'{updates} updates / {forward_rows} forward rows (planned recipe budget, '
            'not completed counts); not 9M, no cross-cipher absolute comparison. '
            'Reduced-round synthetic data, not SOTA or a full-round break, no cross-key guarantee. '
            'No new cipher blocks/private entropy; source read-only. Missing values and '
            'hard-crash unflushed progress UNKNOWN, never zero. No automatic promotion/retry. '
            'Fake engineering does not validate GPU/RSS/numerics; FAILED/STOPPED is not '
            'scientific negative evidence.')
    evidence = json.dumps(dict(status=saved.get('status'), recipe=saved.get('recipe'),
        summary=summary, counts=saved.get('counts'), source=saved.get('source'),
        artifacts=saved.get('artifacts')), ensure_ascii=False, indent=2, allow_nan=False)
    markdown = ('# '+('CHAM25' if cham else 'LEA10')+
        ' matched-panel ResNet saved report\n\nRun: '+str(saved.get('run_id'))+
        '\nStatus: '+str(saved.get('status', 'UNKNOWN'))+'\n\n## Method\n\n'+method+
        '\n\nSource run / SHA: '+str(reuse.get('source_run_id', 'UNKNOWN'))+' / '+
        str(reuse.get('source_run_sha256', 'UNKNOWN'))+
        '\n\n|model|saved TEST ACC|saved TEST BCE|\n|---|---:|---:|\n'+'\n'.join(rows)+
        '\n\n## Limits\n\n'+limits+'\n\n## Saved evidence\n\n```json\n'+evidence+'\n```\n')
    flow = ('<svg viewBox="0 0 1200 90" role="img" aria-label="ResNet 8×32 flowchart">'
        '<text x="0" y="25">C0/C1 MSB0 → 8×32 → Conv1/BN/ReLU → '
        '3 residual Conv3 blocks → flatten1024 → Dense64/BN/ReLU → logit</text>'
        '<text x="0" y="55">TRAIN/DEV → best → strict reload/freeze → late TEST; '
        '85153 expected parameters, actual identity in saved evidence</text></svg>')
    if cham:
        flow = flow.replace('8×32', '4×16 → 2×32 (4×32 channels)').replace('85153', '85025')
    charts = ('<svg viewBox="0 0 500 120" aria-label="saved TEST comparison">'+
              ''.join(bars)+'</svg>' if bars else '<p>TEST UNKNOWN</p>')
    curve_width = max(500, 60+35*max((c['epoch'] for _, f in fits
        for c in f.get('curves') or []), default=0)) if cham else 500
    charts += (f'<svg viewBox="0 0 {curve_width} 300" aria-label="saved DEV and TRAIN online BCE">'+
               ''.join(points)+'</svg>' if points else '<p>DEV / TRAIN curves UNKNOWN</p>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>'+cipher+' ResNet saved report</title>'+flow+charts+
            '<pre>'+html.escape(markdown)+'</pre></html>')
    source = dict(schema=1, run_id=saved['run_id'], run_ref=saved['run_ref'],
                  run_sha256=saved['run_sha256'])
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}


def render_spn_resnet_pairs(saved: dict[str, Any]) -> dict[str, bytes]:
    """Pure selected raw ResNet report: historical M scores, never old evaluation."""
    summary = saved.get('summary') or {}
    feistel = (saved.get('recipe') or {}).get('method') == 'feistel-resnet-pairs-src-v1'
    speck = (saved.get('recipe') or {}).get('method') == 'speck-resnet-pairs-src-v1'
    family = 'SPECK' if speck else 'Feistel' if feistel else 'SPN'
    reuse = summary.get('reuse') or {}
    baseline = reuse.get('baseline') or {}
    cipher = ((saved.get('recipe') or {}).get('ciphers') or ['UNKNOWN'])[0]
    identity = (summary.get('models') or {}).get(cipher+'-resnet-best') or {}
    rows, bars, points = [], [], []
    for i, (label, score) in enumerate((('M-best source', baseline.get('test')),
            ('ResNet', (summary.get('test') or {}).get(cipher)))):
        if score is None:
            rows.append(f'|{label}|UNKNOWN|UNKNOWN|')
        else:
            rows.append(f'|{label}|{100*score["accuracy"]:.10f}%|{score["bce"]:.12f}|')
            bars.append(f'<text x="0" y="{30+i*30}">{label}</text>'
                f'<rect x="150" y="{18+i*30}" width="{300*score["accuracy"]:.3f}" '
                'height="12" fill="#2463eb"/>')
    for fit in summary.get('fits') or []:
        for curve in fit.get('curves') or []:
            values = [('DEV BCE', curve['dev']['bce'])] if curve.get('dev') else []
            online = curve.get('train') or {}
            if online.get('completed', 0) and online.get('unknown_losses') == 0:
                values.append(('TRAIN online BCE', online['loss_sum']/online['completed']))
            for label, value in values:
                points.append(f'<circle cx="{30+curve["epoch"]*35}" '
                    f'cy="{30+min(value, 2.)*50}" r="3"><title>'
                    f'epoch={curve["epoch"]} {label}={value}</title></circle>')
    if speck:
        for curve in baseline.get('curves') or []:
            score = (curve.get('dev') or {}).get('SPECK') or {}
            train = (curve.get('train_bce') or {}).get('SPECK')
            for label, value in (('M source DEV BCE', score.get('bce')),
                                 ('M source TRAIN BCE', train)):
                if value is not None:
                    points.append(f'<circle cx="{30+curve["epoch"]*35}" '
                        f'cy="{150+min(value, 2.)*50}" r="3"><title>'
                        f'epoch={curve["epoch"]} {label}={value}</title></circle>')
    description = ('speck-resnet-pairs-src-v1: SPECK64/128 r8 Δ(0x80,0x80000000)' if speck else
        'feistel-resnet-pairs-src-v1: SIMON64/128 r13 or SIMECK64/128 r16 Δ(0,0x40)'
        if feistel else 'spn-resnet-pairs-src-v1: PRESENT64/80 r7 Δ0xD00000 or '
        'SKINNY64/64 r8 Δ0x2000')
    architecture = ('author-resnet-connected-speck-v1' if speck else
                    'author-resnet-connected-feistel-v1' if feistel else
                    'author-resnet-connected-spn-v1')
    preprocessing = ('No XOR, permutation, backstep, teacher, secret features, column gather '
                     'or old weights. ' if speck else
                     'No XOR, permutation or public backstep. ' if feistel else
                     'No XOR, PRESENT P permutation or SKINNY backstep. ')
    method = (description+', exactly one standalone fit. '
        'Raw C0/C1 full-width MSB0 [N,1,2,64] → '
        '4×32 word channels → Conv1(4→32)/BN/ReLU → depth3 residual Conv3/BN/ReLU ×2 → '
        'position-major flatten1024 → Dense64/BN/ReLU → logit. '
        +architecture+', expected 85025 parameters; BN eps=.001 momentum=.01, '
        'all 24 BN buffers mutable. '+preprocessing+
        'Strict earliest DEV best → original-instance persisted strict reload/freeze → late TEST. '
        'Actual saved identity: '+json.dumps(identity, ensure_ascii=False, sort_keys=True))
    limits = ('Matched-input, non-matched-budget exploratory, not blind: TEST previously observed. '
        'Historical M jointly trained four ciphers, completed 18 epochs, selected epoch 10, '
        '30-epoch cosine and macro-joint selection/early stopping; historical SKINNY used '
        'public backstep. New candidates are independently selected 10-epoch fits, '
        'not M retraining. M scores copied only from pinned JSON; original A TEST inputs reused, '
        'not the different M rescored NPZ bytes. Old weights/logits never opened or recomputed; '
        'no paired significance. Missing values and hard-crash unflushed progress UNKNOWN, '
        'never zero. Single initialization, public reduced-round synthetic data, no full-round '
        'break, per-key guarantee or exact paper reproduction. Zero new cipher blocks/private '
        'entropy. No automatic promotion/retry. Fake engineering does not validate '
        'GPU/RSS/numerics; FAILED/STOPPED is not negative science.')
    if speck:
        limits = ('Matched-input, non-matched-budget exploratory, not blind: TEST previously '
            'observed. Historical M is a single SPECK8 fit, 1087509 parameters, 10 epochs, '
            'selected epoch 4 by earliest DEV BCE; not a ResNet. New standalone ResNet uses '
            f'one initialization and {(saved.get("recipe") or {}).get("epochs", "UNKNOWN")} '
            'epochs from scratch, no transfer from round 7. '
            'Source pair shares one key within the pair, independent 128-bit keys across pairs; '
            'balanced classes, negative independent plaintexts genuinely encrypted. '
            'M scores and curves copied only from pinned JSON; original source TEST bytes '
            'retained with opaque logits, old weights/logits never opened or recomputed. '
            'Architecture/execution versions differ, not a matched-budget control. '
            'Literature differences, progressive protocols and budgets are different; not SOTA '
            'or exact paper reproduction. Round 7/8 datasets differ, not a paired round ablation. '
            'Missing values and hard-crash unflushed progress UNKNOWN, never zero. '
            'No paired significance, full-round break, real-system claim or per-key guarantee. '
            'Zero new cipher blocks/private entropy; sample seed is identity only. '
            'No automatic promotion/retry. Fake engineering does not validate NN numerics, '
            'GPU/RSS or native Windows; FAILED/STOPPED is not negative science.')
    evidence = json.dumps(dict(status=saved.get('status'), recipe=saved.get('recipe'),
        summary=summary, counts=saved.get('counts'), source=saved.get('source'),
        artifacts=saved.get('artifacts')), ensure_ascii=False, indent=2, allow_nan=False)
    if feistel:
        limits += (' Literature uses different differences/protocols; this is not SOTA. '
                   'Same original WordResNet(2), not a Feistel expert or new network.')
    markdown = ('# '+family+' matched-input ResNet saved report\n\nRun: '+str(saved.get('run_id'))+
        '\nStatus: '+str(saved.get('status', 'UNKNOWN'))+'\n\n## Method\n\n'+method+
        '\n\nSource run / SHA: '+str(reuse.get('source_run_id', 'UNKNOWN'))+' / '+
        str(reuse.get('source_run_sha256', 'UNKNOWN'))+
        '\n\n|model|saved TEST ACC|saved TEST BCE|\n|---|---:|---:|\n'+'\n'.join(rows)+
        '\n\n## Limits\n\n'+limits+'\n\n## Saved evidence\n\n```json\n'+evidence+'\n```\n')
    flow = ('<svg viewBox="0 0 1200 90" role="img" aria-label="raw ResNet 4×32 flowchart">'
        '<text x="0" y="25">raw C0/C1 MSB0 → 4×32 → Conv1/BN/ReLU → '
        '3 residual Conv3 blocks → flatten1024 → Dense64/BN/ReLU → logit</text>'
        '<text x="0" y="55">TRAIN/DEV → strict best/reload/freeze → late TEST; '
        '85025 expected parameters</text></svg>')
    charts = ('<svg viewBox="0 0 500 120" aria-label="saved TEST baseline comparison">'+
              ''.join(bars)+'</svg>' if bars else '<p>TEST UNKNOWN</p>')
    charts += ('<svg viewBox="0 0 500 300" aria-label="saved DEV and TRAIN online BCE">'+
               ''.join(points)+'</svg>' if points else '<p>DEV / TRAIN curves UNKNOWN</p>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            '<title>'+family+' ResNet saved report</title>'+flow+charts+
            '<pre>'+html.escape(markdown)+'</pre></html>')
    source = dict(schema=1, run_id=saved['run_id'], run_ref=saved['run_ref'],
                  run_sha256=saved['run_sha256'])
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}


def _saved_bce_points(fit: dict[str, Any], epoch_updates: int | None
                      ) -> list[tuple[int, str, float]]:
    points: list[tuple[int, str, float]] = []
    for curve in fit.get('curves') or []:
        if curve.get('dev'):
            points.append((curve['epoch'], 'DEV BCE', curve['dev']['bce']))
        online = curve.get('train') or {}
        if (epoch_updates is not None and online.get('completed') == epoch_updates
                and online.get('unknown_losses') == 0):
            points.append((curve['epoch'], 'TRAIN online BCE',
                           online['loss_sum']/online['completed']))
    return points


def render_speck_curriculum(saved: dict[str, Any]) -> dict[str, bytes]:
    """Finite five-stage renderer, exclusively from saved JSON; never select/recompute."""
    summary = saved.get('summary') or {}
    summary = summary.get('progress', summary) if 'fits' not in summary else summary
    fits = {fit.get('stage'): fit for fit in summary.get('fits') or []}
    recipe = saved.get('recipe') or {}
    train, batch = recipe.get('train'), recipe.get('batch')
    epoch_updates = train // batch if (type(train) is int and type(batch) is int
        and train > 0 and batch > 0 and train % batch == 0) else None
    rows, charts = [], []
    for r in range(4, 9):
        stage = f'r{r}'
        fit = fits.get(stage) or {}
        cells = ['UNKNOWN' if fit.get(key) is None else str(fit[key]) for key in (
            'best_epoch', 'best_bce', 'sha256', 'upstream_selected_sha256', 'persisted_reload')]
        if r == 4 and fit:
            cells[3] = 'None (initialization)'
        rows.append('|'+stage+'|'+'|'.join(cells)+'|')
        points = []
        series: dict[str, list[str]] = {'DEV BCE': [], 'TRAIN online BCE': []}
        saved_points = _saved_bce_points(fit, epoch_updates)
        axis_max = max((value for _, _, value in saved_points), default=0.) or 1.
        for epoch, label, value in saved_points:
            x, y = 40+epoch*35, 150-110*(value/axis_max)
            series[label].append(f'{x},{y}')
            points.append(f'<circle cx="{x}" cy="{y}" r="3"><title>'
                f'{stage} epoch={epoch} {label}={value}</title></circle>')
        lines = ''.join(f'<polyline fill="none" stroke="{color}" points="'
            +' '.join(series[label])+'"/>' for label, color in (
                ('DEV BCE', '#2463eb'), ('TRAIN online BCE', '#d97706')) if series[label])
        # Each stage has its own epoch coordinates; do not connect across stages.
        charts.append(f'<svg viewBox="0 0 500 170" aria-label="{stage} saved curves">'
            f'<text x="0" y="20">{stage}: DEV blue / TRAIN orange</text>'
            f'<text x="0" y="165">BCE range 0..{axis_max} (stage-local)</text>'+lines+
            ''.join(points)+'</svg>')
    score = (summary.get('test') or {}).get('SPECK')
    test = ('UNKNOWN' if score is None else
            f'{100*score["accuracy"]:.10f}% / BCE {score["bce"]:.12f}')
    counts = json.dumps(saved.get('counts') or {}, ensure_ascii=False, sort_keys=True)
    policy = json.dumps(saved.get('policy') or {}, ensure_ascii=False, sort_keys=True)
    method = ('speck-resnet-curriculum-src-v1: 4→5→6→7→8, same original WordResNet(2), '
        '85025 parameters / all 24 BN buffers. Raw C0/C1 MSB0 → 4×32 → Conv1/BN/ReLU → '
        'depth3 residual Conv3 blocks → flatten1024 → Dense64/BN/ReLU → logit. '
        'One initialization; fresh Adam and stage-local cosine restart at every stage. '
        'Each full DEV selects strict minimum BCE (earliest ties); own registered stage best '
        'strict reload into the same Parameter/buffer objects before transition. '
        'Freeze only after r8 best reload; only r8 late TEST. '
        'r4 TRAIN/DEV fresh balanced synthetic pairs: seed [sample_seed,4,split]; '
        'shuffle [shuffle_seed,round,epoch]. r5..8 use fixed saved inputs, missing/mismatch stops. '
        'One independent 128-bit key per pair; '
        'negative independent plaintexts genuinely encrypted. '
        'No teacher, old weights/logits, secret features or low-round TEST.')
    limits = ('Single-seed reduced-round synthetic exploration, not a full-round break or '
        'cross-key/per-key guarantee, not SOTA or exact paper reproduction. '
        'TEST previously observed, not blind; non-matched-budget comparison with saved scratch '
        '49.9614715576% (context only, not reloaded or recomputed here). '
        'Formal recipe: 5×10 epochs, 50 complete DEV selection opportunities, '
        '90000 updates / 500262144 forward rows / 20000000 new real blocks / null 0. '
        'Those are planned bounds, not actual execution evidence. '
        'TRAIN points require all recipe train/batch updates with known losses; '
        'partial prefixes or unknown epoch size are omitted from the full-epoch curve, '
        'with actual counts/loss sums retained in saved evidence. '
        'Missing/partial/unflushed crash progress UNKNOWN, never zero; FAILED/STOPPED/UNKNOWN '
        'is not negative science. No automatic retry or promotion. Fake tests do not '
        'validate NN/cipher numerics, GPU, RSS or native Windows.')
    evidence = json.dumps(dict(status=saved.get('status'), recipe=saved.get('recipe'),
        summary=summary, counts=saved.get('counts'), policy=saved.get('policy'),
        source=saved.get('source'), artifacts=saved.get('artifacts')),
        ensure_ascii=False, indent=2, allow_nan=False)
    markdown = ('# SPECK ResNet curriculum saved report\n\nStatus: '+
        str(saved.get('status', 'UNKNOWN'))+'\n\n## Method\n\n'+method+
        '\n\n|stage|selected epoch|DEV BCE|selected SHA|upstream selected SHA|persisted reload|'
        '\n|---|---:|---:|---|---|---|\n'+'\n'.join(rows)+
        '\n\nFinal r8 TEST: '+test+'\n\n## Actual saved counters\n\n'+counts+
        '\n\nSaved policy: '+policy+'\n\n## Limits\n\n'+limits+
        '\n\n## Saved evidence\n\n```json\n'+evidence+'\n```\n')
    flow = ('<svg viewBox="0 0 1250 85" role="img" aria-label="curriculum flow">'
        '<text x="0" y="25">r4 init → best/reload → r5 → best/reload → r6 → '
        'best/reload → r7 → best/reload → r8 → best/reload/freeze → r8 TEST</text>'
        '<text x="0" y="55">Same 85025 parameters + 24 BN; '
        'fresh Adam/cosine per stage</text></svg>')
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8">'
        '<title>SPECK curriculum saved report</title>'+flow+''.join(charts)+
        '<pre>'+html.escape(markdown)+'</pre></html>')
    source = {key: saved.get(key, 'UNKNOWN') for key in ('run_id', 'run_ref', 'run_sha256')}
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(dict(schema=1, **source), sort_keys=True).encode()}


def _selected_dev(fit: dict[str, Any], groups: object) -> dict[str, Any]:
    for curve in fit.get('curves') or []:
        score = curve.get('dev') or {}
        if curve['epoch'] == fit.get('best_epoch') and score.get('groups') == groups:
            return dict(score)
    return {}


def _typed_dev_screen(scores: list[dict[str, Any]], *, complete: bool) -> str:
    if not complete or any('bce' not in score or 'accuracy' not in score for score in scores):
        return 'B-A = UNKNOWN, B-C = UNKNOWN. Exploratory screen UNKNOWN.'
    raw, relation, miswired = scores
    ba, bc = relation['bce'] - raw['bce'], relation['bce'] - miswired['bce']
    acc_delta = 100 * (relation['accuracy'] - raw['accuracy'])
    acc_loss = Decimal(str(raw['accuracy'])) - Decimal(str(relation['accuracy']))
    bce_gain = Decimal(str(relation['bce'])) - Decimal(str(raw['bce']))
    retained = acc_loss <= Decimal('0.005') and bce_gain <= Decimal('0.005')
    useful = relation['accuracy'] >= .52 and relation['bce'] < math.log(2)
    if not useful:
        screen = 'Useful-signal threshold not met.'
        if retained and raw['accuracy'] < .52:
            screen += ' Preserved a weak baseline.'
    elif raw['accuracy'] < .52:
        screen = 'Useful signal from a weak baseline.'
    else:
        screen = ('Preserved a useful baseline within the exploratory tolerances.' if retained
                  else 'Outside baseline-preservation tolerances.')
    direction = ('BCE directional improvement.' if ba < 0 and bc < 0
                 else 'B does not have lower BCE than both comparators.')
    if ba < 0 and bc < 0 and useful:
        direction += ' Useful exploratory structural gain in this setting.'
    tolerance = 'met' if retained else 'not met'
    return (f'B-A = {ba:.12g}, B-C = {bc:.12g}. B-A ACC = {acc_delta:.12g} pp. '
            f'Baseline-preservation tolerances {tolerance}. {screen} {direction}')


def _public_relations_method(run_id: object, *hints: object) -> str | None:
    known = (PUBLIC_RELATIONS_METHOD, TYPED_RELATIONS_METHOD)
    evidence = {hint for hint in hints if isinstance(hint, str) and hint}
    if isinstance(run_id, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', run_id):
        for method in known:
            prefix = method + '-'
            if run_id.startswith(prefix) and len(run_id) > len(prefix):
                evidence.add(method)
    return next((method for method in known if evidence == {method}), None)


def _typed_report_task(recipe: dict[str, Any]) -> dict[str, Any]:
    tasks = recipe.get('tasks')
    if isinstance(tasks, list) and len(tasks) == 1 and isinstance(tasks[0], dict):
        task = tasks[0]
        cipher, rounds = task.get('cipher'), task.get('rounds')
        if type(rounds) is int and (cipher, rounds) in TYPED_TASKS:
            return dict(task)
    return {}


def render_public_relations(saved: dict[str, Any]) -> dict[str, bytes]:
    """Render one finite A/B/C comparison from its saved record alone."""
    saved_summary = saved.get('summary') or {}
    summary = saved_summary
    if 'fits' not in summary:
        summary = saved_summary.get('progress', saved_summary)
    recipe = saved.get('recipe') or {}
    version = _public_relations_method(saved.get('run_id'), recipe.get('method'),
                                       saved_summary.get('method'), summary.get('method'))
    typed = version == TYPED_RELATIONS_METHOD
    task = _typed_report_task(recipe) if typed else {}
    if version == PUBLIC_RELATIONS_METHOD:
        task = dict(cipher='SPECK', rounds=7)
    cipher, rounds = task.get('cipher'), task.get('rounds')
    title = 'Public relations' if version is None else 'Typed public relations (v2)'
    if task:
        label = 'typed public relations (v2)' if typed else 'public relations'
        title = f'{cipher} r{rounds} {label}'
    train, batch = recipe.get('train'), recipe.get('batch')
    epoch_updates = train // batch if (type(train) is int and type(batch) is int
        and train > 0 and batch > 0 and train % batch == 0) else None
    fits = {fit['id']: fit for fit in summary.get('fits') or []}
    models = summary.get('models') or {}
    test = ((summary.get('test') or {}).get(cipher) or {}) if task else {}
    rows, point_sets = [], {}
    selected: list[dict[str, Any]] = []
    complete = saved.get('status') == 'SUCCEEDED'
    test_bars = []
    for index, (mode, arm) in enumerate((('raw', 'A raw'), ('relation', 'B relation'),
                                        ('miswired', 'C miswired'))):
        slot = f'{cipher}-{mode}-best'
        model, fit = (models.get(slot) or {}, fits.get(slot) or {}) if task else ({}, {})
        relation = (model.get('relation') or {}).get('relations') or {}
        score = (test.get('modes') or {}).get(mode)
        accuracy, bce = ('UNKNOWN', 'UNKNOWN') if score is None else (
            f'{100*score["accuracy"]:.10f}%', str(score['bce']))
        identities: tuple[Any, ...]
        dev_values: tuple[Any, ...]
        if typed:
            selected.append(_selected_dev(fit, recipe.get('dev')))
            curves = fit.get('curves') or []
            complete = (complete and len(curves) == recipe.get('epochs') and all(
                (curve.get('dev') or {}).get('groups') == recipe.get('dev') for curve in curves))
            identities = tuple(relation.get(key, 'None (raw)' if mode == 'raw' else 'UNKNOWN')
                               for key in ('program_sha256', 'records_sha256'))
            dev_score = selected[-1]
            dev_acc = (f'{100*dev_score["accuracy"]:.10f}%' if 'accuracy' in dev_score else
                       'UNKNOWN')
            dev_values = dev_score.get('bce', 'UNKNOWN'), dev_acc
            if score is not None:
                test_bars.append(f'<text x="0" y="{30+index*30}">{arm} {accuracy}</text>'
                                 f'<rect x="240" y="{18+index*30}" '
                                 f'width="{240*score["accuracy"]:.3f}" '
                                 'height="12" fill="#2463eb"/>')
        else:
            identities = (relation.get('sha256', 'None (raw)' if mode == 'raw' else 'UNKNOWN'),)
            dev_values = (fit.get('best_bce', 'UNKNOWN'),)
        rows.append('|'+ '|'.join(map(str, (arm, model.get('parameter_count', 'UNKNOWN'),
            model.get('sha256', 'UNKNOWN'), *identities, fit.get('best_epoch') or 'UNKNOWN',
            *dev_values, accuracy, bce)))+'|')
        point_sets[arm] = _saved_bce_points(fit, epoch_updates)
    axis_max = max((value for points in point_sets.values() for _, _, value in points),
                   default=0.) or 1.
    epoch_max = max((epoch for points in point_sets.values() for epoch, _, _ in points), default=1)
    charts = []
    for arm, points in point_sets.items():
        marks = []
        for label, color in (('DEV BCE', '#2463eb'), ('TRAIN online BCE', '#d97706')):
            series = [(epoch, value, 40 + epoch*400/epoch_max, 150 - 110*(value/axis_max))
                      for epoch, kind, value in points if kind == label]
            if series:
                marks.append(f'<polyline fill="none" stroke="{color}" points="'+
                             ' '.join(f'{x},{y}' for _, _, x, y in series)+'"/>')
            for epoch, value, x, y in series:
                marks.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"><title>'
                             f'{arm} epoch={epoch} {label}={value}</title></circle>')
        charts.append(f'<svg viewBox="0 0 500 175" aria-label="{arm} saved curves">'
            f'<text x="0" y="20">{arm} · DEV blue · TRAIN orange</text>'
            f'<text x="0" y="168">BCE range 0..{axis_max} · epoch 1–{epoch_max}</text>'+
            ''.join(marks)+'</svg>' if marks else f'<p>{arm} curves UNKNOWN</p>')
    method = ('SPECK64/128 r7 Δ(0x80,0x80000000), one pair per decision. A uses raw '
        'WordResNet. B and C add public relation messages after the stem using the correct '
        'or fixed miswired ports. Each arm starts from scratch with the same constructor seed '
        'and uses the same panels and epoch row order. Each complete DEV selects minimum BCE '
        'with earliest ties. All three original models strictly reload their own selected '
        'states, including 24 BN buffers each, and freeze before the shared late TEST. '
        'The formal recipe has 85025/86017/86017 parameters and 30 complete DEV points, '
        'with 54000 updates, 300786432 forward rows, 0 new cipher blocks and zero null words.')
    limits = ('Historical TEST ACC 71.1319% is non-matched background. The matched comparisons '
        'are B-A and B-C. TEST was previously observed. Single-seed reduced-round synthetic '
        'results are exploratory, with no claim of seed stability, significance, full-round '
        'breaks or generality. Relation messages add compute within the same row budget. '
        'Incomplete TRAIN epochs and epochs with unknown losses are omitted from the charts. '
        'The saved counts retain partial progress. Unflushed crash progress is UNKNOWN.')
    raw, relation, miswired = ((fits.get(f'{cipher}-{mode}-best') or {}).get('best_bce')
                              for mode in ('raw', 'relation', 'miswired'))
    dev_comparison = 'B-A = UNKNOWN, B-C = UNKNOWN.'
    if (version == PUBLIC_RELATIONS_METHOD and saved.get('status') == 'SUCCEEDED'
            and isinstance(raw, (int, float))
            and isinstance(relation, (int, float)) and isinstance(miswired, (int, float))):
        b_minus_a, b_minus_c = relation - raw, relation - miswired
        both_negative = b_minus_a < 0 and b_minus_c < 0
        direction = ('Both differences are negative.' if both_negative
                     else 'The differences are not both negative.')
        dev_comparison = f'B-A = {b_minus_a:.12g}, B-C = {b_minus_c:.12g}. {direction}'
    header = ('|arm|parameters|model SHA|relation SHA|selected epoch|DEV BCE|TEST ACC|TEST BCE|'
              '\n|---|---:|---|---|---:|---:|---:|---:|')
    interpretation = ('Only two negative differences support continuing research. Single-seed '
                      'results do not establish statistical significance.')
    if typed:
        task_description = (f'{task.get("variant", "UNKNOWN")} r{rounds} '
                            f'Δ{task.get("difference", "UNKNOWN")}, one pair per decision.' if task
                            else 'Cipher and rounds: UNKNOWN. One pair per decision.')
        method = (f'{task_description} A uses raw WordResNet. '
            'B and C add typed public relation '
            'messages after the stem with four ports, six opcodes and 16 payload entries. '
            'C reverses valid source positions across the 64-bit block. All three arms start '
            'from scratch with the same constructor seed, panels and epoch row order. Each '
            'arm selects its minimum full DEV BCE, with earliest ties. The original models '
            'strictly reload all state including 24 mutable BN buffers each. B and C also '
            'validate six fixed buffers. All arms freeze before the shared late TEST. The '
            'formal recipe has 85025/86401/86401 parameters and 30 complete DEV points, '
            'with 54000 updates, 300786432 forward rows, 0 new cipher blocks and zero null words.')
        limits = ('TEST was previously observed and is descriptive. Single-seed reduced-round '
            'synthetic results are exploratory. Similar B and C scores leave the raw backbone '
            'contribution as an alternative explanation. A lack of gain does not establish '
            'infeasibility. Incomplete TRAIN epochs and epochs with unknown losses are omitted '
            'from the charts. Saved counts retain partial progress. Unflushed crash progress '
            'is UNKNOWN.')
        dev_comparison = _typed_dev_screen(selected, complete=complete)
        interpretation = ('The exploratory preservation screen allows an ACC loss of at most '
            '0.5 percentage points and a BCE increase of at most 0.005 versus A. Useful '
            'signal requires B ACC ≥52% and BCE < ln(2). ACC and BCE come from the same '
            'selected epoch per arm. This screen does not establish statistical non-inferiority.')
        header = ('|arm|parameters|model SHA|program SHA|records SHA|selected epoch|DEV BCE|'
                  'DEV ACC|TEST ACC|TEST BCE|\n|---|---:|---|---|---|---:|---:|---:|---:|---:|')
        charts.append('<svg viewBox="0 0 500 120" aria-label="saved TEST accuracy">'+
                      ''.join(test_bars)+'</svg>' if test_bars else '<p>TEST UNKNOWN</p>')
    if version is None:
        method = 'Method and task identity UNKNOWN.'
        limits = 'The report shows saved evidence. Unflushed crash progress is UNKNOWN.'
        interpretation = 'The DEV comparison requires an identified task and method.'
    paired_data = test.get('paired') or {}
    paired_unknown = version != PUBLIC_RELATIONS_METHOD and not paired_data
    paired = ('TEST paired metrics UNKNOWN' if paired_unknown else
              '```json\n'+json.dumps(paired_data, sort_keys=True, allow_nan=False)+'\n```')
    evidence = json.dumps({key: saved.get(key) for key in (
        'status', 'recipe', 'counts', 'policy', 'source', 'artifacts')} | {'summary': summary},
        ensure_ascii=False, indent=2, allow_nan=False)
    markdown = (f'# {title} saved report\n\nStatus: '+
        str(saved.get('status', 'UNKNOWN'))+'\n\n'+method+
        '\n\n'+header+'\n'+'\n'.join(rows)+
        '\n\n## Primary comparison: selected full DEV BCE\n\n'+dev_comparison+
        '\n\n'+interpretation+'\n\n'
        '## Saved paired TEST metrics\n\nIn B-A and B-C, `wired` is B and `generic` is '
        'A or C. `accuracy_gain` is B minus comparator. `bce_difference` is comparator minus B.\n\n'
        +paired+'\n\n## Limits\n\n'+limits+
        '\n\n## Saved evidence\n\n```json\n'+evidence+'\n```\n')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<title>{html.escape(title)}</title><h1>{html.escape(title)}</h1>'
        '<p>Shared TRAIN / DEV → three minimum-DEV selections → three strict reloads and '
        'freezes → shared TEST → saved comparison</p>'+''.join(charts)+
        '<pre>'+html.escape(markdown)+'</pre></html>')
    source = {key: saved.get(key, 'UNKNOWN') for key in ('run_id', 'run_ref', 'run_sha256')}
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(dict(schema=1, **source), sort_keys=True).encode()}


def render_skinny_backstep_resnet(saved: dict[str, Any]) -> dict[str, bytes]:
    """Pure saved-JSON ablation report; raw comparator is not the historical M."""
    summary = saved.get('summary') or {}
    reuse = summary.get('reuse') or {}
    raw = reuse.get('raw_baseline') or {}
    rows, bars, points = [], [], []
    for i, (label, score) in enumerate((('Raw ResNet source', raw.get('test')),
            ('Backstep ResNet', (summary.get('test') or {}).get('SKINNY')))):
        if score is None:
            rows.append(f'|{label}|UNKNOWN|UNKNOWN|')
        else:
            rows.append(f'|{label}|{100*score["accuracy"]:.10f}%|{score["bce"]:.12f}|')
            bars.append(f'<text x="0" y="{30+i*30}">{label}</text>'
                f'<rect x="180" y="{18+i*30}" width="{300*score["accuracy"]:.3f}" '
                'height="12" fill="#2463eb"/>')
    fits = [('Raw ResNet', dict(curves=raw.get('curves') or []))]
    fits += [('Backstep ResNet', fit) for fit in summary.get('fits') or []]
    for i, (arm, fit) in enumerate(fits):
        for curve in fit.get('curves') or []:
            values = [('DEV BCE', curve['dev']['bce'])] if curve.get('dev') else []
            online = curve.get('train') or {}
            if online.get('completed', 0) and online.get('unknown_losses') == 0:
                values.append(('TRAIN online BCE', online['loss_sum']/online['completed']))
            for label, value in values:
                points.append(f'<circle cx="{30+curve["epoch"]*35}" '
                    f'cy="{30+i*70+min(value, 2.)*30}" r="3"><title>'
                    f'{arm} epoch={curve["epoch"]} {label}={value}</title></circle>')
    method = ('SKINNY64/64 r8 Δ(0,8192), one input-preprocess ablation: '
        'raw C0/C1 MSB0 [N,1,2,64] → public_backstep(bits,8,pair_count=1) exactly once '
        'per batch → original WordResNet(block_words=2), 4×32 → Conv1/BN/ReLU → '
        'depth3 residual Conv3/BN/ReLU ×2 → position-major flatten1024 → '
        'Dense64/BN/ReLU → logit. Expected 85025 parameters; BN eps=.001 momentum=.01; '
        'all 24 BN buffers mutable, fixed names empty. No XOR or column gather/public13. '
        'Core initialized_network/make_optimizer/train_step with bound forward; '
        'strict earliest DEV best → same original instance strict reload/freeze → late TEST. '
        'Stored checkpoints/panels retain raw encoding, not transformed bytes. '
        'Actual saved identity: '+json.dumps(summary.get('models') or {}, sort_keys=True))
    limits = ('Matched raw recipe except method/namespace; raw completed fit is never retrained '
        'or evaluated again. Scores and curves copied only from bound public JSON. '
        'TEST previously observed: exploratory, not blind. A single initialization, '
        'not formal SOTA or exact paper reproduction; reduced-round synthetic data and '
        'independent key per pair do not establish full-round breaks or cross-key guarantees. '
        'M is context only, non-matched-budget: four-cipher joint training, 18 epochs, '
        'epoch10 selection, 30-epoch cosine; not the raw ablation control. '
        'No old logits/weights or paired significance recomputation. Missing results and '
        'unflushed crash progress UNKNOWN, never zero. FAILED/STOPPED is not negative science. '
        'No new cipher blocks/private entropy; fake engineering does not validate '
        'backstep numerics, NN numerics, GPU or RSS; no automatic promotion/retry.')
    evidence = json.dumps(dict(status=saved.get('status'), recipe=saved.get('recipe'),
        summary=summary, counts=saved.get('counts'), source=saved.get('source'),
        artifacts=saved.get('artifacts')), ensure_ascii=False, indent=2, allow_nan=False)
    markdown = ('# SKINNY8 public-backstep ResNet saved comparison\n\nRun: '+
        str(saved.get('run_id', 'UNKNOWN'))+'\nStatus: '+str(saved.get('status', 'UNKNOWN'))+
        '\n\n## Method\n\n'+method+'\n\n|model|saved TEST ACC|saved TEST BCE|\n|---|---:|---:|\n'+
        '\n'.join(rows)+'\n\n## Limits\n\n'+limits+
        '\n\n## Saved evidence\n\n```json\n'+evidence+'\n```\n')
    flow = ('<svg viewBox="0 0 1400 90" role="img" aria-label="public-backstep ResNet flow">'
        '<text x="0" y="25">raw C0/C1 → public_backstep pair1 r8 once → 4×32 → '
        'Conv1/BN/ReLU → residual depth3 → flatten1024 → Dense64/BN/ReLU → logit</text>'
        '<text x="0" y="55">TRAIN/DEV → earliest best → original strict reload/freeze → '
        'late TEST; 85025 parameters</text></svg>')
    charts = ('<svg viewBox="0 0 600 120" aria-label="saved raw versus backstep TEST">'+
              ''.join(bars)+'</svg>' if bars else '<p>TEST UNKNOWN</p>')
    charts += ('<svg viewBox="0 0 600 300" aria-label="saved DEV and TRAIN online BCE">'+
               ''.join(points)+'</svg>' if points else '<p>DEV / TRAIN curves UNKNOWN</p>')
    page = ('<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>SKINNY backstep saved report</title>'+flow+charts+
        '<pre>'+html.escape(markdown)+'</pre></html>')
    source = {key: saved.get(key, 'UNKNOWN') for key in ('run_id', 'run_ref', 'run_sha256')}
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(dict(schema=1, **source), sort_keys=True).encode()}


def render(saved: dict[str, Any]) -> dict[str, bytes]:
    summary = saved['summary']
    rows = []
    bars = []
    comparisons = summary.get('compare', {}) if saved['status'] == 'SUCCEEDED' else {}
    for index, (task, comparison) in enumerate(comparisons.items()):
        m, d = comparison['shared'], comparison['dedicated']
        difference = 100 * comparison['accuracy_difference']
        interval = [100 * value for value in comparison['interval']]
        rows.append(f"| {task} | {100*m['accuracy']:.4f} | {100*d['accuracy']:.4f} | "
                    f"{difference:.4f} | [{interval[0]:.4f}, {interval[1]:.4f}] | "
                    f"{m['bce']:.6f} | {d['bce']:.6f} |")
        for arm, scores, color in ((0, m, '#2463eb'), (1, d, '#d97706')):
            width = max(0., min(100., 100 * scores['accuracy'])) * 3
            y = 30 + index * 60 + arm * 22
            bars.append(f'<text x="0" y="{y+13}">{html.escape(task)} '
                        f'{"M" if arm == 0 else "D"}</text>'
                        f'<rect x="110" y="{y}" width="{width:.3f}" height="16" '
                        f'fill="{color}"/>')
    method = ('在线批一次生成 → 同tensor M更新 → D更新 → epoch DEV选模 → '
              '5个best磁盘严格重载 → 晚构造共同TEST → 保存比较 → 纯saved报告')
    limitations = ('单初始化；区间仅反映固定模型/固定类配额下组级抽样，不含初始化波动；'
                   '包含0不表示等效，不推及每个key/最差key。共同新配方不是旧结果复现。'
                   'M总更新为每D的4倍；原生初始化/BN及选模策略不同；参数少不等于更快。'
                   '采样资源门禁不是OS硬隔离，GPU/Windows现场能力尚未验证。'
                   '保存计数仅截至科学封存；命令输出另给出报告阶段用量与请求退出码，'
                   '不能由保存科学终态推断命令成功。')
    evidence = json.dumps(dict(status=saved['status'], summary=summary, counts=saved['counts'],
                               source=saved['source'], artifacts=saved['artifacts']),
                          ensure_ascii=False, indent=2)
    markdown = ('# 创新1共享/专用同批对照\n\n'
                f"状态：{saved['status']}；"
                f"backend={summary.get('backend_identity', 'UNVERIFIED')}；"
                f"synthetic={summary.get('synthetic')}；scientific_validation=False\n\n"
                'demo为人工工程闭环，非训练/科学结果。\n\n## 方法\n\n' + method + '\n\n'
                '|任务|M ACC %|D ACC %|M−D pp|98.75%区间 pp|M BCE|D BCE|\n'
                '|---|---:|---:|---:|---|---:|---:|\n' + '\n'.join(rows) +
                '\n\n## 限制\n\n' + limitations + '\n\n## 保存证据\n\n```json\n' +
                evidence + '\n```\n')
    flow = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 80" '
            'role="img" aria-label="方法流程"><rect width="900" height="80" '
            'fill="#eef2ff"/><text x="10" y="30">'
            '同批 → M/D更新 → DEV → 5best磁盘重载 → TEST → saved比较 → report'
            '</text><text x="10" y="60">TEST不参与训练/选模；无自动重试/续训</text></svg>')
    chart = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 300" '
             'role="img" aria-label="已保存ACC，不重算指标">' + ''.join(bars) + '</svg>')
    page = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>创新1保存报告</title>'
            '<h1>创新1保存报告（非科学认证）</h1>' + flow + chart + '<pre>' +
            html.escape(markdown) + '</pre></html>')
    source = dict(schema=1, run_id=saved['run_id'], run_ref=saved['run_ref'],
                  run_sha256=saved['run_sha256'])
    return {'report.md': markdown.encode(), 'index.html': page.encode(),
            'source.json': json.dumps(source, sort_keys=True).encode()}
