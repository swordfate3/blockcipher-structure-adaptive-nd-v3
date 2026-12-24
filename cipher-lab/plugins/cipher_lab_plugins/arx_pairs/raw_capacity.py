"""Finite assembly and saved-only reports for the RawCapacityResNet controls."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from html import escape
from struct import error as StructError
from struct import pack
from typing import Any, cast

import torch
from cipher_lab_plugins.innovation1.checkpoint import canonical
from cipher_lab_plugins.innovation1.layout_probe import layout
from cipher_lab_plugins.innovation1.present_neighborhood import layout as present
from torch import Tensor, nn

from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
from cipher_lab.models.shared_m.spec import SharedMSpec
from cipher_lab.representations.card_m import card_layout, generic_table
from cipher_lab.representations.gift64 import permutation_table
from cipher_lab.representations.input import public_backstep
from cipher_lab.representations.speck import speck_word_table
from cipher_lab.training.steps import initialized_network

from .config import (
    GIFT_MODES,
    GIFT_TASK,
    LED_MODES,
    LED_TASK,
    RAW_CAPACITY_METHODS,
    SIMON_CAPACITY_MODES,
    SIMON_TASK,
    SKINNY_TASK,
    SPECK_RAW_CAPACITY_MODES,
    SPN_PAIR_METHODS,
    SPN_PAIR_MODES,
    SPN_PAIR_TASKS,
    TASKS,
    Task,
)

FP32_PAIR_MODES = (*LED_MODES, *GIFT_MODES)
NIBBLE_MODES = (*SPN_PAIR_MODES, *FP32_PAIR_MODES)

# Old structure-card M executes top-2 of its three 13,248-parameter stems.
EXECUTED_TARGET = 1_074_261
# Tolerance of the capacity match, expressed as an exact integer ratio (1/400 = 0.25%).
CAPACITY_TOLERANCE_DENOMINATOR = 400
# head_hidden solved per input path so total parameters match the executed target.
# raw 3-channel stem: 1,076,008 (+0.163%); window 27-channel stem: 1,072,166 (-0.195%).
HEAD_HIDDEN: dict[str, int] = {
    **dict.fromkeys(NIBBLE_MODES, 66),
    'raw': 67, 'window': 66, 'structure': 66, 'word': 66, 'speck-structure': 66,
    'speck-generic-word': 66, 'simon-structure': 66, 'simon-generic-word': 66,
}
SIMON_TABLE_SHA256 = '120aa72fac23a14c530dcc515971aa15b734aa7b2d65467ae7dfe0cdc1b445a3'
SPECK_TABLE_SHA256 = 'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf'
SKINNY_COLUMN_SHA256 = '227afc280e23f090ee6cb1e4a95a83af527bc49f09d852ed783bb8536def2418'
WORD_TABLE_SHA256 = '986953c34a7a4234a5cf7558d0f69e40a225ae46ffb21ff0a40ed7983d2c3e29'
INPUT_VIEWS = {
    'gift-row': 'generic-nibble-row-9slot',
    'gift-permutation': 'gift-permutation-9slot',
    'row': 'generic-nibble-row-9slot',
    'column': 'led-column-9slot',
    'skinny-row': 'generic-nibble-row-9slot-after-public-backstep',
    'skinny-column': 'skinny-column-9slot-after-public-backstep',
    'present-row': 'generic-nibble-row-9slot',
    'present-permutation': 'present-permutation-9slot',
    'raw': 'pair-bits-3ch-after-public-backstep',
    'window': 'fixed-local-9slot-agnostic-after-public-backstep',
    'structure': 'skinny-column-9slot-after-public-backstep',
    'word': 'word-aligned-9slot-after-public-backstep',
    'speck-structure': 'speck-word-9slot',
    'speck-generic-word': 'generic-word-9slot',
    'simon-structure': 'simon-word-9slot',
    'simon-generic-word': 'generic-word-9slot',
}
GENERIC_WORD_IDENTITY = ('generic-word', WORD_TABLE_SHA256, 'GENERIC_WORD_TABLE_IDENTITY')
SPECK_TABLES = {
    'speck-structure': ('speck-word', SPECK_TABLE_SHA256, 'SPECK_TABLE_IDENTITY'),
    'speck-generic-word': GENERIC_WORD_IDENTITY,
}
SIMON_TABLES = {
    'simon-structure': ('simon-word', SIMON_TABLE_SHA256, 'SIMON_TABLE_IDENTITY'),
    'simon-generic-word': GENERIC_WORD_IDENTITY,
}
ROW_IDENTITY = ('generic-nibble-row', present.DEFAULT_SHA256, 'SPN_PAIR_TABLE_IDENTITY')
SPN_TABLES = {
    'skinny-row': ROW_IDENTITY,
    'skinny-column': ('skinny-column', SKINNY_COLUMN_SHA256, 'SPN_PAIR_TABLE_IDENTITY'),
    'present-row': ROW_IDENTITY,
    'present-permutation': ('present-permutation', present.STRUCTURE_SHA256,
                            'SPN_PAIR_TABLE_IDENTITY'),
}
LED_TABLES = {'row': ROW_IDENTITY,
              'column': ('led-column', SKINNY_COLUMN_SHA256, 'SPN_PAIR_TABLE_IDENTITY')}
GIFT_TABLES = {
    'gift-row': ROW_IDENTITY,
    'gift-permutation': ('gift-permutation',
                         '686241b720dbcb94f597522921f9b6e4b2887766d9b565ec5dd4ce005a012fdc',
                         'SPN_PAIR_TABLE_IDENTITY'),
}
CHECKED_TABLES = SPECK_TABLES | SIMON_TABLES | SPN_TABLES | LED_TABLES | GIFT_TABLES
SPEC = SharedMSpec(96, 96, 8, (3, 5, 7, 9, 11), 64, 16)


def within_tolerance(parameters: int) -> bool:
    return (type(parameters) is int
            and abs(parameters - EXECUTED_TARGET) * CAPACITY_TOLERANCE_DENOMINATOR
            <= EXECUTED_TARGET)


def spec_for(mode: str) -> SharedMSpec:
    if mode not in HEAD_HIDDEN:
        raise ValueError('INVALID_RAW_CAPACITY_ARM')
    return replace(SPEC, head_hidden=HEAD_HIDDEN[mode])


def _table_sha256(table: tuple[tuple[int, ...], ...]) -> str:
    return sha256(pack('<576q', *(i for row in table for i in row))).hexdigest()


def _skinny_column_table() -> tuple[tuple[int, ...], ...]:
    indices = layout.nibble_indices('column')
    if indices.shape != (64, 9) or indices.dtype != torch.int64:
        raise ValueError('SKINNY_COLUMN_TABLE')
    table = tuple(tuple(row) for row in indices.tolist())
    if _table_sha256(table) != SKINNY_COLUMN_SHA256:
        raise ValueError('SKINNY_COLUMN_TABLE')
    return table


def _check_nibbles(table: present.Table, digest: str) -> None:
    if (len(table) != 64 or any(len(row) != 9 or row[4] != i
            or any(type(j) is not int or not 0 <= j <= 64 for j in row)
            for i, row in enumerate(table))
            or sum(row.count(64) for row in table) != 116 or _table_sha256(table) != digest):
        raise ValueError('SPN_PAIR_TABLE_IDENTITY')


def _paired_table(mode: str) -> present.Table:
    base = generic_table('nibble')
    _check_nibbles(base, present.DEFAULT_SHA256)
    if mode == 'skinny-column':
        table = _skinny_column_table()
        # Transpose the 4x4 nibble coordinates without moving bits within a nibble.
        q = tuple(16*c + 4*r + b for r in range(4) for c in range(4) for b in range(4)) + (64,)
    elif mode == 'present-permutation':
        table = present.remap(base)
        q = present.Q
    else:
        return base
    _check_nibbles(table, SPN_TABLES[mode][1])
    if (sorted(q) != list(range(65)) or q[64] != 64
            or any(table[q[i]] != tuple(q[j] for j in row) for i, row in enumerate(base))):
        raise ValueError('SPN_PAIR_TABLE_IDENTITY')
    return table


def assemble(mode: str, task: Task) -> tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]:
    if mode not in FP32_PAIR_MODES and mode not in RAW_CAPACITY_METHODS.values():
        raise ValueError('INVALID_RAW_CAPACITY_ARM')
    if mode in FP32_PAIR_MODES:
        if task != (GIFT_TASK if mode in GIFT_MODES else LED_TASK):
            raise ValueError('INVALID_RAW_CAPACITY_ARM')
        skinny_backstep = False
    elif mode in SPN_PAIR_MODES:
        if task != SPN_PAIR_TASKS[mode]:
            raise ValueError('INVALID_RAW_CAPACITY_ARM')
        skinny_backstep = mode in ('skinny-row', 'skinny-column')
    elif mode in ('raw', 'window', 'structure', 'word'):
        if task != SKINNY_TASK:
            raise ValueError('INVALID_RAW_CAPACITY_ARM')
        skinny_backstep = True
    elif mode in SPECK_RAW_CAPACITY_MODES and task == TASKS[0]:
        skinny_backstep = False
    elif mode in SIMON_CAPACITY_MODES and task == SIMON_TASK:
        skinny_backstep = False
    else:
        raise ValueError('INVALID_RAW_CAPACITY_ARM')
    rounds = task.rounds if skinny_backstep else 0
    spec = spec_for(mode)
    try:
        if mode in GIFT_MODES:
            from cipher_lab.ciphers.gift64 import PBOX

            table = (permutation_table(PBOX) if mode == 'gift-permutation'
                     else generic_table('nibble'))
            _check_nibbles(table, GIFT_TABLES[mode][1])
        elif mode in LED_MODES:
            reference = _paired_table('skinny-column')
            column = dict(card_layout('LED').tables)['nibble']
            _check_nibbles(column, SKINNY_COLUMN_SHA256)
            if column != reference:
                raise ValueError('SPN_PAIR_TABLE_IDENTITY')
            table = column if mode == 'column' else _paired_table('skinny-row')
        elif mode in SPN_PAIR_MODES:
            table = _paired_table(mode)
        elif mode == 'raw':
            table = None
        elif mode == 'window':
            table = generic_table('local')
        elif mode == 'structure':
            table = _skinny_column_table()
        elif mode in ('word', 'speck-generic-word', 'simon-generic-word'):
            table = generic_table('word', 64)
        elif mode == 'speck-structure':
            table = speck_word_table()
        elif mode == 'simon-structure':
            from cipher_lab_plugins.innovation1.four_single.structure_cards import (
                verified_word_tables,
            )

            table = verified_word_tables()['SIMON']
        else:
            raise ValueError('INVALID_RAW_CAPACITY_ARM')
        table_sha256 = _table_sha256(table) if table is not None else None
    except (ValueError, TypeError, StructError) as error:
        if mode in CHECKED_TABLES:
            raise ValueError(CHECKED_TABLES[mode][2]) from error
        raise
    if mode in CHECKED_TABLES and table_sha256 != CHECKED_TABLES[mode][1]:
        raise ValueError(CHECKED_TABLES[mode][2])
    if mode == 'word' and table_sha256 != WORD_TABLE_SHA256:
        raise ValueError('WORD_TABLE_IDENTITY')
    model = RawCapacityResNet(spec, channels_in=27 if table is not None else 3, table=table)
    parameters = sum(p.numel() for p in model.parameters())
    if mode in CHECKED_TABLES and (
            parameters != 1_072_166 or not within_tolerance(parameters)):
        raise ValueError('RAW_CAPACITY_PARAMETER_COUNT')
    names = {'indices'} if table is not None else set()
    buffers = dict(model.named_buffers())
    state = model.state_dict()
    if buffers.keys() != names or not names <= state.keys():
        raise ValueError('RAW_CAPACITY_BUFFER_SCHEMA')
    if mode in NIBBLE_MODES and any(
            indices.dtype != torch.int64 or indices.tolist() != [list(row) for row in table or ()]
            for indices in (buffers['indices'], state['indices'])):
        raise ValueError('SPN_PAIR_TABLE_IDENTITY')
    graph = dict(
        architecture='raw-capacity-resnet-v1', mode=mode,
        parameter_count=parameters, executed_parameter_count=parameters,
        input_view=INPUT_VIEWS[mode],
        skinny_backstep=skinny_backstep, backstep_rounds=rounds,
        backstep_count=int(skinny_backstep), xor_after_backstep=skinny_backstep,
        table_sha256=table_sha256,
        head_hidden=spec.head_hidden, suffix_kernels=spec.suffix_kernels,
        executed_target=EXECUTED_TARGET,
        capacity_tolerance=dict(numerator=1, denominator=CAPACITY_TOLERANCE_DENOMINATOR),
        fixed_buffers={name: dict(shape=list(value.shape), dtype=str(value.dtype))
                       for name, value in buffers.items()},
        mutable_state={name: dict(shape=list(value.shape), dtype=str(value.dtype))
                       for name, value in state.items() if name not in names},
    )
    if mode == 'structure':
        graph['structure_table'] = 'skinny-column'
    elif mode == 'word':
        graph['structure_table'] = 'generic-word-32'
    elif mode in CHECKED_TABLES:
        graph['structure_table'] = CHECKED_TABLES[mode][0]
    if mode in FP32_PAIR_MODES:
        graph.update(cipher=task.cipher, raw_shape=[1, 2, 64], precision='FP32', xor=True,
                     pair_count=1, tf32=False)
    if mode in GIFT_MODES:
        graph['rounds'] = task.rounds
    if mode in NIBBLE_MODES:
        graph.update(channels_in=27, block_bits=64, channels=spec.channels,
                     residual_blocks=len(spec.suffix_kernels), routing=False,
                     base_table_sha256=present.DEFAULT_SHA256, sentinel=64, padding_count=116,
                     center_slot=4)
    graph['sha256'] = sha256(canonical(graph).encode()).hexdigest()

    def bound_forward(bits: Tensor) -> Tensor:
        # Only SKINNY applies a keyless backstep before C0/C1/XOR.
        if mode in FP32_PAIR_MODES and (
                bits.dtype != torch.float32 or bits.shape[1:] != (1, 2, 64)):
            raise ValueError(f'{task.cipher}_INPUT')
        if skinny_backstep:
            bits = public_backstep(bits, rounds, pair_count=1)
        result = cast(Tensor, model(bits))
        if mode in FP32_PAIR_MODES and result.dtype != torch.float32:
            raise ValueError(f'{task.cipher}_PRECISION')
        return result

    return model, bound_forward, graph


def initialize_arm(mode: str, task: Task, seed: int
                   ) -> tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]:
    assembled: list[tuple[nn.Module, Callable[[Tensor], Tensor], dict[str, Any]]] = []

    def factory() -> nn.Module:
        result = assemble(mode, task)
        if not within_tolerance(result[2]['parameter_count']):
            raise ValueError('RAW_CAPACITY_PARAMETER_COUNT')
        assembled.append(result)
        return result[0]

    with torch.device('cpu'):
        initialized_network(factory, seed)
    return assembled[0]


def render_raw_capacity(saved: dict[str, Any]) -> dict[str, bytes]:
    """Report only saved metadata, aggregate scores and source provenance."""
    status = saved['status']
    mode = saved['recipe']['modes'][0]
    summary = saved['summary']
    speck = mode in SPECK_TABLES
    simon = mode in SIMON_TABLES
    skinny_backstep = not (speck or simon)
    cipher, rounds = ('SIMON', 13) if simon else ('SPECK', 7) if speck else ('SKINNY', 8)
    paired = mode in SPN_PAIR_MODES
    if paired:
        task = SPN_PAIR_TASKS[mode]
        cipher, rounds = task.cipher, task.rounds
        skinny_backstep = task == SKINNY_TASK
    slot = f'{cipher}-{mode}-best'
    graph = summary.get('models', {}).get(slot, {})
    fit: dict[str, Any] = next(
        (item for item in summary.get('fits', []) if item['id'] == slot), {})
    selected = (fit.get('persisted_reload') or {}).get('epoch', 'UNKNOWN')
    test = summary.get('test', {}).get(cipher)
    score = 'UNKNOWN' if test is None else f'{100 * test["accuracy"]:.10f}% / {test["bce"]:.12f}'
    # Never describe a pipeline that the saved graph does not witness.
    saved_graph = bool(graph)
    # Exact per-arm view string and a real integer count: a graph that names the other
    # arm's view, or carries a truthy non-integer count, must not be presented as fact.
    expected_view = INPUT_VIEWS.get(mode, INPUT_VIEWS['raw'])
    count = graph.get('backstep_count')
    consistent = (saved_graph and graph.get('mode') == mode
                  and type(count) is int and count == int(skinny_backstep)
                  and graph.get('input_view') == expected_view
                  and graph.get('skinny_backstep') is skinny_backstep
                  and graph.get('xor_after_backstep') is skinny_backstep
                  and (not simon or (
                      graph.get('structure_table') == SIMON_TABLES[mode][0]
                      and graph.get('table_sha256') == SIMON_TABLES[mode][1]
                      and type(graph.get('backstep_rounds')) is int
                      and graph['backstep_rounds'] == 0))
                  and (not speck or (
                      graph.get('structure_table') == SPECK_TABLES[mode][0]
                      and graph.get('table_sha256') == SPECK_TABLES[mode][1]
                      and graph.get('backstep_rounds') == 0))
                  and (mode != 'structure' or (
                      graph.get('structure_table') == 'skinny-column'
                      and graph.get('table_sha256') == SKINNY_COLUMN_SHA256))
                  and (mode != 'word' or (
                      graph.get('structure_table') == 'generic-word-32'
                      and graph.get('table_sha256') == WORD_TABLE_SHA256
                      and graph.get('backstep_rounds') == 8)))
    if paired:
        recipe = saved['recipe']
        consistent = (consistent and SPN_PAIR_METHODS.get(recipe.get('method')) == mode
                      and recipe.get('namespace') == recipe['method']
                      and list(recipe.get('ciphers', [])) == [cipher]
                      and graph.get('structure_table') == SPN_TABLES[mode][0]
                      and graph.get('table_sha256') == SPN_TABLES[mode][1]
                      and graph.get('base_table_sha256') == present.DEFAULT_SHA256
                      and graph.get('backstep_rounds') == (rounds if skinny_backstep else 0)
                      and graph.get('parameter_count') == graph.get('executed_parameter_count')
                      == 1_072_166 and fit.get('graph_sha256') == graph.get('sha256')
                      == sha256(canonical(
                          {k: v for k, v in graph.items() if k != 'sha256'}).encode()).hexdigest())
        if not consistent:
            selected = score = 'UNKNOWN'
    backsteps = graph.get('backstep_count', 'UNKNOWN') if consistent else 'UNKNOWN'
    view = graph.get('input_view', 'UNKNOWN') if consistent else 'UNKNOWN'
    if not consistent:
        pipeline = ('Pipeline: UNKNOWN — no consistent saved graph witnesses this run.')
    elif paired:
        transform = ('one keyless public SKINNY backstep' if skinny_backstep
                     else 'raw PRESENT ciphertext pair bits')
        pipeline = (f'Pipeline: {transform} → C0/C1/(C0 XOR C1) → '
                    f'{graph["structure_table"]} 9-slot gather → 27-channel stem → '
                    'SharedM residual suffix and base+residual readout.\n'
                    f'Table SHA256: {graph["table_sha256"]}')
    elif simon:
        table_label = 'SIMON rotation-aware word' if mode == 'simon-structure' else 'generic word'
        pipeline = (
            f'Pipeline: raw SIMON ciphertext pair bits → C0/C1/(C0 XOR C1) → '
            f'{table_label} 9-slot gather → 27-channel stem → '
            'SharedM residual suffix and base+residual readout.')
    elif speck:
        table_label = 'SPECK word' if mode == 'speck-structure' else 'generic word'
        pipeline = (
            'Pipeline: raw SPECK ciphertext pair bits → C0/C1/(C0 XOR C1) → '
            f'{table_label} 9-slot gather → 27-channel stem → '
            'SharedM residual suffix and base+residual readout.')
    elif mode == 'window':
        pipeline = (
            'Pipeline: one keyless public SKINNY backstep (inverse MixColumns, inverse '
            'ShiftRows, round constant, inverse S-box on the key-free half) → '
            'C0/C1/(C0 XOR C1) → cipher-agnostic fixed 9-slot local gather (i−4…i+4) → '
            'stem → SharedM residual suffix and base+residual readout.')
    elif mode == 'structure':
        pipeline = (
            'Pipeline: one keyless public SKINNY backstep → C0/C1/(C0 XOR C1) → '
            'SKINNY column-scan 9-slot gather → 27-channel stem → '
            'SharedM residual suffix and base+residual readout.')
    elif mode == 'word':
        pipeline = (
            'Pipeline: one keyless public SKINNY backstep → C0/C1/(C0 XOR C1) → '
            'generic word-aligned 9-slot gather → 27-channel stem → '
            'SharedM residual suffix and base+residual readout.')
    else:
        pipeline = (
            'Pipeline: one keyless public SKINNY backstep (inverse MixColumns, inverse '
            'ShiftRows, round constant, inverse S-box on the key-free half) → '
            'C0/C1/(C0 XOR C1) → raw 3-channel stem → SharedM residual suffix and '
            'base+residual readout.')
    comparison = (
        'Within-task comparison: identical nibble template and network, different public '
        'coordinates. No routing.\n\n' if paired else
        'The two SIMON capacity controls share the pinned Feistel r13 panels, '
        'architecture, parameter count and fitting protocol. They differ in the '
        '9-slot index table (SIMON rotation-aware versus generic word offsets).\n\n'
        if simon else
        'The two unified SPECK capacity controls share the pinned r7 panels, '
        'architecture, parameter count and 10-epoch fitting protocol. They differ in the '
        '9-slot index table (SPECK word versus generic word offsets).\n\n'
        if mode == 'speck-generic-word' else
        'Reference arms: the word-aligned raw baselines share the pinned r7 panels '
        'and raw ciphertext pair inputs. The historical structure-card M uses routing '
        'and two active stems. The raw baselines use WordResNet, so the comparison also '
        'changes the backbone and input features.\n\n'
        if speck else
        'Reference arm: the window capacity control uses the same 27-channel stem, '
        'suffix, head and parameter count. The SKINNY column scan replaces its '
        'cipher-agnostic 9-slot local gather. The historical structure-card M has '
        'multiple stems and public routing.\n\n'
        if mode == 'structure' else
        'Reference arms: window and structure use the same 27-channel stem, suffix, '
        'head and parameter count. The generic word-aligned gather replaces the local '
        'window or the SKINNY column scan.\n\n'
        if mode == 'word' else
        'Reference arm: the historical single-pair structure-card M under this cycle\'s '
        'own training loop. Both arms share the same pre-stem view (one public backstep '
        'then C0/C1/XOR) and approximately the same executed parameter count; their '
        'gathers and stem inputs differ. The capacity controls differ from M by the '
        'structure-specific gather tables (M selects two of three stems through its '
        'public-card router, the controls have a single stem), so this isolates '
        'structure-plus-routing against capacity, not structure alone.\n\n'
    )
    protocol = (
        f'Exploratory protocol: {task.variant} r{rounds}, one difference, one synthetic '
        'pair per decision, single initialization, previously observed TEST. No inference '
        'about full-round security.\n' if paired else
        'Exploratory protocol: SIMON64/128 r13, one input difference, one ciphertext '
        'pair per decision and a single initialization. TEST was previously observed. '
        'Full-round performance is unverified.\n'
        if simon else
        'Exploratory protocol: SPECK64/128 r7, one input difference, one ciphertext pair '
        'per decision, independently sampled synthetic keys, and a single initialization. '
        'TEST was previously observed. Full-round performance is unverified.\n'
        if speck else
        'Protocol differences that remain: reduction to SKINNY r8 with a single input '
        'difference, one ciphertext pair per decision, synthetic independently sampled '
        'keys, a single initialization, and TEST was previously observed. The historical '
        'M reference was trained under a different budget and selection protocol. '
        'Results are exploratory and do not extend to full-round SKINNY.\n'
    )
    report = (
        f'# {cipher} r{rounds} capacity control ({mode})\n\n'
        f'- Status: {status}\n- Graph: {graph.get("sha256", "UNKNOWN")}\n'
        f'- Executed parameters: {graph.get("executed_parameter_count", "UNKNOWN")}\n'
        f'- Input view: {view} (public backstep applications: {backsteps})\n'
        f'- Persisted selected epoch: {selected}\n- TEST ACC / BCE: {score}\n\n'
        f'{pipeline}\n\n'
        + ('' if consistent else
           'Design intent (unverified for this run): ')
        + comparison + protocol
    )
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<title>{cipher} capacity control</title><pre>' + escape(report) + '</pre></html>')
    source = {k: saved[k] for k in ('run_id', 'run_ref', 'run_sha256')}
    return {'report.md': report.encode(), 'index.html': html.encode(),
            'source.json': canonical(dict(schema=1, **source)).encode()}
