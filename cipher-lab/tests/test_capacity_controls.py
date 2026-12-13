"""Static identity checks and synthetic CPU-only capacity control contracts."""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
from cipher_lab_plugins.arx_pairs.config import SKINNY_TASK, TASKS, Config, Task, parse

SPECK_WORD_METHOD = 'word-capacity-speck-src-v1'
SPECK_STRUCTURE_METHOD = 'speck-structure-capacity-src-v1'
SPECK_STRUCTURE_CONFIG = 'speck-structure-capacity-r7.json'
SPECK_GENERIC_METHOD = 'speck-generic-capacity-src-v1'
SPECK_GENERIC_CONFIG = 'speck-generic-capacity-r7.json'
SPECK_TABLE_SHA = 'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf'
SKINNY_WORD_METHOD = 'word-capacity-skinny-src-v1'
STRUCTURE_METHOD = 'structure-capacity-resnet-src-v1'
WORD_CONFIG = 'word-capacity-speck-r7.json'
STRUCTURE_CONFIG = 'structure-capacity-skinny-r8.json'
SKINNY_WORD_CONFIG = 'word-capacity-skinny-r8.json'
WORD_TABLE_SHA = '986953c34a7a4234a5cf7558d0f69e40a225ae46ffb21ff0a40ed7983d2c3e29'
TABLE_SHA = '227afc280e23f090ee6cb1e4a95a83af527bc49f09d852ed783bb8536def2418'
R7_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01'
R7_ID = 'innovation1-speck64-single-pair-r7-diffalign-20261201-01'
R7_SHA = '9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08'
# Source run.json panel metadata verified by the parent, independent of the binder's pins.
R7_PANELS = {
    'train': (153_017_420,
              '5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee', 9_000_000),
    'dev': (17_017_418,
            '3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533', 1_000_000),
    'test': (6_571_720,
             '686fd195e533770f53daf307579f4df31a810d3cd27fa71581b8138123575252', 262_144),
}


SPECK_ARMS = (
    ('speck-structure', SPECK_STRUCTURE_CONFIG, SPECK_STRUCTURE_METHOD,
     'speck-word', SPECK_TABLE_SHA),
    ('speck-generic-word', SPECK_GENERIC_CONFIG, SPECK_GENERIC_METHOD,
     'generic-word', WORD_TABLE_SHA),
)
SIMON_ARMS = (
    ('simon-structure', 'simon-structure-capacity-r13.json', 'simon-structure-capacity-src-v1',
     'simon-word', '120aa72fac23a14c530dcc515971aa15b734aa7b2d65467ae7dfe0cdc1b445a3'),
    ('simon-generic-word', 'simon-generic-capacity-r13.json', 'simon-generic-capacity-src-v1',
     'generic-word', WORD_TABLE_SHA),
)
SIMON_R13 = Task('SIMON', 'SIMON64/128', 13, (0, 0x40), 32)


def _recipe(name: str) -> dict[str, Any]:
    value: dict[str, Any] = json.loads((Path('configs') / name).read_bytes())
    return value


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_static_legacy_config_identities() -> None:
    # Pre-change snapshot: include every top-level JSON, including non-ARX recipes
    # rejected by this parser (represented by None), and the two released arms.
    recipes: dict[str, object] = {}
    fields: dict[str, object] = {}
    excluded = {WORD_CONFIG, STRUCTURE_CONFIG, SKINNY_WORD_CONFIG,
                *(name for _, name, *_ in (*SPECK_ARMS, *SIMON_ARMS))}
    for path in Path('configs').glob('*.json'):
        if path.name in excluded:
            continue
        try:
            config = parse(_recipe(path.name))
        except ValueError as exc:
            assert str(exc) == 'INVALID_CONFIG'
            recipes[path.name] = fields[path.name] = None
        else:
            recipes[path.name] = config.to_dict()
            fields[path.name] = asdict(config)
    assert len(recipes) == 82
    assert sum(value is not None for value in recipes.values()) == 23
    assert _digest(recipes) == 'a791f61471260435d60da8c26cf03464b3c00244652882dd5909fa460ca634b4'
    assert _digest(fields) == 'b26025bcc7dc7280492a2c98276453da64fe3bd4a62a1b370e6b110dd0349d94'


def test_static_new_recipes() -> None:
    old = _recipe('raw-capacity-window-skinny-r8.json')
    structure = _recipe(STRUCTURE_CONFIG)
    assert structure == old | dict(method=STRUCTURE_METHOD, namespace=STRUCTURE_METHOD)
    word = _recipe(WORD_CONFIG)
    assert word == old | dict(
        method=SPECK_WORD_METHOD, namespace=SPECK_WORD_METHOD, ciphers=['SPECK'], epochs=10,
        source_root=R7_ROOT, source_run_id=R7_ID, source_run_sha256=R7_SHA,
    )
    speck = parse(word)
    assert speck.modes == ('capacity',) and speck.tasks == (TASKS[0],)
    assert speck.epochs == 10
    assert speck.epochs * (speck.train // speck.batch) == 18_000
    for value in (word, structure):
        for changes in (dict(epochs=19), dict(ciphers=['LEA']), dict(head_hidden=66)):
            with pytest.raises(ValueError, match='INVALID_CONFIG'):
                parse(value | changes)


def test_static_speck_structure_recipe() -> None:
    from cipher_lab_plugins.arx_pairs.config import Task

    recipe = _recipe(SPECK_STRUCTURE_CONFIG)
    assert recipe == _recipe(WORD_CONFIG) | dict(
        method=SPECK_STRUCTURE_METHOD, namespace=SPECK_STRUCTURE_METHOD)
    config = parse(recipe)
    assert config.capacity_mode == 'speck-structure'
    assert config.modes == ('speck-structure',)
    assert config.tasks == (Task('SPECK', 'SPECK64/128', 7, (0x80, 0x80000000), 32),)
    assert (config.epochs, config.train // config.batch) == (10, 1800)


def test_static_speck_generic_recipe() -> None:
    recipe = _recipe(SPECK_GENERIC_CONFIG)
    assert recipe == _recipe(SPECK_STRUCTURE_CONFIG) | dict(
        method=SPECK_GENERIC_METHOD, namespace=SPECK_GENERIC_METHOD)
    config = parse(recipe)
    assert config.capacity_mode == 'speck-generic-word'
    assert config.modes == ('speck-generic-word',)
    assert config.tasks == (Task('SPECK', 'SPECK64/128', 7, (0x80, 0x80000000), 32),)
    assert (config.epochs, config.train // config.batch) == (10, 1800)
    assert (config.source_root, config.source_run_id, config.source_run_sha256) == (
        R7_ROOT, R7_ID, R7_SHA)


def test_static_skinny_word_recipe() -> None:
    word = _recipe(SKINNY_WORD_CONFIG)
    assert word == _recipe(STRUCTURE_CONFIG) | dict(
        method=SKINNY_WORD_METHOD, namespace=SKINNY_WORD_METHOD)
    skinny = parse(word)
    assert skinny.capacity_mode == 'word'
    assert skinny.modes == ('word',) and skinny.tasks == (SKINNY_TASK,)
    assert skinny.epochs == 20
    assert skinny.epochs * (skinny.train // skinny.batch) == 36_000


@pytest.mark.parametrize(('name', 'mode'), [
    ('raw-capacity-skinny-r8.json', 'raw'),
    ('raw-capacity-window-skinny-r8.json', 'window'),
    (STRUCTURE_CONFIG, 'structure'),
], ids=['raw', 'window', 'structure'])
def test_static_skinny_capacity_budget(name: str, mode: str) -> None:
    skinny = parse(_recipe(name))
    assert skinny.modes == (mode,) and skinny.tasks == (SKINNY_TASK,)
    assert skinny.epochs == 20
    assert skinny.epochs * (skinny.train // skinny.batch) == 36_000


@pytest.mark.parametrize(('name', 'cipher', 'mode'), [
    (WORD_CONFIG, 'SKINNY', 'capacity'),
    (SKINNY_WORD_CONFIG, 'SPECK', 'word'),
    (SPECK_STRUCTURE_CONFIG, 'SKINNY', 'speck-structure'),
    (SPECK_GENERIC_CONFIG, 'SKINNY', 'speck-generic-word'),
], ids=['speck-word', 'skinny-word', 'speck-structure', 'speck_generic'])
def test_static_reject_wrong_word_cipher(name: str, cipher: str, mode: str) -> None:
    recipe = _recipe(name)
    config = parse(recipe)
    with pytest.raises(ValueError, match='^INVALID_CONFIG$'):
        parse(recipe | dict(ciphers=[cipher]))
    mismatched = replace(config, ciphers=(cipher,))
    assert mismatched.capacity_mode == mode
    with pytest.raises(ValueError, match='^INVALID_CONFIG$'):
        _ = mismatched.tasks


@pytest.mark.parametrize(('name', 'valid', 'invalid'), [
    (WORD_CONFIG, 10, 20),
    (SKINNY_WORD_CONFIG, 20, 10),
    ('raw-capacity-skinny-r8.json', 20, 10),
    ('raw-capacity-window-skinny-r8.json', 20, 10),
    (STRUCTURE_CONFIG, 20, 10),
    ('local-structural-skinny-r8.json', 20, 10),
    (SPECK_STRUCTURE_CONFIG, 10, 20),
    (SPECK_GENERIC_CONFIG, 10, 20),
], ids=['speck-word', 'skinny-word', 'raw', 'window', 'structure', 'local', 'speck-structure',
        'speck_generic'])
def test_static_reject_wrong_epoch(name: str, valid: int, invalid: int) -> None:
    recipe = _recipe(name)
    with pytest.raises(ValueError, match='^INVALID_CONFIG$'):
        parse(recipe | dict(epochs=invalid))
    assert parse(recipe).epochs == valid


def test_fake_word_default_identity() -> None:
    import torch
    from torch import nn

    from cipher_lab.models.dedicated.speck_resnet import SpeckResNet, WordResNet

    def conv(channels: int, kernel: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv1d(channels, 32, kernel, padding=kernel // 2),
                             nn.BatchNorm1d(32, eps=.001, momentum=.01), nn.ReLU())

    # Frozen pre-change construction order, including the explicit reset.
    class Residual(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.Sequential(conv(32, 3), conv(32, 3))

        def forward(self, bits: torch.Tensor) -> torch.Tensor:
            return torch.add(bits, self.layers(bits))

    class FakeStem(nn.Module):
        def forward(self, words: torch.Tensor) -> torch.Tensor:
            return words.repeat(1, 32 // words.shape[1], 1)

    class FakeHead(nn.Module):
        def forward(self, flat: torch.Tensor) -> torch.Tensor:
            return flat

    def legacy(block_words: int) -> nn.Sequential:
        net = nn.Sequential()
        net.add_module('stem', conv(2 * block_words, 1))
        net.add_module('residual', nn.Sequential(*(Residual() for _ in range(3))))
        net.add_module('head', nn.Sequential(nn.Linear(1024, 64),
                       nn.BatchNorm1d(64, eps=.001, momentum=.01), nn.ReLU(), nn.Linear(64, 1)))
        for layer in net.modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                assert layer.bias is not None
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm1d):
                layer.reset_parameters()
        return net

    cases: tuple[tuple[type[nn.Module], dict[str, int], int, int], ...] = (
        (SpeckResNet, {}, 2, 85_025), (WordResNet, {'block_words': 4}, 4, 85_153),
        (WordResNet, {'filters': 32, 'head_hidden': 64}, 2, 85_025),
    )
    for cls, kwargs, block_words, count in cases:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(41)
            reference = legacy(block_words).eval()
            torch.default_generator.manual_seed(41)
            model = cls(**kwargs).eval()
        assert sum(p.numel() for p in model.parameters()) == count
        expected, actual = reference.state_dict(), model.state_dict()
        assert list(actual) == list(expected)
        assert all(torch.equal(actual[key], expected[key]) for key in expected)
        bits = (torch.arange(128 * block_words) % 3 == 0).float().reshape(2, 1, 2, -1)
        # Compare the pre-change flatten with the current wiring via inert leaves.
        model.stem, model.residual, model.head = FakeStem(), nn.Identity(), FakeHead()
        hidden = cast(torch.Tensor, FakeStem()(bits.reshape(2, 2 * block_words, 32)))
        assert torch.equal(model(bits), hidden.transpose(1, 2).reshape(2, 1024))


@pytest.mark.parametrize('filters,head_hidden', [
    (1, 64), (31, 64), (513, 64), (True, 64), (32.0, 64),
    (32, 7), (32, 513), (32, True), (32, 64.0),
])
def test_fake_word_rejects_invalid_capacity(filters: Any, head_hidden: Any) -> None:
    from cipher_lab.models.dedicated.speck_resnet import WordResNet

    with pytest.raises(ValueError, match='WORD_RESNET_CAPACITY'):
        WordResNet(filters=filters, head_hidden=head_hidden)


def test_fake_word_solver_and_assembly() -> None:
    from cipher_lab_plugins.arx_pairs.raw_capacity import EXECUTED_TARGET, within_tolerance
    from cipher_lab_plugins.arx_pairs.word_capacity import assemble_word, solve_word_capacity
    from cipher_lab_plugins.innovation1.checkpoint import canonical

    from cipher_lab.models.dedicated.speck_resnet import WordResNet

    def counts(filters: int, hidden: int) -> tuple[int, int]:
        head = (32 * filters + 4) * hidden + 1
        return 18 * filters**2 + 25 * filters + head, head

    # The unconstrained closest solution for the released target is already trunk-heavy.
    # A synthetic target exposes the failure of an uncapped closest-total search.
    distorted, head = counts(62, 504)
    assert within_tolerance(distorted) and 2 * head > distorted
    assert solve_word_capacity(distorted, max_head_share=1.0) == (62, 504)
    constrained = solve_word_capacity(distorted)
    total, head = counts(*constrained)
    assert 2 * head <= total and abs(total - distorted) * 400 <= distorted
    with pytest.raises(ValueError, match='WORD_CAPACITY_SOLVED'):
        solve_word_capacity(1)
    with pytest.raises(ValueError, match='WORD_CAPACITY_SOLVED'):
        solve_word_capacity(max_head_share=float('nan'))
    filters, hidden = solve_word_capacity()
    assert (filters, hidden) == (204, 49)
    parameters, head = counts(filters, hidden)
    assert within_tolerance(parameters) and 2 * head <= parameters
    assert parameters == sum(p.numel() for p in WordResNet(
        filters=filters, head_hidden=hidden).parameters())

    model, forward, graph = assemble_word('capacity', TASKS[0])
    assert forward is model and isinstance(model, WordResNet)
    assert (graph['filters'], graph['head_hidden']) == (filters, hidden) == (204, 49)
    assert graph['architecture'] == 'word-capacity-resnet-v1'
    assert graph['input_view'] == 'word-aligned-4x32-pair-bits'
    assert graph['parameter_count'] == graph['executed_parameter_count'] == 1_074_257
    assert graph['parameter_count'] == parameters == sum(p.numel() for p in model.parameters())
    assert parameters - EXECUTED_TARGET == -4
    assert head == sum(p.numel() for p in model.head.parameters()) == 320_069
    assert head / parameters == pytest.approx(.2979, abs=.00005)
    assert graph['executed_target'] == EXECUTED_TARGET and graph['fixed_buffers'] == {}
    assert set(graph['mutable_state']) == set(model.state_dict())
    digest = graph.pop('sha256')
    assert digest == sha256(canonical(graph).encode()).hexdigest()


def test_fake_skinny_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.arx_pairs import raw_capacity
    from cipher_lab_plugins.innovation1.layout_probe import layout

    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet

    model, _, graph = raw_capacity.assemble('structure', SKINNY_TASK)
    assert isinstance(model, RawCapacityResNet) and model.channels_in == 27
    assert torch.equal(model.indices, layout.nibble_indices('column'))
    assert graph['table_sha256'] == TABLE_SHA and graph['structure_table'] == 'skinny-column'
    assert graph['input_view'] == 'skinny-column-9slot-after-public-backstep'
    assert graph['parameter_count'] == graph['executed_parameter_count'] == 1_072_166
    assert graph['parameter_count'] == sum(p.numel() for p in model.parameters())
    assert graph['head_hidden'] == 66 and graph['backstep_count'] == 1
    report = raw_capacity.render_raw_capacity(dict(
        status='FAILED', recipe={'modes': ['structure']},
        summary={'models': {'SKINNY-structure-best': graph}}, run_id='new',
        run_ref='data/new/run.json', run_sha256='0' * 64,
    ))['report.md'].decode()
    assert 'SKINNY column-scan 9-slot gather' in report and '27-channel stem' in report
    monkeypatch.setattr(layout, 'nibble_indices', lambda scan: torch.zeros(64, 9, dtype=torch.long))
    with pytest.raises(ValueError, match='SKINNY_COLUMN_TABLE'):
        raw_capacity.assemble('structure', SKINNY_TASK)


def test_fake_structure_rejects_unmatched_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import raw_capacity

    monkeypatch.setattr(raw_capacity, 'initialized_network', lambda factory, seed: factory())
    monkeypatch.setitem(raw_capacity.HEAD_HIDDEN, 'structure', 68)
    with pytest.raises(ValueError, match='^RAW_CAPACITY_PARAMETER_COUNT$'):
        raw_capacity.initialize_arm('structure', SKINNY_TASK, 26111741)


def test_fake_skinny_word_table_and_parameters() -> None:
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble, spec_for

    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
    from cipher_lab.representations.card_m import generic_table

    model, _, graph = assemble('word', SKINNY_TASK)
    assert isinstance(model, RawCapacityResNet) and model.channels_in == 27
    table = tuple(tuple(row) for row in model.indices.tolist())
    assert table == generic_table('word', 64)
    assert sha256(pack('<576q', *(i for row in table for i in row))).hexdigest() == WORD_TABLE_SHA
    assert graph['table_sha256'] == WORD_TABLE_SHA
    assert graph['input_view'] == 'word-aligned-9slot-after-public-backstep'
    assert graph['structure_table'] == 'generic-word-32'
    assert graph['backstep_count'] == 1 and graph['backstep_rounds'] == 8
    assert graph['head_hidden'] == spec_for('word').head_hidden == 66

    # Every convolution has a bias and is followed by affine GroupNorm (+3F per conv).
    f, h, positions = 96, 66, 64
    stem = (27 * f + 3 * f) + (f * f + 3 * f)
    suffix = sum(2 * (k * f * f + 3 * f) for k in (3, 5, 7, 9, 11))
    # Base Linear(64F, 1) plus residual Linear(64F, H) and Linear(H, 1).
    readout = (positions * f + 1) + (positions * f + 1) * h + (h + 1)
    assert sum(p.numel() for p in model.stem.parameters()) == stem == 12_384
    assert sum(p.numel() for p in model.suffix.parameters()) == suffix == 648_000
    assert sum(p.numel() for p in model.readout.parameters()) == readout == 411_782
    assert sum(p.numel() for p in model.parameters()) == stem + suffix + readout == 1_072_166
    assert graph['parameter_count'] == graph['executed_parameter_count'] == 1_072_166


def test_fake_skinny_word_rejects_local_table(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import raw_capacity

    from cipher_lab.representations.card_m import generic_table

    local = generic_table('local', 64)
    monkeypatch.setattr(raw_capacity, 'generic_table', lambda kind, block_bits=64: local)
    with pytest.raises(ValueError, match='^WORD_TABLE_IDENTITY$'):
        raw_capacity.assemble('word', SKINNY_TASK)


@pytest.mark.parametrize('mode,name,method,table_name,table_sha', SPECK_ARMS,
                         ids=['speck-structure', 'speck_generic'])
def test_fake_speck_capacity_table_parameters_and_forward(
        mode: str, name: str, method: str, table_name: str, table_sha: str,
        monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.arx_pairs import raw_capacity
    from cipher_lab_plugins.innovation1.checkpoint import canonical

    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
    from cipher_lab.representations.card_m import generic_table
    from cipher_lab.representations.speck import speck_word_table

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail('SPECK must not backstep')

    monkeypatch.setattr(raw_capacity, 'public_backstep', forbidden)
    model, forward, graph = raw_capacity.assemble(mode, TASKS[0])
    assert isinstance(model, RawCapacityResNet) and model.channels_in == 27
    table = tuple(tuple(row) for row in model.indices.tolist())
    dedicated, generic = speck_word_table(), generic_table('word', 64)
    assert dedicated != generic
    assert table == (dedicated if mode == 'speck-structure' else generic)
    assert sha256(pack('<576q', *sum(table, ()))).hexdigest() == table_sha
    assert graph['architecture'] == 'raw-capacity-resnet-v1'
    assert graph['input_view'] == f'{table_name}-9slot'
    assert graph['table_sha256'] == table_sha and graph['structure_table'] == table_name
    assert graph['head_hidden'] == raw_capacity.spec_for(mode).head_hidden == 66
    parameters = sum(p.numel() for p in model.parameters())
    assert graph['parameter_count'] == graph['executed_parameter_count'] == parameters == 1_072_166
    assert raw_capacity.within_tolerance(parameters)
    assert abs(parameters - 1_074_261) * 400 <= 1_074_261
    assert graph['backstep_count'] == 0 and graph['skinny_backstep'] is False
    assert graph['backstep_rounds'] == 0 and graph['xor_after_backstep'] is False
    assert graph['sha256'] == sha256(canonical({
        k: v for k, v in graph.items() if k != 'sha256'}).encode()).hexdigest()
    bits = torch.zeros(2, 1, 2, 64)
    monkeypatch.setattr(model, 'forward', lambda value: value)
    assert forward(bits) is bits

    # Distinguish an exact count from merely matching the historical tolerance.
    monkeypatch.setitem(raw_capacity.HEAD_HIDDEN, mode, 67)
    with pytest.raises(ValueError, match='^RAW_CAPACITY_PARAMETER_COUNT$'):
        raw_capacity.assemble(mode, TASKS[0])
    for wrong in (SKINNY_TASK, replace(TASKS[0], rounds=8)):
        with pytest.raises(ValueError, match='^INVALID_RAW_CAPACITY_ARM$'):
            raw_capacity.assemble(mode, wrong)


def test_fake_speck_structure_rejects_generic_word_table(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import raw_capacity

    from cipher_lab.representations.card_m import generic_table

    table = generic_table('word', 64)
    assert sha256(pack('<576q', *sum(table, ()))).hexdigest() == WORD_TABLE_SHA
    monkeypatch.setattr(raw_capacity, 'speck_word_table', lambda: table, raising=False)
    with pytest.raises(ValueError, match='^SPECK_TABLE_IDENTITY$'):
        raw_capacity.assemble('speck-structure', TASKS[0])


def test_fake_speck_generic_rejects_dedicated_table(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import raw_capacity

    from cipher_lab.representations.speck import speck_word_table

    table = speck_word_table()
    monkeypatch.setattr(raw_capacity, 'generic_table', lambda *args: table)
    with pytest.raises(ValueError, match='^GENERIC_WORD_TABLE_IDENTITY$'):
        raw_capacity.assemble('speck-generic-word', TASKS[0])


def test_fake_speck_generic_graph_differs_only_by_table() -> None:
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble

    _, _, dedicated = assemble('speck-structure', TASKS[0])
    _, _, generic = assemble('speck-generic-word', TASKS[0])
    table_fields = {'mode', 'input_view', 'structure_table', 'table_sha256', 'sha256'}

    def assert_same_computation(candidate: dict[str, Any]) -> None:
        assert {k: v for k, v in dedicated.items() if k not in table_fields} == {
            k: v for k, v in candidate.items() if k not in table_fields
        }, 'SPECK capacity computation graphs differ'

    assert_same_computation(generic)
    reordered = dict(generic, suffix_kernels=generic['suffix_kernels'][::-1])
    with pytest.raises(AssertionError, match='SPECK capacity computation graphs differ'):
        assert_same_computation(reordered)


@pytest.mark.parametrize('damage', [False, True], ids=['intact', 'corrupt'])
@pytest.mark.parametrize(('recipe_name', 'method', 'mode'), [
    (STRUCTURE_CONFIG, STRUCTURE_METHOD, 'structure'),
    (SKINNY_WORD_CONFIG, SKINNY_WORD_METHOD, 'word'),
], ids=['structure', 'skinny-word'])
def test_fake_structure_cli_lifecycle(recipe_name: str, method: str, mode: str, damage: bool,
                                      tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Callable

    import numpy as np
    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import raw_capacity, saved_spn, training
    from test_spn_resnet_pairs import source_fixture

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    from cipher_lab.representations import input as input_repr
    from cipher_lab.representations.arx_input import encode_pairs

    owner, _ = source_fixture(tmp_path, monkeypatch, 'SKINNY')
    config = replace(parse(_recipe(recipe_name)), source_root=owner.source_root,
                     source_run_sha256=owner.source_run_sha256, device='cpu',
                     train=4, dev=2, test=2, batch=2, eval_batch=2, epochs=2)
    monkeypatch.setattr(saved_spn, 'M_ROOT', config.source_root)

    reference_backstep = input_repr.public_backstep
    original_panel = saved_spn.SpnSavedPanels.panel
    original_encode = getattr(training, 'encode')
    original_decode = getattr(training, 'decode_state')
    original_meter = execution.Meter
    reloads: list[str] = []
    trace: list[tuple[str, str, int, int]] = []
    model_inputs: dict[str, list[torch.Tensor]] = {}
    source_bits: dict[str, torch.Tensor] = {}
    train_batches: list[torch.Tensor] = []
    last_output: torch.Tensor | None = None
    model: torch.nn.Module

    def split_now() -> str:
        if model.training:
            return 'train'
        return 'dev' if next(model.parameters()).requires_grad else 'test'

    def counted_backstep(bits: torch.Tensor, rounds: int, *, pair_count: int) -> torch.Tensor:
        nonlocal last_output
        trace.append(('backstep', split_now(), rounds, pair_count))
        last_output = reference_backstep(bits, rounds, pair_count=pair_count)
        return last_output

    def observe(bits: torch.Tensor) -> torch.Tensor:
        split = split_now()
        trace.append(('forward', split, 8, 1))
        if bits is not last_output:
            pytest.fail(f'{split}: model did not receive the wrapper output')
        model_inputs.setdefault(split, []).append(bits.detach().clone())
        return torch.zeros(len(bits), 1)

    def initialize(factory: Callable[[], torch.nn.Module], seed: int) -> torch.nn.Module:
        nonlocal model
        assert seed == config.init_seed
        model = factory()
        monkeypatch.setattr(model, 'forward', observe)
        return model

    def step(net: torch.nn.Module, bits: torch.Tensor, labels: torch.Tensor, task: object,
             opt: object, meter: Any, *, device: str,
             forward: Callable[[torch.Tensor], torch.Tensor]) -> float:
        assert net is model and device == 'cpu' and task == SKINNY_TASK
        net.train()
        train_batches.append(bits.detach().clone())
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(bits))
        forward(bits)
        meter.complete('forward_rows', len(bits))
        meter.complete('optimizer_updates', 1)
        return .7

    def panel(reader: saved_spn.SpnSavedPanels, split: str) -> Any:
        raw, ciphertext, labels, digest = original_panel(reader, split)
        bits = encode_pairs(ciphertext, words=2, word_bits=32)
        source_bits[split] = torch.tensor(bits[:, :, :2, :32].reshape(-1, 1, 2, 64),
                                          dtype=torch.float32)
        return raw, ciphertext, labels, digest

    def encode(meta: dict[str, Any], state: dict[str, torch.Tensor]) -> bytes:
        if damage:
            state = dict(state, indices=state['indices'].roll(1, dims=1))
        return bytes(original_encode(meta, state))

    def decode(raw: bytes, expected: object, template: object, fixed: object) -> Any:
        assert fixed == {'indices'}
        try:
            state = original_decode(raw, expected, template, fixed)
        except ValueError as error:
            assert str(error) == 'CHECKPOINT_INVALID'
            reloads.append('rejected')
            raise
        reloads.append('accepted')
        return state

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail('unexpected public backstep or scientific path outside the assembly wrapper')

    monkeypatch.setattr(training, 'public_backstep', forbidden)
    monkeypatch.setattr(input_repr, 'public_backstep', forbidden)
    monkeypatch.setattr(raw_capacity, 'public_backstep', counted_backstep)
    monkeypatch.setattr(raw_capacity, 'initialized_network', initialize)
    monkeypatch.setattr(training, 'sample_pairs', forbidden)
    monkeypatch.setattr(training, 'make_optimizer', lambda net, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(training, 'train_step', step)
    monkeypatch.setattr(training, 'encode', encode)
    monkeypatch.setattr(training, 'decode_state', decode)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', forbidden)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: original_meter(
        policy, clocks, lambda: 1))
    monkeypatch.setattr(saved_spn.SpnSavedPanels, 'panel', panel)

    def parse_fixture(value: object) -> Config:
        parsed = parse(value)
        assert parsed.method == method and parsed.capacity_mode == mode
        return config

    monkeypatch.setattr(app, 'parse', parse_fixture)

    root, run_id = tmp_path / 'new', f'{method}-fake'
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 f'configs/{recipe_name}', '--root', str(root), '--id', run_id]) == (
                     4 if damage else 0)
    saved = read_saved(root, run_id)
    summary = cast(dict[str, Any], saved['summary'])
    [fit] = summary['fits']
    assert saved['status'] == ('FAILED' if damage else 'SUCCEEDED')
    assert fit['mode'] == mode and fit['best_epoch'] == 1
    if mode == 'word':
        assert fit['id'] == 'SKINNY-word-best'
        panels = summary['reuse']['panels']
        assert tuple(panels[s]['run_id'] for s in ('train', 'dev', 'test')) == (
            saved_spn.K_ID, saved_spn.K_ID, saved_spn.A_ID)
        assert saved['source'] == app._source(spn_panels=True, raw_capacity=True)
        report = (root / 'result' / run_id / 'report.md').read_text(encoding='utf-8')
        assert 'generic word-aligned 9-slot gather' in report
    assert reloads == ['rejected' if damage else 'accepted']
    assert (fit['persisted_reload'] is None) == damage
    assert bool(summary['test']) != damage
    assert ('test' in source_bits) != damage
    phases = ['train', 'train', 'dev'] * 2 + ([] if damage else ['test'])
    assert trace == [(kind, split, 8, 1) for split in phases for kind in ('backstep', 'forward')]

    # Rebuild raw TRAIN batches from the untouched panel and fixed SKINNY shuffle domain.
    train_source = source_bits['train']
    for epoch in (1, 2):
        order = np.random.default_rng(np.random.SeedSequence(
            [config.shuffle_seed, 3, epoch])).permutation(len(train_source))
        for index, indices in enumerate(order.reshape(-1, config.batch)):
            batch = (epoch - 1) * 2 + index
            assert torch.equal(train_batches[batch], train_source[indices])
    for actual, raw in zip(model_inputs['train'], train_batches, strict=True):
        assert torch.equal(actual, reference_backstep(raw, 8, pair_count=1))
    for split in ('dev', 'test'):
        if split in model_inputs:
            expected = reference_backstep(source_bits[split], 8, pair_count=1)
            for actual in model_inputs[split]:
                assert torch.equal(actual, expected)


def test_fake_reject_wrong_arms() -> None:
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble
    from cipher_lab_plugins.arx_pairs.word_capacity import assemble_word

    with pytest.raises(ValueError, match='INVALID_WORD_CAPACITY_ARM'):
        assemble_word('raw', TASKS[0])
    with pytest.raises(ValueError, match='INVALID_RAW_CAPACITY_ARM'):
        assemble('capacity', SKINNY_TASK)
    for wrong in (SKINNY_TASK, replace(TASKS[0], rounds=8), replace(TASKS[0], difference=(0, 1))):
        with pytest.raises(ValueError, match='INVALID_WORD_CAPACITY_ARM'):
            assemble_word('capacity', wrong)
    for wrong in (TASKS[0], replace(SKINNY_TASK, rounds=7),
                  replace(SKINNY_TASK, difference=(0, 1))):
        with pytest.raises(ValueError, match='INVALID_RAW_CAPACITY_ARM'):
            assemble('structure', wrong)


@pytest.fixture
def speck_r7_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from cipher_lab_plugins.arx_pairs import saved_spn
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    from cipher_lab.artifacts import RunStore, _encode

    # Keep the production pins unchanged. Substitute a manifest only at the file I/O boundary.
    root = tmp_path / 'r7-source'
    recipe = SPECK_R7_DIFFALIGN.to_dict()
    store = RunStore.claim(root, R7_ID, output_bytes=1_000_000,
                           source_supplier=lambda: {'fake/source.py': '0' * 64})
    best = {'epoch': 1}
    panels = {split: dict(ref=f'dataset/{split}-SPECK.npz', bytes=size, sha256=digest,
                          groups=rows, digest='1' * 64, namespace=recipe['namespace'],
                          origin='fresh')
              for split, (size, digest, rows) in R7_PANELS.items()}
    summary = dict(method=recipe['method'], backend_identity='ciphers', synthetic=False,
                   scientific_validation=False, reason='COMPLETE', pool_status='READY',
                   best=best, persisted_reload=best,
                   pools={'SPECK': {s: panels[s] for s in ('train', 'dev')}},
                   test={'SPECK': {'panel': panels['test']}})
    store.finalize(dict(status='SUCCEEDED', recipe=recipe, summary=summary, counts={}))
    path = root / 'data' / R7_ID / 'run.json'
    record = json.loads(path.read_bytes())
    record['artifacts'] = {panel['ref']: dict(kind='dataset', bytes=panel['bytes'],
                                             sha256=panel['sha256']) for panel in panels.values()}

    def native_root(value: str) -> Path:
        assert value == R7_ROOT
        return root

    @contextmanager
    def pinned(target: Path, pin: FilePin, limit: int, check: object) -> Iterator[BytesIO]:
        assert target == path and asdict(pin) == dict(bytes=38948, sha256=R7_SHA)
        yield BytesIO(_encode(record))

    monkeypatch.setattr(saved_spn, '_root', native_root)
    monkeypatch.setattr(saved_spn, '_pinned', pinned)
    return dict(root=str(root), recipe=recipe, panels=panels)


@pytest.mark.parametrize('mode,name,method,table_name,table_sha', SPECK_ARMS,
                         ids=['speck-structure', 'speck_generic'])
@pytest.mark.parametrize('damage', [False, True], ids=['intact', 'corrupt'])
def test_fake_speck_capacity_cli_lifecycle(
        mode: str, name: str, method: str, table_name: str, table_sha: str,
        damage: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        speck_r7_manifest: dict[str, Any]) -> None:
    from collections.abc import Callable

    import numpy as np
    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import raw_capacity, saved_spn, training

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    from cipher_lab.representations import input as input_repr

    recipe = parse(_recipe(name))
    assert recipe.method == method
    config = replace(recipe, device='cpu', train=4, dev=2, test=2, batch=2, eval_batch=2, epochs=2)
    sizes = {'train': config.train, 'dev': config.dev, 'test': config.test}
    ciphertexts = {split: ((np.arange(rows * 16) * 13 + offset * 19) % 256
                           ).astype(np.uint8).reshape(rows, 2, 8)
                   for offset, (split, rows) in enumerate(sizes.items())}
    # Independent MSB0 reference using byte shifts, without the production encoder.
    expected = {split: torch.tensor([
        [[(int(v) >> shift) & 1 for v in cipher for shift in range(7, -1, -1)]
         for cipher in pair] for pair in raw], dtype=torch.float32).unsqueeze(1)
        for split, raw in ciphertexts.items()}
    original_bind = saved_spn.SpnSavedPanels.bind
    original_decode = getattr(training, 'decode_state')
    original_encode = getattr(training, 'encode')
    original_meter = execution.Meter
    phases: list[str] = []
    opened: list[str] = []
    reloads: list[str] = []
    actual: dict[str, list[torch.Tensor]] = {split: [] for split in sizes}
    model: torch.nn.Module

    def bind(value: Config, root: Path, run_id: str) -> saved_spn.SpnSavedPanels:
        assert value == config
        reader = original_bind(recipe, root, run_id)
        a = original_bind(parse(_recipe('public-relations-speck-r7.json')), root, run_id)
        assert reader.records == a.records == ((Path(speck_r7_manifest['root']), R7_ID),)
        assert reader.refs == a.refs and reader.reuse['panels'] == a.reuse['panels']
        assert reader.reuse['task']['rounds'] == reader.reuse['panel_rounds'] == 7
        assert 'baseline' not in reader.reuse
        return reader

    def panel(reader: saved_spn.SpnSavedPanels, split: str) -> Any:
        opened.append(split)
        payload = split.encode()
        return (payload, ciphertexts[split], np.tile([[0], [1]], (sizes[split] // 2, 1)),
                sha256(payload).hexdigest())

    def observe(bits: torch.Tensor) -> torch.Tensor:
        split = ('train' if model.training else
                 'dev' if next(model.parameters()).requires_grad else 'test')
        phases.append(split)
        actual[split].append(bits.detach().clone())
        return torch.zeros(len(bits), 1)

    def initialize(factory: Callable[[], torch.nn.Module], seed: int) -> torch.nn.Module:
        nonlocal model
        assert seed == recipe.init_seed
        model = factory()
        monkeypatch.setattr(model, 'forward', observe)
        return model

    def step(net: torch.nn.Module, bits: torch.Tensor, labels: torch.Tensor, task: object,
             opt: object, meter: execution.Meter, *, device: str,
             forward: Callable[[torch.Tensor], torch.Tensor]) -> float:
        assert net is model and device == 'cpu' and task == TASKS[0]
        net.train()
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(bits))
        forward(bits)
        meter.complete('forward_rows', len(bits))
        meter.complete('optimizer_updates', 1)
        return .7

    def encode(meta: dict[str, Any], state: dict[str, torch.Tensor]) -> bytes:
        if damage:
            state = dict(state, indices=state['indices'].roll(1, dims=1))
        return bytes(original_encode(meta, state))

    def decode(raw: bytes, *args: Any) -> Any:
        assert args[-1] == {'indices'}
        try:
            state = original_decode(raw, *args)
        except ValueError as error:
            assert str(error) == 'CHECKPOINT_INVALID'
            reloads.append('rejected')
            raise
        reloads.append('accepted')
        return state

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail('unexpected backstep, CUDA request or real sampling')

    def parse_fixture(value: object) -> Config:
        assert parse(value) == recipe
        return config

    for owner in (raw_capacity, training, input_repr):
        monkeypatch.setattr(owner, 'public_backstep', forbidden)
    monkeypatch.setattr(app, 'parse', parse_fixture)
    monkeypatch.setattr(raw_capacity, 'initialized_network', initialize)
    monkeypatch.setattr(training, 'sample_pairs', forbidden)
    monkeypatch.setattr(training, 'make_optimizer', lambda net, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(training, 'train_step', step)
    monkeypatch.setattr(training, 'encode', encode)
    monkeypatch.setattr(training, 'decode_state', decode)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', forbidden)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: original_meter(
        policy, clocks, lambda: 1))
    monkeypatch.setattr(saved_spn.SpnSavedPanels, 'bind', staticmethod(bind))
    monkeypatch.setattr(saved_spn.SpnSavedPanels, 'panel', panel)

    root, run_id = tmp_path / 'new', f'{method}-fake'
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 f'configs/{name}', '--root', str(root), '--id', run_id]) == (
                     4 if damage else 0)
    saved = read_saved(root, run_id)
    summary = cast(dict[str, Any], saved['summary'])
    [fit] = summary['fits']
    assert fit['id'] == f'SPECK-{mode}-best' and fit['best_epoch'] == 1
    graph = summary['models'][fit['id']]
    assert graph['backstep_count'] == 0 and graph['skinny_backstep'] is False
    assert graph['table_sha256'] == table_sha and graph['structure_table'] == table_name
    assert set(summary['test']) == (set() if damage else {'SPECK'})
    assert (fit['persisted_reload'] is None) == damage
    assert reloads == ['rejected' if damage else 'accepted']
    assert opened == ['train', 'dev'] + ([] if damage else ['test'])
    assert phases == ['train', 'train', 'dev'] * 2 + ([] if damage else ['test'])
    train_batches: list[torch.Tensor] = []
    for epoch in range(1, config.epochs + 1):
        order = np.random.default_rng(np.random.SeedSequence(
            [config.shuffle_seed, 0, epoch])).permutation(config.train)
        train_batches.extend(expected['train'][i] for i in order.reshape(-1, config.batch))
    for split, batches in {'train': train_batches, 'dev': [expected['dev']] * 2,
                           'test': [] if damage else [expected['test']]}.items():
        assert all(torch.equal(a, b) for a, b in zip(actual[split], batches, strict=True))

    assert saved['source'] == app._source(spn_panels=True, raw_capacity=True)
    table_path = 'cipher_lab/representations/speck.py'
    table_source = (Path('src') / table_path).read_bytes()
    assert saved['source'][table_path] == sha256(table_source).hexdigest()
    report = (root / 'result' / run_id / 'report.md').read_text(encoding='utf-8')
    assert 'SPECK r7 capacity control' in report and 'SKINNY' not in report
    table_label = 'SPECK word' if mode == 'speck-structure' else 'generic word'
    assert 'public backstep applications: 0' in report and f'{table_label} 9-slot gather' in report
    assert ('TEST ACC / BCE: UNKNOWN' in report) == damage


def test_fake_speck_panel_and_saved_report(
        tmp_path: Path, speck_r7_manifest: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.saved_spn import SpnSavedPanels
    from cipher_lab_plugins.arx_pairs.word_capacity import render_word_capacity

    # Supply the r7 identity directly, so this catches a binder regression even on its own.
    config = parse(_recipe(WORD_CONFIG) | dict(
        source_root=R7_ROOT, source_run_id=R7_ID, source_run_sha256=R7_SHA))
    reader = SpnSavedPanels.bind(config, tmp_path / 'new', 'new')
    reuse = reader.reuse
    assert reuse['task']['rounds'] == reuse['panel_rounds'] == 7
    assert (reuse['source_run_id'], reuse['source_run_sha256']) == (R7_ID, R7_SHA)
    raw = SpnSavedPanels.bind(parse(_recipe('public-relations-speck-r7.json')),
                              tmp_path / 'raw', 'raw')
    assert reader.records == raw.records and reader.refs == raw.refs
    assert reuse['panels'] == raw.reuse['panels']
    for (split, (size, digest, rows)), (path, pin, actual_rows, metadata) in zip(
            R7_PANELS.items(), reader.refs, strict=True):
        assert (path.name, pin.bytes, pin.sha256, actual_rows) == (f'{split}-SPECK.npz', size,
                                                                digest, rows)
        assert reuse['panels'][split] == dict(root=speck_r7_manifest['root'], run_id=R7_ID,
                                             **speck_r7_manifest['panels'][split])
        assert json.loads(metadata)['run_id'] == R7_ID
    report = render_word_capacity(dict(
        status='FAILED', summary={'reuse': reuse}, run_id='new',
        run_ref='data/new/run.json', run_sha256='0' * 64,
    ))['report.md'].decode()
    assert '85,025-parameter raw baseline' in report and 'same pinned r7' in report
    assert '77.4%' in report and '29.8%' in report
    assert 'Graph: UNKNOWN' in report and 'TEST ACC / BCE: UNKNOWN' in report


@pytest.mark.parametrize('field', ['source_root', 'source_run_id', 'source_run_sha256'])
def test_fake_speck_rejects_each_r8_identity_field(field: str, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn

    def unexpected_io(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail(f'{field}: reached source I/O without rejecting the r8 identity')

    r7 = parse(_recipe(WORD_CONFIG))
    r8 = parse(_recipe('resnet-speck-r8-matched.json'))
    wrong = getattr(r8, field)
    assert wrong != getattr(r7, field)
    # Emulate native Windows path resolution so only root identity is under test.
    native_roots = {r7.source_root: tmp_path / 'r7', r8.source_root: tmp_path / 'r8'}
    monkeypatch.setattr(saved_spn, '_root', native_roots.__getitem__)
    monkeypatch.setattr(saved_spn, '_pinned', unexpected_io)
    with pytest.raises(ValueError, match='^INVALID_SPN_SOURCE$'):
        saved_spn.SpnSavedPanels.bind(replace(r7, **{field: wrong}), tmp_path / 'new', 'new')


@pytest.mark.parametrize('method', ['spn-resnet-pairs-src-v1', 'public-relations-resnet-src-v1',
                                    'public-relations-resnet-src-v2'])
def test_fake_legacy_speck_binding_unchanged(method: str, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    from cipher_lab_plugins.arx_pairs.saved_spn import SpnSavedPanels

    if method == 'spn-resnet-pairs-src-v1':
        from test_speck_resnet_pairs import SOURCE_ID, source_fixture

        config, panels = source_fixture(tmp_path, monkeypatch)
        config = cast(Config, config)
        r8 = SpnSavedPanels.bind(config, tmp_path / 'new', 'new')
        legacy = replace(config, method=method)
        result = SpnSavedPanels._bind_speck(legacy, tmp_path / 'new', 'new')
        assert result.records == r8.records == ((Path(cast(str, config.source_root)), SOURCE_ID),)
        assert result.refs == r8.refs
        assert result.reuse == r8.reuse | {'task': json.loads(json.dumps(asdict(legacy.tasks[0])))}
        assert result.reuse['source_run_sha256'] == config.source_run_sha256
        assert result.reuse['source_recipe']['tasks'][0]['rounds'] == 8
        assert result.reuse['baseline']['id'] == 'M-best'
        assert all(result.panel(split)[0] == raw for split, raw in panels.items())
        return

    manifest = request.getfixturevalue('speck_r7_manifest')
    v2 = method.endswith('-v2')
    name = 'typed-relations-speck-r7.json' if v2 else 'public-relations-speck-r7.json'
    config = parse(_recipe(name))
    result = SpnSavedPanels.bind(config, tmp_path / 'new', 'new')
    owner = dict(root=manifest['root'], run_id=R7_ID, bytes=38948, sha256=R7_SHA)
    assert result.reuse == dict(
        source_run_id=R7_ID, source_run_sha256=R7_SHA,
        source_records={'S' if v2 else 'M': owner},
        source_recipe={'S': manifest['recipe']} if v2 else manifest['recipe'],
        task=json.loads(json.dumps(asdict(config.tasks[0]))),
        panels={split: dict(root=manifest['root'], run_id=R7_ID, **info)
                for split, info in manifest['panels'].items()},
        test_previously_observed=True,
        comparison='matched A/B/C, historical source is context only, exploratory',
    )
    assert result.records == ((Path(manifest['root']), R7_ID),)
    for (split, (size, digest, rows)), (path, pin, actual_rows, _) in zip(
            R7_PANELS.items(), result.refs, strict=True):
        assert (path.name, pin.bytes, pin.sha256, actual_rows) == (f'{split}-SPECK.npz', size,
                                                                digest, rows)


def test_static_capacity_plugin_source_closure() -> None:
    from cipher_lab_plugins.arx_pairs.application import _source
    from cipher_lab_plugins.arx_pairs.word_capacity import __file__ as word_path

    source = _source(spn_panels=True, raw_capacity=True)
    assert 'cipher_lab_plugins/innovation1/layout_probe/layout.py' in source
    assert 'cipher_lab/models/dedicated/speck_resnet.py' in source
    plugin = 'cipher_lab_plugins/arx_pairs/word_capacity.py'
    digest = sha256(Path(word_path).read_bytes()).hexdigest()
    assert _source(spn_panels=True, word_capacity=True) == source | {plugin: digest}
    with pytest.raises(ValueError, match='INVALID_SOURCE_CLOSURE'):
        _source(word_capacity=True)


@pytest.mark.parametrize('mode,name,method,table_name,table_sha', SIMON_ARMS)
def test_static_simon_capacity_recipe(mode: str, name: str, method: str,
                                      table_name: str, table_sha: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn

    value = _recipe(name)
    feistel = _recipe('resnet-simon-r13-matched.json')
    assert value['method'] == value['namespace'] == method
    for field in ('source_root', 'source_run_id', 'source_run_sha256'):
        assert value[field] == feistel[field]
    for split, pin in zip(('train', 'dev', 'test'), (saved_spn.SIMON_TRAIN,
                          saved_spn.SIMON_DEV, saved_spn.SIMON_TEST), strict=True):
        assert value['panels'][split] == dict(
            root=r'G:\lxy\shared-m-cipher-nd-runs\20261122-four-task-single-pair-01',
            run_id='innovation1-four-task-single-pair-20261122-01', **asdict(pin))
    config = parse(value)
    assert config.modes == (mode,) and config.tasks == (SIMON_R13,)
    assert config.ciphers == ('SIMON',)
    assert (config.epochs, config.batch, config.eval_batch) == (10, 5000, 512)
    assert config.epochs * (config.train // config.batch) == 18_000
    assert (config.train, config.dev, config.test) == (9_000_000, 1_000_000, 262_144)
    assert (config.init_seed, config.sample_seed, config.shuffle_seed) == (
        26111741, 26111742, 26111743)
    assert (config.lr, config.device, config.wall_seconds, config.cpu_seconds) == (
        .001, 'cuda:0', 86400, 172800)
    assert (config.rss_bytes, config.output_bytes, config.cuda_bytes) == (
        8 << 30, 2 << 30, 20 << 30)
    assert config.to_dict()['panels'] == value['panels'] and 'panels' not in asdict(config)
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(value | {'epochs': 20})
    for cipher in ('SKINNY', 'SPECK', 'SIMECK'):
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse(value | {'ciphers': [cipher]})
        wrong = replace(config, ciphers=(cipher,))
        assert wrong.capacity_mode == mode
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            _ = wrong.tasks
    for key, wrong_value in (('root', 'elsewhere'), ('run_id', 'elsewhere'),
                             ('sha256', 'f' * 64), ('bytes', 123)):
        panels = value['panels'] | {'test': value['panels']['test'] | {key: wrong_value}}
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse(value | {'panels': panels})
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse(feistel | {'panels': value['panels']})


@pytest.mark.parametrize('mode,name,method,table_name,table_sha', SIMON_ARMS)
def test_fake_simon_capacity_table(mode: str, name: str, method: str, table_name: str,
                                   table_sha: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.arx_pairs import raw_capacity
    from cipher_lab_plugins.innovation1.four_single import structure_cards

    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet
    from cipher_lab.representations.card_m import generic_table

    tables = structure_cards.verified_word_tables()
    simon, generic = tables['SIMON'], generic_table('word', 64)
    assert simon[0] == (0, 1, 8, 2, 24, 27, 30, 31, 32)
    assert all(a != b for a, b in zip(simon, tables['SIMECK'], strict=True))
    expected = simon if mode == 'simon-structure' else generic
    model, _, graph = raw_capacity.assemble(mode, SIMON_R13)
    assert isinstance(model, RawCapacityResNet)
    assert torch.equal(model.get_buffer('indices'), torch.tensor(expected, dtype=torch.int64))
    assert table_sha == sha256(pack('<576q', *(i for row in expected for i in row))).hexdigest()
    assert graph['architecture'] == 'raw-capacity-resnet-v1'
    assert graph['input_view'] == f'{table_name}-9slot'
    assert graph['structure_table'] == table_name and graph['table_sha256'] == table_sha
    assert graph['head_hidden'] == raw_capacity.spec_for(mode).head_hidden == 66
    assert model.stem[0].in_channels == 27
    params = sum(p.numel() for p in model.parameters())
    assert params == graph['parameter_count'] == graph['executed_parameter_count'] == 1_072_166
    assert graph['backstep_count'] == graph['backstep_rounds'] == 0
    assert graph['skinny_backstep'] is graph['xor_after_backstep'] is False
    for wrong in (TASKS[0], SKINNY_TASK):
        with pytest.raises(ValueError, match='INVALID_RAW_CAPACITY_ARM'):
            raw_capacity.assemble(mode, wrong)
    with monkeypatch.context() as patched:
        patched.setitem(raw_capacity.HEAD_HIDDEN, mode, 67)
        with pytest.raises(ValueError, match='RAW_CAPACITY_PARAMETER_COUNT'):
            raw_capacity.assemble(mode, SIMON_R13)
    if mode == 'simon-structure':
        monkeypatch.setattr(structure_cards, 'verified_word_tables', lambda: {'SIMON': generic})
        error = 'SIMON_TABLE_IDENTITY'
    else:
        monkeypatch.setattr(raw_capacity, 'generic_table', lambda *args: simon)
        error = 'GENERIC_WORD_TABLE_IDENTITY'
    with pytest.raises(ValueError, match=f'^{error}$'):
        raw_capacity.assemble(mode, SIMON_R13)


def test_fake_simon_capacity_graphs_differ_only_by_table() -> None:
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble

    _, _, graph_a = assemble('simon-structure', SIMON_R13)
    _, _, graph_b = assemble('simon-generic-word', SIMON_R13)
    table_fields = {'mode', 'input_view', 'structure_table', 'table_sha256', 'sha256'}

    def assert_same_computation(candidate: dict[str, Any]) -> None:
        assert {k: v for k, v in graph_a.items() if k not in table_fields} == {
            k: v for k, v in candidate.items() if k not in table_fields
        }, 'SIMON capacity computation graphs differ'

    assert_same_computation(graph_b)
    reordered = dict(graph_b, suffix_kernels=graph_b['suffix_kernels'][::-1])
    with pytest.raises(AssertionError, match='SIMON capacity computation graphs differ'):
        assert_same_computation(reordered)


def test_fake_legacy_capacity_and_local_graph_identities() -> None:
    from cipher_lab_plugins.arx_pairs.config import PRESENT_TASK
    from cipher_lab_plugins.arx_pairs.local_structural import assemble as assemble_local
    from cipher_lab_plugins.arx_pairs.raw_capacity import assemble
    from cipher_lab_plugins.arx_pairs.word_capacity import assemble_word

    expected = {
        'raw': 'c86dcab59da550ba0e0de7f17387ea8ad73eab937aac23b11e8eb9fe39568d4a',
        'window': '71064ade44ea00d04ecb698fa04dad691542cdd0686d72e34def8fed8a5b64ab',
        'structure': 'eba1bbf3a55b0d44af22fca78407cc9d52be8d50e7994f5cffd68fb79c121557',
        'word': 'a487570276c9933687f97bbbb7f566cdc496331db09ec8efc763fd385edd0f00',
        'speck-structure': 'cf95d073937e33e7e8d2e01675bd421b52424bd3687bc307f5c015cae39d62fe',
    }
    for mode, digest in expected.items():
        task = TASKS[0] if mode == 'speck-structure' else SKINNY_TASK
        assert assemble(mode, task)[2]['sha256'] == digest
    assert assemble_word('capacity', TASKS[0])[2]['sha256'] == (
        '6b9a0f11a298470ee24755ae44572a97c02b1594babb90f639241d5be039edac')
    for mode, digest in (
        ('simon-structure', '4634b2c69ce4afcd77d9567e201fc29af267ee6b83ae40e717f7df726b111165'),
        ('simon-generic-word', '8b17f5bdd732fa1e55e2d3c4c04a531edb86a923f8cde7202dd43fe77f607794'),
    ):
        assert assemble(mode, SIMON_R13)[2]['sha256'] == digest
    local_digests = {
        'PRESENT': (
            'f0fcfe8cadac024c01919cf2c689362c6ef1f75fa57ff3a8bbfcc7d12d1474f3',
            '274f2e09cc563ab83303a38222b9f6de0a29f36c7e5de93f02654b619e41ce33',
            'cb35a317befe6131281e783c1cc70dc71eb3ca9cd3635811b246572906c47d0a',
        ),
        'SKINNY': (
            '0e02d1c3eef248c71296f9e682e3998d09967fb8eabef55c76ee75839e966662',
            '3e2124cf271401e7db30d92fa2f6ded2de134ae3ef95b362cc377f136a6e115e',
            '6eececc601fffc4a4027361309a330e64e81f76c424aed849a5f1f4af115ac56',
        ),
    }
    for task in (PRESENT_TASK, SKINNY_TASK):
        for mode, digest in zip(('legacy', 'structural', 'miswired'), local_digests[task.cipher],
                                strict=True):
            assert assemble_local(mode, task)[2]['sha256'] == digest


@pytest.mark.parametrize('mode,name,method,table_name,table_sha', SIMON_ARMS)
@pytest.mark.parametrize('damage', [False, True])
def test_fake_simon_capacity_lifecycle(mode: str, name: str, method: str, table_name: str,
                                       table_sha: str, damage: bool, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    from collections.abc import Callable

    import numpy as np
    import test_spn_resnet_pairs
    import torch
    from cipher_lab_plugins.arx_pairs import application, raw_capacity, saved_spn, training
    from cipher_lab_plugins.innovation1.checkpoint import canonical
    from test_feistel_resnet_pairs import source_fixture

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    from cipher_lab.representations import input as input_repr

    def split_panel(rows: int, split: str, meta: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
        # Disjoint byte ranges keep equal-sized DEV and TEST batches distinguishable.
        offset = {'train': 0, 'dev': 64, 'test': 128}[split]
        ciphertext = (np.arange(rows * 16, dtype=np.uint8) + offset).reshape(rows, 1, 2, 8)
        labels = np.tile(np.array([[0], [1]], dtype=np.uint8), (rows // 2, 1))
        digest = sha256(canonical([meta['namespace'], split, 0, rows]).encode('ascii'))
        digest.update(ciphertext)
        digest.update(labels)
        meta = dict(meta, digest=digest.hexdigest())
        fields: dict[str, Any] = dict(
            ciphertext=ciphertext, labels=labels,
            metadata=np.frombuffer(canonical(meta).encode(), dtype=np.uint8),
        )
        if split == 'test':
            fields['logits'] = np.array(['OPAQUE OLD LOGITS NEVER OPEN'])
        stream = BytesIO()
        np.savez(stream, **fields)
        return stream.getvalue(), meta

    # Reuse Feistel's owner records and pin generation with this test's panel bytes.
    with monkeypatch.context() as fixture_patch:
        fixture_patch.setattr(test_spn_resnet_pairs, 'artificial_panel', split_panel)
        legacy, panels = source_fixture(tmp_path, monkeypatch)
    recipe = parse(_recipe(name))
    config = replace(recipe, device='cpu', train=4, dev=2, test=2, batch=2, eval_batch=2,
                     epochs=2, source_root=legacy.source_root,
                     source_run_sha256=legacy.source_run_sha256)
    monkeypatch.setattr(saved_spn, 'M_ROOT', legacy.source_root)
    monkeypatch.setattr(saved_spn, 'SIMON_PANEL_ROOT', str(tmp_path / 'A'), raising=False)
    root, run_id = tmp_path / 'new', f'{method}-fake'
    baseline = saved_spn.SpnSavedPanels.bind(legacy, root, run_id)
    assert saved_spn.SpnSavedPanels.bind(config, root, run_id).refs == baseline.refs
    expected: dict[str, torch.Tensor] = {}
    ciphertext_bytes: dict[str, bytes] = {}
    for split, raw in panels.items():
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            pairs = data['ciphertext'][:, 0]
            ciphertext_bytes[split] = pairs.tobytes()
        expected[split] = torch.tensor([
            [[(int(v) >> shift) & 1 for v in c for shift in range(7, -1, -1)]
             for c in pair] for pair in pairs], dtype=torch.float32).unsqueeze(1)
    for left, right in (('dev', 'test'), ('train', 'dev'), ('train', 'test')):
        assert not torch.equal(expected[left], expected[right]), f'{left} and {right} match'
        assert ciphertext_bytes[left] != ciphertext_bytes[right]

    original_pinned = getattr(saved_spn, '_pinned')
    original_decode = getattr(training, 'decode_state')
    original_encode = getattr(training, 'encode')
    original_meter = execution.Meter
    observed: dict[str, list[torch.Tensor]] = {split: [] for split in panels}
    trace: list[str] = []
    model: torch.nn.Module

    def pinned(path: Path, *args: Any) -> Any:
        trace.append(path.name)
        return original_pinned(path, *args)

    def observe(bits: torch.Tensor) -> torch.Tensor:
        split = ('train' if model.training else
                 'dev' if next(model.parameters()).requires_grad else 'test')
        trace.append(split)
        observed[split].append(bits.detach().clone())
        return torch.zeros(len(bits), 1)

    def initialize(factory: Callable[[], torch.nn.Module], seed: int) -> torch.nn.Module:
        nonlocal model
        assert seed == config.init_seed
        model = factory()
        monkeypatch.setattr(model, 'forward', observe)
        return model

    def step(net: torch.nn.Module, bits: torch.Tensor, labels: torch.Tensor, task: object,
             opt: object, meter: execution.Meter, *, device: str,
             forward: Callable[[torch.Tensor], torch.Tensor]) -> float:
        assert net is model and device == 'cpu' and task == SIMON_R13
        net.train()
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(bits))
        forward(bits)
        meter.complete('forward_rows', len(bits))
        meter.complete('optimizer_updates', 1)
        return .7

    def encode(meta: dict[str, Any], state: dict[str, torch.Tensor]) -> bytes:
        if damage:
            state = dict(state, indices=state['indices'].roll(1, dims=1))
        return bytes(original_encode(meta, state))

    def decode(raw: bytes, *args: Any) -> Any:
        assert args[-1] == {'indices'}
        try:
            state = original_decode(raw, *args)
        except ValueError as error:
            assert str(error) == 'CHECKPOINT_INVALID'
            trace.append('rejected')
            raise
        trace.append('accepted')
        return state

    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail('unexpected backstep, CUDA request or real sampling')

    def parse_fixture(value: object) -> Config:
        assert parse(value) == recipe
        return config

    for owner in (raw_capacity, training, input_repr):
        monkeypatch.setattr(owner, 'public_backstep', forbidden)
    monkeypatch.setattr(application, 'parse', parse_fixture)
    monkeypatch.setattr(raw_capacity, 'initialized_network', initialize)
    monkeypatch.setattr(training, 'sample_pairs', forbidden)
    monkeypatch.setattr(training, 'make_optimizer', lambda net, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(training, 'train_step', step)
    monkeypatch.setattr(training, 'encode', encode)
    monkeypatch.setattr(training, 'decode_state', decode)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', forbidden)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: original_meter(
        policy, clocks, lambda: 1))
    monkeypatch.setattr(saved_spn, '_pinned', pinned)
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 f'configs/{name}', '--root', str(root), '--id', run_id]) == (4 if damage else 0)
    saved = read_saved(root, run_id)
    summary = cast(dict[str, Any], saved['summary'])
    [fit] = summary['fits']
    assert fit['id'] == f'SIMON-{mode}-best' and fit['best_epoch'] == 1
    graph = summary['models'][fit['id']]
    assert graph['backstep_count'] == 0 and graph['skinny_backstep'] is False
    assert graph['table_sha256'] == table_sha
    assert set(summary['test']) == (set() if damage else {'SIMON'})
    assert (fit['persisted_reload'] is None) == damage
    assert trace == (['run.json', 'run.json', 'train-SIMON.npz', 'dev-SIMON.npz']
                     + ['train', 'train', 'dev'] * 2
                     + (['rejected'] if damage else ['accepted', 'test-SIMON.npz', 'test']))
    train_batches: list[torch.Tensor] = []
    for epoch in range(1, config.epochs + 1):
        order = np.random.default_rng(np.random.SeedSequence(
            [config.shuffle_seed, 0, epoch])).permutation(config.train)
        train_batches.extend(expected['train'][i] for i in order.reshape(-1, config.batch))
    assert {split: len(batches) for split, batches in observed.items()} == {
        'train': 4, 'dev': 2, 'test': 0 if damage else 1,
    }
    for split, batches in {'train': train_batches, 'dev': [expected['dev']] * 2,
                           'test': [] if damage else [expected['test']]}.items():
        for index, (actual, reference) in enumerate(zip(observed[split], batches, strict=True)):
            assert torch.equal(actual, reference), f'{split} batch {index} differs from source NPZ'
    assert saved['source'] == application._source(spn_panels=True, raw_capacity=True)
    for folder, table_source in (
            ('plugins', 'cipher_lab_plugins/innovation1/four_single/structure_cards.py'),
            ('src', 'cipher_lab/representations/card_m.py')):
        digest = sha256(Path(folder, table_source).read_bytes()).hexdigest()
        assert saved['source'][table_source] == digest
    report = (root / 'result' / run_id / 'report.md').read_text(encoding='utf-8')
    assert 'SIMON r13 capacity control' in report and 'SKINNY' not in report
    assert 'public backstep applications: 0' in report and f'{table_name}-9slot' in report
    assert ('TEST ACC / BCE: UNKNOWN' in report) == damage
