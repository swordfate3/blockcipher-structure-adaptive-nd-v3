"""Static recipes, metadata-only networks and artificial saved panels only."""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
import torch
from cipher_lab_plugins.arx_pairs import application, saved_spn, training
from cipher_lab_plugins.arx_pairs import raw_capacity as raw
from cipher_lab_plugins.arx_pairs.config import PRESENT_TASK, SKINNY_TASK, parse
from cipher_lab_plugins.innovation1.checkpoint import canonical
from cipher_lab_plugins.innovation1.checkpoint import encode as checkpoint_encode
from cipher_lab_plugins.innovation1.layout_probe import layout
from cipher_lab_plugins.innovation1.present_neighborhood import layout as present
from test_raw_capacity_pairs import fake_layers as fake_layers
from test_spn_resnet_pairs import source_fixture

import cipher_lab.execution as execution
from cipher_lab.artifacts import read_saved
from cipher_lab.cli import main
from cipher_lab.representations.card_m import generic_table

ARMS = {
    'skinny-row': (SKINNY_TASK, present.DEFAULT_SHA256),
    'skinny-column': (SKINNY_TASK, raw.SKINNY_COLUMN_SHA256),
    'present-row': (PRESENT_TASK, present.DEFAULT_SHA256),
    'present-permutation': (PRESENT_TASK, present.STRUCTURE_SHA256),
}


def path(mode: str) -> Path:
    return Path(f'configs/spn-pairs/spn-pair-{mode}.json')


def test_static_top_level_snapshot() -> None:
    from test_capacity_controls import test_static_legacy_config_identities

    test_static_legacy_config_identities()


@pytest.mark.parametrize('mode', ARMS)
def test_static_fixed_identity(mode: str) -> None:
    task, _ = ARMS[mode]
    recipe = json.loads(path(mode).read_text())
    config = parse(recipe)
    assert config.method == config.namespace == f'spn-pair-{mode}-src-v1'
    assert config.tasks == (task,) and config.modes == (mode,)
    assert (config.train, config.dev, config.test) == (9000000, 1000000, 262144)
    assert (config.init_seed, config.sample_seed, config.shuffle_seed) == (26121341, 26111742,
                                                                          26121343)
    assert (config.epochs, config.batch, config.eval_batch, config.lr) == (20, 5000, 512, .001)
    assert config.wall_seconds == 10200 and config.device == 'cuda:0'
    assert (config.source_root, config.source_run_id, config.source_run_sha256) == (
        saved_spn.M_ROOT, saved_spn.M_ID, saved_spn.M_PIN.sha256)
    for key, value in recipe.items():
        invalid = (['PRESENT' if task == SKINNY_TASK else 'SKINNY'] if key == 'ciphers'
                   else '0'*64 if key == 'source_run_sha256' else value+'x'
                   if isinstance(value, str) else value+1)
        for bad in (dict(recipe, **{key: invalid}), {k: v for k, v in recipe.items() if k != key}):
            with pytest.raises(ValueError):
                parse(bad)
    with pytest.raises(ValueError):
        parse(dict(recipe, lea_rounds=None))
    assert application.main(['check', '--config', str(path(mode))]) == 0


@pytest.mark.parametrize('mode', ARMS)
@pytest.mark.usefixtures('fake_layers')
def test_fake_isomorphism(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    task, digest = ARMS[mode]
    model, forward, graph = raw.assemble(mode, task)
    assert graph['table_sha256'] == digest and graph['mode'] == mode
    assert graph['parameter_count'] == graph['executed_parameter_count'] == 1072166
    assert graph['head_hidden'] == 66 and len(graph['suffix_kernels']) == 5
    assert graph['backstep_rounds'] == (8 if task == SKINNY_TASK else 0)
    assert graph['sha256'] == sha256(canonical(
        {k: v for k, v in graph.items() if k != 'sha256'}).encode()).hexdigest()
    table = cast(torch.Tensor, model.indices).tolist()
    assert sum(row.count(64) for row in table) == 116
    q = list(range(65))
    if mode == 'skinny-column':
        q[:64] = [i % 16 // 4 * 16 + i // 16 * 4 + i % 4 for i in range(64)]
    elif mode == 'present-permutation':
        q[:63] = [16*i % 63 for i in range(63)]
    for i, row in enumerate(generic_table('nibble')):
        assert table[q[i]] == [q[j] for j in row] and table[i][4] == i
    calls: list[tuple[int, int]] = []

    def transform(bits: torch.Tensor, rounds: int, *, pair_count: int) -> torch.Tensor:
        calls.append((rounds, pair_count))
        return 1-bits

    monkeypatch.setattr(raw, 'public_backstep', transform)
    monkeypatch.setattr(model, 'forward', lambda x: x)
    bits = torch.zeros(2, 1, 2, 64)
    assert torch.equal(forward(bits), 1-bits if task == SKINNY_TASK else bits)
    assert calls == ([(8, 1)] if task == SKINNY_TASK else [])
    with pytest.raises(ValueError):
        raw.assemble(mode, PRESENT_TASK if task == SKINNY_TASK else SKINNY_TASK)
    monkeypatch.setattr(raw, 'generic_table', lambda kind: generic_table('local'))
    with pytest.raises(ValueError):
        raw.assemble(mode, task)


@pytest.mark.usefixtures('fake_layers')
def test_fake_swapped_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(present, 'remap', lambda table: table)
    monkeypatch.setattr(layout, 'nibble_indices', lambda _: torch.tensor(generic_table('nibble')))
    for mode in ('present-permutation', 'skinny-column'):
        with pytest.raises(ValueError):
            raw.assemble(mode, ARMS[mode][0])


@pytest.mark.parametrize('mode', ARMS)
@pytest.mark.parametrize('damage', [False, True])
def test_fake_cli(mode: str, damage: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    task, digest = ARMS[mode]
    recipe = parse(json.loads(path(mode).read_text()))
    legacy, _ = source_fixture(tmp_path, monkeypatch, task.cipher)
    config = replace(recipe, device='cpu', train=4, dev=2, test=2, batch=2, eval_batch=2,
                     epochs=2, source_root=legacy.source_root,
                     source_run_sha256=legacy.source_run_sha256)
    monkeypatch.setattr(saved_spn, 'M_ROOT', legacy.source_root)
    root, run_id = tmp_path/'new', config.method+'-fake'
    bind = saved_spn.SpnSavedPanels.bind
    bound = bind(config, root, run_id)
    assert bound.refs == bind(legacy, root, run_id).refs
    owners = [bound.reuse['panels'][s]['run_id'] for s in ('train', 'dev', 'test')]
    pool = saved_spn.K_ID if task == SKINNY_TASK else saved_spn.A_ID
    assert owners == [pool, pool, saved_spn.A_ID]
    with pytest.raises(ValueError):
        bind(replace(config, ciphers=('SKINNY' if task == PRESENT_TASK else 'PRESENT',)),
             root, run_id)
    with pytest.raises(ValueError):
        bind(replace(config, source_run_sha256='0'*64), root, run_id)
    events: list[str] = []
    original_panel = saved_spn.SpnSavedPanels.panel
    meter_type = execution.Meter

    def panel(self: saved_spn.SpnSavedPanels, split: str) -> Any:
        events.append(split)
        return original_panel(self, split)

    class Fake(torch.nn.Module):
        def __init__(self, spec: Any, *, channels_in: int, table: Any) -> None:
            super().__init__()
            assert channels_in == 27 and spec.channels == 96
            self.weight = torch.nn.Parameter(torch.zeros(1072166))
            self.register_buffer('indices', torch.tensor(table))

        def forward(self, bits: torch.Tensor) -> torch.Tensor:
            return torch.zeros(len(bits), 1)

    def step(net: Any, bits: Any, labels: Any, current: Any, opt: Any, meter: Any,
             **kwargs: Any) -> float:
        assert current == task
        kwargs['forward'](bits)
        for key, count in [('optimizer_updates', 1), ('forward_rows', len(bits))]:
            meter.reserve(key, count)
            meter.complete(key, count)
        return .7

    def encode(meta: Any, state: Any) -> bytes:
        if damage:
            state = dict(state, indices=state['indices'].roll(1, 1))
        return checkpoint_encode(meta, state)

    def forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        pytest.fail('unexpected sampling or device access')

    monkeypatch.setattr(application, 'parse', lambda value: config if parse(value) == recipe
                        else forbidden())
    monkeypatch.setattr(saved_spn.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(raw, 'RawCapacityResNet', Fake)
    monkeypatch.setattr(raw, 'initialized_network', lambda factory, seed: factory())
    monkeypatch.setattr(raw, 'public_backstep', lambda x, *a, **kw: x)
    monkeypatch.setattr(training, 'sample_pairs', forbidden)
    monkeypatch.setattr(training, 'make_optimizer', lambda net, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(training, 'train_step', step)
    monkeypatch.setattr(training, 'encode', encode)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', forbidden)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: meter_type(
        policy, clocks, lambda: 1))
    assert main(['run', '--plugin', application.__name__, '--config', str(path(mode)),
                 '--root', str(root), '--id', run_id]) == (4 if damage else 0)
    saved = cast(dict[str, Any], read_saved(root, run_id))
    summary = saved['summary']
    [fit] = summary['fits']
    assert fit['best_epoch'] == 1 and len(fit['curves']) == 2
    assert (fit['persisted_reload'] is None) == damage
    assert events == (['train', 'dev'] if damage else ['train', 'dev', 'test'])
    assert set(summary['test']) == (set() if damage else {task.cipher})
    graph = summary['models'][fit['id']]
    assert graph['table_sha256'] == digest and graph['sha256'] == fit['graph_sha256']
    report = (root/'result'/run_id/'report.md').read_text(encoding='utf-8')
    assert f'{task.cipher} r{task.rounds}' in report and 'Pipeline: UNKNOWN' not in report
    assert ('TEST ACC / BCE: UNKNOWN' in report) == damage
    assert ('SKINNY' in report) == (task == SKINNY_TASK)
    for provider in ('layout_probe/layout', 'present_neighborhood/layout'):
        name = f'cipher_lab_plugins/innovation1/{provider}.py'
        assert saved['source'][name] == sha256(Path('plugins', name).read_bytes()).hexdigest()
    if not damage:
        original = fit.pop('graph_sha256')
        for missing in (True, False):
            if not missing:
                fit['graph_sha256'] = '0'*64
            reports = raw.render_raw_capacity(saved)
            for name in ('report.md', 'index.html'):
                assert b'Pipeline: UNKNOWN' in reports[name]
                assert b'Persisted selected epoch: UNKNOWN' in reports[name]
                assert b'TEST ACC / BCE: UNKNOWN' in reports[name]
        fit['graph_sha256'] = original
    graph['table_sha256'] = '0'*64
    assert b'Pipeline: UNKNOWN' in raw.render_raw_capacity(saved)['report.md']
