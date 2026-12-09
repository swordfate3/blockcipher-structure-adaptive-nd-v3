"""Named fake and static tests for the finite local structural entry."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn
from zipfile import ZipFile

import numpy as np
import pytest

METHOD = 'local-structural-spn-src-v1'
PLUGIN = 'cipher_lab_plugins.arx_pairs.application'
MODES = ('legacy', 'structural', 'miswired')
CASES = [('PRESENT', 7, 0xD00000, 1), ('SKINNY', 8, 0x2000, 3)]


def _file(cipher: str, rounds: int) -> Path:
    return Path(f'configs/local-structural-{cipher.lower()}-r{rounds}.json')


@pytest.mark.parametrize(('cipher', 'rounds', 'difference', 'domain'), CASES)
def test_fixed_config(cipher: str, rounds: int, difference: int, domain: int) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse

    value = json.loads(_file(cipher, rounds).read_bytes())
    config = parse(value)
    assert config.method == config.namespace == METHOD and config.modes == MODES
    assert config.ciphers == (cipher,) and len(config.tasks) == 1
    task = config.tasks[0]
    assert (task.rounds, task.difference, task.word_bits) == (rounds, (0, difference), 32)
    assert (config.train, config.dev, config.test) == (9_000_000, 1_000_000, 262144)
    assert (config.epochs, config.batch, config.eval_batch) == (20, 5000, 512)
    assert (config.init_seed, config.sample_seed, config.shuffle_seed) == (
        26111741, 26111742, 26111743)
    assert (config.wall_seconds, config.cpu_seconds) == (86400, 172800)
    for changes in (dict(ciphers=['PRESENT', 'SKINNY']), dict(ciphers=['SPECK']), dict(epochs=10),
                    dict(device='cpu'), dict(init_seed=26111742), dict(lea_rounds=None),
                    dict(test=2), dict(wall_seconds=28800), dict(batch=4096), dict(retry=1)):
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse(value | changes)
    for name in value:
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            parse({k: v for k, v in value.items() if k != name})


def test_explicit_source_closure() -> None:
    from cipher_lab_plugins.arx_pairs import application

    baseline = application._source(spn_panels=True)
    local = application._source(spn_panels=True, local_structural=True)
    assert set(local) - set(baseline) == {
        f'cipher_lab_plugins/arx_pairs/{name}.py'
        for name in ('local_structural', 'structural_report')}
    assert {name: local[name] for name in baseline} == baseline
    for prefix in ('cipher_lab/models/local_structural.py',
                   'cipher_lab/representations/structural_layout.py',
                   'cipher_lab/representations/public_views.py',
                   'cipher_lab_plugins/arx_pairs/local_structural.py',
                   'cipher_lab_plugins/arx_pairs/structural_report.py',
                   'cipher_lab_plugins/innovation1/four_single/interleave_runtime.py'):
        base = Path('src') if prefix.startswith('cipher_lab/') else Path('plugins')
        assert local[prefix] == sha256((base / prefix).read_bytes()).hexdigest()


def test_saved_partial_and_decimal() -> None:
    from cipher_lab_plugins.arx_pairs.structural_report import (
        capability_screen,
        render_local_structural,
    )

    legacy, structural = dict(accuracy=.605, bce=.6), dict(accuracy=.600, bce=.605)
    for cipher, threshold in [('PRESENT', .555287475586), ('SKINNY', .556752319336)]:
        at_floor = dict(accuracy=threshold)
        assert capability_screen(cipher, at_floor, legacy, structural)['overall'] == 'PASS'
        assert capability_screen(cipher, dict(accuracy=threshold - 1e-13), legacy,
                                 structural)['overall'] == 'FAIL'
        assert capability_screen(cipher, dict(accuracy=threshold), legacy,
                                 structural | dict(accuracy=.599999999999))['overall'] == 'FAIL'
        assert capability_screen(cipher, dict(accuracy=threshold), legacy,
                                 structural | dict(bce=.605000000001))['overall'] == 'FAIL'
    saved: dict[str, Any] = dict(run_id=METHOD + '-present-from-path', status='RUNNING')
    partial = render_local_structural(saved)
    markdown = partial['report.md'].decode()
    assert 'UNKNOWN' in markdown and 'PRESENT' not in markdown
    assert 'PASS' not in markdown
    assert set(partial) == {'report.md', 'index.html', 'source.json'}


@pytest.mark.parametrize('status', ['RUNNING', 'SUCCEEDED'])
def test_saved_partial_provisional_epoch_is_not_selected(status: str) -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    from cipher_lab_plugins.arx_pairs.structural_report import render_local_structural

    config = parse(json.loads(_file('PRESENT', 7).read_bytes()))
    slot = 'PRESENT-legacy-best'
    fit = dict(id=slot, mode='legacy', best_epoch=1, best_bce=.68,
               ref=f'model/{slot}.pt', sha256='a'*64, persisted_reload=None,
               curves=[dict(epoch=1, train=dict(completed=1800, loss_sum=1260., unknown_losses=0),
                            dev=dict(groups=1_000_000, accuracy=.55, bce=.68))])
    saved = dict(status=status, recipe=json.loads(json.dumps(config.to_dict())),
                 summary=dict(method=METHOD, fits=[fit],
                              models={slot: dict(parameter_count=1087509)}))
    markdown = render_local_structural(saved)['report.md'].decode()
    assert 'Task: PRESENT' in markdown
    assert '| L `legacy` | 1087509 | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |' in markdown
    evidence = json.loads(markdown.split('```json\n', 1)[1].split('\n```', 1)[0])
    assert evidence['summary']['fits'] == [fit]


class Forbidden(BaseException):
    pass


def _forbidden(*args: Any, **kwargs: Any) -> NoReturn:
    raise Forbidden('unexpected scientific path')


@pytest.mark.parametrize(('cipher', 'rounds', 'difference', 'domain', 'fault'), [
    (*case, '') for case in CASES] + [(*CASES[0], fault) for fault in (
        'L-checkpoint', 'B-checkpoint', 'C-live', 'fit-wall', 'fit-cpu', 'task-wall', 'source')])
def test_fake_cli_bound_reload_and_late_test(cipher: str, rounds: int, difference: int,
                                            domain: int, fault: str, tmp_path: Path,
                                            monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import local_structural as assembly
    from cipher_lab_plugins.arx_pairs import saved_spn as spn
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.arx_pairs.config import parse
    from cipher_lab_plugins.innovation1 import resources
    from cipher_lab_plugins.innovation1.checkpoint import canonical
    from cipher_lab_plugins.innovation1.four_single.models import FIXED_BUFFERS
    from test_spn_resnet_pairs import source_fixture

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import RunStore, read_saved
    from cipher_lab.cli import main
    from cipher_lab.models.local_structural import FIXED_STRUCTURAL_BUFFERS
    from cipher_lab.representations.tasks import public_features

    old_config, raw_panels = source_fixture(tmp_path, monkeypatch, cipher)
    config = replace(parse(json.loads(_file(cipher, rounds).read_bytes())),
                     source_root=old_config.source_root,
                     source_run_sha256=old_config.source_run_sha256,
                     train=4, dev=2, test=2, epochs=3, batch=2, eval_batch=2, device='cpu')
    monkeypatch.setattr(spn, 'M_ROOT', config.source_root)
    events: list[tuple[str, ...]] = []
    models: list[Fake] = []
    loads: list[str] = []
    seeds: list[int] = []
    domains: list[list[int]] = []
    orders: dict[str, list[list[int]]] = {}
    rates: dict[str, list[float]] = {}
    clock = [0., 0.]
    metas: list[dict[str, Any]] = []
    destination, run_id = tmp_path / 'new', METHOD + '-fake'

    class Fake(torch.nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode
            self.steps = 0
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.fixed = (FIXED_BUFFERS | {'present_structure'} if mode == 'legacy'
                          else FIXED_STRUCTURAL_BUFFERS)
            for i, name in enumerate(sorted(self.fixed)):
                pieces = name.split('.')
                parent: Any = self
                for part in pieces[:-1]:
                    if not hasattr(parent, part):
                        parent.add_module(part, torch.nn.Module())
                    parent = getattr(parent, part)
                parent.register_buffer(pieces[-1], torch.tensor([i + 1]))
            self.original = self.state_dict(keep_vars=True)
            models.append(self)
            events.append(('init', mode))
            if mode == 'legacy' and fault in ('fit-wall', 'fit-cpu'):
                clock[fault == 'fit-cpu'] = 57600. if fault == 'fit-cpu' else 28800.

        def forward(self, bits: Any, *public: Any, **kwargs: Any) -> Any:
            assert bits.shape == (2, 1, 2, 64) and bits.dtype == torch.float32
            if self.mode == 'legacy':
                assert len(public) == 1 and public[0].tolist() == torch.tensor(
                    public_features(cipher)).tolist()
                assert kwargs == {'rounds': rounds}
            else:
                assert public == () and kwargs == {}
            split = 'train' if self.training else 'test' if not self.weight.requires_grad else 'dev'
            events.append(('forward', self.mode, split))
            # Lowest BCE at epoch 2, tied again at epoch 3. TEST is deliberately 50%.
            strength = 0. if split == 'test' else (1. if self.steps <= 2 else 2.)
            return torch.tensor([[-strength], [strength]], dtype=torch.float32)

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign and self is models[len(loads)]
            assert set(state) == set(self.original) and state['weight'].item() == 4
            assert self.weight.item() == 6
            result = super().load_state_dict(state, strict=strict, assign=assign)
            assert all(self.state_dict(keep_vars=True)[key] is value
                       for key, value in self.original.items())
            loads.append(self.mode)
            return result

    def legacy(recipe: Any, slot: str) -> str:
        assert recipe is getattr(assembly, 'ARCHITECTURE') and recipe.seeds.init == config.init_seed
        assert slot == 'M-best'
        return 'old-constructed-backbone'

    def wrap(shared: str) -> Fake:
        assert shared == 'old-constructed-backbone'
        return Fake('legacy')

    def step(model: Fake, x: Any, y: Any, task: Any, opt: Any, meter: Any, *,
             device: str, forward: Any) -> float:
        assert (device, task, opt.model, y.shape) == ('cpu', config.tasks[0], model, (2, 1))
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(x))
        model.train()
        forward(x)
        observed = np.packbits(x.numpy().astype(np.uint8).reshape(2, 2, 64), axis=-1)
        orders.setdefault(model.mode, []).append((observed[:, 0, 0] // 16).tolist())
        rates.setdefault(model.mode, []).append(opt.param_groups[0]['lr'])
        model.steps += 1
        with torch.no_grad():
            model.weight.fill_(model.steps)
            if fault == 'C-live' and model.mode == 'miswired':
                model.original['structure_indices'].add_(1)
        meter.complete('optimizer_updates', 1)
        meter.complete('forward_rows', len(x))
        return .7

    claim_original, pinned_original = RunStore.claim, getattr(spn, '_pinned')
    panel_original, zip_open_original = spn.SpnSavedPanels.panel, ZipFile.open
    encode_original, decode_original = getattr(tr, 'encode'), getattr(tr, 'decode_state')
    meter_type = execution.Meter

    def pinned(path: Path, *args: Any) -> Any:
        events.append(('open', path.name, path.parents[2 if path.name == 'run.json' else 3].name))
        return pinned_original(path, *args)

    def claim(root: Path, id_: str, **kwargs: Any) -> RunStore:
        assert events == [('open', 'run.json', owner) for owner in (
            ['M', 'A', 'K'] if cipher == 'SKINNY' else ['M', 'A'])]
        assert kwargs['model_slots'] == tuple(f'{cipher}-{mode}-best' for mode in MODES)
        events.append(('claim',))
        return claim_original(root, id_, **kwargs)

    def panel(reader: Any, split: str) -> Any:
        events.append(('panel', split))
        if split == 'test':
            assert loads == list(MODES)
            assert all(not model.training and not model.weight.requires_grad for model in models)
            # Between arms/TEST, only the overall task budget remains active.
            clock[0] = 86400. if fault == 'task-wall' else 28801.
        return panel_original(reader, split)

    def zip_open(archive: ZipFile, member: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(member, 'filename', member) == 'logits.npy':
            _forbidden()
        return zip_open_original(archive, member, *args, **kwargs)

    def encode(meta: dict[str, Any], state: Any) -> bytes:
        metas.append(meta)
        if (meta['mode'] == 'legacy' and fault == 'L-checkpoint'
                or meta['mode'] == 'structural' and fault == 'B-checkpoint'):
            state = dict(state)
            target = 'present_structure' if meta['mode'] == 'legacy' else 'view_sbox'
            state[target] = state[target] + 1
        return bytes(encode_original(meta, state))

    def decode(raw: bytes, expected: Any, template: Any, fixed: Any) -> Any:
        model = models[len(loads)]
        meta = expected()
        assert meta['mode'] == model.mode and meta['epoch'] == 2
        assert set(fixed) == model.fixed and set(template) == set(model.original)
        for key, value in template.items():
            original = model.original[key]
            assert value.shape == original.shape and value.dtype == original.dtype
            if key in fixed:
                assert value.device.type == 'cpu' and value.data_ptr() != original.data_ptr()
                assert torch.equal(value, original)
            else:
                assert value.device.type == 'meta'
        return decode_original(raw, expected, template, fixed)

    source = app._source(spn_panels=True, local_structural=True)

    def source_check(**kwargs: Any) -> dict[str, str]:
        assert kwargs == dict(spn_panels=True, local_structural=True)
        return source | ({'changed.py': 'f'*64} if fault == 'source' and models else {})

    def seed(values: list[int]) -> int:
        domains.append(values)
        return values[-1]

    def initialize(factory: Any, seed: int) -> Any:
        seeds.append(seed)
        return factory()

    monkeypatch.setattr(assembly, 'construct', legacy)
    monkeypatch.setattr(assembly, 'StructureCardM', wrap)
    monkeypatch.setattr(assembly, 'LocalStructural',
                        lambda layout: Fake('miswired' if layout.miswired else 'structural'))
    monkeypatch.setattr(assembly, '_parameter_count', lambda model: (
        1087509 if model.mode == 'legacy' else 1103841))
    monkeypatch.setattr(assembly, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)], model=model))
    for name in ('WordResNet', 'sample_pairs', 'public_backstep', 'card_layout'):
        monkeypatch.setattr(tr, name, _forbidden)
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'encode', encode)
    monkeypatch.setattr(tr, 'decode_state', decode)
    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(np.random, 'default_rng', lambda epoch: SimpleNamespace(
        permutation=lambda a: a[[2, 0, 3, 1] if epoch == 1 else [1, 3, 0, 2]]))
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', _forbidden)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: meter_type(
        policy, execution.Clocks(wall=lambda: clock[0], cpu=lambda: clock[1],
                                 utc=lambda: datetime.now(UTC)), lambda: 1))
    monkeypatch.setattr(resources, 'production_rss_bytes', _forbidden)
    monkeypatch.setattr(spn, '_pinned', pinned)
    monkeypatch.setattr(ZipFile, 'open', zip_open)
    monkeypatch.setattr(RunStore, 'claim', claim)
    monkeypatch.setattr(spn.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(app, '_source', source_check)
    monkeypatch.setattr(app, 'parse', lambda value: config if parse(value).method == METHOD else
                        pytest.fail('formal config rejected'))
    args = ['run', '--plugin', PLUGIN, '--config', str(_file(cipher, rounds)),
            '--root', str(destination), '--id', run_id]
    stopped = {'fit-wall': 'ARM_WALL_LIMIT', 'fit-cpu': 'ARM_CPU_LIMIT', 'task-wall': 'WALL_LIMIT'}
    assert main(args) == (3 if fault in stopped else 4 if fault else 0)
    saved: Any = read_saved(destination, run_id)
    summary = saved['summary']
    report = destination / 'result' / run_id
    assert saved['policy']['optimizer_updates'] == 18 and saved['policy']['forward_rows'] == 60
    assert saved['policy']['real_blocks'] == saved['policy']['null_words'] == 0
    if fault:
        assert not summary['test']
        assert (('panel', 'test') in events) == (fault == 'task-wall')
        expected_loads = {'B-checkpoint': ['legacy'], 'C-live': ['legacy', 'structural'],
                          'task-wall': list(MODES)}
        assert loads == expected_loads.get(fault, [])
        assert saved['status'] == ('STOPPED' if fault in stopped else 'FAILED')
        if fault in stopped:
            assert summary['reason'] == stopped[fault]
        assert 'UNKNOWN' in (report / 'report.md').read_text()
        return
    assert seeds == [26111741] * 3
    assert domains == [[26111743, domain, epoch] for epoch in (1, 2, 3)] * 3
    assert orders == {mode: [[2, 0], [3, 1], [1, 3], [0, 2], [1, 3], [0, 2]] for mode in MODES}
    assert all(schedule[0] == .001 and schedule[-1] == .0001 for schedule in rates.values())
    assert loads == list(MODES) and saved['status'] == 'SUCCEEDED'
    assert [event for event in events if event[0] == 'forward'] == [
        ('forward', mode, split) for mode in MODES for split in ('train', 'train', 'dev') * 3
    ] + [('forward', mode, 'test') for mode in MODES]
    assert [e[-1] for e in events if e[0] == 'open' and e[1].endswith('.npz')] == (
        ['K', 'K', 'A'] if cipher == 'SKINNY' else ['A']*3)
    assert set(summary['reuse']) == {'source_run_id', 'source_run_sha256', 'source_records',
                                    'task', 'panels', 'test_previously_observed', 'comparison'}
    graphs = summary['models']
    assert [fit['mode'] for fit in summary['fits']] == list(MODES)
    for fit, model in zip(summary['fits'], models, strict=True):
        graph = dict(graphs[fit['id']])
        digest = graph.pop('sha256')
        assert fit['graph_sha256'] == digest == sha256(canonical(graph).encode()).hexdigest()
        assert set(graph['fixed_buffers']) == model.fixed
        assert set(graph['mutable_state']) == {'weight'}
        first = sorted(model.fixed)[0]
        assert graph['fixed_buffers'][first] == dict(shape=[1], dtype='torch.int64')
        assert [curve['dev']['groups'] for curve in fit['curves']] == [2]*3
        assert fit['best_epoch'] == 2 and fit['best_bce'] == fit['curves'][1]['dev']['bce']
        assert fit['persisted_reload'] == dict(ref=fit['ref'], sha256=fit['sha256'], epoch=2)
        assert saved['artifacts'][fit['ref']]['sha256'] == fit['sha256']
        assert all(meta['model'] == digest and meta['panels'].keys() == {'train', 'dev'}
                   and meta['source'] == source for meta in metas if meta['mode'] == model.mode)
    legacy_graph, correct, wrong = (graphs[f'{cipher}-{mode}-best'] for mode in MODES)
    assert legacy_graph['public13'] == list(public_features(cipher))
    assert legacy_graph['router'] is True and correct['router'] is wrong['router'] is False
    assert not legacy_graph['activation_checkpoint']
    assert correct['activation_checkpoint'] == wrong['activation_checkpoint'] == dict(
        branch='structure', training_only=True, use_reentrant=False, preserve_rng_state=False)
    for identity in ('view_sha256', 'word_sha256'):
        assert correct['layout'][identity] == wrong['layout'][identity]
        assert correct['layout'][identity] == legacy_graph['layout'][identity]
    assert correct['layout']['structure_sha256'] == legacy_graph['layout']['structure_sha256']
    assert correct['layout']['structure_sha256'] != wrong['layout']['structure_sha256']
    test = summary['test'][cipher]
    assert set(test['paired']) == {'B-L', 'B-C'}
    assert all(score['accuracy'] == .5 and isinstance(score['wilson95'], list)
               for score in test['modes'].values())
    for split, raw in raw_panels.items():
        target = destination / 'data' / run_id / 'dataset' / f'{cipher}-{split}.npz'
        assert target.read_bytes() == raw
    assert set(saved['artifacts']) == {f'dataset/{cipher}-{s}.npz' for s in raw_panels} | {
        f'model/{cipher}-{mode}-best.pt' for mode in MODES}
    assert {file.name for file in report.iterdir()} == {'report.md', 'index.html', 'source.json'}
    text = (report / 'report.md').read_text()
    for arm, mode in zip('LBC', MODES, strict=True):
        row = next(line for line in text.splitlines() if line.startswith(f'| {arm} `{mode}` |'))
        assert row.split('|')[3].strip() == '2'
    assert 'Capability screen: FAIL' in text and 'Derived root calls: 30' in text
    assert 'Estimated structure recomputation entries: 60' in text
    assert 'SUCCEEDED' in text and 'same selected DEV' in text
    assert json.loads((report / 'source.json').read_bytes())['run_sha256'] == saved['run_sha256']
