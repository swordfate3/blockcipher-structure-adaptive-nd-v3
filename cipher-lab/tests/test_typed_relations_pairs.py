"""Static recipes and artificial archives/checkpoints through the existing plugin."""
from __future__ import annotations

import builtins
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn
from zipfile import ZipFile

import numpy as np
import pytest
from cipher_lab_plugins.arx_pairs.config import Config, parse
from test_public_relations_pairs import RECIPE
from test_public_relations_pairs import r7_source as r7_source
from test_speck_resnet_pairs import fake_meter
from test_spn_resnet_pairs import source_fixture

METHOD = 'public-relations-resnet-src-v2'
PLUGIN = 'cipher_lab_plugins.arx_pairs.application'
M_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261127-four-task-card-10m-01'
M_ID = 'innovation1-four-task-card-10m-20261127-01'
M_SHA = 'c6dc5c505530a8621cbf7b97dc780d62810d75b0f642309db2bbe4ecdb9f85f7'
TASKS = {
    'speck-r7': ('SPECK', 'SPECK64/128', 7, (128, 2147483648), 0, 160),
    'present-r7': ('PRESENT', 'PRESENT64/80', 7, (0, 0xD00000), 0, 192),
    'skinny-r8': ('SKINNY', 'SKINNY64/64', 8, (0, 0x2000), 1, 225),
}
MODES = ('raw', 'relation', 'miswired')
FIXED = ('relation_counts', 'relation_masks', 'relation_opcodes',
         'relation_payloads', 'relation_ports', 'relation_targets')
OWNERS = {'speck-r7': ('S',), 'present-r7': ('M', 'A'), 'skinny-r8': ('M', 'A', 'K')}
PANEL_OWNERS = {'speck-r7': ('S', 'S', 'S'), 'present-r7': ('A', 'A', 'A'),
                'skinny-r8': ('K', 'K', 'A')}


def recipe(name: str) -> dict[str, Any]:
    value = dict(RECIPE, method=METHOD, namespace=METHOD, ciphers=[TASKS[name][0]])
    if name != 'speck-r7':
        value.update(source_root=M_ROOT, source_run_id=M_ID, source_run_sha256=M_SHA)
    return value


@pytest.mark.parametrize('name', TASKS)
def test_formal_config(name: str) -> None:
    config = parse(recipe(name))
    cipher, variant, rounds, difference, _, _ = TASKS[name]
    assert config.to_dict()['tasks'] == [dict(cipher=cipher, variant=variant, rounds=rounds,
                                             difference=difference, word_bits=32)]
    assert config.modes == MODES
    assert 3 * config.epochs * (config.train // config.batch) == 54000
    assert 3 * (config.epochs * (config.train + config.dev) + config.test) == 300786432
    assert json.loads(Path(f'configs/typed-relations-{name}.json').read_bytes()) == recipe(name)
    assert parse(RECIPE).method == 'public-relations-resnet-src-v1'


@pytest.mark.parametrize('change', [dict(namespace='other'), dict(ciphers=[]),
    dict(ciphers=['PRESENT', 'SKINNY']), dict(ciphers=['SIMON']), dict(ciphers=None),
    dict(epochs=9), dict(train=4), dict(dev=2), dict(test=4), dict(batch=2), dict(eval_batch=2),
    dict(init_seed=42), dict(sample_seed=42), dict(shuffle_seed=42), dict(lr=.002),
    dict(device='cpu'), dict(wall_seconds=10801), dict(cpu_seconds=21601), dict(rss_bytes=1),
    dict(cuda_bytes=1), dict(output_bytes=1), dict(lea_rounds=None), dict(modes=list(MODES)),
    dict(source_root=None), dict(source_run_id=''), dict(source_run_sha256='0'*63)])
def test_reject_outside_finite_recipe(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match='^INVALID_CONFIG$'):
        parse({**recipe('present-r7'), **change})


def _mini(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
          speck_source: tuple[Config, dict[str, bytes]] | None = None
          ) -> tuple[Config, dict[str, bytes], dict[str, str]]:
    from cipher_lab_plugins.arx_pairs import saved_spn as spn

    if name == 'speck-r7':
        assert speck_source is not None
        old, panels = speck_source
        ids = {'S': spn.SPECK_R7_ID}
    else:
        old, panels = source_fixture(tmp_path, monkeypatch, TASKS[name][0])
        monkeypatch.setattr(spn, 'M_ROOT', old.source_root, raising=False)
        ids = {'M': spn.M_ID, 'A': spn.A_ID, 'K': spn.K_ID}
    return replace(old, method=METHOD, namespace=METHOD, init_seed=26111741,
                   sample_seed=26111742, shuffle_seed=26111743), panels, ids


class Denied(BaseException):
    """A permission denial must propagate through ordinary failure handling."""


def _forbidden(*args: Any, **kwargs: Any) -> NoReturn:
    raise Denied('unexpected scientific or artifact access')


@pytest.mark.parametrize(('name', 'broken'), [
    ('speck-r7', ''), ('present-r7', ''), ('skinny-r8', ''),
    ('present-r7', 'checkpoint-read'), ('present-r7', 'live-fixed'),
    ('present-r7', 'fixed-checkpoint'), ('present-r7', 'missing-bn'),
    ('present-r7', 'decoder-denied'), ('present-r7', 'dev-read'),
])
def test_fake_cli(name: str, broken: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                  request: pytest.FixtureRequest) -> None:
    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as spn
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources
    from cipher_lab_plugins.innovation1.checkpoint import canonical

    import cipher_lab.artifacts as artifacts
    import cipher_lab.execution as execution
    from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
    from cipher_lab.cli import main
    from cipher_lab.representations.public_relations_v2 import relation_identity

    speck_source = request.getfixturevalue('r7_source') if name == 'speck-r7' else None
    config, panels, ids = _mini(name, tmp_path, monkeypatch, speck_source)
    cipher, _, _, _, domain, record_count = TASKS[name]
    events: list[tuple[str, ...]] = []
    models: list[Fake] = []
    loads: list[str] = []
    seeds: list[int] = []
    domains: list[list[int]] = []
    forwards: list[tuple[str, str]] = []
    orders: dict[str, list[list[int]]] = {}
    rates: dict[str, list[float]] = {}

    class Fake(torch.nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode
            self.steps = 0
            self.weight = torch.nn.Parameter(torch.zeros(85025 if mode == 'raw' else 86401))
            prefix: torch.nn.Module = self
            if mode != 'raw':
                self.backbone = torch.nn.Module()
                prefix = self.backbone
            prefix.bn = torch.nn.Module()
            for i in range(24):
                prefix.bn.register_buffer(f'b{i}', torch.tensor(i))
            self.fixed = FIXED if mode != 'raw' else ()
            for i, key in enumerate(self.fixed):
                self.register_buffer(key, torch.tensor(i + 1))
            self.original = {'weight': self.weight, **dict(self.named_buffers())}
            models.append(self)

        def forward(self, bits: Any) -> Any:
            assert bits.shape == (2, 1, 2, 64) and bits.dtype == torch.float32
            split = next(e[1] for e in reversed(events) if e[0] == 'panel')
            forwards.append((self.mode, 'train' if self.training else split))
            if self.training:
                return torch.zeros((2, 1))
            strength = (0 if self.mode == 'raw' else -1 if self.mode == 'miswired'
                        else 2 if self.steps == 4 else 1)
            return torch.tensor([[-strength], [strength]], dtype=torch.float32)

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign and self is models[len(loads)]
            assert set(state) == set(self.original)
            steps = 4 if self.mode == 'relation' else 2
            for i in range(24):
                key = f'{"" if self.mode == "raw" else "backbone."}bn.b{i}'
                assert state[key].item() == i + steps
                self.original[key].fill_(-999)
            result = super().load_state_dict(state, strict=strict, assign=assign)
            current = {'weight': self.weight, **dict(self.named_buffers())}
            assert all(current[key] is value for key, value in self.original.items())
            assert all(torch.equal(current[key], state[key]) for key in state)
            loads.append(self.mode)
            return result

    class FakeRelation(Fake):
        def __init__(self, compiled: Any) -> None:
            assert compiled.schema == 'public-relations-v2'
            assert len(compiled.records) == record_count
            assert len(compiled.records[0][-1]) == 16
            super().__init__('miswired' if compiled.miswired else 'relation')
            self.compiled = compiled

        def metadata(self) -> dict[str, object]:
            return dict(schema='public-relations-resnet-v2', relations=relation_identity(
                self.compiled), parameters=86401, fixed_buffers=list(FIXED))

    def raw(*, block_words: int) -> Fake:
        assert block_words == 2
        return Fake('raw')

    def initialize(factory: Any, seed: int) -> Any:
        seeds.append(seed)
        return factory()

    def step(model: Fake, x: Any, y: Any, task: Any, opt: Any, meter: Any,
             *, device: str) -> float:
        assert (device, task, opt.model, y.shape) == ('cpu', config.tasks[0], model, (2, 1))
        model.train()
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(x))
        model(x)
        observed = np.packbits(x.numpy().astype(np.uint8).reshape(2, 2, 64), axis=-1)
        orders.setdefault(model.mode, []).append((observed[:, 0, 0] // 16).tolist())
        rates.setdefault(model.mode, []).append(opt.param_groups[0]['lr'])
        for key, buffer in model.named_buffers():
            if key not in FIXED:
                buffer.add_(1)
        if broken == 'live-fixed' and model.mode == 'relation':
            model.original['relation_payloads'].add_(1)
        model.steps += 1
        meter.complete('optimizer_updates', 1)
        meter.complete('forward_rows', len(x))
        return .7

    def seed(values: list[int]) -> int:
        domains.append(values)
        return values[-1]

    def shuffle(epoch: int) -> Any:
        return SimpleNamespace(permutation=lambda a: a[[2, 0, 3, 1] if epoch == 1
                                                        else [1, 3, 0, 2]])

    pinned_original, panel_original = getattr(spn, '_pinned'), spn.SpnSavedPanels.panel
    decode_original, encode_original = getattr(tr, 'decode_state'), getattr(tr, 'encode')
    zip_original, claim_original = ZipFile.open, RunStore.claim
    read_binary_original = artifacts.read_binary
    destination, run_id = tmp_path / 'new', f'{METHOD}-{name}-fake'

    def pinned(path: Path, *args: Any) -> Any:
        owner = {value: key for key, value in ids.items()}[path.parents[
            0 if path.name == 'run.json' else 1].name]
        events.append(('open', owner, path.name))
        if broken == 'dev-read' and path.name == f'dev-{cipher}.npz':
            raise OSError('artificial panel read failure')
        return pinned_original(path, *args)

    def claim(root: Path, id_: str, **kwargs: Any) -> RunStore:
        assert events == [('open', owner, 'run.json') for owner in OWNERS[name]]
        events.append(('claim',))
        return claim_original(root, id_, **kwargs)

    def zip_open(archive: ZipFile, member: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(member, 'filename', member) == 'logits.npy':
            _forbidden()
        return zip_original(archive, member, *args, **kwargs)

    def panel(reader: Any, split: str) -> Any:
        events.append(('panel', split))
        if split == 'test':
            assert not broken and loads == list(MODES)
            assert all(not m.training and not m.weight.requires_grad for m in models)
        return panel_original(reader, split)

    def encode(meta: dict[str, Any], state: Any) -> bytes:
        if meta['mode'] == 'relation' and broken in ('fixed-checkpoint', 'missing-bn'):
            state = dict(state)
            if broken == 'fixed-checkpoint':
                state['relation_payloads'] = state['relation_payloads'] + 1
            else:
                del state['backbone.bn.b23']
        return bytes(encode_original(meta, state))

    def read_binary(root: Path, id_: str, ref: str, *args: Any) -> bytes:
        if broken == 'checkpoint-read' and '-relation-' in ref:
            raise ArtifactError('READ_FAILED')
        return read_binary_original(root, id_, ref, *args)

    def decode(raw: bytes, meta: Any, template: Any, fixed: Any) -> Any:
        model = models[len(loads)]
        assert meta()['mode'] == model.mode and meta()['method'] == METHOD
        assert set(fixed) == set(model.fixed) and set(template) == set(model.original)
        for key, tensor in template.items():
            assert tensor.dtype == model.original[key].dtype
            assert tensor.shape == model.original[key].shape
            if key in fixed:
                assert tensor.device.type == 'cpu'
                assert tensor.data_ptr() != model.original[key].data_ptr()
                assert torch.equal(tensor, model.original[key])
            else:
                assert tensor.device.type == 'meta'
        if broken == 'decoder-denied' and model.mode == 'relation':
            _forbidden()
        return decode_original(raw, meta, template, fixed)

    monkeypatch.setattr(tr, 'WordResNet', raw)
    monkeypatch.setattr(tr, 'RelationResNetV2', FakeRelation, raising=False)
    for attr in ('RelationResNet', 'SharedM', 'card_layout', 'sample_pairs', 'public_backstep',
                 'ArxNet', 'compile_relations', 'speck_program'):
        monkeypatch.setattr(tr, attr, _forbidden)
    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)], model=model))
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'encode', encode)
    monkeypatch.setattr(tr, 'decode_state', decode)
    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(np.random, 'default_rng', shuffle)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', _forbidden)
    monkeypatch.setattr(spn, '_pinned', pinned)
    monkeypatch.setattr(ZipFile, 'open', zip_open)
    monkeypatch.setattr(RunStore, 'claim', claim)
    monkeypatch.setattr(artifacts, 'read_binary', read_binary)
    monkeypatch.setattr(spn.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(app, 'parse', lambda value: config if parse(value).method == METHOD else
                        pytest.fail('formal config rejected'))
    original_import = builtins.__import__

    def guarded(module: str, *args: Any, **kwargs: Any) -> Any:
        if module == 'secrets' or module.startswith('cipher_lab.ciphers'):
            _forbidden()
        return original_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', guarded)
    args = ['run', '--plugin', PLUGIN, '--config', f'configs/typed-relations-{name}.json',
            '--root', str(destination), '--id', run_id]
    if broken == 'decoder-denied':
        with pytest.raises(Denied, match='unexpected scientific or artifact access'):
            main(args)
        assert ('panel', 'test') not in events and loads == ['raw']
        return
    assert main(args) == (4 if broken else 0)
    saved: Any = read_saved(destination, run_id)
    summary = saved['summary']
    assert saved['policy']['optimizer_updates'] == 12 and saved['policy']['forward_rows'] == 42
    assert saved['policy']['real_blocks'] == saved['policy']['null_words'] == 0
    if broken:
        assert saved['status'] == 'FAILED' and not summary.get('test')
        if broken == 'checkpoint-read':
            assert summary['reason'] == 'READ_FAILED'
        assert loads == ([] if broken == 'dev-read' else ['raw'])
        assert ('panel', 'test') not in events
        assert not any(event[-1] == f'test-{cipher}.npz' for event in events)
        return
    assert events == [('open', owner, 'run.json') for owner in OWNERS[name]] + [('claim',)] + [
        event for split, owner in zip(('train', 'dev', 'test'), PANEL_OWNERS[name], strict=True)
        for event in (('panel', split), ('open', owner, f'{split}-{cipher}.npz'))]
    assert seeds == [26111741] * 3
    assert domains == [[26111743, domain, 1], [26111743, domain, 2]] * 3
    assert orders == {mode: [[2, 0], [3, 1], [1, 3], [0, 2]] for mode in MODES}
    assert forwards == [(mode, split) for mode in MODES
                        for split in ('train', 'train', 'dev') * 2] + [(m, 'test') for m in MODES]
    assert all(schedule == pytest.approx([.001, .000775, .000325, .0001])
               for schedule in rates.values())
    for phase in ('attempted', 'completed'):
        assert [saved['counts'][f'{phase}_{field}'] for field in (
            'optimizer_updates', 'forward_rows', 'real_blocks', 'null_words')] == [12, 42, 0, 0]
    assert saved['schema'] == 2 and saved['run_id'] == run_id and saved['status'] == 'SUCCEEDED'
    assert [fit['id'] for fit in summary['fits']] == [f'{cipher}-{mode}-best' for mode in MODES]
    for fit in summary['fits']:
        assert set(fit) == {'id', 'curves', 'best_epoch', 'best_bce', 'ref', 'sha256',
                            'persisted_reload'}
        assert fit['persisted_reload'] == dict(ref=fit['ref'], sha256=fit['sha256'],
                                               epoch=fit['best_epoch'])
        assert fit['ref'] == f'model/{fit["id"]}.pt'
        assert saved['artifacts'][fit['ref']]['sha256'] == fit['sha256']
        assert sum(curve['train']['completed'] for curve in fit['curves']) == 4
    assert [fit['best_epoch'] for fit in summary['fits']] == [1, 2, 1]
    assert [fit['persisted_reload']['epoch'] for fit in summary['fits']] == [1, 2, 1]
    assert all([curve['dev']['groups'] for curve in fit['curves']] == [2, 2]
               for fit in summary['fits'])
    reuse = summary['reuse']
    assert set(reuse) == {'source_run_id', 'source_run_sha256', 'source_records', 'source_recipe',
                          'task', 'panels', 'test_previously_observed', 'comparison'}
    assert [reuse['panels'][s]['run_id'] for s in ('train', 'dev', 'test')] == [
        ids[owner] for owner in PANEL_OWNERS[name]]
    assert all(set(panel) == {'root', 'run_id', 'ref', 'bytes', 'sha256', 'digest', 'groups',
                              'namespace', 'origin'} for panel in reuse['panels'].values())
    assert tuple(reuse['source_records']) == tuple(sorted(OWNERS[name]))
    assert set(reuse['source_recipe']) == set(OWNERS[name])
    for info in reuse['source_records'].values():
        assert set(info) == {'root', 'run_id', 'bytes', 'sha256'}
        owner_json = Path(info['root']) / 'data' / info['run_id'] / 'run.json'
        assert sha256(owner_json.read_bytes()).hexdigest() == info['sha256']
    for mode, parameters in zip(MODES, (85025, 86401, 86401), strict=True):
        graph = dict(summary['models'][f'{cipher}-{mode}-best'])
        assert graph.pop('sha256') == sha256(canonical(graph).encode()).hexdigest()
        assert graph['parameter_count'] == parameters and graph['cipher'] == cipher
        if mode == 'raw':
            family = 'speck' if cipher == 'SPECK' else 'spn'
            assert graph['architecture'] == f'author-resnet-connected-{family}-v1'
        else:
            assert graph['architecture'] == 'public-relations-resnet-v2'
            identity = graph['relation']['relations']
            assert identity == relation_identity(getattr(models[MODES.index(mode)], 'compiled'))
            assert identity['record_count'] == record_count
            assert identity['miswired_policy'] == ('none' if mode == 'relation'
                                                   else 'reverse_valid_sources_64')
    test = summary['test'][cipher]
    assert [test['modes'][mode]['accuracy'] for mode in MODES] == [.5, 1., 0.]
    for label, gain, only, comparator in (('B-A', .5, 1, 'raw'), ('B-C', 1., 2, 'miswired')):
        pair = test['paired'][label]
        assert pair['accuracy_gain'] == gain and pair['correctness']['wired_only'] == only
        assert pair['bce_difference']['n'] == 2
        assert pair['bce_difference']['mean'] == pytest.approx(
            test['modes'][comparator]['bce'] - test['modes']['relation']['bce'])
    for split, raw_panel in panels.items():
        info = reuse['panels'][split]
        source_panel = Path(info['root']) / 'data' / info['run_id'] / info['ref']
        saved_panel = destination / 'data' / run_id / 'dataset' / f'{cipher}-{split}.npz'
        assert saved_panel.read_bytes() == source_panel.read_bytes() == raw_panel
    assert set(saved['artifacts']) == {f'dataset/{cipher}-{s}.npz' for s in panels} | {
        f'model/{cipher}-{mode}-best.pt' for mode in MODES}
    result = destination / 'result' / run_id
    assert {path.name for path in result.iterdir()} == {'report.md', 'index.html', 'source.json'}
    assert json.loads((result / 'source.json').read_bytes()) == dict(schema=1, run_id=run_id,
        run_ref=f'data/{run_id}/run.json', run_sha256=saved['run_sha256'])
    md = (result / 'report.md').read_text(encoding='utf-8')
    assert '|B relation|86401|' in md and f'{cipher} r{config.tasks[0].rounds}' in md
    assert '71.1319%' not in md and '86017' not in md
    print(f'ARTIFICIAL {name} exit=0 owners={OWNERS[name]} updates=12 rows=42 cipher=0 null=0')


@pytest.mark.parametrize(('a_acc', 'b_acc', 'a_bce', 'b_bce', 'c_bce', 'expected'), [
    (.55, .546, .6, .59, .62, 'Preserved a useful baseline'),
    (.55, .546, .6, .604, .62, 'Preserved a useful baseline'),
    (.55, .55, .045, .05, .62, 'Preserved a useful baseline'),
    (.55, .55, .045, .05000000000000001, .62, 'Outside baseline-preservation tolerances'),
    (.575, .57, .6, .59, .62, 'Preserved a useful baseline'),
    (.575, .5699999999999998, .6, .59, .62, 'Outside baseline-preservation tolerances'),
    (.50, .52, .65, .64, .66, 'Useful signal from a weak baseline'),
    (.50, .50, .6931, .6930, .6932, 'Useful-signal threshold not met'),
    (.55, .541, .6, .59, .62, 'Outside baseline-preservation tolerances'),
    (.55, .55, .693, .70, .71, 'Useful-signal threshold not met'),
])
def test_saved_classification(a_acc: float, b_acc: float, a_bce: float, b_bce: float,
                              c_bce: float, expected: str) -> None:
    from cipher_lab_plugins.innovation1.report import render_public_relations

    cfg = parse(recipe('skinny-r8'))
    fits: list[dict[str, Any]] = [dict(
        id=f'SKINNY-{mode}-best', best_epoch=1, best_bce=bce, curves=[
        dict(epoch=e, dev=dict(bce=bce if e == 1 else bce + .01, accuracy=acc if e == 1 else 1.,
                               groups=cfg.dev), train=dict(completed=1800, loss_sum=1260.,
                                                           unknown_losses=0))
        for e in range(1, 11)]) for mode, acc, bce in zip(MODES, (a_acc, b_acc, .50),
                                                        (a_bce, b_bce, c_bce), strict=True)]
    saved = dict(status='SUCCEEDED', recipe=cfg.to_dict(), summary=dict(fits=fits))
    files = render_public_relations(saved)
    md, page = files['report.md'].decode(), files['index.html'].decode()
    assert expected in md and 'SKINNY r8' in md and f'{100*b_acc:.10f}%' in md
    assert page.count(' DEV BCE=') == 30
    assert ('Useful exploratory structural gain' in md) == (
        b_bce < min(a_bce, c_bce) and b_acc >= .52 and b_bce < .6931471805599453)
    fits[-1]['curves'][-1]['dev'] = None
    saved['status'] = 'STOPPED'
    files = render_public_relations(saved)
    assert files['index.html'].count(b' DEV BCE=') == 29
    report = files['report.md'].decode()
    assert 'B-A = UNKNOWN, B-C = UNKNOWN.' in report and expected not in report
    assert 'TEST paired metrics UNKNOWN' in report


@pytest.mark.parametrize('name', ('present-r7', 'skinny-r8'))
def test_saved_report_first_claim_keeps_v2_identity(name: str) -> None:
    from cipher_lab_plugins.innovation1.report import render_public_relations

    # The first RunStore.claim write has no recipe or summary snapshot yet.
    saved = {
        'schema': 2, 'run_id': f'public-relations-resnet-src-v2-{name}-20261209-01',
        'source': {'fake/source.py': '0'*64},
        'environment': {'python_implementation': 'CPython', 'python_version': '3.12.15',
                        'os': 'Windows', 'architecture': 'AMD64'},
        'status': 'RUNNING', 'recipe': {}, 'policy': {}, 'counts': {}, 'summary': {},
        'artifacts': {},
    }
    files = render_public_relations(saved)
    md, page = files['report.md'].decode(), files['index.html'].decode()
    for text in (md, page):
        assert 'Typed public relations (v2)' in text
        assert 'Cipher and rounds: UNKNOWN.' in text
        assert 'B-A = UNKNOWN, B-C = UNKNOWN.' in text
        assert 'TEST paired metrics UNKNOWN' in text
        assert 'SPECK' not in text and '86017' not in text and '71.1319%' not in text
    assert json.loads(files['source.json'])['run_id'] == saved['run_id']


@pytest.mark.parametrize(('status', 'recipe_hint', 'summary_hint', 'run_id'), [
    ('STOPPED', {'method': METHOD}, {}, 'fixture'),
    ('FAILED', {}, {'method': METHOD}, 'fixture'),
    ('STOPPED', {}, {'method': METHOD, 'progress': {'fits': []}}, 'fixture'),
    ('FAILED', {}, {'progress': {'method': METHOD}}, 'fixture'),
    ('FAILED', {}, {'reason': 'READ_FAILED'}, f'{METHOD}-skinny-r8-fixture'),
])
def test_saved_report_partial_method_evidence_does_not_infer_task_from_results(
        status: str, recipe_hint: dict[str, Any], summary_hint: dict[str, Any],
        run_id: str) -> None:
    from cipher_lab_plugins.innovation1.report import render_public_relations

    summary = dict(summary_hint, test={'SKINNY': {'modes': {
        'raw': {'accuracy': .9375, 'bce': .125}}}})
    saved = dict(status=status, recipe=recipe_hint, summary=summary, run_id=run_id)
    md = render_public_relations(saved)['report.md'].decode()
    assert 'Typed public relations (v2)' in md and f'Status: {status}' in md
    assert 'Cipher and rounds: UNKNOWN.' in md
    assert '93.7500000000%' not in md and 'TEST paired metrics UNKNOWN' in md
    assert '86017' not in md and '71.1319%' not in md


@pytest.mark.parametrize(('recipe_method', 'summary_method', 'run_id'), [
    (METHOD, RECIPE['method'], f'{METHOD}-present-r7-fixture'),
    (RECIPE['method'], None, f'{METHOD}-skinny-r8-fixture'),
    (METHOD, None, f'{RECIPE["method"]}-speck-r7-fixture'),
    ('some-other-method', METHOD, 'fixture'),
    (None, None, 'fixture'),
    (None, None, f'prefix-{METHOD}-fixture'),
    (None, None, f'{METHOD}0-fixture'),
    (None, None, f'{METHOD}-'),
    (None, None, f'{METHOD}-invalid.fixture'),
])
def test_saved_report_unknown_method_without_consistent_evidence(
        recipe_method: str | None, summary_method: str | None, run_id: str) -> None:
    from cipher_lab_plugins.innovation1.report import render_public_relations

    saved = dict(status='FAILED', run_id=run_id,
                 recipe={'method': recipe_method} if recipe_method else {},
                 summary={'method': summary_method} if summary_method else {})
    md = render_public_relations(saved)['report.md'].decode()
    assert 'Method and task identity UNKNOWN.' in md and 'Status: FAILED' in md
    assert 'B-A = UNKNOWN, B-C = UNKNOWN.' in md and 'TEST paired metrics UNKNOWN' in md
    assert 'SPECK' not in md and '86017' not in md and '71.1319%' not in md


def test_r7_r8_source_identity_rejected_before_claim(tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as spn

    config = parse(recipe('speck-r7'))
    bad = replace(config, source_root=spn.SPECK_ROOT, source_run_id=spn.SPECK_ID,
                  source_run_sha256=spn.SPECK_PIN.sha256)
    monkeypatch.setattr(spn, '_pinned', _forbidden)
    with pytest.raises(ValueError, match='^INVALID_SPN_SOURCE$'):
        spn.SpnSavedPanels.bind(bad, tmp_path, f'{METHOD}-dummy')


@pytest.mark.parametrize('bad', ('pin', 'root', 'alias', 'k-alias'))
def test_spn_identity_and_alias_rejected_before_selected_archives(
        bad: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as spn

    config, _, _ = _mini('present-r7', tmp_path, monkeypatch)
    destination, run_id = tmp_path / 'new', f'{METHOD}-dummy'
    if bad == 'pin':
        config = replace(config, source_run_sha256='0'*64)
    if bad == 'root':
        config = replace(config, source_root=str(tmp_path / 'unrelated'))
    if bad == 'alias':
        destination = tmp_path / 'M' / 'descendant'
    if bad == 'k-alias':
        destination = tmp_path / 'K' / 'descendant'
    opened = []
    pinned_original = getattr(spn, '_pinned')

    def pinned(path: Path, *args: Any) -> Any:
        assert bad == 'k-alias' and path.parts[-4:] == ('M', 'data', spn.M_ID, 'run.json')
        opened.append(path.name)
        return pinned_original(path, *args)

    monkeypatch.setattr(spn, '_pinned', pinned)
    reason = 'SOURCE_DESTINATION_ALIAS' if bad.endswith('alias') else 'INVALID_SPN_SOURCE'
    with pytest.raises(ValueError, match=f'^{reason}$'):
        spn.SpnSavedPanels.bind(config, destination, run_id)
    assert opened == (['run.json'] if bad == 'k-alias' else [])


def test_static_checks_inert_child(tmp_path: Path) -> None:
    from test_arx_pairs_plugin import test_static_check_child_blocks_science_processes_and_writes

    for name in TASKS:
        test_static_check_child_blocks_science_processes_and_writes(
            tmp_path, f'configs/typed-relations-{name}.json')
