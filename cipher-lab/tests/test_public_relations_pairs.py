from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
from cipher_lab_plugins.arx_pairs.config import Config, parse
from test_speck_resnet_pairs import artificial_panel, fake_meter

METHOD = 'public-relations-resnet-src-v1'
SOURCE_ID = 'innovation1-speck64-single-pair-r7-diffalign-20261201-01'
SOURCE_ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01'
SOURCE_SHA = '9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08'
RECIPE = dict(method=METHOD, namespace=METHOD, ciphers=['SPECK'], train=9_000_000,
    dev=1_000_000, test=262_144, epochs=10, batch=5000, eval_batch=512,
    init_seed=26111741, sample_seed=26111742, shuffle_seed=26111743, lr=.001,
    device='cuda:0', wall_seconds=10800, cpu_seconds=21600, rss_bytes=8 * 1024**3,
    output_bytes=2 * 1024**3, cuda_bytes=20 * 1024**3,
    source_root=SOURCE_ROOT, source_run_id=SOURCE_ID, source_run_sha256=SOURCE_SHA)


def test_formal_recipe_is_fixed_speck_r7() -> None:
    config = parse(RECIPE)
    assert config.to_dict()['tasks'] == [dict(cipher='SPECK', variant='SPECK64/128',
        rounds=7, difference=(128, 2147483648), word_bits=32)]
    assert config.modes == ('raw', 'relation', 'miswired')
    assert json.loads(Path('configs/public-relations-speck-r7.json').read_bytes()) == RECIPE


@pytest.mark.parametrize('change', [dict(namespace='other'), dict(ciphers=['LEA']),
    dict(ciphers=['SPECK', 'LEA']), dict(epochs=9), dict(train=8_000_000), dict(dev=20),
    dict(test=4), dict(batch=2500), dict(eval_batch=256), dict(init_seed=0),
    dict(sample_seed=0), dict(shuffle_seed=0), dict(lr=.002), dict(wall_seconds=10801),
    dict(cpu_seconds=21601), dict(rss_bytes=1), dict(cuda_bytes=1), dict(output_bytes=1),
    dict(lea_rounds=10), dict(modes=['raw']), dict(rounds=8)])
def test_recipe_rejects_unapproved_changes(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        parse({**RECIPE, **change})


@pytest.fixture
def r7_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
              ) -> tuple[Config, dict[str, bytes]]:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin

    from cipher_lab.artifacts import RunStore, _encode

    old = replace(SPECK_R7_DIFFALIGN, training=replace(SPECK_R7_DIFFALIGN.training,
        batches_per_epoch=2, batch_groups=2, dev_groups=2, test_groups=2,
        eval_batch_groups=2))
    root = tmp_path / 'source'
    recipe = old.to_dict()
    source = {'fake/source.py': '0'*64}
    best = dict(epoch=1, macro_dev_bce=.65, ref='model/M-best.pt', sha256='1'*64,
                routes={'SPECK': recipe['routing']['weights']},
                read_tables=recipe['routing']['read_tables'])
    summary: dict[str, Any] = dict(method=recipe['method'], backend_identity='ciphers',
        synthetic=False, scientific_validation=False, reason='COMPLETE', pool_status='READY',
        best=best, persisted_reload=best, test={}, pools={'SPECK': {}},
        models={'M-best': {'parameters': 1087509}})
    store = RunStore.claim(root, SOURCE_ID, output_bytes=10_000_000,
                           source_supplier=lambda: source)
    panels = {}
    for split, rows in (('train', 4), ('dev', 2), ('test', 2)):
        meta = dict(schema=1, method=recipe['method'], run_id=SOURCE_ID, recipe=recipe,
            backend='ciphers', source=source, cipher='SPECK', split=split,
            namespace=recipe['namespace'], rows=rows, encoding='packed-msb0-single-pair-v1')
        if split == 'test':
            meta['best'] = best
        raw, meta = artificial_panel(rows, split, meta)
        panels[split] = raw
        pin = FilePin(len(raw), sha256(raw).hexdigest())
        monkeypatch.setattr(mod, 'SPECK_R7_'+split.upper(), pin, raising=False)
        store.write_dataset(split+'-SPECK', raw)
        info = dict(ref=f'dataset/{split}-SPECK.npz', **asdict(pin), groups=rows,
                    digest=meta['digest'], namespace=recipe['namespace'], origin='fresh')
        if split == 'test':
            summary['test']['SPECK'] = dict(panel=info, scores=dict(accuracy=.7, bce=.6,
                                                                  groups=rows))
        else:
            summary['pools']['SPECK'][split] = info
    store.finalize(dict(status='SUCCEEDED', recipe=recipe, summary=summary, counts={}))
    path = root / 'data' / SOURCE_ID / 'run.json'
    record = json.loads(path.read_bytes())
    record['artifacts']['model/M-best.pt'] = dict(kind='model', bytes=123, sha256='1'*64)
    raw = _encode(record)
    path.write_bytes(raw)
    pin = FilePin(len(raw), sha256(raw).hexdigest())
    monkeypatch.setattr(mod, 'SPECK_R7_DIFFALIGN', old, raising=False)
    monkeypatch.setattr(mod, 'SPECK_R7_ROOT', str(root), raising=False)
    monkeypatch.setattr(mod, 'SPECK_R7_PIN', pin, raising=False)
    config = replace(parse(RECIPE), source_root=str(root), source_run_sha256=pin.sha256,
                     train=4, dev=2, test=2, epochs=2, batch=2, eval_batch=2, device='cpu')
    return config, panels


def test_r7_binds_owner_only_then_opens_the_requested_split(
        r7_source: tuple[Config, dict[str, bytes]], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod

    config, panels = r7_source
    calls: list[str] = []
    pinned_original = getattr(mod, '_pinned')
    zip_original = ZipFile.open

    def pinned(path: Path, *args: Any) -> Any:
        calls.append(path.name)
        return pinned_original(path, *args)

    def zip_open(archive: ZipFile, member: Any, *args: Any, **kwargs: Any) -> Any:
        assert getattr(member, 'filename', member) != 'logits.npy'
        return zip_original(archive, member, *args, **kwargs)

    monkeypatch.setattr(mod, '_pinned', pinned)
    monkeypatch.setattr(ZipFile, 'open', zip_open)
    reader = mod.SpnSavedPanels.bind(config, tmp_path / 'destination', METHOD+'-test')
    assert calls == ['run.json']
    assert reader.records == ((Path(str(config.source_root)), SOURCE_ID),)
    assert set(reader.reuse) == {'source_run_id', 'source_run_sha256', 'source_records',
        'source_recipe', 'task', 'panels', 'test_previously_observed', 'comparison'}
    assert reader.reuse['source_run_id'] == SOURCE_ID
    assert reader.reuse['source_records']['M']['sha256'] == config.source_run_sha256
    for split, rows in (('train', 4), ('dev', 2), ('test', 2)):
        raw, x, y, digest = reader.panel(split)
        assert raw == panels[split] and digest == sha256(raw).hexdigest()
        assert x.shape == (rows, 2, 8) and y.shape == (rows, 1)
        info = reader.reuse['panels'][split]
        assert set(info) == {'root', 'run_id', 'ref', 'bytes', 'sha256', 'digest', 'groups',
                             'namespace', 'origin'}
        assert (info['groups'], info['sha256']) == (rows, digest)
    assert calls == ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz', 'test-SPECK.npz']


@pytest.mark.parametrize('wrong_pin', ['id', 'sha256', 'both'])
def test_r7_binder_rejects_r8_owner_before_pinned(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, wrong_pin: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod

    # Bypass config parsing of the wrong identity to reach the production binder directly.
    config = replace(parse(RECIPE),
        source_run_id=mod.SPECK_ID if wrong_pin != 'sha256' else SOURCE_ID,
        source_run_sha256=mod.SPECK_PIN.sha256 if wrong_pin != 'id' else SOURCE_SHA)
    calls: list[Path] = []

    def forbidden_pinned(path: Path, *args: Any) -> Any:
        calls.append(path)
        pytest.fail(f'r7 binder tried to open {path} with an r8 owner pin')

    monkeypatch.setattr(mod, '_pinned', forbidden_pinned)
    with pytest.raises(ValueError, match='^INVALID_SPN_SOURCE$'):
        mod.SpnSavedPanels.bind(config, tmp_path / 'destination', METHOD+'-test')
    assert calls == []


@pytest.mark.parametrize('alias', ['same', 'ancestor', 'descendant', 'case-id',
                                  'source-link', 'destination-link', 'output-link', 'physical'])
def test_r7_rejects_alias_before_opening_owner(r7_source: tuple[Config, dict[str, bytes]],
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod

    config, _ = r7_source
    source = Path(str(config.source_root))
    destination, run_id = tmp_path / 'destination', METHOD+'-test'
    if alias == 'same':
        destination = source
    elif alias == 'ancestor':
        destination = source.parent
    elif alias == 'descendant':
        destination = source / 'other'
    elif alias == 'case-id':
        run_id = SOURCE_ID.upper()
    elif alias == 'source-link':
        link = tmp_path / 'source-link'
        link.symlink_to(source, target_is_directory=True)
        config = replace(config, source_root=str(link))
    elif alias == 'destination-link':
        destination.symlink_to(source, target_is_directory=True)
    elif alias == 'output-link':
        (destination / 'result').mkdir(parents=True)
        (destination / 'result' / run_id).symlink_to(source, target_is_directory=True)
    else:
        samefile = Path.samefile

        def physical(self: Path, other: Path) -> bool:
            return (self, other) == (source, destination) or samefile(self, other)

        monkeypatch.setattr(Path, 'samefile', physical)

    def forbidden(*args: Any) -> Any:
        pytest.fail('alias must be rejected before opening source JSON')

    monkeypatch.setattr(mod, '_pinned', forbidden)
    with pytest.raises(ValueError, match='SOURCE_DESTINATION_ALIAS|UNSAFE_PATH'):
        mod.SpnSavedPanels.bind(config, destination, run_id)


RELATION_SHA = '702988635c54891c2b1c6970918153f2235ca7a4906c93747a1040797fa33ceb'
MISWIRED_SHA = 'ae3e161c6f3e7f466b329852e86263f4c0c8986b2b4caf64d26afbb8d1ecacaa'


@pytest.mark.parametrize('broken', ['', 'fixed-checkpoint', 'live-fixed', 'missing-bn'])
def test_fake_cli_three_original_objects_before_single_test(
        r7_source: tuple[Config, dict[str, bytes]], tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    import builtins
    from types import SimpleNamespace

    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as spn
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources
    from cipher_lab_plugins.innovation1.checkpoint import canonical

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    from cipher_lab.representations.public_relations import relation_identity

    config, panels = r7_source
    models: list[Any] = []
    loads: list[str] = []
    reads: list[str] = []
    seeds: list[int] = []
    domains: list[list[int]] = []
    predicted: list[tuple[str, str]] = []
    orders: dict[str, list[list[int]]] = {}
    rates: dict[str, list[float]] = {}
    fixed_names = ('relation_targets', 'relation_ports', 'relation_masks',
                   'relation_opcodes', 'relation_counts')

    class Fake(torch.nn.Module):
        fixed_names_at_init: tuple[str, ...]

        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode
            self.steps = 0
            self.weight = torch.nn.Parameter(torch.zeros(85025 if mode == 'raw' else 86017))
            bn = torch.nn.Module()
            if mode == 'raw':
                self.bn = bn
            else:
                self.backbone = torch.nn.Module()
                self.backbone.bn = bn
            for i in range(24):
                bn.register_buffer(f'b{i}', torch.tensor(i))
            self.fixed_names_at_init = fixed_names if mode != 'raw' else ()
            for i, name in enumerate(self.fixed_names_at_init):
                self.register_buffer(name, torch.tensor(i + 1))
            self.original = {'weight': self.weight, **dict(self.named_buffers())}
            models.append(self)

        def forward(self, bits: Any) -> Any:
            assert bits.shape == (2, 1, 2, 64) and bits.dtype == torch.float32
            if self.training:
                return torch.zeros((2, 1))
            predicted.append((self.mode, reads[-1]))
            strength = (0. if self.mode == 'raw' else -1. if self.mode == 'miswired'
                        else 2. if self.steps == 4 else 1.)
            return torch.tensor([[-strength], [strength]])

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign
            assert self is models[len(loads)]
            assert set(state) == set(self.original)
            steps = 4 if self.mode == 'relation' else 2
            for i in range(24):
                key = f'{"" if self.mode == "raw" else "backbone."}bn.b{i}'
                assert state[key].item() == i + steps
            for i, name in enumerate(self.fixed_names_at_init):
                assert state[name].item() == i + 1
            result = super().load_state_dict(state, strict=strict, assign=assign)
            current = {'weight': self.weight, **dict(self.named_buffers())}
            assert all(current[name] is value for name, value in self.original.items())
            loads.append(self.mode)
            return result

    class FakeRelation(Fake):
        def __init__(self, relations: Any) -> None:
            assert relations.word_bits == 32 and relations.state_words == 2
            super().__init__('miswired' if relations.miswired else 'relation')
            self.relations = relations

        def metadata(self) -> dict[str, Any]:
            return dict(schema='public-relations-resnet-v1', relations=relation_identity(
                self.relations), parameters=86017, fixed_buffers=sorted(fixed_names))

    def raw(*, block_words: int) -> Fake:
        assert block_words == 2
        return Fake('raw')

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('unexpected scientific dependency')

    def initialize(factory: Any, seed: int) -> Any:
        seeds.append(seed)
        return factory()

    def optimizer(model: Fake, lr: float) -> Any:
        return SimpleNamespace(param_groups=[dict(lr=lr)], model=model)

    def train_step(model: Fake, x: Any, y: Any, task: Any, opt: Any, meter: Any,
                   *, device: str) -> float:
        assert (device, task, opt.model, y.shape) == ('cpu', config.tasks[0], model, (2, 1))
        model.train()
        model(x)
        # First packed byte is 0, 16, 32, 48 on artificial rows 0, 1, 2, 3.
        observed = np.packbits(x.numpy().astype(np.uint8).reshape(2, 2, 64), axis=-1)[:, 0, 0] // 16
        orders.setdefault(model.mode, []).append(observed.tolist())
        rates.setdefault(model.mode, []).append(opt.param_groups[0]['lr'])
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(x))
        for name, buffer in model.named_buffers():
            if name not in fixed_names:
                buffer.add_(1)
        if broken == 'live-fixed' and model.mode == 'relation':
            dict(model.named_buffers())['relation_ports'].add_(1)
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

    panel_original, encode_original = spn.SpnSavedPanels.panel, getattr(tr, 'encode')

    def panel(reader: Any, split: str) -> Any:
        reads.append(split)
        if split == 'test':
            assert loads == ['raw', 'relation', 'miswired']
            assert all(not m.training and not m.weight.requires_grad for m in models)
        return panel_original(reader, split)

    def encode(meta: dict[str, Any], state: Any) -> bytes:
        if meta['mode'] == 'relation':
            state = dict(state)
            if broken == 'fixed-checkpoint':
                state['relation_ports'] = state['relation_ports'] + 1
            elif broken == 'missing-bn':
                del state['backbone.bn.b23']
        result: bytes = encode_original(meta, state)
        return result

    monkeypatch.setattr(tr, 'WordResNet', raw)
    monkeypatch.setattr(tr, 'RelationResNet', FakeRelation)
    for name in ('SharedM', 'card_layout', 'sample_pairs', 'public_backstep', 'ArxNet'):
        monkeypatch.setattr(tr, name, forbidden)
    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', optimizer)
    monkeypatch.setattr(tr, 'train_step', train_step)
    monkeypatch.setattr(tr, 'encode', encode)
    monkeypatch.setattr(np.random, 'SeedSequence', seed)
    monkeypatch.setattr(np.random, 'default_rng', shuffle)
    monkeypatch.setattr(torch, 'set_num_threads', lambda count: None)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', forbidden)
    monkeypatch.setattr(spn.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(app, 'parse', lambda value: config if parse(value).method == METHOD else
                        pytest.fail('new config not parsed'))
    original_import = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        assert name != 'secrets' and not name.startswith('cipher_lab.ciphers')
        return original_import(name, *args, **kwargs)

    source = Path(str(config.source_root))
    before = {p: sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    monkeypatch.setattr(builtins, '__import__', guarded)
    root, run_id = tmp_path / 'destination', METHOD+'-fake'
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
        'configs/public-relations-speck-r7.json', '--root', str(root), '--id', run_id]
        ) == (4 if broken else 0)
    saved: Any = read_saved(root, run_id)
    assert saved['policy']['real_blocks'] == saved['policy']['null_words'] == 0
    assert saved['policy']['optimizer_updates'] == 12 and saved['policy']['forward_rows'] == 42
    assert before == {p: sha256(p.read_bytes()).hexdigest()
                      for p in source.rglob('*') if p.is_file()}
    summary = saved['summary']
    if broken:
        assert saved['status'] == 'FAILED' and reads == ['train', 'dev']
        assert summary['test'] == {} and loads == ['raw']
        assert [m.mode for m in models] == ['raw', 'relation']
        return
    assert reads == ['train', 'dev', 'test']
    assert seeds == [26111741] * 3 and domains == [[26111743, 0, 1], [26111743, 0, 2]] * 3
    assert orders == {mode: [[2, 0], [3, 1], [1, 3], [0, 2]] for mode in config.modes}
    assert predicted == [(mode, 'dev') for mode in config.modes for _ in range(2)] + [
        (mode, 'test') for mode in config.modes]
    for schedule in rates.values():
        assert schedule == pytest.approx([.001, .000775, .000325, .0001])
    for phase in ('attempted', 'completed'):
        assert [saved['counts'][f'{phase}_{field}'] for field in (
            'optimizer_updates', 'forward_rows', 'real_blocks', 'null_words')] == [12, 42, 0, 0]
    assert [fit['best_epoch'] for fit in summary['fits']] == [1, 2, 1]
    assert [fit['persisted_reload']['epoch'] for fit in summary['fits']] == [1, 2, 1]
    assert all([curve['dev']['groups'] for curve in fit['curves']] == [2, 2]
               for fit in summary['fits'])
    for mode, parameters, relation_sha in zip(config.modes, (85025, 86017, 86017),
            (None, RELATION_SHA, MISWIRED_SHA), strict=True):
        graph = summary['models'][f'SPECK-{mode}-best']
        graph_sha = graph.pop('sha256')
        assert graph_sha == sha256(canonical(graph).encode()).hexdigest()
        assert graph['parameter_count'] == parameters
        actual_relation_sha = (graph.get('relation') or {}).get('relations', {}).get('sha256')
        assert actual_relation_sha == relation_sha
    test = summary['test']['SPECK']
    assert [test['modes'][mode]['accuracy'] for mode in config.modes] == [.5, 1., 0.]
    for label, gain, only in (('B-A', .5, 1), ('B-C', 1., 2)):
        pair = test['paired'][label]
        assert pair['accuracy_gain'] == gain and pair['correctness']['wired_only'] == only
        assert pair['bce_difference']['n'] == 2 and pair['bce_difference']['mean'] > 0
    assert summary['matched_policy']['optimizer']['name'] == 'Adam'
    assert summary['matched_policy']['selection'] == 'minimum full DEV BCE; earliest tie'
    for split, raw_panel in panels.items():
        assert (root / 'data' / run_id / 'dataset' / f'SPECK-{split}.npz').read_bytes() == raw_panel
    assert '|B relation|86017|' in (root/'result'/run_id/'report.md').read_text(encoding='utf-8')


@pytest.mark.parametrize(('partial', 'c_bce', 'dev_comparison'), [
    (False, 1.0, 'B-A = -0.25, B-C = -0.5. Both differences are negative.'),
    (False, .5, 'B-A = -0.25, B-C = 0. The differences are not both negative.'),
    (True, 1.0, 'B-A = UNKNOWN, B-C = UNKNOWN.'),
])
def test_saved_report_displays_every_dev_point_and_omits_partial_train(
        partial: bool, c_bce: float, dev_comparison: str) -> None:
    from cipher_lab_plugins.innovation1 import report

    modes = ('raw', 'relation', 'miswired')
    fits: list[dict[str, Any]] = [dict(id=f'SPECK-{mode}-best', best_epoch=1, best_bce=best,
        sha256='a'*64,
        curves=[dict(epoch=e, dev=dict(bce=7.5 if e == 10 else best, groups=1_000_000),
                     train=dict(completed=1800, loss_sum=1800*3., unknown_losses=0))
                for e in range(1, 11)]) for mode, best in zip(modes, (.75, .5, c_bce), strict=True)]
    if partial:
        fits[-1]['curves'][-1].update(dev=None,
            train=dict(completed=1700, loss_sum=1700*123., unknown_losses=0))
    graphs = {f'SPECK-{mode}-best': dict(parameter_count=count, sha256='b'*64,
        relation={'relations': {'sha256': relation_sha}} if relation_sha else None)
        for mode, count, relation_sha in zip(modes, (85025, 86017, 86017),
                                           (None, RELATION_SHA, MISWIRED_SHA), strict=True)}
    scores = {mode: dict(bce=.6 + i/10, accuracy=.55 + i/10) for i, mode in enumerate(modes)}
    saved = dict(status='STOPPED' if partial else 'SUCCEEDED', recipe=RECIPE,
        run_id='report-only', counts={'completed_real_blocks': 0, 'completed_null_words': 0},
        summary=dict(fits=fits, models=graphs, test={} if partial else {
            'SPECK': dict(modes=scores, paired={'B-A': {}, 'B-C': {}})}))
    files = report.render_public_relations(saved)
    assert set(files) == {'index.html', 'report.md', 'source.json'}
    page, md = files['index.html'].decode(), files['report.md'].decode()
    assert page.count(' DEV BCE=') == (29 if partial else 30)
    assert page.count(' TRAIN online BCE=') == (29 if partial else 30)
    assert 'BCE range 0..7.5' in page and 'TRAIN online BCE=123' not in page
    for text in ('85025', '86017', RELATION_SHA, MISWIRED_SHA, '71.1319%',
                 'non-matched', '0 new cipher blocks', 'B-A', 'B-C'):
        assert text in md
    assert ('|UNKNOWN|UNKNOWN|' in md) is partial
    for text in ('Primary comparison: selected full DEV BCE',
                 'Only two negative differences support continuing research',
                 'do not establish statistical significance', dev_comparison,
                 '`accuracy_gain` is B minus comparator',
                 '`bce_difference` is comparator minus B'):
        assert text in md and text in page
    assert json.loads(files['source.json'])['run_id'] == 'report-only'


