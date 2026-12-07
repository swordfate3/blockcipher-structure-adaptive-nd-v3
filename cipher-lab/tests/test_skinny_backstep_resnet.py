"""Task 1: artificial JSON/NPZ and fake execution only; no numerical gate."""
from __future__ import annotations

import inspect
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

import pytest
from test_spn_resnet_pairs import fake_resnet as spn_fake_resnet

METHOD = 'skinny-backstep-resnet-pairs-src-v1'


@pytest.fixture
def fake_resnet(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    return cast(dict[str, Any], getattr(spn_fake_resnet, '__wrapped__')(monkeypatch))


def test_config_and_matched_recipe() -> None:
    from cipher_lab_plugins.arx_pairs import config
    assert getattr(config, 'BACKSTEP_RESNET_METHOD', None) == METHOD
    raw = json.loads(Path('configs/resnet-skinny-r8-matched.json').read_bytes())
    new = json.loads(Path('configs/resnet-skinny-r8-backstep-matched.json').read_bytes())
    assert new == dict(raw, method=METHOD, namespace=METHOD)
    selected = config.parse(new)
    assert selected.modes == ('resnet',) and selected.tasks == config.parse(raw).tasks
    assert set(asdict(selected)) == set(asdict(config.Config()))
    for cipher in (['PRESENT'], ['LEA'], ['SKINNY', 'PRESENT'], []):
        with pytest.raises(ValueError, match='INVALID_CONFIG'):
            config.parse(dict(new, ciphers=cipher))
    with pytest.raises(ValueError, match='INVALID_CONFIG'):
        config.parse(dict(new, source_raw_root='forbidden'))


def test_backstep_signature_and_inert_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab.representations import input as mod
    parameter = inspect.signature(mod.public_backstep).parameters['pair_count']
    assert parameter.default == 4 and parameter.kind == inspect.Parameter.KEYWORD_ONLY
    # Stop at validation: successful operator arithmetic belongs exclusively to Task 2.
    calls: list[dict[str, Any]] = []

    def validate(bits: Any, **kw: Any) -> None:
        calls.append(kw)
        raise RuntimeError('INERT_STOP')

    monkeypatch.setattr(mod, 'validate_bits', validate)
    for kwargs, expected in (({}, 4), ({'pair_count': 1}, 1), ({'pair_count': 4}, 4)):
        with pytest.raises(RuntimeError, match='INERT_STOP'):
            mod.public_backstep(None, 8, **kwargs)  # type: ignore[arg-type]
        assert calls[-1] == dict(pair_count=expected)
    for bad in (True, False, 0, 2, 3, 5, 1.0, '1', None):
        with pytest.raises(ValueError):
            mod.public_backstep(None, 8, pair_count=bad)  # type: ignore[arg-type]
    assert len(calls) == 3


def raw_graph() -> dict[str, Any]:
    from cipher_lab_plugins.innovation1.checkpoint import canonical
    graph = dict(architecture='author-resnet-connected-spn-v1', block_words=2,
        input_channels=4, word_bits=32, filters=32, depth=3, kernel_size=3,
        stem_kernel_size=1, batch_norm=dict(eps=.001, momentum=.01, affine=True,
        track_running_stats=True), flatten='position-major/channel-minor', hidden=64,
        parameter_count=85025, cipher='SKINNY', variant='SKINNY64/64', input_view='raw',
        xor=False, permutation=False, skinny_backstep=False)
    return dict(graph, sha256=sha256(canonical(graph).encode()).hexdigest())


def backstep_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch
                     ) -> tuple[Any, dict[str, bytes], Path]:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.innovation1.layout_probe.config import FilePin
    from test_spn_resnet_pairs import source_fixture

    from cipher_lab.artifacts import RunStore
    config, payloads = source_fixture(tmp_path, monkeypatch, 'SKINNY')
    config = replace(config, epochs=1)
    reuse = mod.SpnSavedPanels.bind(config, tmp_path/'unused', 'unused').reuse
    root = tmp_path/'RAW'
    monkeypatch.setattr(mod, 'RAW_ROOT', str(root))
    store = RunStore.claim(root, mod.RAW_ID, output_bytes=10000000,
                           source_supplier=lambda: {'fake/source.py': '0'*64})
    for split, payload in payloads.items():
        store.write_dataset('SKINNY-'+split, payload)
    best = dict(id='SKINNY-resnet-best', best_epoch=1, best_bce=.69,
                ref='model/SKINNY-resnet-best.pt', sha256='1'*64,
                curves=[dict(epoch=1, train=dict(completed=2, loss_sum=1.4,
                                                unknown_losses=0), dev=dict(bce=.69))])
    store.finalize(dict(status='SUCCEEDED', recipe=config.to_dict(), counts=dict(
        attempted_optimizer_updates=2, completed_optimizer_updates=2,
        attempted_forward_rows=8, completed_forward_rows=8,
        attempted_real_blocks=0, completed_real_blocks=0,
        attempted_null_words=0, completed_null_words=0), summary=dict(
        method=config.method, fits=[best], models={'SKINNY-resnet-best': raw_graph()},
        test={'SKINNY': dict(accuracy=.37, bce=.72, groups=2)}, reuse=reuse)))
    path = root/'data'/mod.RAW_ID/'run.json'
    record = json.loads(path.read_bytes())
    record['artifacts'][best['ref']] = dict(kind='model', bytes=1, sha256=best['sha256'])
    raw = json.dumps(record).encode()
    path.write_bytes(raw)
    monkeypatch.setattr(mod, 'RAW_PIN', FilePin(len(raw), sha256(raw).hexdigest()))
    return replace(config, method=METHOD, namespace=METHOD), payloads, path


def test_bind_raw_json_only_detached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    config, payloads, _ = backstep_fixture(tmp_path, monkeypatch)
    calls: list[str] = []
    original = getattr(mod, '_pinned')

    def pinned(path: Path, *args: Any) -> Any:
        calls.append(str(path))
        assert path.name == 'run.json'
        return original(path, *args)

    monkeypatch.setattr(mod, '_pinned', pinned)
    reader = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    assert len(calls) == 4 and sum(mod.RAW_ID in p for p in calls) == 1
    baseline = reader.reuse['raw_baseline']
    assert baseline['test']['accuracy'] == .37 and baseline['best']['best_epoch'] == 1
    baseline['test']['accuracy'] = 0
    assert reader.reuse['raw_baseline']['test']['accuracy'] == .37
    monkeypatch.setattr(mod, '_pinned', original)
    from zipfile import ZipFile
    original_open = ZipFile.open

    def safe_open(self: Any, name: Any, *args: Any, **kw: Any) -> Any:
        assert getattr(name, 'filename', name) != 'logits.npy'
        return original_open(self, name, *args, **kw)

    monkeypatch.setattr(ZipFile, 'open', safe_open)
    for split in ('train', 'dev', 'test'):
        assert reader.panel(split)[0] == payloads[split]


@pytest.mark.parametrize('bad', ['recipe', 'status', 'method', 'model', 'graph_hash',
    'bn', 'transform', 'panels', 'source', 'count', 'artifact', 'raw_pin',
    'raw_root_alias', 'raw_id_alias', 'raw_reparse', 'raw_parent_reparse'])
def test_raw_rejects_before_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                  bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from test_lea_resnet_pairs import mock_reparse_marker

    from cipher_lab.artifacts import RunStore
    config, _, path = backstep_fixture(tmp_path, monkeypatch)
    destination, run_id = tmp_path/'new', METHOD+'-fake'
    if bad == 'raw_root_alias':
        destination = tmp_path/'RAW'
    elif bad == 'raw_id_alias':
        run_id = mod.RAW_ID
    elif bad in ('raw_reparse', 'raw_parent_reparse'):
        mock_reparse_marker(monkeypatch, path if bad == 'raw_reparse' else tmp_path/'RAW')
    elif bad == 'raw_pin':
        monkeypatch.setattr(mod, 'RAW_PIN', replace(mod.RAW_PIN, sha256='f'*64))
    else:
        record = json.loads(path.read_bytes())
        if bad == 'recipe':
            record['recipe']['init_seed'] += 1
        elif bad == 'status':
            record['status'] = 'FAILED'
        elif bad == 'method':
            record['summary']['method'] = METHOD
        elif bad in ('model', 'graph_hash', 'bn', 'transform'):
            graph = record['summary']['models']['SKINNY-resnet-best']
            if bad == 'model':
                graph['depth'] = 4
            elif bad == 'graph_hash':
                graph['sha256'] = 'f'*64
            elif bad == 'bn':
                graph['batch_norm']['eps'] = .01
            else:
                graph['column_gather'] = True
        elif bad == 'panels':
            record['summary']['reuse']['panels']['test']['sha256'] = 'f'*64
        elif bad == 'source':
            record['summary']['reuse']['source_records']['K']['sha256'] = 'f'*64
        elif bad == 'count':
            record['counts']['completed_forward_rows'] += 1
        else:
            record['artifacts']['dataset/SKINNY-train.npz']['sha256'] = 'f'*64
        raw = json.dumps(record).encode()
        path.write_bytes(raw)
        monkeypatch.setattr(mod, 'RAW_PIN', replace(mod.RAW_PIN, bytes=len(raw),
                                                   sha256=sha256(raw).hexdigest()))
    claims: list[str] = []

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        claims.append('claim')
        raise AssertionError('preflight must precede claim')

    monkeypatch.setattr(RunStore, 'claim', forbidden)
    with pytest.raises(ValueError):
        mod.SpnSavedPanels.bind(config, destination, run_id)
    cfg = tmp_path/'config.json'
    cfg.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                               if k not in ('tasks', 'modes')}))
    assert app.main(['run', '--config', str(cfg), '--root', str(destination),
                     '--id', run_id]) == 4
    assert not claims and not (tmp_path/'new'/'data').exists()


def test_renderer_pure_actual_raw_not_m(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import copy

    from cipher_lab_plugins.innovation1 import report
    renderer = getattr(report, 'render_skinny_backstep_resnet')
    saved = dict(run_id='fake', status='FAILED', recipe={}, source={}, counts={},
        summary=dict(reuse=dict(raw_baseline=dict(test=dict(accuracy=.37, bce=.72),
            curves=[dict(epoch=1, dev=dict(bce=.71))]), baseline=dict(test=dict(
            accuracy=.56, bce=.67))), fits=[], test={}))
    before = copy.deepcopy(saved)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('pure renderer; never old raw renderer')

    monkeypatch.setattr(report, 'render_spn_resnet_pairs', forbidden)
    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    monkeypatch.setattr(builtins, '__import__', forbidden)
    files = renderer(saved)
    assert saved == before and set(files) == {'report.md', 'index.html', 'source.json'}
    md = files['report.md'].decode()
    for text in ('37.0000000000%', 'UNKNOWN', 'public_backstep', '85025', 'previously observed',
                 'not blind', 'single initialization', 'not formal SOTA', '0.71'):
        assert text in md
    assert 'no public backstep' not in md and '56.0000000000%' not in md


def test_fake_cli_closure_original_reload_late_test(tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch, fake_resnet: dict[str, Any]) -> None:
    import builtins

    import torch
    from cipher_lab_plugins.arx_pairs import application as app
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources
    from test_lea_resnet_pairs import fake_meter

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    config, payloads, _ = backstep_fixture(tmp_path, monkeypatch)
    events = fake_resnet
    sequence: list[str] = []
    closures: list[Any] = []
    optimizers: list[Any] = []
    original_optimizer = getattr(tr, 'make_optimizer')
    original_decode = getattr(tr, 'decode_state')
    reloads: list[Any] = []

    def decode(raw: Any, expected: Any, template: Any, fixed: Any) -> Any:
        assert list(fixed) == []
        assert sum(name.startswith(('mean', 'var', 'count')) for name in template) == 24
        reloads.append(expected())
        return original_decode(raw, expected, template, fixed)

    def optimizer(model: Any, lr: float) -> Any:
        assert model is events['models'][0]
        optimizers.append(model)
        return original_optimizer(model, lr)

    def backstep(bits: Any, rounds: int, *, pair_count: int = 4) -> Any:
        assert rounds == 8 and pair_count == 1 and bits.shape[1:] == (1, 2, 64)
        sequence.append('backstep')
        before = bits.clone()
        transformed = bits.clone()  # Artificial identity, NOT the actual operator.
        assert torch.equal(bits, before) and transformed is not bits
        return transformed

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kwargs: Any) -> float:
        assert model is events['models'][0] and task.cipher == 'SKINNY'
        forward = kwargs['forward']
        closures.append(forward)
        assert forward.__defaults__[0] is model and forward.__defaults__[1] == 8
        model.train()
        forward(x)
        sequence.append('train')
        meter.reserve('optimizer_updates', 1)
        meter.reserve('forward_rows', len(x))
        meter.complete('forward_rows', len(x))
        meter.complete('optimizer_updates', 1)
        for _, buffer in model.named_buffers():
            buffer += 1  # Fake learned BN state, no real BN computation.
        events['steps'] += 1
        return .7

    original_panel = mod.SpnSavedPanels.panel

    def panel(reader: Any, split: str) -> Any:
        sequence.append(split)
        if split == 'test':
            assert events['loads'] == 1 and events['steps'] == 2
            model = events['models'][0]
            assert not model.training and not model.weight.requires_grad
            assert len(list(model.named_buffers())) == 24
        return original_panel(reader, split)

    original_import = builtins.__import__

    def guarded(name: str, *args: Any, **kw: Any) -> Any:
        assert name != 'secrets' and not name.startswith('cipher_lab.ciphers')
        return original_import(name, *args, **kw)

    monkeypatch.setattr(tr, 'public_backstep', backstep)
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(tr, 'decode_state', decode)
    monkeypatch.setattr(tr, 'make_optimizer', optimizer)
    monkeypatch.setattr(mod.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    before = {str(p): sha256(p.read_bytes()).hexdigest()
              for root in ('M', 'A', 'K', 'RAW') for p in (tmp_path/root).rglob('*') if p.is_file()}
    cfg = tmp_path/'config.json'
    cfg.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                               if k not in ('tasks', 'modes')}))
    destination, run_id = tmp_path/'new', METHOD+'-artificial'
    monkeypatch.setattr(builtins, '__import__', guarded)
    assert app.main(['run', '--config', str(cfg), '--root', str(destination),
                     '--id', run_id]) == 0
    saved: Any = read_saved(destination, run_id)
    assert saved['status'] == 'SUCCEEDED'
    assert sequence == ['train', 'dev', 'backstep', 'train', 'backstep', 'train',
                        'backstep', 'test', 'backstep']
    assert len(events['models']) == len(optimizers) == events['loads'] == 1
    assert closures[0] is closures[1] and len(reloads) == 1
    for name, buffer in events['models'][0].named_buffers():
        assert buffer.item() == (3 if name.startswith('var') else 2)
    assert saved['counts']['completed_optimizer_updates'] == 2
    assert saved['counts']['completed_forward_rows'] == 8
    assert saved['counts']['completed_real_blocks'] == saved['policy']['real_blocks'] == 0
    graph = saved['summary']['models']['SKINNY-resnet-best']
    assert {k: graph[k] for k in ('input_view', 'skinny_backstep', 'backstep_rounds',
        'pair_count', 'xor', 'column_gather')} == dict(input_view='public-backstep',
        skinny_backstep=True, backstep_rounds=8, pair_count=1, xor=False, column_gather=False)
    assert graph['parameter_count'] == 85025
    assert events['metadata'][0]['encoding'] == 'uint8-single-pair-raw-MSB0-v1'
    assert events['metadata'][0]['panels'] == {
        s: sha256(payloads[s]).hexdigest() for s in ('train', 'dev')}
    assert saved['summary']['reuse']['raw_baseline']['test']['accuracy'] == .37
    assert before == {str(p): sha256(p.read_bytes()).hexdigest()
        for root in ('M', 'A', 'K', 'RAW') for p in (tmp_path/root).rglob('*') if p.is_file()}
    assert set(p.name for p in (destination/'result'/run_id).iterdir()) == {
        'report.md', 'index.html', 'source.json'}
    assert 'cipher_lab_plugins/arx_pairs/saved_spn.py' in app._source(spn_panels=True)


@pytest.mark.parametrize('failure', ['reload', 'identity', 'stop', 'cancel'])
def test_new_failure_blocks_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        fake_resnet: dict[str, Any], failure: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved_spn as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from test_lea_resnet_pairs import fake_meter

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Stopped
    config, _, _ = backstep_fixture(tmp_path, monkeypatch)
    reader = mod.SpnSavedPanels.bind(config, tmp_path/'new', 'new')
    store = RunStore.claim(tmp_path/'new', 'new', output_bytes=10000000, needs_models=True,
        model_slots=('SKINNY-resnet-best',), source_supplier=lambda: {'fake/source.py': '0'*64})
    reads: list[str] = []
    original_panel = mod.SpnSavedPanels.panel

    def panel(reader: Any, split: str) -> Any:
        reads.append(split)
        return original_panel(reader, split)

    def step(*args: Any, **kwargs: Any) -> float:
        if failure == 'stop':
            raise Stopped('WALL_LIMIT')
        if failure == 'cancel':
            raise KeyboardInterrupt
        return .7

    def reject(*args: Any, **kwargs: Any) -> Any:
        raise ValueError('ARTIFICIAL_RELOAD_FAILURE')

    monkeypatch.setattr(mod.SpnSavedPanels, 'panel', panel)
    monkeypatch.setattr(tr, 'public_backstep', lambda bits, rounds, **kw: bits)
    monkeypatch.setattr(tr, 'train_step', step)
    if failure == 'reload':
        monkeypatch.setattr(tr, 'decode_state', reject)
    if failure == 'identity':
        monkeypatch.setattr(store, 'current_source_identity', lambda: {'changed': 'f'*64})
    result = tr.run(config, store, fake_meter(), device='cpu', saved_panels=reader)
    assert result['status'] == ('STOPPED' if failure in ('stop', 'cancel') else 'FAILED')
    assert 'test' not in reads and not result['summary']['test']


def test_static_check_inert_child(tmp_path: Path) -> None:
    from test_arx_pairs_plugin import test_static_check_child_blocks_science_processes_and_writes
    test_static_check_child_blocks_science_processes_and_writes(
        tmp_path, 'configs/resnet-skinny-r8-backstep-matched.json')
