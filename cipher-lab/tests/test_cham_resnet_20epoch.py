"""Portable artificial source epochs and inert training; no historical binary or real NN."""
from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from test_cham_resnet_pairs import METHOD, SOURCE_ID, source_fixture


def test_formal_config_only_extends_epochs() -> None:
    from cipher_lab_plugins.arx_pairs.config import parse
    old = json.loads(Path('configs/resnet-cham-r25-matched.json').read_bytes())
    new = json.loads(Path('configs/resnet-cham-r25-20epoch-matched.json').read_bytes())
    assert new == dict(old, epochs=20)
    config = parse(new)
    assert config.epochs*(config.train//config.batch) == 10240
    assert config.epochs*(config.train+config.dev)+config.test == 23855104


@pytest.mark.parametrize('epochs', [2, 4])
def test_source_epochs_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   epochs: int) -> None:
    from cipher_lab_plugins.arx_pairs.saved import SavedPanels
    config, _ = source_fixture(tmp_path, monkeypatch)
    reader = SavedPanels.bind(replace(config, epochs=epochs), tmp_path/'new', 'new')
    assert reader.reuse['source_recipe']['epochs'] == 2
    for baseline in reader.reuse['baselines'].values():
        assert baseline['fit']['best_epoch'] == 2
        assert [c['epoch'] for c in baseline['fit']['curves']] == [1, 2]


@pytest.mark.parametrize('mode', ['generic', 'wired'])
@pytest.mark.parametrize('bad', ['extra', 'missing', 'sequence', 'best', 'tie'])
def test_source_curves_use_source_epochs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        mode: str, bad: str) -> None:
    from cipher_lab_plugins.arx_pairs import saved as mod
    config, _ = source_fixture(tmp_path, monkeypatch)
    path = Path(config.source_root)/'data'/SOURCE_ID/'run.json'
    record = json.loads(path.read_bytes())
    fit = next(f for f in record['summary']['fits'] if f['id'] == f'CHAM-{mode}-best')
    if bad == 'extra':
        fit['curves'] += [dict(fit['curves'][-1], epoch=e) for e in (3, 4)]
    elif bad == 'missing':
        fit['curves'].pop()
    elif bad == 'sequence':
        fit['curves'][-1]['epoch'] = 3
    elif bad == 'best':
        fit['best_epoch'] = 3
    else:
        fit['curves'][0]['dev']['bce'] = fit['best_bce']
    raw = json.dumps(record).encode()
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    monkeypatch.setattr(mod, 'CHAM_RUN_PIN', (len(raw), digest))
    with pytest.raises(ValueError, match='INVALID_SOURCE'):
        mod.SavedPanels.bind(replace(config, epochs=4, source_run_sha256=digest),
                             tmp_path/'new', 'new')


@pytest.mark.parametrize('changes', [dict(batch=4), dict(eval_batch=4), dict(lr=.002),
    dict(init_seed=1), dict(sample_seed=1), dict(shuffle_seed=1), dict(train=8),
    dict(dev=4), dict(test=4)])
def test_other_recipe_checks_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       changes: dict[str, Any]) -> None:
    from cipher_lab_plugins.arx_pairs.saved import SavedPanels
    config, _ = source_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='INVALID_SOURCE'):
        SavedPanels.bind(replace(config, epochs=4, **changes), tmp_path/'new', 'new')


@pytest.mark.parametrize('epochs,updates,rows', [(10, '5120', '12058624'),
    (20, '10240', '23855104'), (None, 'UNKNOWN', 'UNKNOWN')])
def test_saved_recipe_report_budget(epochs: int | None, updates: str, rows: str) -> None:
    from cipher_lab_plugins.innovation1.report import render_lea_resnet_pairs
    recipe = json.loads(Path('configs/resnet-cham-r25-matched.json').read_bytes())
    if epochs is None:
        recipe = {'method': METHOD}
    else:
        recipe['epochs'] = epochs
    page = render_lea_resnet_pairs(dict(recipe=recipe, run_id='fake', run_ref='fake',
        run_sha256='0'*64))['report.md'].decode()
    assert f'{updates} updates / {rows} forward rows' in page
    assert 'historical generic/wired ArxNet: 10 epochs' in page
    assert f'current ResNet: {epochs if epochs is not None else "UNKNOWN"} epochs' in page
    assert ('non-matched training budget; cosine-period change' in page) == (epochs == 20)
    assert 'not pure wiring ablation' in page and 'not blind' in page and 'not SOTA' in page


@pytest.mark.parametrize('missing', ['epochs', 'train', 'dev', 'test', 'batch'])
def test_incomplete_recipe_budget_unknown(missing: str) -> None:
    from cipher_lab_plugins.innovation1.report import render_lea_resnet_pairs
    recipe = json.loads(Path('configs/resnet-cham-r25-matched.json').read_bytes())
    del recipe[missing]
    page = render_lea_resnet_pairs(dict(recipe=recipe, run_id='fake', run_ref='fake',
        run_sha256='0'*64))['report.md'].decode()
    assert 'UNKNOWN updates / UNKNOWN forward rows' in page
    assert '5120 updates' not in page and '0 updates / 0 forward rows' not in page


@pytest.mark.parametrize('method,epochs', [(METHOD, 20), (METHOD, 10),
    ('lea-resnet-pairs-src-v1', 20)])
def test_saved_curve_viewbox(method: str, epochs: int) -> None:
    import re
    from xml.etree import ElementTree

    from cipher_lab_plugins.innovation1.report import render_lea_resnet_pairs
    curves = [dict(epoch=e, dev=dict(bce=.7)) for e in range(1, epochs+1)]
    baseline = dict(fit=dict(curves=curves[:10]))
    page = render_lea_resnet_pairs(dict(recipe=dict(method=method, epochs=epochs),
        summary=dict(fits=[dict(curves=curves)], reuse=dict(baselines={
            'generic': baseline, 'wired': baseline})), run_id='fake', run_ref='fake',
        run_sha256='0'*64))['index.html'].decode()
    match = re.search(r'<svg[^>]*aria-label="saved DEV and TRAIN online BCE">.*?</svg>', page)
    assert match is not None
    chart = ElementTree.fromstring(match.group())
    width = float(chart.attrib['viewBox'].split()[2])
    points = chart.findall('circle')
    current = [p for p in points if (p.findtext('title') or '').startswith('ResNet epoch=')]
    assert len(current) == epochs
    if method == METHOD:
        assert len(points) == epochs+20  # Both historical 10-epoch baselines remain visible.
        assert all(0 <= float(p.attrib['cx'])+3 <= width for p in points)
    if method != METHOD or epochs == 10:
        assert width == 500


def test_longer_fake_cli_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from cipher_lab_plugins.arx_pairs import saved as mod
    from cipher_lab_plugins.arx_pairs import training as tr
    from cipher_lab_plugins.innovation1 import resources
    from test_lea_resnet_pairs import fake_meter

    import cipher_lab.execution as execution
    from cipher_lab.artifacts import read_saved
    from cipher_lab.cli import main
    config, _ = source_fixture(tmp_path, monkeypatch)
    config = replace(config, epochs=4)
    events: dict[str, Any] = dict(steps=0, loads=0, reads=[], models=[], rates=[])

    class Fake(torch.nn.Module):
        def __init__(self, *, block_words: int) -> None:
            super().__init__()
            assert block_words == 2
            self.weight = torch.nn.Parameter(torch.zeros(1))
            for i in range(24):
                self.register_buffer(f'bn{i}', torch.zeros(1))
            events['models'].append(self)

        def forward(self, x: Any) -> Any:
            assert x.shape[1:] == (1, 2, 64)
            return torch.zeros((len(x), 1))

        def load_state_dict(self, state: Any, strict: bool = True, assign: bool = False) -> Any:
            assert strict and not assign and self is events['models'][0]
            events['loads'] += 1
            result = super().load_state_dict(state, strict=strict, assign=assign)
            assert all(v.item() == 2 for v in self.buffers())  # earliest best, not epoch4
            return result

    def step(model: Any, x: Any, y: Any, task: Any, optimizer: Any, meter: Any,
             **kw: Any) -> float:
        assert model is events['models'][0] and task == config.tasks[0] and not kw.get('forward')
        events['rates'].append(optimizer.param_groups[0]['lr'])
        for v in model.buffers():
            v.add_(1)
        for name, count in (('optimizer_updates', 1), ('forward_rows', len(x))):
            meter.reserve(name, count)
            meter.complete(name, count)
        events['steps'] += 1
        return .7

    original_panel = mod.SavedPanels.panel

    def panel(reader: Any, split: str) -> Any:
        events['reads'].append(split)
        if split == 'test':
            assert events['loads'] == 1 and events['steps'] == 8
            assert all(not m.training and not m.weight.requires_grad for m in events['models'])
        return original_panel(reader, split)

    def forbidden(*a: Any, **kw: Any) -> Any:
        raise AssertionError('real NN/optimizer/cipher/private/backstep forbidden')

    monkeypatch.setattr(tr, 'WordResNet', Fake)
    for name in ('ArxNet', 'SharedM', 'sample_pairs', 'public_backstep', 'card_layout'):
        monkeypatch.setattr(tr, name, forbidden)
    def initialize(factory: Any, seed: int) -> Any:
        assert seed == config.init_seed == 26120411
        return factory()

    monkeypatch.setattr(tr, 'initialized_network', initialize)
    monkeypatch.setattr(tr, 'make_optimizer', lambda model, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(tr, 'train_step', step)
    monkeypatch.setattr(mod.SavedPanels, 'panel', panel)
    monkeypatch.setattr(execution, 'Meter', lambda policy, clocks, rss: fake_meter(policy))
    monkeypatch.setattr(resources, 'production_rss_bytes', lambda: 1)
    path = tmp_path/'config.json'
    path.write_text(json.dumps({k: v for k, v in config.to_dict().items()
                               if k not in ('tasks', 'modes')}))
    root, run_id = tmp_path/'new', METHOD+'-fake20'
    assert main(['run', '--plugin', 'cipher_lab_plugins.arx_pairs.application', '--config',
                 str(path), '--root', str(root), '--id', run_id]) == 0
    value: Any = read_saved(root, run_id)
    assert events['reads'] == ['train', 'dev', 'test'] and len(events['models']) == 1
    assert events['rates'][0] == pytest.approx(.001)
    assert events['rates'][-1] == pytest.approx(.0001) and len(events['rates']) == 8
    assert (value['policy']['optimizer_updates'] ==
            value['counts']['completed_optimizer_updates'] == 8)
    assert value['policy']['forward_rows'] == value['counts']['completed_forward_rows'] == 26
    assert value['counts']['attempted_real_blocks'] == value['counts']['completed_null_words'] == 0
    assert [c['epoch'] for c in value['summary']['fits'][0]['curves']] == [1, 2, 3, 4]
    assert len(value['summary']['reuse']['baselines']['wired']['fit']['curves']) == 2
