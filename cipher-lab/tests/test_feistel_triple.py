"""Artificial protocol checks only: no dataset, device or network execution."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from cipher_lab_plugins.arx_pairs import application, config, led_device

ROOT = Path(__file__).parents[1] / 'configs'
METHOD = 'feistel-triple-src-v1'


@pytest.mark.parametrize('stem', ['simon-r13', 'simeck-r16'])
def test_exact_recipe(stem: str) -> None:
    original = json.loads((ROOT / f'resnet-{stem}-matched.json').read_text())
    old = config.parse(original)
    value = json.loads((ROOT / 'feistel-pairs' / f'{stem}.json').read_text())
    cfg = config.parse(value)
    assert cfg.method == cfg.namespace == METHOD and cfg.tasks == old.tasks
    assert old.modes == ('resnet',) and cfg.modes == ('A', 'B', 'C')
    assert (cfg.init_seed, cfg.shuffle_seed, cfg.sample_seed) == (26121461, 26121463, 26111742)
    assert (cfg.train, cfg.dev, cfg.test) == (9000000, 1000000, 262144)
    assert (cfg.batch, cfg.eval_batch, cfg.epochs) == (5000, 4096, 10)
    for key in value:
        with pytest.raises(ValueError):
            config.parse({k: v for k, v in value.items() if k != key})
    for change in [dict(device='cpu'), dict(train=9000000.), dict(modes=['A']),
                   dict(ciphers=['SIMON', 'SIMECK']), dict(source_run_sha256='0'*64),
                   dict(source_root='other'), dict(shuffle_seed=0)]:
        with pytest.raises(ValueError):
            config.parse(value | change)


def test_cli_denied_before_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = Mock(side_effect=RuntimeError)
    monkeypatch.setattr(led_device, 'check_led_device', gate)
    args = ['--config', str(ROOT / 'feistel-pairs/simon-r13.json')]
    assert application.main(['check', *args]) == 0
    gate.assert_not_called()
    assert application.main(['run', *args, '--root', '.', '--id', METHOD+'-test']) == 4
    gate.assert_called_once_with()


def test_matched_binding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cipher_lab_plugins.arx_pairs import saved, saved_spn

    cfg = config.FEISTEL_CONFIGS[1]
    recipe = json.loads((ROOT / 'innovation1-four-task-single-pair.json').read_text())

    def bind(matched: config.Config, dest: Path, run_id: str) -> Any:
        assert matched.method == config.FEISTEL_RESNET_METHOD and matched.tasks == cfg.tasks
        refs = [(None, None, getattr(cfg, s), json.dumps(dict(recipe=recipe, cipher='SIMON',
                 namespace=recipe['namespace'], split=s))) for s in ('train', 'dev', 'test')]
        return Mock(records=(), refs=refs)

    monkeypatch.setattr(saved_spn.SpnSavedPanels, 'bind', bind)
    panels = saved.bind_feistel(cfg, tmp_path, 'new')
    assert len(panels.refs) == 3
    recipe['seeds']['sample'] += 1
    with pytest.raises(ValueError, match='INVALID_SOURCE'):
        saved.bind_feistel(cfg, tmp_path, 'new')


def test_third_arm_must_match() -> None:
    from cipher_lab_plugins.arx_pairs import feistel_pair as fp

    curve: dict[str, Any] = dict(epoch=1)
    fits: list[dict[str, Any]] = [dict(curves=[])]
    from hashlib import sha256

    expected = sha256(b'order').hexdigest()
    fp.bind_order(fits, curve, b'order', expected)
    fits[0]['curves'].append(curve)
    fits.extend([dict(curves=[curve]), dict(curves=[])])
    fp.bind_order(fits, dict(epoch=1), b'order', expected)
    with pytest.raises(ValueError):
        fp.bind_order(fits, dict(epoch=1), b'wrong', sha256(b'wrong').hexdigest())


def test_paired_sign_and_interval() -> None:
    from cipher_lab_plugins.arx_pairs import feistel_pair as fp

    # Legacy paired_scores reports baseline minus treatment for BCE only.
    pair = dict(accuracy_gain=.125, correctness=dict(generic_only=1, wired_only=3),
                bce_difference=dict(n=16, mean=.03125, paired_mean_se=.01))
    delta = fp.delta(pair)
    assert delta['accuracy_pp'] == 12.5 and delta['bce'] == -.03125
    for k in ('accuracy_pp', 'bce'):
        lo, hi = delta[k+'_ci95']
        assert lo < delta[k] < hi


@pytest.mark.parametrize('fault', ['', 'initial', 'identity', 'timeout', 'denied', 'late',
                                   'order-A', 'order-C', 'domain'])
def test_fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
                  capsys: pytest.CaptureFixture[str]) -> None:
    from dataclasses import asdict, replace
    from hashlib import sha256
    from types import SimpleNamespace
    from typing import cast

    import numpy as np
    import torch
    from cipher_lab_plugins.arx_pairs import feistel_pair as fp
    from cipher_lab_plugins.arx_pairs import saved, training

    from cipher_lab import execution
    from cipher_lab.artifacts import RunStore, read_saved

    cfg = replace(config.FEISTEL_CONFIGS[0], device='cpu', train=2, dev=2, test=2,
                  batch=2, epochs=2)
    monkeypatch.setattr(fp, 'FEISTEL_CONFIGS', (cfg,))
    monkeypatch.setattr(application, 'parse', lambda _: cfg)
    events: list[str] = []
    clock = [0.]
    nets: list[torch.nn.Module] = []
    panels = {s: dict(sha256=sha256(s.encode()).hexdigest(), groups=2)
              for s in ('train', 'dev', 'test')}

    def panel(split: str) -> Any:
        events.append(split)
        if split == 'test':
            assert len(nets) == 3 and all(not m.training and not m.w.requires_grad for m in nets)
        return (split.encode(), np.zeros((2, 2, 8), dtype=np.uint8),
                np.array([[0], [1]], dtype=np.uint8), panels[split]['sha256'])

    reuse = dict(source_run_id=cfg.source_run_id, source_run_sha256=cfg.source_run_sha256,
                 task=asdict(cfg.tasks[0]), test_previously_observed=True, panels=panels)
    monkeypatch.setattr(saved, 'bind_feistel', lambda *a: SimpleNamespace(panel=panel, reuse=reuse))
    monkeypatch.setattr(training, 'sample_pairs', lambda *a, **kw: pytest.fail('new data'))

    def gate() -> dict[str, object]:
        events.append('gate')
        if fault == 'denied' and events.count('gate') == 4:
            raise RuntimeError
        return dict(physical_index=0, uuid='GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
                    free_mib=24000, utilization_pct=30)

    def arm(mode: str, task: config.Task, seed: int) -> Any:
        assert 'step' not in events and cfg.modes[len(nets)] == mode and seed == cfg.init_seed
        events.append(mode)
        storage = torch.nn.Module()
        fill = float(fault == 'initial' and mode == 'C')
        storage.w = torch.nn.Parameter(torch.full((85121,), fill))
        nets.append(storage)

        def fixture(_: Any) -> Any:
            events.append('DEV' if storage.w.requires_grad else 'TEST')
            return torch.tensor([[-1.], [1.]]) if mode == 'B' else torch.zeros((2, 1))

        return storage, fixture, fp.graph(mode, task)

    def step(*args: Any, **kwargs: Any) -> float:
        assert len(nets) == 3 and args[0] is nets[events.count('step') // cfg.epochs]
        events.append('step')
        assert callable(kwargs['forward'])
        for kind, amount in [('optimizer_updates', 1), ('forward_rows', 2)]:
            args[5].reserve(kind, amount)
            args[5].complete(kind, amount)
        if fault == 'timeout':
            clock[0] = 1800.
        return .7

    monkeypatch.setattr(led_device, 'check_led_device', gate)
    monkeypatch.setattr(fp, 'initialize_arm', arm)
    monkeypatch.setattr(training, 'train_step', step)
    monkeypatch.setattr(training, 'make_optimizer', lambda *a: SimpleNamespace(param_groups=[{}]))
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    meter = execution.Meter
    monkeypatch.setattr(execution, 'Meter', lambda p, c, rss: meter(
        p, replace(c, wall=lambda: clock[0]), lambda: 1))
    if fault.startswith('order-'):
        bind = fp.bind_order

        def corrupt(fits: Any, curve: Any, order: Any, *args: Any) -> None:
            if (len(fits), curve['epoch']) == ((1, 1) if fault == 'order-A' else (3, 2)):
                order = order[::-1].copy()
            bind(fits, curve, order, *args)

        monkeypatch.setattr(fp, 'bind_order', corrupt)
    if fault == 'domain':
        protocol = fp.protocol
        monkeypatch.setattr(fp, 'protocol', lambda c: dict(protocol(c), shuffle_domain=0))
    if fault == 'identity':
        from cipher_lab_plugins.innovation1.checkpoint import encode

        monkeypatch.setattr(training, 'encode', lambda meta, state: encode(
            dict(meta, mode='B') if meta['mode'] == 'C' else meta, state))
    if fault == 'late':
        monkeypatch.setattr(RunStore, 'write_report_files', lambda *a: clock.__setitem__(0, 7200.))
    run_id = METHOD+'-fake'
    code = application.main(['run', '--root', str(tmp_path), '--id', run_id,
                             '--config', str(ROOT / 'feistel-pairs/simeck-r16.json')])
    record = cast(dict[str, Any], read_saved(tmp_path, run_id))
    summary = record['summary']
    assert code == (3 if fault in ('timeout', 'late') else 4 if fault else 0), (events, summary)
    receipt = f'FEISTEL_FINAL_BUDGET_OK id={run_id} run_sha256={record["run_sha256"]}'
    assert (receipt in capsys.readouterr().out) == (not fault)
    if fault and fault != 'late':
        assert not summary['test'] and 'test' not in events
        steps = {'initial': 0, 'identity': 6, 'timeout': 1, 'denied': 4,
                 'order-A': 0, 'order-C': 5, 'domain': 0}
        if fault in ('initial', 'domain'):
            assert not summary['fits'] and events.count('gate') == 1
        assert events.count('step') == steps[fault]
        return
    assert events == ['gate', 'train', 'dev', 'A', 'B', 'C'] + [
        'gate', 'step', 'DEV', 'step', 'DEV']*3 + ['test', 'TEST', 'TEST', 'TEST']
    for epoch, expected in enumerate(summary['order_plan_sha256'], 1):
        rng = np.random.default_rng(np.random.SeedSequence([cfg.shuffle_seed, 1, epoch]))
        assert expected == sha256(rng.permutation(np.arange(cfg.train))).hexdigest()
        assert all(f['curves'][epoch-1]['order_sha256'] == expected for f in summary['fits'])
    assert all(f['best_epoch'] == 1 for f in summary['fits'])
    for key in ('B-A', 'B-C'):
        d = summary['test']['SIMECK']['paired'][key]
        assert d['accuracy_pp'] == 50 and d['bce'] < 0
    for name in ('models', 'representations'):
        assert f'cipher_lab/{name}/feistel_pair.py' in record['source']
    assert 'B-C' in fp.render_feistel(record)['report.md'].decode()
    delta = summary['test']['SIMECK']['paired']['B-C']
    delta['accuracy_pp'] = 0
    with pytest.raises(ValueError):
        fp.render_feistel(record)
    delta['accuracy_pp'] = 50.
    summary['fits'][2]['persisted_reload']['sha256'] = '0'*64
    with pytest.raises(ValueError):
        fp.render_feistel(record)
