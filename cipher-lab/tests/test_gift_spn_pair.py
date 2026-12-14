"""GIFT pairing with literal fixtures, storage-only parameters and counter stubs."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.arx_pairs import application, config, led_device, raw_capacity, training

import cipher_lab.execution as execution
from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.cli import main

PATH = Path('configs/spn-pairs/gift64-spn-pair-r5.json')
METHOD = 'gift64-spn-pair-src-v1'


def test_recipe() -> None:
    recipe = json.loads(PATH.read_text())
    cfg = config.parse(recipe)
    assert cfg.method == cfg.namespace == METHOD
    assert cfg.modes == ('gift-row', 'gift-permutation')
    assert cfg.tasks == (config.Task('GIFT64', 'GIFT64/128', 5, (0, 0, 0, 1), 16),)
    assert (cfg.train, cfg.dev, cfg.test, cfg.epochs, cfg.batch, cfg.eval_batch) == (
        9000000, 1000000, 262144, 20, 5000, 512)
    assert (cfg.sample_seed, cfg.init_seed, cfg.shuffle_seed) == (26121452, 26121341, 26121343)
    for key in recipe:
        with pytest.raises(ValueError):
            config.parse({k: v for k, v in recipe.items() if k != key})
    for change in (dict(gift_difference=[0, 0, 0, True]), dict(gift_rounds=5.),
                   dict(device='cpu'), dict(source_root=None), dict(sample_seed=26121442)):
        with pytest.raises(ValueError):
            config.parse(recipe | change)
    assert config.parse(json.loads(PATH.with_name('led-spn-pair-r4.json').read_text())).modes == (
        'row', 'column')


def invoke(root: Path) -> int:
    return main(['run', '--plugin', application.__name__, '--config', str(PATH),
                 '--root', str(root), '--id', METHOD+'-fake'])


def test_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def deny() -> None:
        calls.append('deny')
        raise RuntimeError

    monkeypatch.setattr(led_device, 'check_led_device', deny)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: pytest.fail())
    assert invoke(tmp_path) == 4 and calls == ['deny'] and not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault', ['', 'init', 'device', 'late', 'order', 'timeout'])
def test_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
              capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.arx_pairs import gift_pair

    from cipher_lab.ciphers import gift64

    cfg = replace(config.GIFT_CONFIG, device='cpu', train=2, dev=2, test=2, batch=2, epochs=2)
    monkeypatch.setattr(config, 'GIFT_CONFIG', cfg)
    monkeypatch.setattr(application, 'parse', lambda _: cfg)
    events: list[str] = []
    nets: list[torch.nn.Module] = []
    clock = [0.]

    def check() -> dict[str, object]:
        events.append('check')
        if fault == 'device' and nets:
            raise RuntimeError
        return dict(physical_index=0, uuid='GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
                    free_mib=24000, utilization_pct=30)

    def sample(n: int, diff: Any, bits: int, rounds: int, *, meter: execution.Meter,
               oracle: Any, **kwargs: Any) -> Any:
        assert oracle is gift64.encrypt_word_rows and (diff, bits, rounds) == ((0, 0, 0, 1), 16, 5)
        if nets:
            assert len(nets) == 2 and all(not m.training and not m.w.requires_grad for m in nets)
        events.append('panel')
        meter.reserve('real_blocks', 2*n)
        meter.complete('real_blocks', 2*n)
        return np.zeros((2, 2, 8), dtype=np.uint8), np.array([[0], [1]], dtype=np.uint8)

    class Storage(torch.nn.Module):
        def __init__(self, spec: Any, *, channels_in: int, table: Any) -> None:
            super().__init__()
            assert events[-1] == 'check'
            events.append('init')
            fill = float(fault == 'init' and bool(nets))
            self.w = torch.nn.Parameter(torch.full((1072166,), fill))
            self.register_buffer('indices', torch.tensor(table))
            nets.append(self)

    initialize = raw_capacity.initialize_arm

    def arm(mode: Any, task: Any, seed: int) -> Any:
        assert seed == 26121341 and mode == cfg.modes[len(nets)]
        storage, _, graph = initialize(mode, task, seed)

        def fixture(_: Any) -> Any:
            events.append('dev' if storage.w.requires_grad else 'test')
            return torch.tensor([[-1.], [1.]]) if storage is not nets[0] else torch.zeros((2, 1))

        return storage, fixture, graph

    def step(*args: Any, **kwargs: Any) -> float:
        meter = args[5]
        events.append('step')
        for name, count in [('optimizer_updates', 1), ('forward_rows', 2)]:
            meter.reserve(name, count)
            meter.complete(name, count)
        if fault == 'timeout':
            clock[0] = 10200.
        return .7

    monkeypatch.setattr(led_device, 'check_led_device', check)
    monkeypatch.setattr(training, 'sample_pairs', sample)
    monkeypatch.setattr(training, 'train_step', step)
    monkeypatch.setattr(training, 'make_optimizer', lambda m, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(raw_capacity, 'RawCapacityResNet', Storage)
    monkeypatch.setattr(raw_capacity, 'initialized_network', lambda factory, seed: factory())
    monkeypatch.setattr(raw_capacity, 'initialize_arm', arm)
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    meter_type = execution.Meter
    monkeypatch.setattr(execution, 'Meter', lambda p, c, rss: meter_type(
        p, replace(c, wall=lambda: clock[0]), lambda: 1))
    if fault == 'late':
        write = RunStore.write_report_files

        def late(store: RunStore, files: Any) -> None:
            write(store, files)
            clock[0] = 21600.

        monkeypatch.setattr(RunStore, 'write_report_files', late)
    if fault == 'order':
        from cipher_lab_plugins.arx_pairs import led_pair
        bind = led_pair.bind_order
        monkeypatch.setattr(led_pair, 'bind_order', lambda s, c, o: bind(s, c, o+len(nets)))
    result = invoke(tmp_path)
    saved = cast(dict[str, Any], read_saved(tmp_path, METHOD+'-fake'))
    summary = saved['summary']
    stdout = capsys.readouterr().out
    assert ('GIFT_FINAL_BUDGET_OK' in stdout) == (not fault)
    assert result == (3 if fault in ('late', 'timeout') else 4 if fault else 0)
    if fault and fault != 'late':
        assert not summary['test'] and events.count('panel') == 2
        assert events.count('step') == (1 if fault == 'timeout' else 2)
        return
    assert events == ['panel']*2 + ['check', 'init', 'step', 'dev', 'step', 'dev']*2 + [
        'panel', 'test', 'test']
    assert saved['counts']['completed_forward_rows'] == 20
    assert saved['counts']['completed_optimizer_updates'] == 4
    assert saved['counts']['completed_real_blocks'] == 12
    assert summary['rows'] == dict(train=8, dev=8, test=4)
    first, second = summary['fits']
    assert first['initial_parameters_sha256'] == second['initial_parameters_sha256']
    assert first['best_epoch'] == second['best_epoch'] == 1
    reports = gift_pair.render_gift_pair(saved)
    delta = summary['test']['GIFT64']['permutation_minus_row']
    for name in ('report.md', 'index.html'):
        report = reports[name].decode()
        assert f'位排列减横扫：TEST ACC +50.000000 个百分点，BCE {delta["bce"]:+.10f}。' in report
        assert all(x in report for x in ('Wilson', 'DEV', '秒', '接近随机或饱和时保留判断'))
        assert not any(x in report for x in ('正向观察', '反向观察', '方向不一致或持平'))
    for path in ('ciphers', 'representations'):
        assert f'cipher_lab/{path}/gift64.py' in saved['source']
    for obj, key in [(second, 'initial_parameters_sha256'), (second['panels'], 'test'),
                     (second['curves'][0], 'order_sha256'), (second['device_check'], 'uuid'),
                     (saved['counts'], 'completed_forward_rows'), (saved['recipe'], 'sample_seed'),
                     (summary['test']['GIFT64']['permutation_minus_row'], 'accuracy_pp'),
                     (second['persisted_reload'], 'sha256'),
                     (summary['models'][first['id']], 'table_sha256')]:
        original = obj[key]
        obj[key] = '0'*64
        with pytest.raises(ValueError):
            gift_pair.render_gift_pair(saved)
        obj[key] = original
