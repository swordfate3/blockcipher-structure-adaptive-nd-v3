"""LED pairing: artificial panels, inert storage tensors and ledger-only steps."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.arx_pairs import application, config, raw_capacity, training
from cipher_lab_plugins.innovation1.checkpoint import encode

import cipher_lab.execution as execution
from cipher_lab.artifacts import RunStore, read_saved
from cipher_lab.cli import main
from cipher_lab.representations.card_m import generic_table

PATH = Path('configs/spn-pairs/led-spn-pair-r4.json')
METHOD = 'led-spn-pair-src-v1'


def test_recipe() -> None:
    recipe = json.loads(PATH.read_text())
    cfg = config.parse(recipe)
    assert cfg.method == cfg.namespace == METHOD
    assert cfg.modes == ('row', 'column')
    assert cfg.tasks == (config.Task('LED', 'LED64/128', 4, (0, 0, 0, 8192), 16),)
    assert (cfg.train, cfg.dev, cfg.test, cfg.batch, cfg.eval_batch, cfg.epochs) == (
        9000000, 1000000, 262144, 5000, 512, 20)
    assert (cfg.sample_seed, cfg.init_seed, cfg.shuffle_seed) == (26121442, 26121341, 26121343)
    assert (cfg.lr, cfg.device, cfg.wall_seconds) == (.001, 'cuda:0', 21600)
    for key in recipe:
        for bad in ({k: v for k, v in recipe.items() if k != key}, dict(recipe, **{key: None})):
            with pytest.raises(ValueError):
                config.parse(bad)
    for change in (dict(led_difference=[False, 0, 0, 8192]), dict(device='cpu'),
                   dict(led_rounds=4.), dict(source_root=None), dict(sample_seed=26111742)):
        with pytest.raises(ValueError):
            config.parse(recipe | change)


def test_cuda_entry_denied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.arx_pairs import led_device

    calls: list[str] = []

    def deny() -> None:
        calls.append('entry')
        raise RuntimeError

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail('side effect before device admission')

    monkeypatch.setattr(led_device, 'check_led_device', deny)
    monkeypatch.setattr(torch, 'set_num_threads', forbidden)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', forbidden)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', forbidden)
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(training, 'run', forbidden)
    assert main(['run', '--plugin', application.__name__, '--config', str(PATH),
                 '--root', str(tmp_path), '--id', METHOD+'-denied']) == 4
    assert calls == ['entry'] and not list(tmp_path.iterdir())


@pytest.mark.parametrize('fault', ['', 'device', 'checkpoint', 'short', 'table', 'shape',
                                   'fit_timeout', 'wall_timeout', 'dtype', 'finalize', 'report'])
def test_artificial_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str,
                         capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.arx_pairs import led_device, led_pair

    cfg = replace(config.parse(json.loads(PATH.read_text())), device='cpu', train=4, dev=2,
                  test=2, batch=2, epochs=2)
    monkeypatch.setattr(config, 'LED_CONFIG', cfg)
    monkeypatch.setattr(application, 'parse', lambda _: cfg)
    clock = [0.]
    events: list[str] = []
    nets: list[Any] = []
    batches: list[bytes] = []

    def check() -> dict[str, object]:
        events.append('check')
        if fault == 'device' and nets:
            raise RuntimeError
        return dict(physical_index=0, uuid='GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7',
                    free_mib=24000+len(nets), utilization_pct=30)

    def sample(n: int, diff: Any, bits: int, rounds: int, *, meter: execution.Meter,
               **kwargs: Any) -> Any:
        assert (diff, bits, rounds) == ((0, 0, 0, 8192), 16, 4)
        if nets:
            assert len(nets) == 2 and all(not m.training and not m.w.requires_grad for m in nets)
        events.append('sample')
        if fault == 'wall_timeout':
            clock[0] = 21600.
        meter.reserve('real_blocks', 2*n)
        meter.complete('real_blocks', 2*n)
        data = np.arange(n*16, dtype=np.uint8).reshape(n, 2, 8)
        return data, np.arange(n, dtype=np.uint8).reshape(-1, 1) % 2

    class Fake(torch.nn.Module):
        def __init__(self, spec: Any, *, channels_in: int, table: Any) -> None:
            super().__init__()
            assert channels_in == 27 and spec.head_hidden == 66
            assert events[-1] == 'check'
            events.append('init')
            self.w = torch.nn.Parameter(torch.zeros(1072166))
            self.register_buffer('indices', torch.tensor(table))
            self.arm = len(nets)
            nets.append(self)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            assert x.shape == (2, 1, 2, 64) and x.dtype == torch.float32
            assert torch.equal(x[0, 0, 0, 8:16], torch.tensor([0]*7+[1]))
            events.append('dev' if self.w.requires_grad else 'test')
            return torch.tensor([[-1.], [1.]], dtype=(torch.float64 if fault == 'dtype'
                                                      else torch.float32)) * self.arm

    def step(net: Any, x: Any, y: Any, task: Any, opt: Any, meter: execution.Meter,
             **kwargs: Any) -> float:
        assert x.shape == (2, 1, 2, 64) and x.dtype == y.dtype == torch.float32
        assert task == cfg.tasks[0] and net is nets[-1]
        batches.append(x.numpy().tobytes())
        if fault == 'fit_timeout':
            clock[0] = 10200.
        meter.reserve('optimizer_updates', 1)
        meter.complete('optimizer_updates', int(fault != 'short'))
        meter.reserve('forward_rows', len(x))
        meter.complete('forward_rows', len(x))
        return .7

    def init(factory: Any, seed: int) -> Any:
        assert seed == 26121341
        return factory()

    monkeypatch.setattr(led_device, 'check_led_device', check)
    monkeypatch.setattr(training, 'sample_pairs', sample)
    monkeypatch.setattr(training, 'train_step', step)
    monkeypatch.setattr(training, 'make_optimizer', lambda m, lr: SimpleNamespace(
        param_groups=[dict(lr=lr)]))
    monkeypatch.setattr(raw_capacity, 'RawCapacityResNet', Fake)
    monkeypatch.setattr(raw_capacity, 'initialized_network', init)
    monkeypatch.setattr(raw_capacity, 'public_backstep', lambda *a, **kw: pytest.fail())
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    meter_type = execution.Meter
    monkeypatch.setattr(execution, 'Meter', lambda p, c, rss: meter_type(
        p, replace(c, wall=lambda: clock[0]), lambda: 1))
    if fault == 'checkpoint':
        monkeypatch.setattr(training, 'encode', lambda meta, state: encode(
            dict(meta, mode='column'), state))
    if fault == 'table':
        monkeypatch.setattr(raw_capacity, '_skinny_column_table', lambda: generic_table('nibble'))
    if fault == 'shape':
        monkeypatch.setattr(training, 'encode_pairs', lambda x, **kw: np.zeros(
            (len(x), 2, 4, 15), dtype=np.uint8))
    if fault in ('finalize', 'report'):
        name = 'finalize' if fault == 'finalize' else 'write_report_files'
        original_write = getattr(RunStore, name)

        def late(store: RunStore, value: Any) -> None:
            original_write(store, value)
            clock[0] = 21600.

        monkeypatch.setattr(RunStore, name, late)
    run_id = METHOD+'-fake'
    result = main(['run', '--plugin', application.__name__, '--config', str(PATH),
                   '--root', str(tmp_path), '--id', run_id])
    saved = cast(dict[str, Any], read_saved(tmp_path, run_id))
    summary = saved['summary']
    stdout = capsys.readouterr().out
    if fault:
        assert 'LED_FINAL_BUDGET_OK' not in stdout
    if fault in ('finalize', 'report'):
        assert result == 3 and saved['status'] == 'SUCCEEDED'
        assert (tmp_path/'result'/run_id/'report.md').exists() == (fault == 'report')
        return
    if fault.endswith('timeout'):
        assert result == 3 and not summary['test']
        assert summary['reason'] == ('ARM_WALL_LIMIT' if fault == 'fit_timeout' else 'WALL_LIMIT')
        assert len(nets) <= 1
        return
    assert result == (4 if fault else 0)
    if fault:
        assert not summary['test'] and events.count('sample') <= 2 and len(nets) <= 1
        if fault == 'device':
            assert events[-1] == 'check' and events.count('check') == 2
        return
    assert events == ['sample']*2 + ['check', 'init', 'dev', 'dev']*2 + ['sample', 'test', 'test']
    assert batches[:4] == batches[4:] and len(batches) == 8
    assert saved['counts']['completed_optimizer_updates'] == 8
    assert saved['counts']['completed_forward_rows'] == 28
    assert saved['counts']['completed_real_blocks'] == 16
    for module in ('raw_capacity', 'led_pair', 'led_device'):
        assert f'cipher_lab_plugins/arx_pairs/{module}.py' in saved['source']
    for i, fit in enumerate(summary['fits']):
        assert fit['best_epoch'] == fit['persisted_reload']['epoch'] == 1
        assert fit['device_check']['free_mib'] == 24000+i
        assert fit['device_check'] == summary['device_checks'][i]
        for field, bad in [('physical_index', 1), ('uuid', 'wrong'), ('free_mib', 23999),
                           ('utilization_pct', 31), ('physical_index', False)]:
            for records in ([fit['device_check']], [summary['device_checks'][i]],
                            [fit['device_check'], summary['device_checks'][i]]):
                original = records[0][field]
                for record in records:
                    record[field] = bad
                with pytest.raises(ValueError):
                    led_pair.render_led_pair(saved)
                for record in records:
                    record[field] = original
        assert fit['active_time']['wall_limit_seconds'] == 10200
        assert fit['panels'] == summary['panels']
        graph = summary['models'][fit['id']]
        assert graph['backstep_count'] == 0 and graph['routing'] is False
        assert graph['parameter_count'] == 1072166 and graph['sha256'] == fit['graph_sha256']
    report = (tmp_path/'result'/run_id/'report.md').read_text(encoding='utf-8')
    assert 'LED_FINAL_BUDGET_OK' in stdout and run_id in stdout and saved['run_sha256'] in stdout
    assert 'CLI exit=0' in report and '外部限时' in report
    assert '列扫减横扫' in report and '+50.000' in report and '列扫较优' in report
    for obj, key in [(graph, 'table_sha256'), (fit, 'sha256'), (fit['panels'], 'test'),
                     (saved['policy'], 'optimizer_updates'), (saved['recipe'], 'sample_seed'),
                     (saved['source'], 'cipher_lab_plugins/arx_pairs/led_pair.py'),
                     (saved['counts'], 'completed_forward_rows')]:
        original = obj[key]
        obj[key] = '0'*64
        with pytest.raises(ValueError):
            led_pair.render_led_pair(saved)
        obj[key] = original
