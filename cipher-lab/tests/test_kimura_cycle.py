"""Synthetic assembly tests with real accounting and artifact I/O, no fit or cipher."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest

from cipher_lab import artifacts
from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Kind, Meter, Stopped

LAB = Path(__file__).resolve().parents[1]
PLUGIN = 'cipher_lab_plugins.direct_block.present_kimura.cli'
CONFIG = 'configs/direct-block-present80-kimura-lstm.json'


def test_check() -> None:
    program = f'''
import importlib.abc, sys
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('torch', 'numpy'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from cipher_lab.cli import main
argv = ['--plugin', {PLUGIN!r}, 'check', '--config']
assert main([*argv, {CONFIG!r}]) == 0
assert main([*argv, 'configs/direct-block-present64-lstm.json']) == 2
assert not {{'torch', 'numpy'}} & sys.modules.keys()
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins', 'tests'))}
    proc = subprocess.run([sys.executable, '-B', '-c', program], cwd=LAB, capture_output=True,
                          text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    recipe = json.loads(proc.stdout)['recipe']
    assert recipe['rounds'] == [1, 3, 4]
    assert recipe['count_caps'] == dict(real_blocks=1277968, null_words=0,
                                        optimizer_updates=432800, forward_rows=108331008)
    assert recipe['checkpoint_bytes'] == 32 * 2**20
    assert recipe['wall_seconds'] == 21600 and recipe['cpu_seconds'] == 86400
    assert recipe['accuracy'] == 'correct_bits / total_bits'
    assert recipe['primary'] == 'block_accuracy'
    assert 'ties 0' in recipe['constant'] and 'ties predict 1' in recipe['prediction']
    assert 'dev_rows' not in recipe


def test_frozen_counts() -> None:
    from cipher_lab_plugins.direct_block.present_kimura import config

    for done, expected in enumerate([
        (16, 0, 0), (98320, 13200, 3342336), (688144, 223000, 55836672),
        (1277968, 432800, 108331008),
    ]):
        assert config.counts(done) == dict(zip(
            ('real_blocks', 'optimizer_updates', 'forward_rows'), expected, strict=True),
            null_words=0)
    assert config.counts() == config.CAPS
    assert sum(config.TRAIN_ROWS.values()) * config.EPOCHS == 108134400
    with pytest.raises(ValueError):
        config.counts(True)


def test_source_and_owner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cipher_lab_plugins.direct_block.cube_compare import engine, preflight
    from cipher_lab_plugins.direct_block.present64_frontier import data as frontier_data
    from cipher_lab_plugins.direct_block.present_kimura import (
        cli,
        config,
        data,
        model,
        score,
        training,
    )
    from cipher_lab_plugins.innovation1.source import no_reparse

    identity = cli.source_identity()
    own_modules = ('__init__', 'cli', 'config', 'training', 'report', 'model', 'data', 'score')
    required = {
        *('cipher_lab_plugins/direct_block/present_kimura/' + name + '.py' for name in own_modules),
        *('cipher_lab_plugins/direct_block/' + name + '.py' for name in (
            'fit', 'present64_frontier/data', 'cube_compare/checkpoint', 'cube_compare/config',
            'cube_compare/preflight', 'cube_compare/resources', 'cube_compare/engine')),
        'cipher_lab_plugins/innovation1/prefix_bridge/cli.py',
        'cipher_lab_plugins/innovation1/prefix_bridge/kat.py',
        'cipher_lab/ciphers/present.py', 'cipher_lab/ciphers/present_prefix.py',
        'cipher_lab/artifacts.py', 'cipher_lab/execution.py',
    }
    assert required <= identity.keys()
    for name in required:
        assert identity[name] == sha256(
            (LAB / ('src' if name.startswith('cipher_lab/') else 'plugins') / name).read_bytes()
        ).hexdigest()

    clocks = Clocks()
    policy = Policy(2, config.WALL_SECONDS, config.CPU_SECONDS, '2099-01-01T00:00:00Z',
                    rss_stop_bytes=config.RSS_BYTES, output_bytes=config.OUTPUT_BYTES,
                    **config.CAPS)
    fake_device = Mock(return_value={'entry_free_bytes': config.GPU_FREE_BYTES})
    monkeypatch.setattr(preflight, 'gpu_gate', fake_device)
    gate = Mock()
    peaks = Mock()
    engine_factory = Mock()
    panel_factory = Mock()
    monkeypatch.setattr(frontier_data, 'gate', gate)
    monkeypatch.setattr(preflight, 'gpu_peaks', peaks)
    monkeypatch.setattr(engine, 'configure_runtime', lambda: {'dtype': 'fake'})
    monkeypatch.setattr(model, 'make_engine', engine_factory)
    monkeypatch.setattr(data, 'production_panels', panel_factory)
    ledger, store = Mock(), Mock()

    def run(meter: Meter, owner: RunStore, state: dict[str, object], **opts: Any) -> None:
        assert meter is ledger and owner is store and state['runtime'] == {'dtype': 'fake'}
        assert opts['gate'] is gate and opts['peaks'] is peaks and opts['measure'] is score.measure
        assert opts['make_panels'](meter) is panel_factory.return_value
        panel_factory.assert_called_once_with(meter, config.TRAIN_ROWS, config.TEST_ROWS)
        for depth, shape in zip(config.ROUNDS, [(5, 400), (6, 300), (4, 300)], strict=True):
            assert opts['make'](depth) is engine_factory.return_value
            args, kw = engine_factory.call_args
            assert args == (71,)
            assert (kw['layers'], kw['width']) == shape
            assert (kw['optimizer'], kw['lr']) == {1: ('Adam', .001), 3: ('RMSprop', .001),
                                                   4: ('Adam', .01)}[depth]
            assert str(kw['device']) == 'cuda:0'
            assert kw['identity'] == f'{config.METHOD}/r{depth}-final'

    monkeypatch.setattr(training, 'run', run)

    def owner(root: Path, run_id: str, recipe: dict[str, object], limits: Policy, time: Clocks,
              **bindings: Any) -> int:
        assert (root, run_id, recipe, limits, time) == (
            tmp_path, 'fake', config.recipe(), policy, clocks)
        assert bindings['slots'] == config.SLOTS
        assert bindings['source_identity'] is cli.source_identity
        assert bindings['device']() == fake_device.return_value
        assert callable(bindings['report'])
        bindings['execute'](ledger, store, {})
        return 37

    monkeypatch.setattr(cli, '_run_owned', owner)
    assert cli._run(tmp_path, 'fake', config.recipe(), policy, clocks) == 37
    fake_device.assert_called_once_with()
    for free in (config.GPU_FREE_BYTES - 1, None):
        fake_device.return_value = {'entry_free_bytes': free}
        with pytest.raises(preflight.DeviceError, match='GPU_FREE_MEMORY'):
            cli._device()

    def missing(path: Path) -> Path:
        if path.name == 'score.py':
            raise FileNotFoundError
        return no_reparse(path)

    monkeypatch.setattr(cli, 'no_reparse', missing)
    with pytest.raises(ArtifactError, match='SOURCE_UNAVAILABLE'):
        cli.source_identity()


@pytest.mark.parametrize(('case', 'hits', 'tested', 'highest'), [
    ('full', {1: 1, 3: 0, 4: 1}, (1, 3, 4), 4),
    ('full', {1: 1, 3: 1, 4: 0}, (1, 3, 4), 3),
    ('control', {1: 0}, (1,), None),
    ('bad_hash', {}, (), None),
    ('later_hash', {1: 1}, (1,), 1),
    ('last_io', {1: 1, 3: 1}, (1, 3), 3),
    ('bad_restore', {}, (), None),
    ('fit_stop', {}, (), None),
    ('later_stop', {1: 1}, (1,), 1),
    ('undercount', {}, (), None),
    ('missing_completion', {}, (), None),
    ('bad_saved_counts', {1: 1}, (1,), None),
    ('bad_saved_summary', {1: 1}, (1,), None),
    ('bad_source', {}, (), None),
])
def test_cycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str,
               hits: dict[int, int], tested: tuple[int, ...], highest: int | None) -> None:
    from cipher_lab_plugins.direct_block.fit import fit_final
    from cipher_lab_plugins.direct_block.present64_frontier.data import Panel
    from cipher_lab_plugins.direct_block.present_kimura import config, report, training

    monkeypatch.setattr(config, 'TRAIN_ROWS', {1: 3, 3: 5, 4: 5})
    monkeypatch.setattr(config, 'TEST_ROWS', 3)
    monkeypatch.setattr(config, 'BATCH_SIZE', 2)
    failed_depth = {'later_hash': 3, 'last_io': 4}.get(case)
    if failed_depth is None:
        monkeypatch.setattr(config, 'EPOCHS', 2)
    wall = 1.
    meter = Meter(Policy(2, 100, 100, '2099-01-01T00:00:00Z', rss_stop_bytes=1 << 20,
                         output_bytes=1 << 20, **config.counts()),
                  Clocks(lambda: wall, lambda: 1., lambda: datetime(2026, 1, 1, tzinfo=UTC)),
                  lambda: 1)
    source = {'cipher_lab/fake.py': 'a' * 64}
    store = RunStore.claim(tmp_path, 'fake', output_bytes=1 << 20, needs_models=True,
                           model_slots=config.SLOTS, source_supplier=lambda: source.copy())
    summary: dict[str, object] = {}
    store.write_snapshot({'recipe': config.recipe(), 'summary': summary})
    events: list[tuple[int, str]] = []
    opened: list[int] = []
    measured: list[int] = []
    committed_rounds: dict[str, object] = {}
    active = 0

    def spend(kind: Kind, amount: int) -> None:
        meter.reserve(kind, amount)
        meter.complete(kind, amount)

    def panels(ledger: Meter) -> Callable[[int, str], Panel]:
        assert ledger is meter

        def load(depth: int, split: str) -> Panel:
            assert split in ('train', 'test')
            if split == 'test':
                assert [item for item in events if item[0] == depth] == [
                    (depth, 'train'), (depth, 'write'), (depth, 'restore')]
                persisted = cast('dict[str, Any]', read_saved(tmp_path, 'fake')['summary'])
                assert persisted['arm']['best_reloaded'] is True
                opened.append(depth)
            rows = config.TRAIN_ROWS[depth] if split == 'train' else config.TEST_ROWS
            spend('real_blocks', rows)
            events.append((depth, split))
            return Panel(np.arange(rows, dtype=np.uint64), np.zeros((rows, 64), dtype=np.uint8))

        return load

    def make(depth: int) -> Any:
        nonlocal active
        active = depth
        raw = f'fixture-{depth}'.encode()

        def restore(content: bytes) -> None:
            assert content == raw and events[-1] == (depth, 'write')
            if case == 'bad_restore':
                raise ValueError('invalid test weights')
            events.append((depth, 'restore'))

        return SimpleNamespace(depth=depth, raw=raw, restore=restore, dump=lambda: raw,
                               train_forward=lambda _: lambda _: .6123456789012345,
                               update=lambda: None,
                               predict=lambda x: np.full(x.shape, -1, dtype=np.float32))

    def fake_fit(train: Any, engine: Any, order: Any, slot: str, arm: dict[str, object],
                 state: dict[str, object], settings: Any, ledger: Meter, owner: RunStore, *,
                 phase: Callable[[str], None]) -> tuple[str, str]:
        nonlocal wall
        assert state is summary and owner is store and ledger is meter
        assert settings.epochs == config.EPOCHS and settings.batch_size == config.BATCH_SIZE
        assert settings.early_stopping is None and settings.allow_partial_batch is True
        assert settings.checkpoint_bytes == 32 * 2**20
        if failed_depth is not None:
            ref, digest = fit_final(train, engine, order, slot, arm, state, settings, ledger,
                                    owner, phase=phase)
            events.append((engine.depth, 'write'))
            if engine.depth == failed_depth:
                wall += 1.  # Later than the last committed snapshot.
                if case == 'later_hash':
                    digest = '0' * 64
            return ref, digest
        phase('TRAIN')
        if case == 'fit_stop' or (case == 'later_stop' and engine.depth == 3):
            raise Stopped('WALL_LIMIT')
        for epoch in range(settings.epochs):
            assert sorted(order(epoch)) == list(range(len(train)))
            assert np.array_equal(order(epoch), order(epoch))
            spend('forward_rows', len(train) - (case == 'undercount'))
            steps = (len(train) + settings.batch_size - 1) // settings.batch_size
            ledger.reserve('optimizer_updates', steps)
            ledger.complete('optimizer_updates', steps - (case == 'missing_completion'))
        arm['epochs_completed'] = settings.epochs
        ref = owner.write_model(slot, engine.raw)
        events.append((engine.depth, 'write'))
        if case == 'bad_source':
            source['cipher_lab/fake.py'] = 'b' * 64
        digest = sha256(engine.raw).hexdigest()
        return ref, '0' * 64 if case == 'bad_hash' else digest

    def measure(train: np.ndarray[Any, Any], logits: np.ndarray[Any, Any],
                target: np.ndarray[Any, Any]) -> dict[str, dict[str, object]]:
        assert train.shape == (config.TRAIN_ROWS[active], 64)
        assert logits.shape == target.shape == (config.TEST_ROWS, 64)
        assert np.all(logits == -1)
        measured.append(active)
        n = len(target)
        b = hits[active]
        model = dict(rows=n, correct_blocks=b, block_accuracy=b / n, correct_bits=64 * b + 1,
                     total_bits=n * 64, accuracy=(64 * b + 1) / (n * 64), bce=.6,
                     per_bit_correct=[b + 1] + [b] * 63, ci_lo=.1, ci_hi=.6, paper_hit=bool(b))
        constant = dict(rows=n, correct_blocks=0, block_accuracy=0., correct_bits=n,
                        total_bits=n * 64, accuracy=1 / 64, bce=.71234567,
                        per_bit_correct=[n] + [0] * 63)
        return {'model': model, 'constant': constant}

    def read() -> dict[str, object]:
        nonlocal committed_rounds
        record = read_saved(tmp_path, 'fake')
        committed_rounds = cast('dict[str, Any]', record['summary'])['rounds']
        if case == 'bad_saved_counts':
            cast('dict[str, Any]', record['counts'])['completed_forward_rows'] -= 1
        if case == 'bad_saved_summary':
            cast('dict[str, Any]', record['summary'])['highest_hit_round'] = 4
        return record

    def run() -> None:
        training.run(meter, store, summary, gate=lambda _: spend('real_blocks', config.KAT_BLOCKS),
                     make_panels=panels, make=make, measure=measure, read_snapshot=read,
                     peaks=lambda: {'peak_allocated_bytes': 12, 'peak_reserved_bytes': 16})

    monkeypatch.setattr(training, 'fit_final', fake_fit)
    if case == 'last_io':
        stream = artifacts._stream

        def fail_model_read(path: Path, metadata: dict[str, object], *,
                            collect: bool = False) -> bytes:
            if collect and path == tmp_path / 'models' / 'fake' / 'r4-final.pt':
                raise OSError('injected checkpoint read error')
            return stream(path, metadata, collect=collect)

        monkeypatch.setattr(artifacts, '_stream', fail_model_read)
    if failed_depth is not None:
        reason = 'HASH_MISMATCH' if case == 'later_hash' else 'READ_FAILED'
        with pytest.raises(ArtifactError, match=reason):
            run()
        assert tuple(opened) == tuple(measured) == tested
        assert events[-2:] == [(failed_depth, 'train'), (failed_depth, 'write')]
        assert summary['phase'] == 'BEST_RELOAD'
        assert cast('dict[str, Any]', summary['arm'])['epochs_completed'] == 100
        assert set(committed_rounds) == {str(depth) for depth in tested}
        for result in cast('dict[str, Any]', committed_rounds).values():
            assert len(result['arm']['train']) == 100
        assert len(artifacts._encode({'rounds': committed_rounds})) <= (
            artifacts._MAX_FAILURE_EVIDENCE)
        saved = read_saved(tmp_path, 'fake')
        assert saved['status'] == 'FAILED'
        assert saved['summary'] == {'reason': reason, 'rounds': committed_rounds}
        counts = meter.snapshot()
        assert saved['counts'] == counts and counts['wall_elapsed_seconds'] == 1.
        before_test = config.counts(len(tested) + 1)
        before_test['real_blocks'] -= config.TEST_ROWS
        before_test['forward_rows'] -= config.TEST_ROWS
        for kind, value in before_test.items():
            assert counts[f'attempted_{kind}'] == counts[f'completed_{kind}'] == value
        files = report.report_files(saved)
        md = files['report.md'].decode()
        assert f'已观测到的最高整块命中轮数为 {highest}' in md and f'FAILED / {reason}' in md
        for depth in config.ROUNDS:
            expected_row = '整块命中' if depth in tested else '未测'
            assert f'| {depth} | {expected_row} |' in md
        assert files['index.html'].count(b'<meter ') == 4 * len(tested)
        return
    if case == 'later_stop':
        with pytest.raises(Stopped, match='WALL_LIMIT'):
            run()
        assert tuple(opened) == tuple(measured) == tested
        assert summary['highest_hit_round'] == highest and summary['current_round'] == 3
        store.finalize({'status': 'STOPPED', 'counts': meter.snapshot(), 'summary': summary})
        files = report.report_files(read_saved(tmp_path, 'fake'))
        md = files['report.md'].decode()
        assert '最高整块命中轮数为 1' in md and 'STOPPED / TRAIN' in md
        assert '| 3 | 未测 |' in md and '| 4 | 未测 |' in md
        assert files['index.html'].count(b'<meter ') == 4
        return
    if case not in ('full', 'control'):
        with pytest.raises((ArtifactError, Stopped, ValueError)):
            run()
        assert tuple(opened) == tuple(measured) == tested
        assert summary['rounds'] == {}
        assert summary['highest_hit_round'] is None
        if case == 'bad_hash':
            saved = read_saved(tmp_path, 'fake')
            assert saved['status'] == 'FAILED' and saved['summary'] == {'reason': 'HASH_MISMATCH'}
            files = report.report_files(saved)
            md = files['report.md'].decode()
            assert 'FAILED / HASH_MISMATCH' in md and '暂无已保存的测试结果' in md
            assert all(f'| {depth} | 未测 |' in md for depth in config.ROUNDS)
            assert b'<meter ' not in files['index.html']
        return

    run()
    assert tuple(opened) == tuple(measured) == tested
    assert summary['highest_hit_round'] == highest
    saved = read_saved(tmp_path, 'fake')
    state = cast('dict[str, Any]', saved['summary'])
    assert saved['status'] == 'SUCCEEDED'
    assert state['phase'] == ('CONTROL_STOP' if highest is None else 'COMPLETE')
    assert state['retry_count'] == 0
    assert tuple(map(int, state['rounds'])) == tested
    assert state['gpu_peaks']['peak_reserved_bytes'] == 16
    assert saved['counts'] == meter.snapshot()
    for i, (depth, result) in enumerate(state['rounds'].items(), 1):
        assert result['test']['model']['correct_blocks'] == hits[int(depth)]
        assert result['panel_hashes'].keys() == {'train', 'test'}
        for kind, expected in config.counts(i).items():
            for field in ('attempted', 'completed'):
                assert result['counts'][f'{field}_{kind}'] == expected

    files = report.report_files(saved)
    md, html = files['report.md'].decode(), files['index.html'].decode()
    assert '0.71234567' in md and '逐位' in md and '95%' in md and '整块' in md
    assert 'class="flow"' in html and html.count('<meter ') == 4 * len(tested)
    assert json.loads(files['source.json'])['run_sha256'] == saved['run_sha256']
    if highest is None:
        assert '正控' in md and '| 3 | 未测 |' in md and '| 4 | 未测 |' in md
    else:
        assert f'最高整块命中轮数为 {highest}' in md
