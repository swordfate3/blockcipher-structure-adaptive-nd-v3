"""Fixture-only checks for the transfer recipe, private label adapter, and run owner."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.cube_compare import resources
from cipher_lab_plugins.direct_block.present64_frontier.data import Words
from cipher_lab_plugins.direct_block.present_r34_transfer import cli, config, data, report, score
from cipher_lab_plugins.direct_block.routed_lstm import cross_key_cli, cross_key_config

from cipher_lab.artifacts import ArtifactError, RunStore, read_saved
from cipher_lab.ciphers import present_prefix
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

_LAB = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r34_transfer'
_CONFIG = _LAB / 'configs/direct-block-present80-r34-transfer.json'
_RUN_ID = 'innovation2-present80-r3-r4-same-key-20261201'
_BATCH_ID = 'innovation2-present80-r3-cross-key-20261201'
_DEADLINE = '2030-01-01T03:00:00+00:00'


def _clocks() -> Clocks:
    return Clocks(wall=lambda: 1., cpu=lambda: 0., utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))


def test_stdlib_check(tmp_path: Path) -> None:
    script = '''
import runpy, sys
from importlib.abc import MetaPathFinder
class BlockScience(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'numpy')
                or fullname.startswith('cipher_lab.ciphers')
                or fullname.rsplit('.', 1)[-1] in (
                    'data', 'cross_key_data', 'score', 'report', 'resources',
                    'engine', 'training')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
runpy.run_module('cipher_lab', run_name='__main__')
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_LAB / name)
                                                      for name in ('src', 'plugins', 'tests'))}
    env.pop('PRESENT_R3_KEY_BATCH', None)
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, 'check', '--plugin', f'{_PACKAGE}.cli',
         '--config', str(_CONFIG)], check=True, capture_output=True, text=True, env=env,
        cwd=tmp_path,
    )
    assert list(tmp_path.iterdir()) == []
    checked = json.loads(result.stdout)
    recipe = checked['recipe']
    assert checked['status'] == 'VALID' and result.stderr == ''
    assert recipe == json.loads(_CONFIG.read_bytes()) == config.recipe()
    assert recipe['method'] == 'direct-block-present80-r34-transfer-v1'
    assert (recipe['run_id'], recipe['key_batch_id'], recipe['key_id']) == (
        _RUN_ID, _BATCH_ID, 'K01',
    )
    assert recipe['slots'] == ['r3-pretrain', 'r4-warm', 'r4-cold']
    assert recipe['fits'] == 3 and recipe['rounds'] == [3, 4]
    assert (recipe['epochs'], recipe['batch_size'], recipe['keep_tail_batch']) == (100, 250, True)
    assert (recipe['init_seed'], recipe['order_seed']) == (71, 20261201)
    assert (recipe['train_rows'], recipe['test_rows'], recipe['wall_seconds']) == (
        524288, 65536, 14400,
    )
    assert (recipe['dtype'], recipe['amp'], recipe['tf32']) == ('FP32', False, False)
    assert recipe['optimizer'] == {'name': 'RMSprop', **config.optimizer_options()}
    assert recipe['count_caps'] == dict(real_blocks=1179664, forward_rows=157483008,
                                        optimizer_updates=629400, null_words=0)
    assert cross_key_config.EXPECTED_KEY_BATCH_SHA256 not in result.stdout
    assert 'PRESENT_R3_KEY_BATCH' not in result.stdout
    tampered = tmp_path / 'changed.json'
    tampered.write_text(json.dumps({**recipe, 'tf32': True}), encoding='utf-8')
    assert cli.main(['check', '--config', str(tampered)]) == 2


def test_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.counts() == dict(real_blocks=0, forward_rows=0, optimizer_updates=0, null_words=0)
    assert config.counts(1, kat=True, train_panels=1, test_panels=1, predictions=1) == dict(
        real_blocks=589840, forward_rows=52494336, optimizer_updates=209800, null_words=0,
    )
    assert config.counts(3, kat=True, train_panels=2, test_panels=2, predictions=3) == config.CAPS
    monkeypatch.setattr(config, 'TRAIN_ROWS', 5)
    monkeypatch.setattr(config, 'TEST_ROWS', 2)
    monkeypatch.setattr(config, 'EPOCHS', 2)
    monkeypatch.setattr(config, 'BATCH_SIZE', 3)
    monkeypatch.setattr(config, 'KAT_BLOCKS', 1)
    assert config.counts(3, kat=True, train_panels=2, test_panels=2, predictions=3) == dict(
        real_blocks=15, forward_rows=36, optimizer_updates=12, null_words=0,
    )


def test_source_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = cross_key_cli.source_identity()
    assert 'cipher_lab_plugins/direct_block/routed_lstm/cross_key_cli.py' in original
    monkeypatch.setattr(cli, '__file__', str(tmp_path / 'cli.py'))
    expected = dict(original)
    for name in ('__init__', 'cli', 'config', 'data', 'training', 'score', 'report'):
        filename = f'{name}.py'
        raw = f'# fixture: {name}\n'.encode()
        (tmp_path / filename).write_bytes(raw)
        expected[f'cipher_lab_plugins/direct_block/present_r34_transfer/{filename}'] = (
            sha256(raw).hexdigest()
        )
    config_before = config.recipe()
    assert cli.source_identity() == expected
    assert cross_key_cli.source_identity() == original
    (tmp_path / 'data.py').write_bytes(b'# changed source only\n')
    assert cli.source_identity() != expected and config.recipe() == config_before
    (tmp_path / 'report.py').unlink()
    with pytest.raises(ArtifactError, match='^SOURCE_UNAVAILABLE$'):
        cli.source_identity()


def test_fixed_key_shared_panels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                 capsys: pytest.CaptureFixture[str]) -> None:
    train_rows, test_rows = 3, 2
    monkeypatch.setattr(config, 'TRAIN_ROWS', train_rows)
    monkeypatch.setattr(config, 'TEST_ROWS', test_rows)
    private_path = tmp_path / 'private-batch'
    fixture = b'\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0a' + b'x' * 630
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(private_path))
    meter = Meter(Policy(2, 14400, 86400, _DEADLINE, rss_stop_bytes=1024, output_bytes=1024,
                         real_blocks=10, null_words=0, optimizer_updates=0, forward_rows=0),
                  _clocks(), lambda: 1)
    sample_points = np.array([7, 5, 3, 9, 1], dtype=np.uint64)
    events: list[str] = []

    def open_batch(path: Path, expected_sha256: str, count: int) -> bytes:
        assert path == private_path and not path.exists()
        assert expected_sha256 == cross_key_config.EXPECTED_KEY_BATCH_SHA256
        assert count == cross_key_config.KEY_COUNT
        events.append('open')
        return fixture

    def sample(size: int, ledger: Meter) -> Words:
        assert size == len(sample_points) and ledger is meter
        events.append('sample')
        return sample_points

    def oracle(points: Words, key: tuple[int, int, int], rounds: tuple[int, ...]) -> Words:
        assert key == (0x0708090a, 0x03040506, 0x0102)
        events.append(f'{rounds[0]}:{len(points)}')
        return np.full((len(points), 1), rounds[0], dtype=np.uint64)

    monkeypatch.setattr(data, 'read_batch', open_batch)
    monkeypatch.setattr(data, '_sample', sample)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', oracle)
    panels = data.production_panels(meter)
    assert events == ['open', 'sample']
    splits = {'train': sample_points[:train_rows], 'test': sample_points[train_rows:]}
    for split, points in splits.items():
        r3, r4 = panels(3, split), panels(4, split)
        indices = np.arange(len(points), dtype=np.intp)
        expected_bits = [[int(bit) for bit in f'{word:064b}'] for word in points]
        x3, y3 = r3.batch(indices)
        x4, y4 = r4.batch(indices)
        assert x3.dtype == x4.dtype == np.float32
        np.testing.assert_array_equal(x3, expected_bits)
        np.testing.assert_array_equal(x4, expected_bits)
        np.testing.assert_array_equal(y3[0, -3:], [0, 1, 1])
        np.testing.assert_array_equal(y4[0, -3:], [1, 0, 0])
    with pytest.raises(ValueError, match='already requested'):
        panels(4, 'test')
    assert events == ['open', 'sample', '3:3', '4:3', '3:2', '4:2']
    counts = meter.snapshot()
    assert counts['completed_real_blocks'] == counts['attempted_real_blocks'] == 10
    captured = capsys.readouterr()
    assert captured.out == captured.err == ''


@pytest.mark.parametrize(('fault', 'code', 'status', 'reason'), [
    ('', 0, 'SUCCEEDED', 'COMPLETE'),
    ('stop', 3, 'STOPPED', 'WALL_LIMIT'),
    ('fail', 4, 'FAILED', 'R4_WARM_FAILED'),
    ('storage', 4, 'FAILED', 'WRITE_FAILED'),
    ('report', 4, 'SUCCEEDED', 'REPORT_FAILED'),
    ('unfinished', 4, 'FAILED', 'ARTIFACT_FAILED'),
])
def test_native_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                    capsys: pytest.CaptureFixture[str], fault: str, code: int,
                    status: str, reason: str) -> None:
    events: list[str] = []
    src = {'fixture/source.py': 'a' * 64}
    labels = np.zeros((2, 64), dtype=np.uint8)
    logits = np.zeros((2, 64), dtype=np.float32)
    r3 = {'train_hash': 'a' * 64, 'test_hash': 'b' * 64,
          'test': score.round3(labels, logits, labels)}
    device = {'fixture': True}
    private_detail = 'private fixture batch path or key material'
    monkeypatch.setattr(cli, 'source_identity', lambda: src)
    monkeypatch.setattr(cli, 'Clocks', _clocks)
    monkeypatch.setattr(cli, '_device', lambda: device)
    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)

    def production(meter: Meter, store: RunStore, summary: dict[str, object]) -> None:
        events.append('execute')
        assert summary['device'] == device
        assert store.source_snapshot() == src
        assert store._model_slots == frozenset(config.SLOTS)
        raw = b'opaque verified checkpoint fixture'
        ref = store.write_model('r3-pretrain', raw)
        digest = sha256(raw).hexdigest()
        assert store.read_model(ref, digest, len(raw)) == raw
        meter.reserve('real_blocks', 1)
        meter.complete('real_blocks', 1)
        cells: dict[str, object] = {'r3': r3}
        summary.update(phase='R3_COMPLETE', public_kat='PASSED', cells=cells,
                       arms={'r3-pretrain': {'selected': {'ref': ref, 'sha256': digest}}})
        store.write_snapshot({'summary': summary, 'counts': meter.snapshot()})
        summary['phase'] = 'R4_WARM'
        cells['r4'] = {'test': 'uncommitted draft'}
        meter.reserve('real_blocks', 1)
        if fault == 'stop':
            raise Stopped('WALL_LIMIT')
        if fault == 'fail':
            raise ValueError(private_detail)
        if fault == 'storage':
            atomic = store._atomic

            def fail_first(target: Path, content: bytes) -> None:
                monkeypatch.setattr(store, '_atomic', atomic)
                raise OSError(private_detail)

            monkeypatch.setattr(store, '_atomic', fail_first)
            store.write_snapshot({'summary': summary})
        if fault == 'unfinished':
            return
        meter.complete('real_blocks', 1)
        r4_logits = dict.fromkeys(('direct', 'warm', 'cold'), logits)
        cells['r4'] = {'train_hash': 'c' * 64, 'test_hash': 'd' * 64,
                       'test': score.round4(labels, r4_logits, labels)}
        summary['phase'] = 'COMPLETE'
        store.finalize({'status': 'SUCCEEDED', 'summary': summary, 'counts': meter.snapshot()})

    def render(saved: dict[str, object]) -> dict[str, bytes]:
        events.append('render')
        assert saved['status'] == status
        if fault == 'report':
            raise ValueError(private_detail)
        return report.report_files(saved)

    delegates = [('training', 'production', production), ('report', 'report_files', render)]
    for name, member, fn in delegates:
        module = ModuleType(f'{_PACKAGE}.{name}')
        setattr(module, member, fn)
        monkeypatch.setitem(sys.modules, module.__name__, module)

    argv = ['run', '--config', str(_CONFIG), '--root', str(tmp_path), '--run-id', _RUN_ID,
            '--deadline-utc', _DEADLINE]
    assert cli.main(argv) == code
    capture = capsys.readouterr()
    assert private_detail not in capture.err + capture.out
    record = json.loads(capture.err if code else capture.out)
    assert record['reason'] == reason
    expected_cli_status = 'FAILED' if fault == 'report' else status
    assert record['status'] == expected_cli_status
    assert events == ['execute', 'render']
    saved = read_saved(tmp_path, _RUN_ID)
    assert saved['status'] == status
    summary = saved['summary']
    assert isinstance(summary, dict)
    assert summary['cells']['r3'] == r3
    model_refs = saved['artifacts']
    assert isinstance(model_refs, dict) and 'model/r3-pretrain.pt' in model_refs
    counts = saved['counts']
    assert isinstance(counts, dict)
    assert counts['attempted_real_blocks'] == 2
    assert counts['completed_real_blocks'] == (2 if status == 'SUCCEEDED' else 1)
    if status != 'SUCCEEDED':
        assert 'r4' not in summary['cells']
        assert summary['reason'] == reason
    result = tmp_path / 'result' / _RUN_ID
    assert {path.name for path in result.iterdir()} == (
        set() if fault == 'report' else {'report.md', 'index.html', 'source.json'}
    )
    if fault != 'report':
        assert json.loads((result / 'source.json').read_bytes()) == {
            'schema': 1, **{key: saved[key] for key in ('run_id', 'run_ref', 'run_sha256')},
        }
        html = (result / 'index.html').read_text(encoding='utf-8')
        assert 'r3-groups' in html
        assert ('r4-groups' in html) == (status == 'SUCCEEDED')
    assert cli.main(argv) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == 'OCCUPIED'
    assert events == ['execute', 'render']


def test_wrong_run_id_does_not_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, 'Clocks', _clocks)
    assert cli.main(['run', '--config', str(_CONFIG), '--root', str(tmp_path),
                     '--run-id', 'other-id', '--deadline-utc', _DEADLINE]) == 2
    assert json.loads(capsys.readouterr().err)['reason'] == 'INVALID_RUN_ID'
    assert list(tmp_path.iterdir()) == []
