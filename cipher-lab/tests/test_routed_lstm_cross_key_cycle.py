"""Synthetic cross-key cycle with real storage and a tiny CPU-only checkpoint fixture."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint, engine, resources
from cipher_lab_plugins.direct_block.present64_frontier import data as present
from cipher_lab_plugins.direct_block.routed_lstm import cross_key_cli as cli
from cipher_lab_plugins.direct_block.routed_lstm import cross_key_config as config
from cipher_lab_plugins.direct_block.routed_lstm import model
from torch import Tensor, nn

from cipher_lab.artifacts import ArtifactError, read_saved
from cipher_lab.ciphers import present_prefix
from cipher_lab.execution import Clocks, Meter, Stopped

_LAB = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.routed_lstm'
_CONFIG = _LAB / 'configs/direct-block-routed-lstm-cross-key.json'
_RUN_ID = 'innovation2-present80-r3-cross-key-20261201'


def test_stdlib_check(tmp_path: Path) -> None:
    script = '''
import runpy, sys
from importlib.abc import MetaPathFinder
class BlockScience(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if (fullname.split('.')[0] in ('torch', 'numpy')
                or fullname.startswith('cipher_lab.ciphers')
                or fullname.rsplit('.', 1)[-1] in (
                    'cross_key_eval', 'cross_key_data', 'cross_key_score',
                    'cross_key_report', 'resources', 'engine', 'training')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockScience())
from cipher_lab_plugins.direct_block.routed_lstm.cross_key_cli import source_identity
source = source_identity()
for name in ('cli', 'config', 'eval', 'data', 'score', 'report'):
    assert f'cipher_lab_plugins/direct_block/routed_lstm/cross_key_{name}.py' in source
runpy.run_module('cipher_lab.cli', run_name='__main__')
'''
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(str(_LAB / name)
                                                      for name in ('src', 'plugins', 'tests'))}
    for var in ('PRESENT_R3_CHECKPOINT', 'PRESENT_R3_KEY_BATCH'):
        env.pop(var, None)
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, 'check', '--plugin',
         f'{_PACKAGE}.cross_key_cli', '--config', str(_CONFIG)], cwd=tmp_path,
        check=True, capture_output=True, text=True, env=env,
    )
    assert list(tmp_path.iterdir()) == []
    recipe = json.loads(result.stdout)['recipe']
    assert recipe == json.loads(_CONFIG.read_bytes()) == config.recipe()
    assert recipe['wall_seconds'] == 900 and recipe['batch_size'] == 250
    assert recipe['key_batch_id'] == recipe['run_id'] == _RUN_ID
    assert recipe['count_caps'] == dict(real_blocks=4194320, forward_rows=65536,
                                        optimizer_updates=0, null_words=0)
    assert config.EXPECTED_KEY_BATCH_SHA256 not in result.stdout
    assert cli.main(['train', '--config', str(_CONFIG)]) == 2
    tampered = tmp_path / 'changed.json'
    tampered.write_text(json.dumps({**recipe, 'batch_size': 256}), encoding='utf-8')
    assert cli.main(['check', '--config', str(tampered)]) == 2


def test_source_closure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.direct_block.routed_lstm import cli as original

    original_source = original.source_identity()
    monkeypatch.setattr(cli, '__file__', str(tmp_path / 'cross_key_cli.py'))
    names = ('cli', 'eval', 'config', 'data', 'score', 'report')
    expected = dict(original_source)
    for name in names:
        filename = f'cross_key_{name}.py'
        sample = name.encode()
        (tmp_path / filename).write_bytes(sample)
        expected[f'cipher_lab_plugins/direct_block/routed_lstm/{filename}'] = (
            sha256(sample).hexdigest()
        )
    assert cli.source_identity() == expected
    (tmp_path / 'cross_key_report.py').unlink()
    with pytest.raises(ArtifactError, match='^SOURCE_UNAVAILABLE$'):
        cli.source_identity()


def _sibling(monkeypatch: pytest.MonkeyPatch, name: str, **members: Any) -> None:
    module = ModuleType(f'{_PACKAGE}.cross_key_{name}')
    vars(module).update(members)
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(('fault', 'code', 'phase', 'reason'), [
    ('', 0, 'COMPLETE', 'COMPLETE'),
    ('siblings', 0, 'COMPLETE', 'COMPLETE'),
    ('kat', 4, 'KAT', 'KAT_FAILED'),
    ('size', 4, 'CHECKPOINT', 'CHECKPOINT_FAILED'),
    ('sha', 4, 'CHECKPOINT', 'CHECKPOINT_FAILED'),
    ('link', 4, 'CHECKPOINT', 'CHECKPOINT_FAILED'),
    ('restore', 4, 'CHECKPOINT', 'CHECKPOINT_FAILED'),
    ('duplicate', 4, 'PLAINTEXT', 'PLAINTEXT_FAILED'),
    ('forward', 4, 'FORWARD', 'FORWARD_FAILED'),
    ('stop', 3, 'FORWARD', 'WALL_LIMIT'),
    ('batch', 4, 'KEY_BATCH', 'KEY_BATCH_FAILED'),
    ('labels', 4, 'LABELS', 'LABELS_FAILED'),
    ('source', 4, 'KEY_BATCH', 'SOURCE_CHANGED'),
    ('report', 4, 'COMPLETE', 'REPORT_FAILED'),
])
def test_saved_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                     capsys: pytest.CaptureFixture[str], fault: str, code: int,
                     phase: str, reason: str) -> None:
    siblings = fault == 'siblings'
    rows, key_count = 501, 64 if siblings else 3
    monkeypatch.setattr(config, 'ROWS', rows)
    monkeypatch.setattr(config, 'KEY_COUNT', key_count)
    monkeypatch.setattr(config, 'CAPS', config.counts(key_count, kat=True, predicted=True))
    monkeypatch.setattr(config, 'GPU_DEVICE', 'cpu')
    monkeypatch.setattr(cli, '_device', lambda: {'fixture': True})
    monkeypatch.setattr(resources, 'working_set_bytes', lambda: 1)
    monkeypatch.setattr(engine, 'configure_runtime', lambda: {'dtype': 'torch.float32'})
    events: list[str] = []
    chunks: list[int] = []
    source = {'fake/source.py': 'a' * 64}
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(source))
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(wall=lambda: 1., cpu=lambda: 0.,
                                                     utc=lambda: datetime(2030, 1, 1, tzinfo=UTC)))
    source_points = np.arange(rows, dtype=np.uint64) + np.uint64(0x8000000000000000)
    expected_bits = np.array([[int(c) for c in f'{word:064b}'] for word in source_points],
                             dtype=np.float32)
    label_secret = b'private-fixture-key-batch-marker'
    private_path = tmp_path / 'private-batch-fixture'
    packed_fixture = (b''.join(i.to_bytes(10, 'big') for i in range(1, key_count + 1))
                      if siblings else label_secret)
    private_digest = sha256(packed_fixture).hexdigest()
    if siblings:
        private_path.write_bytes(packed_fixture)
    monkeypatch.setenv('PRESENT_R3_KEY_BATCH', str(private_path))
    monkeypatch.setattr(config, 'EXPECTED_KEY_BATCH_SHA256', private_digest)
    used: dict[str, Any] = {'rows': 0, 'logits': None}

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('production oracle, optimizer, or CUDA was called')

    def fake_oracle(points: present.Words, key: present.Key,
                    rounds: tuple[int, ...]) -> present.Words:
        ordinal = 1 + sum(event.startswith('labels:') for event in events)
        assert key == (ordinal, 0, 0) and rounds == (3,)
        events.append(f'labels:{ordinal}')
        assert used['meter'].snapshot()['completed_forward_rows'] == rows
        np.testing.assert_array_equal(points, source_points)
        return np.full((rows, 1), np.uint64(ordinal), dtype=np.uint64)

    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', fake_oracle if siblings else forbidden)
    monkeypatch.setattr(torch.optim, 'RMSprop', forbidden)
    monkeypatch.setattr(torch.optim, 'Adam', forbidden)
    monkeypatch.setattr(torch.cuda, 'init', forbidden)

    class Predictor(nn.Module):
        def __init__(self, weight: float) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(weight, dtype=torch.float32))

        def forward(self, inputs: Tensor) -> Tensor:
            assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()
            assert not torch.is_autocast_enabled('cpu')
            assert not self.training and not self.weight.requires_grad and self.weight.item() == 2
            assert inputs.dtype == self.weight.dtype == torch.float32
            first, last = used['rows'], used['rows'] + len(inputs)
            np.testing.assert_array_equal(inputs.numpy(), expected_bits[first:last])
            chunks.append(len(inputs))
            events.append('forward')
            used['rows'] = last
            if fault == 'stop':
                raise Stopped('WALL_LIMIT')
            if fault == 'forward':
                return torch.full_like(inputs, float('nan'))
            if fault == 'source':
                source['fake/source.py'] = 'b' * 64
            return inputs * self.weight

    identity = 'direct-block-routed-lstm-v1/present-routed'
    raw = checkpoint.dump(Predictor(2.), identity=identity if fault != 'restore' else 'wrong')
    fixture = tmp_path / 'checkpoint-fixture.pt'
    fixture.write_bytes(raw + (b'bad-size' if fault == 'size' else b''))
    if fault == 'link':
        link = tmp_path / 'checkpoint-symlink'
        link.symlink_to(fixture)
        fixture = link
    monkeypatch.setenv('PRESENT_R3_CHECKPOINT', str(fixture))
    monkeypatch.setattr(config, 'CHECKPOINT_SIZE', len(raw))
    monkeypatch.setattr(config, 'CHECKPOINT_SHA256',
                        '0' * 64 if fault == 'sha' else sha256(raw).hexdigest())

    def build(cipher: str, arm: str, seed: int) -> nn.Module:
        assert (cipher, arm, seed) == ('present', 'routed', 71)
        events.append('build')
        return Predictor(-1.)

    monkeypatch.setattr(model, 'build', build)
    restore = checkpoint.restore

    def restore_strict(network: nn.Module, data: bytes, *, identity: str, max_bytes: int) -> None:
        assert identity == 'direct-block-routed-lstm-v1/present-routed'
        assert data == raw and max_bytes == config.CHECKPOINT_BYTES
        events.append('restore')
        restore(network, data, identity=identity, max_bytes=max_bytes)

    monkeypatch.setattr(checkpoint, 'restore', restore_strict)

    def gate(meter: Meter) -> None:
        events.append('kat')
        meter.reserve('real_blocks', 16)
        if fault == 'kat':
            raise ValueError(label_secret.decode())
        meter.complete('real_blocks', 16)
        used['meter'] = meter

    def sample(count: int, meter: Meter) -> present.Words:
        assert count == rows and meter is used['meter']
        events.append('sample')
        return source_points if fault != 'duplicate' else np.zeros(count, dtype=np.uint64)

    monkeypatch.setattr(present, 'gate', gate)
    monkeypatch.setattr(present, '_sample', sample)

    def read_batch(path: Path, expected_sha256: str, count: int) -> bytes:
        assert (path, expected_sha256, count) == (private_path, private_digest, key_count)
        assert chunks == [250, 250, 1] and events.count('restore') == 1
        assert used['meter'].snapshot()['completed_forward_rows'] == rows
        assert used['meter'].snapshot()['completed_real_blocks'] == 16
        events.append('read')
        if fault == 'batch':
            raise ValueError(str(path))
        if siblings:
            return read_fixture(path, expected_sha256, count)
        return label_secret

    def labels(raw: bytes, *, ordinal: int, points: present.Words, meter: Meter,
               encrypt: present.Encrypt) -> present.Bytes:
        np.testing.assert_array_equal(points, source_points)
        assert raw == label_secret and encrypt is forbidden and not points.flags.writeable
        assert meter.snapshot()['completed_forward_rows'] == rows
        assert ordinal == 1 + sum(event.startswith('labels:') for event in events)
        events.append(f'labels:{ordinal}')
        meter.reserve('real_blocks', rows)
        if fault == 'labels' and ordinal == 2:
            raise ValueError(raw.hex())
        meter.complete('real_blocks', rows)
        return np.full((rows, 64), ordinal % 2, dtype=np.uint8)

    def measure(logits: Any, labs: Any) -> dict[str, object]:
        ordinal = int(events[-1].split(':')[1])
        events.append(f'score:{ordinal}')
        np.testing.assert_array_equal(logits, expected_bits * 2)
        assert logits.dtype == np.float32 and not logits.flags.writeable
        assert labs.shape == (rows, 64) and (labs == ordinal % 2).all()
        if used['logits'] is None:
            used['logits'] = logits
        assert used['logits'] is logits
        return {'synthetic_score': ordinal}

    def summarize(scores: Any) -> dict[str, object]:
        events.append('aggregate')
        assert list(scores) == [{'synthetic_score': i} for i in range(1, key_count + 1)]
        return {'synthetic_keys': len(scores)}

    def report(saved: dict[str, object]) -> dict[str, bytes]:
        assert saved == read_saved(tmp_path, _RUN_ID)
        events.append('report')
        if fault == 'report':
            raise ValueError(str(private_path))
        provenance = {'schema': 1, 'run_id': _RUN_ID, 'run_ref': f'data/{_RUN_ID}/run.json',
                      'run_sha256': saved['run_sha256']}
        return {'report.md': b'synthetic report', 'index.html': b'<p>synthetic report</p>',
                'source.json': json.dumps(provenance).encode()}

    if siblings:
        from cipher_lab_plugins.direct_block.routed_lstm import cross_key_data

        read_fixture = cross_key_data.read_batch
        monkeypatch.setattr(cross_key_data, 'read_batch', read_batch)
    else:
        _sibling(monkeypatch, 'data', read_batch=read_batch, labels=labels)
        _sibling(monkeypatch, 'score', measure=measure, summarize=summarize)
        _sibling(monkeypatch, 'report', report_files=report)
    active_config = tmp_path / 'cycle.json'
    active_config.write_text(json.dumps(config.recipe()), encoding='utf-8')
    args = ['run', '--config', str(active_config), '--root', str(tmp_path), '--deadline-utc',
            '2030-01-01T00:10:00Z', '--run-id']
    assert cli.main([*args, 'wrong-run']) == 2
    assert not (tmp_path / 'data').exists()
    capsys.readouterr()
    with torch.autocast('cpu'):
        assert cli.main([*args, _RUN_ID]) == code
    saved: Any = read_saved(tmp_path, _RUN_ID)
    if code == 0 or fault == 'report':
        status = 'SUCCEEDED'
    else:
        status = 'STOPPED' if fault == 'stop' else 'FAILED'
    assert saved['status'] == status
    assert saved['summary']['phase'] == phase
    assert saved['artifacts'] == {} and not (tmp_path / 'models').exists()
    for unit in ('optimizer_updates', 'null_words'):
        assert saved['counts'][f'attempted_{unit}'] == saved['counts'][f'completed_{unit}'] == 0
    if status == 'SUCCEEDED':
        summary = saved['summary']
        assert summary['key_batch_id'] == _RUN_ID and summary['public_kat'] == 'PASSED'
        assert summary['plaintext_sha256'] == sha256(b''.join(
            int(word).to_bytes(8, 'big') for word in source_points)).hexdigest()
        assert summary['checkpoint_sha256'] == sha256(raw).hexdigest()
        assert [key['key_id'] for key in summary['keys']] == [f'K{i:02}'
                                                             for i in range(1, key_count + 1)]
        if siblings:
            assert all(key['total_bits'] == rows * 64 for key in summary['keys'])
            assert 'ci_lo' in summary['aggregate']['accuracy']
        else:
            assert [key['synthetic_score'] for key in summary['keys']] == list(
                range(1, key_count + 1))
            assert summary['aggregate'] == {'synthetic_keys': key_count}
        for key, count in config.CAPS.items():
            assert saved['counts'][f'attempted_{key}'] == count
            assert saved['counts'][f'completed_{key}'] == count
        assert [event for event in events if event.startswith('labels:')] == [
            f'labels:{i}' for i in range(1, key_count + 1)]
    else:
        assert saved['summary']['reason'] == reason and not saved['summary'].get('keys')
    if fault in ('stop', 'forward'):
        assert saved['counts']['attempted_forward_rows'] == 250
        assert saved['counts']['completed_forward_rows'] == 0
    if fault in ('kat', 'size', 'sha', 'link', 'restore', 'duplicate', 'forward', 'stop', 'source'):
        assert 'read' not in events
    if fault in ('kat', 'size', 'sha', 'link'):
        assert 'build' not in events
    report_dir = tmp_path / 'result' / _RUN_ID
    if code == 0:
        assert {path.name for path in report_dir.iterdir()} == {
            'report.md', 'index.html', 'source.json'}
    public = [json.dumps(saved), *(path.read_text() for path in report_dir.iterdir())]
    output = capsys.readouterr()
    public.extend([output.out, output.err])
    assert json.loads(output.err if code else output.out)['reason'] == reason
    for secret in (str(private_path), private_digest, label_secret.decode(), label_secret.hex()):
        assert all(secret not in item for item in public)
    if not fault:
        seen = list(events)
        assert cli.main([*args, _RUN_ID]) == 4
        assert events == seen and read_saved(tmp_path, _RUN_ID) == saved
