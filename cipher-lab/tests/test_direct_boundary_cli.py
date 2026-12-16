"""Public CLI admission and source origin checks; no science provider calls."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from cipher_lab_plugins.direct_block.direct_boundary import cli, config, runtime
from cipher_lab_plugins.direct_block.simeck_r3_filtered_arm import config as hardware

from cipher_lab.artifacts import ArtifactError
from cipher_lab.cli import main
from cipher_lab.execution import Clocks

_CFG = 'configs/direct-block-direct-boundary.json'


def test_stdlib_check() -> None:
    script = '''
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in ('numpy', 'torch'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from cipher_lab.cli import main
from cipher_lab_plugins.direct_block.direct_boundary.cli import source_identity
identity = source_identity()
assert 'src/cipher_lab/ciphers/cham.py' in identity
assert 'plugins/cipher_lab_plugins/direct_block/direct_boundary/training.py' in identity
raise SystemExit(main(sys.argv[1:]))
'''
    proc = subprocess.run([sys.executable, '-B', '-c', script, 'check', '--plugin',
                           cli.__name__, '--config', _CFG], capture_output=True, timeout=30,
                          text=True, check=True)
    assert json.loads(proc.stdout) == {'status': 'VALID', 'recipe': config.recipe()}


@pytest.mark.parametrize(('pin', 'reason'), [(None, 'SOURCE_PIN_MISSING'),
                                              ('x', 'SOURCE_PIN_INVALID'),
                                              ('0' * 64, 'SOURCE_CHANGED')])
def test_pin_before_claim(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                          capsys: pytest.CaptureFixture[str], pin: str | None, reason: str) -> None:
    if pin is None:
        monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    else:
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    now = datetime(2026, 12, 16, tzinfo=UTC)
    monkeypatch.setattr(cli, 'Clocks', lambda: Clocks(lambda: 0., lambda: 0., lambda: now))
    assert main(['run', '--plugin', cli.__name__, '--config', _CFG, '--root', str(tmp_path),
                 '--run-id', config.RUN_ID, '--deadline-utc',
                 (now + timedelta(hours=72)).isoformat()]) == 4
    assert not list(tmp_path.iterdir())
    assert json.loads(capsys.readouterr().err)['reason'] == reason


def test_source_origin(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    name = cli.__name__.removesuffix('.cli') + '.report'
    fake = tmp_path / 'report.py'
    fake.touch()
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(__file__=str(fake)))
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli.source_identity()


def test_gpu0_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = torch.cuda
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', hardware.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', hardware.CUBLAS_WORKSPACE_CONFIG)
    monkeypatch.setattr(cuda, 'device_count', lambda: 1)
    props = SimpleNamespace(name='fake GPU', total_memory=32 << 30, uuid=hardware.GPU_UUID)
    monkeypatch.setattr(cuda, 'get_device_properties', lambda _: props)
    monkeypatch.setattr(cuda, 'mem_get_info', lambda _: (32 << 30, 32 << 30))
    assert runtime.device()['physical_gpu_index'] == 0
    props.uuid = 'fake other GPU'
    with pytest.raises(ValueError, match='GPU identity'):
        runtime.device()
