"""Clean-source CLI check and declared lazy-import closure; no private inputs."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from cipher_lab_plugins.direct_block.simon_skinny_pair import cli, config

_ROOT = Path(config.__file__).resolve().parents[4]


def test_clean_cli_and_source_closure(tmp_path: Path) -> None:
    identity = cli.source_identity()
    extra = ('src/cipher_lab/cli.py', 'src/cipher_lab/plugin_cli.py', '.gitignore',
             'configs/direct-block-simon-skinny-pair.json')
    for relative in (*identity, *extra):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_ROOT / relative, target)
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins')),
           'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
    prefix = '''
import sys
class BlockScience:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in {'torch', 'numpy'}:
            raise AssertionError('scientific import during clean check')
sys.meta_path.insert(0, BlockScience())
'''
    command = prefix + '''
from cipher_lab.cli import main
raise SystemExit(main())
'''
    checked = subprocess.run([sys.executable, '-B', '-c', command, '--plugin',
                              cli.__name__, 'check', '--config',
                              'configs/direct-block-simon-skinny-pair.json'],
                             cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert checked.returncode == 0, checked.stderr
    assert json.loads(checked.stdout)['recipe'] == config.recipe()
    source = subprocess.run([sys.executable, '-B', '-c', prefix + '''
import json
from cipher_lab_plugins.direct_block.simon_skinny_pair import cli
files = cli.source_identity()
print(json.dumps({'files': files, 'sha256': cli.release_source_sha256(files)}))
'''], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert source.returncode == 0, source.stderr
    assert json.loads(source.stdout) == {'files': identity,
                                         'sha256': cli.release_source_sha256(identity)}
    imported = subprocess.run([sys.executable, '-B', '-c', '''
import os, secrets, sys
from pathlib import Path
# Fake bootstrap entropy only; imports do not run cipher, models or machine APIs.
os.urandom = lambda n: bytes(n)
secrets.randbits = lambda n: 0
import torch
import numpy.random

def forbidden(*args, **kwargs):
    raise AssertionError('science called in source-closure import test')

os.urandom = forbidden
for name in ('randbits', 'token_bytes', 'randbelow', 'choice'):
    setattr(secrets, name, forbidden)
for cls in (torch.optim.RMSprop, torch.optim.Adam, torch.optim.SGD):
    cls.__init__ = forbidden
for name in ('init', '_lazy_init', 'device_count', 'get_device_properties'):
    setattr(torch.cuda, name, forbidden)
torch.nn.Module._call_impl = forbidden
torch.Tensor.backward = forbidden
from cipher_lab_plugins.direct_block.simon_skinny_pair import (
    audit, cli, data, report, runtime, score, training,
)
files = cli.source_identity()
root = Path.cwd()
for name, module in tuple(sys.modules.items()):
    if not name.startswith(('cipher_lab.', 'cipher_lab_plugins.')):
        continue
    path = getattr(module, '__file__', None)
    if path and Path(path).suffix == '.py':
        relative = Path(path).resolve().relative_to(root).as_posix()
        assert relative in files, (name, relative)
print('CLOSURE_OK', len(files))
'''], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert imported.returncode == 0, imported.stderr
    assert imported.stdout.strip() == f'CLOSURE_OK {len(identity)}'
    assert not list(tmp_path.rglob('__pycache__'))
