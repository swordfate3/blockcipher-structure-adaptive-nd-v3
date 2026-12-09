import json
import os
import subprocess
import sys
from importlib.machinery import ModuleSpec, SourceFileLoader
from pathlib import Path

import pytest
from cipher_lab_plugins.direct_block.cross_structure_state_pair import cli, config

from cipher_lab.config import _load

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / 'configs/direct-block-cross-structure-state-pair.json'
_PACKAGE = 'cipher_lab_plugins.direct_block.cross_structure_state_pair'


def test_frozen_recipe() -> None:
    assert _load(_CONFIG) == config.recipe()
    assert config.DIFFERENCES == {
        'simon': 0x40, 'skinny': 0x2000, 'simeck': 0x40,
        'speck': 0x0000008080000000, 'cham': 0x8000400000000000,
    }
    assert config.SLOTS == tuple(
        f'{cipher}-c{r}' for cipher in config.CIPHERS for r in (7, 10)
    )
    assert config.work_caps()['fits'] == 10
    assert config.work_caps()['suffix_endpoints'] == 11_474_560
    assert config.CAPS['optimizer_updates'] == 390_800
    assert config.CAPS['forward_rows'] == 100_737_280


def test_stdlib_cli(tmp_path: Path) -> None:
    script = (
        'import sys\n'
        'from cipher_lab.cli import main\n'
        f'from {_PACKAGE} import cli\n'
        'assert main(sys.argv[1:]) == 0\n'
        'sources = cli.source_identity()\n'
        'assert "src/cipher_lab/ciphers/suffix64.py" in sources\n'
        'assert "src/cipher_lab/models/dedicated/speck_resnet.py" in sources\n'
        'assert "torch" not in sys.modules and "numpy" not in sys.modules\n'
        f'assert not any("{_PACKAGE}." + name in sys.modules '
        'for name in ("data", "training", "runtime", "report", "score"))\n'
    )
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, 'check', '--plugin', f'{_PACKAGE}.cli',
         '--config', str(_CONFIG)], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(str(_ROOT / sub)
                                                      for sub in ('src', 'plugins'))),
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['status'] == 'VALID'
    assert not list(tmp_path.iterdir())


def test_run_rejects_runtime_shadow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture[str]) -> None:
    module = f'{_PACKAGE}.runtime'
    monkeypatch.setenv(config.SOURCE_PIN_ENV, 'a' * 64)
    monkeypatch.delitem(sys.modules, module, raising=False)
    path = tmp_path / 'runtime.py'
    path.write_text('raise AssertionError("must not import")\n', encoding='utf-8')

    class Finder:
        def find_spec(self, fullname: str, search: object) -> ModuleSpec | None:
            if fullname == module:
                return ModuleSpec(fullname, SourceFileLoader(fullname, str(path)), origin=str(path))
            return None

    monkeypatch.setattr(sys, 'meta_path', [Finder(), *sys.meta_path])
    assert cli.main(['run']) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == 'SOURCE_CHANGED'
    assert module not in sys.modules


def test_check_rejects_nonexact_json(tmp_path: Path,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / 'config.json'
    recipe = config.recipe()
    recipe['epochs'] = float(config.EPOCHS)
    path.write_text(json.dumps(recipe), encoding='utf-8')
    assert cli.main(['check', '--config', str(path)]) == 2
    assert json.loads(capsys.readouterr().err)['reason'] == 'INVALID_ARGUMENTS_OR_CONFIG'
