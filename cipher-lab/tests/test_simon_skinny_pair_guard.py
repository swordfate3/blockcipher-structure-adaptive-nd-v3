"""Frozen recipe, stdlib check path and package source-scanner guards."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import Any, cast

import pytest
from cipher_lab_plugins.direct_block.simon_skinny_pair import cli, config, training
from plugin_isolation import forbidden

_ROOT = Path(config.__file__).resolve().parents[4]
_JSON = _ROOT / 'configs' / 'direct-block-simon-skinny-pair.json'
_SPECK_JSON = _ROOT / 'configs' / 'direct-block-speck-r1-pair.json'
_BANNED = frozenset({'secrets', 'socket', 'urllib', 'requests', 'http', 'token_bytes'})
_SVG_NAMESPACE = 'http://www.w3.org/2000/svg'


def _package() -> Path:
    return Path(config.__file__).resolve().parent


def _names(path: Path) -> list[tuple[int, str]]:
    with path.open('rb') as stream:
        return [(token.start[0], token.string) for token in tokenize.tokenize(stream.readline)
                if token.type == tokenize.NAME]


def test_frozen_config_and_predictor_bindings() -> None:
    recipe = config.recipe()
    assert recipe['method'] == 'direct-block-simon-skinny-pair-v1'
    assert recipe['run_id'] == 'innovation2-simon3-d12-skinny1-d7-5m-20261219'
    assert recipe['source_pin_env'] == 'SIMON_SKINNY_PAIR_SOURCE_SHA256'
    assert recipe['slots'] == list(config.SLOTS) and len(config.SLOTS) == 12
    assert recipe['test_admission'] == (
        'global, after all 12 weights pass strict restore and DEV is validated')
    assert recipe['updates_per_fit_cap'] == 390_640
    assert recipe['kat_blocks_limit'] == 28
    assert recipe['count_caps'] == {
        'real_blocks': 147_569_436, 'null_words': 0,
        'optimizer_updates': 4_687_680, 'forward_rows': 1_224_325_376,
    }
    assert recipe['work_caps'] == {
        'fits': 12, 'train_presentations': 1_200_000_000, 'dev_forward_pairs': 98_304,
        'test_forward_pairs': 3_145_728, 'anchor_blocks': 21_081_344,
        'predictor_rows': 21_081_344, 'suffix_blocks': 126_488_064, 'kat_blocks': 28,
    }
    assert recipe['gpu_device'] == 'cuda:0'
    assert (recipe['physical_gpu_index'], recipe['gpu_uuid']) == (
        0, 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7')
    assert recipe['wall_seconds'] == recipe['cpu_seconds'] == 259_200
    assert recipe['key_wall_seconds'] == recipe['key_cpu_seconds'] == 259_200
    assert json.loads(_JSON.read_text(encoding='utf-8')) == recipe
    predictors = cast(dict[str, dict[str, object]], recipe['predictors'])
    simon = predictors['simon']
    skinny = predictors['skinny']
    assert simon['archive_env'] == 'SIMON_R3_PREDICTOR_MODEL_ARCHIVE'
    assert simon['archive_bytes'] == 16_534_281
    assert simon['parameters'] == 4_131_364
    assert simon['checkpoint_identity'] == {
        'k01': 'direct-block-routed64-r3-v1/simon-r3-k01',
        'k02': 'direct-block-routed64-r3-v1/simon-r3-k02',
    }
    assert simon['source_closure_sha256'] == config.SIMON_R3_PREDICTOR_SOURCE_SHA256
    assert simon['wiring_sha256'] == config.SIMON_R3_WIRING_SHA256
    assert skinny['archive_env'] == 'SKINNY_R1_PREDICTOR_MODEL_ARCHIVE'
    assert skinny['archive_bytes'] == 4_439_045
    assert skinny['parameters'] == 1_108_864
    assert skinny['source_sha256'] == config.SKINNY_R1_PREDICTOR_SOURCE_SHA256
    assert cast(dict[str, object], skinny['architecture'])['lanes'] == 4
    assert cast(dict[str, object], skinny['architecture'])['tokens'] == 16
    baseline = cast(dict[str, object], recipe['historical_baseline'])
    assert baseline['boundary_bracketed'] is False
    assert baseline['paired_with_this_run'] is False


def test_sources_have_no_entropy_or_network_seam() -> None:
    files = sorted(_package().glob('*.py'))
    assert len(files) == 9, 'scan the complete nine-module package'
    raw = '\n'.join(path.read_text(encoding='utf-8') for path in files)
    assert raw.count('http') == raw.count(_SVG_NAMESPACE)
    for word in ('secrets', 'socket', 'urllib', 'requests', 'token_bytes'):
        assert word not in raw, word
    hits = [f'{path.name}:{line}:{name}' for path in files
            for line, name in _names(path) if name in _BANNED]
    assert hits == []


def test_check_is_stdlib_and_old_config_is_rejected() -> None:
    child = subprocess.run([sys.executable, '-B', '-c', '''
import sys

class BlockScience:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] in {'torch', 'numpy'}:
            raise AssertionError('science import during check')

sys.meta_path.insert(0, BlockScience())
from cipher_lab.cli import main
raise SystemExit(main())
''', '--plugin', cli.__name__, 'check', '--config', str(_JSON)], cwd=_ROOT,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins'))},
        capture_output=True, text=True, timeout=120, check=False)
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout)['recipe'] == config.recipe()
    assert cli.main(['check', '--config', str(_SPECK_JSON)]) == 2


def test_old_source_pin_cannot_admit_new_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv(config.SOURCE_PIN_ENV, 'a' * 64)
    assert cli.main(['run', '--config', str(_JSON), '--root', str(tmp_path), '--run-id',
                     config.RUN_ID, '--deadline-utc', '2026-12-20T00:00:00Z']) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == 'SOURCE_CHANGED'
    assert list(tmp_path.iterdir()) == []


def test_run_rejects_non28_gate_contract_before_entry() -> None:
    poisoned = cast(Any, forbidden)
    with pytest.raises(ValueError, match='invalid public gate count'):
        training.run(poisoned, poisoned, {}, kat_blocks=27, gate=poisoned,
                     make_panels=poisoned, make_predictor=poisoned, make_engine=poisoned)


def test_source_identity_matches_fresh_import_closure() -> None:
    root = _package().parents[3]
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join(map(str, (root / 'src', root / 'plugins'))),
           'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
    for name in (config.KEY_ARCHIVE_ENV, config.KEY_ARCHIVE_SHA_ENV,
                 config.SIMON_MODEL_ARCHIVE_ENV, config.SKINNY_MODEL_ARCHIVE_ENV):
        env.pop(name, None)
    child = subprocess.run([sys.executable, '-B', '-c', '''
import json
import sys
from pathlib import Path

from cipher_lab_plugins.direct_block.simon_skinny_pair import cli

startup = cli.source_identity()
from cipher_lab_plugins.direct_block.simon_skinny_pair import (
    audit, data, report, runtime, score, training,
)

root = Path.cwd().resolve()
actual = {
    Path(module.__file__).resolve().relative_to(root).as_posix()
    for name, module in tuple(sys.modules.items())
    if name.partition('.')[0] in {'cipher_lab', 'cipher_lab_plugins'}
}
print(json.dumps({'identity': sorted(startup), 'actual': sorted(actual),
                  'stable': cli.source_identity() == startup}))
'''], cwd=root, env=env, capture_output=True, text=True, check=False, timeout=600)
    assert child.returncode == 0, child.stderr
    observed = json.loads(child.stdout)
    assert observed['stable']
    assert set(observed['actual']) <= set(observed['identity'])
    for stem in cli._STEMS:
        expected = f'plugins/cipher_lab_plugins/direct_block/simon_skinny_pair/{stem}.py'
        assert expected in observed['identity']
