"""Exact acceptance and doubled accounting; no numerical experiment."""
from __future__ import annotations

import builtins
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest

CONFIG = Path('configs/innovation1-speck64-r7-matched-resnet.json')
RUN_ID = 'innovation1-speck64-r7-matched-resnet-20261203-01'
NAMESPACE = 'innovation1-speck64-r7-matched-resnet-v1-20261203'
ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261203-speck64-r7-matched-resnet-01'


def test_exact_roundtrip_static_counts_and_fit_scope() -> None:
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single.config import estimate as shared_estimate
    from cipher_lab_plugins.innovation1.four_single.config import official as shared_official
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
    from cipher_lab_plugins.innovation1.speck_compare.config import (
        COMPARE,
        SLOTS,
        estimate,
        fit_recipe,
        official,
    )

    recipe = load_config(CONFIG)
    assert recipe is COMPARE and official(recipe, RUN_ID) is recipe
    assert shared_official(recipe, RUN_ID) is recipe
    value = recipe.to_dict()
    assert value == json.loads(CONFIG.read_text())
    assert (value['run_id'], value['namespace'], value['output_root']) == (RUN_ID, NAMESPACE, ROOT)
    assert value['tasks'] == [{'cipher': 'SPECK', 'rounds': 7, 'difference': 551903297536}]
    assert SLOTS == ('M-best', 'ResNet-best')
    assert [m['arm'] for m in value['models']] == ['M', 'ResNet']
    assert [m['spec']['parameters'] for m in value['models']] == [1087509, 85025]
    assert value['optimizer'] == SPECK_R7_DIFFALIGN.to_dict()['optimizer']
    assert value['deadlines'] == {'fit_seconds': 10800, 'native_wall_seconds': 28800}
    data = value['data']['SPECK']
    assert data['namespace'] == data['shuffle_namespace'] == SPECK_R7_DIFFALIGN.namespace
    assert data['shuffle_seed'] == 26111743 and data['replay_start_cycle_each'] == 0
    assert data['source']['train']['sha256'] == (
        '5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee')
    assert 'weight_source' not in value and value['test']['prior_test_reuse'] is False
    n = estimate(recipe)
    assert shared_estimate(recipe) == n
    assert [n[k] for k in ('fits', 'epochs', 'initializations', 'optimizer_constructors', 'retries',
        'optimizer_updates', 'updates_each', 'train_rows', 'dev_rows', 'test_rows_each',
        'forward_rows', 'real_blocks', 'null_words', 'dev_tail_rows', 'batch_payloads',
        'expected_payloads', 'panel_bound_bytes', 'batch_ledger_bound_bytes')] == [
        2, 20, 2, 2, 0, 36000, 18000, 180000000, 20000000, 262144,
        200524288, 524288, 0, 64, 160, 163, 9699328, 36864320]
    assert n['artifact_peak_bound_bytes'] < recipe.resources.artifact_bytes
    for arm in ('M', 'ResNet'):
        view = fit_recipe(recipe, arm)
        assert view.namespace == view.streams.namespace == SPECK_R7_DIFFALIGN.namespace
        assert view.training == recipe.training == view.streams.training
        assert view.pool_source == recipe.pool_source
        assert view.to_dict()['view_scope'] == 'train-dev-only'
        assert 'test' not in view.to_dict()['selection']
        assert 'test_namespace' not in view.to_dict()['data']['SPECK']
    with pytest.raises(ValueError):
        fit_recipe(recipe, 'D-ResNet')


@pytest.mark.parametrize(('section', 'key', 'other'), [
    ('training', 'epochs', 11), ('training', 'batch_groups', 4996),
    ('resources', 'wall_seconds', 28801), ('optimizer', 'loss', 'MSE'),
    ('optimizer', 'amsgrad', True), ('seeds', 'init', 0), ('test', 'prior_test_reuse', True),
    ('deadlines', 'fit_seconds', 10801), ('', 'run_id', 'other'),
    ('', 'namespace', 'historical'), ('', 'weight_source', {}),
])
def test_nearby_config_is_not_an_authorization(
        tmp_path: Path, section: str, key: str, other: Any) -> None:
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE, official

    raw = deepcopy(COMPARE.to_dict())
    (raw[section] if section else raw)[key] = other
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        load_config(path)
    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        official(replace(COMPARE, training=replace(COMPARE.training, epochs=True)), RUN_ID)


def test_launch_is_exact_disjoint_and_gpu_pinned() -> None:
    from cipher_lab_plugins.innovation1.present_neighborhood.config import GPU_UUID
    from cipher_lab_plugins.innovation1.speck_compare.config import COMPARE, validate_launch

    validate_launch(PureWindowsPath(ROOT), GPU_UUID)
    source = PureWindowsPath(COMPARE.pool_source.root)
    for root in (source, source / 'child', source.parent, PureWindowsPath(ROOT) / 'child',
                 PureWindowsPath(ROOT) / '..' / 'other', PureWindowsPath('relative')):
        with pytest.raises(ValueError):
            validate_launch(root, GPU_UUID)
    with pytest.raises(ValueError):
        validate_launch(PureWindowsPath(ROOT), 'GPU-00000000-0000-0000-0000-000000000000')


def test_check_is_stdlib_and_has_no_write_or_admission(
        monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import application, cli, source

    original = builtins.__import__

    def static(name: str, *args: Any, **kwargs: Any) -> Any:
        assert not name.startswith(('torch', 'numpy', 'secrets', 'cipher_lab.ciphers'))
        return original(name, *args, **kwargs)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('static check attempted admission/output')

    monkeypatch.setattr(builtins, '__import__', static)
    monkeypatch.setattr(application, 'make_resources', forbidden)
    monkeypatch.setattr(source, 'source_identity', forbidden)
    original_open = Path.open

    def readonly(path: Path, mode: str = 'r', *args: Any, **kwargs: Any) -> Any:
        assert not any(char in mode for char in 'wa+')
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', readonly)
    assert cli.main(['check', '--config', str(CONFIG)]) == 0
    saved = json.loads(capsys.readouterr().out)
    assert saved['estimate']['forward_rows'] == 200524288
    assert saved['scope'] == 'STATIC_ONLY_NO_DEVICE_ADMISSION'
