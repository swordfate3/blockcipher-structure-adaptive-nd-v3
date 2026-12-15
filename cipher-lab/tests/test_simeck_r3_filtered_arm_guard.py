"""Frozen recipe and strict restore use the new identity and actual batch count."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.simeck_r3_filtered_arm import (
    cli,
    config,
    runtime,
    score,
    training,
)
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import cli as old_cli
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import config as old_config

_ROOT = Path(config.__file__).resolve().parents[4]
_JSON = _ROOT / 'configs' / 'direct-block-simeck-r3-filtered-arm.json'
_OLD_JSON = _ROOT / 'configs' / 'direct-block-simeck-r3-predicted-pair.json'


def test_frozen_config_and_old_batch_binding() -> None:
    recipe = config.recipe()
    assert recipe['run_id'] == 'innovation2-simeck-r3-d16-5m-20261215'
    assert recipe['test_admission'] == (
        'global, after all 6 weights pass strict restore and DEV is validated')
    assert config.CI_FAMILY == 12
    assert recipe['updates_per_fit_cap'] == 390_640
    assert recipe['count_caps'] == {
        'forward_rows': 610_589_824, 'null_words': 0,
        'optimizer_updates': 2_343_840, 'real_blocks': 71_032_214,
    }
    assert recipe['work_caps'] == {
        'fits': 6, 'train_presentations': 600_000_000, 'dev_forward_pairs': 49_152,
        'test_forward_pairs': 393_216, 'anchor_blocks': 10_147_456,
        'predictor_rows': 10_147_456, 'suffix_blocks': 60_884_736, 'kat_blocks': 22,
    }
    assert recipe['gpu_device'] == 'cuda:0'
    assert (recipe['physical_gpu_index'], recipe['gpu_uuid']) == (
        0, 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7')
    assert json.loads(_JSON.read_text(encoding='utf-8')) == recipe
    assert config.SOURCE_PIN_ENV != old_config.SOURCE_PIN_ENV
    assert sha256(_OLD_JSON.read_bytes()).hexdigest() == (
        '900988b19b96d78742bf6966f6d4f63b363cf9f8b0c7dfea0b7847322487ee3b')
    old_identity = old_cli.source_identity()
    assert old_cli.release_source_sha256(old_identity) == (
        'a218c05b4214caae351c0303d4ec0052d74b4da5ccd846e424071a2882f0503a')
    identity = cli.source_identity()
    assert len(identity) > len(old_identity)
    assert old_identity.items() <= identity.items()


@pytest.mark.parametrize('wrong_uuid', [False, True], ids=['configured-card', 'wrong-uuid'])
def test_production_device_admission(monkeypatch: pytest.MonkeyPatch, wrong_uuid: bool) -> None:
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', config.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', config.CUBLAS_WORKSPACE_CONFIG)
    cuda_uuid = ('00000000-0000-0000-0000-000000000000' if wrong_uuid
                 else config.GPU_UUID.removeprefix('GPU-').upper())
    free = config.GPU_FREE_BYTES
    props = Mock(return_value=SimpleNamespace(
        uuid=cuda_uuid, name='Fake CUDA', total_memory=2 * free))
    memory = Mock(return_value=(free, 2 * free))
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', props)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', memory)
    configure = Mock(return_value={'device': config.GPU_DEVICE})
    start_run = Mock()
    monkeypatch.setattr(runtime, 'configure', configure)
    monkeypatch.setattr(training, 'run', start_run)
    summary: dict[str, object] = {}
    meter, store = Mock(), Mock()

    if wrong_uuid:
        with pytest.raises(ValueError, match='GPU_IDENTITY'):
            training.production(meter, store, summary)
        assert summary == {'phase': 'DEVICE'}
        memory.assert_not_called()
        configure.assert_not_called()
        start_run.assert_not_called()
    else:
        training.production(meter, store, summary)
        assert summary == {
            'phase': 'RUNTIME', 'runtime': {'device': config.GPU_DEVICE},
            'device': {'logical_device': config.GPU_DEVICE,
                       'physical_gpu_index': config.GPU_PHYSICAL_INDEX,
                       'uuid': config.GPU_UUID, 'name': 'Fake CUDA', 'total_bytes': 2 * free,
                       'visible_count': 1, 'free_bytes': free},
        }
        memory.assert_called_once_with(config.GPU_DEVICE)
        configure.assert_called_once_with(torch.device(config.GPU_DEVICE))
        start_run.assert_called_once()
    props.assert_called_once_with(config.GPU_DEVICE)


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
''', 'check', '--plugin', cli.__name__, '--config', str(_JSON)], cwd=_ROOT,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join(('src', 'plugins'))},
        capture_output=True, text=True, timeout=120, check=False)
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout)['recipe'] == config.recipe()
    assert cli.main(['check', '--config', str(_OLD_JSON)]) == 2


def test_checkpoint_restore_receipt_checks_dynamic_bn_count() -> None:
    rows = 4_999_521
    expected_steps = config.steps_per_fit(rows)
    full_steps = config.steps_per_fit(config.SPLIT_ROWS['train'])
    assert expected_steps == 390_600 < full_steps
    model = torch.nn.Sequential(torch.nn.BatchNorm1d(2))
    state = dict(model.state_dict())
    state['0.num_batches_tracked'].fill_(expected_steps)
    identity = f'{config.METHOD}/k02-d16-predicted-correct/e20'
    writer = BytesIO()
    torch.save({'identity': identity, 'state': state}, writer)
    raw = writer.getvalue()
    limit = config.CHECKPOINT_BYTES
    validated = runtime._validated_state(model, raw, expected_steps=expected_steps,
                                         identity=identity, max_bytes=limit)
    assert validated['0.num_batches_tracked'].item() == expected_steps
    with pytest.raises(ValueError, match='batch norm batch count'):
        runtime._validated_state(model, raw, expected_steps=full_steps,
                                 identity=identity, max_bytes=limit)
    with pytest.raises(ValueError, match='checkpoint identity'):
        runtime._validated_state(model, raw, identity=identity + '-old',
                                 max_bytes=limit, expected_steps=expected_steps)


def test_old_source_pin_cannot_admit_new_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    old_pin = old_cli.release_source_sha256(old_cli.source_identity())
    monkeypatch.setenv(config.SOURCE_PIN_ENV, old_pin)
    assert cli.main(['run', '--config', str(_JSON), '--root', str(tmp_path), '--run-id',
                     config.RUN_ID, '--deadline-utc', '2026-12-16T00:00:00Z']) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == 'SOURCE_CHANGED'
    assert list(tmp_path.iterdir()) == []


def test_test_scores_are_paired_on_the_same_labels() -> None:
    labels = np.array([[0], [1]] * 4, dtype=np.uint8)
    signed = 2. * labels.astype(np.float32) - 1.
    hits = {'true': [1, 0, 0, 1, 0, 1, 1, 1],
            'predicted': [0, 1, 0, 1, 1, 0, 1, 0],
            'predicted-correct': [1, 1, 1, 1, 0, 0, 1, 0]}
    arms = {arm: np.where(np.array(rows)[:, None], signed, -signed)
            for arm, rows in hits.items()}
    outcome = score.test(labels, {d: arms for d in config.D_ROUNDS})
    assert score.valid_test(outcome, len(labels))
    endpoints = outcome['endpoints']
    assert isinstance(endpoints, list) and [endpoint['d'] for endpoint in endpoints] == [16]
    pairs = endpoints[0]['paired']
    assert {contrast: (entry['wins'], entry['losses'], entry['difference'])
            for contrast, entry in pairs.items()} == {
        'predicted-vs-true': (2, 3, -1 / 8),
        'predicted-correct-vs-predicted': (2, 1, 1 / 8),
        'predicted-correct-vs-true': (2, 2, 0.),
    }
    pairs['predicted-correct-vs-predicted']['losses'] += 1
    assert not score.valid_test(outcome, len(labels))
