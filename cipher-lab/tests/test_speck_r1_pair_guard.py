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
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import cli as old_cli
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import config as old_config
from cipher_lab_plugins.direct_block.speck_r1_pair import (
    cli,
    config,
    runtime,
    score,
    training,
)

_ROOT = Path(config.__file__).resolve().parents[4]
_JSON = _ROOT / 'configs' / 'direct-block-speck-r1-pair.json'
_OLD_JSON = _ROOT / 'configs' / 'direct-block-simeck-r3-predicted-pair.json'


def test_frozen_config_and_old_batch_binding() -> None:
    recipe = config.recipe()
    assert recipe['run_id'] == 'innovation2-speck-r1-d7-5m-20261218'
    assert recipe['test_admission'] == (
        'global, after all 6 weights pass strict restore and DEV is validated')
    assert config.CI_FAMILY == 12
    assert recipe['updates_per_fit_cap'] == 390_640
    assert recipe['count_caps'] == {
        'forward_rows': 612_162_688, 'null_words': 0,
        'optimizer_updates': 2_343_840, 'real_blocks': 73_784_718,
    }
    assert recipe['work_caps'] == {
        'fits': 6, 'train_presentations': 600_000_000, 'dev_forward_pairs': 49_152,
        'test_forward_pairs': 1_572_864, 'anchor_blocks': 10_540_672,
        'predictor_rows': 10_540_672, 'suffix_blocks': 63_244_032, 'kat_blocks': 14,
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
    from cipher_lab_plugins.direct_block.direct_boundary import cli as boundary
    from cipher_lab_plugins.direct_block.simeck_r3_filtered_arm import cli as filtered

    identity = cli.source_identity()
    assert len(identity) > len(old_identity)
    assert old_identity.items() <= identity.items()
    assert filtered.release_source_sha256(filtered.source_identity()) == (
        'f9e974371a78fca3d37fae27a1a9133da6fa50d273115decc6d8647beaa7d017')
    assert boundary.source_identity().items() <= identity.items()
    assert recipe['suffix_round_range'] == [1, 8]
    assert recipe['wall_seconds'] == recipe['cpu_seconds'] == 259200
    assert recipe['source_pin_env'] == 'SPECK_R1_PAIR_SOURCE_SHA256'
    predictor = cast(dict[str, object], recipe['predictor'])
    assert predictor['slots'] == ['speck-r1-k01', 'speck-r1-k02']
    assert predictor['device'] == 'cpu' and predictor['weights_only'] is True
    assert predictor['archive_env'] == 'SPECK_R1_PREDICTOR_MODEL_ARCHIVE'
    assert cast(dict[str, object], predictor['architecture'])['parameters'] == 1_106_464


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


@pytest.mark.parametrize('fault', ['selector', 'workspace', 'visible', 'free'])
def test_device_admission_fails_before_private_reads(monkeypatch: pytest.MonkeyPatch,
                                                     fault: str) -> None:
    from plugin_isolation import forbidden

    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '' if fault == 'selector' else config.GPU_UUID)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG',
                       '' if fault == 'workspace' else config.CUBLAS_WORKSPACE_CONFIG)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2 if fault == 'visible' else 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda device: SimpleNamespace(
        uuid=config.GPU_UUID, name='Artificial CUDA', total_memory=2 * config.GPU_FREE_BYTES))
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda device: (config.GPU_FREE_BYTES - 1,
                                                                 2 * config.GPU_FREE_BYTES))
    monkeypatch.setattr(runtime, 'configure', forbidden)
    monkeypatch.setattr(training, 'run', forbidden)
    with pytest.raises(ValueError, match='unexpected|insufficient'):
        training.production(Mock(), Mock(), {})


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
    identity = f'{config.METHOD}/k02-d7-predicted-correct/e20'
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


def test_run_rejects_non14_gate_contract_before_entry() -> None:
    from plugin_isolation import forbidden

    with pytest.raises(ValueError, match='invalid public gate count'):
        training.run(Mock(), Mock(), {}, kat_blocks=13, gate=forbidden,
                     make_panels=forbidden, make_predictor=forbidden, make_engine=forbidden)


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
    assert isinstance(endpoints, list) and [endpoint['d'] for endpoint in endpoints] == [7]
    pairs = endpoints[0]['paired']
    assert {contrast: (entry['wins'], entry['losses'], entry['difference'])
            for contrast, entry in pairs.items()} == {
        'predicted-vs-true': (2, 3, -1 / 8),
        'predicted-correct-vs-predicted': (2, 1, 1 / 8),
        'predicted-correct-vs-true': (2, 2, 0.),
    }
    joint = endpoints[0]['joint_correctness']
    expected = [[0] * 8 for _ in range(2)]
    for row, label in enumerate(labels[:, 0]):
        cell = sum(hits[arm][row] << (2 - index)
                   for index, arm in enumerate(config.ANCHOR_ARMS))
        expected[int(label)][cell] += 1
    assert joint == expected
    pairs['predicted-correct-vs-predicted']['losses'] += 1
    assert not score.valid_test(outcome, len(labels))


@pytest.mark.parametrize('bad', ['missing', 'negative', 'bool', 'float', 'shape', 'total',
                                 'class-marginal', 'pair-marginal'])
def test_joint_correctness_schema_is_strict(bad: str) -> None:
    from copy import deepcopy

    # Every correctness cell occurs once per label.
    bits = np.tile(np.arange(8, dtype=np.uint8), 2)
    labels = np.repeat(np.array([[0], [1]], dtype=np.uint8), 8, axis=0)
    signed = 2. * labels.astype(np.float32) - 1.
    logits = {arm: np.where(((bits >> (2 - index)) & 1)[:, None], signed, -signed)
              for index, arm in enumerate(config.ANCHOR_ARMS)}
    outcome = score.test(labels, {7: logits})
    assert score.valid_test(outcome, 16)
    endpoints = cast(list[dict[str, object]], deepcopy(outcome['endpoints']))
    endpoint = endpoints[0]
    joint = cast(list[list[int]], endpoint['joint_correctness'])
    assert joint == [[1] * 8, [1] * 8]
    if bad == 'missing':
        del endpoint['joint_correctness']
    elif bad in ('negative', 'bool', 'float'):
        joint[0][0] = cast(int, {'negative': -1, 'bool': True, 'float': 1.}[bad])
    elif bad == 'shape':
        joint[0].pop()
    elif bad == 'total':
        joint[0][0] += 1
    elif bad == 'class-marginal':
        joint[0][0] -= 1
        joint[0][7] += 1
    else:
        # Preserve each class total and every per-arm marginal; change pair counts.
        joint[0][0] -= 1
        joint[0][7] -= 1
        joint[0][1] += 1
        joint[0][6] += 1
    outcome['endpoints'] = endpoints
    assert not score.valid_test(outcome, 16)
