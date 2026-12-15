"""Frozen recipe and strict restore use the new identity and actual batch count."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.simeck_r3_filtered_arm import cli, config, runtime, score
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import cli as old_cli
from cipher_lab_plugins.direct_block.simeck_r3_predicted_pair import config as old_config

_ROOT = Path(config.__file__).resolve().parents[4]
_JSON = _ROOT / 'configs' / 'direct-block-simeck-r3-filtered-arm.json'
_OLD_JSON = _ROOT / 'configs' / 'direct-block-simeck-r3-predicted-pair.json'


def test_frozen_config_and_old_batch_binding() -> None:
    recipe = config.recipe()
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
    rows = 499_521
    expected_steps = config.steps_per_fit(rows)
    assert expected_steps == 39_040 < config.steps_per_fit(500_000)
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
        runtime._validated_state(model, raw, expected_steps=config.steps_per_fit(500_000),
                                 identity=identity, max_bytes=limit)
    with pytest.raises(ValueError, match='checkpoint identity'):
        runtime._validated_state(model, raw, identity=identity + '-old',
                                 max_bytes=limit, expected_steps=expected_steps)


def test_old_source_pin_cannot_admit_new_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture[str]) -> None:
    old_pin = old_cli.release_source_sha256(old_cli.source_identity())
    monkeypatch.setenv(config.SOURCE_PIN_ENV, old_pin)
    assert cli.main(['run', '--config', str(_JSON), '--root', str(tmp_path), '--run-id',
                     config.RUN_ID, '--deadline-utc', '2026-12-14T00:00:00Z']) == 4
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
    assert isinstance(endpoints, list) and [endpoint['d'] for endpoint in endpoints] == [12, 16]
    pairs = endpoints[0]['paired']
    assert {contrast: (entry['wins'], entry['losses'], entry['difference'])
            for contrast, entry in pairs.items()} == {
        'predicted-vs-true': (2, 3, -1 / 8),
        'predicted-correct-vs-predicted': (2, 1, 1 / 8),
        'predicted-correct-vs-true': (2, 2, 0.),
    }
    pairs['predicted-correct-vs-predicted']['losses'] += 1
    assert not score.valid_test(outcome, len(labels))
