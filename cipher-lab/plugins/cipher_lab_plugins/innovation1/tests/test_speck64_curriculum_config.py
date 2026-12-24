"""Exact curriculum admission: static only; scientific calls explicitly forbidden."""
from __future__ import annotations

import builtins
import json
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest
from plugin_isolation import forbidden

CONFIG = Path('configs/innovation1-speck64-r5-r7-20epoch.json')


@pytest.fixture(autouse=True)
def explicit_speck64_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    import random
    import secrets

    import numpy as np
    import torch

    from cipher_lab.ciphers import speck64

    monkeypatch.setattr(speck64, 'encrypt_many', forbidden)
    monkeypatch.setattr(secrets, 'token_bytes', forbidden)
    monkeypatch.setattr(random, 'Random', forbidden)
    monkeypatch.setattr(np.random, 'default_rng', forbidden)
    monkeypatch.setattr(torch, 'manual_seed', forbidden)
    for obj, names in (
        (random, ('random', 'getrandbits', 'shuffle', 'seed')),
        (np.random, ('seed', 'rand', 'randn', 'permutation', 'shuffle', 'RandomState')),
        (torch, ('rand', 'randn', 'randint', 'randperm', 'seed')),
    ):
        for name in names:
            monkeypatch.setattr(obj, name, forbidden)


def test_exact_curriculum_check_and_vector(capsys: pytest.CaptureFixture[str],
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single.config import estimate, make_policy, official
    from cipher_lab_plugins.innovation1.four_single.speck_config import SpeckRecipe
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import (
        CURRICULUM,
        SLOTS,
        SpeckCurriculumRecipe,
        stage_recipe,
    )

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Clocks

    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(application, 'prepare_device', forbidden)
    orig = builtins.__import__

    def static(name: str, *args: Any, **kwargs: Any) -> Any:
        assert not name.startswith(('torch', 'numpy', 'cipher_lab.ciphers', 'secrets'))
        return orig(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', static)
    recipe = load_config(CONFIG)
    assert type(recipe) is SpeckCurriculumRecipe and not isinstance(recipe, SpeckRecipe)
    assert recipe is CURRICULUM and official(recipe, recipe.run_id) is recipe
    assert recipe.to_dict() == json.loads(CONFIG.read_text())
    assert cli.main(['check', '--config', str(CONFIG)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked == dict(recipe=recipe.to_dict(), estimate=estimate(recipe),
                          scope='STATIC_ONLY_NO_DEVICE_ADMISSION')
    n = checked['estimate']
    assert [n[k] for k in ('fits', 'stage_fits', 'initializations', 'adam_constructors',
                           'retries', 'cycles', 'optimizer_updates', 'train_rows',
                           'forward_rows', 'real_blocks', 'null_words', 'dev_tail_rows',
                           'batch_payloads', 'expected_payloads', 'artifact_peak_bound_bytes')] == [
        1, 3, 1, 1, 0, 36000, 108000, 540000000, 600262144, 40524288, 0, 64,
        480, 488, 764379330]
    assert SLOTS == ('M-r5-best', 'M-r6-best', 'M-best')
    assert [(s.key, s.task.rounds, s.checkpoint_slot) for s in recipe.stages] == [
        ('r5', 5, SLOTS[0]), ('r6', 6, SLOTS[1]), ('r7', 7, SLOTS[2])]
    assert len(recipe.tasks) == 1 and recipe.tasks[0] == recipe.stages[2].task
    assert all(s.task.difference == 0x0000008080000000 for s in recipe.stages)
    for s in recipe.stages:
        view = stage_recipe(recipe, s)
        assert type(view) is SpeckRecipe and view.training.epochs == 20
        assert view.tasks == (s.task,) and view.namespace == s.namespace
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            official(view, recipe.run_id)
    started = datetime(2026, 12, 1, tzinfo=UTC)
    p = make_policy(recipe, Clocks(), started_at=started)
    assert p.wall_seconds == 43200 and p.cpu_seconds == 115200
    assert p.deadline_utc == '2026-12-01T12:00:00+00:00'
    assert p.optimizer_updates == 108000 and p.forward_rows == 600262144


def test_nearby_curriculum_rejected_and_launch_has_three_slots(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single.config import official
    from cipher_lab_plugins.innovation1.four_single.speck_curriculum_config import (
        CURRICULUM,
        validate_launch,
    )

    from cipher_lab.artifacts import RunStore

    r = CURRICULUM
    v = r.to_dict()
    validate_launch(PureWindowsPath(r.output_root), v['gpu_uuid'])
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(application, 'make_resources', forbidden)
    for root in (r.pool_source.root, r.output_root + r'\child', 'relative'):
        with pytest.raises(ValueError):
            validate_launch(PureWindowsPath(root), v['gpu_uuid'])
    with pytest.raises(ValueError):
        validate_launch(PureWindowsPath(r.output_root), 'GPU-00000000-0000-0000-0000-000000000000')
    for changed in (replace(r, stages=r.stages[::-1]),
                    replace(r, training=replace(r.training, epochs=21)),
                    replace(r, pool_source=replace(r.pool_source, train_digest='0' * 64))):
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            official(changed, r.run_id)
    bad = tmp_path / 'bad.json'
    mutations = []
    for section, key, other in (
        ('training', 'epochs', 19), ('training', 'batch_groups', 4996),
        ('resources', 'wall_seconds', 46800), ('seeds', 'init', 0),
        ('optimizer', 'lr_min', .0002), ('routing', 'weights', {'word': 1.}),
    ):
        value = deepcopy(v)
        value[section][key] = other
        mutations.append(value)
    for key, replacement in (('namespace', 'other'), ('run_id', 'other'),
                       ('stages', v['stages'][::-1]), ('output_root', r.pool_source.root)):
        mutations.append({**v, key: replacement})
    for key in ('namespace', 'shuffle_namespace', 'checkpoint_slot'):
        value = deepcopy(v)
        value['stages'][0][key] = value['stages'][1][key]
        mutations.append(value)
    value = deepcopy(v)
    value['data']['r7']['source']['record']['sha256'] = '0' * 64
    mutations.append(value)
    value = deepcopy(v)
    value['stages'][0]['task']['difference'] = 0x8000000000
    mutations.append(value)
    for value in mutations:
        bad.write_text(json.dumps(value))
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            load_config(bad)
        assert cli.main(['check', '--config', str(bad)]) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'
