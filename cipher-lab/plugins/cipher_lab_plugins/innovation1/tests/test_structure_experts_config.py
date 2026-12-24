"""Fixed three-task admission and accounting, without scientific execution."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any, cast

import pytest

ROOT = r'G:\lxy\shared-m-cipher-nd-runs\20261203-three-structure-experts-01'
GPU = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
_RUN, _POPEN = subprocess.run, subprocess.Popen


def test_official_roundtrip_costs_and_narrow_fit_interface() -> None:
    from cipher_lab_plugins.innovation1.config import Recipe
    from cipher_lab_plugins.innovation1.structure_experts.config import (
        EXPERIMENT,
        EXPERTS,
        METHOD,
        SLOTS,
        estimate,
        fit_recipe,
        official,
        parse_config,
    )

    recipe = EXPERIMENT
    assert not isinstance(recipe, Recipe)
    assert official(recipe, recipe.run_id) is recipe
    assert parse_config(json.dumps(recipe.to_dict())) is recipe
    assert METHOD == 'innovation1-three-structure-experts-v1'
    assert EXPERTS == ('W', 'R', 'S')
    assert SLOTS == ('W-best', 'R-best', 'S-best', 'router-final')
    assert [(t.cipher, t.rounds, t.difference, t.key_bytes * 8) for t in recipe.tasks] == [
        ('SPECK', 7, 0x0000008080000000, 128), ('SIMON', 13, 0x40, 128),
        ('PRESENT', 7, 0xD00000, 80)]
    n = estimate(recipe)
    assert {k: n[k] for k in ('fits', 'expert_fits', 'router_fits', 'initializations',
        'optimizer_constructors', 'retries', 'optimizer_updates', 'expert_updates_each',
        'expert_optimizer_updates', 'router_optimizer_updates', 'train_rows', 'dev_rows',
        'calibration_forward_rows', 'test_forward_rows', 'expert_forward_rows',
        'router_forward_rows', 'forward_rows', 'real_blocks', 'null_words', 'dev_tail_rows',
        'source_train_rows_each', 'fixed_train_rows_each', 'calibration_rows_each')} == dict(
        fits=4, expert_fits=3, router_fits=1, initializations=4, optimizer_constructors=4,
        retries=0, optimizer_updates=144200, expert_updates_each=48000,
        expert_optimizer_updates=144000, router_optimizer_updates=200, train_rows=720000000,
        dev_rows=90000000, calibration_forward_rows=9000000, test_forward_rows=2359296,
        expert_forward_rows=821359296, router_forward_rows=603, forward_rows=821359899,
        real_blocks=1572864, null_words=0, dev_tail_rows=64, source_train_rows_each=9000000,
        fixed_train_rows_each=8000000, calibration_rows_each=1000000)
    assert n['artifact_peak_bound_bytes'] < recipe.resources.artifact_bytes
    for expert in EXPERTS:
        view = fit_recipe(recipe, expert)
        assert view.tasks == view.streams.tasks == recipe.tasks
        assert view.training == view.streams.training == recipe.training
        assert view.optimizer == recipe.optimizer and view.resources == recipe.resources
        assert view.training.epochs == 10 and view.training.batches_per_epoch == 1600
        assert view.to_dict()['view_scope'] == 'expert-fit-and-dev-only'
        assert view.to_dict()['expert'] == expert
        assert 'test' not in view.to_dict()
    with pytest.raises(ValueError):
        fit_recipe(recipe, 'M')


@pytest.mark.parametrize(('path', 'value'), [
    (('training', 'epochs'), 11), (('training', 'epochs'), True),
    (('training', 'batch_groups'), 4996), (('training', 'batches_per_epoch'), 1599),
    (('optimizer', 'lr_max'), .001000000000001), (('optimizer', 'amsgrad'), True),
    (('seeds', 'shuffle'), 0), (('router', 'steps'), 199),
    (('resources', 'wall_seconds'), 28801), (('calibration_groups',), 999996),
    (('test', 'prior_test_reuse'), True), (('models',), []),
    (('unknown',), 0), (('namespace',), 'historical'),
    (('training', 'epochs'), 10.0), (('input', 'key_bits'), {'SPECK': 80}),
])
def test_parser_rejects_nearby_unknown_and_wrong_types(path: tuple[str, ...], value: Any) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT, parse_config

    raw = deepcopy(EXPERIMENT.to_dict())
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        parse_config(json.dumps(raw))


@pytest.mark.parametrize('content', ['{"method":1,"method":1}',
    '{"nested":{"x":1,"x":1}}', '{"x":NaN}', '{"x":Infinity}', '[]', '{}',
    'null', '"bad"', '{', ' ' * 16385], ids=[
    'duplicate', 'nested-duplicate', 'nan', 'infinity', 'array', 'empty', 'null', 'string',
    'malformed', 'oversize'])
def test_parser_rejects_duplicates_nonfinite_and_bounded_input(content: str) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import parse_config

    with pytest.raises(ValueError):
        parse_config(content)


def test_source_pins_match_the_approved_three_input_identities() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT

    expected = [
        ('SPECK', 38948, '9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08',
         153017420, '5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee',
         'ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7',
         17017418, '3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533',
         '08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8'),
        ('SIMON', 77847, '7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf',
         153014423, 'e536ccaec7b8cd6a58967e29b000d1df0a18a9919e6685b2d476278e24452459',
         '92cf07f8039bbbb4176a5f5f0a965d7494e03dd1a67602b7652aaca44cbf7907',
         17014421, '038c08cd6fd0a224f898df9c528ecab770b8a266cb854598e649dd024164bea3',
         '1277f08300ff6c2c9e25d7135d80f9cf6989927101e24e9bbdee95c5e33a6578'),
        ('PRESENT', 77847, '7a4a441ede8144b462cf15e5975240efd84eba1757a78f040c7eec3a3a665ddf',
         153014425, '01f4afe40b0a255c89b5c90fd736fd71d60d6f791e38d45dc321510129c5c550',
         '3a45229252972bfe61b82b1f3c9ae3e782cb0fa5ec1d1ce785cef0524a138b9f',
         17014423, '41169b41eaec52327c5a8158a678468213f4e776d5931e9fbde984c853d06ff4',
         'ca1d897c24addf953147c69dca992d579268bafe477d72aac1063546affe9abf'),
    ]
    for pin, identity in zip(EXPERIMENT.sources, expected, strict=True):
        assert (pin.cipher, pin.record.bytes, pin.record.sha256, pin.train.bytes,
                pin.train.sha256, pin.train_digest, pin.dev.bytes, pin.dev.sha256,
                pin.dev_digest) == identity


def test_official_cannot_hide_numeric_type_aliases_or_changed_pins() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT, official

    for changed in (
        replace(EXPERIMENT, training=replace(EXPERIMENT.training, epochs=cast(Any, 10.0))),
        replace(EXPERIMENT, seeds=replace(EXPERIMENT.seeds, bootstrap=cast(Any, 26111744.0))),
        replace(EXPERIMENT, sources=(replace(EXPERIMENT.sources[0], train_digest='0' * 64),
                                     *EXPERIMENT.sources[1:])),
    ):
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            official(changed, changed.run_id)


def test_global_update_lr_never_restarts_at_task_boundaries() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT, learning_rate

    assert learning_rate(EXPERIMENT, 0, 0) == pytest.approx(.001)
    assert learning_rate(EXPERIMENT, 15999, 2) == pytest.approx(.0001)
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (8000, 1), (15999, 2)]
    for cycle, task_index in positions:
        u = cycle * 3 + task_index
        expected = .001 * (.1 + .45 * (1 + math.cos(math.pi * u / 47999)))
        assert learning_rate(EXPERIMENT, cycle, task_index) == pytest.approx(expected, rel=1e-14)
    assert learning_rate(EXPERIMENT, 0, 0) > learning_rate(EXPERIMENT, 0, 1) > learning_rate(
        EXPERIMENT, 0, 2) > learning_rate(EXPERIMENT, 1, 0)
    for cycle, task_index in [(-1, 0), (16000, 0), (0, -1), (0, 3), (True, 0), (0, True)]:
        with pytest.raises(ValueError):
            learning_rate(EXPERIMENT, cycle, task_index)


def test_row_seam_cannot_change_fits_epochs_or_optimizer_steps() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import (
        EXPERIMENT,
        RowGeometry,
        estimate,
        fixture_recipe,
        official,
    )

    recipe = fixture_recipe(RowGeometry(batch_groups=8, dev_groups=1600,
        calibration_groups=1600, test_groups=512, eval_batch_groups=512), EXPERIMENT.sources)
    n = estimate(recipe)
    assert n['optimizer_updates'] == 144200 and n['router_forward_rows'] == 603
    assert n['fixed_train_rows_each'] == 12800 and n['source_train_rows_each'] == 14400
    assert n['dev_tail_rows'] == 64
    assert recipe.training.epochs == 10 and recipe.router.steps == 200
    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        official(recipe, recipe.run_id)
    for changed in (replace(recipe, training=replace(recipe.training, epochs=1)),
                    replace(recipe, training=replace(recipe.training, batches_per_epoch=4)),
                    replace(recipe, router=replace(recipe.router, steps=1)),
                    replace(recipe, seeds=replace(recipe.seeds, bootstrap=0))):
        with pytest.raises(ValueError):
            estimate(changed)
    with pytest.raises(ValueError):
        fixture_recipe(RowGeometry(batch_groups=4, dev_groups=4, calibration_groups=4,
            test_groups=4, eval_batch_groups=4), EXPERIMENT.sources)


@pytest.mark.parametrize('test_groups', [8, 516])
def test_fixture_rejects_test_sizes_that_do_not_fill_whole_eval_batches(test_groups: int) -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import (
        EXPERIMENT,
        RowGeometry,
        fixture_recipe,
    )

    with pytest.raises(ValueError, match='RECIPE_SHAPE'):
        fixture_recipe(RowGeometry(batch_groups=8, dev_groups=1600,
            calibration_groups=1600, test_groups=test_groups, eval_batch_groups=512),
            EXPERIMENT.sources)


def test_fixture_requires_at_least_one_strictly_smaller_row_count() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import (
        EXPERIMENT,
        FixtureRecipe,
        RowGeometry,
        fixture_recipe,
        parse_config,
        validate_geometry,
    )

    full = RowGeometry(batch_groups=5000, dev_groups=1_000_000,
        calibration_groups=1_000_000, test_groups=262144, eval_batch_groups=512)
    with pytest.raises(ValueError, match='RECIPE_SHAPE'):
        fixture_recipe(full, EXPERIMENT.sources)
    with pytest.raises(ValueError, match='RECIPE_SHAPE'):
        validate_geometry(FixtureRecipe())
    # One reduced row count suffices, but its JSON must not become official.
    smaller = fixture_recipe(replace(full, test_groups=261632), EXPERIMENT.sources)
    validate_geometry(smaller)
    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        parse_config(json.dumps(smaller.to_dict()))


def test_fixture_rejects_mutable_task_list_before_reader_binding() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import (
        EXPERIMENT,
        RowGeometry,
        fixture_recipe,
        validate_geometry,
    )

    recipe = fixture_recipe(RowGeometry(batch_groups=8, dev_groups=1600,
        calibration_groups=1600, test_groups=512, eval_batch_groups=512), EXPERIMENT.sources)
    mutable = replace(recipe, tasks=cast(Any, list(recipe.tasks)))
    # JSON alone cannot distinguish this mutable list from the frozen task tuple.
    assert mutable.to_dict() == recipe.to_dict()
    with pytest.raises(ValueError, match='RECIPE_SHAPE'):
        validate_geometry(mutable)


def test_launch_rejects_other_outputs_overlaps_aliases_and_gpu() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT, validate_launch

    validate_launch(PureWindowsPath(ROOT), GPU)
    roots = [PureWindowsPath(s.root) for s in EXPERIMENT.sources]
    for root in [*roots, *(s / 'child' for s in roots), *(s.parent for s in roots),
                 PureWindowsPath(ROOT) / 'child', PureWindowsPath(ROOT) / '..' / 'other',
                 PureWindowsPath('G:relative'), PureWindowsPath('\\\\?\\' + ROOT), Path(ROOT)]:
        with pytest.raises(ValueError):
            validate_launch(root, GPU)
    for gpu in ('cuda:0', '', 'GPU-00000000-0000-0000-0000-000000000000'):
        with pytest.raises(ValueError):
            validate_launch(PureWindowsPath(ROOT), gpu)


def test_exact_duplicate_fields_cannot_hide_in_an_otherwise_official_recipe() -> None:
    from cipher_lab_plugins.innovation1.structure_experts.config import EXPERIMENT, parse_config

    exact = json.dumps(EXPERIMENT.to_dict(), separators=(',', ':'))
    for key, value in [('method', json.dumps(EXPERIMENT.method)), ('epochs', '10')]:
        fragment = f'"{key}":{value}'
        assert fragment in exact
        duplicate = exact.replace(fragment, fragment + ',' + fragment, 1)
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            parse_config(duplicate)


def test_config_import_estimate_parse_and_launch_are_inert(monkeypatch: pytest.MonkeyPatch) -> None:
    # A fresh interpreter prevents cached scientific modules from masking eager imports.
    code = r'''
import builtins, json, os, pathlib, sys
original = builtins.__import__
def forbidden(*args, **kwargs):
    raise AssertionError('static config IO/probe/RNG')
def guarded(name, *args, **kwargs):
    assert not name.startswith(('numpy', 'torch', 'secrets', 'random', 'cipher_lab.ciphers',
                               'cipher_lab.models', 'cipher_lab.representations'))
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
os.urandom = forbidden

def audit(event, args):
    if event == 'open':
        mode, flags = args[1:3]
        if (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
            forbidden()
    if event in ('os.mkdir', 'os.remove', 'os.rename', 'os.system', 'subprocess.Popen',
                 'ctypes.dlopen', 'socket.__new__'):
        forbidden()
sys.addaudithook(audit)
pathlib.Path.open = forbidden
pathlib.Path.stat = forbidden
from cipher_lab_plugins.innovation1.structure_experts.config import (
    EXPERIMENT, ROOT, GPU_UUID, estimate, parse_config, validate_launch)
recipe = parse_config(json.dumps(EXPERIMENT.to_dict()))
assert estimate(recipe)['forward_rows'] == 821359899
validate_launch(pathlib.PureWindowsPath(ROOT), GPU_UUID)
assert not any(n.startswith(('numpy', 'torch', 'random', 'secrets', 'cipher_lab.ciphers'))
               for n in sys.modules)
'''
    with monkeypatch.context() as process:
        # Restore just this guarded stdlib-only child, not arbitrary process access.
        process.setattr(subprocess, 'Popen', _POPEN)
        process.setattr(subprocess, 'run', _RUN)
        child = subprocess.run([sys.executable, '-S', '-c', code], capture_output=True, text=True,
                               timeout=30, check=False)
    assert child.returncode == 0, child.stdout + child.stderr
