"""Guarded single-pair CLI and lifecycle, with artificial data and runtime."""
from __future__ import annotations

import io
import json
import random
from dataclasses import replace
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from typing import Any, cast

import numpy as np
import pytest
from plugin_isolation import forbidden

CONFIG = Path('configs/innovation1-speck64-single-pair.json')
SLOT = 'M-best'
WORD_SHA = 'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf'
NIBBLE_SHA = '8e83f4f7e30d817d7f161c67bf85a8320477bd537097d8f241db3add56d38122'
LOOKUP = {'SPECK': {
    'word': {'buffer': 'speck_word', 'sha256': WORD_SHA},
    'nibble': {'buffer': 'shared.stems.nibble.indices', 'sha256': NIBBLE_SHA},
}}


def test_speck_check_and_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK, validate_launch

    from cipher_lab.artifacts import RunStore

    main = cli.main
    args = ['check', '--config', str(CONFIG)]
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['scope'] == 'STATIC_ONLY_NO_DEVICE_ADMISSION'
    n, recipe = out['estimate'], out['recipe']
    assert [n[k] for k in ('fits', 'retries', 'optimizer_updates', 'train_rows',
                           'forward_rows', 'real_blocks', 'dev_tail_rows')] == [
                               1, 0, 1800, 9_000_000, 10_262_144, 2_524_288, 160]
    assert recipe['tasks'] == [{'cipher': 'SPECK', 'rounds': 6, 'difference': 0x8000000000}]
    assert recipe['resources']['wall_seconds'] == 3600
    assert recipe['routing']['read_tables'] == LOOKUP
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    args = ['run', '--config', str(CONFIG), '--root', str(tmp_path),
            '--id', SPECK.run_id, '--gpu-uuid', recipe['gpu_uuid']]
    assert main(args) == 2  # POSIX/other root
    assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    validate_launch(PureWindowsPath(recipe['output_root']), recipe['gpu_uuid'])
    monkeypatch.setattr(cli, 'validate_speck_launch',
                        lambda root, gpu, *, recipe: validate_launch(
                            PureWindowsPath(root), gpu, recipe=recipe))
    monkeypatch.setattr(application, 'make_resources', forbidden)
    for index, value in ((6, 'incorrect-id'), (8, 'GPU-00000000-0000-0000-0000-000000000000')):
        wrong = args.copy()
        wrong[4] = recipe['output_root']
        wrong[index] = value
        assert main(wrong) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    assert not list(tmp_path.iterdir())
    recipe['routing']['weights']['word'] = .6
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps(recipe), encoding='ascii')
    assert main(['check', '--config', str(bad)]) == 2


@pytest.mark.parametrize('rounds', [8, 9])
def test_speck_frontier_recipe(rounds: int, tmp_path: Path,
                               monkeypatch: pytest.MonkeyPatch,
                               capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import cli
    from cipher_lab_plugins.innovation1.four_single.speck_config import validate_launch

    from cipher_lab.artifacts import RunStore

    stem = CONFIG.stem
    config = CONFIG.with_stem(f'{stem}-r{rounds}')
    run_id = f'{stem}-r{rounds}-20261130-01'
    assert cli.main(['check', '--config', str(config)]) == 0
    out = json.loads(capsys.readouterr().out)
    recipe = out['recipe']
    assert recipe['run_id'] == run_id
    assert recipe['tasks'] == [{'cipher': 'SPECK', 'rounds': rounds, 'difference': 0x8000000000}]
    baseline = json.loads(CONFIG.read_text())
    for key in ('training', 'resources', 'model', 'optimizer', 'seeds', 'selection', 'routing'):
        assert recipe[key] == baseline[key]
    assert recipe['namespace'] != baseline['namespace']
    assert [out['estimate'][key] for key in (
        'fits', 'optimizer_updates', 'real_blocks', 'forward_rows',
    )] == [1, 1_800, 2_524_288, 10_262_144]

    other = 17 - rounds
    other_config = json.loads(CONFIG.with_stem(f'{stem}-r{other}').read_text())
    assert recipe['namespace'] != other_config['namespace']
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(cli, 'validate_speck_launch',
                        lambda root, gpu, *, recipe: validate_launch(
                            PureWindowsPath(root), gpu, recipe=recipe))
    for root, ident in ((recipe['output_root'], other_config['run_id']),
                        (other_config['output_root'], run_id)):
        args = ['run', '--config', str(config), '--root', root,
                '--id', ident, '--gpu-uuid', recipe['gpu_uuid']]
        assert cli.main(args) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    bad = tmp_path / 'unapproved.json'
    task = recipe['tasks'][0]
    for modified in (dict(task, rounds=7), dict(task, difference=0x8080000000)):
        bad.write_text(json.dumps(dict(recipe, tasks=[modified])))
        assert cli.main(['check', '--config', str(bad)]) == 2
        capsys.readouterr()


def test_speck_r8_10m_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                             capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import cli
    from cipher_lab_plugins.innovation1.four_single.speck_config import validate_launch

    from cipher_lab.artifacts import RunStore

    config = CONFIG.with_stem(f'{CONFIG.stem}-r8-10m')
    assert cli.main(['check', '--config', str(config)]) == 0
    checked = json.loads(capsys.readouterr().out)
    reference = json.loads(CONFIG.with_stem(f'{CONFIG.stem}-r8').read_text())
    recipe, counts = checked['recipe'], checked['estimate']
    for key in ('tasks', 'model', 'optimizer', 'seeds', 'selection', 'routing', 'gpu_uuid'):
        assert recipe[key] == reference[key]
    for key in ('namespace', 'run_id', 'output_root'):
        assert recipe[key] != reference[key]
    assert recipe['training'] == dict(reference['training'], batches_per_epoch=1800,
                                      dev_groups=1_000_000)
    assert recipe['resources'] == dict(reference['resources'], wall_seconds=8400)
    assert [counts[k] for k in ('fits', 'retries', 'fixed_train_rows_each', 'fixed_dev_rows_each',
                                'test_rows_each', 'optimizer_updates', 'train_rows',
                                'forward_rows', 'real_blocks')] == [
        1, 0, 9_000_000, 1_000_000, 262_144, 18_000, 90_000_000, 100_262_144, 20_524_288,
    ]
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(cli, 'validate_speck_launch',
                        lambda root, gpu, *, recipe: validate_launch(
                            PureWindowsPath(root), gpu, recipe=recipe))
    for root, ident in ((recipe['output_root'], reference['run_id']),
                        (reference['output_root'], recipe['run_id'])):
        assert cli.main(['run', '--config', str(config), '--root', root,
                         '--id', ident, '--gpu-uuid', recipe['gpu_uuid']]) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    bad = tmp_path / 'inconsistent-size.json'
    recipe['training']['dev_groups'] = 100_000
    bad.write_text(json.dumps(recipe), encoding='ascii')
    assert cli.main(['check', '--config', str(bad)]) == 2


def test_speck_r8_diffalign_exact_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single.config import estimate
    from cipher_lab_plugins.innovation1.four_single.speck_config import (
        SPECK_R8_10M,
        SPECK_R8_DIFFALIGN,
        SPECK_RECIPES,
        official,
        validate_launch,
    )

    from cipher_lab.artifacts import RunStore

    config = CONFIG.with_stem(f'{CONFIG.stem}-r8-diffalign')
    difference = 0x0000008080000000
    namespace = 'innovation1-speck64-single-pair-v1-20261130-r8-diffalign'
    run_id = 'innovation1-speck64-single-pair-r8-diffalign-20261130-01'
    root = r'G:\lxy\shared-m-cipher-nd-runs\20261130-speck64-single-pair-r8-diffalign-01'
    aligned, old = SPECK_R8_DIFFALIGN, SPECK_R8_10M
    assert aligned == replace(old, tasks=(replace(old.tasks[0], difference=difference),),
                               namespace=namespace, run_id=run_id, output_root=root)
    assert difference >> 32 == 0x80 and difference & 0xFFFFFFFF == 0x80000000
    expected = old.to_dict()
    expected['tasks'][0]['difference'] = difference
    expected.update(namespace=namespace, run_id=run_id, output_root=root)
    expected['data']['SPECK']['namespace'] = namespace
    assert aligned.to_dict() == expected == json.loads(config.read_text(encoding='ascii'))
    assert load_config(config) is aligned and official(aligned, run_id) is aligned
    assert cli.main(['check', '--config', str(config)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked['scope'] == 'STATIC_ONLY_NO_DEVICE_ADMISSION'
    assert checked['recipe'] == expected
    assert checked['estimate'] == estimate(old) == estimate(aligned)
    assert [checked['estimate'][k] for k in (
        'fits', 'retries', 'fixed_train_rows_each', 'fixed_dev_rows_each', 'test_rows_each',
        'optimizer_updates', 'train_rows', 'forward_rows', 'real_blocks',
    )] == [1, 0, 9_000_000, 1_000_000, 262_144, 18_000, 90_000_000, 100_262_144, 20_524_288]
    assert aligned.to_dict()['routing']['read_tables'] == LOOKUP
    gpu = expected['gpu_uuid']
    validate_launch(PureWindowsPath(root), gpu, recipe=aligned)
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(application, 'make_resources', forbidden)
    monkeypatch.setattr(cli, 'validate_speck_launch',
                        lambda root, gpu, *, recipe: validate_launch(
                            PureWindowsPath(root), gpu, recipe=recipe))
    for prior in SPECK_RECIPES:
        if prior is aligned:
            continue
        assert all(getattr(aligned, key) != getattr(prior, key)
                   for key in ('namespace', 'run_id', 'output_root'))
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            official(aligned, prior.run_id)
        with pytest.raises(ValueError, match='SPECK_OUTPUT_ROOT'):
            validate_launch(PureWindowsPath(prior.output_root), gpu, recipe=aligned)
        for launch_root, ident in ((root, prior.run_id), (prior.output_root, run_id)):
            assert cli.main(['run', '--config', str(config), '--root', launch_root,
                             '--id', ident, '--gpu-uuid', gpu]) == 2
            assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    bad = tmp_path / 'unapproved-diffalign.json'
    for modified in (
        replace(old, tasks=aligned.tasks),  # Changing only the old diff is not a new identity.
        replace(aligned, tasks=old.tasks),
        replace(aligned, tasks=(replace(aligned.tasks[0], difference=0x8000000000000080),)),
        replace(aligned, namespace=old.namespace),
        replace(aligned, run_id=old.run_id),
        replace(aligned, output_root=old.output_root),
        replace(aligned, training=replace(aligned.training, dev_groups=100_000)),
    ):
        assert modified.run_id is not None
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            official(modified, modified.run_id)
        bad.write_text(json.dumps(modified.to_dict()), encoding='ascii')
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            load_config(bad)
        assert cli.main(['check', '--config', str(bad)]) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'


def _r7_diffalign_recipe() -> Any:
    from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R8_DIFFALIGN

    return replace(
        SPECK_R8_DIFFALIGN, tasks=(replace(SPECK_R8_DIFFALIGN.tasks[0], rounds=7),),
        namespace='innovation1-speck64-single-pair-v1-20261201-r7-diffalign',
        run_id='innovation1-speck64-single-pair-r7-diffalign-20261201-01',
        output_root=r'G:\lxy\shared-m-cipher-nd-runs\20261201-speck64-single-pair-r7-diffalign-01',
    )


def test_speck_r7_diffalign_exact_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single.config import estimate, make_policy
    from cipher_lab_plugins.innovation1.four_single.speck_config import (
        SPECK_R7_DIFFALIGN,
        SPECK_R8_DIFFALIGN,
        SPECK_RECIPES,
        official,
        validate_launch,
    )

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Clocks

    config = CONFIG.with_stem(f'{CONFIG.stem}-r7-diffalign')
    aligned, old = SPECK_R7_DIFFALIGN, SPECK_R8_DIFFALIGN
    assert aligned == _r7_diffalign_recipe()
    assert aligned in SPECK_RECIPES and len(SPECK_RECIPES) == 7
    assert len(aligned.tasks) == aligned.training.pairs_per_group == 1
    task = aligned.tasks[0]
    assert (task.cipher, task.rounds, task.difference, task.key_bytes) == (
        'SPECK', 7, 0x0000008080000000, 16)
    assert task.difference >> 32 == 0x80 and task.difference & 0xFFFFFFFF == 0x80000000
    expected = old.to_dict()
    expected['tasks'][0]['rounds'] = 7
    expected.update(namespace=aligned.namespace, run_id=aligned.run_id,
                    output_root=aligned.output_root)
    expected['data']['SPECK']['namespace'] = aligned.namespace
    assert aligned.to_dict() == expected == json.loads(config.read_text(encoding='ascii'))
    assert load_config(config) is aligned and official(aligned, aligned.run_id) is aligned
    assert aligned.fixed_pool and not aligned.reuse_pool and aligned.skinny_source is None
    assert aligned.training == old.training and aligned.resources == old.resources
    assert (aligned.training.epochs, aligned.training.batches_per_epoch,
            aligned.training.batch_groups, aligned.training.eval_batch_groups) == (
                10, 1800, 5000, 512)
    assert expected['model']['parameters'] == 1_087_509
    assert expected['routing'] == dict(mode='fixed', weights={'word': .5, 'nibble': .5},
                                       read_tables=LOOKUP)
    counts = estimate(aligned)
    assert counts == estimate(old)
    assert [counts[key] for key in (
        'fits', 'retries', 'fixed_train_rows_each', 'fixed_dev_rows_each', 'test_rows_each',
        'optimizer_updates', 'train_rows', 'forward_rows', 'real_blocks', 'null_words',
        'dev_tail_rows',
    )] == [1, 0, 9_000_000, 1_000_000, 262_144, 18_000, 90_000_000,
           100_262_144, 20_524_288, 0, 64]
    assert make_policy(aligned, Clocks()).wall_seconds == 8400
    gpu = expected['gpu_uuid']
    validate_launch(PureWindowsPath(aligned.output_root), gpu, recipe=aligned)
    with pytest.raises(ValueError, match='SPECK_GPU_UUID'):
        validate_launch(PureWindowsPath(aligned.output_root),
                        'GPU-00000000-0000-0000-0000-000000000000', recipe=aligned)
    monkeypatch.setattr(RunStore, 'claim', forbidden)
    monkeypatch.setattr(application, 'make_resources', forbidden)
    monkeypatch.setattr(cli, 'validate_speck_launch',
                        lambda root, gpu, *, recipe: validate_launch(
                            PureWindowsPath(root), gpu, recipe=recipe))
    for prior in SPECK_RECIPES:
        if prior is aligned:
            continue
        assert all(getattr(aligned, key) != getattr(prior, key)
                   for key in ('namespace', 'run_id', 'output_root'))
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            official(aligned, prior.run_id)
        with pytest.raises(ValueError, match='SPECK_OUTPUT_ROOT'):
            validate_launch(PureWindowsPath(prior.output_root), gpu, recipe=aligned)
        for root, ident in ((aligned.output_root, prior.run_id),
                            (prior.output_root, aligned.run_id)):
            assert cli.main(['run', '--config', str(config), '--root', root,
                             '--id', ident, '--gpu-uuid', gpu]) == 2
            assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    bad = tmp_path / 'unapproved-r7-diffalign.json'
    for modified in (
        replace(old, tasks=aligned.tasks),  # Seven rounds cannot reuse the old identity.
        replace(aligned, tasks=old.tasks),
        replace(aligned, tasks=(replace(task, rounds=6),)),
        replace(aligned, tasks=(replace(task, difference=0x0000008000000000),)),
        replace(aligned, tasks=(replace(task, difference=0x8000000000000080),)),
        replace(aligned, tasks=(task, task)),
        replace(aligned, namespace=old.namespace),
        replace(aligned, run_id=old.run_id),
        replace(aligned, output_root=old.output_root),
        *(replace(aligned, training=replace(aligned.training, **{key: value}))
          for key, value in (('dev_groups', 100_000), ('batches_per_epoch', 2000),
                             ('epochs', 11), ('pairs_per_group', 4), ('retries', 1))),
    ):
        assert modified.run_id is not None
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            official(modified, modified.run_id)
        bad.write_text(json.dumps(modified.to_dict()), encoding='ascii')
        with pytest.raises(ValueError, match='CONFIG_EXACT'):
            load_config(bad)
        assert cli.main(['check', '--config', str(bad)]) == 2
        assert capsys.readouterr().err == 'innovation1: invalid settings\n'
    assert sorted(p.name for p in tmp_path.iterdir()) == [bad.name]


def test_speck_r7_diffalign_static_check(monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    import builtins

    from cipher_lab_plugins.innovation1 import cli
    from cipher_lab_plugins.innovation1.four_single.config import estimate

    original_import = builtins.__import__

    def static_import(name: str, *args: Any, **kwargs: Any) -> Any:
        assert not name.startswith(('torch', 'numpy', 'cipher_lab.ciphers'))
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', static_import)
    config = CONFIG.with_stem(f'{CONFIG.stem}-r7-diffalign')
    assert cli.main(['check', '--config', str(config)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert set(checked) == {'scope', 'recipe', 'estimate'}
    assert checked == dict(scope='STATIC_ONLY_NO_DEVICE_ADMISSION',
                           recipe=_r7_diffalign_recipe().to_dict(),
                           estimate=estimate(_r7_diffalign_recipe()))


def _saved_speck_report(recipe: Any) -> dict[str, Any]:
    return dict(run_id=recipe.run_id, run_ref=f'data/{recipe.run_id}/run.json',
                run_sha256='b' * 64, status='SUCCEEDED', recipe=recipe.to_dict(),
                summary=dict(reason='ARTIFICIAL_SAVED_ONLY', best=dict(epoch=2),
                             test={'SPECK': {'scores': dict(groups=4, bce=.625, accuracy=.75)}}),
                counts={'completed_optimizer_updates': 0},
                source={'artificial/test.py': 'a' * 64}, artifacts={})


@pytest.mark.parametrize('status', ['SUCCEEDED', 'FAILED', 'STOPPED'])
def test_speck_r7_diffalign_saved_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str], status: str) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.four_single import report, training
    from cipher_lab_plugins.innovation1.four_single.config import make_policy
    from cipher_lab_plugins.innovation1.resources import Resources

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Clocks, Meter

    # Build the expected saved recipe without the new constant so RED exposes KeyError(7).
    recipe = _r7_diffalign_recipe()
    saved = _saved_speck_report(recipe)
    saved['status'] = status
    if status != 'SUCCEEDED':
        saved['summary'].pop('test')
    monkeypatch.setattr(application, 'execute', forbidden)
    monkeypatch.setattr(training, 'assemble', forbidden)
    monkeypatch.setattr(training, 'Runtime', forbidden)
    store = RunStore.claim(tmp_path, recipe.run_id, output_bytes=2**20, needs_models=True,
                           model_slots=(SLOT,), source_supplier=lambda: saved['source'])
    store.finalize({key: saved[key] for key in ('status', 'recipe', 'summary', 'counts')})
    record = tmp_path / saved['run_ref']
    frozen = record.read_bytes()
    saved.update(json.loads(frozen), run_sha256=sha256(frozen).hexdigest())
    original_open = Path.open

    def saved_text_only(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path.suffix not in ('.pt', '.npz', '.npy')
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', saved_text_only)
    files = report.render(saved)
    assert set(files) == {'report.md', 'index.html', 'source.json'}
    for name in ('report.md', 'index.html'):
        text = files[name].decode()
        assert 'SPECK64/128 七轮单对' in text
        assert '固定 900 万对 TRAIN 和 100 万对 DEV' in text
        assert '固定 90 万对 TRAIN 和 10 万对 DEV' not in text
        assert '新 M、新 Adam 更新 10 轮' in text
        assert '按最低 DEV BCE 选模（并列取早）' in text
        assert '磁盘严格重载 → 生成并评分独立 TEST' in text
        assert '字分支与小块分支各占 0.5' in text
        assert 'ARTIFICIAL_SAVED_ONLY' in text
        assert status in text
        assert ('|SPECK|4|0.625000|75.0000|' in text) == (status == 'SUCCEEDED')
        assert ('|SPECK|未保存|未保存|未保存|' in text) == (status != 'SUCCEEDED')
    assert json.loads(files['source.json']) == dict(
        schema=1, run_id=recipe.run_id, run_ref=saved['run_ref'], run_sha256=saved['run_sha256'])
    clock = Clocks()
    res = Resources(Meter(make_policy(recipe, clock), clock, lambda: 0))
    assert cli._finish(store, tmp_path, recipe.run_id, resources=res) == {
        'SUCCEEDED': 0, 'FAILED': 4, 'STOPPED': 3}[status]
    finish = json.loads(capsys.readouterr().out)
    assert finish['scientific_status'] == status and finish['report_status'] == 'SAVED'
    assert finish['artifact_integrity'] == 'VERIFIED'
    assert record.read_bytes() == frozen
    result = tmp_path / 'result' / recipe.run_id
    assert {path.name: path.read_bytes() for path in result.iterdir()} == files
    assert not list((tmp_path / 'models').rglob('*.pt'))
    assert all(value == 0 for key, value in res.snapshot().items()
               if key.startswith(('attempted_', 'completed_')))


@pytest.mark.parametrize(('suffix', 'hashes'), [
    ('', ('8a2f34b2d0126eb4bf91374919016fa774b979fab9ca42f11e86254f8f45d8c1',
          '888f4f068c46d34a161f91004af1eb67023493d331e5ab3ecddac15d7d5c748f',
          '2fe4ecf8d7b02b4ca7291013ae8759ecf7d942c7f2b515c8e359b280c8a76992')),
    ('-r8', ('5bda39a2d5e74daafb7bcd35b3b5bfd3e03b03c52c797fc98ec43a806f77320f',
             'ee96859459203aa7044f5e0d5a419b276a2b71b4b4abf5323ecb1f44743e946d',
             '97deaf64db8e091d1f85246cc2580de12cf8a6566adbafd4d8430cf805cc7d67')),
    ('-r9', ('85483ab7736abf73dd1552e9c2d07036043a52c77546142c1951ac7036449c48',
             '081da30e6f8557a938815e0b4546379e4a6e634c6bb85215263bfed81234c452',
             '2fc3219f7c55bf1ff0d472063f6a487e9abd67f2d8a44a2ac6465f9e9f117fab')),
    ('-r8-10m', ('5bda39a2d5e74daafb7bcd35b3b5bfd3e03b03c52c797fc98ec43a806f77320f',
                 'ee96859459203aa7044f5e0d5a419b276a2b71b4b4abf5323ecb1f44743e946d',
                 'bd6dbde6068de23c316fdfd4e9bf58c14e19c25df86371580533971fd31336d1')),
    ('-r8-diffalign', ('5bda39a2d5e74daafb7bcd35b3b5bfd3e03b03c52c797fc98ec43a806f77320f',
                       'ee96859459203aa7044f5e0d5a419b276a2b71b4b4abf5323ecb1f44743e946d',
                       '018d0bb8a19437467fb71b4f69dfb38a42ef8d310877b91d466f36557aaae652')),
])
def test_speck_old_saved_report_byte_parity(suffix: str, hashes: tuple[str, ...]) -> None:
    from cipher_lab_plugins.innovation1.config import load_config
    from cipher_lab_plugins.innovation1.four_single.report import render

    recipe = load_config(CONFIG.with_stem(f'{CONFIG.stem}{suffix}'))
    saved = _saved_speck_report(recipe)
    files = render(saved)
    assert tuple(sha256(files[name]).hexdigest() for name in
                 ('report.md', 'index.html', 'source.json')) == hashes
    assert '固定 90 万对 TRAIN 和 10 万对 DEV' in files['report.md'].decode()
    # The legacy renderer did not require a run_id inside the saved recipe.
    saved['recipe'].pop('run_id')
    assert render(saved) == files


@pytest.mark.parametrize(('rounds', 'fault', 'diffalign'), [
    (6, '', False), (6, 'dev-save', False), (6, 'reload-table', False),
    (8, '', False), (9, '', False), pytest.param(8, '', True, id='r8-diffalign'),
    pytest.param(7, '', True, id='r7-diffalign'),
])
def test_speck_fresh_fit_owner_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str], fault: str,
                                       rounds: int, diffalign: bool) -> None:
    from cipher_lab_plugins.innovation1 import application, cli
    from cipher_lab_plugins.innovation1.config import Task, load_config
    from cipher_lab_plugins.innovation1.four_single import training
    from cipher_lab_plugins.innovation1.four_single.config import make_policy
    from cipher_lab_plugins.innovation1.four_single.data import Pools
    from cipher_lab_plugins.innovation1.four_single.speck_config import SpeckRecipe
    from cipher_lab_plugins.innovation1.resources import Resources
    from cipher_lab_plugins.innovation1.single_train import data

    from cipher_lab.artifacts import RunStore
    from cipher_lab.execution import Clocks, Meter

    # Nine balanced training chunks and one held-out chunk. Eval has 8+4 DEV rows.
    config = (CONFIG.with_stem(f'{CONFIG.stem}-r{rounds}-diffalign') if diffalign else
              CONFIG if rounds == 6 else CONFIG.with_stem(f'{CONFIG.stem}-r{rounds}'))
    official = load_config(config)
    assert isinstance(official, SpeckRecipe)
    difference = 0x0000008080000000 if diffalign else 0x0000008000000000
    assert official.tasks[0].difference == difference
    recipe = replace(official, training=replace(official.training, epochs=3, batches_per_epoch=9,
                     batch_groups=12, dev_groups=12, test_groups=16, eval_batch_groups=8))
    clock = Clocks()
    res = Resources(Meter(make_policy(recipe, clock), clock, lambda: 0))
    source = {'fake/test.py': 'a' * 64}
    store = RunStore.claim(tmp_path, recipe.run_id, output_bytes=2**30,
                           needs_models=True, model_slots=(SLOT,), source_supplier=lambda: source)
    run = tmp_path / 'data' / recipe.run_id / 'run.json'
    model = tmp_path / 'models' / recipe.run_id / f'{SLOT}.pt'
    draws: list[bytes] = []
    oracle_calls: list[tuple[int, ...]] = []
    generations: list[tuple[str, int, int]] = []
    domains: list[tuple[str, int, str]] = []
    seen: dict[int, list[int]] = {}
    dev_shape: list[int] = []
    checkpoint_epochs: list[int] = []
    rates: list[float] = []
    restored = False

    # No real random generators. Plaintext and class-shuffle streams are artificial.
    class FakeRandom:
        def __init__(self, seed: int) -> None:
            self.word = seed * 10000

        def getrandbits(self, width: int) -> int:
            assert width == 64
            self.word += 1
            return self.word

        def shuffle(self, values: list[int]) -> None:
            values.reverse()

    class FakeReplayRng:
        def __init__(self, seed: int) -> None:
            self.seed = seed

        def permutation(self, values: Any) -> Any:
            return np.roll(values, self.seed % len(values))

        def shuffle(self, values: Any) -> None:
            values[:] = values[::-1]

    def fake_seed(streams: Any, task: Task, split: str, index: int, purpose: str) -> int:
        assert streams.namespace == recipe.namespace and task == recipe.tasks[0]
        domains.append((split, index, purpose))
        if split == 'test':
            assert restored
        return len(domains)

    def fake_private(width: int) -> bytes:
        assert width == 16 and len(draws) == len(oracle_calls)
        assert not rates or restored
        raw = bytes.fromhex('1b1a1918131211100b0a0908') + (len(draws) + 1).to_bytes(4, 'big')
        draws.append(raw)
        return raw

    def fake_oracle(points: tuple[int, ...], key: tuple[int, ...],
                    encryption_rounds: int) -> tuple[int, ...]:
        assert len(points) == 2 and encryption_rounds == rounds
        assert key == (len(draws), 0x0b0a0908, 0x13121110, 0x1b1a1918)
        oracle_calls.append(points)
        return (len(draws), points[1])

    monkeypatch.setattr(data, 'derive_seed', fake_seed)
    monkeypatch.setattr(random, 'Random', FakeRandom)
    monkeypatch.setattr(np.random, 'default_rng', FakeReplayRng)
    generate = data.Provider._generate

    def tracked_generate(self: data.Provider, split: str, index: int, size: int) -> data.PairBatch:
        assert self.task == recipe.tasks[0] and self.task.difference == difference
        if split == 'test':
            assert restored
            persisted = json.loads(run.read_bytes())['summary']['persisted_reload']
            assert persisted['sha256'] == sha256(model.read_bytes()).hexdigest()
        start = len(oracle_calls)
        batch = generate(self, split, index, size)
        assert [a ^ b == difference for a, b in oracle_calls[start:]] == [
            bool(v) for v in batch.labels[:, 0]]
        generations.append((split, index, self.task.difference))
        return batch

    monkeypatch.setattr(data.Provider, '_generate', tracked_generate)

    class FakeRuntime:
        def metadata(self) -> dict[str, Any]:
            return {SLOT: {'geometry': {v['buffer']: v['sha256']
                                       for v in LOOKUP['SPECK'].values()}}}

        def prepare(self, batch: data.PairBatch) -> tuple[Any, Any]:
            if batch.split == 'train':
                seen.setdefault(batch.index // 9, []).extend(
                    int.from_bytes(row[0, 0], 'big') for row in batch.ciphertext)
            else:
                assert (batch.split == 'test') == restored
                if not restored:
                    dev_shape.append(batch.groups)
            return batch.labels.astype('float64'), batch.labels

        def update(self, slot: str, task: Task, x: Any, y: Any, lr: float,
                   resources: Resources) -> float:
            assert slot == SLOT and task == recipe.tasks[0] and len(draws) == 120
            if not rates:
                assert json.loads(run.read_bytes())['summary']['pool_status'] == 'READY'
            rates.append(lr)
            resources.reserve('forward_rows', len(x))
            resources.complete('forward_rows', len(x))
            return .7

        def predict(self, slot: str, task: Task, x: Any) -> Any:
            assert slot == SLOT and task == recipe.tasks[0]
            return (2 * x - 1) * (2 if restored or len(rates) >= 18 else 1)

        def routes(self) -> dict[str, dict[str, float]]:
            return {'SPECK': {'word': .5, 'nibble': .5}}

        def read_tables(self) -> dict[str, Any]:
            if restored and fault == 'reload-table':
                return {}
            return LOOKUP

        def checkpoint(self, slot: str, identity: dict[str, Any]) -> bytes:
            assert slot == SLOT and identity['source'] == source
            checkpoint_epochs.append(identity['epoch'])
            return json.dumps(identity, sort_keys=True).encode()

        def release(self) -> None:
            assert len(rates) == 27

        def restore(self, slot: str, raw: bytes, identity: dict[str, Any]) -> None:
            nonlocal restored
            assert slot == SLOT and raw == model.read_bytes() and json.loads(raw) == identity
            assert identity['epoch'] == 2
            restored = True

    atomic = RunStore._atomic

    def fake_atomic(self: RunStore, path: Path, raw: bytes) -> None:
        if fault == 'dev-save' and path.name == 'dev-SPECK.npz':
            raise OSError('synthetic write failure')
        atomic(self, path, raw)

    monkeypatch.setattr(RunStore, '_atomic', fake_atomic)
    monkeypatch.setattr(training, 'assemble', lambda rec, meter: (
        Pools(rec, {'SPECK': fake_oracle}, fake_private, meter), FakeRuntime()))
    monkeypatch.setattr(training, 'official', lambda rec, _: rec)
    monkeypatch.setattr(application, 'official_four_single', lambda rec, _: rec)
    monkeypatch.setattr(application, 'validate_speck_launch', lambda *_, **__: None)
    monkeypatch.setattr(application, 'prepare_device', lambda *_: None)
    application.execute(recipe, store, res, gpu_uuid=recipe.to_dict()['gpu_uuid'],
                        run_id=recipe.run_id)
    assert cli._finish(store, tmp_path, recipe.run_id, resources=res) == (4 if fault else 0)
    assert json.loads(capsys.readouterr().out)['report_status'] == 'SAVED'
    numeral = {6: '六', 7: '七', 8: '八', 9: '九'}[rounds]
    report = tmp_path / 'result' / recipe.run_id / 'report.md'
    assert f'SPECK64/128 {numeral}轮单对' in report.read_text(encoding='utf-8')
    saved = json.loads(run.read_bytes())
    summary = saved['summary']
    if fault:
        assert saved['status'] == 'FAILED'
        assert len(draws) == 120 and not summary.get('test') and 'persisted_reload' not in summary
        assert 'dataset/test-SPECK.npz' not in saved['artifacts']
        assert not any(split == 'test' for split, _, _ in domains)
        return
    assert saved['status'] == 'SUCCEEDED' and summary['reason'] == 'COMPLETE'
    assert generations == ([('train', i, difference) for i in range(10)]
                           + [('test', i, difference) for i in range(2)])
    assert checkpoint_epochs == [1, 2] and summary['best']['epoch'] == 2
    assert dev_shape == [8, 4] * 3
    assert rates[0] == .001 and rates[-1] == .0001
    assert all(len(rows) == len(set(rows)) == 108 for rows in seen.values())
    assert set(seen[0]) == set(seen[1]) == set(seen[2]) and seen[0] != seen[1]
    assert [c['read_tables'] for c in summary['curves']] == [LOOKUP] * 3
    reload = summary['persisted_reload']
    assert reload['read_tables'] == LOOKUP
    assert reload['sha256'] == sha256(model.read_bytes()).hexdigest()
    for counter, total in (('real_blocks', 272), ('forward_rows', 376), ('optimizer_updates', 27)):
        assert all(saved['counts'][f'{k}_{counter}'] == total for k in ('attempted', 'completed'))
    panel = summary['test']['SPECK']['panel']
    raw = (run.parent / panel['ref']).read_bytes()
    assert sha256(raw).hexdigest() == panel['sha256'] and len(raw) == panel['bytes']
    with np.load(io.BytesIO(raw), allow_pickle=False) as packed:
        meta = json.loads(packed['metadata'].tobytes())
        assert meta['split'] == 'test' and meta['best'] == reload
        assert np.array_equal(packed['logits'] >= 0, packed['labels'])
        labels = cast(np.ndarray[Any, Any], packed['labels'])
        assert [a ^ b == recipe.tasks[0].difference for a, b in oracle_calls[-16:]] == [
            bool(v) for v in labels[:, 0]]
    assert {(i, purpose) for s, i, purpose in domains if s == 'test'} == {
        (0, 'sample'), (0, 'shuffle'), (1, 'sample'), (1, 'shuffle')}


@pytest.mark.parametrize('diffalign', [False, True], ids=['original', 'diffalign'])
def test_speck_model_gathers_three_views_and_binds_tables(monkeypatch: pytest.MonkeyPatch,
                                                        diffalign: bool) -> None:
    import torch
    from cipher_lab_plugins.innovation1.checkpoint import encode
    from cipher_lab_plugins.innovation1.four_single.models import build, geometry, load_state
    from cipher_lab_plugins.innovation1.four_single.speck_config import (
        SPECK,
        SPECK_R8_10M,
        SPECK_R8_DIFFALIGN,
    )
    from cipher_lab_plugins.innovation1.four_single.speck_runtime import SpeckM
    from torch import Tensor, nn

    from cipher_lab.representations.neighborhoods import neighborhood_indices
    from cipher_lab.representations.speck import speck_word_table
    from cipher_lab.representations.tasks import public_features

    # Instantiate the real geometry without random initialization or optimizer.
    def zero_parameters(module: nn.Module) -> None:
        with torch.no_grad():
            for param in module.parameters():
                param.zero_()

    monkeypatch.setattr(nn.Conv1d, 'reset_parameters', zero_parameters)
    monkeypatch.setattr(nn.Linear, 'reset_parameters', zero_parameters)
    recipe = SPECK_R8_DIFFALIGN if diffalign else SPECK
    model = cast(SpeckM, build(recipe, SpeckM))
    assert model.read_tables() == LOOKUP
    if diffalign:
        baseline = cast(SpeckM, build(SPECK_R8_10M, SpeckM))
        assert geometry(model) == geometry(baseline)
        for name, value in model.named_buffers():
            assert torch.equal(value, baseline.get_buffer(name))
    identity: dict[str, object] = {'geometry': geometry(model)}
    state = model.state_dict()
    raw = encode(identity, state)
    loaded = cast(SpeckM, build(recipe, SpeckM))
    load_state(loaded, raw, identity)
    assert loaded.read_tables() == LOOKUP
    fixed = {name: value.clone() for name, value in loaded.named_buffers()}
    changed = state['speck_word'].clone()
    changed[0, 0] = 64
    with pytest.raises(ValueError, match='CHECKPOINT_INVALID'):
        load_state(loaded, encode(identity, {**state, 'speck_word': changed}), identity)

    gathered: dict[str, Tensor] = {}
    relations: dict[str, Tensor] = {}

    class Capture(nn.Module):
        def __init__(self, name: str, evidence: dict[str, Tensor], value: float) -> None:
            super().__init__()
            self.name, self.evidence, self.value = name, evidence, value

        def forward(self, x: Tensor) -> Tensor:
            assert not torch.is_grad_enabled() and self.name not in self.evidence
            self.evidence[self.name] = x
            return x.new_full((len(x), 96, 64), self.value)

    class First(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x[:, :1]

    class Zero(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return torch.zeros_like(x[:, :1])

    for name, strength in (('word', 2.), ('nibble', 6.)):
        stem = loaded.shared.stems[name]
        stem.network = nn.Sequential(Capture(name, gathered, strength), nn.Identity())
        stem.relation_projection = Capture(name, relations, 0.)
    monkeypatch.setattr(loaded.shared, 'suffix', nn.Identity())
    monkeypatch.setattr(loaded.shared.readout, 'base', First())
    monkeypatch.setattr(loaded.shared.readout, 'residual', Zero())
    bits = torch.zeros(4, 1, 2, 64)
    bits[0, 0, 0, [0, 9, 24, 35, 63]] = 1
    bits[0, 0, 1, [0, 17, 32, 52, 63]] = 1
    bits[1, 0, 0, 25] = 1
    bits[2, 0, 1, 49] = 1
    card = torch.tensor(public_features('SPECK'))
    with torch.no_grad():
        assert torch.equal(loaded(bits, card, rounds=recipe.tasks[0].rounds),
                           torch.full((4, 1), 4.))
    triplet = torch.cat((bits[:, 0], (bits[:, 0, :1] != bits[:, 0, 1:]).float()), dim=1)
    for branch, table in (('word', speck_word_table()),
                          ('nibble', neighborhood_indices('nibble').tolist())):
        expected = torch.zeros(4, 3, 9, 64)
        for center, row in enumerate(table):
            for slot, bit in enumerate(row):
                if bit != 64:
                    expected[:, :, slot, center] = triplet[:, :, bit]
        assert torch.equal(gathered[branch], expected.reshape(4, 27, 64))
        assert relations[branch].shape == (4, 9, 64)
        assert torch.count_nonzero(relations[branch]).item() == 0
    assert set(dict(loaded.named_buffers())) == set(fixed)
    assert all(torch.equal(value, loaded.get_buffer(name)) for name, value in fixed.items())
    assert loaded.read_tables() == LOOKUP
