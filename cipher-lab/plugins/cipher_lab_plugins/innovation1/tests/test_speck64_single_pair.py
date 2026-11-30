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


@pytest.mark.parametrize(('rounds', 'fault', 'diffalign'), [
    (6, '', False), (6, 'dev-save', False), (6, 'reload-table', False),
    (8, '', False), (9, '', False), pytest.param(8, '', True, id='r8-diffalign'),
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
    config = (CONFIG.with_stem(f'{CONFIG.stem}-r8-diffalign') if diffalign else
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
    numeral = {6: '六', 8: '八', 9: '九'}[rounds]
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
