"""Task 1 behavior over static configuration and an artificial training stage."""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.innovation1.config import (
    Optimizer,
    Task,
    canonical,
    load_config,
)
from cipher_lab_plugins.innovation1.four_single import training
from cipher_lab_plugins.innovation1.four_single.runtime import Runtime
from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
from cipher_lab_plugins.innovation1.resources import Resources
from cipher_lab_plugins.innovation1.single_train.config import ARCHITECTURE
from cipher_lab_plugins.innovation1.single_train.data import PairBatch
from numpy.typing import NDArray
from plugin_isolation import forbidden

from cipher_lab.ciphers import speck64
from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter

# Imported inside tests that require the recipe so the training seam can also run on RED.

CONFIG = Path(__file__).resolve().parents[4] / 'configs/innovation1-speck64-r6-r7-tuning.json'
HISTORICAL_NAMESPACE = 'innovation1-speck64-single-pair-v1-20261201-r7-diffalign'
RUN_ID = 'innovation1-speck64-r6-r7-tuning-20261202-01'
ROOT = PureWindowsPath(r'G:\lxy\shared-m-cipher-nd-runs\20261202-speck64-r6-r7-tuning-01')
GPU = 'GPU-171dfbbe-c1a7-d93b-549d-8824cb8a18c7'
BRANCHES = (
    (0.0001, 0.00001, 'adam-lr1e4', 0.0125, 0.1),
    (0.0003, 0.00003, 'adam-lr3e4', 0.004166666666666667, 0.03333333333333333),
    (0.001, 0.0001, 'adam-lr1e3', 0.00125, 0.01),
)


def test_load_config_returns_official_tuning_from_the_checked_in_json() -> None:
    from cipher_lab_plugins.innovation1.four_single.speck_tuning_config import TUNING

    assert load_config(CONFIG) is TUNING


@pytest.mark.parametrize(('section', 'field', 'value'), [
    ('training', 'epochs', 15),
    ('training', 'gradient_accumulation', True),
    (None, 'unexpected_field', None),
], ids=['one-field-change', 'boolean-alias', 'extra-field'])
def test_load_config_rejects_noncanonical_tuning_json(
        tmp_path: Path, section: str | None, field: str, value: int | None) -> None:
    raw = json.loads(CONFIG.read_text(encoding='utf-8'))
    (raw if section is None else raw[section])[field] = value
    variant = tmp_path / CONFIG.name
    variant.write_text(json.dumps(raw), encoding='utf-8')

    with pytest.raises(ValueError, match='CONFIG_EXACT'):
        load_config(variant)


def test_canonical_file_registers_twelve_identities_with_actual_optimizer_streams() -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    raw = json.loads(CONFIG.read_text(encoding='utf-8'))
    assert canonical(raw) == canonical(cfg.TUNING.to_dict())
    assert [fit.key for fit in cfg.LR_CANDIDATES] == ['adam-lr1e4', 'adam-lr3e4', 'adam-lr1e3']
    assert [entry['peak'] for entry in raw['optimizer_candidates']] == [0.0001, 0.0003, 0.001]
    assert len(raw['lr_candidates']) + sum(len(b['fits']) for b in raw['optimizer_candidates']) == 12
    for i, (peak, floor, adam, mild, strong) in enumerate(BRANCHES):
        screens = cfg.optimizer_candidates(peak)
        assert tuple(f.key for f in screens) == ('amsgrad', 'adamw-mild', 'adamw-strong')
        expected = ((adam, 'Adam', False, 0.0), ('amsgrad', 'Adam', True, 0.0),
                    ('adamw-mild', 'AdamW', False, mild), ('adamw-strong', 'AdamW', False, strong))
        json_screens = [raw['lr_candidates'][i], *raw['optimizer_candidates'][i]['fits']]
        for fit, entry, (key, name, amsgrad, wd) in zip(
                (cfg.LR_CANDIDATES[i], *screens), json_screens, expected, strict=True):
            screen = cfg.fit_recipe(cfg.TUNING, fit)
            winner = cfg.final_fit(fit)
            final = cfg.fit_recipe(cfg.TUNING, winner)
            assert winner == replace(fit, key='final', epochs=16)
            assert entry == fit.to_dict()
            assert (entry['key'], entry['epochs'], entry['horizon_epochs'], entry['checkpoint_slot']) == (
                key, 6, 16, f'M-{key}-best')
            assert winner.checkpoint_slot == raw['final']['checkpoint_slot'] == 'M-final-best'
            for view, epochs in ((screen, 6), (final, 16)):
                assert view.namespace == view.streams.namespace == HISTORICAL_NAMESPACE
                assert view.streams.tasks == view.tasks
                assert [(task.cipher, task.rounds, task.difference) for task in view.tasks] == [
                    ('SPECK', 7, 0x0000008080000000)]
                assert view.training.epochs == view.streams.training.epochs == epochs
                optimizer = view.streams.optimizer
                assert (optimizer.name, optimizer.amsgrad, optimizer.weight_decay,
                        optimizer.lr_max, optimizer.lr_min) == (name, amsgrad, wd, peak, floor)
                assert (optimizer.betas, optimizer.eps, optimizer.clip_norm) == ((0.9, 0.999), 1e-8, 1.0)
                payload = entry['optimizer']
                for field in ('name', 'amsgrad', 'weight_decay', 'lr_max', 'lr_min'):
                    assert payload[field] == getattr(optimizer, field) == view.to_dict()['optimizer'][field]
                assert payload['amsgrad'] is amsgrad
                assert payload['foreach'] is None and payload['fused'] is None
                assert view.to_dict()['optimizer']['foreach'] is None
                assert view.to_dict()['optimizer']['fused'] is None
    assert ARCHITECTURE.optimizer == Optimizer()
    assert SPECK_R7_DIFFALIGN.streams.optimizer == Optimizer()


@pytest.mark.parametrize('final', [False, True], ids=['screen', 'final'])
def test_private_fit_metadata_scopes_test_to_the_outer_owner(final: bool) -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    screen = cfg.LR_CANDIDATES[0]
    fit = cfg.final_fit(screen) if final else screen
    report = cfg.fit_recipe(cfg.TUNING, fit).to_dict()
    data = report['data']['SPECK']
    assert 'test_domain' not in data and 'test_namespace' not in data
    assert 'test' not in report['selection'] and 'test' not in report
    assert data['namespace'] == data['shuffle_namespace'] == HISTORICAL_NAMESPACE
    assert report['view_scope'] == 'train-dev-only'
    assert report['test_owner'] == 'outer-tuning-run'

    outer = cfg.TUNING.to_dict()
    assert outer['test'] == dict(fit='final', namespace='innovation1-speck64-r6-r7-tuning-v1-20261202',
                                domain='test', source='fresh')
    assert outer['selection']['test'] == 'only-final-after-persisted-strict-live-reload'


@pytest.mark.parametrize(('final', 'boundary'), [
    (False, 'view'), (False, 'lr'), (False, 'serialize'), (False, 'promote'),
    (True, 'view'), (True, 'lr'), (True, 'serialize'),
])
def test_fit_consumers_reject_signed_zero_canonical_alias(final: bool, boundary: str) -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    screen = cfg.LR_CANDIDATES[0]
    fit = cfg.final_fit(screen) if final else screen
    invalid = replace(fit, optimizer=replace(fit.optimizer, weight_decay=-0.0))
    with pytest.raises(ValueError, match='FIT_IDENTITY'):
        if boundary == 'view':
            cfg.fit_recipe(cfg.TUNING, invalid)
        elif boundary == 'lr':
            cfg.learning_rate(invalid, 0)
        elif boundary == 'serialize':
            invalid.to_dict()
        else:
            cfg.final_fit(invalid)


@pytest.mark.parametrize('boundary', ['streams', 'to_dict'])
@pytest.mark.parametrize('tamper', ['unknown-key', 'signed-zero', 'mismatched-epochs'])
def test_replaced_private_view_rejects_invalid_fit_at_consumption(boundary: str, tamper: str) -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    screen = cfg.LR_CANDIDATES[0]
    view = cfg.fit_recipe(cfg.TUNING, screen)
    if tamper == 'unknown-key':
        fit = replace(screen, key='adam-control')
    elif tamper == 'signed-zero':
        fit = replace(screen, optimizer=replace(screen.optimizer, weight_decay=-0.0))
    else:
        fit = cfg.final_fit(screen)
    replaced = replace(view, fit=fit)
    with pytest.raises(ValueError, match='FIT_IDENTITY|FIT_EPOCHS'):
        if boundary == 'streams':
            _ = replaced.streams
        else:
            replaced.to_dict()


def test_literal_cosine_bounds_and_every_screen_update_is_a_final_prefix() -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    for peak, _, _, _, _ in BRANCHES:
        matches = [f for f in cfg.LR_CANDIDATES if f.optimizer.lr_max == peak]
        for screen in (*matches, *cfg.optimizer_candidates(peak)):
            final = cfg.final_fit(screen)
            assert cfg.learning_rate(final, 0) == cfg.learning_rate(screen, 0) == peak
            assert cfg.learning_rate(final, 28799) == 0.1 * peak
            assert cfg.learning_rate(screen, 10799) / peak == pytest.approx(0.722, abs=0.001)
            assert all(cfg.learning_rate(screen, u) == cfg.learning_rate(final, u) for u in range(10800))


@pytest.mark.parametrize('peak', [True, float('nan'), float('inf'), 0.0002, '0.0003'])
def test_optimizer_branch_rejects_an_unlisted_peak(peak: Any) -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    with pytest.raises(ValueError):
        cfg.optimizer_candidates(peak)


@pytest.mark.parametrize(('field', 'value'), [
    ('key', 'adam-control'), ('epochs', 7), ('epochs', True), ('epochs', 6.0),
    ('horizon_epochs', 6), ('horizon_epochs', float('nan')), ('horizon_epochs', 16.0),
    ('lr_max', 0.0003), ('lr_min', 0.00002), ('weight_decay', float('nan')),
    ('amsgrad', 0), ('weight_decay', False), ('clip_norm', True),
])
def test_unregistered_fit_cannot_enter_views_schedule_or_final(field: str, value: Any) -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    valid = cfg.LR_CANDIDATES[0]
    fit = (replace(valid, **{field: value}) if hasattr(valid, field) else
           replace(valid, optimizer=replace(valid.optimizer, **{field: value})))
    for boundary in (lambda: cfg.fit_recipe(cfg.TUNING, fit), lambda: cfg.learning_rate(fit, 0),
                     lambda: cfg.final_fit(fit)):
        with pytest.raises(ValueError):
            boundary()
    with pytest.raises(ValueError):
        cfg.final_fit(cfg.final_fit(valid))


@pytest.mark.parametrize(('cycle', 'batches'), [
    (-1, 1800), (10800, 1800), (True, 1800), (1.0, 1800), (float('nan'), 1800),
    (0, True), (0, 0), (0, 1801), (0, 9.0), (54, 9),
])
def test_schedule_rejects_cycle_outside_local_execution(cycle: Any, batches: Any) -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    with pytest.raises(ValueError):
        cfg.learning_rate(cfg.LR_CANDIDATES[0], cycle, batches_per_epoch=batches)
    with pytest.raises(ValueError):
        cfg.learning_rate(cfg.final_fit(cfg.LR_CANDIDATES[0]), 28800)


def test_launch_is_exact_and_direct_fixture_only_scales_geometry() -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    recipe = cfg.TUNING
    assert cfg.official(replace(recipe), RUN_ID) is recipe
    cfg.validate_launch(ROOT, GPU)
    assert recipe.method == 'innovation1-speck64-r6-r7-tuning-v1'
    assert recipe.namespace == 'innovation1-speck64-r6-r7-tuning-v1-20261202'
    assert recipe.resources.wall_seconds == 28800 and recipe.skinny_source is None
    for path, gpu in ((ROOT, 'GPU-other'), (ROOT.parent, GPU), (ROOT / 'extra', GPU),
                      (PureWindowsPath(recipe.pool_source.root), GPU),
                      (PureWindowsPath(recipe.weight_source.root), GPU)):
        with pytest.raises(ValueError):
            cfg.validate_launch(path, gpu)
    with pytest.raises(ValueError):
        cfg.official(recipe, RUN_ID + '-other')
    small = replace(recipe, training=replace(recipe.training, batches_per_epoch=9, batch_groups=4,
                    dev_groups=4, test_groups=8, eval_batch_groups=4))
    assert cfg.fit_recipe(small, cfg.LR_CANDIDATES[0]).training.batches_per_epoch == 9
    assert cfg.estimate(small)['optimizer_updates'] == 468
    assert cfg.estimate(small)['batch_payloads'] == 52
    assert cfg.estimate(small)['expected_payloads'] == 60
    for fixture in (small, replace(recipe, training=replace(recipe.training, epochs=6)),
                    replace(recipe, training=replace(recipe.training, gradient_accumulation=True)),
                    replace(recipe, resources=replace(recipe.resources, wall_seconds=28801)),
                    replace(recipe, weight_source=replace(recipe.weight_source, best_epoch=7))):
        with pytest.raises(ValueError):
            cfg.official(fixture, RUN_ID)
        with pytest.raises(ValueError):
            cfg.validate_launch(ROOT, GPU, recipe=fixture)
        if fixture is not small:
            with pytest.raises(ValueError):
                cfg.estimate(fixture)
            with pytest.raises(ValueError):
                cfg.fit_recipe(fixture, cfg.LR_CANDIDATES[0])


def test_source_pins_and_cost_follow_fixed_pool_reuse_and_epoch_flush() -> None:
    from cipher_lab_plugins.innovation1.four_single import speck_tuning_config as cfg

    value = cfg.TUNING.to_dict()
    source = value['weight_source']
    assert source['source_commit'] == 'fcbedff95eec608d25c470a9569fdf24e9dc1536'
    assert (source['run_id'], source['checkpoint_ref'], source['checkpoint_slot'],
            source['checkpoint_schema'], source['checkpoint_family']) == (
                'innovation1-speck64-r5-r7-20epoch-20261201-01', 'model/M-r6-best.pt',
                'M-r6-best', 2, 'speck64-curriculum-M')
    assert source['record'] == dict(bytes=146598,
        sha256='41a0419892287c5257f998d48308a83446b8164cd39e099ace6a516a5863e2bc')
    assert source['checkpoint'] == dict(bytes=4421741,
        sha256='8b04ae0dcc9af2ec51c69a9051c98a47aeb2d625d7e3c8c2c9187a06651159bd')
    assert (source['best_epoch'], source['best_local_updates'], source['best_global_updates'],
            source['best_dev_bce'], source['stage_end_local_updates'], source['stage_end_global_updates']) == (
                6, 10800, 46800, 0.23678025895517982, 36000, 72000)
    data = value['data']['SPECK']
    assert data['namespace'] == data['shuffle_namespace'] == HISTORICAL_NAMESPACE
    assert value['test']['namespace'] == 'innovation1-speck64-r6-r7-tuning-v1-20261202'
    assert data['source']['record'] == dict(bytes=38948,
        sha256='9c6e6c12395546998417061bb26e663092bff2db05e64c51611da22539fecf08')
    assert data['source']['train'] == dict(bytes=153017420,
        sha256='5f905b55d583cc316d26ec6f111f08888a86e5595fa50ec1d7fd64bd5064e4ee')
    assert data['source']['dev'] == dict(bytes=17017418,
        sha256='3b7c5550b61737ea8440d4d2a4b41871811b2a71a4b7d0e53e6a263c429e8533')
    assert data['source']['train_digest'] == 'ebd2bc6a2336feac860c3df6a21b54b356afdb69a6fa8e76e2a188ee84b664f7'
    assert data['source']['dev_digest'] == '08054f1761aa116ce93229a286b6f0b6622ceaa2fb145f59842244e5ec8c24d8'
    tables = value['routing']['read_tables']['SPECK']
    assert tables['word']['sha256'] == 'e0e530e07ac1b55336efb31d72baca1078fa35af0626ef8a15b1bce157fb2daf'
    assert tables['nibble']['sha256'] == '8e83f4f7e30d817d7f161c67bf85a8320477bd537097d8f241db3add56d38122'
    assert value['routing']['weights'] == {'word': 0.5, 'nibble': 0.5}
    assert value['deadlines'] == dict(screen_seconds=3300, final_seconds=9600,
        screen_min_remaining_seconds=13200, final_min_remaining_seconds=9900)
    totals = cfg.estimate(cfg.TUNING)
    expected = dict(fits=7, epochs=52, optimizer_updates=93600, forward_rows=520262144,
        train_rows=468000000, dev_rows=52000000, test_rows=262144, real_blocks=524288,
        fresh_pool_real_blocks=0, null_words=0, retries=0, batch_payloads=416, expected_payloads=424)
    assert {key: totals[key] for key in expected} == expected


@pytest.mark.parametrize('schedule', ['legacy-default', 'legacy-short', 'callback'])
def test_stage_records_the_exact_runtime_lr_and_restarts_local_cycles(
        schedule: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.four_single.models import SinglePairM

    monkeypatch.setattr(speck64, 'encrypt_many', forbidden)
    monkeypatch.setattr(SinglePairM, 'forward', forbidden)
    base = SPECK_R7_DIFFALIGN
    recipe = replace(base, training=replace(base.training, epochs=2, batches_per_epoch=2, batch_groups=4))
    task = recipe.tasks[0]
    now = datetime(2026, 12, 2, tzinfo=UTC)
    resources = Resources(Meter(Policy(2, 1, 1, '2026-12-03T00:00:00+00:00', 0, 0, 1, 1, 8, 0),
                                Clocks(lambda: 0., lambda: 0., lambda: now), lambda: 0))
    x = np.zeros((4, 1, 2, 8), dtype=np.uint8)
    y = np.array([[0], [1], [0], [1]], dtype=np.uint8)
    dev = PairBatch(x, y, 'dev', 0, recipe.namespace)

    class ArtificialPools:
        def train(self, actual: Task, cycle: int) -> PairBatch:
            assert actual == task
            return PairBatch(x, y, 'train', cycle, recipe.namespace)

    calls: list[int] = []
    rates = [0.0002, 0.00018, 0.00016, 0.00014]

    def lr_at(cycle: int) -> float:
        calls.append(cycle)
        return rates[cycle]

    def score(actual: Task, panel: PairBatch, *args: object) -> tuple[dict[str, float], NDArray[np.float64]]:
        assert actual == task and panel is dev
        return {'bce': 0.5}, np.zeros(4, dtype=np.float64)

    monkeypatch.setattr(training, 'score', score)
    for _ in range(2):
        seen: list[float] = []
        flushed: list[dict[str, Any]] = []
        pending: list[dict[str, Any]] = []
        summary = dict(pending=pending, updates={'SPECK': dict(attempted=0, completed=0)}, curves=[])

        class ArtificialRuntime:
            def prepare(self, batch: PairBatch) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
                return batch.ciphertext, batch.labels

            def update(self, slot: str, actual: Task, cipher: NDArray[np.uint8],
                       labels: NDArray[np.uint8], lr: float, res: Resources) -> float:
                assert slot == 'M-best' and actual == task and res is resources
                assert np.array_equal(cipher, x) and np.array_equal(labels, y)
                seen.append(lr)
                return 0.25

        def flush() -> None:
            flushed.extend(pending)
            pending.clear()

        hooks = training.StageHooks(lambda: None, lambda: None, flush, lambda loc: loc,
                                    lambda row: None, dict, lambda *args: None)
        runtime = cast(Runtime, ArtificialRuntime())
        args = (recipe, ArtificialPools(), runtime, resources, summary, {'SPECK': dev}, hooks)
        if schedule == 'callback':
            complete = training.train_stage(*args, lr_at=lr_at)
            expected = rates
        elif schedule == 'legacy-short':
            complete = training.train_stage(*args, cosine_epochs=1)
            expected = [0.001, 0.0001, 0.0001, 0.0001]
        else:
            complete = training.train_stage(*args)
            expected = [0.001, 0.000775, 0.000325, 0.0001]
        assert complete == 2
        assert [row['cycle'] for row in flushed] == [0, 1, 2, 3]
        assert [row['lr'] for row in flushed] == seen
        assert seen == pytest.approx(expected, rel=1e-15, abs=0)
        assert all(row['completed'] for row in flushed)
    assert calls == ([0, 1, 2, 3] * 2 if schedule == 'callback' else [])
