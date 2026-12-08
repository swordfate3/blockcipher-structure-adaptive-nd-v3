"""Bounded checks for the ResNet screen recipe, replay admission and stdlib CLI.

The fixtures contain only documented public aggregates. No cipher, key,
checkpoint, historical weight or scientific fit is read.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from cipher_lab_plugins.direct_block.present_r3_r7_screen import cli as screen_cli
from cipher_lab_plugins.direct_block.present_r3_r7_screen import config as screen_config
from cipher_lab_plugins.direct_block.present_r3_r7_screen import data as screen_data
from cipher_lab_plugins.direct_block.present_r3_r7_screen import score as screen_score
from cipher_lab_plugins.direct_block.present_r3_r7_screen import training as screen_training
from cipher_lab_plugins.direct_block.present_r3_r7_screen_resnet import cli, config, replay
from cipher_lab_plugins.direct_block.present_r45_transfer import cli as r45
from cipher_lab_plugins.direct_block.skinny_r3_xor.cli import release_source_sha256

_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_r7_screen_resnet'
_ROOT = Path(__file__).resolve().parents[1]
_MLP_HISTORICAL_TEST_SHA256 = (
    'f5380fa659e5c6c79b0e56868ceeeae9f998a422599c5cecc07ef157ad10a6ac')


class _Panel:
    def __init__(self, rows: int) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return self.rows


class _Batch:
    def __init__(self, panels: dict[str, Any], audit: dict[str, object]) -> None:
        self.panels = panels
        self.audit = audit


class _BasePanels:
    def __init__(self, audit: dict[str, object], train_audit: dict[str, object],
                 panels: dict[str, Any], trace: list[tuple[object, ...]]) -> None:
        self.audit = audit
        self.train_audit = train_audit
        self.panels = panels
        self.trace = trace
        self.batch = _Batch(panels, train_audit)
        self.returned_panel = _Panel(1)

    def train(self, predict: Any) -> _Batch:
        self.trace.append(('train', predict))
        return self.batch

    def panel(self, split: str) -> _Panel:
        self.trace.append(('panel', split))
        return self.returned_panel


def _panel_audit() -> dict[str, object]:
    return {
        'key_id': config.KEY_ID,
        'key_batch_sha256': config.KEY_BATCH_SHA256,
        'split_rows': dict(config.SPLIT_ROWS),
        'train_candidates': config.TRAIN_CANDIDATES,
        'split_seed': config.SPLIT_SEED,
        'split_domain': config.DOMAIN,
        'difference': config.DIFFERENCE,
        'width': config.WIDTH,
        'cipher_bits': config.INPUT_BITS,
        'slots': list(config.SLOTS),
        'select_per_class': config.SELECT_PER_CLASS,
        'kat_blocks': config.KAT_BLOCKS,
        'split_endpoints_sha256': dict(config.PANEL_SHA256),
        'candidate_endpoints_sha256': config.PANEL_SHA256['train'],
        'history': dict(config.HISTORY_AUDIT),
        'old_b_split_endpoints_sha256': dict(config.HISTORY_PANEL_SHA256['old_b']),
        'previous_pair_split_endpoints_sha256': dict(
            config.HISTORY_PANEL_SHA256['previous_pair']),
        'previous_distill_split_endpoints_sha256': dict(
            config.HISTORY_PANEL_SHA256['previous_distill']),
        'previous_distill_panel_sha256': dict(config.PREVIOUS_DISTILL_PANEL_SHA256),
    }


def _train_audit() -> dict[str, object]:
    return {
        'classes': {name: dict(values) for name, values in config.SCREENING_CLASSES.items()},
        'train_endpoints_sha256': dict(config.TRAIN_SHA256),
        'candidate_endpoints_sha256': config.PANEL_SHA256['train'],
    }


def _work() -> dict[str, int]:
    return {f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in config.work_caps()}


def _fake_base() -> tuple[_BasePanels, list[tuple[object, ...]]]:
    trace: list[tuple[object, ...]] = []
    panels = {'baseline': _Panel(4), 'screened': _Panel(4)}
    return _BasePanels(_panel_audit(), _train_audit(), panels, trace), trace


def test_recipe_replaces_identity_network_and_binds_the_public_mlp_reference() -> None:
    recipe = config.recipe()
    assert recipe['method'] == config.METHOD
    assert recipe['run_id'] == config.RUN_ID
    assert recipe['source_pin_env'] == config.SOURCE_PIN_ENV
    assert recipe['architecture'] == config.ARCHITECTURE
    assert recipe['parameters'] == config.PARAMETERS == 32_817
    assert recipe['panel_sha256'] == config.PANEL_SHA256
    assert recipe['train_sha256'] == config.TRAIN_SHA256
    assert recipe['history_panel_sha256'] == config.HISTORY_PANEL_SHA256
    assert recipe['history'] == config.HISTORY_AUDIT
    assert recipe['screening_classes'] == config.SCREENING_CLASSES
    architecture = cast(dict[str, object], recipe['architecture'])
    stem = cast(dict[str, object], architecture['stem'])
    assert stem == {
        'in_channels': 8, 'out_channels': 32, 'kernel': 1, 'stride': 1,
        'padding': 0, 'bias': False, 'batch_norm_layers': 1, 'activation': 'ReLU',
    }
    block = cast(dict[str, object], architecture['residual_block'])
    assert block['count'] == 1 and block['convolutions'] == 2
    assert block['kernel'] == 3 and block['stride'] == 1 and block['padding'] == 1
    assert block['bias'] is False and block['batch_norm_layers'] == 2
    totals = cast(dict[str, object], architecture['totals'])
    assert totals == {'convolutions': 3, 'batch_norm_layers': 3,
                      'residual_additions': 1}
    assert architecture['flatten'] == 512
    assert architecture['head'] == [512, 48, 32, 1]

    reference = config.mlp_reference()
    assert recipe['mlp_reference'] == reference
    assert reference['run_id'] == 'innovation2-present-r3-r7-screen-20261208'
    assert reference['run_sha256'] == (
        '6ea26dd7137dcd562cd600d405a49a5c9ba0418ca13e9dba9f8d64e1793a9584')
    assert reference['test_endpoints_sha256'] == config.PANEL_SHA256['test']
    arms = cast(dict[str, dict[str, object]], reference['arms'])
    assert set(arms) == {'baseline', 'screened'}
    fields = {'accuracy', 'bce', 'correct', 'fn', 'fp', 'negative_recall',
              'positive_recall', 'rows', 'tn', 'tp'}
    assert all(set(arms[name]) == fields for name in arms)

    base = screen_config.recipe()
    for key in ('split_rows', 'train_candidates', 'split_seed', 'domain',
                'previous_pair_panel_sha256', 'previous_distill_panel_sha256',
                'predictor_source', 'source_binding', 'work_caps', 'count_caps',
                'screening', 'features', 'slots', 'epochs', 'batch_size', 'init_seed',
                'order_seed', 'optimizer', 'test_admission'):
        assert recipe[key] == base[key], key

    conv = (config.STEM_IN * config.CHANNELS * config.STEM_KERNEL
            + config.RESIDUAL_CONVOLUTIONS * config.CHANNELS * config.CHANNELS
            * config.CONV_KERNEL)
    batch_norm = config.BATCH_NORM_LAYERS * 2 * config.CHANNELS
    head = (config.FLATTEN * config.HEAD_HIDDEN + config.HEAD_HIDDEN
            + config.HEAD_HIDDEN * config.HEAD_WIDTH + config.HEAD_WIDTH
            + config.HEAD_WIDTH + 1)
    assert conv + batch_norm + head == config.PARAMETERS


def test_historical_mlp_test_digest_is_pinned_independently_of_the_current_panel(
        monkeypatch: pytest.MonkeyPatch) -> None:
    reference = config.mlp_reference()
    assert reference['test_endpoints_sha256'] == _MLP_HISTORICAL_TEST_SHA256

    # Rewriting today's TEST panel pin must not rebind the completed MLP evidence.
    monkeypatch.setitem(config.PANEL_SHA256, 'test', '0' * 64)
    rebound = config.mlp_reference()
    assert rebound['test_endpoints_sha256'] == _MLP_HISTORICAL_TEST_SHA256
    recipe = config.recipe()
    assert recipe['mlp_reference'] == rebound
    assert cast(dict[str, object], recipe['panel_sha256'])['test'] == '0' * 64


def test_checked_in_recipe_json_matches_the_live_recipe() -> None:
    path = _ROOT / 'configs' / 'direct-block-present-r3-r7-screen-resnet.json'
    documented = json.loads(path.read_text(encoding='utf-8'))
    assert documented == config.recipe()
    reference = cast(dict[str, object], documented['mlp_reference'])
    assert reference['test_endpoints_sha256'] == _MLP_HISTORICAL_TEST_SHA256


@pytest.mark.parametrize('fault', ['panel-candidate', 'screening-candidate',
                                   'selected-train'])
def test_replay_rejects_mismatched_panel_or_selected_digests(
        monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    base, trace = _fake_base()
    train_audit = base.train_audit
    if fault == 'panel-candidate':
        base.audit['candidate_endpoints_sha256'] = '0' * 64
    elif fault == 'screening-candidate':
        train_audit['candidate_endpoints_sha256'] = '0' * 64
    else:
        train_audit['train_endpoints_sha256'] = {'baseline': '0' * 64,
                                                 'screened': '0' * 64}
    monkeypatch.setattr(screen_data, 'production',
                        lambda meter, work: base)
    if fault == 'panel-candidate':
        with pytest.raises(ValueError, match='candidate'):
            replay.production(cast(Any, None), _work())
        assert trace == []
        return
    panels = replay.production(cast(Any, None), _work())
    with pytest.raises(ValueError, match='candidate|TRAIN'):
        panels.train(cast(Any, lambda inputs: inputs))
    assert [item[0] for item in trace] == ['train']
    assert ('panel', 'dev') not in trace and ('panel', 'test') not in trace


def test_replay_accepts_the_documented_panel_and_defers_evaluation(
        monkeypatch: pytest.MonkeyPatch) -> None:
    base, trace = _fake_base()
    monkeypatch.setattr(screen_data, 'production', lambda meter, work: base)
    panels = replay.production(cast(Any, None), _work())
    assert panels.audit == base.audit
    assert trace == []
    with pytest.raises(ValueError, match='selected'):
        panels.panel('dev')
    assert trace == []
    predict = cast(Any, lambda inputs: inputs)
    assert cast(Any, panels.train(predict)) is base.batch
    assert cast(Any, panels.panel('dev')) is base.returned_panel
    assert trace == [('train', predict), ('panel', 'dev')]


def test_replay_demands_both_selected_maps_before_returning_to_the_fitter(
        monkeypatch: pytest.MonkeyPatch) -> None:
    base, trace = _fake_base()
    base.panels.pop('screened')
    base.batch = _Batch(base.panels, base.train_audit)
    monkeypatch.setattr(screen_data, 'production', lambda meter, work: base)
    panels = replay.production(cast(Any, None), _work())
    with pytest.raises(ValueError, match='selected TRAIN maps'):
        panels.train(cast(Any, lambda inputs: inputs))
    assert [item[0] for item in trace] == ['train']


def test_run_assembles_the_existing_screen_training_with_resnet_runtime(
        monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = SimpleNamespace()
    calls: list[tuple[object, ...]] = []

    def device() -> str:
        calls.append(('device',))
        return 'cpu'

    def configure(value: object) -> dict[str, object]:
        calls.append(('configure', value))
        return {'device': str(value), 'resnet': True}

    def make_engine(value: object, slot: str, arm: dict[str, object]) -> str:
        calls.append(('make_engine', value, slot, arm))
        return 'engine'

    def load_predictor(value: object) -> Any:
        calls.append(('load_predictor', value))
        return lambda inputs: inputs

    runtime.device, runtime.configure = device, configure
    runtime.make_engine, runtime.load_predictor = make_engine, load_predictor
    monkeypatch.setitem(sys.modules, f'{_PACKAGE}.runtime', runtime)
    recorded: dict[str, Any] = {}

    def fake_run(meter: Any, store: Any, summary: dict[str, object],
                 **kwargs: Any) -> None:
        recorded.update(kwargs)

    monkeypatch.setattr(screen_training, 'run', fake_run)
    summary: dict[str, object] = {}
    work = _work()
    replay.run(cast(Any, None), cast(Any, None), summary, work=work)
    assert summary['runtime'] == {'device': 'cpu', 'resnet': True}
    assert recorded['config'] is config
    assert recorded['work'] is work
    assert recorded['gate'] is screen_data.gate
    assert recorded['make_panels'] is replay.production
    assert recorded['screening_error'] is screen_data.ScreeningError
    assert recorded['measure'] is screen_score.measure
    assert recorded['score_test'] is screen_score.test
    assert recorded['validate_metrics'] is screen_score.valid_metrics
    assert recorded['validate_test'] is screen_score.valid_test
    arm: dict[str, object] = {}
    assert recorded['make_engine']('baseline', arm) == 'engine'
    assert recorded['load_predictor']()(None) is None
    assert calls == [('device',), ('configure', 'cpu'),
                     ('make_engine', 'cpu', 'baseline', arm),
                     ('load_predictor', 'cpu')]


def test_source_identity_adds_exactly_seven_new_modules(
        monkeypatch: pytest.MonkeyPatch) -> None:
    real = cast(Any, getattr(r45, 'no_reparse'))

    def fake(path: Path) -> Any:
        if path.exists():
            return real(path)
        return SimpleNamespace(read_bytes=lambda: f'fixture:{path.name}'.encode())

    monkeypatch.setattr(r45, 'no_reparse', fake)
    old = screen_cli.source_identity()
    current = cli.source_identity()
    assert len(old) == 201
    assert set(old) <= set(current)
    added = set(current) - set(old)
    expected = {f'cipher_lab_plugins/direct_block/{_PACKAGE.rsplit(".", 1)[-1]}/{name}.py'
                for name in cli._MODULES}
    assert added == expected
    assert len(current) == len(old) + len(cli._MODULES) == 208
    for name in cli._MODULES:
        key = f'cipher_lab_plugins/direct_block/present_r3_r7_screen_resnet/{name}.py'
        path = _ROOT / 'plugins' / key
        digest = (sha256(path.read_bytes()).hexdigest() if path.exists()
                  else sha256(f'fixture:{name}.py'.encode()).hexdigest())
        assert current[key] == digest
    assert len(release_source_sha256(current)) == 64


def test_cli_check_is_stdlib_only(tmp_path: Path) -> None:
    path = tmp_path / 'recipe.json'
    path.write_text(json.dumps(config.recipe(), sort_keys=True), encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        (str(_ROOT / 'src'), str(_ROOT / 'plugins'))), PYTHONDONTWRITEBYTECODE='1')
    script = (
        'import sys\n'
        'from cipher_lab_plugins.direct_block.present_r3_r7_screen_resnet import cli\n'
        "assert cli.main(['check', '--config', sys.argv[1]]) == 0\n"
        "assert 'torch' not in sys.modules\n")
    completed = subprocess.run(
        [sys.executable, '-c', script, str(path)], cwd=tmp_path, env=env,
        capture_output=True, text=True, check=False, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)['status'] == 'VALID'
