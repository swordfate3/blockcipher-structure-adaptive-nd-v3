"""Task C checks using public recipe metadata and artificial providers."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from cipher_lab_plugins.direct_block.present_r3_r7_screen import data as screen_data
from cipher_lab_plugins.direct_block.present_r3_r7_screen import score as screen_score
from cipher_lab_plugins.direct_block.present_r3_r7_screen import training as screen_training
from cipher_lab_plugins.direct_block.present_r3_r7_screen_resnet import cli as old_cli
from cipher_lab_plugins.direct_block.present_r3_r7_screen_resnet import config as old_resnet
from cipher_lab_plugins.direct_block.present_r3_r7_screen_sharedm_1m import cli, config, replay
from cipher_lab_plugins.direct_block.present_r45_transfer import cli as r45
from cipher_lab_plugins.direct_block.skinny_r3_xor.cli import release_source_sha256
from cipher_lab_plugins.innovation1.present_card_fresh import source as card_source
from cipher_lab_plugins.innovation1.source import no_reparse

from cipher_lab.artifacts import ArtifactError
from cipher_lab.config import Policy

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = 'cipher_lab_plugins.direct_block.present_r3_r7_screen_sharedm_1m'
_CONFIG = _ROOT / 'configs' / 'direct-block-present-r3-r7-screen-sharedm-1m.json'
_TEST_DIGEST = 'f5380fa659e5c6c79b0e56868ceeeae9f998a422599c5cecc07ef157ad10a6ac'
_SOURCE = {'fixture/cli.py': 'f' * 64}


def test_exact_recipe_and_caps() -> None:
    value = config.recipe()
    assert json.loads(_CONFIG.read_text(encoding='utf-8')) == value
    assert value['method'] == 'direct-block-present80-r3-r7-screen-sharedm-1m-v1'
    assert value['run_id'] == 'innovation2-present-r3-r7-screen-sharedm-1m-20261208'
    assert value['source_pin_env'] == 'PRESENT_R3_R7_SCREEN_SHAREDM_1M_SOURCE_SHA256'
    assert value['split_rows'] == {'train': 500_000, 'dev': 8192, 'test': 65_536}
    assert value['train_candidates'] == 512_000
    assert value['parameters'] == 1_087_509
    assert value['checkpoint_bytes'] == config.CHECKPOINT_BYTES >= 16 * 2**20
    assert value['rss_bytes'] == config.RSS_BYTES >= 8 * 2**30
    assert value['wall_seconds'] == 3600
    assert {k: value[k] for k in ('init_seed', 'order_seed', 'batch_size', 'epochs', 'dtype')} == {
        'init_seed': 73, 'order_seed': 20261201, 'batch_size': 256, 'epochs': 20, 'dtype': 'FP32',
    }
    assert value['optimizer'] == {'name': 'RMSprop', **old_resnet.optimizer_options()}
    assert value['expansion'] == {
        'candidates': 512_000, 'select_per_class': 250_000, 'append_candidates': 477_184,
        'domain': 'cipher-lab/present80/r3-r7-screen/sharedm-1m/append/v1',
        'panel_sha256': old_resnet.PANEL_SHA256, 'train_sha256': old_resnet.TRAIN_SHA256,
    }
    assert value['selection'] == old_resnet.recipe()['selection']
    assert value['dev_selections'] == value['retry_count'] == 0
    assert cast(dict[str, object], value['screening'])['quota_per_class'] == 250_000
    assert 'hidden_activation' not in value
    assert value['train_tail_rows'] == 32
    assert value['updates_per_fit'] == config.steps_per_fit() == 39_080
    assert value['train_presentations_per_fit'] == 10_000_000
    assert value['work_caps'] == config.work_caps() == {
        'fits': 2, 'train_presentations': 20_000_000,
        'dev_forward_pairs': 16_384, 'test_forward_pairs': 131_072,
        'frozen_predictor_endpoints': 1_024_000, 'reference_r3_blocks': 1_024_000,
        'direct_r7_blocks': 1_171_456, 'resumed_r7_blocks': 1_024_000, 'kat_blocks': 24,
    }
    assert value['count_caps'] == config.CAPS == {
        'real_blocks': 3_219_480, 'null_words': 0,
        'optimizer_updates': 78_160, 'forward_rows': 21_171_456,
    }


def test_references_pin_completed_test_aggregates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(old_resnet.PANEL_SHA256, 'test', '0' * 64)
    value = config.recipe()
    assert value['mlp_reference'] == old_resnet.mlp_reference()
    resnet = cast(dict[str, object], value['resnet_reference'])
    assert resnet == {
        'run_id': 'innovation2-present-r3-r7-screen-resnet-20261208',
        'run_sha256': '1bc863164cbc9ead380673fbc2f4d392b2949047084a6e9e3972d3455645ba2b',
        'test_endpoints_sha256': _TEST_DIGEST,
        'arms': {
            'baseline': {
                'accuracy': 0.49951171875, 'bce': 0.9074501002712076, 'correct': 32736,
                'fn': 22707, 'fp': 10093, 'negative_recall': 0.691986083984375,
                'positive_recall': 0.307037353515625, 'rows': 65536, 'tn': 22675, 'tp': 10061,
            },
            'screened': {
                'accuracy': 0.503326416015625, 'bce': 0.8643316385347868, 'correct': 32986,
                'fn': 13571, 'fp': 18979, 'negative_recall': 0.420806884765625,
                'positive_recall': 0.585845947265625, 'rows': 65536, 'tn': 13789, 'tp': 19197,
            },
        },
    }
    assert cast(dict[str, object], value['mlp_reference'])['test_endpoints_sha256'] == _TEST_DIGEST
    arms = cast(dict[str, object], resnet['arms'])
    assert all(screen_score.valid_metrics(arm, 65_536) is not None for arm in arms.values())


def test_cli_check_imports_only_stdlib_dependencies(tmp_path: Path) -> None:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        (str(_ROOT / 'src'), str(_ROOT / 'plugins'))))
    script = (
        'import sys\n'
        'from cipher_lab.plugin_cli import dispatch\n'
        'assert dispatch(sys.argv[1:]) == 0\n'
        "assert not {'numpy', 'torch'}.intersection(sys.modules)\n"
        f"assert '{_PACKAGE}.replay' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-c', script, '--plugin', f'{_PACKAGE}.cli',
         'check', '--config', str(_CONFIG)], cwd=tmp_path, env=env,
        capture_output=True, text=True, check=False, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['status'] == 'VALID'


@pytest.mark.parametrize(('pin', 'reason'), [
    (None, 'SOURCE_PIN_MISSING'), ('bad', 'SOURCE_PIN_INVALID'), ('0' * 64, 'SOURCE_CHANGED'),
])
def test_run_rejects_bad_pins_before_ownership(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    pin: str | None, reason: str,
) -> None:
    if pin is None:
        monkeypatch.delenv(config.SOURCE_PIN_ENV, raising=False)
    else:
        monkeypatch.setenv(config.SOURCE_PIN_ENV, pin)
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    monkeypatch.setattr(r45, '_run_owned', lambda *args, **kwargs: pytest.fail('claimed run'))
    assert cli.main(['run']) == 4
    assert json.loads(capsys.readouterr().err)['reason'] == reason


@pytest.mark.parametrize('fault', [None, 'recipe', 'run_id'])
def test_cli_admits_only_the_frozen_recipe_and_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fault: str | None,
) -> None:
    monkeypatch.setenv(config.SOURCE_PIN_ENV, release_source_sha256(_SOURCE))
    monkeypatch.setattr(cli, 'source_identity', lambda: dict(_SOURCE))
    path = _CONFIG
    if fault == 'recipe':
        path = tmp_path / 'bad-recipe.json'
        path.write_text(json.dumps({**config.recipe(), 'epochs': 19}), encoding='utf-8')
    ran = []

    def owned(root: Path, run_id: str, recipe: dict[str, object], policy: Policy,
              clocks: object, **kwargs: Any) -> int:
        ran.append(run_id)
        assert root == tmp_path and run_id == kwargs['expected_run_id'] == config.RUN_ID
        assert recipe == config.recipe()
        assert all(policy.to_dict()[name] == count for name, count in config.CAPS.items())
        assert kwargs['slots'] == ('baseline', 'screened')
        assert kwargs['method'] == config.METHOD
        assert kwargs['source']() == _SOURCE
        assert kwargs['report'] is cli._report
        assert kwargs['work_summary']({}, {}) == {
            f'{status}_{unit}': 0 for status in ('attempted', 'completed')
            for unit in config.work_caps()
        }
        assert kwargs['enforce_failure_report_deadline'] is True
        assert kwargs['recover_unreadable_run'] is True
        return 0

    monkeypatch.setattr(r45, '_run_owned', owned)
    argv = ['run', '--config', str(path), '--root', str(tmp_path), '--run-id',
            'other' if fault == 'run_id' else config.RUN_ID,
            '--deadline-utc', (datetime.now(UTC) + timedelta(minutes=5)).isoformat()]
    assert cli.main(argv) == (0 if fault is None else 2)
    assert ran == ([config.RUN_ID] if fault is None else [])


def test_source_closure_binds_parent_card_and_new_runtime_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin_dir = _ROOT / 'plugins' / _PACKAGE.replace('.', '/')
    names = ('__init__', 'config', 'cli', 'replay', 'runtime', 'report')
    files = {plugin_dir / f'{name}.py' for name in names}
    sibling_files = {plugin_dir / 'runtime.py', plugin_dir / 'report.py'}

    def digest_bytes(file: Path) -> bytes:
        if file in sibling_files and not file.exists():
            return f'fixture:{file.name}'.encode()
        return no_reparse(file).read_bytes()

    monkeypatch.setattr(r45, 'no_reparse',
                        lambda file: SimpleNamespace(read_bytes=lambda: digest_bytes(file)))
    expected = old_cli.source_identity() | card_source.source_identity()
    for file in files:
        expected[file.relative_to(_ROOT / 'plugins').as_posix()] = (
            sha256(digest_bytes(file)).hexdigest())
    assert cli.source_identity() == expected


def test_source_closure_rejects_conflicting_path_digests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(old_cli, 'source_identity', lambda: dict(_SOURCE))
    monkeypatch.setattr(card_source, 'source_identity', lambda: {'fixture/cli.py': '0' * 64})
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli.source_identity()


@dataclass(frozen=True)
class _ExpansionFixture:
    candidates: int
    select_per_class: int
    domain: str
    panel_sha256: dict[str, str]
    train_sha256: dict[str, str]


def test_replay_delegates_expansion_and_shared_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    meter, store = object(), object()
    work: dict[str, int] = {}
    panels, device, predictor, engine = object(), object(), object(), object()
    trace: list[tuple[object, ...]] = []

    def make_panels(m: object, w: object, *, expansion: _ExpansionFixture) -> object:
        trace.append(('panels', m, w))
        assert expansion == _ExpansionFixture(
            512_000, 250_000, 'cipher-lab/present80/r3-r7-screen/sharedm-1m/append/v1',
            old_resnet.PANEL_SHA256, old_resnet.TRAIN_SHA256,
        )
        return panels

    def configure(d: object) -> dict[str, str]:
        trace.append(('configure', d))
        return {'device': 'fixture'}

    def make_engine(d: object, slot: str, arm: dict[str, object]) -> object:
        trace.append(('engine', d, slot, arm))
        return engine

    def load_predictor(d: object) -> object:
        trace.append(('predictor', d))
        return predictor

    def run(m: object, s: object, summary: dict[str, object], **callbacks: Any) -> None:
        assert m is meter and s is store and callbacks['work'] is work
        assert summary == {'runtime': {'device': 'fixture'}}
        assert callbacks['config'] is config
        assert callbacks['gate'] is screen_data.gate
        assert callbacks['screening_error'] is screen_data.ScreeningError
        assert callbacks['measure'] is screen_score.measure
        assert callbacks['score_test'] is screen_score.test
        assert callbacks['validate_metrics'] is screen_score.valid_metrics
        assert callbacks['validate_test'] is screen_score.valid_test
        assert callbacks['load_predictor']() is predictor
        assert callbacks['make_panels'](m, work) is panels
        assert callbacks['make_engine']('baseline', {}) is engine

    monkeypatch.setitem(sys.modules, f'{_PACKAGE}.runtime', SimpleNamespace(
        device=lambda: device, configure=configure, make_engine=make_engine,
        load_predictor=load_predictor))
    monkeypatch.setattr(screen_data, 'Expansion', _ExpansionFixture, raising=False)
    monkeypatch.setattr(screen_data, 'production', make_panels)
    monkeypatch.setattr(screen_training, 'run', run)
    replay.run(cast(Any, meter), cast(Any, store), {}, work=work)
    assert trace == [('configure', device), ('predictor', device),
                     ('panels', meter, work), ('engine', device, 'baseline', {})]


def test_execute_rejects_changed_sources_before_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    store = SimpleNamespace(current_source_identity=lambda: {}, source_snapshot=lambda: _SOURCE)
    monkeypatch.setattr(replay, 'run', lambda *args, **kwargs: pytest.fail('replay started'))
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli._execute(cast(Any, None), cast(Any, store), {}, work={})


@pytest.mark.parametrize('status', ['SUCCEEDED', 'FAILED'])
def test_report_uses_saved_record_with_source_guards(
    monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    saved: dict[str, object] = {'source': _SOURCE, 'status': status}
    files = {'report.md': b'fixture'}
    seen = []

    def report(record: dict[str, object]) -> dict[str, bytes]:
        assert record is saved
        seen.append(record)
        return files

    monkeypatch.setitem(sys.modules, f'{_PACKAGE}.report', SimpleNamespace(report_files=report))
    monkeypatch.setattr(cli, 'source_identity', lambda: {})
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli._report(saved)
    assert seen == []
    monkeypatch.setattr(cli, 'source_identity', lambda: _SOURCE)
    assert cli._report(saved) is files
    assert seen == [saved]
    sources = iter([_SOURCE, {}])
    monkeypatch.setattr(cli, 'source_identity', lambda: next(sources))
    with pytest.raises(ArtifactError, match='SOURCE_CHANGED'):
        cli._report(saved)
