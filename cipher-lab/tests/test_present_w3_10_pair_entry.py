"""Entry checks for the paired PRESENT W(3,10) recipe, sources and geometry."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.fit import Floats
from cipher_lab_plugins.direct_block.present_r3_predicted_window import model as old_b_model
from cipher_lab_plugins.direct_block.present_w3_10_pair import cli, config, runtime

_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN = f'{cli.__package__}.cli'
_CONFIG = _ROOT / 'configs/direct-block-present-w3-10-pair.json'


def _subprocess_env() -> dict[str, str]:
    return {**os.environ, 'PYTHONPATH': os.pathsep.join(
        str(_ROOT / name) for name in ('src', 'plugins', 'tests'))}


def test_stdlib_check_has_frozen_recipe_and_caps(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, '-B', '-S', '-m', 'cipher_lab', '--plugin', _PLUGIN,
         'check', '--config', str(_CONFIG)],
        cwd=tmp_path, env=_subprocess_env(), capture_output=True, text=True, check=True,
        timeout=60)
    recipe = json.loads(result.stdout)['recipe']
    assert recipe == config.recipe()
    assert recipe['run_id'] == 'innovation2-present-w3-10-pair-20261208'
    assert recipe['method'] == 'direct-block-present80-w3-10-pair-v1'
    assert recipe['slots'] == ['baseline', 'assisted']
    assert recipe['split_rows'] == {'train': 32768, 'dev': 8192, 'test': 65536}
    assert (recipe['split_seed'], recipe['domain']) == (
        2026120810, 'cipher-lab/present80/w3-10-pair/v1')
    assert recipe['historical_panel_sha256'] == config.HISTORICAL_PANEL_SHA256
    assert recipe['input_bits'] == 129 and recipe['architecture'] == [129, 128, 128, 1]
    assert recipe['parameters'] == {'baseline': 33281, 'assisted': 33281}
    assert recipe['work_caps'] == {
        'fits': 2, 'train_presentations': 1310720, 'dev_forward_pairs': 16384,
        'test_forward_pairs': 131072, 'frozen_predictor_endpoints': 212992,
        'frozen_score_pairs': 106496, 'label_blocks': 213010,
    }
    assert recipe['count_caps'] == {
        'real_blocks': 213010, 'null_words': 0,
        'optimizer_updates': 5120, 'forward_rows': 1777664,
    }
    assert recipe['score3_source'] == config.score3_source()
    assert recipe['score3_source']['sha256'] == (
        '274327f38d75f53ee5a77ce8e647c0dc85f96529573e3a15db0cf5d161b3b6ef')
    assert recipe['score3_source']['checkpoint_identity'] == (
        'direct-block-present80-r3-predicted-window-v1/predicted/e20')
    assert not list(tmp_path.iterdir())


def test_config_is_persisted_without_optional_defaults() -> None:
    persisted = json.loads(_CONFIG.read_text(encoding='ascii'))
    assert persisted == config.recipe()
    assert config.SOURCE_PIN_ENV == 'PRESENT_W3_10_PAIR_SOURCE_SHA256'
    assert config.SCORE3_SOURCE_ENV == 'PRESENT_W3_10_PAIR_SCORE3_CHECKPOINT'
    assert config.CAPS == config.count_caps()
    assert config.steps_per_fit() == 2560


class _FakeOptimizer:
    def __init__(self, params: object, **options: object) -> None:
        assert options
        self.param_groups = [{'params': list(params)}]  # type: ignore[call-overload]
        self.state: dict[object, object] = {}

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        assert set_to_none


def test_classifier_geometry_initialization_and_identity(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.optim, 'RMSprop', _FakeOptimizer)
    cpu = torch.device('cpu')
    baseline = runtime.make_engine(cpu, 'baseline', {})
    assisted = runtime.make_engine(cpu, 'assisted', {})
    assert baseline is not assisted
    assert baseline._identity == config.METHOD + '/baseline/e20'
    assert assisted._identity == config.METHOD + '/assisted/e20'
    for engine in (baseline, assisted):
        assert engine._width == 129
        parameters = sum(parameter.numel() for parameter in engine._model.parameters())
        assert parameters == config.PARAMETERS[engine._identity.split('/')[1]] == 33281
        linear = engine._model.get_submodule('0')
        assert isinstance(linear, torch.nn.Linear)
        assert (linear.in_features, linear.out_features) == (129, 128)
        assert all(parameter.dtype == torch.float32
                   for parameter in engine._model.parameters())
    first = list(baseline._model.parameters())
    second = list(assisted._model.parameters())
    assert all(torch.equal(left, right) and left.data_ptr() != right.data_ptr()
               for left, right in zip(first, second, strict=True))
    with pytest.raises(ValueError, match='slot'):
        runtime.make_engine(cpu, 'score3', {})


def test_score3_source_path_identity_and_sha_are_strict(tmp_path: Path) -> None:
    suffix = 'work\\models\\innovation2-present-r3-predicted-window-20261207\\predicted.pt'
    accepted = runtime._score3_location(f'G:\\lxy\\project\\{suffix}')
    assert accepted == PureWindowsPath(f'G:\\lxy\\project\\{suffix}')
    for value in ('', f'C:\\lxy\\project\\{suffix}',
                  'G:\\lxy\\project\\work\\models\\wrong\\predicted.pt',
                  'G:\\lxy\\project\\work\\models\\'
                  'innovation2-present-r3-predicted-window-20261207\\other.pt'):
        with pytest.raises(ValueError, match='old-B checkpoint path'):
            runtime._score3_location(value)

    raw = b'artificial old-B checkpoint'
    path = tmp_path / 'predicted.pt'
    path.write_bytes(raw)
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(config, 'SCORE3_SOURCE_SHA256', '0' * 64)
        with pytest.raises(ValueError, match='SHA-256 mismatch'):
            runtime._score3_bytes(path)
        monkeypatch.setattr(config, 'SCORE3_SOURCE_SHA256', sha256(raw).hexdigest())
        assert runtime._score3_bytes(path) == raw
    finally:
        monkeypatch.undo()


class _ArtificialScore3(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(32, dtype=torch.float32).reshape(1, 32) / 32)
        self.bias = torch.nn.Parameter(torch.tensor([.25], dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.dtype == torch.float32
        return (inputs * self.weight).sum(dim=1, keepdim=True) + self.bias


def test_old_b_restore_is_strict_and_inference_only(
        monkeypatch: pytest.MonkeyPatch) -> None:
    initial = old_b_model.build()
    assert sum(parameter.numel() for parameter in initial.parameters()) == 20_865
    first_layer = initial.get_submodule('0')
    assert isinstance(first_layer, torch.nn.Linear)
    assert tuple(first_layer.weight.shape) == (128, 32)

    cpu = torch.device('cpu')
    monkeypatch.setattr(old_b_model, 'build', _ArtificialScore3)
    original = _ArtificialScore3()
    raw = checkpoint.dump(original, identity=config.SCORE3_SOURCE_IDENTITY)
    score3 = runtime._restore_score3(raw, cpu)
    inputs = (np.arange(64, dtype=np.float32).reshape(2, 32) % 2)
    weight = original.weight.detach().numpy()[0]
    bias = float(original.bias.detach().numpy()[0])
    want = (inputs * weight).sum(axis=1, keepdims=True) + bias
    got = score3(inputs)
    assert got.dtype == np.float32 and got.shape == (2, 1)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match='input'):
        score3(np.zeros((2, 16), dtype=np.float32))
    with pytest.raises(ValueError, match='input'):
        score3(np.zeros((2, 32), dtype=np.float64))
    with pytest.raises(ValueError, match='identity'):
        runtime._restore_score3(
            checkpoint.dump(original, identity='foreign/identity'), cpu)


def test_load_sources_returns_both_frozen_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    cpu = torch.device('cpu')
    calls: list[object] = []

    def provider(inputs: Floats) -> Floats:
        return inputs

    def predict(device: torch.device) -> object:
        calls.append(('predict', device))
        return provider

    def score3(device: torch.device) -> object:
        calls.append(('score3', device))
        return provider

    monkeypatch.setattr(runtime, 'load_predictor', predict)
    monkeypatch.setattr(runtime, '_load_score3', score3)
    assert runtime.load_sources(cpu) == (provider, provider)
    assert calls == [('predict', cpu), ('score3', cpu)]


def test_source_closure_includes_both_sources_and_owned_modules() -> None:
    from cipher_lab_plugins.direct_block.present_r3_predicted_window.cli import (
        source_identity as old_b_identity,
    )
    from cipher_lab_plugins.direct_block.present_r45_transfer.cli import (
        source_identity as r45_identity,
    )
    from cipher_lab_plugins.direct_block.skinny_r3_xor.cli import release_source_sha256

    identity = cli.source_identity()
    assert r45_identity().items() <= identity.items()
    assert old_b_identity().items() <= identity.items()
    for name in ('__init__', 'config', 'data', 'features', 'runtime', 'training',
                 'cli', 'score', 'report'):
        key = f'cipher_lab_plugins/direct_block/present_w3_10_pair/{name}.py'
        assert identity[key] == sha256((_ROOT / 'plugins' / key).read_bytes()).hexdigest()
    assert len(release_source_sha256(identity)) == 64
