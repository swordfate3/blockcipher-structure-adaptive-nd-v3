"""Synthetic CPU checks for the AES-128 prediction graph and runtime."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.aes128_prediction_frontier.model import ByteGraph
from cipher_lab_plugins.direct_block.aes128_prediction_frontier.runtime import make_engine
from cipher_lab_plugins.direct_block.cube_compare.engine import TorchEngine

_CPU = torch.device('cpu')
_METHOD = 'direct-block-aes128-prediction-frontier-v1'


def test_artificial_cpu_runtime_in_subprocess() -> None:
    # Keep optimizer/Dynamo imports and the two genuine CPU steps isolated from pytest guards.
    test_file = Path(__file__).resolve()
    result = subprocess.run(
        [sys.executable, '-B', str(test_file)],
        cwd=test_file.parents[1],
        env={**os.environ, 'PYTHONPATH': 'src:plugins:tests', 'CUDA_VISIBLE_DEVICES': '',
             'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
             'RAYON_NUM_THREADS': '1'},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'two RMSprop updates and strict reload passed' in result.stdout


def _engine(slot: str, arm: dict[str, object] | None = None) -> TorchEngine:
    return cast(TorchEngine, make_engine(_CPU, slot, {} if arm is None else arm))


def _check_fixed_public_graph_and_slot_independent_initialization() -> None:
    arm: dict[str, object] = {}
    rng = torch.random.get_rng_state()
    first, last = _engine('r1-k01', arm), _engine('r4-k02')
    assert torch.equal(rng, torch.random.get_rng_state())
    assert arm['checkpoint_identity'] == f'{_METHOD}/r1-k01/e20'
    assert last._identity == f'{_METHOD}/r4-k02/e20'
    assert arm['input_bits'] == arm['output_bits'] == 128
    assert arm['parameters'] == arm['trainable_parameters'] == 61_600
    assert isinstance(first._model, ByteGraph) and type(first._model) is type(last._model)
    assert first._model is not last._model
    assert first._model.shift_rows.tolist() == [0, 5, 10, 15, 4, 9, 14, 3,
                                                8, 13, 2, 7, 12, 1, 6, 11]
    assert first._model.position_bias.shape == (16, 32)
    assert len({tuple(row) for row in first._model.position_bias.detach().tolist()}) == 16
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(73)
        expected = ByteGraph().state_dict()
    for engine in (first, last):
        assert all(p.dtype == torch.float32 and p.requires_grad for p in engine._model.parameters())
        for name, value in engine._model.state_dict().items():
            assert torch.equal(value, expected[name]), name
    for invalid in ('r0-k01', 'r5-k01', 'r1-k03', 'r1-k1'):
        with pytest.raises(ValueError, match='slot'):
            _engine(invalid)


def _check_two_real_cpu_updates_and_strict_reload() -> None:
    source, reloaded, other = (_engine(slot) for slot in ('r1-k01', 'r1-k01', 'r1-k02'))
    optimizer = source._optimizer
    assert isinstance(optimizer, torch.optim.RMSprop)
    group, = optimizer.param_groups
    assert {name: group[name] for name in ('lr', 'alpha', 'eps', 'momentum', 'centered',
                                           'weight_decay')} == {
        'lr': .001, 'alpha': .9, 'eps': 1e-7, 'momentum': 0., 'centered': False,
        'weight_decay': 0.,
    }
    assert source._clip is None
    index = np.arange(256).reshape(2, 128)
    x = (index % 5 < 2).astype(np.float32)
    y = (index % 7 < 3).astype(np.uint8)

    position_bias = source._model.get_parameter('position_bias')
    for row in range(2):
        before = position_bias.detach().clone()
        loss = source.train_forward(x[row:row + 1])(y[row:row + 1])
        assert math.isfinite(loss) and loss > 0
        source.update()
        assert not torch.equal(before, position_bias)
        assert optimizer.state[position_bias]['step'].item() == row + 1

    z = source.predict(x)
    assert z.shape == (2, 128) and z.dtype == np.float32 and np.isfinite(z).all()
    raw = source.dump()
    reloaded.restore(raw)
    np.testing.assert_array_equal(z, reloaded.predict(x))
    assert not reloaded._optimizer.state
    with pytest.raises(ValueError, match='FP32'):
        source.predict(x[:, :-1])

    with pytest.raises(ValueError, match='identity'):
        other.restore(raw)
    archive = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    archive['state']['shift_rows'] = archive['state']['shift_rows'].roll(1)
    tampered = BytesIO()
    torch.save(archive, tampered)
    with pytest.raises(ValueError, match='fixed buffer'):
        reloaded.restore(tampered.getvalue())


if __name__ == '__main__':
    _check_fixed_public_graph_and_slot_independent_initialization()
    _check_two_real_cpu_updates_and_strict_reload()
    print('two RMSprop updates and strict reload passed')
