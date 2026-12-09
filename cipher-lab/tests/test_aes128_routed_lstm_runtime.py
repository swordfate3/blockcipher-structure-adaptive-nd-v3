"""Strict in-memory model archives; only the opt-in child spends two artificial updates."""
from __future__ import annotations

import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, cast

if __name__ == '__main__':
    import secrets

    from test_aes128_routed_lstm_geometry import install_artificial_child_guard

    install_artificial_child_guard()
    os.urandom = lambda size: bytes(size)
    secrets.randbits = lambda k: 0

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.aes128_prediction_frontier.runtime import (
    make_engine as old_aes_engine,
)
from cipher_lab_plugins.direct_block.aes128_routed_lstm.model import build
from cipher_lab_plugins.direct_block.aes128_routed_lstm.runtime import make_engine
from cipher_lab_plugins.direct_block.cube_compare.engine import TorchEngine
from cipher_lab_plugins.direct_block.present_r3_matched.runtime import _MatchedEngine
from cipher_lab_plugins.direct_block.routed_lstm.model import build as old_present
from torch import Tensor

_CPU = torch.device('cpu')
_METHOD = 'direct-block-aes128-routed-lstm-v1'


def _child(*args: str) -> None:
    path = Path(__file__).resolve()
    result = subprocess.run(
        [sys.executable, '-B', str(path), *args], cwd=path.parents[1],
        env={**os.environ, 'PYTHONPATH': 'src:plugins:tests', 'CUDA_VISIBLE_DEVICES': '',
             'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
             'RAYON_NUM_THREADS': '1'},
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'strict runtime passed' in result.stdout
    print(result.stdout, end='')


def test_initialization_optimizer_and_archive_in_bounded_child() -> None:
    _child()


@pytest.mark.skipif(os.environ.get('AES_LSTM_ARTIFICIAL_TWO_UPDATES') != '1',
                    reason='two-update quota requires explicit one-shot invocation')
def test_two_handcrafted_updates_and_strict_reload_in_bounded_child() -> None:
    _child('--two-updates')


def _engine(slot: str = 'r1-k01', arm: dict[str, object] | None = None) -> TorchEngine:
    engine = make_engine(_CPU, slot, {} if arm is None else arm)
    assert type(engine) is _MatchedEngine  # reuse the strict archive, not a parallel engine
    return cast(TorchEngine, engine)


def _record(raw: bytes) -> dict[str, Any]:
    return cast(dict[str, Any], torch.load(BytesIO(raw), map_location='cpu', weights_only=True))


def _encode(record: dict[str, Any]) -> bytes:
    out = BytesIO()
    torch.save(record, out)
    return out.getvalue()


def _snapshot(engine: TorchEngine) -> dict[str, tuple[Tensor, int]]:
    return {name: (value.detach().clone(), value._version)
            for name, value in engine._model.state_dict().items()}


def _reject_unchanged(engine: TorchEngine, raw: bytes, message: str) -> None:
    before = _snapshot(engine)
    with pytest.raises(ValueError, match=message):
        engine.restore(raw)
    after = engine._model.state_dict()
    assert before.keys() == after.keys()
    for name, (value, version) in before.items():
        assert torch.equal(value, after[name]), name
        assert version == after[name]._version, name


def _check_initialization() -> None:
    evidence: dict[str, object] = {}
    rng = torch.random.get_rng_state().clone()
    first = _engine(arm=evidence)
    assert torch.equal(rng, torch.random.get_rng_state())
    expected = build(73).state_dict()
    for rounds in range(1, 5):
        for key in (1, 2):
            slot = f'r{rounds}-k{key:02d}'
            engine = _engine(slot)
            assert engine._model is not first._model
            assert engine._identity == f'{_METHOD}/{slot}/e20'
            assert engine._checkpoint_bytes == 32 * 2**20 and engine._clip is None
            assert engine._width == 128
            for name, value in engine._model.state_dict().items():
                assert torch.equal(value, expected[name]), name
                assert value.data_ptr() != first._model.state_dict()[name].data_ptr()
            assert isinstance(engine._optimizer, torch.optim.RMSprop)
            group, = engine._optimizer.param_groups
            assert {name: group[name] for name in ('lr', 'alpha', 'eps', 'weight_decay',
                                                   'momentum', 'centered', 'foreach')} == {
                'lr': .001, 'alpha': .9, 'eps': 1e-7, 'weight_decay': 0.,
                'momentum': 0., 'centered': False, 'foreach': False,
            }
            assert not engine._optimizer.state
            del engine  # keep only first + one slot alive, never eight engines
    assert evidence['checkpoint_identity'] == f'{_METHOD}/r1-k01/e20'
    assert evidence['input_bits'] == evidence['output_bits'] == 128
    assert evidence['parameters'] == evidence['trainable_parameters'] == 4_017_728
    for invalid_slot in ('r0-k01', 'r5-k01', 'r1-k03', 'r1-k1', '', 1, None):
        with pytest.raises(ValueError, match='slot'):
            make_engine(_CPU, cast(str, invalid_slot), {})


def _check_archives() -> None:
    target = _engine()
    raw = target.dump()
    assert 4_017_728 * 4 < len(raw) <= 32 * 2**20
    record = _record(raw)
    buffers = dict(target._model.named_buffers())
    assert buffers and buffers.keys() <= record['state'].keys()
    # Distinguish source/target parameters, so valid restore cannot silently be a no-op.
    with torch.no_grad():
        next(target._model.parameters()).add_(1.)
    target.restore(raw)
    for name, value in target._model.state_dict().items():
        assert torch.equal(value, record['state'][name])
    for name in buffers:
        tampered = _record(raw)
        tampered['state'][name].reshape(-1)[0] += 1
        # A changed parameter before the bad buffer must never be copied either.
        tampered['state']['blocks.0.weight_ih_l0'].add_(3.)
        _reject_unchanged(target, _encode(tampered), 'fixed buffer')
    _reject_unchanged(_engine('r4-k02'), raw, 'identity')
    for identity in ('direct-block-aes128-prediction-frontier-v1/r1-k01/e20',
                     'direct-block-present-r3-residual-stability-v1/seed73-residual',
                     f'{_METHOD}/r1-k01/e19'):
        tampered = _record(raw)
        tampered['identity'] = identity
        _reject_unchanged(target, _encode(tampered), 'identity')
    # Actual old archives, not only edited identity strings.
    old_aes = cast(TorchEngine, old_aes_engine(_CPU, 'r1-k01', {}))
    _reject_unchanged(target, old_aes.dump(), 'identity')
    del old_aes
    legacy = _MatchedEngine(old_present('present', 'routed', 73, residual=True), _CPU,
                            identity='present-residual/historical', width=64,
                            optimizer_factory=lambda params: torch.optim.RMSprop(params),
                            checkpoint_bytes=32 * 2**20)
    _reject_unchanged(target, legacy.dump(), 'identity')
    del legacy
    for kind, message in (('missing', 'keys'), ('dtype', 'tensor'), ('shape', 'tensor'),
                          ('nan', 'tensor')):
        tampered = _record(raw)
        if kind == 'missing':
            del tampered['state']['head.bias']
        elif kind == 'dtype':
            tampered['state']['head.bias'] = tampered['state']['head.bias'].double()
        elif kind == 'shape':
            tampered['state']['head.bias'] = tampered['state']['head.bias'][:-1]
        else:
            tampered['state']['head.bias'][0] = float('nan')
        _reject_unchanged(target, _encode(tampered), message)
    _reject_unchanged(target, b'', 'size')
    _reject_unchanged(target, b'x' * (32 * 2**20 + 1), 'size')
    _reject_unchanged(target, b'not an archive', 'archive')
    print(f'checkpoint_bytes={len(raw)} buffers={list(buffers)}')


def _two_updates() -> None:
    source, restored = _engine(), _engine()
    index = np.arange(256).reshape(2, 128)
    x = (index % 5 < 2).astype(np.float32)
    y = (index % 7 < 3).astype(np.uint8)  # Explicit handmade I/O, not cipher outputs.
    parameter = source._model.get_parameter('blocks.0.weight_ih_l0')
    for step in range(2):
        before = parameter.detach().clone()
        loss = source.train_forward(x[step:step + 1])(y[step:step + 1])
        assert np.isfinite(loss) and loss > 0
        source.update()
        assert not torch.equal(before, parameter)
        assert source._optimizer.state[parameter]['step'].item() == step + 1
    logits = source.predict(x)
    assert logits.shape == (2, 128) and logits.dtype == np.float32 and np.isfinite(logits).all()
    restored.restore(source.dump())
    np.testing.assert_array_equal(logits, restored.predict(x))
    assert not restored._optimizer.state
    with pytest.raises(ValueError, match='FP32'):
        source.predict(x[:, :-1])
    print('completed_updates=2; handcrafted_rows=2; exact FP32 reload')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[1:] == ['--two-updates']:
        _two_updates()
    else:
        assert not sys.argv[1:]
        _check_initialization()
        _check_archives()
        print('completed_updates=0')
    print('strict runtime passed')
