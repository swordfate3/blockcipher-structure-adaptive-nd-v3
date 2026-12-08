"""Artificial CPU checks for the paired PRESENT R3-to-R7 ResNet student.

No real key, ciphertext, historical weight or scientific fit is read. The only
labels below are deterministic fixture bits used to exercise BN state. The
authorization helper restores the exact original Torch numerical functions for
one explicitly constructed artificial network instance.
"""
from __future__ import annotations

from collections.abc import Iterable
from io import BytesIO
from types import MethodType
from typing import Any, cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.present_r3_r7_screen_resnet import config, model, runtime
from torch import Tensor, nn
from torch.nn import functional as F

type Floats = np.ndarray[tuple[int, int], np.dtype[np.float32]]
type Labels = np.ndarray[tuple[int, int], np.dtype[np.uint8]]

_MODULE_CALL = nn.Module._call_impl
_CONV1D_FORWARD = nn.Conv1d.forward
_LINEAR_FORWARD = nn.Linear.forward
_FUNCTIONAL_CONV1D = F.conv1d
_FUNCTIONAL_LINEAR = F.linear
_TENSOR_BACKWARD = Tensor.backward
_AUTOGRAD_BACKWARD = torch.autograd.backward

torch.set_num_threads(1)


class _Optimizer:
    def __init__(self, parameters: Iterable[nn.Parameter], **options: object) -> None:
        self.param_groups = [{'params': tuple(parameters)}]
        self.state: dict[object, object] = {}
        self.options = options

    def zero_grad(self, *, set_to_none: bool = True) -> None:
        assert set_to_none

    def step(self) -> None:
        pass


def _authorize(monkeypatch: pytest.MonkeyPatch, network: nn.Module) -> None:
    """Restore real numerical calls for an artificial CPU fixture only."""
    monkeypatch.setattr(nn.Conv1d, 'forward', _CONV1D_FORWARD)
    monkeypatch.setattr(nn.Linear, 'forward', _LINEAR_FORWARD)
    monkeypatch.setattr(F, 'conv1d', _FUNCTIONAL_CONV1D)
    monkeypatch.setattr(F, 'linear', _FUNCTIONAL_LINEAR)
    monkeypatch.setattr(Tensor, 'backward', _TENSOR_BACKWARD)
    monkeypatch.setattr(torch.autograd, 'backward', _AUTOGRAD_BACKWARD)
    for module in network.modules():
        if type(module).__module__.startswith('torch.nn.'):
            monkeypatch.setattr(module, '_call_impl', MethodType(_MODULE_CALL, module))


def _fake_optimizer(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    captured: dict[str, object] = {}

    class _Captured(_Optimizer):
        def __init__(self, parameters: Iterable[nn.Parameter], **options: object) -> None:
            super().__init__(parameters, **options)
            captured['parameters'] = self.param_groups[0]['params']
            captured['options'] = options

    monkeypatch.setattr(torch.optim, 'RMSprop', _Captured)
    return captured


def _bits(rows: int = 8) -> Tensor:
    """Every column has a distinct row pattern, so a swap or drop is visible."""
    columns = torch.arange(128, dtype=torch.int64)
    rows_bits = torch.arange(rows, dtype=torch.int64).reshape(-1, 1)
    return ((columns.reshape(1, 128) >> rows_bits) & 1).to(torch.float32)


def _floats(rows: int = 8) -> Floats:
    return _bits(rows).numpy().astype(np.float32, copy=True)


def _labels(rows: int = 8) -> Labels:
    return (np.arange(rows, dtype=np.uint8) % 2).reshape(-1, 1)


def _identity(slot: str) -> str:
    return f'{config.METHOD}/{slot}/e{config.EPOCHS}'


def test_layout_keeps_all_128_bits_in_left_then_right_halfbyte_channels() -> None:
    x = _bits(8)
    laid = model.layout(x)
    assert laid.shape == (8, 8, 16)
    assert laid.dtype == x.dtype and laid.device == x.device
    for channel in range(8):
        for position in range(16):
            source = 4 * position + channel if channel < 4 else 64 + 4 * position + channel - 4
            assert torch.equal(laid[:, channel, position], x[:, source])
    left = laid[:, :4].permute(0, 2, 1).reshape(8, 64)
    right = laid[:, 4:].permute(0, 2, 1).reshape(8, 64)
    assert torch.equal(torch.cat((left, right), dim=1), x)
    with pytest.raises(ValueError, match='128'):
        model.layout(torch.zeros(2, 127, dtype=torch.float32))
    with pytest.raises(ValueError, match='128'):
        model.layout(torch.zeros(2, dtype=torch.float32))


def test_build_is_cpu_fp32_deterministic_and_has_the_approved_geometry() -> None:
    rng = torch.random.get_rng_state()
    first = cast(Any, model.build(config.INIT_SEED))
    second = cast(Any, model.build(config.INIT_SEED))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert first is not second
    assert isinstance(first.stem[0], nn.Conv1d)
    assert first.stem[0].in_channels == 8 and first.stem[0].out_channels == 32
    assert first.stem[0].kernel_size == (1,) and first.stem[0].bias is None
    assert isinstance(first.block.conv1, nn.Conv1d)
    assert first.block.conv1.kernel_size == (3,) and first.block.conv1.padding == (1,)
    assert first.block.conv1.bias is None and first.block.conv2.bias is None
    assert sum(p.numel() for p in first.parameters()) == config.PARAMETERS == 32_817
    parameters = list(first.parameters())
    peers = list(second.parameters())
    assert [tuple(p.shape) for p in parameters] == [tuple(p.shape) for p in peers]
    assert all(p.dtype == torch.float32 and p.device.type == 'cpu' for p in parameters)
    assert all(torch.equal(p, q) and p.data_ptr() != q.data_ptr()
               for p, q in zip(parameters, peers, strict=True))
    buffers = dict(first.named_buffers())
    assert set(buffers) == {
        'stem.1.running_mean', 'stem.1.running_var', 'stem.1.num_batches_tracked',
        'block.norm1.running_mean', 'block.norm1.running_var',
        'block.norm1.num_batches_tracked', 'block.norm2.running_mean',
        'block.norm2.running_var', 'block.norm2.num_batches_tracked',
    }
    third = cast(Any, model.build(config.INIT_SEED + 1))
    assert not torch.equal(third.stem[0].weight, first.stem[0].weight)


def test_forward_uses_layout_and_the_identity_residual_short_circuit(
        monkeypatch: pytest.MonkeyPatch) -> None:
    network = cast(Any, model.build(config.INIT_SEED))
    _authorize(monkeypatch, network)
    network.eval()
    x = _bits(4)
    with torch.no_grad():
        stem = network.stem(model.layout(x))
        expected = network.head(network.block(stem).flatten(1))
        assert torch.equal(network(x), expected)
        # A zero branch leaves the identity path intact; omitting the addition
        # would return zeros here instead of the stem features.
        network.block.conv2.weight.zero_()
        network.block.norm2.bias.zero_()
        assert torch.equal(network.block(stem), stem)
        assert torch.equal(network(x), network.head(stem.flatten(1)))


def test_runtime_aliases_the_old_engine_and_binds_the_new_identity(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.direct_block.present_r3_key_control.runtime import (
        configure as old_configure,
    )
    from cipher_lab_plugins.direct_block.present_r3_predicted_window.runtime import (
        load_predictor as old_load_predictor,
    )
    from cipher_lab_plugins.direct_block.present_w3_10_pair import runtime as old_runtime

    assert runtime.configure is old_configure
    assert runtime.load_predictor is old_load_predictor
    assert runtime.device is old_runtime.device

    captured = _fake_optimizer(monkeypatch)
    arm: dict[str, object] = {}
    engine = runtime.make_engine(torch.device('cpu'), 'baseline', arm)
    assert isinstance(engine, old_runtime.ClassifierEngine)
    assert arm == {
        'parameters': config.PARAMETERS,
        'checkpoint_identity': _identity('baseline'),
        'input_bits': config.INPUT_BITS,
    }
    assert captured['options'] == config.optimizer_options()
    assert len(cast(tuple[object, ...], captured['parameters'])) == 15
    with pytest.raises(ValueError, match='slot'):
        runtime.make_engine(torch.device('cpu'), 'foreign', {})
    with pytest.raises(ValueError, match='strict checkpoint restore'):
        engine.predict(_floats(2))


def test_learned_bn_buffers_round_trip_and_are_never_changed_by_predict(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_optimizer(monkeypatch)
    slot = 'screened'
    engine = runtime.make_engine(torch.device('cpu'), slot, {})
    _authorize(monkeypatch, engine._model)
    x = _floats(8)
    backward = engine.train_forward(x)
    assert backward(_labels(8)) >= 0.
    engine.update()
    learned = {name: value.detach().clone()
               for name, value in engine._model.named_buffers()}
    initial = dict(model.build(config.INIT_SEED).named_buffers())
    assert any(not torch.equal(learned[name], initial[name]) for name in learned)
    raw = engine.dump()
    assert 0 < len(raw) <= config.CHECKPOINT_BYTES

    # The shared loader deliberately treats every buffer as fixed topology.
    # The ResNet runtime must stage only learned BN statistics before delegating.
    fresh = runtime.make_engine(torch.device('cpu'), slot, {})
    _authorize(monkeypatch, fresh._model)
    with pytest.raises(ValueError, match='fixed buffer'):
        checkpoint.restore(fresh._model, raw, identity=_identity(slot),
                           max_bytes=config.CHECKPOINT_BYTES)
    fresh.restore(raw)
    restored = dict(fresh._model.named_buffers())
    assert all(torch.equal(restored[name], value) for name, value in learned.items())

    before = {name: value.detach().clone()
              for name, value in fresh._model.state_dict().items()}
    with torch.no_grad():
        first = fresh.predict(x)
    after = fresh._model.state_dict()
    assert all(torch.equal(after[name], value) for name, value in before.items())
    assert fresh._model.training is False
    with torch.no_grad():
        second = fresh.predict(x)
    np.testing.assert_array_equal(first, second)
    assert np.isfinite(first).all()


def test_runtime_rejects_nonfinite_or_unknown_bn_state(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_optimizer(monkeypatch)
    engine = runtime.make_engine(torch.device('cpu'), 'baseline', {})
    raw = engine.dump()
    record = torch.load(BytesIO(raw), weights_only=True)
    state = record['state']
    state['block.norm1.running_mean'] = state['block.norm1.running_mean'].clone()
    state['block.norm1.running_mean'][0] = float('nan')
    tampered = BytesIO()
    torch.save(record, tampered)
    with pytest.raises(ValueError, match='tensor'):
        engine.restore(tampered.getvalue())

    record = torch.load(BytesIO(raw), weights_only=True)
    record['state']['foreign'] = torch.zeros(1)
    tampered = BytesIO()
    torch.save(record, tampered)
    with pytest.raises(ValueError, match='keys'):
        engine.restore(tampered.getvalue())

    expected = torch.load(BytesIO(raw), weights_only=True)['state']
    engine.restore(raw)
    assert all(torch.equal(value, expected[name])
               for name, value in engine._model.state_dict().items())


def test_runtime_rejects_negative_bn_statistics_and_rolls_back_every_staged_buffer(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_optimizer(monkeypatch)
    slot = 'baseline'
    trained = runtime.make_engine(torch.device('cpu'), slot, {})
    with torch.no_grad():
        for name, buffer in trained._model.named_buffers():
            buffer.fill_(5 if name.endswith('num_batches_tracked') else 2.5)
    raw = trained.dump()
    learned = {name: value.detach().clone()
               for name, value in trained._model.state_dict().items()}

    # The negative statistic is the final staged buffer, so a loader that copied
    # while validating would already have written every earlier BN buffer.
    cases = (
        ('block.norm2.running_var', -1e-6, 'batch norm'),
        ('block.norm2.num_batches_tracked', -1, 'batch norm'),
        # A defect outside the staged tensors must still undo the staged copies.
        ('head.0.weight', float('nan'), 'tensor'),
    )
    for name, bad, message in cases:
        fresh = runtime.make_engine(torch.device('cpu'), slot, {})
        before = {key: value.detach().clone()
                  for key, value in fresh._model.state_dict().items()}
        versions = {key: value._version for key, value in fresh._model.state_dict().items()}
        assert not torch.equal(before['stem.1.running_mean'],
                              learned['stem.1.running_mean'])
        record = torch.load(BytesIO(raw), weights_only=True)
        tensor = record['state'][name].clone()
        tensor.reshape(-1)[0] = bad
        record['state'][name] = tensor
        archive = BytesIO()
        torch.save(record, archive)
        with pytest.raises(ValueError, match=message):
            fresh.restore(archive.getvalue())
        after = fresh._model.state_dict()
        assert all(torch.equal(after[key], value) for key, value in before.items()), name
        if message == 'batch norm':
            assert {key: value._version for key, value in after.items()} == versions
        assert fresh._restored is False
        with pytest.raises(ValueError, match='strict checkpoint restore'):
            fresh.predict(_floats(2))
        # A rejected archive leaves the engine able to admit the real one.
        fresh.restore(raw)
        assert all(torch.equal(value, learned[key])
                   for key, value in fresh._model.state_dict().items())
