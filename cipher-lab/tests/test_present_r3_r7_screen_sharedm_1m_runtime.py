"""Synthetic CPU checks for the flat-batch adapter and model-only checkpoint."""
from __future__ import annotations

from collections.abc import Iterable
from io import BytesIO
from types import MethodType
from typing import cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.fit import Floats
from cipher_lab_plugins.direct_block.present_r3_key_control.runtime import configure
from cipher_lab_plugins.direct_block.present_r3_predicted_window.runtime import load_predictor
from cipher_lab_plugins.direct_block.present_r3_r7_screen_sharedm_1m import config, runtime
from cipher_lab_plugins.direct_block.present_w3_10_pair import runtime as old_runtime
from cipher_lab_plugins.innovation1.present_card_fresh import config as card_config
from cipher_lab_plugins.innovation1.present_card_fresh import model as card_model
from torch import Tensor, nn
from torch.nn import functional as F

from cipher_lab.representations.tasks import public_features

_METHOD = 'direct-block-present80-r3-r7-screen-sharedm-1m-v1'
_TOTAL, _TRAINABLE = 1_087_509, 1_087_234
_ROUTER = 'pair.shared.router.'
_MODULE_CALL = nn.Module._call_impl
_LAYER_FORWARDS = [(cls, cls.forward) for cls in (nn.Conv1d, nn.GroupNorm, nn.Linear)]
_FUNCTIONALS = [(name, getattr(F, name)) for name in ('conv1d', 'group_norm', 'linear')]


class _Optimizer:
    def __init__(self, parameters: Iterable[nn.Parameter], **options: object) -> None:
        self.parameters = tuple(parameters)
        self.options = options
        self.state: dict[object, object] = {}

    def zero_grad(self, *, set_to_none: bool) -> None:
        assert set_to_none


@pytest.fixture
def optimizers(monkeypatch: pytest.MonkeyPatch) -> list[_Optimizer]:
    captured: list[_Optimizer] = []

    def fake(parameters: Iterable[nn.Parameter], **options: object) -> _Optimizer:
        optimizer = _Optimizer(parameters, **options)
        captured.append(optimizer)
        return optimizer

    monkeypatch.setattr(torch.optim, 'RMSprop', fake)
    return captured


def _engine(slot: str = 'baseline') -> runtime.ClassifierEngine:
    return runtime.make_engine(torch.device('cpu'), slot, {})


def _bits(rows: int) -> Tensor:
    # The first seven rows together encode the column index, including the half boundary.
    shifts = torch.arange(rows).remainder(7).reshape(-1, 1)
    return ((torch.arange(128) >> shifts) & 1).float()


def test_public_builder_keeps_historical_seed_and_isolates_override() -> None:
    rng = torch.random.get_rng_state()
    original = card_model.build()
    default = card_model.build(seed=card_config.INIT_SEED)
    overridden = card_model.build(seed=73)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert all(torch.equal(t, default.state_dict()[name])
               for name, t in original.state_dict().items())
    assert not torch.equal(next(original.parameters()), next(overridden.parameters()))
    assert card_model.geometry(original) == card_model.geometry(overridden)


def test_runtime_binds_fresh_matched_arms_and_only_trainable_optimizer_tensors(
        optimizers: list[_Optimizer], monkeypatch: pytest.MonkeyPatch) -> None:
    assert runtime.configure is configure
    assert runtime.device is old_runtime.device
    assert runtime.load_predictor is load_predictor
    built: list[card_model.Classifier] = []
    build = card_model.build

    def record_build(*, seed: int) -> card_model.Classifier:
        assert seed == 73
        card = build(seed=seed)
        built.append(card)
        return card

    monkeypatch.setattr(card_model, 'build', record_build)
    for slot in ('baseline', 'screened'):
        arm: dict[str, object] = {}
        engine = runtime.make_engine(torch.device('cpu'), slot, arm)
        assert isinstance(engine, old_runtime.ClassifierEngine)
        assert arm == {
            'parameters': _TOTAL, 'trainable_parameters': _TRAINABLE, 'input_bits': 128,
            'checkpoint_identity': f'{_METHOD}/{slot}/e20',
        }
        net = built[-1]
        assert sum(p.numel() for p in net.parameters()) == _TOTAL
        assert all(p.dtype == torch.float32 and p.device.type == 'cpu' for p in net.parameters())
        assert all(p.requires_grad == (not name.startswith(_ROUTER))
                   for name, p in net.named_parameters())
        assert tuple(map(id, optimizers[-1].parameters)) == tuple(
            id(p) for p in net.parameters() if p.requires_grad)
        assert sum(p.numel() for p in optimizers[-1].parameters) == _TRAINABLE
        assert optimizers[-1].options == config.optimizer_options()
    for a, b in zip(built[0].parameters(), built[1].parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()

    with pytest.raises(ValueError, match='slot'):
        _engine('unknown')
    monkeypatch.setattr(config, 'INPUT_BITS', 127)
    with pytest.raises(ValueError, match='input'):
        _engine()
    monkeypatch.setattr(config, 'INPUT_BITS', 128)
    monkeypatch.setattr(config, 'PARAMETERS', _TOTAL + 1)
    with pytest.raises(ValueError, match='parameter'):
        _engine()
    monkeypatch.setattr(config, 'PARAMETERS', _TOTAL)

    def wrong_freeze(*, seed: int) -> card_model.Classifier:
        return build(seed=seed).requires_grad_(True)

    monkeypatch.setattr(card_model, 'build', wrong_freeze)
    with pytest.raises(ValueError, match='trainable'):
        _engine()
    assert len(optimizers) == 2


def test_lossless_production_shape_and_32_row_tail(
        optimizers: list[_Optimizer], monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine()
    net = cast(card_model.Classifier, engine._model)
    # Spy at Card's public entry point for the production shape. Its numerical
    # path is exercised on a small synthetic tail separately.
    received: list[Tensor] = []

    def forward(bits: Tensor) -> Tensor:
        received.append(bits)
        return bits[:, 0, 0, :1]

    monkeypatch.setattr(net, 'forward', forward)
    batch = config.BATCH_SIZE
    tail = config.SPLIT_ROWS['train'] % batch
    assert (batch, tail) == (256, 32)
    for rows in (batch, tail):
        x = _bits(rows)
        assert callable(engine.train_forward(x.numpy()))
        laid = received[-1]
        assert laid.shape == (rows, 1, 2, 64)
        assert laid.dtype == torch.float32 and laid.device.type == 'cpu'
        assert torch.equal(laid[:, 0, 0], x[:, :64])
        assert torch.equal(laid[:, 0, 1], x[:, 64:])
    for invalid in (np.zeros((4, 129), dtype=np.float32), np.zeros((4, 128), dtype=np.float64)):
        with pytest.raises(ValueError, match='FP32'):
            engine.train_forward(cast(Floats, invalid))
    assert len(received) == 2


def test_restored_card_is_pair_local_on_synthetic_tail(
        optimizers: list[_Optimizer], monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine()
    engine.restore(engine.dump())
    net = cast(card_model.Classifier, engine._model)
    shared = net.pair.shared
    # Restore only the numerical operations needed for this synthetic forward.
    for name, original_function in _FUNCTIONALS:
        monkeypatch.setattr(F, name, original_function)
    for module in net.modules():
        if type(module).__module__.startswith('torch.nn.'):
            monkeypatch.setattr(module, '_call_impl', MethodType(_MODULE_CALL, module))
        for cls, original in _LAYER_FORWARDS:
            if type(module) is cls:
                monkeypatch.setattr(module, 'forward', MethodType(original, module))

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail('Card must use its fixed route and pair-local readout')

    monkeypatch.setattr(shared.router, 'forward', unexpected)
    monkeypatch.setattr(shared.readout, 'forward', unexpected)
    monkeypatch.setattr(shared.stems['local'], 'forward', unexpected)
    x = _bits(32)
    permutation = torch.arange(32).roll(5)
    tail = engine.predict(x.numpy())
    assert tail.shape == (32, 1) and tail.dtype == np.float32 and np.isfinite(tail).all()
    assert np.unique(tail).size > 1
    np.testing.assert_allclose(engine.predict(x[permutation].numpy()), tail[permutation.numpy()],
                               rtol=1e-5, atol=1e-5)
    for start in (0, 4):
        changed_neighbors = 1 - x[start:start + 4]
        changed_neighbors[1] = x[start + 1]
        np.testing.assert_allclose(engine.predict(changed_neighbors.numpy())[1], tail[start + 1],
                                   rtol=1e-5, atol=1e-5)
    for invalid in (x[:0], x[:3], x + 2, x + float('nan')):
        with pytest.raises(ValueError, match='CARD_INPUT_BITS'):
            engine.predict(invalid.numpy())


def _archive(record: dict[str, object]) -> bytes:
    target = BytesIO()
    torch.save(record, target)
    return target.getvalue()


def test_strict_model_only_checkpoint_and_evaluation_restore(
        optimizers: list[_Optimizer], monkeypatch: pytest.MonkeyPatch) -> None:
    source = _engine()
    target = _engine()
    x = _bits(4).numpy()
    with pytest.raises(ValueError, match='restore'):
        target.predict(x)
    target_state = target._model.state_dict()
    learned = next(name for name, p in source._model.named_parameters() if p.requires_grad)
    with torch.no_grad():
        source._model.get_parameter(learned).add_(1)
    raw = source.dump()
    assert 4 * _TOTAL < len(raw) <= config.CHECKPOINT_BYTES
    record = cast(dict[str, object], torch.load(BytesIO(raw), weights_only=True))
    assert record.keys() == {'identity', 'state'}
    assert record['identity'] == f'{_METHOD}/baseline/e20'
    values = cast(dict[str, Tensor], record['state'])
    assert values.keys() == target_state.keys()
    assert values['public'].tolist() == pytest.approx(public_features('PRESENT'))
    assert set(dict(target._model.named_buffers())) == {
        'public', 'pair.skinny_column', *(f'pair.shared.stems.{kind}.indices'
                                          for kind in ('local', 'nibble', 'word')),
    }
    for name, value in target._model.named_buffers():
        assert torch.equal(values[name], value)

    nonfinite = values[learned].clone()
    nonfinite.fill_(float('nan'))
    router = next(name for name in values if name.startswith(_ROUTER))
    deltas = [(name, values[name] + 1) for name, _ in target._model.named_buffers()]
    deltas += [(router, values[router] + 1), (learned, nonfinite),
               (learned, values[learned].double()), (learned, values[learned].flatten())]
    before = target_state[learned].clone()
    for name, altered in deltas:
        with pytest.raises(ValueError, match='checkpoint'):
            target.restore(_archive({**record, 'state': {**values, name: altered}}))
        assert torch.equal(target_state[learned], before)
    missing_router = {k: v for k, v in values.items() if k != router}
    with pytest.raises(ValueError, match='keys'):
        target.restore(_archive({**record, 'state': missing_router}))
    with pytest.raises(ValueError, match='identity'):
        _engine('screened').restore(raw)
    with pytest.raises(ValueError, match='identity'):
        target.restore(_archive({**record, 'identity': f'{_METHOD}/baseline/e19'}))
    with pytest.raises(ValueError, match='archive'):
        target.restore(b'invalid')
    with pytest.raises(ValueError, match='restore'):
        target.predict(x)

    with monkeypatch.context() as limited:
        limited.setattr(config, 'CHECKPOINT_BYTES', len(raw) - 1)
        small = _engine()
        with pytest.raises(ValueError, match='size'):
            small.restore(raw)
        with pytest.raises(ValueError, match='size'):
            small.dump()

    optimizers[1].state['synthetic'] = object()
    target.restore(raw)
    assert not optimizers[1].state
    assert all(not module.training for module in target._model.modules())
    assert all(not p.requires_grad and p.grad is None for p in target._model.parameters())
    for name, value in target_state.items():
        assert torch.equal(value, values[name])
