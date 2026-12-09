"""CPU-only synthetic checks for the fixed WordResNet runtime and archive."""
from __future__ import annotations

from collections.abc import Iterable
from hashlib import sha256
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import cast

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cross_structure_state_pair import config
from cipher_lab_plugins.direct_block.cube_compare.engine import TorchEngine
from cipher_lab_plugins.direct_block.fit import Floats
from torch import Tensor, nn

_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN = 'cipher_lab_plugins.direct_block.cross_structure_state_pair.runtime'
_MODEL = 'src/cipher_lab/models/dedicated/speck_resnet.py'
_IDENTITY = 'direct-block-cross-structure-state-pair-v1/simon-c7/e20'


def _runtime() -> ModuleType:
    assert (_ROOT / 'plugins' / _PLUGIN.replace('.', '/')).with_suffix('.py').is_file()
    return import_module(_PLUGIN)


class _Optimizer:
    def __init__(self, params: Iterable[nn.Parameter], options: dict[str, object]) -> None:
        self.params = tuple(params)
        self.options = options
        self.state = {'sentinel': object()}


@pytest.fixture
def optimizers(monkeypatch: pytest.MonkeyPatch) -> list[_Optimizer]:
    created: list[_Optimizer] = []

    def fake(params: Iterable[nn.Parameter], **options: object) -> _Optimizer:
        created.append(_Optimizer(params, options))
        return created[-1]

    monkeypatch.setattr(torch.optim, 'RMSprop', fake)
    return created


def _engine(slot: str = 'simon-c7', arm: dict[str, object] | None = None) -> TorchEngine:
    return cast(TorchEngine, _runtime().make_engine(torch.device('cpu'), slot,
                                                   {} if arm is None else arm))


def _archive(identity: str, state: object, **extra: object) -> bytes:
    result = BytesIO()
    torch.save({'identity': identity, 'state': state, **extra}, result)
    return result.getvalue()


def _finalize_bn_counts(state: dict[str, Tensor]) -> None:
    # Stand in for the completed TRAIN forwards without running the model.
    for name, value in state.items():
        if name.endswith('.num_batches_tracked'):
            value.fill_(config.steps_per_fit())


def _assert_weights(model: nn.Module, expected: dict[str, Tensor]) -> None:
    state = model.state_dict()
    assert state.keys() == expected.keys()
    for name, value in state.items():
        assert torch.equal(value, expected[name]), name


def test_model_source_is_the_exact_historical_blob() -> None:
    source = _ROOT / _MODEL
    assert source.is_file(), 'historical WordResNet module is missing'
    assert sha256(source.read_bytes()).hexdigest() == (
        '63bc44e616c5b0a014d8ee41502b251d6a16a04dae980b1de5b1d9530cd4abe4'
    )


def test_runtime_reuses_r10_settings_without_probing_gpu() -> None:
    runtime = _runtime()
    r10 = import_module('cipher_lab_plugins.direct_block.present_r3_state_pair_r10.runtime')
    assert runtime.configure is r10.configure
    assert runtime.device() == r10.device() == torch.device('cuda:0')


def test_seed_graph_optimizer_and_slot_identity(optimizers: list[_Optimizer]) -> None:
    arm: dict[str, object] = {}
    before_rng = torch.random.get_rng_state()
    first = _engine(arm=arm)
    second = _engine('simon-c10')
    assert torch.equal(before_rng, torch.random.get_rng_state())
    assert first._model is not second._model
    assert first._identity == _IDENTITY and second._identity.endswith('/simon-c10/e20')
    assert arm['checkpoint_identity'] == _IDENTITY
    assert arm['input_bits'] == 128
    assert arm['parameters'] == 85_025
    assert len(optimizers) == 2
    assert optimizers[0].options == config.optimizer_options()
    assert all(a is b for a, b in zip(optimizers[0].params, first._model.parameters(), strict=True))
    assert all(p.requires_grad and p.device.type == 'cpu' and p.dtype == torch.float32
               for p in first._model.parameters())
    model = import_module('cipher_lab.models.dedicated.speck_resnet')
    assert type(first._model) is model.WordResNet and first._model.block_words == 2
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(73)
        expected = model.WordResNet(block_words=2).state_dict()
    _assert_weights(first._model, expected)
    _assert_weights(second._model, expected)
    assert first._clip is None
    with pytest.raises(ValueError, match='slot'):
        _engine('simon-c8')
    assert len(optimizers) == 2


def test_non_fp32_default_cannot_change_the_seeded_initialization(
    optimizers: list[_Optimizer], monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, 'get_default_dtype', lambda: torch.float64)
    with pytest.raises(ValueError, match='FP32'):
        _engine()
    assert not optimizers


def test_raw_input_and_inference_gate(optimizers: list[_Optimizer],
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine()
    data = np.arange(256, dtype=np.float32).reshape(2, 128)
    words = engine._input(data)
    assert words.shape == (2, 1, 2, 64) and words.dtype == torch.float32
    assert torch.equal(words.flatten(1), torch.from_numpy(data))
    for bad in (data[:, :127], data.astype(np.float64), data.reshape(2, 2, 64), data[:0]):
        with pytest.raises(ValueError, match='FP32'):
            engine._input(cast(Floats, bad))  # Wrong dtype is intentional.
    with pytest.raises(ValueError, match='restore'):
        engine.predict(data)
    _finalize_bn_counts(engine._model.state_dict())
    engine.restore(engine.dump())

    def inert_forward(bits: Tensor) -> Tensor:
        assert not engine._model.training and not torch.is_grad_enabled()
        assert torch.equal(bits, words)
        return torch.tensor([[-2.0], [3.0]], dtype=torch.float32)

    monkeypatch.setattr(engine._model, 'forward', inert_forward)
    logits = engine.predict(data)
    assert logits.shape == (2, 1) and logits.dtype == np.float32
    assert logits.tolist() == [[-2.0], [3.0]]
    assert not optimizers[0].state


def test_archive_restores_all_bn_buffers_and_freezes_fresh_engine(
    optimizers: list[_Optimizer],
) -> None:
    sender, receiver = _engine(), _engine()
    with torch.no_grad():
        for name, value in sender._model.named_buffers():
            if name.endswith('.running_mean'):
                value.fill_(-0.3)
            elif name.endswith('.running_var'):
                value.fill_(0.8)
        for param in sender._model.parameters():
            param.fill_(0.123)
    expected = dict(sender._model.state_dict())
    _finalize_bn_counts(expected)
    assert len(list(sender._model.buffers())) == 24
    receiver.restore(sender.dump())
    _assert_weights(receiver._model, expected)
    assert not receiver._model.training and not optimizers[1].state
    assert all(not param.requires_grad and param.grad is None
               for param in receiver._model.parameters())


@pytest.mark.parametrize('count_delta', [None, -1, 1], ids=['zero', 'short', 'extra'])
def test_incorrect_bn_batch_count_rejects_archive_before_mutation(
    optimizers: list[_Optimizer], count_delta: int | None,
) -> None:
    engine = _engine()
    live = engine._model.state_dict()
    original = {name: value.clone() for name, value in live.items()}
    versions = {name: value._version for name, value in live.items()}
    saved = {name: value.clone() for name, value in live.items()}
    _finalize_bn_counts(saved)
    saved['stem.1.running_mean'].fill_(5.)
    wrong_count = 0 if count_delta is None else config.steps_per_fit() + count_delta
    saved['head.1.num_batches_tracked'].fill_(wrong_count)
    optimizer_before = optimizers[0].state.copy()

    with pytest.raises(ValueError, match='batch norm'):
        engine.restore(_archive(_IDENTITY, saved))

    _assert_weights(engine._model, original)
    assert {name: value._version for name, value in live.items()} == versions
    assert engine._model.training and optimizers[0].state == optimizer_before


def test_malformed_archives_fail_before_even_one_model_write(
    optimizers: list[_Optimizer], monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine()
    state = {name: value.clone() for name, value in engine._model.state_dict().items()}
    archive_state = {name: value.clone() for name, value in state.items()}
    _finalize_bn_counts(archive_state)
    # The earlier state is valid but different. A later invalid tensor must fail
    # before any copies, including BN copies that could otherwise be rolled back.
    archive_state['stem.1.running_mean'].fill_(5.)
    variance = 'head.1.running_var'
    count = 'head.1.num_batches_tracked'
    last_weight = 'head.3.weight'
    cases = [
        (b'', 'size'),
        (b'invalid archive', 'archive'),
        (_archive('direct-block-cross-structure-state-pair-v1/simon-c10/e20', archive_state),
         'identity'),
        (_archive('direct-block-cross-structure-state-pair-v1/skinny-c7/e20', archive_state),
         'identity'),
        (_archive(_IDENTITY, archive_state, epoch=20), 'identity'),
        (_archive(_IDENTITY, {k: v for k, v in archive_state.items() if k != count}), 'keys'),
        (_archive(_IDENTITY, {**archive_state, 'extra': torch.zeros(1)}), 'keys'),
        (_archive(_IDENTITY, {**archive_state, last_weight: torch.zeros(2, 64)}), 'tensor'),
        (_archive(_IDENTITY, {**archive_state, last_weight: state[last_weight].double()}),
         'tensor'),
        (_archive(_IDENTITY, {**archive_state, last_weight: state[last_weight].to_sparse()}),
         'tensor'),
        (_archive(_IDENTITY, {**archive_state, last_weight: 'bogus'}), 'tensor'),
        (_archive(_IDENTITY, {**archive_state, last_weight: torch.full((1, 64), float('nan'))}),
         'tensor'),
        (_archive(_IDENTITY, {**archive_state, variance: torch.full((64,), float('inf'))}),
         'tensor'),
        (_archive(_IDENTITY, {**archive_state, variance: torch.full((64,), -1.)}), 'batch norm'),
        (_archive(_IDENTITY, {**archive_state, count: torch.tensor(-1)}), 'batch norm'),
    ]
    parameters = list(engine._model.parameters())
    parameters[0].grad = torch.ones_like(parameters[0])
    states = list(engine._model.state_dict().values())
    versions = [value._version for value in states]
    optimizer_before = optimizers[0].state.copy()
    for raw, match in cases:
        with pytest.raises(ValueError, match=match):
            engine.restore(raw)
        _assert_weights(engine._model, state)
        assert [value._version for value in states] == versions
        assert engine._model.training and all(param.requires_grad for param in parameters)
        assert parameters[0].grad is not None and bool((parameters[0].grad == 1).all())
        assert optimizers[0].state == optimizer_before
    with pytest.raises(ValueError, match='restore'):
        engine.predict(np.zeros((1, 128), dtype=np.float32))

    raw = _archive(_IDENTITY, archive_state)
    monkeypatch.setattr(engine, '_checkpoint_bytes', len(raw) - 1)
    with pytest.raises(ValueError, match='size'):
        engine.restore(raw)
    _assert_weights(engine._model, state)
    assert [value._version for value in states] == versions
