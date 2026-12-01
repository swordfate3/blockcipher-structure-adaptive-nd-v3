from __future__ import annotations

from collections.abc import Callable
from typing import NoReturn

import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import config
from cipher_lab_plugins.direct_block.cube_compare.engine import TorchEngine
from torch import Tensor, nn
from torch.nn import functional as F

from cipher_lab.ciphers import present, simeck, simon, skinny, speck, speck_tensor

CPU = torch.device('cpu')
MIB = 2**20


@pytest.fixture(autouse=True)
def default_science_poison(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permit CPU forward and optimizer construction on this file's artificial inputs."""
    def block(operation: str) -> Callable[..., NoReturn]:
        # Torch's optimizer bootstrap classifies patched callables by identity.
        def forbidden(*args: object, **kwargs: object) -> NoReturn:
            pytest.fail(f'unexpected call to {operation} in a CPU forward-only test')

        return forbidden

    for owner, names in (
        (present, ('encrypt_many',)), (simeck, ('encrypt_many',)),
        (simon, ('encrypt_many', 'encrypt_batch')), (skinny, ('encrypt_many',)),
        (speck, ('encrypt_scalar',)), (speck_tensor, ('encrypt_tensor',)),
        (torch.cuda, ('is_available', '_lazy_init', 'synchronize')),
        (Tensor, ('backward',)), (torch.autograd, ('backward', 'grad')),
        (torch.optim.Adam, ('step', 'zero_grad')),
        (torch.optim.RMSprop, ('step', 'zero_grad')),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, block(name))


def test_native_seeded_fp32_initialization() -> None:
    from cipher_lab_plugins.direct_block.present_kimura.model import build

    dtype = torch.get_default_dtype()
    rng = torch.random.get_rng_state()
    try:
        torch.set_default_dtype(torch.float64)
        model = build(71, layers=3, width=8)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(dtype)
    assert torch.equal(torch.random.get_rng_state(), rng)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(71)
        lstm = nn.LSTM(4, 8, num_layers=3, batch_first=True, device=CPU, dtype=torch.float32)
        head = nn.Linear(8, 64, device=CPU, dtype=torch.float32)
    for actual, reference in zip(model.parameters(), (*lstm.parameters(), *head.parameters()),
                                 strict=True):
        assert actual.device == CPU and actual.dtype == torch.float32
        assert torch.equal(actual, reference)


def test_forward_uses_contiguous_msb0_nibbles_and_top_final_state() -> None:
    from cipher_lab_plugins.direct_block.present_kimura.model import build

    model = build(71, layers=3, width=8).eval()
    lstm, head = model.lstm, model.head
    assert isinstance(lstm, nn.LSTM) and isinstance(head, nn.Linear)
    bits = ((torch.arange(64) >> torch.arange(6)[:, None]) & 1).to(torch.float32)
    states: list[Tensor] = []

    def check_nibbles(_module: nn.Module, args: tuple[Tensor],
                      result: tuple[Tensor, tuple[Tensor, Tensor]]) -> None:
        (seq,) = args
        assert seq.shape == (6, 16, 4) and seq.dtype == torch.float32
        for nibble in range(16):
            assert torch.equal(seq[:, nibble], bits[:, 4 * nibble:4 * nibble + 4])
        states.append(result[1][0][-1])

    def check_head(_module: nn.Module, args: tuple[Tensor]) -> None:
        assert torch.equal(args[0], states.pop())

    lstm.register_forward_hook(check_nibbles)
    head.register_forward_pre_hook(check_head)
    with torch.inference_mode():
        logits = model(bits)
        assert logits.shape == (6, 64) and logits.dtype == torch.float32
        assert torch.equal(logits, model(bits))
    assert not states


@pytest.mark.parametrize(('layers', 'width', 'name', 'lr'), [
    (5, 400, 'Adam', .001),
    (6, 300, 'RMSprop', .001),
    (4, 300, 'adam', .01),
])
def test_round_shapes_and_optimizer_defaults(layers: int, width: int, name: str, lr: float) -> None:
    from cipher_lab_plugins.direct_block.present_kimura.model import make_engine

    engine = make_engine(71, layers=layers, width=width, optimizer=name, lr=lr,
                         device=CPU, identity='structure')
    lstm, head = engine._model.lstm, engine._model.head
    assert type(lstm) is nn.LSTM and type(head) is nn.Linear
    assert (lstm.input_size, lstm.hidden_size, lstm.num_layers) == (4, width, layers)
    assert lstm.batch_first and lstm.bias and not lstm.bidirectional
    assert lstm.dropout == lstm.proj_size == 0
    assert (head.in_features, head.out_features) == (width, 64) and head.bias is not None
    assert not list(engine._model.buffers())
    optimizer = engine._optimizer
    if name.lower() == 'adam':
        assert type(optimizer) is torch.optim.Adam
        assert optimizer.defaults['betas'] == (.9, .999)
    else:
        assert type(optimizer) is torch.optim.RMSprop
        assert optimizer.defaults['alpha'] == .9 and optimizer.defaults['momentum'] == 0.
        assert optimizer.defaults['centered'] is False
    assert (optimizer.defaults['lr'], optimizer.defaults['eps'],
            optimizer.defaults['weight_decay']) == (lr, 1e-7, 0.)
    assert not optimizer.state


@pytest.mark.parametrize('legacy', [False, True])
def test_dense_bce_and_legacy_clipping(monkeypatch: pytest.MonkeyPatch, legacy: bool) -> None:
    from cipher_lab_plugins.direct_block.present_kimura.model import make_engine

    if legacy:
        width = config.WIDTH
        engine = TorchEngine(nn.Linear(width, width, device=CPU, dtype=torch.float32),
                             CPU, identity='legacy')
        optimizer = engine._optimizer
        assert type(optimizer) is torch.optim.Adam
        expected_defaults = dict(lr=config.LR, betas=config.BETAS, eps=config.EPS,
                                 weight_decay=config.WEIGHT_DECAY, foreach=False, fused=False)
        assert all(optimizer.defaults[key] == value for key, value in expected_defaults.items())
    else:
        width = 64
        engine = make_engine(71, layers=2, width=8, optimizer='adam', lr=.001,
                             device=CPU, identity='kimura')
    inputs = np.zeros((2, width), dtype=np.float32)
    labels = (np.arange(2 * width).reshape(2, width) % 3 == 0).astype(np.uint8)
    events: list[str] = []
    native_bce = F.binary_cross_entropy_with_logits

    class ManualLoss:
        def __init__(self, loss: Tensor) -> None:
            self.loss = loss

        def detach(self) -> Tensor:
            return self.loss.detach()

        def isfinite(self) -> Tensor:
            return self.loss.isfinite()

        def backward(self) -> None:
            events.append('backward stub')

    def zero_grad(*, set_to_none: bool) -> None:
        assert set_to_none
        events.append('zero_grad stub')

    def bce(logits: Tensor, targets: Tensor) -> ManualLoss:
        assert logits.dtype == targets.dtype == torch.float32 and not logits.requires_grad
        assert logits.shape == targets.shape == (2, width)
        np.testing.assert_array_equal(targets.numpy(), labels)
        events.append('dense BCE')
        return ManualLoss(native_bce(logits, targets))

    def clip(_params: object, limit: float, *, error_if_nonfinite: bool) -> None:
        assert limit == config.CLIP and error_if_nonfinite
        events.append('clip stub')

    monkeypatch.setattr(engine._optimizer, 'zero_grad', zero_grad)
    monkeypatch.setattr(F, 'binary_cross_entropy_with_logits', bce)
    monkeypatch.setattr(nn.utils, 'clip_grad_norm_', clip)
    with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
        value = engine.train_forward(inputs)(labels)
    assert np.isfinite(value) and value > 0
    expected = ['zero_grad stub', 'dense BCE', 'backward stub']
    if legacy:
        expected.append('clip stub')
    assert events == expected


def test_full_r1_checkpoint_roundtrip_with_32_mib_budget() -> None:
    from cipher_lab_plugins.direct_block.present_kimura.model import make_engine

    def make(seed: int, identity: str = 'r1', **budget: int) -> TorchEngine:
        return make_engine(seed, layers=5, width=400, optimizer='adam', lr=.001,
                           device=CPU, identity=identity, **budget)

    first = make(71)
    raw = first.dump()
    assert 16 * MIB < len(raw) <= 32 * MIB
    assert not first._optimizer.state
    legacy_budget = TorchEngine(first._model, CPU, width=64, identity='r1')
    with pytest.raises(ValueError, match='checkpoint size'):
        legacy_budget.dump()
    with pytest.raises(ValueError, match='checkpoint size'):
        legacy_budget.restore(raw)
    other = make(72, checkpoint_bytes=32 * MIB)
    inputs = (np.arange(64)[None, :] % 3 == 0).astype(np.float32)
    logits = first.predict(inputs)
    assert logits.shape == (1, 64) and logits.dtype == np.float32
    assert not np.array_equal(other.predict(inputs), logits)
    other.restore(raw)
    for name, value in first._model.state_dict().items():
        assert torch.equal(value, other._model.state_dict()[name])
    np.testing.assert_array_equal(other.predict(inputs), logits)
    assert not other._optimizer.state


def test_checkpoint_override_keeps_size_and_identity_checks() -> None:
    from cipher_lab_plugins.direct_block.present_kimura.model import make_engine

    def make(identity: str, **budget: int) -> TorchEngine:
        return make_engine(71, layers=2, width=8, optimizer='rmsprop', lr=.001,
                           device=CPU, identity=identity, **budget)

    raw = make('r1').dump()
    with pytest.raises(ValueError, match='checkpoint identity'):
        make('r3').restore(raw)
    bounded = make('r1', checkpoint_bytes=len(raw) - 1)
    with pytest.raises(ValueError, match='checkpoint size'):
        bounded.dump()
    with pytest.raises(ValueError, match='checkpoint size'):
        bounded.restore(raw)
