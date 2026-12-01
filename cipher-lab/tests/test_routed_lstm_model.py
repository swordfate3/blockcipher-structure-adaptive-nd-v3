from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from typing import NoReturn

import pytest
import torch
from cipher_lab_plugins.direct_block.present_kimura.model import build as build_kimura
from cipher_lab_plugins.direct_block.routed_lstm.geometry import wiring_indices, wiring_sha
from cipher_lab_plugins.direct_block.routed_lstm.model import build
from torch import Tensor, nn

from cipher_lab.ciphers import present, simon

_ARMS = ('routed', 'scrambled')
_DIGESTS = {
    'present': (
        '2836fd50e39ad2f2a20e7776fd23a5803a7f28a2fed8d9f5274519fea6fe934b',
        'f568748cd2b4b9747e251cface89416a6cebbd971ce30c2a3ad95d9f6a919884',
    ),
    'simon': (
        '0b90eda44043520b1afdf60095f32b9a6c1b21b043a7f23338ba87f62bd58ca5',
        'bc18f5bf3b2e77434858fa6ecd71763ab42434c6ea000194ae6315f85e808eac',
    ),
}


@pytest.fixture(autouse=True)
def default_science_poison(monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow CPU autograd on artificial fixtures while barring cipher and optimizer calls."""
    def block(operation: str) -> Callable[..., NoReturn]:
        def forbidden(*args: object, **kwargs: object) -> NoReturn:
            pytest.fail(f'unexpected {operation} in an artificial model fixture')

        return forbidden

    for owner, names in (
        (present, ('encrypt_many',)),
        (simon, ('encrypt_many', 'encrypt_batch')),
        (torch.cuda, ('is_available', 'init', '_lazy_init')),
        (torch.optim.RMSprop, ('__init__', 'step')),
        (torch.optim.Adam, ('__init__', 'step')),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, block(name))


def _scalar_tables(cipher: str) -> tuple[tuple[int, ...], ...]:
    if cipher == 'present':
        gather = [0] * 64
        for source in range(64):
            token, lane = divmod(source, 4)
            row, col = divmod(token, 4)
            gather[(lane * 4 + row) * 4 + col] = source
        return (tuple(gather),)
    # Read the scalar rotations from the source side by sending each position left.
    rows = []
    for k in (1, 8, 2):
        gather = [0] * 16
        for source in range(16):
            gather[(source - k) % 16] = source
        rows.append(tuple(gather))
    return tuple(rows)


@pytest.mark.parametrize('cipher', ['present', 'simon'])
def test_geometry_and_fixed_conjugate(cipher: str) -> None:
    assert wiring_sha(cipher, 'baseline') is None
    assert wiring_indices(cipher, 'baseline') == ()
    routed, scrambled = (wiring_indices(cipher, arm) for arm in _ARMS)
    assert routed == _scalar_tables(cipher)
    size = len(routed[0])
    domain = f'routed-lstm-v1/{cipher}/'.encode('ascii')
    rename = sorted(range(size), key=lambda i: sha256(domain + bytes([i])).digest())
    assert len(routed) == len(scrambled)
    for standard, sham in zip(routed, scrambled, strict=True):
        assert standard != sham
        assert sorted(sham) == list(range(size))
        for dest, source in enumerate(standard):
            assert sham[rename[dest]] == rename[source]
    for arm, table, fixed in zip(_ARMS, (routed, scrambled), _DIGESTS[cipher], strict=True):
        assert sha256(b''.join(bytes(row) for row in table)).hexdigest() == fixed
        assert wiring_sha(cipher, arm) == fixed


@pytest.mark.parametrize(('cipher', 'arm'), [('present', 'sham'), ('simeck', 'baseline')])
def test_reject_unknown_choice(cipher: str, arm: str) -> None:
    with pytest.raises(ValueError):
        wiring_sha(cipher, arm)
    with pytest.raises(ValueError):
        build(cipher, arm, seed=71)


@pytest.mark.parametrize('cipher', ['present', 'simon'])
@pytest.mark.parametrize('arm', _ARMS)
def test_both_bridges_route_noncontiguous_features(cipher: str, arm: str) -> None:
    model = build(cipher, arm, seed=71)
    # Time-major backing matches the noncontiguous batch_first result of a fused LSTM.
    states = torch.arange(16 * 2 * 300, dtype=torch.float32).reshape(16, 2, 300).transpose(0, 1)
    assert not states.is_contiguous()
    table = _scalar_tables(cipher) if arm == 'routed' else wiring_indices(cipher, arm)
    expected = torch.empty_like(states)
    with torch.no_grad():
        if cipher == 'present':
            for dest, source in enumerate(table[0]):
                dt, dl = divmod(dest, 4)
                st, sl = divmod(source, 4)
                expected[:, dt, dl * 75:(dl + 1) * 75] = states[:, st, sl * 75:(sl + 1) * 75]
        else:
            states = (states % 283) / 4
            for dest, (a, b, c) in enumerate(zip(*table, strict=True)):
                local_high, local_low = states[:, dest, :150], states[:, dest, 150:]
                product = (4 * states[:, a, :150]) * states[:, b, :150]
                expected[:, dest, :150] = local_low + product + states[:, c, :150]
                expected[:, dest, 150:] = local_high
        assert not states.is_contiguous()
        for index in range(2):
            bridge = model.get_submodule(f'routes.{index}')
            if cipher == 'simon':
                (mix,) = (child for child in bridge.children() if isinstance(child, nn.Linear))
                mix.weight.copy_(torch.eye(150).repeat(1, 3))
                mix.bias.zero_()
            torch.testing.assert_close(bridge(states), expected, rtol=0, atol=0)


def _bits(width: int) -> Tensor:
    return ((torch.arange(width) >> torch.arange(6)[:, None]) & 1).to(torch.float32)


@torch.inference_mode()
def test_present_baseline_exactly_matches_kimura() -> None:
    actual = build('present', 'baseline', seed=71).eval()
    reference = build_kimura(71, layers=6, width=300).eval()
    assert type(actual) is type(reference)
    assert actual.state_dict().keys() == reference.state_dict().keys()
    for name, tensor in actual.state_dict().items():
        assert torch.equal(tensor, reference.state_dict()[name])
    assert torch.equal(actual(_bits(64)), reference(_bits(64)))


@pytest.mark.parametrize('cipher', ['present', 'simon'])
@pytest.mark.parametrize('arm', ['baseline', *_ARMS])
@torch.inference_mode()
def test_layers_plaintext_anchors_and_final_hidden_readout(cipher: str, arm: str) -> None:
    model = build(cipher, arm, seed=71).eval()
    lstms = [m for m in model.modules() if isinstance(m, nn.LSTM)]
    baseline = arm == 'baseline'
    lanes = 4 if cipher == 'present' else 2
    assert [m.input_size for m in lstms] == ([lanes] if baseline else [lanes, 300, 300])
    assert [m.num_layers for m in lstms] == ([6] if baseline else [2, 2, 2])
    for lstm in lstms:
        assert lstm.batch_first and lstm.bias and not lstm.bidirectional
        assert lstm.hidden_size == 300 and lstm.proj_size == lstm.dropout == 0
    assert len({m.get_parameter('weight_hh_l0').data_ptr() for m in lstms}) == len(lstms)

    width = 16 * lanes
    inputs = _bits(width)
    # Unique position vectors distinguish all of the external bit coordinates.
    expected = torch.empty((len(inputs), 16, lanes), dtype=torch.float32)
    for t in range(16):
        for lane in range(lanes):
            scalar = 4 * t + lane if cipher == 'present' else 16 * lane + t
            expected[:, t, lane] = inputs[:, scalar]
    pending: list[Tensor] = []

    def check_input(_module: nn.Module, args: tuple[Tensor]) -> None:
        assert torch.equal(args[0], expected)

    def save_sequence(_module: nn.Module, _args: tuple[Tensor],
                      result: tuple[Tensor, tuple[Tensor, Tensor]]) -> None:
        pending.append(result[0])

    def save_output(_module: nn.Module, _args: tuple[Tensor], result: Tensor) -> None:
        pending.append(result)

    def check_link(_module: nn.Module, args: tuple[Tensor]) -> None:
        assert args[0] is pending.pop()

    def save_hidden(_module: nn.Module, _args: tuple[Tensor],
                    result: tuple[Tensor, tuple[Tensor, Tensor]]) -> None:
        pending.append(result[1][0][-1])

    def check_head(_module: nn.Module, args: tuple[Tensor]) -> None:
        assert torch.equal(args[0], pending.pop())

    lstms[0].register_forward_pre_hook(check_input)
    if not baseline:
        for index in range(2):
            bridge = model.get_submodule(f'routes.{index}')
            lstms[index].register_forward_hook(save_sequence)
            bridge.register_forward_pre_hook(check_link)
            bridge.register_forward_hook(save_output)
            lstms[index + 1].register_forward_pre_hook(check_link)
    lstms[-1].register_forward_hook(save_hidden)
    head = model.get_submodule('head')
    assert isinstance(head, nn.Linear)
    assert (head.in_features, head.out_features) == (300, width)
    head.register_forward_pre_hook(check_head)
    logits = model(inputs)
    assert logits.shape == inputs.shape and logits.dtype == torch.float32
    assert torch.isfinite(logits).all() and not pending


@pytest.mark.parametrize(('cipher', 'count'), [('present', 3_998_464), ('simon', 4_121_732)])
def test_paired_models_only_differ_in_wiring(cipher: str, count: int) -> None:
    rng = torch.random.get_rng_state()
    correct, sham = (build(cipher, arm, seed=71) for arm in _ARMS)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert [(n, type(m)) for n, m in correct.named_modules()] == [
        (n, type(m)) for n, m in sham.named_modules()]
    correct_params, sham_params = map(dict, (correct.named_parameters(), sham.named_parameters()))
    assert correct_params.keys() == sham_params.keys()
    assert sum(p.numel() for p in correct_params.values()) == count
    for name, param in correct_params.items():
        assert param.requires_grad and param.dtype == torch.float32 and param.device.type == 'cpu'
        assert torch.equal(param, sham_params[name])
        assert param.data_ptr() != sham_params[name].data_ptr()
    assert set(correct.state_dict()) == set(sham.state_dict()) == set(correct_params)
    sham.load_state_dict(correct.state_dict(), strict=True)
    correct_buffers, sham_buffers = map(dict, (correct.named_buffers(), sham.named_buffers()))
    assert correct_buffers.keys() == sham_buffers.keys() and len(correct_buffers) == 2
    for name, indices in correct_buffers.items():
        sham_indices = sham_buffers[name]
        assert indices.dtype == sham_indices.dtype == torch.long
        assert indices.shape == sham_indices.shape and not torch.equal(indices, sham_indices)


@pytest.mark.parametrize('cipher', ['present', 'simon'])
def test_gradient_through_both_routes(cipher: str) -> None:
    model = build(cipher, 'routed', seed=71)
    inputs = _bits(64 if cipher == 'present' else 32).requires_grad_()
    model(inputs).square().mean().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad) == inputs.numel()
    for parameter in model.parameters():
        grad = parameter.grad
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)
