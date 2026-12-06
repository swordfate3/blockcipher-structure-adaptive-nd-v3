from __future__ import annotations

import json
from hashlib import sha256
from typing import NoReturn

import pytest
import torch
from cipher_lab_plugins.direct_block.routed64_frontier import geometry, model
from torch import Tensor, nn
from torch.autograd import forward_ad

_CIPHERS = ('simon', 'skinny', 'speck')
_ROUNDS = (2, 3, 4, 6)
_SHIFTED_ROWS = ((0, 1, 2, 3), (7, 4, 5, 6), (10, 11, 8, 9), (13, 14, 15, 12))
_SKINNY_READS = ((0, 2, 3), (0,), (1, 2), (0, 2))


@pytest.fixture(autouse=True)
def no_real_layer_forwards(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail('replace trainable layers with explicit tensor fixtures')

    monkeypatch.setattr(nn.LSTM, 'forward', forbidden)
    monkeypatch.setattr(nn.Linear, 'forward', forbidden)


def _rotation(shift: int) -> tuple[int, ...]:
    # Send each source to its destination and invert the resulting permutation.
    return tuple(sorted(range(32), key=lambda source: (source - shift) % 32))


def test_wiring_identity() -> None:
    expected = {
        'simon': tuple(_rotation(shift) for shift in (1, 8, 2)),
        'skinny': (sum(_SHIFTED_ROWS, ()), *_SKINNY_READS),
        'speck': (_rotation(-8), _rotation(3), (1, 2, 4, 8, 16)),
    }
    digests = set()
    for cipher, rows in expected.items():
        payload = json.dumps((f'routed64-frontier/v1/{cipher}', rows), separators=(',', ':'))
        digest = geometry.wiring_sha(cipher)
        assert digest == sha256(payload.encode('ascii')).hexdigest()
        digests.add(digest)
    assert len(digests) == 3
    with pytest.raises(ValueError, match='cipher'):
        geometry.wiring_sha('present')


@pytest.mark.parametrize(('cipher', 'rounds'), [('present', 2), ('simon', 5), ('speck', 8)])
def test_invalid_choice(cipher: str, rounds: int) -> None:
    with pytest.raises(ValueError, match='cipher|rounds'):
        model.build(cipher, rounds, seed=73)


class _Stub(nn.Module):
    def __init__(self, expected: Tensor, result: Tensor | tuple[Tensor, tuple[Tensor, Tensor]], *,
                 close: bool = False) -> None:
        super().__init__()
        self.expected = expected
        self.result = result
        self.tolerance = 1e-6 if close else 0.0
        self.calls = 0

    def forward(self, actual: Tensor) -> Tensor | tuple[Tensor, tuple[Tensor, Tensor]]:
        self.calls += 1
        torch.testing.assert_close(actual, self.expected, rtol=self.tolerance, atol=self.tolerance)
        return self.result


def _stub_linears(route: nn.Module, *stubs: _Stub) -> None:
    linears = [name for name, layer in route.named_modules() if isinstance(layer, nn.Linear)]
    for name, stub in zip(linears, stubs, strict=True):
        route.set_submodule(name, stub)


def _features(tokens: int, batch: int = 2) -> Tensor:
    # Time-major backing matches batch_first output from the recurrent block.
    values = torch.arange(tokens * batch * 300, dtype=torch.float32) / 32768
    states = values.reshape(tokens, batch, 300).transpose(0, 1)
    assert not states.is_contiguous()
    return states


def test_simon_rotated_mixer_and_feistel_copy() -> None:
    route = model.build('simon', 2, seed=73).get_submodule('routes.0')
    states = _features(32)
    high, low = torch.split(states, 150, dim=-1)
    rot1, rot8, rot2 = (high[:, _rotation(step), :] for step in (1, 8, 2))
    assert torch.equal(rot1[:, 31], high[:, 0])
    assert torch.equal(rot8[:, 24], high[:, 0])
    assert torch.equal(rot2[:, 30], high[:, 0])
    mixed = low + 3
    stub = _Stub(torch.cat((low, 4 * (rot1 * rot8), rot2), dim=-1), mixed)
    _stub_linears(route, stub)
    assert torch.equal(route(states), torch.cat((mixed, high), dim=-1))
    assert stub.calls == 1


def test_skinny_shift_rows_and_column_mixer_inputs() -> None:
    route = model.build('skinny', 2, seed=73).get_submodule('routes.0')
    states = _features(16)
    shifted = tuple(states[:, positions, :] for positions in _SHIFTED_ROWS)
    a, b, c, d = shifted
    result0, result2, result3 = d + 1, b + 2, c + 3
    stubs = (
        _Stub(torch.cat((a, c, d), dim=-1), result0),
        _Stub(torch.cat((b, c), dim=-1), result2),
        _Stub(torch.cat((a, c), dim=-1), result3),
    )
    _stub_linears(route, *stubs)
    assert torch.equal(route(states), torch.cat((result0, a, result2, result3), dim=1))
    assert [stub.calls for stub in stubs] == [1, 1, 1]


def test_speck_rotations_and_mixer_inputs_against_serial_carry() -> None:
    route = model.build('speck', 2, seed=73).get_submodule('routes.0')
    states = _features(32)
    x, y = torch.split(states, 150, dim=-1)
    a, r = x[:, _rotation(-8), :], y[:, _rotation(3), :]
    assert torch.equal(a[:, 0], x[:, 24])
    assert torch.equal(r[:, 31], y[:, 2])
    g_logit, p_logit = 2 * a - 1, 3 * y - 1
    g, p = g_logit.sigmoid(), p_logit.sigmoid()
    carry = torch.zeros_like(x)
    for j in range(30, -1, -1):
        carry[:, j, :] = g[:, j + 1, :] + p[:, j + 1, :] * carry[:, j + 1, :]
    new_x, new_y = x + 2, y + 3
    stubs = (
        _Stub(torch.cat((a, y), dim=-1), torch.cat((g_logit, p_logit), dim=-1)),
        _Stub(torch.cat((a, y, carry), dim=-1), new_x, close=True),
        _Stub(torch.cat((r, new_x), dim=-1), new_y),
    )
    _stub_linears(route, *stubs)
    assert torch.equal(route(states), torch.cat((new_x, new_y), dim=-1))
    assert [stub.calls for stub in stubs] == [1, 1, 1]


def test_speck_prefix_crosses_word_and_is_differentiable_without_wrap() -> None:
    g = torch.zeros((1, 32, 1), dtype=torch.float32)
    g[:, 0, :], g[:, 31, :] = 0.75, 0.25
    p = torch.full_like(g, 0.5)
    dg, dp = torch.zeros_like(g), torch.zeros_like(p)
    dg[:, 0, :], dg[:, 31, :], dp[:, 30, :] = 4, 1, 1
    with forward_ad.dual_level():
        g_dual = forward_ad.make_dual(g, dg)  # type: ignore[no-untyped-call]
        p_dual = forward_ad.make_dual(p, dp)  # type: ignore[no-untyped-call]
        dual = model._prefix_carry(g_dual, p_dual)
        carry, tangent = forward_ad.unpack_dual(dual)  # type: ignore[no-untyped-call]
    powers = 0.5 ** torch.arange(30, -1, -1, dtype=torch.float32)
    expected = torch.cat((0.25 * powers, torch.zeros(1)))
    expected_tangent = torch.cat((1.5 * powers[:30], torch.tensor([1.0, 0.0])))
    torch.testing.assert_close(carry.flatten(), expected, rtol=0, atol=0)
    assert tangent is not None
    torch.testing.assert_close(tangent.flatten(), expected_tangent, rtol=0, atol=0)


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('rounds', _ROUNDS)
def test_topology_and_final_block_token_residual(cipher: str, rounds: int) -> None:
    net = model.build(cipher, rounds, seed=73)
    lanes = 4 if cipher == 'skinny' else 2
    tokens = 64 // lanes
    blocks = [block for block in net.modules() if isinstance(block, nn.LSTM)]
    routes = list(net.get_submodule('routes').children())
    assert len(blocks) == rounds and len(routes) == rounds - 1
    assert [block.input_size for block in blocks] == [lanes] + [300] * (rounds - 1)
    for block in blocks:
        assert block.hidden_size == 300 and block.num_layers == 2
        assert block.batch_first and block.bias and not block.bidirectional
        assert block.dropout == block.proj_size == 0
    head = net.get_submodule('head')
    assert isinstance(head, nn.Linear)
    assert (head.in_features, head.out_features) == (300, 64)

    batch = 6
    inputs = ((torch.arange(64) >> torch.arange(batch)[:, None]) & 1).to(torch.float32)
    indices = [[4 * t + lane if cipher == 'skinny' else 32 * lane + t
                for lane in range(lanes)] for t in range(tokens)]
    block_input = inputs[:, indices]
    stubs = []
    for index in range(rounds):
        sequence = _features(tokens, batch) + 4 * index
        hidden = _features(2, batch).transpose(0, 1) + 50 + index
        block_stub = _Stub(block_input, (sequence, (hidden, hidden + 100)))
        net.set_submodule(f'blocks.{index}', block_stub)
        stubs.append(block_stub)
        if index == rounds - 1:
            readout = hidden[1] + block_input[:, -1, :]
            logits = readout[:, :64]
            head_stub = _Stub(readout, logits)
            net.set_submodule('head', head_stub)
            stubs.append(head_stub)
        else:
            block_input = sequence + 2
            route_stub = _Stub(sequence, block_input)
            net.set_submodule(f'routes.{index}', route_stub)
            stubs.append(route_stub)
    result = net(inputs)
    assert result.shape == (batch, 64) and result.dtype == torch.float32
    assert torch.equal(result, logits)
    assert all(stub.calls == 1 for stub in stubs)


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('rounds', _ROUNDS)
def test_constructed_cpu_parameter_count(cipher: str, rounds: int) -> None:
    lanes = 4 if cipher == 'skinny' else 2
    first = 4 * 300 * (lanes + 300 + 2 + 300 + 300 + 2)
    recurrent = 2 * 4 * 300 * (300 + 300 + 2)
    bridge = {'simon': 451 * 150, 'skinny': (901 + 601 + 601) * 300,
              'speck': 301 * 300 + 451 * 150 + 301 * 150}[cipher]
    net = model.build(cipher, rounds, seed=73)
    params = tuple(net.parameters())
    assert sum(p.numel() for p in params) == first + (rounds - 1) * (recurrent + bridge) + 301 * 64
    assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in params)
    assert all(p.requires_grad for p in params)
    assert len({p.data_ptr() for p in params}) == len(params)
    assert set(net.state_dict()) == dict(net.named_parameters()).keys()
    assert all(b.device.type == 'cpu' and b.dtype == torch.long for b in net.buffers())


def test_seed_is_local_and_initialization_fresh() -> None:
    rng = torch.random.get_rng_state()
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        first, same, other = (model.build('speck', 2, seed=seed) for seed in (73, 73, 74))
    finally:
        torch.set_default_dtype(dtype)
    assert torch.equal(torch.random.get_rng_state(), rng)
    for a, b in zip(first.parameters(), same.parameters(), strict=True):
        assert a.dtype == b.dtype == torch.float32
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    assert not torch.equal(next(first.parameters()), next(other.parameters()))


@pytest.mark.parametrize(('shape', 'dtype'), [((2, 32), torch.float32), ((64,), torch.float32),
                                             ((2, 64), torch.float64)])
def test_reject_wrong_plaintext_shape_or_dtype(shape: tuple[int, ...], dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match='FP32'):
        model.build('simon', 2, seed=73)(torch.zeros(shape, dtype=dtype))
