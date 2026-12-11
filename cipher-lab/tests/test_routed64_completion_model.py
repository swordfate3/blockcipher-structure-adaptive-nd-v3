"""Construction in guarded pytest; numerical artificial checks only in guarded child."""
from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__':
    from routed64_completion_test_guard import install

    install()

import pytest
import torch
from cipher_lab_plugins.direct_block.routed64_completion import geometry, model
from cipher_lab_plugins.direct_block.routed64_frontier import model as old
from torch import Tensor, nn

_CIPHERS = ('simon', 'skinny', 'speck', 'simeck', 'cham')


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('rounds', (1, 2, 3, 4))
def test_construction_counts_topology_seed_isolation(cipher: str, rounds: int) -> None:
    rng, dtype = torch.random.get_rng_state().clone(), torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        net, same, other = (model.build(cipher, rounds, seed) for seed in (73, 73, 74))
    finally:
        torch.set_default_dtype(dtype)
    assert torch.equal(rng, torch.random.get_rng_state())
    params = tuple(net.parameters())
    assert sum(p.numel() for p in params) == geometry.parameter_count(cipher, rounds)
    assert all(p.device.type == 'cpu' and p.dtype == torch.float32 for p in params)
    assert all(p.requires_grad for p in params)
    assert len({p.data_ptr() for p in params}) == len(params)
    for a, b in zip(params, same.parameters(), strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    assert not torch.equal(params[0], next(other.parameters()))
    blocks = [m for m in net.modules() if isinstance(m, nn.LSTM)]
    lanes = 4 if cipher in ('skinny', 'cham') else 2
    assert [b.input_size for b in blocks] == [lanes] + [300] * (rounds - 1)
    assert all(b.hidden_size == 300 and b.num_layers == 2 and b.batch_first for b in blocks)
    assert all(b.dropout == b.proj_size == 0 and not b.bidirectional for b in blocks)
    assert len(list(net.get_submodule('routes').children())) == rounds - 1
    head = net.get_submodule('head')
    assert isinstance(head, nn.Linear) and (head.in_features, head.out_features) == (300, 64)
    assert set(net.state_dict()) == dict(net.named_parameters()).keys()
    if rounds == 1:
        assert {type(m) for m in net.modules()} == {type(net), nn.ModuleList, nn.LSTM, nn.Linear}
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(73)
            block, expected_head = old._lstm(lanes), old._linear(300, 64)
        expected = {f'blocks.0.{k}': v for k, v in block.state_dict().items()}
        expected.update({f'head.{k}': v for k, v in expected_head.state_dict().items()})
        for name, value in net.state_dict().items():
            assert torch.equal(value, expected[name])


@pytest.mark.parametrize('cipher', ('simon', 'skinny', 'speck'))
@pytest.mark.parametrize('rounds', (2, 3, 4))
def test_old_build_direct_return_and_exact_state(cipher: str, rounds: int,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    expected = old.build(cipher, rounds, 73)
    actual = model.build(cipher, rounds, 73)
    assert type(actual) is type(expected)
    assert actual.state_dict().keys() == expected.state_dict().keys()
    assert all(torch.equal(value, expected.state_dict()[name])
               for name, value in actual.state_dict().items())
    calls: list[tuple[str, int, int]] = []

    def sentinel(cipher: str, rounds: int, seed: int) -> nn.Module:
        calls.append((cipher, rounds, seed))
        return expected

    monkeypatch.setattr(old, 'build', sentinel)
    assert model.build(cipher, rounds, 73) is expected
    assert calls == [(cipher, rounds, 73)]


@pytest.mark.parametrize(('cipher', 'rounds'), [('present', 1), ('cham', 0), ('simon', 5),
                                               ('simeck', 6), ('speck', True)])
def test_invalid_build(cipher: str, rounds: int) -> None:
    with pytest.raises(ValueError, match='cipher|rounds'):
        model.build(cipher, rounds, 73)


class _Stub(nn.Module):
    def __init__(self, expected: Tensor, result: Tensor) -> None:
        super().__init__()
        self.expected, self.result = expected, result
        self.calls = 0

    def forward(self, value: Tensor) -> Tensor:
        torch.testing.assert_close(value, self.expected, rtol=1e-6, atol=1e-6)
        self.calls += 1
        return self.result


def test_simeck_exact_product_and_feistel_copy() -> None:
    route = model.build('simeck', 2, 73).get_submodule('routes.0')
    states = torch.arange(32 * 2 * 300, dtype=torch.float32).reshape(32, 2, 300).transpose(
        0, 1) / 32768
    x, y = torch.split(states, 150, dim=-1)
    r5, r1 = (x[:, [(j + n) % 32 for j in range(32)]] for n in (5, 1))
    stub = _Stub(torch.cat((y, 4 * r5 * x, r1), dim=-1), y + 3)
    route.set_submodule('mix', stub)
    torch.testing.assert_close(route(states), torch.cat((y + 3, x), dim=-1))
    assert stub.calls == 1


def test_cham_three_bridge_parities_and_serial_carry() -> None:
    net = model.build('cham', 4, 73)
    states = torch.arange(16 * 2 * 300, dtype=torch.float32).reshape(16, 2, 300).transpose(
        0, 1) / 8192
    x0, x1, x2, x3 = torch.split(states, 75, dim=-1)
    for index, (alpha, beta) in enumerate(((8, 1), (1, 8), (8, 1))):
        route = net.get_submodule(f'routes.{index}')
        a = x1[:, [(j + alpha) % 16 for j in range(16)]]
        logits = torch.cat((2 * x0 - 1, 3 * a - 1), dim=-1)
        g, p = torch.split(logits.sigmoid(), 75, dim=-1)
        carry = torch.zeros_like(g)
        for j in range(14, -1, -1):
            carry[:, j] = g[:, j + 1] + p[:, j + 1] * carry[:, j + 1]
        stubs = (_Stub(torch.cat((x0, a), dim=-1), logits),
                 _Stub(torch.cat((x0, a, carry), dim=-1), x0 + 2))
        route.set_submodule('carry_features', stubs[0])
        route.set_submodule('mix', stubs[1])
        tail = (x0 + 2)[:, [(j + beta) % 16 for j in range(16)]]
        torch.testing.assert_close(route(states), torch.cat((x1, x2, x3, tail), dim=-1))
        assert [stub.calls for stub in stubs] == [1, 1]


@pytest.mark.parametrize('cipher', _CIPHERS)
def test_input_token_basis(cipher: str) -> None:
    inputs = torch.eye(64, dtype=torch.float32)
    sequence = model._plaintext_sequence(inputs, cipher)
    lanes = 4 if cipher in ('skinny', 'cham') else 2
    indices = [[4 * j + lane if cipher == 'skinny' else (64 // lanes) * lane + j
                for lane in range(lanes)] for j in range(64 // lanes)]
    assert torch.equal(sequence, inputs[:, indices])
    assert torch.equal(inputs, torch.eye(64))


def test_artificial_child_forward_backward_and_dump_restore() -> None:
    path = Path(__file__).resolve()
    result = subprocess.run([sys.executable, '-B', str(path)], cwd=path.parents[1],
                            env=os.environ.copy(), capture_output=True, text=True,
                            timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = 'artificial 20 models; backward=11; restore=11; updates=0; cipher_blocks=0'
    assert summary in result.stdout


def _check_artificial() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    inputs = (torch.arange(128, dtype=torch.float32).reshape(2, 64) % 11) / 10
    for cipher in _CIPHERS:
        for rounds in (1, 2, 3, 4):
            net = model.build(cipher, rounds, 73)
            x = inputs.clone().requires_grad_()
            before = x.detach().clone()
            output = net(x)
            assert output.shape == (2, 64) and output.dtype == torch.float32
            assert torch.isfinite(output).all() and torch.equal(x, before)
            if cipher in ('simon', 'skinny', 'speck') and rounds > 1:
                assert torch.equal(output, old.build(cipher, rounds, 73)(x))
            if rounds == 1 or cipher in ('simeck', 'cham'):
                output.square().mean().backward()
                assert x.grad is not None and torch.isfinite(x.grad).all()
                assert torch.count_nonzero(x.grad)
                for name, parameter in net.named_parameters():
                    assert parameter.grad is not None, name
                    assert torch.isfinite(parameter.grad).all(), name
                    assert torch.count_nonzero(parameter.grad), name
                raw = io.BytesIO()
                torch.save(net.state_dict(), raw)
                raw.seek(0)
                restored = model.build(cipher, rounds, 99)
                restored.load_state_dict(torch.load(raw, weights_only=True), strict=True)
                assert torch.equal(output, restored(inputs))
            sequence = model._plaintext_sequence(inputs, cipher)
            for index, route in enumerate(net.get_submodule('routes').children()):
                out, _ = net.get_submodule(f'blocks.{index}')(sequence)
                sequence = route(out)
            _, (hidden, _) = net.get_submodule(f'blocks.{rounds - 1}')(sequence)
            readout = hidden[-1] if rounds == 1 else hidden[-1] + sequence[:, -1]
            assert torch.equal(output, net.get_submodule('head')(readout))
            if rounds > 1:
                assert not torch.equal(output, net.get_submodule('head')(hidden[-1]))
            for invalid in (torch.zeros(64), torch.zeros(2, 32),
                            torch.zeros(2, 64, dtype=torch.float64)):
                with pytest.raises(ValueError, match='FP32'):
                    net(invalid)
    g = torch.zeros(1, 16, 2, requires_grad=True)
    p = torch.full_like(g, .5, requires_grad=True)
    with torch.no_grad():
        g[:, 0] = .75
        g[:, 15] = .25
    carry = model._prefix_carry16(g, p)
    expected = torch.cat((.25 * .5 ** torch.arange(14, -1, -1), torch.zeros(1)))
    torch.testing.assert_close(carry[0, :, 0], expected, rtol=0, atol=0)
    torch.autograd.backward(carry.sum())
    assert g.grad is not None and p.grad is not None
    assert torch.equal(g.grad[:, 0], torch.zeros_like(g.grad[:, 0]))
    assert torch.equal(p.grad[:, 0], torch.zeros_like(p.grad[:, 0]))
    assert torch.equal(p.grad[:, 15], torch.zeros_like(p.grad[:, 15]))
    assert g.grad[:, 15].sum() > 0
    print('artificial 20 models; backward=11; restore=11; updates=0; cipher_blocks=0')


if __name__ == '__main__':
    _check_artificial()
