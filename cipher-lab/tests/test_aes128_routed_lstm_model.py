"""Artificial CPU tensors exercise the old three-block architecture, never cipher labels."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# Standalone children do not inherit pytest guards; avoid private entropy even at import.
if __name__ == '__main__':
    import secrets

    from test_aes128_routed_lstm_geometry import install_artificial_child_guard

    install_artificial_child_guard()
    os.urandom = lambda size: bytes(size)
    secrets.randbits = lambda k: 0

import pytest
import torch
from cipher_lab_plugins.direct_block.aes128_routed_lstm.model import AesRoute, build
from cipher_lab_plugins.direct_block.routed_lstm import model as previous
from test_aes128_routed_lstm_geometry import reference_rows
from torch import Tensor, nn


def test_exact_old_independent_lstm_constructors_and_seeded_parameters() -> None:
    rng = torch.random.get_rng_state().clone()
    actual = build(73)
    assert torch.equal(torch.random.get_rng_state(), rng)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(73)
        blocks = nn.ModuleList([previous._lstm(4, 2), previous._lstm(300, 2),
                                previous._lstm(300, 2)])
        head = nn.Linear(300, 128, device='cpu', dtype=torch.float32)
    expected = {f'blocks.{name}': value for name, value in blocks.named_parameters()}
    expected.update({f'head.{name}': value for name, value in head.named_parameters()})
    params = dict(actual.named_parameters())
    assert params.keys() == expected.keys()
    assert sum(p.numel() for p in params.values()) == 4_017_728
    for name, value in params.items():
        assert torch.equal(value, expected[name]), name
        assert value.dtype == torch.float32 and value.device.type == 'cpu' and value.requires_grad
    lstms = [module for module in actual.modules() if isinstance(module, nn.LSTM)]
    assert [module.input_size for module in lstms] == [4, 300, 300]
    assert [module.num_layers for module in lstms] == [2, 2, 2]
    assert len({module.get_parameter('weight_hh_l0').data_ptr() for module in lstms}) == 3
    for module in lstms:
        assert module.hidden_size == 300 and module.batch_first and module.bias
        assert not module.bidirectional and module.dropout == module.proj_size == 0
    assert {type(module) for module in actual.modules()} == {
        type(actual), nn.ModuleList, nn.LSTM, AesRoute, nn.Linear}
    assert isinstance(actual.get_submodule('head'), nn.Linear)
    routes = [module for module in actual.modules() if isinstance(module, AesRoute)]
    assert len(routes) == 2 and routes[0] is not routes[1]
    for route in routes:
        assert not list(route.parameters())
        buffers = dict(route.named_buffers())
        assert buffers and buffers.keys() == route.state_dict().keys()
        assert all(not buffer.requires_grad for buffer in buffers.values())


def test_artificial_routes_forward_and_gradient_in_bounded_child() -> None:
    path = Path(__file__).resolve()
    result = subprocess.run(
        [sys.executable, '-B', str(path)], cwd=path.parents[1],
        env={**os.environ, 'PYTHONPATH': 'src:plugins:tests', 'CUDA_VISIBLE_DEVICES': '',
             'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
             'RAYON_NUM_THREADS': '1'},
        capture_output=True, text=True, timeout=45, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'artificial bridge and three-block residual gradients passed; updates=0' in result.stdout


def _check_bridge() -> None:
    route = AesRoute()
    matrix = torch.zeros((128, 128), dtype=torch.float64)
    for dest, sources in enumerate(reference_rows()):
        matrix[dest, list(sources)] = 1. / len(sources)
    assert torch.linalg.matrix_rank(matrix).item() == 128
    # Nonsymmetric basis detects transposed/inverse routing; all 75 features stay distinct.
    basis = torch.eye(128, dtype=torch.float32).reshape(128, 128, 1)
    basis = (basis * torch.arange(1, 76, dtype=torch.float32)).reshape(128, 32, 300)
    expected = (matrix.float().T[:, :, None] * torch.arange(1, 76)).reshape_as(basis)
    torch.testing.assert_close(route(basis), expected, rtol=1e-6, atol=0)
    backing = torch.arange(32 * 2 * 300, dtype=torch.float32).reshape(32, 2, 300)
    states = (backing.transpose(0, 1) / 8192).requires_grad_()
    assert not states.is_contiguous()
    before = states.detach().clone()
    output = route(states)
    expected = torch.einsum('ds,nsf->ndf', matrix.float(), states.reshape(2, 128, 75))
    torch.testing.assert_close(output.reshape(2, 128, 75), expected, rtol=1e-6, atol=1e-6)
    assert output.shape == states.shape and output.dtype == torch.float32
    assert torch.equal(before, states)
    # Float averages are deliberately not XOR: a constant feature remains that constant.
    torch.testing.assert_close(route(torch.full_like(states, 2.)), torch.full_like(states, 2.))
    output.sum().backward()
    assert states.grad is not None and torch.isfinite(states.grad).all()
    expected_grad = matrix.sum(0).float().reshape(1, 128, 1).expand(2, 128, 75)
    torch.testing.assert_close(states.grad.reshape_as(expected_grad), expected_grad)
    for invalid in (torch.zeros(2, 16, 300), torch.zeros(2, 32, 299),
                    torch.zeros(2, 9600), torch.zeros(2, 32, 300, dtype=torch.float64)):
        with pytest.raises(ValueError, match='FP32'):
            route(invalid)


def _check_real_model() -> None:
    network = build(73)
    x = ((torch.arange(256).reshape(2, 128) % 11) / 10).requires_grad_()
    first = network.get_submodule('blocks.0')
    middle = network.get_submodule('blocks.1')
    final = network.get_submodule('blocks.2')
    route0, route1 = (network.get_submodule(f'routes.{index}') for index in range(2))
    head = network.get_submodule('head')
    # Compare the same autograd dispatch path; oneDNN may round differently in no_grad.
    first_out, _ = first(x.reshape(2, 32, 4))
    second_out, _ = middle(route0(first_out))
    final_inputs = route1(second_out)
    _, (hidden, _) = final(final_inputs)
    expected = head(hidden[-1] + final_inputs[:, -1, :])
    no_skip = head(hidden[-1])
    assert not torch.equal(expected, no_skip)
    seen: list[Tensor] = []
    handle = first.register_forward_pre_hook(lambda _module, args: seen.append(args[0]))
    logits = network(x)
    handle.remove()
    assert torch.equal(seen[0], x.reshape(2, 32, 4))
    assert logits.shape == (2, 128) and logits.dtype == torch.float32
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    logits.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad)
    for name, parameter in network.named_parameters():
        grad = parameter.grad
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad), name
    # Detach only the last block's recurrent path: the fixed skip must still supply
    # exactly the head's direct gradient at token 31, with coefficient one.
    def detach_final(_module: nn.Module, args: tuple[Tensor, ...],
                     result: tuple[Tensor, tuple[Tensor, Tensor]],
                     ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        args[0].retain_grad()
        seen.append(args[0])
        return result[0].detach(), (result[1][0].detach(), result[1][1].detach())

    hook = final.register_forward_hook(detach_final)
    network.zero_grad(set_to_none=True)
    network(x).sum().backward()
    hook.remove()
    routed = seen[-1]
    direct = torch.zeros_like(routed)
    assert isinstance(head, nn.Linear)
    direct[:, -1, :] = head.weight.detach().sum(dim=0)
    # Linear backward's GEMM and the explicit weight reduction round differently.
    torch.testing.assert_close(routed.grad, direct, rtol=1e-5, atol=5e-7)
    for invalid in (torch.zeros(2, 64), torch.zeros(2, 32, 4), torch.zeros(128),
                    torch.zeros(2, 128, dtype=torch.float64)):
        with pytest.raises(ValueError, match='FP32'):
            network(invalid)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Do not instantiate any optimizer here; the runtime child owns the entire two-step quota.
    _check_bridge()
    _check_real_model()
    print('artificial bridge and three-block residual gradients passed; updates=0')
