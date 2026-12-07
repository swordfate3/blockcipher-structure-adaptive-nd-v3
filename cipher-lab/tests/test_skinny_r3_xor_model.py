from __future__ import annotations

import json
from hashlib import sha256
from typing import cast

import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare import checkpoint
from cipher_lab_plugins.direct_block.routed64_frontier import geometry
from cipher_lab_plugins.direct_block.routed64_frontier import model as old_model
from cipher_lab_plugins.direct_block.skinny_r3_xor import model, observe
from torch import Tensor, nn

# Exercise reverse AD only on synthetic tensor operations and stubbed trainable layers.
_tensor_grad = torch.autograd.grad
_SHIFT_ROWS = (0, 1, 2, 3, 7, 4, 5, 6, 10, 11, 8, 9, 13, 14, 15, 12)


def test_wiring_digest_binds_four_bit_product_and_public_indices() -> None:
    wiring = ('skinny-r3-fixed-xor/v1/skinny', 4, _SHIFT_ROWS, ((0, 2, 3), (0,), (1, 2), (0, 2)))
    payload = json.dumps(wiring, separators=(',', ':')).encode('ascii')
    assert model.wiring_sha('skinny') == sha256(payload).hexdigest()
    assert model.wiring_sha('skinny') != geometry.wiring_sha('skinny')
    with pytest.raises(ValueError, match='cipher'):
        model.wiring_sha('simon')


@pytest.mark.parametrize(('cipher', 'rounds'), [('simon', 3), ('speck', 3), ('SKINNY', 3),
                                               ('skinny', 2), ('skinny', 4), ('skinny', 3.0)])
def test_rejects_unsupported_model(cipher: str, rounds: int) -> None:
    with pytest.raises(ValueError, match='cipher|rounds'):
        model.build(cipher, rounds, seed=73)


@pytest.mark.parametrize(('shape', 'dtype'), [((64,), torch.float32), ((2, 32), torch.float32),
                                             ((2, 64), torch.float64)])
def test_reuses_plaintext_shape_and_dtype_validation(shape: tuple[int, ...],
                                                     dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match='FP32'):
        model.build('skinny', 3, seed=73)(torch.zeros(shape, dtype=dtype))


@pytest.mark.parametrize('seed', [73, 74])
def test_cpu_fp32_parameters_and_exact_initialization(seed: int) -> None:
    base = old_model.build('skinny', 3, seed)
    rng = torch.random.get_rng_state()
    net = model.build('skinny', 3, seed)
    duplicate = model.build('skinny', 3, seed)
    assert torch.equal(torch.random.get_rng_state(), rng)
    expected = {name: value for name, value in base.named_parameters()
                if name.startswith(('blocks.', 'head.'))}
    candidate = dict(net.named_parameters())
    assert expected.keys() == {name for name in candidate if name.startswith(('blocks.', 'head.'))}
    assert all(torch.equal(candidate[name], value) for name, value in expected.items())
    assert sum(p.numel() for p in candidate.values()) == 4_003_872
    assert all(p.device.type == 'cpu' and p.dtype == torch.float32 and p.requires_grad
               for p in candidate.values())
    assert len({p.data_ptr() for p in candidate.values()}) == len(candidate)
    assert set(net.state_dict()) == candidate.keys()
    for name, parameter in duplicate.named_parameters():
        assert torch.equal(candidate[name], parameter)
        assert candidate[name].data_ptr() != parameter.data_ptr()
    for index in (0, 1):
        project, expand = (net.get_submodule(f'routes.{index}.{name}')
                           for name in ('project', 'expand'))
        assert isinstance(project, nn.Linear) and isinstance(expand, nn.Linear)
        assert (project.in_features, project.out_features) == (300, 4)
        assert (expand.in_features, expand.out_features) == (4, 300)


class _SelectFour(nn.Module):
    def forward(self, values: Tensor) -> Tensor:
        assert values.shape[1:] == (16, 300)
        return values[..., :4]


class _Lift(nn.Module):
    def forward(self, values: Tensor) -> Tensor:
        assert values.shape[1:] == (16, 4)
        return values.repeat(1, 1, 75)


def test_bridge_uses_aligned_token_and_bit_products_after_tanh() -> None:
    net = model.build('skinny', 3, seed=73)
    features = (torch.arange(2 * 16 * 300, dtype=torch.float32) / 8192 - 0.6
                ).reshape(16, 2, 300).transpose(0, 1)
    expected = torch.empty((2, 16, 4))
    soft = features[..., :4].tanh()
    for column in range(4):
        a, b, c, d = (soft[:, p, :] for p in _SHIFT_ROWS[column::4])
        expected[:, column] = a * c * d
        expected[:, column + 4] = a
        expected[:, column + 8] = b * c
        expected[:, column + 12] = a * c
    for index in (0, 1):
        route = net.get_submodule(f'routes.{index}')
        route.set_submodule('project', _SelectFour())
        route.set_submodule('expand', _Lift())
        torch.testing.assert_close(route(features), expected.repeat(1, 1, 75), rtol=0, atol=0)


def test_one_column_exhaustive_endpoint_xors() -> None:
    mix = model.build('skinny', 3, seed=73).get_submodule('routes.0.mix')
    # Each of the 16 row-bit combinations visits every column formula in each bit lane.
    bits = (torch.arange(16)[:, None, None] >> torch.arange(4)[None, :, None]) & 1
    a, b, c, d = bits.expand(-1, -1, 4).unbind(dim=1)
    soft = torch.ones((16, 16, 4))
    soft[:, (1, 4, 11, 14), :] = 1 - 2 * torch.stack((a, b, c, d), dim=1).float()
    want = 1 - 2 * torch.stack((a ^ c ^ d, a, b ^ c, a ^ c), dim=1).float()
    torch.testing.assert_close(mix(soft)[:, (1, 5, 9, 13), :], want, rtol=0, atol=0)


@pytest.mark.parametrize(('destination', 'derivatives'), [(1, {1: -0.125, 11: 0.25, 14: -0.5}),
                                                         (9, {4: -0.5, 11: 0.125}),
                                                         (13, {1: -0.5, 11: 1.})])
def test_soft_product_derivatives(destination: int, derivatives: dict[int, float]) -> None:
    mix = model.build('skinny', 3, seed=73).get_submodule('routes.1.mix')
    soft = torch.zeros((1, 16, 4))
    soft[0, (1, 4, 11, 14), 2] = torch.tensor([1., 0.125, -0.5, 0.25])
    soft.requires_grad_()
    actual, = _tensor_grad(mix(soft)[0, destination, 2], soft)
    expected = torch.zeros_like(soft)
    for position, value in derivatives.items():
        expected[0, position, 2] = value
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _Block(nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.index = index
        self.calls = 0

    def forward(self, values: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        self.calls += 1
        assert values.shape[1:] == (16, 4 if self.index == 0 else 300)
        features = values.repeat(1, 1, 75) if self.index == 0 else values
        # These fixed hidden values distinguish the last-layer readout from both
        # the recurrent outputs and the bypass.
        hidden = features.new_tensor([7., 2.])[:, None, None].expand(2, len(features), 300)
        return features, (hidden, hidden + 100)


class _Head(nn.Module):
    def forward(self, values: Tensor) -> Tensor:
        return values[:, :64]


def _stub_backbone(net: nn.Module) -> tuple[_Block, ...]:
    blocks = tuple(_Block(index) for index in range(3))
    for index, block in enumerate(blocks):
        net.set_submodule(f'blocks.{index}', block)
    for index in (0, 1):
        net.set_submodule(f'routes.{index}.project', _SelectFour())
        net.set_submodule(f'routes.{index}.expand', _Lift())
    net.set_submodule('head', _Head())
    return blocks


def test_final_readout_includes_the_last_token_of_the_second_bridge() -> None:
    net = model.build('skinny', 3, seed=73)
    blocks = _stub_backbone(net)
    inputs = torch.full((2, 64), torch.atanh(torch.tensor(0.5)).item())
    # Row 3 of the second bridge reads rows 0 and 2 of the first bridge.
    expected = torch.full((2, 64), 2 + (torch.tanh(torch.tensor(0.125))
                                        * torch.tanh(torch.tensor(0.25))).item())
    torch.testing.assert_close(net(inputs), expected, rtol=0, atol=0)
    assert [block.calls for block in blocks] == [1, 1, 1]


@pytest.mark.parametrize('last_step', [1, 3])
def test_observe_only_first_and_last_training_pass(last_step: int) -> None:
    net = model.build('skinny', 3, seed=73)
    blocks = _stub_backbone(net)
    arm: dict[str, object] = {}
    observe.instrument(net, arm, last_step=last_step)
    samples = cast(dict[str, dict[str, object]], arm['soft_xor'])
    inputs = torch.full((2, 64), torch.atanh(torch.tensor(0.5)).item(), requires_grad=True)
    net.eval()(inputs)
    with torch.no_grad():
        net.train()(inputs)
    assert samples == {}

    expected_keys = ['first', 'last'] if last_step == 1 else ['first']
    for step in range(1, last_step + 1):
        # Last update has a synthetic tail batch. Only this forward/backward is used.
        logits = net(inputs[:1] if step == last_step else inputs)
        assert list(samples) == (['first', 'last'] if step == last_step else expected_keys)
        _tensor_grad(logits.sum(), inputs)
        if step == 1:
            first = json.dumps(samples['first'], allow_nan=False)
        elif step < last_step:
            assert json.dumps(samples['first'], allow_nan=False) == first
    for key, step in (('first', 1), ('last', last_step)):
        assert samples[key]['step'] == step
        bridges = cast(list[dict[str, object]], samples[key]['bridges'])
        assert len(bridges) == 2
        batch = 1 if step == last_step else 2
        for bridge in bridges:
            assert bridge['shape'] == [batch, 16, 4]
            for name in ('abs_soft', 'abs_grad'):
                stats = cast(dict[str, float], bridge[name])
                assert stats['finite_count'] == batch * 64
                assert 0 < stats['mean'] <= stats['max']
        assert bridges[0]['abs_soft'] == {'finite_count': batch * 64, 'mean': 0.5, 'max': 0.5}

    saved = json.dumps(samples, allow_nan=False)
    net.cpu().requires_grad_(False).eval()
    with torch.no_grad():
        net(inputs)
    net.train()(inputs)
    assert json.dumps(samples, allow_nan=False) == saved
    assert [block.calls for block in blocks] == [last_step + 4] * 3


def test_strict_cpu_restore_succeeds_without_diagnostic_samples() -> None:
    identity = 'direct-block-skinny-r3-fixed-xor-v1/synthetic'
    source = model.build('skinny', 3, seed=73)
    raw = checkpoint.dump(source, identity=identity)
    restored = model.build('skinny', 3, seed=74)
    arm: dict[str, object] = {}
    observe.instrument(restored, arm, last_step=3)
    checkpoint.restore(restored.cpu(), raw, identity=identity)
    assert arm['soft_xor'] == {}
    for actual, expected in zip(restored.parameters(), source.parameters(), strict=True):
        assert torch.equal(actual, expected)


def test_observe_aggregates_finite_values_and_gradients_only() -> None:
    net = model.build('skinny', 3, seed=73)
    _stub_backbone(net)
    arm: dict[str, object] = {}
    observe.instrument(net, arm, last_step=1)
    inputs = torch.zeros((1, 64), requires_grad=True)
    with torch.no_grad():
        inputs[0, 1] = float('nan')
    logits = net(inputs)
    _tensor_grad(logits, inputs, torch.full_like(logits, float('inf')))
    samples = cast(dict[str, dict[str, object]], arm['soft_xor'])
    first_bridge = cast(list[dict[str, object]], samples['first']['bridges'])[0]
    assert first_bridge['abs_soft'] == {'finite_count': 63, 'mean': 0., 'max': 0.}
    gradient = cast(dict[str, float], first_bridge['abs_grad'])
    assert 0 <= gradient['finite_count'] < 64
    json.dumps(samples, allow_nan=False)
