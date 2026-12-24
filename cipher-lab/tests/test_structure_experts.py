"""Single-pair contracts: manual public tensors, CPU init and inert NN leaves only."""
from __future__ import annotations

import ast
import importlib
import inspect
import math
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import Tensor, nn

from cipher_lab.representations.tasks import public_features

if TYPE_CHECKING:
    from cipher_lab.models.structure_experts import StructureRouter

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ('SPECK', 'SIMON', 'PRESENT')
EXPERTS = ('WordExpert', 'RotationExpert', 'NibbleExpert')
MASK = (1 << 32) - 1


def _implementation(part: str) -> ModuleType:
    relative = f'src/cipher_lab/{part}.py'
    assert (ROOT / relative).is_file(), f'Task1 implementation missing: {relative}'
    return importlib.import_module('cipher_lab.' + part.replace('/', '.'))


def _representations() -> ModuleType:
    return _implementation('representations/experts')


def _models() -> ModuleType:
    return _implementation('models/structure_experts')


def _card(family: str = 'SPECK') -> Tensor:
    return torch.tensor(public_features(family), dtype=torch.float32)


def _bits(rows: list[tuple[int, int, int, int]]) -> Tensor:
    return torch.tensor([[[[(word >> bit) & 1 for word in row[:2]
                            for bit in range(31, -1, -1)],
                           [(word >> bit) & 1 for word in row[2:]
                            for bit in range(31, -1, -1)]]]
                         for row in rows], dtype=torch.float32)


def _word_bits(word: int) -> list[int]:
    return [(word >> bit) & 1 for bit in range(31, -1, -1)]


def _rol(word: int, amount: int) -> int:
    return ((word << amount) | (word >> (32 - amount))) & MASK


def _rotation_reference(row: tuple[int, int, int, int], family: str) -> list[list[int]]:
    left, right, other_left, other_right = row
    first, second = left ^ other_left, right ^ other_right
    a = b = 0
    if family == 'SIMON':
        def f(word: int) -> int:
            return (_rol(word, 1) & _rol(word, 8)) ^ _rol(word, 2)

        u, other_u = left ^ f(right), other_left ^ f(other_right)
        a, b = u ^ other_u, right ^ f(u) ^ other_right ^ f(other_u)
    elif family == 'SPECK':
        value = first ^ second
        a = (value >> 3) | ((value & 7) << 29)
    return [_word_bits(word) for word in (first, second, *row, a, b)]


@pytest.mark.parametrize('family', FAMILIES)
def test_rotation_matches_scalar_words_and_preserves_batch_msb_order(family: str) -> None:
    # Catches a swapped word/channel, reversed rotation, wrong XOR or row mixing.
    rows = [(0x01234567, 0x89ABCDEF, 0xFEDCBA98, 0x76543210),
            (0x80000001, 0x81818181, 0x01248021, 0x00000100),
            (0, 0, MASK, MASK), (0xFF00FF00, MASK, 0x00FF00FF, 0)]
    bits = _bits(rows)
    before = bits.clone()
    output = cast(Tensor, _representations().rotation_channels(bits, _card(family)))
    assert output.shape == (4, 8, 32) and output.dtype == torch.float32
    assert output.device == bits.device and torch.equal(bits, before)
    assert output.tolist() == [_rotation_reference(row, family) for row in rows]
    assert torch.equal(output[:, 2:6].reshape(4, 1, 2, 64), bits)


@pytest.mark.parametrize('family', FAMILIES)
def test_rotation_all_128_onehots_have_correct_wrap_and_raw_coordinates(family: str) -> None:
    # Every bit of both ciphertexts must survive, including 31/32 and 63/64 seams.
    rows: list[tuple[int, int, int, int]] = []
    for coordinate in range(128):
        words = [0, 0, 0, 0]
        words[coordinate // 32] = 1 << (31 - coordinate % 32)
        rows.append(cast(tuple[int, int, int, int], tuple(words)))
    output = cast(Tensor, _representations().rotation_channels(_bits(rows), _card(family)))
    assert output.tolist() == [_rotation_reference(row, family) for row in rows]


@pytest.mark.parametrize('family', FAMILIES)
def test_nibble_bitplanes_retain_full_raw_pair_xor_and_msb0_p_pullback(family: str) -> None:
    # Catches interleaved ciphertext planes, inverse-P confusion or LSB/MSB inversion.
    # Separate C0/C1 onehot rows independently check all 64 public P coordinates.
    bits = torch.zeros(128, 1, 2, 64)
    for row in range(128):
        bits[row, 0, row // 64, row % 64] = 1
    before = bits.clone()
    output = cast(Tensor, _representations().nibble_channels(bits, _card(family)))
    expected = torch.zeros(128, 24, 16)
    for row in range(128):
        source, coordinate = row // 64, row % 64
        expected[row, source * 4 + coordinate % 4, coordinate // 4] = 1
        expected[row, 8 + coordinate % 4, coordinate // 4] = 1
        for destination in range(64):
            # Independent scalar standard: P(j)=16*j mod63, P(63)=63 (LSB0).
            j = 63 - destination
            p_j = 63 if j == 63 else 16 * j % 63
            q = 63 - p_j if family == 'PRESENT' else destination
            if q == coordinate:
                expected[row, 12 + source * 4 + destination % 4, destination // 4] = 1
                expected[row, 20 + destination % 4, destination // 4] = 1
    assert output.shape == (128, 24, 16) and output.dtype == torch.float32
    assert output.device == bits.device and torch.equal(bits, before)
    assert torch.equal(output, expected)
    recovered = output[:, :8].reshape(128, 2, 4, 16).transpose(-1, -2).reshape_as(bits)
    assert torch.equal(recovered, bits)


@pytest.mark.parametrize('family', FAMILIES)
def test_nibble_xor_cancels_equal_bits_without_losing_ciphertexts(family: str) -> None:
    # OR or concatenation in place of XOR must fail even when each pair is equal.
    bits = _bits([(MASK, 0x12345678, MASK, 0x12345678), (0, 0, 0, 0)])
    output = cast(Tensor, _representations().nibble_channels(bits, _card(family)))
    assert torch.equal(output[:, :4], output[:, 4:8])
    assert torch.equal(output[:, 12:16], output[:, 16:20])
    assert torch.count_nonzero(output[:, 8:12]).item() == 0
    assert torch.count_nonzero(output[:, 20:24]).item() == 0
    assert torch.count_nonzero(output[0, :8]).item() > 0
    assert torch.count_nonzero(output[1]).item() == 0


@pytest.mark.parametrize('family', FAMILIES)
@pytest.mark.parametrize('function', ('rotation_channels', 'nibble_channels'))
def test_representations_accept_noncontiguous_bits_and_public_in_logical_order(
    family: str, function: str,
) -> None:
    # A .view assumption or a flatten across the batch would corrupt these strides.
    bits = (torch.arange(512).reshape(2, 1, 2, 128) % 7 < 3).float()[..., ::2]
    public = torch.zeros(26)
    public[::2] = _card(family)
    public = public[::2]
    assert not bits.is_contiguous() and not public.is_contiguous()
    transform = getattr(_representations(), function)
    assert torch.equal(transform(bits, public), transform(bits.contiguous(), public.contiguous()))


def _bad_bits() -> list[object]:
    return [None, torch.zeros(1, 128), torch.zeros(0, 1, 2, 64),
            torch.zeros(1, 4, 2, 64), torch.zeros(1, 2, 1, 64), torch.zeros(1, 1, 2, 63),
            torch.zeros(1, 1, 2, 64, dtype=torch.float64),
            torch.zeros(1, 1, 2, 64, dtype=torch.uint8),
            torch.zeros(1, 1, 2, 64, dtype=torch.bool),
            torch.zeros(1, 1, 2, 64, dtype=torch.complex64),
            torch.zeros(1, 1, 2, 64).to_sparse(),
            torch.full((1, 1, 2, 64), .5), torch.full((1, 1, 2, 64), -1.),
            torch.full((1, 1, 2, 64), float('nan')),
            torch.full((1, 1, 2, 64), float('inf'))]


@pytest.mark.parametrize('function', ('rotation_channels', 'nibble_channels', 'validate_inputs'))
@pytest.mark.parametrize('bad', _bad_bits())
def test_representation_boundary_rejects_invalid_bits(function: str, bad: object) -> None:
    # Silent coercion to bool would admit fractions, NaNs, wrong dtype or extra pairs.
    implementation = _representations()
    with pytest.raises(ValueError):
        getattr(implementation, function)(bad, _card())


def _bad_cards() -> list[object]:
    near = _card()
    near[8] += 1e-6
    return [None, torch.zeros(13), _card().reshape(1, 13), torch.zeros(14),
            torch.zeros(13, dtype=torch.int64), _card().to_sparse(),
            torch.full((13,), float('nan')), torch.full((13,), float('inf')), near,
            _card('SIMECK'), _card('SKINNY')]


@pytest.mark.parametrize('function', ('rotation_channels', 'nibble_channels', 'validate_inputs'))
@pytest.mark.parametrize('bad', _bad_cards())
def test_representation_boundary_rejects_invalid_or_unreviewed_cards(
    function: str, bad: object,
) -> None:
    # Rejects arbitrary/task-injected cards, batch cards and unsupported structure branches.
    implementation = _representations()
    with pytest.raises(ValueError):
        getattr(implementation, function)(torch.zeros(1, 1, 2, 64), bad)


@pytest.mark.parametrize('kind', EXPERTS)
def test_experts_reject_bad_inputs_before_any_nn_leaf(kind: str) -> None:
    # If W bypasses the public boundary (or any model relies on a Conv failure), poison fires.
    model = cast(nn.Module, getattr(_models(), kind)())
    for bits, public in [(torch.full((1, 1, 2, 64), .5), _card()),
                         (torch.zeros(1, 1, 2, 64), torch.zeros(13))]:
        with pytest.raises(ValueError):
            model(bits, public)


def _expert(kind: str) -> nn.Module:
    return cast(nn.Module, getattr(_models(), kind)())


@pytest.mark.parametrize(('kind', 'channels', 'positions', 'parameters'), [
    ('WordExpert', 4, 32, 85_025), ('RotationExpert', 8, 32, 85_153),
    ('NibbleExpert', 24, 16, 52_897),
])
def test_expert_full_network_inventory_and_dynamic_shared_bn(
    kind: str, channels: int, positions: int, parameters: int,
) -> None:
    # A four-pair head, missing bias/BN or second hidden Dense violates this capacity/graph.
    model = _expert(kind)
    assert sum(parameter.numel() for parameter in model.parameters()) == parameters
    assert all(parameter.requires_grad and parameter.dtype == torch.float32
               and parameter.device.type == 'cpu' for parameter in model.parameters())
    convs = [layer for layer in model.modules() if isinstance(layer, nn.Conv1d)]
    assert [(layer.in_channels, layer.out_channels, layer.kernel_size, layer.padding)
            for layer in convs] == [(channels, 32, (1,), (0,))] + [(32, 32, (3,), (1,))] * 6
    assert all(layer.bias is not None and layer.stride == (1,) and layer.dilation == (1,)
               and layer.groups == 1 for layer in convs)
    dense = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in dense] == [
        (positions * 32, 64), (64, 1)]
    assert all(layer.bias is not None for layer in dense)
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)]
    assert [layer.num_features for layer in norms] == [32] * 7 + [64]
    assert all(layer.eps == .001 and layer.momentum == .01 and layer.affine
               and layer.track_running_stats for layer in norms)
    assert not any(isinstance(layer, (nn.Sigmoid, nn.Softmax)) for layer in model.modules())
    for mode in (False, True):
        assert model.train(mode) is model
        assert all(layer.training is mode for layer in norms)


def test_three_experts_have_independent_parameters_and_bn_buffers() -> None:
    # Sharing a backbone, head or task-specific BN would violate the three full fits.
    models = [_expert(kind) for kind in EXPERTS]
    parameters = [{parameter.data_ptr() for parameter in model.parameters()} for model in models]
    buffers = [{buffer.data_ptr() for buffer in model.buffers()} for model in models]
    for left, right in ((0, 1), (0, 2), (1, 2)):
        assert parameters[left].isdisjoint(parameters[right])
        assert buffers[left].isdisjoint(buffers[right])
    from cipher_lab.models.dedicated.speck_resnet import SpeckResNet
    assert sum(isinstance(layer, SpeckResNet) for layer in models[0].modules()) == 1
    assert not any(isinstance(layer, SpeckResNet)
                   for model in models[1:] for layer in model.modules())


def _assert_initial_state(model: nn.Module) -> None:
    for layer in model.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            assert layer.bias is not None and torch.count_nonzero(layer.bias).item() == 0
            fan_in = layer.weight[0].numel()
            fan_out = layer.weight.shape[0] * math.prod(layer.weight.shape[2:])
            bound = math.sqrt(6 / (fan_in + fan_out))
            assert bool(torch.isfinite(layer.weight).all())
            assert bool((layer.weight.abs() <= bound).all())
            assert torch.count_nonzero(layer.weight).item() > 0
        elif isinstance(layer, nn.BatchNorm1d):
            assert layer.weight is not None and layer.bias is not None
            assert torch.equal(layer.weight, torch.ones_like(layer.weight))
            assert torch.count_nonzero(layer.bias).item() == 0
            assert layer.running_mean is not None and layer.running_var is not None
            assert torch.count_nonzero(layer.running_mean).item() == 0
            assert torch.equal(layer.running_var, torch.ones_like(layer.running_var))
            assert layer.num_batches_tracked is not None and layer.num_batches_tracked.item() == 0


@pytest.mark.parametrize('kind', (*EXPERTS, 'StructureRouter'))
def test_all_conv_dense_use_glorot_and_fresh_affine_bn(
    kind: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Recording the real initializer catches a Kaiming draw that happens to fit the bound.
    implementation = _models()
    calls: list[tuple[int, float]] = []
    original = nn.init.xavier_uniform_

    def record(weight: Tensor, gain: float = 1.,
               generator: torch.Generator | None = None) -> Tensor:
        calls.append((id(weight), gain))
        return original(weight, gain=gain, generator=generator)

    monkeypatch.setattr(nn.init, 'xavier_uniform_', record)
    model = cast(nn.Module, getattr(implementation, kind)())
    expected = [(id(layer.weight), 1.) for layer in model.modules()
                if isinstance(layer, (nn.Conv1d, nn.Linear))]
    assert sorted(calls) == sorted(expected)
    _assert_initial_state(model)


class _Inert(nn.Module):
    """Only record connections; all Conv/Dense/BN/ReLU leaf execution is replaced."""

    def __init__(self, kind: str, events: list[tuple[str, Tensor]],
                 output: Tensor | None, original: nn.Module) -> None:
        super().__init__()
        self.kind, self.events, self.output = kind, events, output
        # Retain the router's dtype/device boundary without executing its Linear.
        if isinstance(original, nn.Linear):
            self.weight = original.weight
            self.bias = original.bias

    def forward(self, inputs: Tensor) -> Tensor:
        assert not torch.is_grad_enabled()
        self.events.append((self.kind, inputs.clone()))
        return inputs if self.output is None else self.output.clone()


def _inert_leaves(module: nn.Module, events: list[tuple[str, Tensor]],
                  conv_outputs: list[Tensor], dense_outputs: list[Tensor]) -> None:
    for name, child in list(module.named_children()):
        kind: str | None = None
        output: Tensor | None = None
        if isinstance(child, nn.Conv1d):
            kind, output = 'conv', conv_outputs.pop(0)
        elif isinstance(child, nn.Linear):
            kind, output = 'dense', dense_outputs.pop(0)
        elif isinstance(child, nn.BatchNorm1d):
            kind = 'bn'
        elif isinstance(child, nn.ReLU):
            kind = 'relu'
        if kind is None:
            _inert_leaves(child, events, conv_outputs, dense_outputs)
        else:
            module.add_module(name, _Inert(kind, events, output, child))


class _PoisonLeaf(nn.Module):
    """Retain real buffer identities, but forbid execution before batch validation."""

    def __init__(self, original: nn.Module, name: str, calls: list[str]) -> None:
        super().__init__()
        self.name, self.calls = name, calls
        for buffer_name, buffer in original.named_buffers(recurse=False):
            self.register_buffer(buffer_name, buffer)

    def forward(self, inputs: Tensor) -> Tensor:
        self.calls.append(self.name)
        raise AssertionError('NN leaf reached before singleton training rejection')


@pytest.mark.parametrize('kind', EXPERTS)
def test_training_singleton_rejected_before_any_leaf_with_all_buffers_unchanged(kind: str) -> None:
    # Late Dense-BN failure must not leave earlier BN counters/statistics partially updated.
    model = _expert(kind).train()
    original_buffers = dict(model.named_buffers())
    before = {name: buffer.clone() for name, buffer in original_buffers.items()}
    assert len(before) == 24  # Every mean, variance and batch counter of all eight BNs.
    calls: list[str] = []
    for name, layer in list(model.named_modules()):
        if name and not list(layer.children()):
            parent, _, child = name.rpartition('.')
            model.get_submodule(parent).add_module(child, _PoisonLeaf(layer, name, calls))
    retained_buffers = dict(model.named_buffers())
    assert retained_buffers.keys() == original_buffers.keys()
    assert all(retained_buffers[name] is buffer for name, buffer in original_buffers.items())
    try:
        for family in FAMILIES:
            with torch.no_grad(), pytest.raises(ValueError):
                model(torch.zeros(1, 1, 2, 64), _card(family))
    finally:
        after = dict(model.named_buffers())
        assert after.keys() == before.keys()
        assert all(torch.equal(after[name], buffer) for name, buffer in before.items())
        assert calls == []


@pytest.mark.parametrize(('kind', 'positions'), [
    ('WordExpert', 32), ('RotationExpert', 32), ('NibbleExpert', 16),
])
def test_eval_singleton_still_reaches_complete_inert_graph(kind: str, positions: int) -> None:
    # A blanket N>=2 restriction would break valid single-pair deployment inference.
    model = _expert(kind).eval()
    events: list[tuple[str, Tensor]] = []
    raw = torch.tensor([[-7.]])
    conv_outputs = [torch.zeros(1, 32, positions) for _ in range(7)]
    dense_outputs = [torch.zeros(1, 64), raw]
    _inert_leaves(model, events, conv_outputs, dense_outputs)
    assert not conv_outputs and not dense_outputs
    for family in FAMILIES:
        events.clear()
        bits, public = torch.zeros(1, 1, 2, 64), _card(family)
        # Representation singleton acceptance remains independent of the model's mode.
        assert _representations().rotation_channels(bits, public).shape == (1, 8, 32)
        assert _representations().nibble_channels(bits, public).shape == (1, 24, 16)
        with torch.no_grad():
            logits = model(bits, public)
        assert torch.equal(logits, raw) and logits.shape == (1, 1)
        assert [kind for kind, _ in events] == ['conv', 'bn', 'relu'] * 7 + [
            'dense', 'bn', 'relu', 'dense']


@pytest.mark.parametrize(('kind', 'positions', 'representation'), [
    ('WordExpert', 32, None), ('RotationExpert', 32, 'rotation_channels'),
    ('NibbleExpert', 16, 'nibble_channels'),
])
def test_inert_expert_graph_residuals_position_major_flatten_and_raw_logits(
    kind: str, positions: int, representation: str | None,
) -> None:
    # Missing/pre/post-add ReLUs, wrong skips, flatten order, sigmoid or card injection fail.
    model = _expert(kind)
    stem = torch.arange(2 * 32 * positions).reshape(2, 32, positions).float() - 2048
    conv_outputs = [stem] + [torch.full_like(stem, float(i)) for i in range(1, 7)]
    hidden = torch.arange(128).reshape(2, 64).float() - 128
    raw = torch.tensor([[-7.], [3.]])
    dense_outputs = [hidden, raw]
    events: list[tuple[str, Tensor]] = []
    _inert_leaves(model, events, conv_outputs, dense_outputs)
    assert not conv_outputs and not dense_outputs
    bits = (torch.arange(256).reshape(2, 1, 2, 64) % 5 < 2).float()
    for family in FAMILIES:
        events.clear()
        with torch.no_grad():
            logits = model(bits, _card(family))
        assert [kind for kind, _ in events] == ['conv', 'bn', 'relu'] * 7 + [
            'dense', 'bn', 'relu', 'dense']
        conv_inputs = [inputs for kind, inputs in events if kind == 'conv']
        if representation is None:
            first_input = torch.stack((bits[:, 0, 0, :32], bits[:, 0, 0, 32:],
                                       bits[:, 0, 1, :32], bits[:, 0, 1, 32:]), dim=1)
        else:
            first_input = getattr(_representations(), representation)(bits, _card(family))
        assert torch.equal(conv_inputs[0], first_input)
        for actual, expected in zip(conv_inputs[1:], [
            stem, torch.full_like(stem, 1.), stem + 2., torch.full_like(stem, 3.),
            stem + 6., torch.full_like(stem, 5.),
        ], strict=True):
            assert torch.equal(actual, expected)
        branch_outputs = [stem] + [torch.full_like(stem, float(i)) for i in range(1, 7)]
        for event in ('bn', 'relu'):
            actual_inputs = [inputs for name, inputs in events if name == event]
            for actual, expected in zip(actual_inputs, [*branch_outputs, hidden], strict=True):
                assert torch.equal(actual, expected)
        dense_inputs = [inputs for kind, inputs in events if kind == 'dense']
        expected_flat = torch.tensor([
            [row * 32 * positions + channel * positions + position - 2036
             for position in range(positions) for channel in range(32)] for row in range(2)
        ], dtype=torch.float32)
        assert torch.equal(dense_inputs[0], expected_flat)
        assert torch.equal(dense_inputs[1], hidden)
        assert logits.shape == (2, 1) and torch.equal(logits, raw)


def _router() -> StructureRouter:
    return cast('StructureRouter', _models().StructureRouter())


def test_router_inventory_is_only_13_to_16_relu_to_3() -> None:
    # Additional task embeddings, a BN or the old top2 gate violate this fixed router.
    router = _router()
    assert sum(parameter.numel() for parameter in router.parameters()) == 275
    assert [(layer.in_features, layer.out_features) for layer in router.modules()
            if isinstance(layer, nn.Linear)] == [(13, 16), (16, 3)]
    assert sum(isinstance(layer, nn.ReLU) for layer in router.modules()) == 1
    assert not list(router.buffers())
    assert list(inspect.signature(router.forward).parameters) == ['public']
    assert list(inspect.signature(router.probabilities).parameters) == ['public']
    assert list(inspect.signature(router.select).parameters) == ['public']


def test_inert_router_returns_three_raw_scores_and_uses_one_public_card() -> None:
    # Catches reshaping to a batch, injecting bits or applying softmax inside forward.
    router = _router()
    events: list[tuple[str, Tensor]] = []
    hidden = torch.arange(16).float() - 8
    scores = torch.tensor([-4., 2., 2.])
    _inert_leaves(router, events, [], [hidden, scores])
    with torch.no_grad():
        result = router(_card())
    assert result.shape == (3,) and torch.equal(result, scores)
    assert [kind for kind, _ in events] == ['dense', 'relu', 'dense']
    assert torch.equal(events[0][1], _card())
    assert torch.equal(events[1][1], hidden) and torch.equal(events[2][1], hidden)


@pytest.mark.parametrize('bad', _bad_cards())
def test_router_rejects_invalid_public_before_any_nn_leaf(bad: object) -> None:
    # The safety poison must never be reached on a malformed or unsupported card.
    router = _router()
    with pytest.raises(ValueError):
        router(bad)


def test_router_rejects_mismatched_dtype_before_any_nn_leaf() -> None:
    router = _router()
    with pytest.raises(ValueError):
        router(_card().double())


@pytest.mark.parametrize('scores', [torch.tensor([float('nan'), 0., 0.]),
                                   torch.tensor([0., float('inf'), 0.]), torch.zeros(1, 3)])
def test_inert_router_rejects_nonfinite_or_batched_scores(scores: Tensor) -> None:
    # Malformed output is never silently converted to a deployment selection.
    router = _router()
    _inert_leaves(router, [], [], [torch.zeros(16), scores])
    with torch.no_grad(), pytest.raises(ValueError):
        router(_card())


@pytest.mark.parametrize(('scores', 'selected'), [
    ([0., 0., 0.], 0), ([-2., 4., 4.], 1), ([5., 5., -1.], 0), ([-7., -3., 2.], 2),
])
def test_router_stable_top1_and_probabilities_from_inert_scores(
    scores: list[float], selected: int,
) -> None:
    # Soft weights cover all three experts; ties select earliest W/R/S, never top2.
    router = _router()
    score_tensor = torch.tensor(scores)
    events: list[tuple[str, Tensor]] = []
    _inert_leaves(router, events, [], [torch.zeros(16), score_tensor])
    with torch.no_grad():
        probabilities = router.probabilities(_card())
        index = router.select(_card())
    weights = [math.exp(score - max(scores)) for score in scores]
    expected = torch.tensor([weight / sum(weights) for weight in weights])
    assert probabilities.shape == (3,) and torch.allclose(probabilities, expected)
    assert type(index) is int and index == selected
    assert [kind for kind, _ in events] == ['dense', 'relu', 'dense'] * 2


class _CallCounter(nn.Module):
    def __init__(self, identity: int, calls: list[int], bits: Tensor, public: Tensor) -> None:
        super().__init__()
        self.identity, self.calls, self.bits, self.public = identity, calls, bits, public

    def forward(self, bits: Tensor, public: Tensor) -> Tensor:
        assert bits is self.bits and public is self.public
        self.calls.append(self.identity)
        return bits.new_full((bits.shape[0], 1), float(self.identity))


@pytest.mark.parametrize('index', (0, 1, 2))
def test_dispatch_calls_exactly_selected_expert_without_router(
    index: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Any eager evaluation of unselected networks or implicit router forward is a bug.
    implementation = _models()
    bits, public = torch.zeros(2, 1, 2, 64), _card()
    calls: list[int] = []
    experts = tuple(_CallCounter(i, calls, bits, public) for i in range(3))

    def no_router(*args: object, **kwargs: object) -> Tensor:
        raise AssertionError('dispatch must consume index, not re-forward the router')

    monkeypatch.setattr(implementation.StructureRouter, 'forward', no_router)
    logits = cast(Tensor, implementation.dispatch(experts, index, bits, public))
    assert calls == [index]
    assert logits.shape == (2, 1) and torch.equal(logits, torch.full((2, 1), float(index)))


@pytest.mark.parametrize('index', (-1, 3, True, 1., 'R', torch.tensor(1)))
def test_dispatch_rejects_invalid_index_without_calling_any_expert(index: object) -> None:
    implementation = _models()
    bits, public = torch.zeros(1, 1, 2, 64), _card()
    calls: list[int] = []
    experts = tuple(_CallCounter(i, calls, bits, public) for i in range(3))
    with pytest.raises(ValueError):
        implementation.dispatch(experts, index, bits, public)
    assert calls == []


@pytest.mark.parametrize('length', (0, 2, 4))
def test_dispatch_requires_three_experts_without_calling_them(length: int) -> None:
    implementation = _models()
    bits, public = torch.zeros(1, 1, 2, 64), _card()
    calls: list[int] = []
    experts = tuple(_CallCounter(i, calls, bits, public) for i in range(length))
    with pytest.raises(ValueError):
        implementation.dispatch(experts, 0, bits, public)
    assert calls == []


def test_import_boundary_and_expert_api_have_no_training_cipher_or_task_injection() -> None:
    # Enforces dependency direction, not source spelling; the three public APIs stay narrow.
    allowed = {'__future__', 'collections.abc', 'typing', 'torch',
               'cipher_lab.models.dedicated.speck_resnet', 'cipher_lab.present_public',
               'cipher_lab.representations.experts', 'cipher_lab.representations.tasks'}
    for part in ('representations/experts', 'models/structure_experts'):
        _implementation(part)
        tree = ast.parse((ROOT / f'src/cipher_lab/{part}.py').read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert not node.level
                imports = [node.module or '']
            else:
                continue
            assert all(module in allowed for module in imports)
    implementation = _models()
    for kind in EXPERTS:
        constructor = cast(Callable[..., nn.Module], getattr(implementation, kind))
        assert not inspect.signature(constructor).parameters
        assert list(inspect.signature(constructor().forward).parameters) == ['bits', 'public']
    assert list(inspect.signature(implementation.dispatch).parameters) == [
        'experts', 'index', 'bits', 'public']
