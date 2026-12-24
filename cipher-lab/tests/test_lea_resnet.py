"""Artificial layouts, genuine initialization and inert NN leaves; no numeric NN."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest
import torch
from test_speck_resnet import _assert_initial_state, _implementation, _inert_leaves
from torch import Tensor, nn


class _IntSubclass(int):
    pass


@pytest.mark.parametrize('bad', [True, False, 0, 1, 3, 8, -2, 2., 4., '4', None,
                                 _IntSubclass(2), _IntSubclass(4)])
def test_block_words_requires_actual_int_two_or_four(bad: Any) -> None:
    implementation = _implementation()
    with pytest.raises(ValueError, match='block_words'):
        implementation.WordResNet(block_words=bad)
    with pytest.raises(ValueError, match='block_words'):
        implementation.word_channels(torch.zeros(1, 1, 2, 128), block_words=bad)


def test_geometry_argument_is_keyword_only_and_defaults_to_speck() -> None:
    implementation = _implementation()
    assert not inspect.signature(implementation.SpeckResNet).parameters
    for function in (implementation.WordResNet, implementation.word_channels):
        parameter = inspect.signature(function).parameters['block_words']
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default == 2
    source = inspect.getsource(implementation)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert not node.level
            modules = [node.module or '']
        else:
            continue
        assert all(module.split('.')[0] in {'__future__', 'torch', 'typing'} for module in modules)
    with pytest.raises(TypeError):
        implementation.WordResNet(4)
    with pytest.raises(TypeError):
        implementation.SpeckResNet(block_words=2)
    with pytest.raises(TypeError):
        implementation.SpeckResNet(4)
    with pytest.raises(TypeError):
        implementation.word_channels(torch.zeros(1, 1, 2, 128), 4)


@pytest.mark.parametrize('block_words', [2, 4])
def test_every_word_bit_pair_and_row_keeps_logical_msb_order(block_words: int) -> None:
    implementation = _implementation()
    width = 32 * block_words
    bits = torch.arange(4 * width, dtype=torch.float32).reshape(2, 1, 2, width)
    words = implementation.word_channels(bits, block_words=block_words)
    assert words.shape == (2, 2 * block_words, 32)
    assert words.tolist() == [
        [list(range(row * 2 * width + word * 32, row * 2 * width + (word + 1) * 32))
         for word in range(2 * block_words)] for row in range(2)]
    strided = torch.arange(8 * width, dtype=torch.float32).reshape(2, 1, 2, 2 * width)[..., ::2]
    assert not strided.is_contiguous()
    assert torch.equal(implementation.word_channels(strided, block_words=block_words),
                       strided.contiguous().reshape(2, 2 * block_words, 32))


@pytest.mark.parametrize('bad', [
    torch.zeros(1, 256), torch.zeros(0, 1, 2, 128), torch.zeros(1, 2, 1, 128),
    torch.zeros(1, 1, 4, 64), torch.zeros(1, 1, 2, 64), torch.zeros(1, 1, 2, 127),
    torch.zeros(1, 1, 2, 128, dtype=torch.float64),
    torch.zeros(1, 1, 2, 128, dtype=torch.uint8), torch.zeros(1, 1, 2, 128).to_sparse(),
])
def test_lea_rejects_wrong_geometry_dtype_or_layout(bad: Tensor) -> None:
    with pytest.raises(ValueError):
        _implementation().word_channels(bad, block_words=4)


def test_default_state_names_shapes_values_and_rng_draws_are_unchanged() -> None:
    implementation = _implementation()
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(26120701)
        default = implementation.SpeckResNet()
        after_default = torch.get_rng_state().clone()
        torch.default_generator.manual_seed(26120701)
        explicit = implementation.WordResNet(block_words=2)
        assert torch.equal(torch.get_rng_state(), after_default)
        torch.default_generator.manual_seed(26120701)
        canonical_default = implementation.WordResNet()
        assert torch.equal(torch.get_rng_state(), after_default)
    assert isinstance(default, implementation.WordResNet)
    assert implementation.SpeckResNet.forward is implementation.WordResNet.forward
    assert implementation.SpeckResNet.reset_parameters is implementation.WordResNet.reset_parameters
    assert not any(name in implementation.SpeckResNet.__dict__
                   for name in ('forward', 'reset_parameters'))
    assert default.block_words == explicit.block_words == 2
    assert default.state_dict().keys() == explicit.state_dict().keys()
    for name, value in default.state_dict().items():
        assert torch.equal(value, explicit.state_dict()[name])
        assert torch.equal(value, canonical_default.state_dict()[name])
    assert sum(p.numel() for p in default.parameters()) == 85_025


def test_lea_is_full_85153_parameter_same_body_and_glorot_graph() -> None:
    implementation = _implementation()
    speck = implementation.SpeckResNet()
    lea = implementation.WordResNet(block_words=4)
    assert lea.block_words == 4 and 'block_words' not in lea.state_dict()
    assert sum(p.numel() for p in lea.parameters() if p.requires_grad) == 85_153
    assert all(p.requires_grad and p.dtype == torch.float32 and p.device.type == 'cpu'
               for p in lea.parameters())
    assert lea.state_dict().keys() == speck.state_dict().keys()
    for name, value in lea.state_dict().items():
        expected = (32, 8, 1) if name == 'stem.0.weight' else speck.state_dict()[name].shape
        assert value.shape == expected
    convs = [layer for layer in lea.modules() if isinstance(layer, nn.Conv1d)]
    assert [(c.in_channels, c.out_channels, c.kernel_size, c.padding) for c in convs] == [
        (8, 32, (1,), (0,))] + [(32, 32, (3,), (1,))] * 6
    assert all(c.bias is not None and c.stride == (1,) and c.dilation == (1,)
               and c.groups == 1 for c in convs)
    assert [(c.in_features, c.out_features) for c in lea.modules()
            if isinstance(c, nn.Linear)] == [(1024, 64), (64, 1)]
    norms = [layer for layer in lea.modules() if isinstance(layer, nn.BatchNorm1d)]
    assert [layer.num_features for layer in norms] == [32] * 7 + [64]
    assert all(layer.eps == .001 and layer.momentum == .01 and layer.affine
               and layer.track_running_stats for layer in norms)
    for mode in (False, True):
        assert lea.train(mode) is lea and all(layer.training is mode for layer in norms)
    _assert_initial_state(lea)
    with torch.no_grad():
        for parameter in lea.parameters():
            parameter.fill_(2.)
        for buffer in lea.buffers():
            buffer.fill_(3)
    lea.reset_parameters()
    _assert_initial_state(lea)


def test_speck_wrapper_and_word_resnet_two_have_identical_inert_traces() -> None:
    implementation = _implementation()
    stem = torch.arange(2048, dtype=torch.float32).reshape(2, 32, 32) - 2048
    hidden = torch.arange(128, dtype=torch.float32).reshape(2, 64) - 128
    raw = torch.tensor([[-7.], [3.]])
    bits = torch.arange(256, dtype=torch.float32).reshape(2, 1, 2, 64)
    traces: list[list[tuple[str, Tensor]]] = []
    outputs: list[Tensor] = []
    for model in (implementation.SpeckResNet(), implementation.WordResNet(block_words=2)):
        events: list[tuple[str, Tensor]] = []
        conv_outputs = [stem] + [torch.full_like(stem, float(i)) for i in range(1, 7)]
        dense_outputs = [hidden, raw]
        _inert_leaves(model, events, conv_outputs, dense_outputs)
        assert not conv_outputs and not dense_outputs
        with torch.no_grad():
            outputs.append(model(bits))
        traces.append(events)
    assert len(traces[0]) == 25
    for (kind, value), (other_kind, other_value) in zip(*traces, strict=True):
        assert kind == other_kind and torch.equal(value, other_value)
    assert torch.equal(outputs[0], raw) and torch.equal(outputs[1], raw)


def test_gate_is_one_standalone_science_node_without_importing_or_executing_it() -> None:
    source = Path(__file__).with_name('test_lea_resnet_gate.py').read_text(encoding='utf-8')
    tree = ast.parse(source)
    tests = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name.startswith('test_')]
    assert [node.name for node in tests] == ['test_lea_resnet_numeric_gate']
    assert [ast.unparse(node) for node in tests[0].decorator_list] == ['pytest.mark.science']
    assert not any(isinstance(node, ast.Call) for node in tree.body)
    imports = [node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any('test_card_m_lea_gate' in name or 'plugin_isolation' in name
                   for name in imports)
    assert "counts == dict(models=1, adams=1, calls=3, rows=6, backwards=1, updates=1)" in source
    assert "decode_state(encode(identity, state), lambda: identity, state, ())" in source
    assert "load_state_dict(decoded, strict=True)" in source


def test_lea_inert_trace_uses_all_eight_words_same_skips_flatten_and_raw_head() -> None:
    model = _implementation().WordResNet(block_words=4)
    events: list[tuple[str, Tensor]] = []
    stem = torch.arange(2048, dtype=torch.float32).reshape(2, 32, 32) - 2048
    conv_outputs = [stem] + [torch.full_like(stem, float(i)) for i in range(1, 7)]
    hidden_dense = torch.arange(128, dtype=torch.float32).reshape(2, 64) - 128
    raw = torch.tensor([[-7.], [3.]])
    dense_outputs = [hidden_dense, raw]
    _inert_leaves(model, events, conv_outputs, dense_outputs)
    assert not conv_outputs and not dense_outputs
    bits = torch.arange(512, dtype=torch.float32).reshape(2, 1, 2, 128)
    with torch.no_grad():
        logits = model(bits)
    assert [kind for kind, _ in events] == ['conv', 'bn', 'relu'] * 7 + [
        'dense', 'bn', 'relu', 'dense']
    conv_inputs = [value for kind, value in events if kind == 'conv']
    assert torch.equal(conv_inputs[0], torch.stack([
        bits[:, 0, pair, word * 32:(word + 1) * 32]
        for pair in range(2) for word in range(4)], dim=1))
    for actual, expected in zip(conv_inputs[1:], [
        stem, torch.full_like(stem, 1.), stem + 2., torch.full_like(stem, 3.),
        stem + 6., torch.full_like(stem, 5.),
    ], strict=True):
        assert torch.equal(actual, expected)
    branches = [stem] + [torch.full_like(stem, float(i)) for i in range(1, 7)]
    for kind in ('bn', 'relu'):
        for actual, expected in zip([v for k, v in events if k == kind],
                                    [*branches, hidden_dense], strict=True):
            assert torch.equal(actual, expected)
    dense_inputs = [value for kind, value in events if kind == 'dense']
    assert torch.equal(dense_inputs[0], (stem + 12.).transpose(1, 2).reshape(2, 1024))
    assert torch.equal(dense_inputs[1], hidden_dense)
    assert logits.shape == (2, 1) and torch.equal(logits, raw)
