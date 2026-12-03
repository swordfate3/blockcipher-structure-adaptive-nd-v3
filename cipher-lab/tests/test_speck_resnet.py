"""Safe model contracts: initialization, artificial layout and inert-layer traces only."""
from __future__ import annotations

import ast
import importlib
import inspect
import json
import math
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from cipher_lab.models.dedicated.speck_resnet import SpeckResNet

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = 'src/cipher_lab/models/dedicated/speck_resnet.py'
REVISION = '4ada48d3db3d1351ed26a157bac16f6a601e03b7'
SOURCE = (f'https://github.com/CodingHsu/SKNetND/blob/{REVISION}/'
          'sknet_vs_resnet/train_resnet_distinguisher.py')


def _implementation() -> ModuleType:
    # Keep a missing implementation an explicit RED assertion, not a collection error.
    assert (ROOT / DESTINATION).is_file(), 'pure SpeckResNet model is not implemented'
    return importlib.import_module('cipher_lab.models.dedicated.speck_resnet')


def _model() -> SpeckResNet:
    return cast('SpeckResNet', _implementation().SpeckResNet())


def test_word_channels_preserves_msb_first_four_word_and_batch_order() -> None:
    # Reversing bits, swapping words/pairs or mixing rows must break this fixture.
    implementation = _implementation()
    indices = torch.arange(256, dtype=torch.float32).reshape(2, 1, 2, 64)
    words = cast(Tensor, implementation.word_channels(indices))
    assert words.shape == (2, 4, 32) and words.dtype == torch.float32
    assert words[0].tolist() == [list(range(32)), list(range(32, 64)),
                                 list(range(64, 96)), list(range(96, 128))]
    assert words[1].tolist() == [list(range(128, 160)), list(range(160, 192)),
                                 list(range(192, 224)), list(range(224, 256))]


def test_word_channels_uses_logical_order_for_noncontiguous_input() -> None:
    # A view-only conversion would reject valid noncontiguous FP32 input.
    implementation = _implementation()
    indices = torch.arange(256, dtype=torch.float32).reshape(1, 1, 2, 128)[..., ::2]
    assert not indices.is_contiguous()
    words = cast(Tensor, implementation.word_channels(indices))
    assert words.shape == (1, 4, 32)
    assert words[0].tolist() == [list(range(0, 64, 2)), list(range(64, 128, 2)),
                                 list(range(128, 192, 2)), list(range(192, 256, 2))]


@pytest.mark.parametrize('bad', [
    torch.zeros(1, 128), torch.zeros(0, 1, 2, 64), torch.zeros(1, 2, 1, 64),
    torch.zeros(1, 1, 4, 32), torch.zeros(1, 1, 2, 63),
    torch.zeros(1, 1, 2, 64, dtype=torch.float64),
    torch.zeros(1, 1, 2, 64, dtype=torch.uint8), torch.zeros(1, 1, 2, 64).to_sparse(),
])
def test_word_channels_rejects_wrong_pair_geometry_or_fp32_format(bad: Tensor) -> None:
    # Equal element counts must not silently admit multi-pair or wrong-word inputs.
    implementation = _implementation()
    with pytest.raises(ValueError):
        implementation.word_channels(bad)


def test_connected_graph_inventory_is_85025_trainable_parameters() -> None:
    # An accidental second hidden Dense or bias-free Conv changes this inventory.
    model = _model()
    assert sum(parameter.numel() for parameter in model.parameters()) == 85_025
    assert all(parameter.requires_grad and parameter.dtype == torch.float32
               and parameter.device.type == 'cpu' for parameter in model.parameters())
    convs = [layer for layer in model.modules() if isinstance(layer, nn.Conv1d)]
    assert [(layer.in_channels, layer.out_channels, layer.kernel_size, layer.padding)
            for layer in convs] == [(4, 32, (1,), (0,))] + [(32, 32, (3,), (1,))] * 6
    assert all(layer.bias is not None and layer.stride == (1,) and layer.dilation == (1,)
               and layer.groups == 1 for layer in convs)
    dense = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in dense] == [(1024, 64), (64, 1)]
    assert all(layer.bias is not None for layer in dense)
    assert not any(isinstance(layer, nn.Sigmoid) for layer in model.modules())


def test_batchnorm_settings_and_modes_are_not_frozen() -> None:
    # Wrong momentum/epsilon or a frozen-statistics train override changes the protocol.
    model = _model()
    norms = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm1d)]
    assert [layer.num_features for layer in norms] == [32] * 7 + [64]
    assert all(layer.eps == .001 and layer.momentum == .01
               and layer.affine and layer.track_running_stats for layer in norms)
    for mode in (False, True):
        assert model.train(mode) is model
        assert all(layer.training is mode for layer in norms)


def _assert_initial_state(model: nn.Module) -> None:
    for layer in model.modules():
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            assert layer.bias is not None and torch.count_nonzero(layer.bias).item() == 0
            assert bool(torch.isfinite(layer.weight).all())
            fan_in = layer.weight[0].numel()
            fan_out = layer.weight.shape[0] * math.prod(layer.weight.shape[2:])
            bound = math.sqrt(6 / (fan_in + fan_out))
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


def test_constructor_and_reset_apply_glorot_to_every_conv_and_dense(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Skipping a layer, using Kaiming, or leaving stale BN buffers must be observable.
    implementation = _implementation()
    initialized: list[tuple[int, float]] = []
    original = nn.init.xavier_uniform_

    def record(weight: Tensor, gain: float = 1.,
               generator: torch.Generator | None = None) -> Tensor:
        initialized.append((id(weight), gain))
        return original(weight, gain=gain, generator=generator)

    monkeypatch.setattr(nn.init, 'xavier_uniform_', record)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(26111741)
        model = cast('SpeckResNet', implementation.SpeckResNet())
        expected = [(id(layer.weight), 1.) for layer in model.modules()
                    if isinstance(layer, (nn.Conv1d, nn.Linear))]
        assert len(expected) == 9 and sorted(initialized) == sorted(expected)
        _assert_initial_state(model)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(2.)
            for buffer in model.buffers():
                buffer.fill_(3)
        initialized.clear()
        model.reset_parameters()
        assert sorted(initialized) == sorted(expected)
        _assert_initial_state(model)


class _Inert(nn.Module):
    """Record wiring; never execute the real Conv/Dense/BN/ReLU being replaced."""

    def __init__(self, kind: str, events: list[tuple[str, Tensor]],
                 output: Tensor | None = None) -> None:
        super().__init__()
        self.kind, self.events, self.output = kind, events, output

    def forward(self, inputs: Tensor) -> Tensor:
        assert not torch.is_grad_enabled()
        self.events.append((self.kind, inputs.clone()))
        # Identity ReLUs deliberately keep signed sentinels: an extra functional
        # post-add ReLU would then corrupt the next recorded skip input.
        return inputs if self.output is None else self.output.clone()


def _inert_leaves(module: nn.Module, events: list[tuple[str, Tensor]],
                  conv_outputs: list[Tensor], dense_outputs: list[Tensor]) -> None:
    for name, child in list(module.named_children()):
        replacement: _Inert | None = None
        if isinstance(child, nn.Conv1d):
            replacement = _Inert('conv', events, conv_outputs.pop(0))
        elif isinstance(child, nn.Linear):
            replacement = _Inert('dense', events, dense_outputs.pop(0))
        elif isinstance(child, nn.BatchNorm1d):
            replacement = _Inert('bn', events)
        elif isinstance(child, nn.ReLU):
            replacement = _Inert('relu', events)
        if replacement is None:
            _inert_leaves(child, events, conv_outputs, dense_outputs)
        else:
            module.add_module(name, replacement)


def test_inert_trace_preserves_residual_skips_channels_last_flatten_and_raw_logits() -> None:
    # Wrong branch inputs, post-add ReLU, channels-first flatten and sigmoid fail
    # on the real model's wiring, while every numerical NN leaf remains inert.
    model = _model()
    events: list[tuple[str, Tensor]] = []
    stem = torch.arange(2048, dtype=torch.float32).reshape(2, 32, 32) - 2048
    conv_outputs = [stem] + [torch.full((2, 32, 32), float(i)) for i in range(1, 7)]
    hidden_dense = torch.arange(128, dtype=torch.float32).reshape(2, 64) - 128
    raw_logits = torch.tensor([[-7.], [3.]])
    dense_outputs = [hidden_dense, raw_logits]
    _inert_leaves(model, events, conv_outputs, dense_outputs)
    assert not conv_outputs and not dense_outputs
    bits = (torch.arange(256).reshape(2, 1, 2, 64) % 3 == 0).float()
    with torch.no_grad():
        logits = model(bits)
    assert [kind for kind, _ in events] == ['conv', 'bn', 'relu'] * 7 + [
        'dense', 'bn', 'relu', 'dense']
    conv_inputs = [inputs for kind, inputs in events if kind == 'conv']
    expected_words = torch.stack((bits[:, 0, 0, :32], bits[:, 0, 0, 32:],
                                  bits[:, 0, 1, :32], bits[:, 0, 1, 32:]), dim=1)
    assert torch.equal(conv_inputs[0], expected_words)
    for actual, expected in zip(conv_inputs[1:], [
        stem, torch.full_like(stem, 1.), stem + 2.,
        torch.full_like(stem, 3.), stem + 6., torch.full_like(stem, 5.),
    ], strict=True):
        assert torch.equal(actual, expected)
    # ReLU must consume the BN'd branch, not the skip sum. Identity fake ReLUs
    # alone would not distinguish a misplaced second ReLU after the addition.
    branch_outputs = [stem] + [torch.full_like(stem, float(i)) for i in range(1, 7)]
    for kind in ('bn', 'relu'):
        actual_inputs = [inputs for event, inputs in events if event == kind]
        for actual, expected in zip(actual_inputs, [*branch_outputs, hidden_dense], strict=True):
            assert torch.equal(actual, expected)
    dense_inputs = [inputs for kind, inputs in events if kind == 'dense']
    # Each output row is position-major, channel-minor, including all three skips.
    expected_flat = torch.tensor([
        [row * 1024 + channel * 32 + position - 2036
         for position in range(32) for channel in range(32)]
        for row in range(2)
    ], dtype=torch.float32)
    assert torch.equal(dense_inputs[0], expected_flat)
    assert torch.equal(dense_inputs[1], hidden_dense)
    assert logits.shape == (2, 1) and torch.equal(logits, raw_logits)


def test_core_imports_and_constructor_do_not_accept_experiment_dependencies() -> None:
    # Importing a recipe/data/trainer/CLI/old-asset owner violates this core boundary.
    implementation = _implementation()
    assert not inspect.signature(implementation.SpeckResNet).parameters
    for node in ast.walk(ast.parse((ROOT / DESTINATION).read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert not node.level
            modules = [node.module or '']
        else:
            continue
        assert all(module.split('.')[0] in {'__future__', 'torch', 'typing'} for module in modules)


def test_fixed_upstream_provenance_and_mit_notice_are_retained() -> None:
    # The distribution must retain the pinned source and full upstream MIT terms.
    provenance = json.loads((ROOT / 'docs/provenance.json').read_text(encoding='utf-8'))
    entries = [entry for entry in provenance['extractions']
               if entry.get('destination') == DESTINATION]
    assert len(entries) == 1, 'SpeckResNet needs one fixed upstream provenance entry'
    entry = entries[0]
    assert entry['source_path'] == SOURCE and entry['revision'] == REVISION
    assert entry['license'] == 'MIT'
    assert entry['copyright'] == 'Copyright (c) 2025 CodingHsu'
    assert entry['license_notice'] == DESTINATION
    assert (ROOT / DESTINATION).is_file()
    notice = (ROOT / DESTINATION).read_text(encoding='utf-8')
    assert SOURCE in notice and 'Copyright (c) 2025 CodingHsu' in notice
    # Normalize comment wraps, not the legal wording.
    notice = ' '.join(line.removeprefix('#').strip() for line in notice.splitlines())
    for paragraph in (
        'Permission is hereby granted, free of charge, to any person obtaining a copy '
        'of this software and associated documentation files (the "Software"), to deal '
        'in the Software without restriction, including without limitation the rights '
        'to use, copy, modify, merge, publish, distribute, sublicense, and/or sell '
        'copies of the Software, and to permit persons to whom the Software is '
        'furnished to do so, subject to the following conditions:',
        'The above copyright notice and this permission notice shall be included in '
        'all copies or substantial portions of the Software.',
        'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR '
        'IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, '
        'FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE '
        'AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER '
        'LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, '
        'OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN '
        'THE SOFTWARE.',
    ):
        assert paragraph in notice
