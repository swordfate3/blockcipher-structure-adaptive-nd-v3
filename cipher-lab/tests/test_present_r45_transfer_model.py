"""Artificial-tensor checks for the deeper PRESENT routed residual model."""
from __future__ import annotations

from types import MappingProxyType

import pytest
import torch
from cipher_lab_plugins.direct_block.present_r45_transfer.model import build
from cipher_lab_plugins.direct_block.routed_lstm.model import build as build_routed
from torch import Tensor, nn


def _old_r3() -> nn.Module:
    return build_routed('present', 'routed', seed=71, residual=True)


def _inputs() -> Tensor:
    return (torch.arange(128, dtype=torch.float32).reshape(2, 64) - 64) / 64


@pytest.mark.parametrize(('rounds', 'parameter_count'), [(4, 5_443_264), (5, 6_888_064)])
def test_destination_architecture(rounds: int, parameter_count: int) -> None:
    model = build(rounds, seed=73)
    blocks = [block for block in model.modules() if isinstance(block, nn.LSTM)]
    assert [block.input_size for block in blocks] == [4] + [300] * (rounds - 1)
    for block in blocks:
        assert (block.hidden_size, block.num_layers) == (300, 2)
        assert block.batch_first and not block.bidirectional
        assert block.dropout == 0 and block.proj_size == 0
    head = model.get_submodule('head')
    assert isinstance(head, nn.Linear)
    assert (head.in_features, head.out_features) == (300, 64)
    assert sum(parameter.numel() for parameter in model.parameters()) == parameter_count
    assert len(list(model.buffers())) == rounds - 1
    assert set(model.state_dict()) == {name for name, _ in model.named_parameters()}


@pytest.mark.parametrize('rounds', [4, 5])
def test_warm_copies_only_the_trainable_prefix(rounds: int) -> None:
    source = _old_r3().state_dict()
    rng_before = torch.random.get_rng_state()
    cold = build(rounds, seed=73).state_dict()
    warm = build(rounds, seed=73, prefix=MappingProxyType(source))
    different_seed = build(rounds, seed=74).state_dict()
    repeat = build(rounds, seed=73).state_dict()
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert set(warm.state_dict()) == set(cold)
    for name, parameter in warm.named_parameters():
        assert parameter.requires_grad
        assert parameter.dtype == torch.float32 and parameter.device.type == 'cpu'
        assert torch.equal(cold[name], repeat[name])
        assert not torch.equal(cold[name], different_seed[name])
        storage = parameter.untyped_storage().data_ptr()
        assert storage != cold[name].untyped_storage().data_ptr()
        if name.startswith(('blocks.0.', 'blocks.1.', 'blocks.2.')):
            assert torch.equal(parameter, source[name]), name
            assert not torch.equal(parameter, cold[name]), name
            assert storage != source[name].untyped_storage().data_ptr()
        else:
            assert torch.equal(parameter, cold[name]), name
    assert not torch.equal(warm.get_parameter('head.weight'), source['head.weight'])


@pytest.mark.parametrize(('damage', 'error'), [
    ('missing', 'Missing key'), ('unexpected', 'Unexpected key'), ('shape', 'size mismatch'),
])
def test_prefix_is_loaded_strictly(damage: str, error: str) -> None:
    source = _old_r3().state_dict()
    if damage == 'missing':
        del source['blocks.0.bias_ih_l0']
    elif damage == 'unexpected':
        source['blocks.1.extra'] = torch.zeros(1)
    else:
        source['blocks.2.weight_ih_l0'] = torch.zeros(1)
    with pytest.raises(RuntimeError, match=error):
        build(4, seed=73, prefix=source)


class _ToyBlock(nn.Module):
    inputs: Tensor
    output: Tensor
    hidden: Tensor

    def forward(self, inputs: Tensor) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        self.inputs = inputs
        features = torch.arange(300, dtype=inputs.dtype) / 32
        self.output = inputs.repeat(1, 1, 300 // inputs.shape[-1]) * 2 + features
        # Keep the top hidden state distinct from the final output token.
        self.hidden = torch.stack((self.output[:, 1, :], self.output[:, 0, :] * 3 + 1))
        return self.output, (self.hidden, -self.hidden)


class _ToyHead(nn.Module):
    inputs: Tensor

    def forward(self, inputs: Tensor) -> Tensor:
        self.inputs = inputs
        return inputs[:, :64]


def _route(states: Tensor) -> Tensor:
    # Send each source lane to its destination, independently of the model gather.
    lanes = states.reshape(states.shape[0], 64, 75)
    expected = torch.empty_like(lanes)
    for source in range(64):
        destination = (16 * source) % 63 if source < 63 else 63
        expected[:, destination, :] = lanes[:, source, :]
    return expected.reshape_as(states)


@pytest.mark.parametrize('rounds', [4, 5])
@torch.inference_mode()
def test_residual_starts_at_third_block_and_routes_all_tokens(rounds: int) -> None:
    model = build(rounds, seed=73)
    blocks = [_ToyBlock() for _ in range(rounds)]
    head = _ToyHead()
    model.blocks = nn.ModuleList(blocks)
    model.head = head
    inputs = _inputs()
    logits = model(inputs)

    expected_input = inputs.reshape(2, 16, 4)
    for index, block in enumerate(blocks[:-1]):
        assert torch.equal(block.inputs, expected_input)
        sequence = block.output if index < 2 else block.output + expected_input
        expected_input = _route(sequence)
    final = blocks[-1]
    assert torch.equal(final.inputs, expected_input)
    expected_readout = final.hidden[-1] + expected_input[:, -1, :]
    assert torch.equal(head.inputs, expected_readout)
    assert torch.equal(logits, expected_readout[:, :64])


@torch.inference_mode()
def test_three_blocks_match_original_residual_logits() -> None:
    """Check strict state compatibility and exact routing/readout parity with toy layers."""
    source = _old_r3()
    destination = build(3, seed=73)
    destination.load_state_dict(source.state_dict(), strict=True)
    # The real LSTM/Linear layers participate only in the strict state load.
    for model in (source, destination):
        model.blocks = nn.ModuleList(_ToyBlock() for _ in range(3))
        model.head = _ToyHead()
        model.eval()
    inputs = _inputs()
    torch.testing.assert_close(destination(inputs), source(inputs), rtol=0, atol=0)


@pytest.mark.parametrize('rounds', [2, 6])
def test_rejects_unsupported_depth(rounds: int) -> None:
    with pytest.raises(ValueError, match='rounds'):
        build(rounds, seed=73)
