"""Read-only reconstruction of a native FP32 LSTM gate probe."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Fused kernels can round the affine sums and recurrent updates differently.
ATOL = 5e-4
RTOL = 5e-4
_GATE_NAMES = ('i', 'f', 'g', 'o')


def _fp32_tensor(value: object, name: str, shape: tuple[int, ...], device: torch.device) -> Tensor:
    if (not isinstance(value, Tensor) or value.shape != shape or value.dtype != torch.float32
            or value.device != device or value.layout != torch.strided):
        raise ValueError(f'{name} must be a strided FP32 tensor of shape {shape} on {device}')
    detached = value.detach()
    if not bool(torch.isfinite(detached).all()):
        raise ValueError(f'{name} must be finite')
    return detached


def _replay_layer(
    block: nn.LSTM, layer: int, inputs: Tensor,
) -> tuple[Tensor, Tensor, list[tuple[Tensor, Tensor, Tensor, Tensor]]]:
    batch, _, input_width = inputs.shape
    width = block.hidden_size
    packed_width = 4 * width
    weight_ih, weight_hh, bias_ih, bias_hh = (
        _fp32_tensor(getattr(block, name, None), name, shape, inputs.device)
        for name, shape in (
            (f'weight_ih_l{layer}', (packed_width, input_width)),
            (f'weight_hh_l{layer}', (packed_width, width)),
            (f'bias_ih_l{layer}', (packed_width,)),
            (f'bias_hh_l{layer}', (packed_width,)),
        )
    )
    input_affine = F.linear(inputs, weight_ih, bias_ih)
    h = inputs.new_zeros((batch, width))
    c = inputs.new_zeros((batch, width))
    hidden_steps = []
    gate_steps = []
    for input_step in input_affine.unbind(dim=1):
        recurrent_affine = F.linear(h, weight_hh, bias_hh)
        i, f, g, o = (input_step + recurrent_affine).chunk(4, dim=-1)
        i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
        c = f * c + i * g
        h = o * c.tanh()
        hidden_steps.append(h)
        gate_steps.append((i, f, g, o))
    return torch.stack(hidden_steps, dim=1), c, gate_steps


def _max_abs_error(name: str, replayed: Tensor, native: Tensor) -> float:
    error = (replayed - native).abs()
    if not bool((error <= ATOL + RTOL * native.abs()).all()):
        raise ValueError(f'gate replay disagrees with native {name}')
    return float(error.max().item())


def _summarize(
    gate_steps: list[tuple[Tensor, Tensor, Tensor, Tensor]],
) -> dict[str, dict[str, float]]:
    result = {}
    for name, steps in zip(_GATE_NAMES, zip(*gate_steps, strict=True), strict=True):
        values = torch.stack(steps)
        mean, std, low, high = torch.stack((
            values.mean(), values.std(correction=0),
            (values <= 0.1).float().mean(), (values >= 0.9).float().mean(),
        )).tolist()
        result[name] = {'mean': mean, 'std': std, 'fraction_le_0_1': low, 'fraction_ge_0_9': high}
    return result


@torch.no_grad()
def reconstruct(
    block: nn.LSTM, inputs: Tensor, native: tuple[Tensor, tuple[Tensor, Tensor]],
) -> dict[str, object]:
    """Verify replay against native output and states before reporting gate aggregates.

    Both layers start from implicit zero states. Standard deviations are population
    values. The same descriptive thresholds apply to sigmoid gates and signed tanh g.
    """
    if (type(block) is not nn.LSTM or block.num_layers != 2 or not block.batch_first
            or block.bidirectional or not block.bias or block.dropout != 0 or block.proj_size != 0):
        raise ValueError('expected a plain 2-layer batch-first unidirectional LSTM with bias, '
                         'zero dropout and no projection')
    if not isinstance(inputs, Tensor) or inputs.ndim != 3 or 0 in inputs.shape[:2]:
        raise ValueError('inputs must have nonempty batch and token axes and rank 3')
    batch, tokens, _ = inputs.shape
    width = block.hidden_size
    device = inputs.device
    inputs = _fp32_tensor(inputs, 'inputs', (batch, tokens, block.input_size), device)
    if (not isinstance(native, tuple) or len(native) != 2
            or not isinstance(native[1], tuple) or len(native[1]) != 2):
        raise ValueError('expected native (output, (hidden, cell))')
    output = _fp32_tensor(native[0], 'native output', (batch, tokens, width), device)
    hidden = _fp32_tensor(native[1][0], 'native hidden', (2, batch, width), device)
    cell = _fp32_tensor(native[1][1], 'native cell', (2, batch, width), device)

    # Keep the replay in FP32 even when the caller has ambient autocast enabled.
    with torch.autocast(device_type=device.type, enabled=False):
        seq0, c0, gates0 = _replay_layer(block, 0, inputs)
        seq1, c1, gates1 = _replay_layer(block, 1, seq0)
        errors = {
            'output': _max_abs_error('output', seq1, output),
            'hidden': _max_abs_error('hidden', torch.stack((seq0[:, -1], seq1[:, -1])), hidden),
            'cell': _max_abs_error('cell', torch.stack((c0, c1)), cell),
        }
        return {'layers': [_summarize(gates0), _summarize(gates1)], 'native_max_abs_error': errors}
