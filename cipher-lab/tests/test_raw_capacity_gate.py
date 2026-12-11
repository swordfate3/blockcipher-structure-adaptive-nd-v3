"""Parent-only construction/numel verification for the blocked capacity recipe."""
from __future__ import annotations

import os

import pytest


@pytest.mark.science
def test_raw_capacity_real_numel(request: pytest.FixtureRequest) -> None:
    assert os.environ.get('RAW_CAPACITY_GATE') == 'parent-attempt-1'
    assert len(request.session.items) == 1
    assert os.sched_getaffinity(0) == {0}
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(f'{name}_NUM_THREADS') == '1'
               for name in ('OMP', 'MKL', 'OPENBLAS', 'RAYON'))

    import torch
    from cipher_lab_plugins.arx_pairs.config import SKINNY_TASK
    from cipher_lab_plugins.arx_pairs.raw_capacity import EXECUTED_TARGET, HEAD_HIDDEN, assemble

    from cipher_lab.models.raw_capacity_resnet import RawCapacityResNet

    with torch.device('cpu'):
        for mode, expected in (('raw', 1_076_008), ('window', 1_072_166)):
            model, _, graph = assemble(mode, SKINNY_TASK)
            actual = sum(parameter.numel() for parameter in model.parameters())
            print(f'{mode}: numel={actual}, head_hidden={HEAD_HIDDEN[mode]}, '
                  f'graph={graph["sha256"]}')
            assert actual == graph['parameter_count'] == expected
            assert graph['executed_parameter_count'] == actual
            assert graph['head_hidden'] == HEAD_HIDDEN[mode]
            # The shared readout keeps SharedM's zero-initialised final layer, so the
            # initial logit is the base branch only; only the new stem is re-initialised.
            assert isinstance(model, RawCapacityResNet)
            readout = model.readout
            final = readout.residual[2]
            assert isinstance(final, torch.nn.Linear) and final.bias is not None
            assert float(final.weight.abs().sum()) == 0.
            assert float(final.bias.abs().sum()) == 0.
            assert float(readout.base.weight.abs().sum()) > 0.
            assert any(float(p.abs().sum()) > 0. for p in model.suffix.parameters())
            assert abs(actual - EXECUTED_TARGET) * 400 <= EXECUTED_TARGET
