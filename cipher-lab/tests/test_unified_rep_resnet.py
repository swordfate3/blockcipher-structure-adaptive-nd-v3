"""Construction, parameter alignment and paired-init checks for UnifiedRepResNet."""
from __future__ import annotations

import pytest
import torch
from torch import nn


@pytest.mark.parametrize(
    ('channels_in', 'length', 'expected_params', 'expected_proj'),
    [
        (2, 64, 108_633, 8),
        (3, 64, 108_697, 8),
        (6, 32, 109_425, 16),
        (7, 32, 109_489, 16),
        (12, 16, 110_881, 32),
    ],
)
def test_exact_parameter_counts_and_layer_geometry(
    channels_in: int, length: int, expected_params: int, expected_proj: int
) -> None:
    from cipher_lab_plugins.cross_rep.model import (
        PROJECTION_FLAT,
        UnifiedRepResNet,
    )

    from cipher_lab.models.shared_m.components import Residual

    with torch.device('meta'):
        model = UnifiedRepResNet(channels_in=channels_in, length=length)

    assert model.parameter_count() == expected_params
    assert sum(p.numel() for p in model.parameters()) == expected_params
    assert model.channels_proj == expected_proj
    assert model.channels_proj * model.length == PROJECTION_FLAT == 512
    assert len(model.trunk) == 3 and all(type(block) is Residual for block in model.trunk)

    stem_conv = model.stem[0]
    proj_conv = model.projection[0]
    assert isinstance(stem_conv, nn.Conv1d) and tuple(stem_conv.weight.shape) == (
        64, channels_in, 1
    )
    assert isinstance(proj_conv, nn.Conv1d) and tuple(proj_conv.weight.shape) == (
        expected_proj, 64, 1
    )
    linear_shapes = [tuple(m.weight.shape) for m in model.readout if isinstance(m, nn.Linear)]
    assert linear_shapes == [(64, 512), (1, 64)]


def test_paired_initialization_matches_trunk_and_readout_across_shapes() -> None:
    from cipher_lab_plugins.cross_rep.model import UnifiedRepResNet

    models = [
        UnifiedRepResNet(channels_in=c, length=length)
        for c, length in ((2, 64), (3, 64), (6, 32), (7, 32))
    ]
    for index, model in enumerate(models):
        model.initialize_paired(shared_seed=26122101, adapter_seed=26122110 + index)

    hashes = [model.trunk_readout_sha256() for model in models]
    assert len(set(hashes)) == 1
    assert len({model.all_parameters_sha256() for model in models}) == len(models)

    # Different shared seed must change trunk+readout hash.
    other = UnifiedRepResNet(channels_in=2, length=64)
    other.initialize_paired(shared_seed=26122102, adapter_seed=26122110)
    assert other.trunk_readout_sha256() != hashes[0]

    # Same seeds on same shape must be deterministic.
    repeat = UnifiedRepResNet(channels_in=2, length=64)
    repeat.initialize_paired(shared_seed=26122101, adapter_seed=26122110)
    assert repeat.all_parameters_sha256() == models[0].all_parameters_sha256()


def test_invalid_shapes_and_seeds_rejected() -> None:
    from cipher_lab_plugins.cross_rep.model import UnifiedRepResNet

    for bad_c, bad_l in ((1, 64), (4, 64), (2, 32), (True, 64), (2, True), (27, 64)):
        with pytest.raises(ValueError, match='UNIFIED_REP_SHAPE'):
            UnifiedRepResNet(channels_in=bad_c, length=bad_l)

    model = UnifiedRepResNet(channels_in=2, length=64)
    for bad_seed in (-1, True, '1'):
        with pytest.raises(ValueError, match='UNIFIED_REP_SEED'):
            model.initialize_paired(shared_seed=bad_seed, adapter_seed=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match='UNIFIED_REP_SEED'):
            model.initialize_paired(shared_seed=1, adapter_seed=bad_seed)  # type: ignore[arg-type]
