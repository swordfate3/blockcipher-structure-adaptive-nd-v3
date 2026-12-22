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


@pytest.mark.parametrize(
    ('channels_in', 'length', 'expected_params'),
    [
        (2, 64, 100_641),
        (3, 64, 106_785),
        (6, 32, 106_785),
        (7, 32, 109_857),
        (12, 16, 106_785),
    ],
)
def test_mlp_exact_parameter_counts_and_layer_geometry(
    channels_in: int, length: int, expected_params: int
) -> None:
    from cipher_lab_plugins.cross_rep.model import (
        MLP_HIDDEN_DIM,
        MLP_STEM_DIM,
        UnifiedRepMLP,
        _MLPResidual,
    )

    with torch.device('meta'):
        model = UnifiedRepMLP(channels_in=channels_in, length=length)

    assert model.parameter_count() == expected_params
    assert sum(p.numel() for p in model.parameters()) == expected_params
    assert model.input_dim == channels_in * length
    assert not any(isinstance(m, nn.Conv1d) for m in model.modules())
    stem_lin = model.stem[0]
    assert isinstance(stem_lin, nn.Linear) and tuple(stem_lin.weight.shape) == (
        MLP_STEM_DIM,
        channels_in * length,
    )
    res_blocks = [m for m in model.trunk if type(m) is _MLPResidual]
    assert len(res_blocks) == 2
    linear_shapes = [tuple(m.weight.shape) for m in model.readout if isinstance(m, nn.Linear)]
    assert linear_shapes == [(64, MLP_HIDDEN_DIM), (1, 64)]


def test_mlp_paired_init_and_exact_permutation_equivalence() -> None:
    from cipher_lab_plugins.cross_rep.model import UnifiedRepMLP
    from cipher_lab_plugins.cross_rep.representations import (
        encode_representation,
        present_bit_permutation,
    )

    models = [
        UnifiedRepMLP(channels_in=c, length=length)
        for c, length in ((2, 64), (3, 64), (6, 32), (7, 32))
    ]
    for index, model in enumerate(models):
        model.initialize_paired(shared_seed=26122201, adapter_seed=26122210 + index)

    hashes = [model.trunk_readout_sha256() for model in models]
    assert len(set(hashes)) == 1
    assert len({model.all_parameters_sha256() for model in models}) == len(models)

    # Exact permutation equivalence across R0+ (3x64), R1 (3x64 permuted), and R2 (6x32 reshaped).
    gen = torch.Generator(device='cpu').manual_seed(42)
    raw_bits = torch.randint(0, 2, (8, 1, 2, 64), generator=gen).float()
    perm64 = present_bit_permutation()
    x_r0p = encode_representation(raw_bits, 'R0+')
    x_r1 = encode_representation(raw_bits, 'R1', permutation=perm64)
    x_r2 = encode_representation(raw_bits, 'R2')

    # Verify R1 and R2 flattened inputs are exact bijections of flattened R0+.
    idx_r0p = torch.arange(192, dtype=torch.long).reshape(3, 64)
    p_tensor = torch.tensor(perm64, dtype=torch.long)
    perm_r1 = idx_r0p.index_select(-1, p_tensor).reshape(-1)
    left = idx_r0p[0, :32]
    right = idx_r0p[0, 32:]
    o_left = idx_r0p[1, :32]
    o_right = idx_r0p[1, 32:]
    dl = idx_r0p[2, :32]
    dr = idx_r0p[2, 32:]
    perm_r2 = torch.stack((left, right, o_left, o_right, dl, dr), dim=0).reshape(-1)
    assert torch.equal(x_r0p.reshape(8, 192)[:, perm_r1], x_r1.reshape(8, 192))
    assert torch.equal(x_r0p.reshape(8, 192)[:, perm_r2], x_r2.reshape(8, 192))

    m_r0p = UnifiedRepMLP(channels_in=3, length=64)
    m_r1 = UnifiedRepMLP(channels_in=3, length=64)
    m_r2 = UnifiedRepMLP(channels_in=6, length=32)
    m_r0p.initialize_paired(shared_seed=26122201, adapter_seed=26122211)
    m_r1.load_state_dict(m_r0p.state_dict())
    m_r2.load_state_dict(m_r0p.state_dict())
    with torch.no_grad():
        lin0 = m_r0p.stem[0]
        lin1 = m_r1.stem[0]
        lin2 = m_r2.stem[0]
        assert isinstance(lin0, nn.Linear)
        assert isinstance(lin1, nn.Linear)
        assert isinstance(lin2, nn.Linear)
        lin1.weight.copy_(lin0.weight[:, perm_r1])
        lin2.weight.copy_(lin0.weight[:, perm_r2])
        # Verify exact algebraic stem equivalence without invoking real nn.Module forward.
        x0_np = x_r0p.reshape(8, 192).numpy()
        x1_np = x_r1.reshape(8, 192).numpy()
        x2_np = x_r2.reshape(8, 192).numpy()
        w0_np = lin0.weight.numpy()
        w1_np = lin1.weight.numpy()
        w2_np = lin2.weight.numpy()
        assert torch.allclose(
            torch.from_numpy(x0_np @ w0_np.T), torch.from_numpy(x1_np @ w1_np.T), atol=1e-6
        )
        assert torch.allclose(
            torch.from_numpy(x0_np @ w0_np.T), torch.from_numpy(x2_np @ w2_np.T), atol=1e-6
        )
    assert m_r0p.trunk_readout_sha256() == m_r1.trunk_readout_sha256()
    assert m_r0p.trunk_readout_sha256() == m_r2.trunk_readout_sha256()

    for bad_c, bad_l in ((1, 64), (4, 64), (2, 32), (True, 64)):
        with pytest.raises(ValueError, match='UNIFIED_REP_SHAPE'):
            UnifiedRepMLP(channels_in=bad_c, length=bad_l)
