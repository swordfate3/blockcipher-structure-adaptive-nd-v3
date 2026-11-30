import numpy as np
import pytest
import torch
from cipher_lab_plugins.direct_block.cube_compare.engine import TorchEngine


def test_public_tables() -> None:
    from cipher_lab_plugins.direct_block.round_scale.sharedm_model import build

    model = build(71)
    assert model.nibble_indices.shape == model.word_indices.shape == (32, 9)
    assert model.nibble_indices[0].tolist() == [32, 32, 32, 32, 0, 1, 32, 4, 5]
    assert model.nibble_indices[31].tolist() == [26, 27, 32, 30, 31, 32, 32, 32, 32]
    assert model.word_indices[0].tolist() == [0, 1, 8, 2, 11, 14, 15, 5, 16]
    assert model.word_indices[31].tolist() == [31, 16, 23, 17, 26, 29, 30, 20, 15]


def test_sharedm_bit_checkpoint() -> None:
    from cipher_lab_plugins.direct_block.round_scale.sharedm_model import build

    rng = torch.get_rng_state().clone()
    left, right = build(71), build(71)
    assert torch.equal(rng, torch.get_rng_state())
    assert sum(p.numel() for p in left.parameters() if p.requires_grad) == 872_578
    for name, value in left.state_dict().items():
        torch.testing.assert_close(value, right.state_dict()[name], rtol=0, atol=0)
    inputs = np.random.default_rng(7).integers(0, 2, (3, 32)).astype(np.float32)
    a = TorchEngine(left, torch.device('cpu'), width=32, identity='sharedm-fixture/r5')
    b = TorchEngine(right, torch.device('cpu'), width=32, identity='sharedm-fixture/r5')
    original = a.predict(inputs)
    assert original.shape == (3, 1)
    np.testing.assert_allclose(original[:1], a.predict(inputs[:1]), atol=1e-5)
    loss = a.train_forward(inputs)(np.ones((3, 1), dtype=np.uint8))
    assert np.isfinite(loss)
    assert all(p.grad is not None for p in left.parameters())
    a.update()
    updated = a.predict(inputs)
    assert not np.array_equal(original, updated)
    b.restore(a.dump())
    np.testing.assert_array_equal(updated, b.predict(inputs))
    with pytest.raises(ValueError, match='expected'):
        left(torch.zeros(3, 64))
