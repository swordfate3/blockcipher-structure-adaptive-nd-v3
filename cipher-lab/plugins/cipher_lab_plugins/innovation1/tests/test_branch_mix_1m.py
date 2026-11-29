"""Guarded checks for the fixed-pair mixture experiment."""
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from cipher_lab_plugins.innovation1.config import load_config
from cipher_lab_plugins.innovation1.four_single import interleave_config as cfg
from cipher_lab_plugins.innovation1.four_single import models
from cipher_lab_plugins.innovation1.four_single.config import estimate
from cipher_lab_plugins.innovation1.four_single.interleave_runtime import (
    InterleaveRuntime,
    assemble_pools,
)
from cipher_lab_plugins.innovation1.four_single.models import geometry
from cipher_lab_plugins.innovation1.serial_bc.data import SerialPools
from cipher_lab_plugins.innovation1.single_pair.models import shared_logits
from plugin_isolation import forbidden
from torch import Tensor, nn

from cipher_lab.representations.tasks import public_features


@pytest.mark.parametrize('arm', ['fixed', 'learned'])
def test_matched_recipe(arm: str) -> None:
    recipe = cfg.BRANCH_MIX_RECIPES[arm]
    assert load_config(Path(f'configs/innovation1-branch-mix-1m-{arm}.json')) is recipe
    cfg.official(recipe, recipe.run_id)
    sizing = estimate(recipe)
    assert sizing['optimizer_updates'] == 7200 and sizing['forward_rows'] == 41048576
    assert sizing['real_blocks'] == 0 and sizing['retries'] == 0
    assert recipe.training.epochs == recipe.cosine_epochs == 10
    reader = assemble_pools(recipe, lambda: None)
    assert type(reader) is SerialPools
    assert reader.serial.namespace == cfg.STRUCTURE_INTERLEAVE.subset_recipe().namespace
    assert recipe.archive_reader_recipe() == cfg.STRUCTURE_INTERLEAVE.archive_reader_recipe()
    raw = recipe.to_dict()
    assert raw['geometry'] == cfg.WORD_RETRY.to_dict()['geometry']
    assert raw['selection']['early_stopping'] is False


def test_matched_initialization_and_pair_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = object.__new__(InterleaveRuntime)
    runtime.contract = cfg.WORD_RETRY
    reference = runtime._build()
    runtime.contract = cfg.BRANCH_MIX_RECIPES['fixed']
    fixed = runtime._build()
    runtime.contract = cfg.BRANCH_MIX_RECIPES['learned']
    learned = runtime._build()
    assert geometry(fixed) == geometry(learned) == geometry(reference)
    for name, p in learned.named_parameters():
        assert torch.equal(p, fixed.get_parameter(name))
        if not name.startswith('shared.router.'):
            assert torch.equal(p, reference.get_parameter(name))
    for arm in (fixed, learned):
        final = arm.shared.router.gate[-1]
        assert isinstance(final, nn.Linear)
        assert torch.count_nonzero(final.weight) == 0
        assert final.bias is not None and torch.count_nonzero(final.bias) == 0
    monkeypatch.setattr(fixed.shared.router.gate, 'forward', forbidden)
    scores = torch.tensor([99., 0., 0.], requires_grad=True)
    gate = Mock(return_value=scores)
    monkeypatch.setattr(learned.shared.router.gate, 'forward', gate)
    public = torch.tensor(public_features('SIMON'))
    a, b = fixed._route(public), learned._route(public)
    assert a.indices.tolist() == b.indices.tolist() == [1, 2]
    assert a.weights.tolist() == b.weights.tolist() == [.5, .5]
    assert not a.weights.requires_grad and b.weights.grad_fn is not None
    assert gate.call_args.args[0] is public
    gate.return_value = torch.tensor([99., 1., 0.])
    assert learned._route(public).weights[0].item() > .5


@pytest.mark.parametrize('arm', ['fixed', 'learned'])
def test_loss_depends_on_gate_only_in_learned_arm(
        arm: str, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = object.__new__(InterleaveRuntime)
    runtime.contract = cfg.BRANCH_MIX_RECIPES[arm]
    model = runtime._build()
    final = model.shared.router.gate[-1]
    assert isinstance(final, nn.Linear) and final.bias is not None

    def synthetic_logits(shared: Any, slots: Tensor, public: Tensor, **kwargs: Any) -> Tensor:
        fake = SimpleNamespace(
            representation=lambda *a, **kw: SimpleNamespace(canonical=slots, channel=slots),
            stems={}, spec=shared.spec, suffix=lambda x: x,
            readout=SimpleNamespace(base=lambda x: x[:, :1], residual=lambda x: x[:, :1] * 0))
        return cast(Tensor, shared_logits(fake, slots, public, **kwargs))

    def gather(raw: Tensor, channel: Tensor, table: Tensor, *, stem_name: str = 'nibble') -> Tensor:
        return raw.new_full((1, 4, 96, 64), 2. if stem_name == 'word' else 0.)

    monkeypatch.setattr(models, 'shared_logits', synthetic_logits)
    monkeypatch.setattr(model, '_gather', gather)
    # Only the synthetic gate bias contributes gradients in this toy forward.
    monkeypatch.setattr(model.shared.router.gate, 'forward', lambda _: final.bias)
    bits = torch.zeros((4, 1, 2, 64))
    public = torch.tensor(public_features('SIMON'))

    def score() -> Tensor:
        logits = model(bits, public, rounds=13)
        return torch.nn.functional.softplus(-logits).mean()

    loss = score()
    assert loss.item() == pytest.approx(torch.nn.functional.softplus(torch.tensor(-1.)).item())
    assert loss.requires_grad is (arm == 'learned')
    with torch.no_grad():
        final.bias[1] = .01
        upper = score().item()
        final.bias[1] = -.01
        lower = score().item()
    expected_slope = -.13447071 if arm == 'learned' else 0.
    assert (upper - lower) / .02 == pytest.approx(expected_slope, abs=2e-5)
