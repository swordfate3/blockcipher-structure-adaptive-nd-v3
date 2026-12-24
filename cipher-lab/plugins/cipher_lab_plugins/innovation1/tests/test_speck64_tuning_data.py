from __future__ import annotations

import io
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from cipher_lab_plugins.innovation1.four_single.speck_config import SPECK_R7_DIFFALIGN
from cipher_lab_plugins.innovation1.four_single.speck_tuning_config import (
    LR_CANDIDATES,
    TUNING,
    SpeckTuningRecipe,
    final_fit,
    fit_recipe,
    official,
)
from cipher_lab_plugins.innovation1.four_single.speck_tuning_data import (
    FinalTest,
    encode_panel,
    fit_reader,
)
from cipher_lab_plugins.innovation1.layout_probe.reuse import PoolSourceError
from cipher_lab_plugins.innovation1.single_train.data import PairBatch, Provider
from cipher_lab_plugins.innovation1.tests.test_speck64_r7_40epoch import (
    ArtificialRng,
    _archive,
)


def test_fit_readers_restart_at_cycle_zero_and_recheck_only_old_train_dev(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old, original, train = _archive(tmp_path)
    recipe = replace(TUNING, training=replace(old.training, epochs=16))
    views = [replace(fit_recipe(recipe, fit), pool_source=old.pool_source)
             for fit in (*LR_CANDIDATES[:2], final_fit(LR_CANDIDATES[0]))]
    with pytest.raises(ValueError):
        official(replace(TUNING, pool_source=old.pool_source), TUNING.run_id)
    monkeypatch.setattr(np.random, 'default_rng', ArtificialRng)
    monkeypatch.setattr(Provider, '_generate', lambda *a, **k: pytest.fail('fresh panel'))
    opened: list[Path] = []
    original_open = Path.open

    def only_inputs(path: Path, *args: Any, **kwargs: Any) -> Any:
        assert path in original and args == ('rb',) and not kwargs
        opened.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', only_inputs)
    first, second, third = [fit_reader(view, lambda: None) for view in views]
    task = views[0].tasks[0]
    visited: list[str] = []
    dev, refs = first.bind(visited.append)
    assert refs['SPECK']['dev']['digest'] == dev['SPECK'].digest
    assert refs['SPECK']['train']['digest'] == train.digest
    first.activate()
    batches = [first.train(task, cycle) for cycle in range(10)]
    first.release_train()
    with pytest.raises(ValueError):
        first.train(task, 10)
    good_dev, _ = second.bind(visited.append)
    second.activate()
    assert good_dev['SPECK'].digest == dev['SPECK'].digest
    with pytest.raises(ValueError):
        second.train(task, 10)
    assert [second.train(task, cycle).digest for cycle in range(10)] == [b.digest for b in batches]
    assert len(set(batch.digest for batch in batches[:9])) == 9
    second.release_train()
    dev_path = next(path for path in original if path.name == 'dev-SPECK.npz')
    with original_open(dev_path, 'wb') as stream:
        stream.write(original[dev_path][:-1] + b'!')
    with pytest.raises(PoolSourceError):
        third.bind(visited.append)
    allowlist = ['run.json', 'train-SPECK.npz', 'dev-SPECK.npz']
    assert [p.name for p in opened] == allowlist * 3
    assert visited == ['SPECK'] * 3


def _recipe() -> SpeckTuningRecipe:
    return replace(TUNING, training=replace(TUNING.training, batch_groups=4,
        batches_per_epoch=9, dev_groups=4, test_groups=8, eval_batch_groups=4))


def _panel(recipe: SpeckTuningRecipe, split: str = 'test', namespace: str | None = None,
           *, index: int = 0, groups: int = 8) -> PairBatch:
    return PairBatch(np.zeros((groups, 1, 2, 8), dtype=np.uint8),
        np.tile(np.array([[0], [1]], dtype=np.uint8), (groups // 2, 1)), split, index,
        recipe.namespace if namespace is None else namespace)


def _proof() -> dict[str, Any]:
    return dict(fit=final_fit(LR_CANDIDATES[0]).to_dict(), checkpoint_slot='M-final-best',
        checkpoint_sha256='a' * 64,
        checkpoint_bytes=4421741, epoch=13, dev_bce=.19, model_preserved=True,
        optimizer_preserved=True, optimizer_rebuilt=False, optimizer_rewound=False,
        parameter_bindings_preserved=True, optimizer_signature_before='b' * 64,
        optimizer_signature_after='b' * 64, parameters_with_state=64,
        parameters_without_state=13)


@pytest.mark.parametrize('fail_at', ['never', 'check', 'chunk'])
def test_global_test_consumed_before_check_or_provider_even_on_failure(
        fail_at: str, monkeypatch: pytest.MonkeyPatch) -> None:
    recipe = _recipe()
    fit = final_fit(LR_CANDIDATES[0])
    events: list[str] = []
    progress: list[int] = []
    attempt = False

    class Meter:
        def check(self) -> None:
            assert gate.consumed
            events.append('check')
            if fail_at == 'check':
                raise RuntimeError('fake limit')

        def reserve(self, kind: str, count: int) -> None:
            pytest.fail('no real sampling')

        def complete(self, kind: str, count: int) -> None:
            pytest.fail('no real sampling')

    meter = Meter()

    def poison(*args: Any, **kwargs: Any) -> Any:
        pytest.fail('no cipher, private entropy or screen TEST')

    def generate(provider: Provider, split: str, index: int, groups: int) -> PairBatch:
        assert attempt and split == 'test' and groups == 4
        assert provider.meter is meter
        assert provider.oracle is poison and provider.private is poison
        assert provider.task == recipe.tasks[0] and provider.task.rounds == 7
        assert provider.recipe is recipe
        assert provider._streams.namespace == recipe.namespace
        events.append(f'chunk:{index}')
        if fail_at == 'chunk':
            raise RuntimeError('fake generation failure')
        return _panel(recipe, index=index, groups=groups)

    monkeypatch.setattr(Provider, '_generate', poison)
    gate = FinalTest(recipe, poison, poison, meter)
    with pytest.raises(ValueError):
        gate.test(LR_CANDIDATES[0], 6, _proof(), progress.append)
    with pytest.raises(ValueError):
        gate.test(fit, 15, _proof(), progress.append)
    with pytest.raises(ValueError):
        gate.test(fit, 16, dict(_proof(), model_preserved=False), progress.append)
    with pytest.raises(ValueError):
        gate.test(final_fit(LR_CANDIDATES[1]), 16, _proof(), progress.append)
    assert events == [] and not gate.consumed
    attempt = True
    monkeypatch.setattr(Provider, '_generate', generate)
    if fail_at == 'never':
        panel = gate.test(fit, 16, _proof(), progress.append)
        assert panel.namespace == recipe.namespace and panel.groups == 8 and panel.split == 'test'
        assert progress == [1, 2]
    else:
        with pytest.raises(RuntimeError):
            gate.test(fit, 16, _proof(), progress.append)
        assert progress == []
    assert gate.consumed
    with pytest.raises(ValueError):
        gate.test(fit, 16, _proof(), progress.append)
    assert events == {'never': ['check', 'chunk:0', 'chunk:1'], 'check': ['check'],
                      'chunk': ['check', 'chunk:0']}[fail_at]


def test_final_panel_codec_binds_new_owner_task_fit_and_exact_scored_arrays() -> None:
    recipe = _recipe()
    fit = final_fit(LR_CANDIDATES[0])
    panel = _panel(recipe)
    source = {'artificial/new.py': '5' * 64}
    logits = np.arange(8, dtype=np.float64).reshape(8, 1)
    best = _proof()
    raw = encode_panel(panel, recipe, fit, source, logits=logits, best=best)
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        assert set(archive.files) == {'metadata', 'ciphertext', 'labels', 'logits'}
        metadata = json.loads(archive['metadata'].tobytes())
        assert metadata == dict(schema=2, family='speck64-tuning-M', method=recipe.method,
            run_id=recipe.run_id, recipe=recipe.to_dict(), backend='ciphers', source=source,
            cipher='SPECK', task=vars(recipe.tasks[0]), fit=fit.to_dict(), split='test',
            namespace=recipe.namespace, digest=panel.digest, rows=8,
            encoding='packed-msb0-single-pair-v1', best=best)
        assert np.array_equal(archive['ciphertext'], panel.ciphertext)
        assert np.array_equal(archive['labels'], panel.labels)
        assert np.array_equal(archive['logits'], logits)
    for wrong in (_panel(recipe, 'dev'), _panel(recipe, 'train'),
                  _panel(recipe, namespace=SPECK_R7_DIFFALIGN.namespace), _panel(recipe, index=1),
                  _panel(recipe, groups=4)):
        with pytest.raises(ValueError):
            encode_panel(wrong, recipe, fit, source, logits=logits, best=best)
    for wrong_logits in (logits.astype(np.float32), logits[:, 0], np.full((8, 1), np.nan)):
        with pytest.raises(ValueError):
            encode_panel(panel, recipe, fit, source, logits=cast(Any, wrong_logits), best=best)
    with pytest.raises(ValueError):
        encode_panel(panel, recipe, LR_CANDIDATES[0], source, logits=logits, best=best)
