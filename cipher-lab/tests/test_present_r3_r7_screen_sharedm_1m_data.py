"""Synthetic replay, append and screening checks for the expanded R3R7 pool."""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present_r3_key_control import data as historical
from cipher_lab_plugins.direct_block.present_r3_r7_screen import config, data
from cipher_lab_plugins.direct_block.present_w3_10_pair import data as pair_data
from numpy.typing import NDArray
from test_present_r3_r7_screen_data import (
    _CORRECT,
    _DISTILL,
    _HISTORY,
    _NEW,
    _NEW_DOMAIN,
    _NEW_SEED,
    _OLD_B,
    _PREVIOUS_PAIR,
    _bits,
    _digest,
    _fake3,
    _fake7,
    _fake7_from3,
    _fake_cipher,
    _fake_resume,
    _labels,
    _ledger,
    _meter,
    _words,
)
from test_present_r3_r7_screen_data import bound as bound

from cipher_lab.ciphers import present_prefix
from cipher_lab.execution import Meter

_APPEND_DOMAIN = 'synthetic/r3r7/append'
_APPEND_ROWS = 6
_QUOTA = 5
_OLD_QUOTA = 2
_BAD_SHA = '0' * 64
_sample = pair_data._sample
Words = NDArray[np.uint64]


@dataclass
class Case:
    recipe: data.Expansion
    append: Words
    calls: list[tuple[str, int, int, str]]
    correct: set[int]

    def predict(self, inputs: data.Floats) -> data.Floats:
        words = _words(inputs.astype(np.uint8))
        states = _fake3(words)
        states[~np.isin(words, np.array(sorted(self.correct), dtype=np.uint64))] ^= np.uint64(1)
        return np.where(_bits(states), np.float32(1), np.float32(-1)).astype(np.float32)


def _selection(points: Words, quota: int, valid: set[int] | None = None) -> Words:
    """Independent oracle retaining candidate order within each label."""
    labels = _labels(points)[:, 0]
    return np.concatenate([
        np.asarray([pair for pair, label in zip(points, labels, strict=True)
                    if label == value and (valid is None or all(int(x) in valid for x in pair))],
                   dtype=np.uint64)[:quota] for value in (1, 0)])


def _points(*panels: dict[str, Words]) -> set[int]:
    return {int(word) for panel in panels for part in panel.values() for word in part.flat}


@pytest.fixture
def case(bound: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> Case:
    # Make the old panels' on-disk order differ from positive-then-negative TRAIN.
    train = _NEW['train'][[4, 0, 1, 5, 6, 2, 3, 7]]
    monkeypatch.setitem(_NEW, 'train', train)
    replayed = _points(_HISTORY, _OLD_B, _PREVIOUS_PAIR, _DISTILL, _NEW)
    append = _sample('train', _NEW_SEED, _APPEND_ROWS, set(replayed), _meter(), _APPEND_DOMAIN)
    calls: list[tuple[str, int, int, str]] = []
    replay_sample = pair_data._sample

    def sample(split: str, seed: int, rows: int, seen: set[int], meter: Meter,
               domain: str) -> Words:
        if domain in (_NEW_DOMAIN, _APPEND_DOMAIN):
            calls.append((split, seed, rows, domain))
        if domain == _APPEND_DOMAIN:
            assert seen == replayed
            return _sample(split, seed, rows, seen, meter, domain)
        return replay_sample(split, seed, rows, seen, meter, domain)

    monkeypatch.setattr(pair_data, '_sample', sample)
    recipe = data.Expansion(
        len(train) + len(append), _QUOTA, _APPEND_DOMAIN,
        {split: _digest(points) for split, points in _NEW.items()},
        {'baseline': _digest(_selection(train, _OLD_QUOTA)),
         'screened': _digest(_selection(train, _OLD_QUOTA, _CORRECT))},
    )
    return Case(recipe, append, calls, _CORRECT | _points({'append': append}))


def _no_student(*args: object) -> None:
    pytest.fail('student features were materialized before screening validation')


def test_oversized_expansion_is_rejected_before_replay(
        case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_replay(*args: object) -> None:
        pytest.fail('oversized candidate pool reached replay')

    monkeypatch.setattr(historical, '_plaintext', no_replay)
    recipe = replace(case.recipe, candidates=512_002)
    with pytest.raises(ValueError, match='invalid screening expansion recipe'):
        data.production(_meter(), _ledger(), expansion=recipe)
    assert not case.calls


@pytest.mark.parametrize('split', ('train', 'dev', 'test'))
def test_panel_pin_must_match_before_append(case: Case, split: str) -> None:
    recipe = replace(case.recipe, panel_sha256={**case.recipe.panel_sha256, split: _BAD_SHA})
    meter, work = _meter(), _ledger()
    with pytest.raises(ValueError, match='old screening panel.*digest'):
        data.production(meter, work, expansion=recipe)
    assert [call[0] for call in case.calls] == ['train', 'dev', 'test']
    assert all(call[-1] == _NEW_DOMAIN for call in case.calls)
    assert work == _ledger()


@pytest.mark.parametrize('arm', ('baseline', 'screened'))
def test_old_arm_pin_must_match_before_features(
        case: Case, monkeypatch: pytest.MonkeyPatch, arm: str) -> None:
    old = _selection(_NEW['train'], _OLD_QUOTA, _CORRECT if arm == 'screened' else None)
    wrong_order = _digest(np.concatenate((old[_OLD_QUOTA:], old[:_OLD_QUOTA])))
    recipe = replace(case.recipe, train_sha256={**case.recipe.train_sha256, arm: wrong_order})
    monkeypatch.setattr(data, '_student', _no_student)
    panels = data.production(_meter(), _ledger(), expansion=recipe)
    with pytest.raises(ValueError, match=f'old selected TRAIN.*{arm}.*digest'):
        panels.train(case.predict)


@pytest.mark.parametrize('reuse', (101, 711, 521, 601, 1000, 1200, 1300, None))
def test_append_rejects_any_endpoint_overlap(
        case: Case, monkeypatch: pytest.MonkeyPatch, reuse: int | None) -> None:
    sample_original = pair_data._sample

    def sample(split: str, seed: int, rows: int, seen: set[int], meter: Meter,
               domain: str) -> Words:
        if domain != _APPEND_DOMAIN:
            return sample_original(split, seed, rows, seen, meter, domain)
        append = case.append.copy()
        append[-1, 1] = np.uint64(reuse if reuse is not None else append[0, 0])
        # Even if the sampler inserts these endpoints into seen, collisions must fail.
        seen.update(int(word) for word in append.flat)
        return append

    monkeypatch.setattr(pair_data, '_sample', sample)
    with pytest.raises(ValueError, match='append.*overlap'):
        data.production(_meter(), _ledger(), expansion=case.recipe)


def test_screened_class_quota_fails_with_coverage(
        case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    left = int(case.append[_labels(case.append)[:, 0] == 1][0, 0])
    case.correct.remove(left)
    monkeypatch.setattr(data, '_student', _no_student)
    panels = data.production(_meter(), _ledger(), expansion=case.recipe)
    with pytest.raises(data.ScreeningError, match='quota') as caught:
        panels.train(case.predict)
    classes = cast(dict[str, dict[str, int]], caught.value.audit['classes'])
    assert classes['positive']['screened_selected'] == _QUOTA - 1
    assert classes['negative']['screened_selected'] == _QUOTA


def test_old_screened_prefix_cannot_spill_into_append(
        case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    # Four correct positives remain in total, but only one in the original pool.
    case.correct.remove(1000)
    recipe = replace(case.recipe, select_per_class=4)
    monkeypatch.setattr(data, '_student', _no_student)
    panels = data.production(_meter(), _ledger(), expansion=recipe)
    with pytest.raises(ValueError, match='old selected TRAIN.*screened.*original'):
        panels.train(case.predict)


def _features(blocks: Words) -> NDArray[np.uint8]:
    flat = blocks.reshape(-1)
    return np.concatenate((_bits(flat[::2]), _bits(flat[1::2])), axis=1)


def test_expanded_order_features_deferred_test_and_chunk_accounting(
        case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    cipher_calls: dict[int, list[int]] = {3: [], 7: []}
    resume_calls: list[int] = []
    predict_calls: list[int] = []

    def cipher(words: Words, key: tuple[int, int, int], rounds: tuple[int, ...]) -> Words:
        assert len(rounds) == 1
        cipher_calls[rounds[0]].append(len(words))
        return _fake_cipher(words, key, rounds)

    def resume(words: Words, key: tuple[int, int, int]) -> Words:
        resume_calls.append(len(words))
        return _fake_resume(words, key)

    def predict(inputs: data.Floats) -> data.Floats:
        predict_calls.append(len(inputs))
        return case.predict(inputs)

    monkeypatch.setattr(config, 'BATCH_SIZE', 6)
    monkeypatch.setattr(data, '_CHUNK_ROWS', 5)
    monkeypatch.setattr(present_prefix, 'encrypt_prefixes', cipher)
    monkeypatch.setattr(data, 'resume_r3_to_r7', resume)
    meter, work = _meter(), _ledger()
    panels = data.production(meter, work, expansion=case.recipe)
    assert case.calls == [(split, _NEW_SEED, len(_NEW[split]), _NEW_DOMAIN)
                          for split in ('train', 'dev', 'test')] + [
                              ('train', _NEW_SEED, _APPEND_ROWS, _APPEND_DOMAIN)]
    assert work == _ledger() and cipher_calls == {3: [], 7: []} and not resume_calls
    candidates = np.concatenate((_NEW['train'], case.append))
    assert len(_points({'train': candidates})) == candidates.size
    assert int(_labels(case.append).sum()) == _APPEND_ROWS // 2
    candidate_sha = _digest(candidates)
    assert panels.audit['expansion'] == {
        'old_split_endpoints_sha256': case.recipe.panel_sha256,
        'append_endpoints_sha256': _digest(case.append),
        'append_domain': _APPEND_DOMAIN,
        'append_candidates': _APPEND_ROWS,
    }
    assert panels.audit['split_endpoints_sha256'] == {
        **case.recipe.panel_sha256, 'train': candidate_sha}
    assert panels.audit['split_rows'] == {'train': 2 * _QUOTA, 'dev': 4, 'test': 4}
    assert panels.audit['select_per_class'] == _QUOTA
    assert panels.audit['train_candidates'] == len(candidates)

    batch = panels.train(predict)
    assert batch.audit['expansion'] == {'old_train_endpoints_sha256': case.recipe.train_sha256}
    assert batch.audit['candidate_endpoints_sha256'] == candidate_sha
    assert panels.audit['candidate_endpoints_sha256'] == candidate_sha
    train_digests = cast(dict[str, str], batch.audit['train_endpoints_sha256'])
    for arm, panel in batch.panels.items():
        selected = _selection(candidates, _QUOTA, case.correct if arm == 'screened' else None)
        assert train_digests[arm] == _digest(selected)
        assert panel.labels[:, 0].tolist() == [1] * _QUOTA + [0] * _QUOTA
        flat = selected.reshape(-1)
        predicted = _fake3(flat)
        predicted[[int(word) not in case.correct for word in flat]] ^= np.uint64(1)
        assert np.array_equal(panel.features, _features(_fake7_from3(predicted)))
    classes = cast(dict[str, dict[str, int]], batch.audit['classes'])
    assert classes['positive'] == {
        'candidates': 7, 'correct_endpoints': 11, 'correct_pairs': 5,
        'consistent_r7_pairs': 5, 'baseline_selected': 5,
        'screened_selected': 5, 'selected_overlap': 3,
    }
    assert cipher_calls == {3: [5, 5, 5, 5, 5, 3], 7: [5, 5, 5, 5, 5, 3]}
    assert resume_calls == [5, 5, 5, 5, 5, 3]
    assert predict_calls == [6, 6, 6, 6, 4]
    assert work == dict.fromkeys(work, candidates.size)

    for split in ('dev', 'test'):
        panel = panels.panel(split)
        assert np.array_equal(panel.labels, _labels(_NEW[split]))
        assert np.array_equal(panel.features, _features(_fake7(_NEW[split].reshape(-1))))
        with pytest.raises(ValueError, match='already requested'):
            panels.panel(split)
    assert cipher_calls[7] == [5, 5, 5, 5, 5, 3, 5, 3, 5, 3]
    assert work == {key: candidates.size + (16 if key.endswith('direct_r7_blocks') else 0)
                    for key in work}
    counts = meter.snapshot()
    for status in ('attempted', 'completed'):
        assert counts[f'{status}_real_blocks'] == 3 * candidates.size + 16
        assert counts[f'{status}_forward_rows'] == candidates.size


def test_resume_equality_checks_each_endpoint(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    pair = _NEW['train'][2]  # Only the left is predicted correctly; swap observed equality.
    left, right = _fake3(pair)

    def resume(words: Words, key: tuple[int, int, int]) -> Words:
        result = _fake_resume(words, key)
        result[words == left] ^= np.uint64(1)
        result[words == (right ^ np.uint64(1))] = _fake7(pair)[1]
        return result

    monkeypatch.setattr(data, 'resume_r3_to_r7', resume)
    monkeypatch.setattr(data, '_student', _no_student)
    panels = data.production(_meter(), _ledger(), expansion=case.recipe)
    with pytest.raises(ValueError, match='continuation'):
        panels.train(case.predict)
