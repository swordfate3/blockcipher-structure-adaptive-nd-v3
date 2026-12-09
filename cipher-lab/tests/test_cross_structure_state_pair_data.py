"""Task B fixture checks using scripted words, fake keys, and artificial continuations."""
from __future__ import annotations

import json
import secrets
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from hashlib import sha256
from types import ModuleType

import numpy as np
import pytest
from cipher_lab_plugins.direct_block import fit
from cipher_lab_plugins.direct_block.cross_structure_state_pair import config, data
from numpy.typing import NDArray

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

Words = NDArray[np.uint64]
_ROWS = {'train': 4, 'dev': 2, 'test': 6}
_DELTA = 1 << 63
_KEY = bytes(range(16))


def _meter(blocks: int = 64) -> Meter:
    clocks = Clocks(wall=lambda: 0., cpu=lambda: 0.,
                    utc=lambda: datetime(2030, 1, 1, tzinfo=UTC))
    policy = Policy(2, 1., 1., '2030-01-01T01:00:00Z', real_blocks=blocks,
                    null_words=0, rss_stop_bytes=1, output_bytes=0,
                    optimizer_updates=0, forward_rows=0)
    return Meter(policy, clocks, lambda: 0)


class Script:
    def __init__(self, candidates: Iterator[int]) -> None:
        self.candidates = candidates

    def integers(self, low: int, high: int, *, size: tuple[int, int],
                 dtype: type[np.uint64]) -> Words:
        assert (low, high, dtype) == (0, 1 << 64, np.uint64)
        return np.array([[next(self.candidates) for _ in range(size[1])]
                         for _ in range(size[0])], dtype=np.uint64)

    def permutation(self, rows: int) -> NDArray[np.intp]:
        return np.arange(rows - 1, -1, -1, dtype=np.intp)


class Fixture:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.candidates = {
            ('train', 'positive'): [10, 11], ('train', 'negative'): [20, 2, 21, 2],
            # Both a prior left and a prior right must exclude the candidate row.
            ('dev', 'positive'): [10, 30], ('dev', 'negative'): [18, 4, 40, 4],
            ('test', 'positive'): [30, 50, 50, 60],
            # Reject prior endpoints and invalid masks. Keep duplicate rows and
            # states shared with positive TEST rows, including in the other column.
            ('test', 'negative'): [50, 0, 60, _DELTA, 48, 28, 44, 1, 42, 6,
                                   50, 4, 50, 4, 61, 1],
        }
        self.draws: list[tuple[str, str]] = []
        self.calls: list[tuple[int, Words]] = []
        self.key_lengths: list[int] = []
        monkeypatch.setattr(config, 'SPLIT_ROWS', dict(_ROWS))
        monkeypatch.setattr(config, 'CHUNK_ROWS', 3)
        monkeypatch.setattr(config, 'SPLIT_SEED', 20261209)
        monkeypatch.setattr(config, 'DOMAIN', 'fixture/state-pair')
        monkeypatch.setattr(config, 'DIFFERENCES', {'simon': _DELTA})
        suffix = ModuleType('cipher_lab.ciphers.suffix64')
        monkeypatch.setattr(suffix, 'KEY_BYTES', {'simon': len(_KEY)}, raising=False)
        monkeypatch.setattr(suffix, 'continue_blocks', self.continue_blocks, raising=False)
        monkeypatch.setattr(suffix, 'verify_public', self.fail, raising=False)
        monkeypatch.setitem(sys.modules, suffix.__name__, suffix)
        monkeypatch.setattr(secrets, 'token_bytes', self.key)
        monkeypatch.setattr(data, '_stream', self.stream)

    @staticmethod
    def fail(*args: object) -> None:
        pytest.fail('KAT belongs to the caller')

    def key(self, size: int) -> bytes:
        self.key_lengths.append(size)
        return _KEY

    def stream(self, seed: int, domain: str, cipher: str, split: str, purpose: str) -> Script:
        assert (seed, domain, cipher) == (20261209, 'fixture/state-pair', 'simon')
        self.draws.append((split, purpose))
        return Script(iter(self.candidates.get((split, purpose), [])))

    def continue_blocks(self, cipher: str, states: Words, key: bytes, rounds: int) -> Words:
        assert cipher == 'simon' and key == _KEY and 0 < len(states) <= 3
        assert states.ndim == 1 and states.dtype == np.uint64 and not states.flags.writeable
        self.calls.append((rounds, states.copy()))
        return states ^ np.uint64(rounds)


@pytest.fixture
def fixture(monkeypatch: pytest.MonkeyPatch) -> Fixture:
    return Fixture(monkeypatch)


def _unpack(panel: fit.BatchPanel, order: NDArray[np.intp]) -> tuple[Words, NDArray[np.uint8]]:
    inputs, labels = panel.batch(order)
    assert inputs.dtype == np.float32 and inputs.shape == (len(order), 128)
    assert np.all((inputs == 0) | (inputs == 1))
    words = np.packbits(inputs.astype(np.uint8), bitorder='big', axis=1)
    return words.view('>u8').astype(np.uint64), labels


def _digest(states: Words) -> str:
    return sha256(states.astype('<u8').tobytes()).hexdigest()


def test_late_split_alignment_disjointness_and_iid_duplicates(fixture: Fixture) -> None:
    meter = _meter()
    panels = data.production('simon', meter)
    assert fixture.key_lengths == [len(_KEY)] and not fixture.calls and not fixture.draws
    for split, rounds in [('test', 7), ('dev', 7), ('train', 8)]:
        with pytest.raises(ValueError):
            panels.panel(split, rounds)
    assert not fixture.draws and not fixture.calls
    expected = {
        'train': [(21, 23), (20, 22), (11, 11 ^ _DELTA), (10, 10 ^ _DELTA)],
        'dev': [(40, 44), (30, 30 ^ _DELTA)],
        'test': [(61, 60), (50, 54), (50, 54), (60, 60 ^ _DELTA),
                 (50, 50 ^ _DELTA), (50, 50 ^ _DELTA)],
    }
    all_states = []
    all_labels = []
    for split, rows in _ROWS.items():
        before = len(fixture.calls)
        arm7 = panels.panel(split, 7)
        assert {rounds for rounds, _ in fixture.calls[before:]} == {7}
        assert {s for s, _ in fixture.draws} == set(expected).intersection(panels.audit)
        before = len(fixture.draws)
        arm10 = panels.panel(split, 10)
        assert panels.panel(split, 7) is arm7 and len(fixture.draws) == before
        at = np.arange(rows, dtype=np.intp)
        assert len(arm10) == len(arm7) == rows
        assert arm7.labels is arm10.labels
        labels = np.array([0] * (rows // 2) + [1] * (rows // 2), dtype=np.uint8)[:, None]
        np.testing.assert_array_equal(arm7.labels, labels)
        assert arm7.labels.dtype == np.uint8 and not arm7.labels.flags.writeable
        states = np.array(expected[split], dtype=np.uint64)
        output_digests = {}
        for arm, rounds in [(arm7, 7), (arm10, 10)]:
            out = states ^ np.uint64(rounds)
            output_digests[f'c{rounds}'] = _digest(out)
            reverse = at[::-1]
            words, batch_labels = _unpack(arm, reverse)
            np.testing.assert_array_equal(words, out[reverse])
            np.testing.assert_array_equal(batch_labels, labels[reverse])
        audit = json.loads(json.dumps(panels.audit))[split]
        assert audit['state_pair_sha256'] == _digest(states)
        assert audit['label_sha256'] == sha256(labels.tobytes()).hexdigest()
        assert audit['output_sha256'] == output_digests
        assert audit['coverage']['positive_rows'] == audit['coverage']['negative_rows'] == rows // 2
        all_states.append(states)
        all_labels.append(labels)
    assert panels.audit['test'] == {
        'rows': 6, 'state_pair_sha256': _digest(all_states[-1]),
        'label_sha256': sha256(all_labels[-1].tobytes()).hexdigest(),
        'output_sha256': {f'c{r}': _digest(all_states[-1] ^ np.uint64(r)) for r in (7, 10)},
        'coverage': {
            'positive_rows': 3, 'negative_rows': 3, 'candidate_rows': 12,
            'prior_endpoint_rejections': 4, 'mask_rejections': 2,
            'within_split_endpoint_rejections': 0,
        },
    }
    assert panels.audit['split_rows'] == _ROWS
    assert panels.audit['rows'] == sum(_ROWS.values())
    assert panels.audit['state_pair_sha256'] == _digest(np.concatenate(all_states))
    assert panels.audit['label_sha256'] == sha256(np.concatenate(all_labels).tobytes()).hexdigest()
    assert meter.snapshot()['attempted_real_blocks'] == 4 * sum(_ROWS.values())
    assert meter.snapshot()['completed_real_blocks'] == 4 * sum(_ROWS.values())
    assert fixture.key_lengths == [len(_KEY)]


def test_attempt_is_charged_but_no_completion_on_bad_suffix(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    suffix = sys.modules['cipher_lab.ciphers.suffix64']
    monkeypatch.setattr(suffix, 'continue_blocks',
                        lambda cipher, states, key, rounds: states)
    meter = _meter()
    panels = data.production('simon', meter)
    with pytest.raises(ValueError, match='continuation'):
        panels.panel('train', 10)
    assert meter.snapshot()['attempted_real_blocks'] == 3
    assert meter.snapshot()['completed_real_blocks'] == 0
    with pytest.raises(ValueError):
        panels.panel('train', 10)
    assert meter.snapshot()['attempted_real_blocks'] == 3


def test_bounded_rejection_and_budget_stop(
    fixture: Fixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(data, '_MAX_REJECTIONS', 2)
    fixture.candidates['train', 'negative'] = [20, 0] * 4
    panels = data.production('simon', _meter())
    with pytest.raises(ValueError, match='draw ceiling'):
        panels.panel('train', 7)
    assert not fixture.calls and 'train' not in panels.audit
    fixture.candidates['train', 'negative'] = [20, 2, 21, 2]
    meter = _meter(blocks=2)
    panels = data.production('simon', meter)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        panels.panel('train', 7)
    assert not fixture.calls
