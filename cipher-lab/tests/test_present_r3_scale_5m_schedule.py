"""Verify window scheduling using only synthetic rows and budget arithmetic."""
from __future__ import annotations

import weakref
from collections.abc import Callable

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.fit import Floats, Indices, Labels, seeded_order
from cipher_lab_plugins.direct_block.present_r3_scale_5m import schedule

_SEED = 1234


class _SyntheticPanel:
    def __init__(self, rows: int) -> None:
        self.inputs = np.arange(rows, dtype=np.float32).reshape(-1, 1)
        self.labels = np.arange(rows, dtype=np.uint8).reshape(-1, 1) % 2

    def __len__(self) -> int:
        return len(self.inputs)

    def batch(self, indices: Indices) -> tuple[Floats, Labels]:
        assert indices.dtype == np.intp
        return self.inputs[indices], self.labels[indices]


@pytest.fixture
def panel() -> _SyntheticPanel:
    return _SyntheticPanel(10)


def test_windows_match_continuous_pass_stream_in_both_instances(panel: _SyntheticPanel) -> None:
    window_rows, windows, batch_size = 8, 6, 3
    rows = len(panel)
    passes, partial = divmod(windows * window_rows, rows)
    order_pass = seeded_order(rows, _SEED)
    expected = np.concatenate([order_pass(i) for i in range(passes + bool(partial))])
    arms = (schedule.WindowPanel(panel, window_rows, _SEED),
            schedule.WindowPanel(panel, window_rows, _SEED))
    observed: list[int] = []

    for window in range(windows):
        for arm in arms:
            assert len(arm) == window_rows
        local = [arm.order(window) for arm in arms]
        for at in local:
            assert at.dtype == np.intp
            np.testing.assert_array_equal(at, np.arange(window_rows, dtype=np.intp))
        batch_sizes = []
        # The same slicing as fit_final. Window 1 starts two rows before a pass ends.
        for start in range(0, window_rows, batch_size):
            batches = [arm.batch(at[start:start + batch_size])
                       for arm, at in zip(arms, local, strict=True)]
            x, y = batches[0]
            actual = x[:, 0].astype(np.intp)
            position = window * window_rows + start
            np.testing.assert_array_equal(actual, expected[position:position + len(x)])
            np.testing.assert_array_equal(y, panel.labels[actual])
            np.testing.assert_array_equal(batches[1][0], x)
            np.testing.assert_array_equal(batches[1][1], y)
            assert x.shape == y.shape == (len(actual), 1)
            assert x.dtype == np.float32 and y.dtype == np.uint8
            batch_sizes.append(len(x))
            observed.extend(actual.tolist())
        assert batch_sizes == [3, 3, 2]

    assert len(observed) == windows * window_rows
    for start in range(0, passes * rows, rows):
        assert sorted(observed[start:start + rows]) == list(range(rows))
    assert observed[passes * rows:] == expected[passes * rows:passes * rows + partial].tolist()


@pytest.mark.parametrize('window_rows', [8, 10, 23])
def test_caches_one_permutation_and_only_generates_used_passes(
    panel: _SyntheticPanel, monkeypatch: pytest.MonkeyPatch, window_rows: int,
) -> None:
    factories: list[tuple[int, int]] = []
    pass_calls: list[int] = []
    permutations: list[weakref.ReferenceType[Indices]] = []

    def track_factory(rows: int, seed: int) -> Callable[[int], Indices]:
        factories.append((rows, seed))
        order_pass = seeded_order(rows, seed)

        def track_pass(pass_index: int) -> Indices:
            assert all(ref() is None for ref in permutations)
            at = order_pass(pass_index)
            permutations.append(weakref.ref(at))
            pass_calls.append(pass_index)
            return at

        return track_pass

    monkeypatch.setattr(schedule, 'seeded_order', track_factory)
    arm = schedule.WindowPanel(panel, window_rows, _SEED)
    assert pass_calls == []
    for window in range(6):
        local = arm.order(window)
        total = (window + 1) * window_rows
        assert pass_calls == list(range((total - 1) // len(panel) + 1))
        # Check the last and first rows in reverse local order.
        offset = window * window_rows
        positions = [total - 1, offset]
        x, _ = arm.batch(local[[-1, 0]])
        order_pass = seeded_order(len(panel), _SEED)
        expected = [order_pass(p // len(panel))[p % len(panel)] for p in positions]
        np.testing.assert_array_equal(x[:, 0], expected)
    assert factories == [(len(panel), _SEED)]


def test_only_sequential_zero_based_windows_are_accepted(panel: _SyntheticPanel) -> None:
    arm = schedule.WindowPanel(panel, 8, _SEED)
    with pytest.raises(ValueError, match='order'):
        arm.batch(np.array([0], dtype=np.intp))
    with pytest.raises(ValueError, match='sequential'):
        arm.order(1)
    at = arm.order(0)
    with pytest.raises(ValueError, match='sequential'):
        arm.order(0)
    with pytest.raises(ValueError, match='sequential'):
        arm.order(2)
    x, _ = arm.batch(at)
    np.testing.assert_array_equal(x[:, 0], seeded_order(len(panel), _SEED)(0)[:8])
    arm.order(1)


def test_exact_legacy_budget() -> None:
    windows, window_rows, train_rows = 100, 524_288, 5_000_000
    batch_size, test_rows, kat_rows = 250, 65_536, 16
    full_batches, tail = divmod(window_rows, batch_size)
    assert (full_batches, tail) == (2_097, 38)
    assert windows * (full_batches + bool(tail)) == 209_800
    presentations = windows * window_rows
    assert presentations == 52_428_800
    assert divmod(presentations, train_rows) == (10, 2_428_800)
    assert presentations + test_rows == 52_494_336
    assert train_rows + test_rows + kat_rows == 5_065_552
