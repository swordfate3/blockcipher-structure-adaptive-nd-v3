"""Panel representation tests with hand-authored words; no entropy or cipher."""
from typing import cast

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.present64_frontier.data import Key, Panel, Words

from cipher_lab.execution import Meter as RealMeter


def test_msb0_batch_and_snapshot() -> None:
    words = np.array([1 << 63, 1], dtype=np.uint64)
    labels = np.zeros((2, 64), dtype=np.uint8)
    labels[1, 17] = 1
    panel = Panel(words, labels)
    assert len(panel) == 2
    words[:] = 0
    labels[:] = 0
    x, y = panel.batch(np.array([1, 0]))
    assert x.dtype == np.float32 and y.dtype == np.uint8
    assert x.shape == y.shape == (2, 64)
    assert np.argwhere(x).tolist() == [[0, 63], [1, 0]]
    assert np.argwhere(y).tolist() == [[0, 17]]
    with pytest.raises(ValueError):
        panel.labels.setflags(write=True)


def test_digest_commits_both_arrays() -> None:
    words = np.zeros(2, dtype=np.uint64)
    labels = np.zeros((2, 64), dtype=np.uint8)
    digests = {Panel(words, labels).digest(), Panel(words + 1, labels).digest(),
               Panel(words, labels + 1).digest()}
    assert len(digests) == 3


def test_round_panels_use_fixed_separate_keys_and_own_label_requests() -> None:
    from cipher_lab_plugins.direct_block.present64_frontier import data

    class Meter:
        count = 0

        def check(self) -> None:
            pass

        def reserve(self, unit: str, rows: int) -> None:
            assert unit == 'real_blocks'
            self.count += rows

        def complete(self, unit: str, rows: int) -> None:
            assert unit == 'real_blocks' and rows == 2

    seen = []

    def encrypt(points: Words, key: Key, rounds: tuple[int, ...]) -> Words:
        seen.append((points.tolist(), key, rounds))
        return (points ^ np.uint64(1 << 63))[:, None].copy()

    meter = Meter()
    keys = iter([1, 2])
    panels = data.make_panels(cast(RealMeter, meter), draw=lambda bits: next(keys), encrypt=encrypt,
                              sample=lambda n, _: np.arange(n, dtype=np.uint64),
                              sizes=(2, 2, 2), rounds=(1, 2))
    assert meter.count == 0 and not seen
    panel_1 = panels.panel(1, 0, 'train')
    panel_2 = panels.panel(2, 0, 'train')
    panel_3 = panels.panel(1, 1, 'train')
    assert panel_1.labels[0, 0] == 1
    assert seen[0][0:2] == seen[1][0:2]
    assert seen[0][1] != seen[2][1] and set(seen[0][0]).isdisjoint(seen[2][0])
    assert panel_1.digest() == panel_2.digest() != panel_3.digest()
    with pytest.raises(ValueError, match='already'):
        panels.panel(1, 0, 'train')
    assert meter.count == 6
