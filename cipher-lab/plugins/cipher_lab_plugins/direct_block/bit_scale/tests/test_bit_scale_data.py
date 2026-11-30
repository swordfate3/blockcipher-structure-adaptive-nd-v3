from unittest.mock import Mock, call

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.bit_scale import data
from cipher_lab_plugins.direct_block.bit_structure.data import Key, Panel, Words

from cipher_lab.ciphers.simon32 import _batch_input
from cipher_lab.execution import Stopped


def test_lazy_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data, '_CHUNK', 2)
    meter = Mock()
    words = np.arange(12, dtype=np.uint32)
    oracle = Mock(side_effect=lambda x, k, r: x << np.uint32(31))
    panels = data.make_panels(meter, Mock(side_effect=[1, 2]), oracle,
                              sizes=(3, 2, 1), sample=lambda n, m: words)
    views = [panels.points(i, s) for i in range(2) for s in ('train', 'dev', 'test')]
    np.testing.assert_array_equal(np.concatenate(views), words)
    assert all(not v.flags.writeable for v in views)
    oracle.assert_not_called()
    meter.reset_mock()
    labels = panels.label(0, 'train')
    np.testing.assert_array_equal(labels, [[0], [1], [0]])
    assert not labels.flags.writeable
    assert meter.mock_calls == [c for n in (2, 1) for c in (
        call.reserve('real_blocks', n), call.complete('real_blocks', n), call.check())]
    with pytest.raises(Stopped):
        panels.label(0, 'train')
    assert oracle.call_count == 2


def test_default_chunks_respect_backend_limit() -> None:
    train_rows = 65_537
    meter = Mock()
    chunk_sizes: list[int] = []

    def oracle(points: Words, _key: Key, _rounds: int) -> Words:
        _batch_input(points)
        chunk_sizes.append(len(points))
        return (points & np.uint32(1)) << np.uint32(31)

    panels = data.make_panels(meter, Mock(side_effect=[1, 2]), oracle,
                              sizes=(train_rows, 2, 1),
                              sample=lambda n, _: np.arange(n, dtype=np.uint32))
    meter.reset_mock()
    labels = panels.label(0, 'train')
    assert chunk_sizes == [65_536, 1]
    expected = (np.arange(train_rows, dtype=np.uint32) % 2).astype(np.uint8)
    np.testing.assert_array_equal(labels[:, 0], expected)
    assert meter.mock_calls == [c for n in chunk_sizes for c in (
        call.reserve('real_blocks', n), call.complete('real_blocks', n), call.check())]


def test_global_duplicate() -> None:
    with pytest.raises(ValueError):
        data.make_panels(Mock(), Mock(), Mock(), sizes=(1, 1, 1),
                         sample=lambda n, m: np.zeros(n, dtype=np.uint32))


def test_repeated_cross_cycle_and_tail() -> None:
    base = Panel(np.arange(7, dtype=np.uint32), np.zeros((7, 1), np.uint8))
    panel = data.RepeatedPanel(base, 23, 17)
    at = np.arange(len(panel))
    bits, _ = panel.batch(at)
    np.testing.assert_array_equal(bits[:7], base.batch(at[:7])[0])
    for start in (7, 14):
        assert set(map(tuple, bits[start:start+7])) == set(map(tuple, bits[:7]))
    assert not np.array_equal(bits[7:14], bits[14:21])
    other = data.RepeatedPanel(base, 23, 17)
    for idx in (at[-2:], at[5:10], at[::-3]):
        np.testing.assert_array_equal(other.batch(idx)[0], bits[idx])
