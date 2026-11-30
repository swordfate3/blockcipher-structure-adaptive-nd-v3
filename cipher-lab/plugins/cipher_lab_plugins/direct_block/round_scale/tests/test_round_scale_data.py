from unittest.mock import Mock, call

import numpy as np
import pytest
from cipher_lab_plugins.direct_block.bit_structure.data import Key, Words
from cipher_lab_plugins.direct_block.round_scale.data import make_panel

from cipher_lab.ciphers.simon32 import _batch_input
from cipher_lab.execution import Stopped


def test_shared_lazy_chunked_labels() -> None:
    meter = Mock()
    draw = Mock(return_value=0x0004000300020001)
    calls = []

    def oracle(rows: Words, key: Key, rounds: int) -> Words:
        _batch_input(rows)
        assert key == (1, 2, 3, 4)
        assert not rows.flags.writeable
        calls.append((rounds, int(rows[0]), len(rows)))
        return (rows ^ np.uint32(rounds)) << np.uint32(31)

    sizes = (65539, 2, 3)
    source = np.arange(sum(sizes), dtype=np.uint32)
    sample = Mock(return_value=source)
    panel = make_panel(meter, draw, oracle, sizes=sizes, sample=sample)
    sample.assert_called_once_with(sum(sizes), meter)
    draw.assert_called_once_with(64)
    source[:] = 0
    offset = 0
    for split, size in zip(('train', 'dev', 'test'), sizes, strict=True):
        points = panel.points(split)
        np.testing.assert_array_equal(points, np.arange(offset, offset + size))
        with pytest.raises(ValueError):
            points.setflags(write=True)
        offset += size
    assert calls == []
    for r in (5, 6):
        labels = panel.label(r, 'train')
        assert labels.dtype == np.uint8
        np.testing.assert_array_equal(labels, ((np.arange(sizes[0]) ^ r) & 1)[:, None])
        with pytest.raises(ValueError):
            labels.setflags(write=True)
        with pytest.raises(Stopped, match='DOMAIN_REUSED'):
            panel.label(r, 'train')
    assert calls == [(r, start, n) for r in (5, 6) for start, n in ((0, 65536), (65536, 3))]
    expected = [call('real_blocks', n) for n in (65536, 3, 65536, 3)]
    assert meter.reserve.call_args_list == meter.complete.call_args_list == expected
