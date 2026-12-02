from __future__ import annotations

import itertools
import json
import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.config import Policy
from cipher_lab.execution import Clocks, Meter, Stopped

LOW = 0xFEDCBA9876543210
FIXED_HIGH = 0xD3A5
METHOD = 'innovation1-present-card-heldout-keys-v1'
DIFFERENCE = 0xD00000


def _meter(real_blocks: int = 2_327_692) -> Meter:
    return Meter(
        Policy(2, 120, 120, '2026-01-01T01:00:00Z', real_blocks=real_blocks, null_words=0,
               optimizer_updates=0, forward_rows=0, rss_stop_bytes=2**31, output_bytes=2**24),
        Clocks(lambda: 0., lambda: 0., lambda: datetime(2026, 1, 1, tzinfo=UTC)),
        lambda: 1,
    )


def _key(index: int) -> int:
    return (LOW + (index >> 16)) | (((FIXED_HIGH + index) & 0xFFFF) << 64)


def _identity(*indices: int) -> dict[str, object]:
    keys = {_key(index).to_bytes(10, 'little') for index in indices}
    digest = sha256(f'{METHOD}/key-set/v1\0'.encode('ascii'))
    for key in sorted(keys):
        digest.update(key)
    return {'unique_keys': len(keys), 'sha256': digest.hexdigest()}


class Stub:
    def __init__(self) -> None:
        self.indices = itertools.count(1)
        self.drawn = 0
        self.replace: dict[int, int] = {}
        self.samples: list[int] = []
        self.fixed_words: list[NDArray[np.uint64]] = []
        self.paired_words: list[NDArray[np.uint64]] = []
        self.paired_keys: list[tuple[NDArray[np.uint64], NDArray[np.uint16]]] = []
        self.plain_fault: tuple[int, str] | None = None
        self.cipher_fault: tuple[int, str] | None = None

    def bits(self, n: int) -> int:
        assert n == 80
        self.drawn += 1
        return _key(0)

    def entropy(self, n: int) -> bytes:
        assert n > 0 and n % 10 == 0
        self.drawn += n // 10
        indices = itertools.islice(self.indices, n // 10)
        return b''.join(_key(self.replace.get(i, i)).to_bytes(10, 'little') for i in indices)

    def _source(self, source: str) -> NDArray[np.uint64]:
        return (self.fixed_words[0] if source == 'fixed' else
                self.paired_words[0 if source == 'paired' else 1])

    def sample(self, rng: np.random.Generator, rows: int) -> NDArray[np.uint64]:
        start = 4 * sum(self.samples)
        self.samples.append(rows)
        left = np.arange(start, start + 4 * rows, 4, dtype=np.uint64)
        points = np.column_stack((left, left ^ np.uint64(1 << 45)))
        if self.plain_fault is not None and len(self.samples) == self.plain_fault[0]:
            earlier = self._source(self.plain_fault[1])
            # Reverse a positive pair so either label leaves the intended collision intact.
            positive = np.flatnonzero((earlier[:, 0] ^ earlier[:, 1]) == DIFFERENCE)[0]
            points[0] = earlier[positive, ::-1]
        return points

    def fixed(self, points: NDArray[np.uint64], key: tuple[int, int, int],
              rounds: tuple[int, ...]) -> NDArray[np.uint64]:
        assert key == (LOW & 0xFFFFFFFF, LOW >> 32, FIXED_HIGH)
        assert rounds == (7,) and points.ndim == 1 and points.flags.c_contiguous
        self.fixed_words.append(points.reshape(-1, 2).copy())
        return (points ^ np.uint64(1 << 63)).reshape(-1, 1)

    def paired(self, points: NDArray[np.uint64], low: NDArray[np.uint64],
               high: NDArray[np.uint16]) -> NDArray[np.uint64]:
        assert points.dtype == np.uint64 and points.flags.c_contiguous
        assert low.dtype == np.uint64 and high.dtype == np.uint16
        assert low.flags.c_contiguous and high.flags.c_contiguous
        assert low.shape == high.shape == (len(points),)
        self.paired_words.append(points.copy())
        self.paired_keys.append((low.copy(), high.copy()))
        result = points ^ np.uint64(1 << 62)
        if self.cipher_fault is not None and len(self.paired_words) == self.cipher_fault[0]:
            source = self.cipher_fault[1]
            if source == 'alias':
                return points
            if source == 'mutation':
                high[0] ^= np.uint16(1)
            else:
                mask = np.uint64(1 << (63 if source == 'fixed' else 62))
                result[0] = self._source(source)[0, ::-1] ^ mask
        return result


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    for name in ('TRAIN_ROWS', 'DEV_ROWS', 'TEST_KEYS', 'TEST_ROWS_PER_KEY'):
        monkeypatch.setattr(data, name, 4)


@pytest.fixture
def bind_production(monkeypatch: pytest.MonkeyPatch) -> Callable[[Stub], None]:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    from cipher_lab.ciphers import present_prefix

    def bind(stub: Stub) -> None:
        monkeypatch.setattr(secrets, 'randbits', stub.bits)
        monkeypatch.setattr(secrets, 'token_bytes', stub.entropy)
        monkeypatch.setattr(present_prefix, 'encrypt_prefixes', stub.fixed)
        monkeypatch.setattr(data, 'encrypt_pairs', stub.paired)
        monkeypatch.setattr(data, '_sample', stub.sample)

    return bind


def test_production_shape_and_audit(bind_production: Callable[[Stub], None]) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    bind_production(stub)
    panels = data.production_panels(meter)
    original_hashes = panels.hashes
    assert set(original_hashes) == {'train-fixed-key', 'train-per-pair-key', 'dev'}
    assert len(stub.fixed_words) == 16
    for fixed, paired in zip(stub.fixed_words, stub.paired_words[:16], strict=True):
        np.testing.assert_array_equal(fixed, paired)
    assert panels.dev('fixed-key') is panels.dev('per-pair-key')
    assert stub.drawn == 532_769
    start = 1
    for low, high in stub.paired_keys:
        indices = np.arange(start, start + len(low), dtype=np.uint64)
        np.testing.assert_array_equal(low, np.uint64(LOW) + (indices >> 16))
        np.testing.assert_array_equal(high, (indices + FIXED_HIGH) & 0xFFFF)
        start += len(low)
    assert start == 532_769
    assert meter.snapshot()['completed_real_blocks'] == 2_065_536
    pending_audit = panels.key_audit
    assert pending_audit['test_status'] == 'pending'
    assert pending_audit['test'] is None
    with pytest.raises(ValueError, match='TEST_NOT_READY'):
        panels.view('test', 'fixed-key')
    with pytest.raises(ValueError, match='INVALID_SLOT'):
        panels.view('train', 's26111741-fixed-key')

    rows = np.arange(500_000, dtype=np.intp)
    fixed_panel = panels.train('fixed-key')
    paired_panel = panels.train('per-pair-key')
    assert len(fixed_panel) == len(paired_panel) == len(rows)
    x_fixed, y_fixed = fixed_panel.batch(rows[:100])
    x_paired, y_paired = paired_panel.batch(rows[:100])
    assert x_fixed.shape == x_paired.shape == (100, 1, 2, 64)
    assert x_fixed.dtype == x_paired.dtype == np.float32
    assert x_fixed[..., 0].all() and x_paired[..., 1].all()
    assert y_fixed.shape == (100, 1) and y_fixed.dtype == np.uint8
    expected_rng = np.random.default_rng(np.random.SeedSequence([20261202, 0, 0]))
    np.testing.assert_array_equal(y_fixed[:, 0], expected_rng.permutation(500_000)[:100] < 250_000)
    np.testing.assert_array_equal(y_fixed, y_paired)

    panels.test()
    panel = panels.view('test', 'fixed-key')
    assert panel is panels.view('test', 'per-pair-key') and len(panel) == 131_072
    assert stub.drawn == 532_833
    groups = stub.paired_keys[17:]
    assert len(groups) == 64
    for group, (low, high) in enumerate(groups):
        key = _key(532_769 + group)
        assert low.shape == high.shape == (2048,)
        assert (low == (key & (2**64 - 1))).all() and (high == key >> 64).all()
        x, y = panel.batch(np.arange(group * 2048, (group + 1) * 2048, dtype=np.intp))
        assert y.shape == (2048, 1) and y.sum() == 1024
        assert (x[:, 0, 0, 1] == 1).all()
        plain = stub.paired_words[17 + group]
        np.testing.assert_array_equal(y[:, 0], (plain[:, 0] ^ plain[:, 1]) == DIFFERENCE)
    assert panels.hashes.keys() == original_hashes.keys() | {'test'}
    assert all(panels.hashes[name] == value for name, value in original_hashes.items())
    audit = cast(data.KeyAudit, panels.key_audit)
    assert audit['schema_version'] == 1 and audit['data_seed'] == 20261202
    train_identity = audit['train']
    dev_identity = audit['dev']
    assert train_identity is not None and train_identity['unique_keys'] == 500_001
    assert dev_identity is not None and dev_identity['unique_keys'] == 32_768
    assert audit['test'] == _identity(*range(532_769, 532_833))
    assert audit['intersections'] == {'train_dev': 0, 'train_test': 0, 'dev_test': 0}
    assert audit['test_groups'] == {'count': 64, 'rows_per_key': 2048, 'positives_per_key': 1024}
    assert audit['test_status'] == 'admitted'
    assert audit['test_blocks'] == {'attempted': 262_144, 'completed': 262_144}
    assert json.loads(json.dumps(audit)) == audit
    train_identity['unique_keys'] = 0
    saved_train = cast(data.KeyAudit, panels.key_audit)['train']
    assert saved_train is not None and saved_train['unique_keys'] == 500_001
    with pytest.raises(AttributeError):
        setattr(panels, 'key_audit', audit)
    with pytest.raises(ValueError, match='TEST_ALREADY_REQUESTED'):
        panels.test()
    panels.close()
    assert panels.key_audit['test_status'] == 'admitted'
    assert meter.snapshot()['attempted_real_blocks'] == 2_327_680
    assert meter.snapshot()['completed_real_blocks'] == 2_327_680


@pytest.mark.usefixtures('small')
@pytest.mark.parametrize(('replace', 'blocks'), [({4: 0}, 0), ({4: 1}, 0), ({8: 0}, 16),
                                                  ({8: 3}, 16), ({8: 5}, 16)])
def test_all_keys_registered_before_a_split_call(replace: dict[int, int], blocks: int) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    stub.replace = replace
    with pytest.raises(ValueError, match='DUPLICATE_PRIVATE_KEY') as caught:
        data.make_panels(meter, stub.bits, stub.entropy, stub.fixed, stub.paired,
                         sample=stub.sample)
    assert isinstance(caught.value, data.PanelAdmissionError)
    audit = caught.value.key_audit
    train = tuple(replace.get(index, index) for index in range(5))
    dev = tuple(replace.get(index, index) for index in range(5, 9))
    assert audit['train'] == _identity(*train)
    assert audit['dev'] == (_identity(*dev) if blocks else None)
    assert audit['intersections'] == {
        'train_dev': len(set(train) & set(dev)) if blocks else None,
        'train_test': None,
        'dev_test': None,
    }
    assert meter.snapshot()['attempted_real_blocks'] == blocks
    assert meter.snapshot()['completed_real_blocks'] == blocks


@pytest.mark.usefixtures('small')
def test_production_dev_collision_retains_measured_audit(
    bind_production: Callable[[Stub], None],
) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    stub.replace = {7: 0, 8: 3}
    bind_production(stub)
    with pytest.raises(ValueError, match='^DUPLICATE_PRIVATE_KEY$') as caught:
        data.production_panels(meter)
    assert type(caught.value) is data.PanelAdmissionError
    audit = caught.value.key_audit
    assert json.loads(json.dumps(audit)) == audit == {
        'schema_version': 1, 'data_seed': 20261202,
        'train': _identity(0, 1, 2, 3, 4), 'dev': _identity(5, 6, 0, 3), 'test': None,
        'intersections': {'train_dev': 2, 'train_test': None, 'dev_test': None},
        'test_status': 'closed',
        'test_groups': {'count': 4, 'rows_per_key': 4, 'positives_per_key': 2},
        'test_blocks': {'attempted': 0, 'completed': 0},
    }
    assert stub.samples == [4] and len(stub.paired_words) == 1
    assert meter.snapshot()['attempted_real_blocks'] == 16
    assert meter.snapshot()['completed_real_blocks'] == 16


@pytest.mark.usefixtures('small')
@pytest.mark.parametrize('bad_draw', [1, 2])
def test_incomplete_key_draw_leaves_unmeasured_identity_unknown(bad_draw: int) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    draws = itertools.count(1)

    def entropy(n: int) -> bytes:
        raw = stub.entropy(n)
        return raw[:-1] if next(draws) == bad_draw else raw

    with pytest.raises(ValueError, match='^PRIVATE_SOURCE_FAILED$') as caught:
        data.make_panels(meter, stub.bits, entropy, stub.fixed, stub.paired, sample=stub.sample)
    assert isinstance(caught.value, data.PanelAdmissionError)
    audit = caught.value.key_audit
    assert audit['train'] == (_identity(0, 1, 2, 3, 4) if bad_draw == 2 else None)
    assert audit['dev'] is None and audit['test'] is None
    assert audit['intersections'] == {'train_dev': None, 'train_test': None, 'dev_test': None}
    assert meter.snapshot()['completed_real_blocks'] == (16 if bad_draw == 2 else 0)


@pytest.mark.usefixtures('small')
@pytest.mark.parametrize(('index', 'train_test', 'dev_test'), [(0, 1, 0), (3, 1, 0),
                                                               (8, 0, 1), (9, 0, 0)])
def test_late_group_key_collision_before_any_test_call(index: int, train_test: int,
                                                       dev_test: int) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    stub.replace[12] = index
    panels = data.make_panels(meter, stub.bits, stub.entropy, stub.fixed, stub.paired,
                              sample=stub.sample)
    with pytest.raises(ValueError, match='DUPLICATE_PRIVATE_KEY'):
        panels.test()
    assert stub.samples == [4, 4] and len(stub.paired_words) == 2
    audit = panels.key_audit
    assert audit['train'] == _identity(0, 1, 2, 3, 4)
    assert audit['dev'] == _identity(5, 6, 7, 8)
    assert audit['test'] == _identity(9, 10, 11, index)
    assert audit['intersections'] == {
        'train_dev': 0, 'train_test': train_test, 'dev_test': dev_test,
    }
    assert audit['test_status'] == 'failed'
    assert audit['test_blocks'] == {'attempted': 0, 'completed': 0}
    with pytest.raises(ValueError, match='TEST_ALREADY_REQUESTED'):
        panels.test()


@pytest.mark.usefixtures('small')
@pytest.mark.parametrize(('kind', 'source', 'attempted', 'completed'), [
    ('plain', 'fixed', 16, 16), ('plain', 'dev', 16, 16),
    ('cipher', 'fixed', 24, 24), ('cipher', 'paired', 24, 24), ('cipher', 'dev', 24, 24),
    ('cipher', 'alias', 24, 16), ('cipher', 'mutation', 24, 16),
])
def test_pair_checks_preserve_partial_test_charge(kind: str, source: str, attempted: int,
                                                  completed: int) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    if kind == 'plain':
        stub.plain_fault = (5, source)
    else:
        stub.cipher_fault = (5, source)
    panels = data.make_panels(meter, stub.bits, stub.entropy, stub.fixed, stub.paired,
                              sample=stub.sample)
    error = 'PREFIX_ORACLE_RESPONSE' if source in ('alias', 'mutation') else 'SPLIT_PAIR_OVERLAP'
    with pytest.raises(ValueError, match=error):
        panels.test()
    with pytest.raises(ValueError, match='TEST_NOT_READY'):
        panels.view('test', 'per-pair-key')
    with pytest.raises(ValueError, match='TEST_ALREADY_REQUESTED'):
        panels.test()
    assert 'test' not in panels.hashes
    assert panels.key_audit['test_status'] == 'failed'
    assert panels.key_audit['test'] == _identity(9, 10, 11, 12)
    assert panels.key_audit['test_blocks'] == {'attempted': attempted, 'completed': completed}
    assert meter.snapshot()['attempted_real_blocks'] == 24 + attempted
    assert meter.snapshot()['completed_real_blocks'] == 24 + completed


@pytest.mark.usefixtures('small')
@pytest.mark.parametrize(('kind', 'source', 'blocks'), [
    ('plain', 'fixed', 16), ('cipher', 'fixed', 24), ('cipher', 'paired', 24),
])
def test_dev_checks_against_train(kind: str, source: str, blocks: int) -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    if kind == 'plain':
        stub.plain_fault = (2, source)
    else:
        stub.cipher_fault = (2, source)
    with pytest.raises(ValueError, match='SPLIT_PAIR_OVERLAP') as caught:
        data.make_panels(meter, stub.bits, stub.entropy, stub.fixed, stub.paired,
                         sample=stub.sample)
    assert isinstance(caught.value, data.PanelAdmissionError)
    audit = caught.value.key_audit
    assert audit['train'] == _identity(0, 1, 2, 3, 4)
    assert audit['dev'] == _identity(5, 6, 7, 8)
    assert audit['intersections'] == {'train_dev': 0, 'train_test': None, 'dev_test': None}
    assert meter.snapshot()['attempted_real_blocks'] == blocks
    assert meter.snapshot()['completed_real_blocks'] == blocks


@pytest.mark.usefixtures('small')
def test_test_budget_stop_preserves_completed_groups() -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(real_blocks=44), Stub()
    panels = data.make_panels(meter, stub.bits, stub.entropy, stub.fixed, stub.paired,
                              sample=stub.sample)
    with pytest.raises(Stopped, match='REAL_BLOCKS_LIMIT'):
        panels.test()
    panels.close()
    assert panels.key_audit['test_status'] == 'failed'
    assert panels.key_audit['test_blocks'] == {'attempted': 16, 'completed': 16}
    assert 'test' not in panels.hashes and len(stub.paired_words) == 4
    assert meter.snapshot()['attempted_real_blocks'] == 40
    assert meter.snapshot()['completed_real_blocks'] == 40
    with pytest.raises(ValueError, match='TEST_ALREADY_REQUESTED'):
        panels.test()


@pytest.mark.usefixtures('small')
def test_close_cancels_pending_test() -> None:
    from cipher_lab_plugins.innovation1.present_card_heldout_keys import data

    meter, stub = _meter(), Stub()
    panels = data.make_panels(meter, stub.bits, stub.entropy, stub.fixed, stub.paired,
                              sample=stub.sample)
    before = panels.hashes
    panels.close()
    panels.close()
    assert panels.hashes == before
    assert panels.key_audit['test_status'] == 'closed'
    assert panels.key_audit['test'] is None
    assert panels.key_audit['intersections'] == {
        'train_dev': 0, 'train_test': None, 'dev_test': None,
    }
    assert panels.key_audit['test_blocks'] == {'attempted': 0, 'completed': 0}
    with pytest.raises(ValueError, match='TEST_ALREADY_REQUESTED'):
        panels.test()
    assert stub.drawn == 9 and stub.samples == [4, 4]
    assert meter.snapshot()['attempted_real_blocks'] == 24
