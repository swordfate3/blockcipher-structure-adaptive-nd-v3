"""Task 1 engineering tests: fixed artificial inputs, never real RNG/ciphers."""
from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.data.single_pair import sample_pairs
from cipher_lab.execution import Meter, Stopped
from cipher_lab.representations.arx_input import encode_pairs


class FixedRng:
    """Vector-shaped deterministic data; not a random-number implementation."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int, tuple[int, ...], np.dtype[Any]]] = []
        self.outputs: list[NDArray[Any]] = []
        self.shuffles: list[NDArray[np.uint8]] = []

    def shuffle(self, labels: NDArray[np.uint8], *, axis: int) -> None:
        assert axis == 0 and not self.calls
        self.shuffles.append(labels.copy())
        labels[:] = labels[::-1]

    def integers(self, low: int, high: int, *, size: tuple[int, ...],
                 dtype: Any) -> NDArray[Any]:
        self.calls.append((low, high, size, np.dtype(dtype)))
        values = np.arange(np.prod(size), dtype=np.uint64).reshape(size)
        result = ((values + 32 * len(self.calls)) % high).astype(dtype)
        self.outputs.append(result.copy())
        return result


class FakeMeter:
    def __init__(self, events: list[object]) -> None:
        self.events = events
        self.attempted = 0
        self.completed = 0
        self.stop_at: str | None = None
        self.stop = Stopped('WALL_LIMIT')

    def reserve(self, kind: str, amount: int) -> None:
        assert kind == 'real_blocks'
        self.events.append(('reserve', amount))
        if self.stop_at == 'reserve':
            raise self.stop
        self.attempted += amount

    def complete(self, kind: str, amount: int) -> None:
        assert kind == 'real_blocks'
        self.completed += amount
        self.events.append(('complete', amount))
        if self.stop_at == 'complete':
            raise self.stop

    def check(self) -> None:
        self.events.append('check')
        if self.stop_at == 'check':
            raise self.stop


class FakeInputs:
    def __init__(self) -> None:
        self.events: list[object] = []
        self.rng = FixedRng()
        self.meter = FakeMeter(self.events)
        self.requests: list[int] = []
        self.calls: list[tuple[NDArray[Any], NDArray[Any], int]] = []

    def private(self, size: int) -> bytes:
        self.events.append('private')
        self.requests.append(size)
        # Fixed byte fixtures, including non-palindromic word order.
        return (len(self.requests) % 256).to_bytes(1) + bytes(range(1, 16))

    def oracle(self, state: NDArray[Any], keys: NDArray[Any], rounds: int) -> NDArray[Any]:
        self.events.append('oracle')
        self.calls.append((state.copy(), keys.copy(), rounds))
        assert state.flags.c_contiguous and keys.flags.c_contiguous
        return cast(NDArray[Any], state ^ keys[:, :state.shape[1]])

    def sample(self, rows: int = 4, difference: tuple[int, ...] = (0x80, 0x80000000),
               word_bits: int = 32, rounds: int = 7,
               **overrides: Any) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        kwargs: dict[str, Any] = dict(oracle=self.oracle, private_bytes=self.private,
                      rng=cast(np.random.Generator, self.rng), meter=cast(Meter, self.meter))
        kwargs.update(overrides)
        return sample_pairs(rows, difference, word_bits, rounds, **kwargs)


@pytest.mark.parametrize(('word_bits', 'difference'), [
    (32, (0x80, 0x80000000)),
    (32, (0x80000000, 0x80000000, 0x80000000, 0x80000004)),
    (16, (0x8000, 0x4000, 0, 0)),
])
def test_pairs_labels_keys_serialization_and_accounting(
    word_bits: int, difference: tuple[int, ...],
) -> None:
    fake = FakeInputs()
    ciphertext, labels = fake.sample(difference=difference, word_bits=word_bits)
    words = len(difference)
    dtype = np.dtype(f'uint{word_bits}')
    assert type(ciphertext) is type(labels) is np.ndarray
    assert ciphertext.dtype == labels.dtype == np.uint8
    assert ciphertext.shape == (4, 2, words * word_bits // 8)
    assert labels.shape == (4, 1)
    assert labels.tolist() == [[1], [1], [0], [0]]
    assert fake.requests == [16] * 4
    first, second = fake.calls
    assert first[2] == second[2] == 7
    assert first[0].dtype == first[1].dtype == dtype
    assert first[1].shape == (4, 128 // word_bits)
    np.testing.assert_array_equal(first[1], second[1])
    expected_keys = np.array([
        [int.from_bytes(bytes([row + 1]) + bytes(range(1, 16)), 'big')
         >> shift & ((1 << word_bits) - 1)
         for shift in range(128 - word_bits, -1, -word_bits)]
        for row in range(4)
    ], dtype=dtype)
    np.testing.assert_array_equal(first[1], expected_keys)
    expected_second = np.where(labels.astype(bool), first[0] ^ np.array(difference, dtype=dtype),
                               fake.rng.outputs[1])
    np.testing.assert_array_equal(first[0], fake.rng.outputs[0])
    np.testing.assert_array_equal(second[0], expected_second)
    for side, (state, keys, _) in enumerate(fake.calls):
        expected = [[byte for word in row for byte in int(word).to_bytes(word_bits // 8, 'big')]
                    for row in state ^ keys[:, :words]]
        assert ciphertext[:, side].tolist() == expected
    assert fake.meter.attempted == fake.meter.completed == 8
    assert fake.events == [('reserve', 8), *(['private'] * 4), 'oracle', ('complete', 4),
                           'oracle', ('complete', 4), 'check']
    assert [(low, high, shape) for low, high, shape, _ in fake.rng.calls] == [
        (0, 1 << word_bits, (4, words)), (0, 1 << word_bits, (4, words))]


@pytest.mark.parametrize('rows', [2, 6])
def test_exact_balance_is_initialized_once_and_shuffled_before_plaintext_draws(rows: int) -> None:
    fake = FakeInputs()
    _, labels = fake.sample(rows)
    assert labels.tolist() == [[1]] * (rows // 2) + [[0]] * (rows // 2)
    assert len(fake.rng.shuffles) == 1
    assert fake.rng.shuffles[0].tolist() == [[0]] * (rows // 2) + [[1]] * (rows // 2)
    assert int(labels.sum()) == rows // 2
    assert len(fake.rng.calls) == 2
    assert all(call[1] == 1 << 32 for call in fake.rng.calls)


def test_bounded_vector_chunks_and_repeated_private_bytes_need_no_scan() -> None:
    fake = FakeInputs()
    requests: list[int] = []

    def fixed_private(size: int) -> bytes:
        requests.append(size)
        return bytes(range(16))

    ciphertext, labels = fake.sample(32770, private_bytes=fixed_private)
    assert ciphertext.shape == (32770, 2, 8) and labels.shape == (32770, 1)
    assert int(labels.sum()) == 16385
    assert len(fake.rng.shuffles) == 1
    assert fake.rng.shuffles[0].shape == (32770, 1)
    assert fake.rng.shuffles[0][:16385].sum() == 0
    assert fake.rng.shuffles[0][16385:].sum() == 16385
    assert labels[:16385].sum() == 16385 and labels[16385:].sum() == 0
    assert requests == [16] * 32770
    assert [call[0].shape[0] for call in fake.calls] == [32768, 32768, 2, 2]
    assert fake.meter.attempted == fake.meter.completed == 65540
    assert fake.events == [('reserve', 65536), 'oracle', ('complete', 32768),
                           'oracle', ('complete', 32768), 'check', ('reserve', 4),
                           'oracle', ('complete', 2), 'oracle', ('complete', 2), 'check']
    assert len(fake.rng.calls) == 4
    assert max(call[2][0] for call in fake.rng.calls) == 32768


@pytest.mark.parametrize('layout', ['fortran', 'strided'])
def test_oracle_word_values_are_serialized_independent_of_array_layout(layout: str) -> None:
    fake = FakeInputs()

    def oracle(state: NDArray[Any], keys: NDArray[Any], rounds: int) -> NDArray[Any]:
        values = fake.oracle(state, keys, rounds)
        if layout == 'fortran':
            return np.asfortranarray(values)
        expanded = np.zeros((state.shape[0], state.shape[1] * 2), dtype=state.dtype)
        expanded[:, ::2] = values
        return expanded[:, ::2]

    ciphertext, _ = fake.sample(oracle=oracle)
    expected, _ = FakeInputs().sample()
    np.testing.assert_array_equal(ciphertext, expected)
    assert fake.meter.attempted == fake.meter.completed == 8


@pytest.mark.parametrize('side', [0, 1])
@pytest.mark.parametrize('failure', ['raise', 'stopped', 'shape', 'dtype', 'not_array'])
def test_oracle_failure_is_public_and_not_refunded(side: int, failure: str) -> None:
    fake = FakeInputs()
    calls = 0

    def broken(state: NDArray[Any], keys: NDArray[Any], rounds: int) -> NDArray[Any]:
        nonlocal calls
        current = calls
        calls += 1
        if current != side:
            return fake.oracle(state, keys, rounds)
        if failure == 'raise':
            raise RuntimeError('PRIVATE-key-detail')
        if failure == 'stopped':
            raise Stopped('KEY_REUSE_LIMIT')
        if failure == 'shape':
            return np.zeros((state.size,), dtype=state.dtype)
        if failure == 'dtype':
            return state.astype(np.int64)
        return cast(NDArray[Any], ['PRIVATE-key-detail'])

    reason = 'ORACLE_FAILED' if failure in ('raise', 'stopped') else 'ORACLE_RESPONSE'
    with pytest.raises(Stopped, match=f'^{reason}$') as error:
        fake.sample(oracle=broken)
    assert error.value.__cause__ is None and error.value.__suppress_context__
    assert calls == side + 1 and fake.requests == [16] * 4
    assert fake.meter.attempted == 8 and fake.meter.completed == side * 4
    assert 'check' not in fake.events


@pytest.mark.parametrize('failure', ['raise', 'stopped', 'short', 'not_bytes'])
def test_private_failure_is_public_no_oracle_no_retry(failure: str) -> None:
    fake = FakeInputs()
    count = 0

    def broken(size: int) -> bytes:
        nonlocal count
        count += 1
        if failure == 'raise':
            raise RuntimeError('PRIVATE-key-detail')
        if failure == 'stopped':
            raise Stopped('KEY_REUSE_LIMIT')
        return b'short' if failure == 'short' else cast(bytes, bytearray(size))

    with pytest.raises(Stopped, match='^RANDOM_UNAVAILABLE$') as error:
        fake.sample(private_bytes=broken)
    assert error.value.__cause__ is None and error.value.__suppress_context__
    assert count == 1 and not fake.calls
    assert fake.meter.attempted == 8 and fake.meter.completed == 0


@pytest.mark.parametrize('where', ['reserve', 'complete', 'check'])
def test_trusted_meter_stop_propagates_without_erasing_completion(where: str) -> None:
    fake = FakeInputs()
    fake.meter.stop_at = where
    with pytest.raises(Stopped) as error:
        fake.sample()
    assert error.value is fake.meter.stop
    assert fake.meter.completed == {'reserve': 0, 'complete': 4, 'check': 8}[where]
    assert len(fake.calls) == {'reserve': 0, 'complete': 1, 'check': 2}[where]
    if where == 'reserve':
        assert fake.requests == [] and fake.rng.calls == []


@pytest.mark.parametrize(('field', 'value'), [
    ('rows', -1), ('rows', True), ('rows', 1.5),
    ('rows', 0), ('rows', 1), ('rows', 3), ('rows', 32769),
    ('difference', (0, 0)), ('difference', (0, 0, 0, 0)),
    ('difference', ()), ('difference', (0,) * 5), ('difference', [0, 1]),
    ('difference', (-1, 0)), ('difference', (1 << 32, 0)),
    ('difference', (True, 0)), ('word_bits', 8), ('word_bits', 32.0),
    ('rounds', 0), ('rounds', True), ('rounds', 1.5),
])
def test_invalid_sampling_parameters_fail_before_dependencies(field: str, value: Any) -> None:
    fake = FakeInputs()
    with pytest.raises(ValueError):
        fake.sample(**{field: value})
    assert not fake.events and not fake.rng.calls and not fake.rng.shuffles


def test_empty_encoding() -> None:
    ciphertext = np.empty((0, 2, 8), dtype=np.uint8)
    assert encode_pairs(ciphertext, words=2, word_bits=32).shape == (0, 2, 4, 32)


@pytest.mark.parametrize(('words', 'word_bits', 'raw'), [
    (2, 32, [0x80, 0, 0, 1, 0x12, 0x34, 0x56, 0x78]),
    (4, 16, [0x80, 1, 0x40, 0, 0, 0, 0xff, 0xff]),
    (4, 32, [0x80, 0, 0, 1, 0x40, 0, 0, 2, 0x20, 0, 0, 4, 0x10, 0, 0, 8]),
])
def test_encode_msb0_true_width_padding_and_all_lea_bits(
    words: int, word_bits: int, raw: list[int],
) -> None:
    ciphertext = np.array([[raw, list(reversed(raw))], [raw, raw]], dtype=np.uint8)
    before = ciphertext.copy()
    encoded = encode_pairs(ciphertext, words=words, word_bits=word_bits)
    assert type(encoded) is np.ndarray and encoded.dtype == np.uint8
    assert encoded.shape == (2, 2, 4, 32)
    for row in range(2):
        for side in range(2):
            for word in range(4):
                expected = [0] * 32
                if word < words:
                    chunk = ciphertext[row, side, word * word_bits // 8:(word + 1) * word_bits // 8]
                    expected[:word_bits] = [int(bit) for byte in chunk for bit in f'{byte:08b}']
                assert encoded[row, side, word].tolist() == expected
    np.testing.assert_array_equal(ciphertext, before)
    assert encoded.flags.writeable and not np.shares_memory(encoded, ciphertext)
    # Ordinary strided input is legal; no silent reinterpretation of dimensions.
    np.testing.assert_array_equal(encode_pairs(ciphertext[::-1], words=words, word_bits=word_bits),
                                  encoded[::-1])


@pytest.mark.parametrize('ciphertext', [
    np.zeros((2, 8), dtype=np.uint8), np.zeros((1, 1, 8), dtype=np.uint8),
    np.zeros((1, 2, 7), dtype=np.uint8), np.zeros((1, 2, 8, 1), dtype=np.uint8),
    np.zeros((1, 2, 8), dtype=np.int8), np.zeros((1, 2, 8), dtype=np.float32),
    [[[0] * 8] * 2],
])
def test_encode_rejects_wrong_dtype_and_exact_shape(ciphertext: Any) -> None:
    with pytest.raises(ValueError):
        encode_pairs(ciphertext, words=2, word_bits=32)


@pytest.mark.parametrize(('words', 'word_bits'), [(0, 32), (5, 32), (True, 32),
                                                  (2.0, 32), (2, 8), (2, 32.0)])
def test_encode_rejects_invalid_dimensions(words: Any, word_bits: Any) -> None:
    with pytest.raises(ValueError):
        encode_pairs(np.zeros((1, 2, 8), dtype=np.uint8), words=words, word_bits=word_bits)
