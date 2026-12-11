"""Default tests use fake cipher operations. Standalone --public-kat spends exactly 170."""
from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from struct import unpack
from typing import cast

if __name__ == '__main__':
    if __debug__ is False:
        raise SystemExit('public KAT runner requires assertions enabled; optimization rejected')
    if sys.argv[1:] != ['--public-kat']:
        raise SystemExit('public KAT runner expected --public-kat')
    from routed64_completion_test_guard import install

    install(public_kat=True)

import numpy as np
import pytest
from numpy.typing import NDArray

from cipher_lab.ciphers import cham, prefix64, simeck, simon, skinny, speck64

_Words = NDArray[np.uint64]
_CIPHERS = ('simon', 'skinny', 'speck', 'simeck', 'cham')
_MODULES = dict(simon=simon, skinny=skinny, speck=speck64, simeck=simeck, cham=cham)
_KEY = bytes.fromhex('1b1a1918131211100b0a090803020100')
_VECTORS = {
    'simon': (_KEY, 0x656B696C20646E75, 44, 0x44C8FC20B9DFA07A),
    'skinny': (bytes.fromhex('f5269826fc681238'), 0x06034F957724D19D, 32, 0xBB39DFB2429B8AC7),
    'speck': (_KEY, 0x3B7265747475432D, 27, 0x8C6FA548454E028B),
    'simeck': (_KEY, 0x656B696C20646E75, 44, 0x45CE69025F7AB7ED),
    'cham': (bytes.fromhex('010003020504070609080b0a0d0c0f0e'),
             0x1100332255447766, 80, 0x453C63BCDCFABF4E),
}


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('size', (1, 65536))
def test_strict_boundaries_fresh_output_and_public_word_order(
    cipher: str, size: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    key, point, maximum, _ = _VECTORS[cipher]
    points = np.full(size, point, dtype=np.uint64)
    snapshot = points.copy()
    points.flags.writeable = False
    calls = []
    if cipher == 'cham':
        def word_rows(state: NDArray[np.uint16], keys: NDArray[np.uint16],
                      rounds: int) -> NDArray[np.uint16]:
            calls.append(rounds)
            assert state.dtype == keys.dtype == np.uint16
            assert state.flags.c_contiguous and keys.flags.c_contiguous
            assert state.shape == (size, 4) and keys.shape == (size, 8)
            assert state[0].tolist() == [0x1100, 0x3322, 0x5544, 0x7766]
            assert keys[0].tolist() == [0x0100, 0x0302, 0x0504, 0x0706,
                                       0x0908, 0x0B0A, 0x0D0C, 0x0F0E]
            return state
        monkeypatch.setattr(cham, 'encrypt_word_rows', word_rows)
    else:
        def many(values: tuple[int, ...], words: tuple[int, ...],
                 rounds: int) -> tuple[int, ...]:
            calls.append(rounds)
            assert values == (point,) * size
            assert words == unpack(f'>{len(key) // 4}I', key)[::-1]
            return values
        monkeypatch.setattr(_MODULES[cipher], 'encrypt_many', many)
    for rounds in (1, 4, maximum):
        output = prefix64.encrypt(cipher, points, key, rounds)
        np.testing.assert_array_equal(output, snapshot)
        np.testing.assert_array_equal(points, snapshot)
        assert output.dtype == np.uint64 and output.flags.c_contiguous
        assert output.flags.writeable and not np.shares_memory(points, output)
    assert calls == [1, 4, maximum]


@pytest.mark.parametrize('points', (
    [0], np.zeros(0, np.uint64), np.zeros(65537, np.uint64), np.zeros(1, np.int64),
    np.zeros(1, np.dtype(np.uint64).newbyteorder('S')), np.array(0, np.uint64),
    np.zeros((1, 2), np.uint64), np.zeros(4, np.uint64)[::2],
    np.ma.array([0], dtype=np.uint64),
))
def test_invalid_points(points: object) -> None:
    with pytest.raises(ValueError, match='points'):
        prefix64.encrypt('simon', cast(_Words, points), _KEY, 1)


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('kind', ('empty', 'short', 'long', 'bytearray', 'memoryview'))
def test_invalid_keys(cipher: str, kind: str) -> None:
    key = _VECTORS[cipher][0]
    invalid = {'empty': b'', 'short': key[:-1], 'long': key + b'\x00',
               'bytearray': bytearray(key), 'memoryview': memoryview(key)}[kind]
    with pytest.raises(ValueError, match='key'):
        prefix64.encrypt(cipher, np.zeros(1, np.uint64), cast(bytes, invalid), 1)


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('rounds', (True, 0, -1, 81, 1., np.int64(1), '1', None))
def test_invalid_rounds(cipher: str, rounds: object) -> None:
    with pytest.raises(ValueError, match='rounds'):
        prefix64.encrypt(cipher, np.zeros(1, np.uint64), _VECTORS[cipher][0], cast(int, rounds))


@pytest.mark.parametrize('cipher', _CIPHERS)
def test_reject_above_cipher_maximum(cipher: str) -> None:
    key, _, maximum, _ = _VECTORS[cipher]
    with pytest.raises(ValueError, match='rounds'):
        prefix64.encrypt(cipher, np.zeros(1, np.uint64), key, maximum + 1)


@pytest.mark.parametrize('cipher', ('x', 'SIMON', ['simon'], 1, None))
def test_invalid_cipher(cipher: object) -> None:
    with pytest.raises(ValueError, match='cipher'):
        prefix64.encrypt(cast(str, cipher), np.zeros(1, np.uint64), _KEY, 1)
    with pytest.raises(ValueError, match='cipher'):
        prefix64.verify_public(cast(str, cipher))


@pytest.mark.parametrize('cipher', _CIPHERS)
@pytest.mark.parametrize('fault', ('none', 'full', 'prefix'))
def test_gate_fake_paths_count_and_reject(cipher: str, fault: str,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    key, point, maximum, answer = _VECTORS[cipher]
    calls: list[tuple[str, int, int]] = []

    def result(path: str, points: _Words, rounds: int) -> _Words:
        calls.append((path, len(points), rounds))
        assert points.tolist() == ([point] if rounds == maximum else [
            point, 0, 2**64 - 1, 0xF0010000ABCD7890])
        if rounds == maximum:
            out = np.array([answer], np.uint64)
        else:
            out = points ^ np.uint64(rounds)
        if path == 'packed' and ((fault == 'full' and rounds == maximum)
                                 or (fault == 'prefix' and rounds == 2)):
            out[0] ^= np.uint64(1)
        return out

    def direct(name: str, points: _Words, actual_key: bytes, rounds: int) -> _Words:
        assert name == cipher and actual_key == key
        return result('public', points, rounds)

    def packed(points: _Words, words: tuple[int, ...], start: int, stop: int) -> _Words:
        assert words == (unpack('>8H', key) if cipher == 'cham' else
                         unpack(f'>{len(key) // 4}I', key)[::-1])
        assert start == 0
        return result('packed', points, stop)

    monkeypatch.setattr(prefix64, 'encrypt', direct)
    monkeypatch.setattr(_MODULES[cipher], '_crypt_batch', packed)
    if fault != 'none':
        with pytest.raises(RuntimeError, match='known-answer' if fault == 'full' else 'prefix'):
            prefix64.verify_public(cipher)
        return
    assert prefix64.verify_public(cipher) == prefix64.KAT_BLOCKS_PER_CIPHER == 34
    assert calls == [('public', 1, maximum), ('packed', 1, maximum)] + [
        (path, 4, rounds) for rounds in range(1, 5) for path in ('public', 'packed')]
    assert sum(rows for _, rows, _ in calls) == 34


@pytest.mark.parametrize('mode', ('flag', 'environment'))
def test_standalone_optimized_rejected_without_calls_or_claims(mode: str) -> None:
    # Poison every cipher boundary before running the script: even a regression
    # must never spend another real KAT block in this rejection test.
    code = """
import runpy
import sys
from routed64_completion_test_guard import install
install(public_kat=True)
from cipher_lab.ciphers import cham, simeck, simon, skinny, speck64

def forbidden(*args, **kwargs):
    print('cipher_operation_called')
    raise RuntimeError('no real KAT permission in regression test')

for module in (cham, simeck, simon, skinny, speck64):
    for name in ('encrypt_many', 'encrypt_word_rows', '_crypt_batch'):
        if hasattr(module, name):
            setattr(module, name, forbidden)
sys.argv = [sys.argv[1], '--public-kat']
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    flags = ['-O'] if mode == 'flag' else []
    result = subprocess.run(
        [sys.executable, '-B', *flags, '-c', code, str(Path(__file__).resolve())],
        env={**os.environ, 'PYTHONOPTIMIZE': '0' if mode == 'flag' else '1'},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert 'requires assertions enabled' in result.stderr
    assert 'cipher_operation_called' not in result.stdout + result.stderr
    assert 'public_kat_blocks=' not in result.stdout
    assert 'completed=' not in result.stdout


@pytest.mark.parametrize('arguments', ([], ['--wrong']))
def test_standalone_wrong_arguments_rejected_before_guard_or_cipher_import(
    arguments: list[str],
) -> None:
    code = """
import importlib.abc
import runpy
import sys

class NoKatImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'routed64_completion_test_guard' or fullname.startswith(
                ('numpy', 'pytest', 'cipher_lab.ciphers')):
            print('forbidden_import_called')
            raise RuntimeError('argument rejection must precede KAT imports')

sys.meta_path.insert(0, NoKatImports())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, '-B', '-c', code, str(Path(__file__).resolve()), *arguments],
        env={**os.environ, 'PYTHONOPTIMIZE': '0'},
        capture_output=True, text=True, timeout=15, check=False,
    )
    assert result.returncode != 0
    assert 'expected --public-kat' in result.stderr
    assert 'forbidden_import_called' not in result.stdout
    assert 'public_kat_blocks=' not in result.stdout
    assert 'completed=' not in result.stdout


def test_standalone_fake_missing_calls_cannot_claim_completion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(prefix64, 'encrypt', prefix64.encrypt)
    monkeypatch.setattr(prefix64, 'verify_public', lambda cipher: 34)
    for module in _MODULES.values():
        name = 'encrypt_word_rows' if module is cham else 'encrypt_many'
        monkeypatch.setattr(module, name, getattr(module, name))
        monkeypatch.setattr(module, '_crypt_batch', getattr(module, '_crypt_batch'))
    with pytest.raises(RuntimeError, match='operation count mismatch'):
        _measure_public_kats()
    assert capsys.readouterr().out == ''


def test_standalone_fake_success_counts_actual_wrapper_calls(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    fake_calls: list[tuple[str, str, int]] = []

    def bind(cipher: str, path: str) -> Callable[..., object]:
        def fake(points: object, key: object, *rounds: int) -> object:
            values = np.asarray(points, dtype=np.uint64)
            if cipher == 'cham' and path == 'public':
                values = sum((values[:, lane] << np.uint64(48 - 16 * lane)
                              for lane in range(4)), np.zeros(len(values), np.uint64))
            maximum, answer = _VECTORS[cipher][2:]
            output = (np.full(len(values), answer, np.uint64) if rounds[-1] == maximum
                      else values ^ np.uint64(rounds[-1]))
            fake_calls.append((cipher, path, len(values)))
            if path == 'packed':
                return output
            if cipher == 'cham':
                shifts = np.array([48, 32, 16, 0], np.uint64)
                return (output[:, None] >> shifts).astype(np.uint16)
            return tuple(map(int, output))
        return fake

    monkeypatch.setattr(prefix64, 'encrypt', prefix64.encrypt)
    for cipher, module in _MODULES.items():
        name = 'encrypt_word_rows' if cipher == 'cham' else 'encrypt_many'
        monkeypatch.setattr(module, name, bind(cipher, 'public'))
        monkeypatch.setattr(module, '_crypt_batch', bind(cipher, 'packed'))
    _measure_public_kats()
    output = capsys.readouterr().out
    assert sum(rows for _, _, rows in fake_calls) == 170
    for cipher in _CIPHERS:
        assert f'{cipher}: attempted=34 completed=34 public=17 packed=17' in output
    assert 'public_kat_blocks=170;' in output


def _measure_public_kats() -> None:
    if __debug__ is False:
        raise SystemExit('public KAT runner requires assertions enabled; optimization rejected')
    calls: list[tuple[str, str, int, int]] = []
    completed: list[tuple[str, str, int, int]] = []

    def track(cipher: str, path: str, operation: Callable[..., object]) -> Callable[..., object]:
        def measured(points: object, key: object, *rounds: int) -> object:
            size = len(cast(_Words, points))
            expected_key, point, maximum, _ = _VECTORS[cipher]
            if path == 'public' and cipher != 'cham':
                assert key == unpack(f'>{len(expected_key) // 4}I', expected_key)[::-1]
                assert tuple(cast(tuple[int, ...], points)) == ((point,) if rounds[-1] == maximum
                    else (point, 0, 2**64 - 1, 0xF0010000ABCD7890))
            elif path == 'public':
                state, keys = np.asarray(points), np.asarray(key)
                expected_points = [point] if rounds[-1] == maximum else [
                    point, 0, 2**64 - 1, 0xF0010000ABCD7890]
                assert state.tolist() == [[(value >> shift) & 65535
                                           for shift in (48, 32, 16, 0)]
                                          for value in expected_points]
                assert keys.tolist() == [list(unpack('>8H', expected_key))] * size
            else:
                assert rounds[0] == 0
                assert key == (unpack('>8H', expected_key) if cipher == 'cham' else
                               unpack(f'>{len(expected_key) // 4}I', expected_key)[::-1])
                assert np.asarray(points).tolist() == ([point] if rounds[-1] == maximum else [
                    point, 0, 2**64 - 1, 0xF0010000ABCD7890])
            record = (cipher, path, size, rounds[-1])
            calls.append(record)
            output = operation(points, key, *rounds)
            completed.append(record)
            return output
        return measured

    direct = prefix64.encrypt

    def immutable_encrypt(cipher: str, points: _Words, key: bytes, rounds: int) -> _Words:
        snapshot = points.copy()
        points.flags.writeable = False
        output = direct(cipher, points, key, rounds)
        np.testing.assert_array_equal(points, snapshot)
        assert output.dtype == np.uint64 and output.flags.c_contiguous
        assert output.flags.writeable and not np.shares_memory(points, output)
        return output

    prefix64.encrypt = immutable_encrypt
    for cipher, module in _MODULES.items():
        # Count the public and packed wrapper boundaries, not the shared CHAM core twice.
        name = 'encrypt_word_rows' if cipher == 'cham' else 'encrypt_many'
        setattr(module, name, track(cipher, 'public', getattr(module, name)))
        setattr(module, '_crypt_batch', track(cipher, 'packed', getattr(module, '_crypt_batch')))
        verified = prefix64.verify_public(cipher)
        subset = [row for row in calls if row[0] == cipher]
        done = [row for row in completed if row[0] == cipher]
        maximum = _VECTORS[cipher][2]
        expected = [(cipher, path, 1, maximum) for path in ('public', 'packed')] + [
            (cipher, path, 4, rounds) for rounds in range(1, 5) for path in ('public', 'packed')]
        if verified != 34 or subset != expected or done != expected:
            raise RuntimeError('public KAT operation count mismatch')
        attempted = sum(row[2] for row in subset)
        finished = sum(row[2] for row in done)
        public = sum(row[2] for row in done if row[1] == 'public')
        packed = sum(row[2] for row in done if row[1] == 'packed')
        print(f'{cipher}: attempted={attempted} completed={finished} '
              f'public={public} packed={packed}')
    total = sum(row[2] for row in completed)
    if total != 170 or calls != completed:
        raise RuntimeError('public KAT total operation count mismatch')
    print(f'public_kat_blocks={total}; science_panel_blocks=0; optimizer_updates=0; '
          'CHAM=shared-core dual-wrapper consistency, not independent implementation')


if __name__ == '__main__':
    _measure_public_kats()
