"""Static/import contracts only by default; the numerical gate is NOT authorized."""
from __future__ import annotations

import ast
import importlib
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from plugin_isolation import ArxCipherGate

import pytest


def test_import_and_wordrow_contract() -> None:
    root = Path(__file__).parents[1]
    from plugin_isolation import SCIENCE_CASES, forbidden, is_science

    assert SCIENCE_CASES['test_arx_ciphers.py'] == frozenset({'test_arx_cipher_numeric_gate'})
    assert SCIENCE_CASES.get('test_speck64_public.py') == frozenset({
        'test_speck_rejects_invalid_arguments'})
    public_suite = root / 'plugins/cipher_lab_plugins/innovation1/tests/test_speck64_public.py'
    assert is_science(public_suite, 'test_speck_rejects_invalid_arguments')
    assert not is_science(public_suite, 'test_speck_coordinates_and_public_card')
    allowed = {'__future__', 'typing', 'numpy', 'numpy.typing'}
    for family in ('speck64', 'lea', 'cham'):
        module = importlib.import_module('cipher_lab.ciphers.' + family)
        # First RED must be the absent public interface, not a guard/import failure.
        assert hasattr(module, 'encrypt_word_rows'), f'{family}: missing encrypt_word_rows'
        entry = module.encrypt_word_rows
        signature = inspect.signature(entry)
        assert tuple(signature.parameters) == ('state', 'keys', 'rounds')
        assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
                   and p.default is inspect.Parameter.empty
                   for p in signature.parameters.values())
        assert [p.annotation for p in signature.parameters.values()] == [
            'NDArray[Any]', 'NDArray[Any]', 'int']
        assert signature.return_annotation == 'NDArray[Any]'
        tree = ast.parse((root / 'src/cipher_lab/ciphers' / f'{family}.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name in allowed for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0 and node.module in allowed
            elif isinstance(node, ast.Name):
                assert node.id not in {'eval', 'exec', 'open', '__import__', 'print'}
            elif isinstance(node, ast.Attribute):
                assert node.attr not in {
                    'random', 'default_rng', 'urandom', 'token_bytes', 'randbits',
                    'save', 'load', 'tofile', 'tobytes', 'forward', 'backward',
                }
        for node in tree.body:
            assert isinstance(node, (ast.Expr, ast.Import, ast.ImportFrom, ast.Assign,
                                     ast.AnnAssign, ast.FunctionDef))
            if isinstance(node, ast.FunctionDef):
                assert not node.decorator_list and not node.args.defaults
                assert not node.args.kw_defaults
            else:
                # Constants/imports/docstrings only: no top-level KAT/helper calls.
                assert not any(isinstance(n, ast.Call) for n in ast.walk(node))
        # Invoke the poison only, not validation, a round, schedule or arithmetic.
        assert entry.__module__ == module.__name__
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            entry(None, None, None)
        for name in ('_rol', '_ror'):
            if hasattr(module, name):
                with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
                    getattr(module, name)(None, None)
        if family == 'speck64':
            assert module.encrypt_many is forbidden and module._round is forbidden


def test_provenance_pins_and_unexecuted_status() -> None:
    root = Path(__file__).parents[1]
    records = json.loads((root / 'docs/provenance.json').read_text())['extractions']
    expected = {
        'lea.cpp': (55182, '8b3b60c8278aedbec05930d4b7d8fe719a03505c5f91fa4ad56204587910f720'),
        'cham.cpp': (15745, '2f1231d1f5d890f45efeba1e95ddc05418e49bbe5fdb1d50fea27195ebc00b6e'),
        'TestVectors/lea.txt': (
            102263, '4952428428318e4829c550fd2dbaafdd10afa66d7ac9fb4779a583975c32e791'),
        'TestVectors/cham.txt': (
            35780, 'c8d5db285b15bc10e220a320a0ac9a883cf90d11e05fb3cd8388242f2a477aaf'),
        'License.txt': (4032, '78e4010b682cb94187fe0b57e50116d0ba271ef81104d1ddb35c80c3d81e3169'),
    }
    prefix = 'https://raw.githubusercontent.com/weidai11/cryptopp/CRYPTOPP_8_9_0/'
    for family in ('lea', 'cham'):
        record, = [r for r in records if r['destination'] ==
                   f'src/cipher_lab/ciphers/{family}.py']
        assert record['revision'] == 'CRYPTOPP_8_9_0'
        assert record['license'] == 'public domain (individual source); Boost-1.0 (compilation)'
        assert record['license_url'] == prefix + 'License.txt'
        assert record['reference_only'] is True
        assert record['numeric_validation'] == 'NOT_EXECUTED'
        assert 'independent NumPy' in record['changes'][0]
        if family == 'cham':
            assert ('this API accepts numeric words without byte decoding; '
                    'Crypto++ reads/writes 16-bit words BIG-endian') in record['changes'][1]
            assert 'little-endian per 16-bit word' not in record['changes'][1]
        sources = record['related_read_only_sources']
        assert {s['path'] for s in sources} == {
            family + '.cpp', f'TestVectors/{family}.txt', 'License.txt'}
        for source in sources:
            size, digest = expected[source['path']]
            assert (source['bytes'], source['sha256']) == (size, digest)
            assert source['url'] == prefix + source['path']
        text = (root / record['destination']).read_text()
        assert 'public domain' in text and 'Crypto++' in text
        assert 'Jeffrey Walton' in text and prefix + family + '.cpp' in text
    speck, = [r for r in records if r['destination'] == 'src/cipher_lab/ciphers/speck64.py'
              and r.get('entrypoint') == 'encrypt_word_rows']
    assert speck['numeric_validation'] == 'NOT_EXECUTED'
    assert speck['source_sections'] == [5, 15]
    assert speck['source_path'].endswith('/ImplementationGuide1.1.pdf')
    historical, = [r for r in records if r.get('known_answer_check') is not None
                   and r['destination'] == 'src/cipher_lab/ciphers/speck64.py']
    assert historical['known_answer_check']['stdout_sha256'] == (
        'b66e0c669962b3a0e632145da7ba95bd031fa3ae914afec7ed1e698804c67526')


def test_arx_cipher_gate_artificial_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from plugin_isolation import ArxCipherGate, ArxGateAccount

    from cipher_lab.ciphers import cham, lea, speck64

    account = ArxGateAccount()
    account.limits.clear()
    calls: list[str] = []

    def fake_entry(state: Any, keys: Any, rounds: Any) -> object:
        assert account.reserved['batch0'] == account.reserved['rows0'] == 1
        assert account.reserved['cipher_units'] == 2
        calls.append('batch')
        return object()

    def fake_helper(*args: Any, **kwargs: Any) -> None:
        calls.append('helper')

    def fake_reference(*args: Any) -> object:
        assert account.reserved['scalar0'] == 1 and account.reserved['cipher_units'] == 1
        calls.append('scalar')
        return object()

    originals: dict[tuple[Any, str], Callable[..., Any]] = {
        (module, name): fake_helper for module in (speck64, lea, cham)
                 for name in ('encrypt_word_rows', 'encrypt_many', '_round', '_ror', '_rol')
                 if hasattr(module, name)}
    originals[speck64, 'encrypt_word_rows'] = fake_entry
    with monkeypatch.context() as mp:
        gate = ArxCipherGate(mp, account, originals)
        s, k = np.array([[0, 0]], dtype=np.uint32), np.array([[0] * 4], dtype=np.uint32)
        for call in (
            lambda: speck64.encrypt_word_rows(s, k, 1),
            lambda: speck64._rol(s, 1),
            lambda: gate.batch(speck64.encrypt_word_rows, s, k, 1, charge=1),
            lambda: gate.batch(speck64.encrypt_word_rows, s, k, 2),
            lambda: gate.batch(lambda: None, s, k, 1),
            lambda: gate.batch(speck64.encrypt_word_rows,
                               np.zeros((65537, 2), dtype=np.uint32), k, 1, charge=1),
        ):
            with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
                call()
        assert calls == [] and account.reserved == {}
        reference = gate.reference(0, fake_reference)
        reference((0, 0), (0, 0, 0, 0), 1)
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            reference((0, 0), (0, 0, 0, 0), 1)
        gate.batch(speck64.encrypt_word_rows, s, k, 1)
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            gate.batch(speck64.encrypt_word_rows, s, k, 1)
        with account.inside('invalid0'):
            with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
                speck64._rol(s, 1)
        assert calls == ['scalar', 'batch']


def test_arx_cipher_gate_artificial_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    from plugin_isolation import ArxCipherGate, ArxGateAccount

    from cipher_lab.ciphers import cham, lea, speck64

    account = ArxGateAccount()
    account.limits.clear()
    calls: list[str] = []

    def fake_reject(*args: Any, **kwargs: Any) -> None:
        assert account.reserved['invalid0'] == account.reserved['cipher_units'] == 1
        calls.append('validation')
        raise ValueError('artificial validation')

    originals = {(module, name): fake_reject for module in (speck64, lea, cham)
                 for name in ('encrypt_word_rows', 'encrypt_many', '_round', '_ror', '_rol')
                 if hasattr(module, name)}
    with monkeypatch.context() as mp:
        gate = ArxCipherGate(mp, account, originals)
        gate.batch_index = [34, 31, 87]  # artificial completed predecessor trace
        gate.scalar_index = [32, 29, 85]
        k = np.array([[0] * 4], dtype=np.uint32)
        with pytest.raises(ValueError, match='artificial validation'):
            gate.batch(speck64.encrypt_word_rows, [[0, 0]], k, 1, charge=1)
        with pytest.raises(AssertionError, match='UNAUTHORIZED_SCIENCE'):
            gate.batch(speck64.encrypt_word_rows, [[0, 0]], k, 1, charge=1)
        assert account.reserved['invalid0'] == account.completed['invalid0'] == 1
        assert calls == ['validation']
        # Fixed table arithmetic only; does not invoke production helpers.
        assert gate.a.limits['cipher_units'] == 382
        assert sum(2 * r - 1 for r in range(1, 28)) + 5 * 53 == 994
        assert sum(2 * r - 1 for r in range(1, 28)) + 7 * 53 == 1100
        assert (sum(range(1, 25)) + 7 * 24) * 2 == 936
        assert (sum(range(1, 25)) + 7 * 24) * 7 == 3276
        assert 87 * 24 + (sum(range(1, 81)) + 7 * 80) * 2 == 9688


@pytest.mark.science
def test_arx_cipher_numeric_gate(arx_cpu_cipher_gate: ArxCipherGate) -> None:
    """One-shot fixture binding is required; engineering tests never execute this.

    316 real blocks on success, hard cap 384 attempted blocks. Every attempted
    call reserves first, including rejected calls; failures never refund. No
    entropy, labels, model, production-byte serialization or sampling here.
    All public vectors/scalar arithmetic live inside this function, not collection.
    """
    import numpy as np
    from numpy.typing import NDArray

    from cipher_lab.ciphers import cham, lea, speck64

    attempted = 0

    def reserve(rows: int) -> None:
        nonlocal attempted
        assert attempted + rows <= 384
        attempted += rows

    def batch(entry: Callable[..., NDArray[Any]], state: Any, keys: Any,
              rounds: Any, charge: int | None = None) -> NDArray[Any]:
        # Invalid dimensions/nonarrays still reserve one; oversized arrays charge
        # their full row count unless deliberately rejected before any block work.
        reserve(charge if charge is not None else max(1, len(state)))
        return cast(NDArray[Any], arx_cpu_cipher_gate.batch(entry, state, keys, rounds, charge))

    def scalar_speck(state: tuple[int, ...], key: tuple[int, ...],
                     rounds: int) -> tuple[int, ...]:
        reserve(1)
        word, = speck64.encrypt_many(((state[0] << 32) | state[1],), key, rounds)
        return word >> 32, word & 0xffffffff

    def scalar_lea(state: tuple[int, ...], key: tuple[int, ...],
                   rounds: int) -> tuple[int, ...]:
        reserve(1)
        modulus = 2 ** 32

        def rotate(value: int, count: int) -> int:
            count %= 32
            return int(((value * 2 ** count) % modulus) + (value // 2 ** (32 - count)))

        delta = (0xc3efe9db, 0x44626b02, 0x79e27c8a, 0x78df30ec)
        t = list(key)
        x = list(state)
        for i in range(rounds):
            t = [rotate((t[j] + rotate(delta[i % 4], i + j)) % modulus, shift)
                 for j, shift in enumerate((1, 3, 6, 11))]
            rk = (t[0], t[1], t[2], t[1], t[3], t[1])
            x = [rotate(((x[j] ^ rk[2 * j]) + (x[j + 1] ^ rk[2 * j + 1])) % modulus,
                        shift) for j, shift in enumerate((9, 27, 29))] + [x[0]]
        return tuple(x)

    def scalar_cham(state: tuple[int, ...], key: tuple[int, ...],
                    rounds: int) -> tuple[int, ...]:
        reserve(1)

        def rotate(value: int, count: int) -> int:
            bits = f'{value:016b}'
            count %= 16
            return int(bits[count:] + bits[:count], 2)

        rk = [0] * 16
        for j, value in enumerate(key):
            rk[j] = value ^ rotate(value, 1) ^ rotate(value, 8)
            rk[(j + 8) ^ 1] = value ^ rotate(value, 1) ^ rotate(value, 11)
        x = list(state)
        for i in range(rounds):
            a, b = ((1, 8), (8, 1))[i % 2]
            tail = rotate(((x[0] ^ i) + (rotate(x[1], a) ^ rk[i % 16])) % 65536, b)
            x = x[1:] + [tail]
        return tuple(x)

    def little_words(text: str) -> tuple[int, ...]:
        raw = bytes.fromhex(text)
        return tuple(int.from_bytes(raw[i:i + 4], 'little') for i in range(0, len(raw), 4))

    scalar_speck = arx_cpu_cipher_gate.reference(0, scalar_speck)
    scalar_lea = arx_cpu_cipher_gate.reference(1, scalar_lea)
    scalar_cham = arx_cpu_cipher_gate.reference(2, scalar_cham)
    cases = (
        (speck64.encrypt_word_rows, scalar_speck, np.uint32, 27,
         (0x3b726574, 0x7475432d), (0x03020100, 0x0b0a0908, 0x13121110, 0x1b1a1918),
         (0x8c6fa548, 0x454e028b)),
        (lea.encrypt_word_rows, scalar_lea, np.uint32, 24,
         little_words('F28AE3256AAD23B415E028063B610C60'),
         little_words('07AB6305B025D83F79ADDAA63AC8AD00'),
         little_words('64D908FCB7EBFEF90FD670106DE7C7C5')),
        (cham.encrypt_word_rows, scalar_cham, np.uint16, 80,
         (0x1100, 0x3322, 0x5544, 0x7766),
         (0x0100, 0x0302, 0x0504, 0x0706, 0x0908, 0x0b0a, 0x0d0c, 0x0f0e),
         (0x453c, 0x63bc, 0xdcfa, 0xbf4e)),
    )
    # 2*(27+24+80)=262, full KAT scalar+batch=6, four-row
    # scalar+batch=24, reversed batch=12, singleton batches=12 => 316.
    for entry, reference, dtype, limit, point, key, answer in cases:
        state = np.array([point], dtype=dtype)
        keys = np.array([key], dtype=dtype)
        for rounds in range(1, limit + 1):
            expected = reference(point, key, rounds)
            assert tuple(map(int, batch(entry, state, keys, rounds)[0])) == expected
        assert reference(point, key, limit) == answer
        assert tuple(map(int, batch(entry, state, keys, limit)[0])) == answer
        mask = int(np.iinfo(dtype).max)
        points = [tuple((v ^ (row * 0x1357 + j)) & mask for j, v in enumerate(point))
                  for row in range(4)]
        key_rows = [tuple((v ^ (row * 0x2469 + j)) & mask for j, v in enumerate(key))
                    for row in range(4)]
        assert len(set(key_rows)) == 4
        state = np.array(points, dtype=dtype)
        keys = np.array(key_rows, dtype=dtype)
        before_state, before_keys = state.copy(), keys.copy()
        expected_rows = np.array([reference(p, k, limit)
                                  for p, k in zip(points, key_rows, strict=True)], dtype=dtype)

        def check_output(output: NDArray[Any], s: NDArray[Any], k: NDArray[Any]) -> None:
            assert output.shape == s.shape and output.dtype == s.dtype
            assert output.flags.c_contiguous
            assert not np.shares_memory(output, s) and not np.shares_memory(output, k)

        output = batch(entry, state, keys, limit)
        check_output(output, state, keys)
        np.testing.assert_array_equal(output, expected_rows)
        reverse_state, reverse_keys = state[::-1].copy(), keys[::-1].copy()
        reverse = batch(entry, reverse_state, reverse_keys, limit)
        check_output(reverse, reverse_state, reverse_keys)
        np.testing.assert_array_equal(reverse, output[::-1])
        for row in range(4):
            s, k = state[row:row + 1], keys[row:row + 1]
            single = batch(entry, s, k, limit)
            check_output(single, s, k)
            np.testing.assert_array_equal(single, output[row:row + 1])
        np.testing.assert_array_equal(state, before_state)
        np.testing.assert_array_equal(keys, before_keys)
        np.testing.assert_array_equal(reverse_state, before_state[::-1])
        np.testing.assert_array_equal(reverse_keys, before_keys[::-1])
    assert attempted == 316

    # Validation remains science too: never call real production entries above
    # from engineering tests, even for bad arguments. At most 22 attempts/family.
    for entry, _, dtype, limit, point, key, _ in cases:
        s = np.array([point], dtype=dtype)
        k = np.array([key], dtype=dtype)
        wrong_unsigned = np.uint16 if dtype is np.uint32 else np.uint32
        invalid: list[tuple[Any, Any, Any]] = [
            (s.tolist(), k, 1), (s, k.tolist(), 1),
            (s.astype(np.int64), k, 1), (s, k.astype(np.bool_), 1),
            (s.astype(np.float64), k, 1), (s, k.astype(wrong_unsigned), 1),
            (s.astype(wrong_unsigned), k, 1),
            (s.astype(s.dtype.newbyteorder('S')), k, 1),
            (s, k.astype(k.dtype.newbyteorder('S')), 1),
            (np.repeat(s, 2, axis=1)[:, ::2], k, 1),
            (s, np.repeat(k, 2, axis=1)[:, ::2], 1),
            (s.ravel(), k, 1), (s, k.ravel(), 1),
            (s[:, :-1], k, 1), (s, k[:, :-1], 1),
            (s[:0], k[:0], 1), (np.repeat(s, 2, axis=0), k, 1),
            (s, k, True), (s, k, 0), (s, k, limit + 1),
            (s, k, 1.0),
            (np.repeat(s, 65537, axis=0), np.repeat(k, 65537, axis=0), 1),
        ]
        for bad_s, bad_k, rounds in invalid:
            # Oversized invalid input has zero admissible blocks; reserve one
            # rejected-call unit (not 65537 real blocks). No retry or refund.
            with pytest.raises(ValueError) as error:
                batch(entry, bad_s, bad_k, rounds, charge=1)
            assert str(error.value) in {
                f'rounds must be in 1..{limit}',
                'state and keys must be native unsigned C-contiguous word rows',
            }
    assert attempted == 382  # 316 real blocks + 66 rejected-call reservations.
