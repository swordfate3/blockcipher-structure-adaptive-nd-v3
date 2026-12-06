"""LED engineering contracts; all valid-input arithmetic is future science only."""
from __future__ import annotations

import ast
import importlib
import inspect
import json
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import numpy as np
import pytest
from numpy.typing import NDArray

_ROOT = Path(__file__).parents[1]
_SOURCE = _ROOT / 'src/cipher_lab/ciphers/led.py'
_PIN = '225ab5ac85d91627f7ebcec426939edbecbc48af'
_REFERENCE = f'https://raw.githubusercontent.com/inwpu/LED-Block-Cipher/{_PIN}/Reference-LED-ePrint/'
_KATS = (
    ('1c1784b5484eecdb393f6a0aca11b91d', '8588826a419d5831', '3e54e8380cf8ba7f'),
    ('1fd7eb9bce09a17d74124b4605adfc07', 'f0866b500b8dee50', 'c0de2ce83ac94500'),
    ('88544a18d8045cb3283b0a752b881b5f', '77bed9816d8d7e84', '6a1f3d54e4438fe2'),
)


def _module() -> ModuleType:
    return importlib.import_module('cipher_lab.ciphers.led')


def test_import_signature() -> None:
    module = _module()
    signature = inspect.signature(module.encrypt_word_rows)
    assert tuple(signature.parameters) == ('state', 'keys', 'rounds')
    assert [p.annotation for p in signature.parameters.values()] == [
        'NDArray[Any]', 'NDArray[Any]', 'int']
    assert all(p.default is inspect.Parameter.empty
               and p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
               for p in signature.parameters.values())
    assert signature.return_annotation == 'NDArray[Any]'


def test_import_has_no_computation_or_mutable_constants() -> None:
    tree = ast.parse(_SOURCE.read_text())
    for node in tree.body:
        assert isinstance(node, (ast.Expr, ast.Import, ast.ImportFrom,
                                 ast.Assign, ast.FunctionDef))
        if isinstance(node, ast.FunctionDef):
            assert not node.decorator_list and not node.args.defaults
        else:
            assert not any(isinstance(n, ast.Call) for n in ast.walk(node))
        if isinstance(node, ast.Assign):
            value = ast.literal_eval(node.value)
            assert isinstance(value, tuple)
            assert all(isinstance(v, (int, tuple)) for v in value)
    assert not any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(tree))


def test_dependency_and_side_effect_contract() -> None:
    tree = ast.parse(_SOURCE.read_text())
    allowed = {'__future__', 'typing', 'numpy', 'numpy.typing'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name in allowed for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module in allowed
        elif isinstance(node, ast.Name):
            assert node.id not in {'open', 'eval', 'exec', '__import__', 'print'}
        elif isinstance(node, ast.Attribute):
            assert node.attr not in {
                'random', 'default_rng', 'urandom', 'token_bytes', 'randbits',
                'save', 'load', 'tofile', 'tobytes', 'forward', 'backward',
                'broadcast_to', 'tile', 'repeat',
            }


def test_literal_public_constants() -> None:
    module = _module()
    assert module._SBOX == (12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2)
    assert module._MATRIX == ((4, 1, 2, 2), (8, 6, 5, 6),
                              (11, 14, 10, 9), (2, 2, 15, 11))
    assert module._SHIFTS == (12, 8, 4, 0)
    assert module._ROW_CONSTANTS == (8, 9, 2, 3)


def test_multiply_is_small_runtime_arithmetic_not_lut() -> None:
    tree = ast.parse(_SOURCE.read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    multiply = functions['_multiply']
    assert len(multiply.body) <= 10
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id == 'range' and len(n.args) == 1
               and isinstance(n.args[0], ast.Constant) and n.args[0].value == 4
               for n in ast.walk(multiply))
    assert not any(isinstance(n, (ast.ListComp, ast.DictComp)) for n in ast.walk(tree))


def test_documented_round_and_transport_convention() -> None:
    text = _SOURCE.read_text()
    assert '48' in text and '1..47' in text and 'local convention' in text
    assert 'MSB' in text and 'row-major' in text
    assert 'NOT_NUMERICALLY_VERIFIED' in text
    assert 'https://eprint.iacr.org/2012/600' in text
    assert _REFERENCE + 'led-bytes.c' in text
    assert 'not copied' in text and 'All rights reserved' in text


def test_provenance_append_preserves_unverified_scope() -> None:
    records = json.loads((_ROOT / 'docs/provenance.json').read_text())['extractions']
    record, = [r for r in records if r['destination'] == 'src/cipher_lab/ciphers/led.py']
    assert record['source_path'] == 'https://eprint.iacr.org/2012/600'
    assert record['revision'] == _PIN and record['reference_only'] is True
    assert record['numeric_validation'] == 'NOT_EXECUTED'
    assert record['status'] == 'NOT_NUMERICALLY_VERIFIED'
    assert 'no license' in record['license']
    assert '2014' in record['copyright'] and 'All rights reserved' in record['copyright']
    assert {s['url'] for s in record['related_read_only_sources']} == {
        _REFERENCE + 'led-bytes.c', _REFERENCE + 'LED2-byte-TestVectors.txt'}
    assert record['known_answer_vectors'] == [
        {'key': k, 'plaintext': p, 'ciphertext': c, 'rounds': 48} for k, p, c in _KATS]
    assert 'local convention' in record['round_definition']
    assert '1..47' in record['round_definition'] and '48' in record['round_definition']
    assert 'fresh numeric gate' in record['validation']


_INVALID = (
    'round_bool', 'round_false', 'round_float', 'round_numpy', 'round_none',
    'round_zero', 'round_negative', 'round_49',
    'state_list', 'key_list', 'state_none', 'key_none',
    'state_uint8', 'key_uint8', 'state_int16', 'key_int16',
    'state_uint32', 'key_uint32', 'state_float', 'key_float',
    'state_endian', 'key_endian', 'state_1d', 'key_1d',
    'state_3d', 'key_3d', 'state_width', 'key_width',
    'empty', 'too_many', 'key_rows', 'broadcast_key',
    'state_stride', 'key_stride', 'state_fortran', 'key_fortran',
)


@pytest.mark.parametrize('case', _INVALID)
def test_invalid_arguments_rejected_before_any_cipher_helper(
        case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module()

    def poison(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError('cipher helper must not run for invalid arguments')

    for name in ('_split', '_round', '_multiply'):
        monkeypatch.setattr(module, name, poison)
    state: Any = np.zeros((2, 4), dtype=np.uint16)
    keys: Any = np.zeros((2, 8), dtype=np.uint16)
    rounds: Any = 1
    if case.startswith('round_'):
        rounds = {'bool': True, 'false': False, 'float': 1.0, 'numpy': np.int64(1),
                  'none': None, 'zero': 0, 'negative': -1, '49': 49}[case[6:]]
    elif case in ('empty', 'too_many'):
        size = 0 if case == 'empty' else 65537
        state, keys = np.zeros((size, 4), np.uint16), np.zeros((size, 8), np.uint16)
    elif case in ('key_rows', 'broadcast_key'):
        keys = np.zeros((3 if case == 'key_rows' else 1, 8), np.uint16)
    else:
        side, kind = case.split('_', 1)
        value = state if side == 'state' else keys
        width = 4 if side == 'state' else 8
        if kind == 'list':
            value = value.tolist()
        elif kind == 'none':
            value = None
        elif kind in ('uint8', 'int16', 'uint32', 'float'):
            value = value.astype('float64' if kind == 'float' else kind)
        elif kind == 'endian':
            value = value.astype(np.dtype('uint16').newbyteorder('S'))
        elif kind == '1d':
            value = value.reshape(-1)
        elif kind == '3d':
            value = value.reshape(2, 1, width)
        elif kind == 'width':
            value = np.zeros((2, width + 1), np.uint16)
        elif kind == 'stride':
            value = np.zeros((4, width), np.uint16)[::2]
        elif kind == 'fortran':
            value = np.asfortranarray(value)
        else:
            raise AssertionError(case)
        if side == 'state':
            state = value
        else:
            keys = value
    before = [(v, v.copy()) for v in (state, keys) if isinstance(v, np.ndarray)]
    with pytest.raises(ValueError):
        module.encrypt_word_rows(state, keys, rounds)
    for value, original in before:
        np.testing.assert_array_equal(value, original)


def test_all_valid_input_calls_are_explicit_science_nodes() -> None:
    tree = ast.parse(Path(__file__).read_text())
    science_names = set()
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        calls = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == 'encrypt_word_rows']
        marked = any(ast.unparse(d) == 'pytest.mark.science' for d in node.decorator_list)
        if marked:
            science_names.add(node.name)
        if calls and node.name != 'test_invalid_arguments_rejected_before_any_cipher_helper':
            assert marked, node.name
    assert science_names == {'test_science_three_pinned_kats',
                             'test_science_all_prefixes_independent_scalar',
                             'test_science_batch_keys_ownership_and_splits',
                             'test_science_single_row_and_maximum_batch'}


# Helpers below are dormant: never called by the default engineering nodes.
def _words(hex_rows: list[str]) -> NDArray[Any]:
    return np.array([[int(h[i:i + 4], 16) for i in range(0, len(h), 4)]
                     for h in hex_rows], dtype=np.uint16)


def _scalar_reference(point: str, key: str, rounds: int) -> list[int]:
    """Future independent scalar layout, polynomial product, and explicit SR indices."""
    cells = [int(c, 16) for c in point]
    key_cells = [int(c, 16) for c in key]
    box = (12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2)
    matrix = ((4, 1, 2, 2), (8, 6, 5, 6), (11, 14, 10, 9), (2, 2, 15, 11))

    def product(a: int, b: int) -> int:
        polynomial = 0
        for bit in range(4):
            if (b >> bit) & 1:
                polynomial ^= a << bit
        for degree in range(6, 3, -1):
            if polynomial & (1 << degree):
                polynomial ^= 0x13 << (degree - 4)
        return polynomial

    cells = [c ^ key_cells[i] for i, c in enumerate(cells)]
    constant = 0
    for index in range(1, rounds + 1):
        feedback = 1 ^ ((constant // 32) & 1) ^ ((constant // 16) & 1)
        constant = (2 * constant + feedback) % 64
        for row in range(4):
            cells[4 * row] ^= (8, 9, 2, 3)[row]
            cells[4 * row + 1] ^= constant // 8 if row % 2 == 0 else constant % 8
        shifted = [box[cells[4 * row + ((col + row) % 4)]]
                   for row in range(4) for col in range(4)]
        mixed = []
        for row in range(4):
            for col in range(4):
                value = 0
                for k in range(4):
                    value ^= product(matrix[row][k], shifted[4 * k + col])
                mixed.append(value)
        cells = mixed
        if index % 4 == 0:
            offset = 16 if (index // 4) % 2 else 0
            cells = [c ^ key_cells[offset + i] for i, c in enumerate(cells)]
    return [sum(cells[4 * row + col] << (12 - 4 * col) for col in range(4))
            for row in range(4)]


@pytest.mark.science
def test_science_three_pinned_kats() -> None:
    state = _words([p for _, p, _ in _KATS])
    keys = _words([k for k, _, _ in _KATS])
    result = _module().encrypt_word_rows(state, keys, 48)
    np.testing.assert_array_equal(result, _words([c for _, _, c in _KATS]))


@pytest.mark.science
def test_science_all_prefixes_independent_scalar() -> None:
    points = [p for _, p, _ in _KATS[:2]]
    key_hex = [k for k, _, _ in _KATS[:2]]
    for rounds in range(1, 49):
        expected = np.array([_scalar_reference(p, k, rounds)
                             for p, k in zip(points, key_hex, strict=True)], dtype=np.uint16)
        result = _module().encrypt_word_rows(_words(points), _words(key_hex), rounds)
        np.testing.assert_array_equal(result, expected)


@pytest.mark.science
def test_science_batch_keys_ownership_and_splits() -> None:
    state = _words([p for _, p, _ in _KATS])
    keys = _words([k for k, _, _ in _KATS])
    state_before, keys_before = state.copy(), keys.copy()
    state.flags.writeable = keys.flags.writeable = False
    module = _module()
    for rounds in (1, 3, 4, 5, 7, 8, 47, 48):
        result = module.encrypt_word_rows(state, keys, rounds)
        assert result.shape == (3, 4) and result.dtype == np.dtype('uint16')
        assert result.dtype.isnative and result.flags.c_contiguous
        assert not np.shares_memory(result, state) and not np.shares_memory(result, keys)
        reverse = module.encrypt_word_rows(state[::-1].copy(), keys[::-1].copy(), rounds)
        np.testing.assert_array_equal(reverse, result[::-1])
        split = np.concatenate([module.encrypt_word_rows(state[:1], keys[:1], rounds),
                                module.encrypt_word_rows(state[1:], keys[1:], rounds)])
        np.testing.assert_array_equal(split, result)
        for row in range(3):
            single = module.encrypt_word_rows(state[row:row + 1], keys[row:row + 1], rounds)
            np.testing.assert_array_equal(single, result[row:row + 1])
        changed_keys = keys.copy()
        changed_keys[1, 7] ^= np.uint16(1)
        changed = module.encrypt_word_rows(state, changed_keys, rounds)
        np.testing.assert_array_equal(changed[[0, 2]], result[[0, 2]])
        result[0, 0] ^= np.uint16(1)
        np.testing.assert_array_equal(state, state_before)
        np.testing.assert_array_equal(keys, keys_before)


@pytest.mark.science
def test_science_single_row_and_maximum_batch() -> None:
    module = _module()
    key, point, _ = _KATS[0]
    # One row also exercises overlapping input storage, without an output alias.
    keys = _words([key])
    state = keys[:, :4]
    before = keys.copy()
    result = module.encrypt_word_rows(state, keys, 48)
    expected = np.array([_scalar_reference(key[:16], key, 48)], np.uint16)
    np.testing.assert_array_equal(result, expected)
    assert not np.shares_memory(result, keys)
    np.testing.assert_array_equal(keys, before)
    large_state = np.empty((65536, 4), np.uint16)
    large_keys = np.empty((65536, 8), np.uint16)
    large_state[:] = _words([point])[0]
    large_keys[:] = _words([key])[0]
    large = module.encrypt_word_rows(large_state, large_keys, 1)
    expected_row = np.array(_scalar_reference(point, key, 1), np.uint16)
    assert large.shape == (65536, 4) and large.dtype.isnative
    assert not np.shares_memory(large, large_state) and not np.shares_memory(large, large_keys)
    assert np.all(large == expected_row)
