"""Public geometry only; these tests never import a cipher or execute a model."""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest
from cipher_lab_plugins.direct_block.routed64_completion import geometry

CIPHERS = ('simon', 'skinny', 'speck', 'simeck', 'cham')


def test_stdlib_only_geometry_import() -> None:
    code = """
import sys
from cipher_lab_plugins.direct_block.routed64_completion import geometry
assert not any(name.split('.')[0] in {'torch', 'numpy'} for name in sys.modules)
assert geometry.parameter_count('cham', 1) == 1108864
"""
    result = subprocess.run([sys.executable, '-B', '-S', '-c', code], env=os.environ.copy(),
                            capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('cipher', CIPHERS)
@pytest.mark.parametrize('rounds', (1, 2, 3, 4))
def test_parameter_formula(cipher: str, rounds: int) -> None:
    first = 1089600 if cipher in ('skinny', 'cham') else 1087200
    bridge = dict(simon=67650, skinny=630900, speck=203100, simeck=67650, cham=39600)[cipher]
    assert geometry.parameter_count(cipher, rounds) == first + (rounds - 1) * (
        1444800 + bridge) + 19264


def test_simeck_and_cham_msb0_basis_gathers() -> None:
    for size, shifts, gathers in (
        (32, (5, 0, 1), geometry._SIMECK_GATHERS),
        (16, (1, 8), geometry._CHAM_GATHERS),
    ):
        for shift, gather in zip(shifts, gathers, strict=True):
            for source in range(size):
                value = 1 << (size - 1 - source)
                mask = (1 << size) - 1
                rotated = ((value << shift) | (value >> (size - shift))) & mask
                routed = sum(((value >> (size - 1 - read)) & 1) << (size - 1 - dest)
                             for dest, read in enumerate(gather))
                assert rotated == routed
    assert geometry._CHAM_ROTATIONS == ((8, 1), (1, 8), (8, 1))
    assert geometry._CHAM_PREFIX_STEPS == (1, 2, 4, 8)


def test_versioned_digest_binds_rules_and_tables() -> None:
    assert 'MSB0' in geometry.ENCODING
    for rule in ('hidden300', 'R1', 'hidden[-1]', 'residual', 'j+1', '16', '4'):
        assert rule in geometry.MODEL_IDENTITY
    digests = set()
    for cipher in CIPHERS:
        payload = geometry._wiring_payload(cipher)
        assert payload['identity'] == geometry.MODEL_IDENTITY
        assert payload['encoding'] == geometry.ENCODING
        assert payload['cipher'] == cipher
        digest = sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode(
            'ascii')).hexdigest()
        assert geometry.wiring_sha(cipher) == digest
        digests.add(digest)
    assert len(digests) == 5
    cham = geometry._wiring_payload('cham')
    assert cham['rotations'] == ((8, 1), (1, 8), (8, 1))
    assert cham['prefix_steps'] == (1, 2, 4, 8)
    assert cham['input_indices'] == tuple(tuple(16 * lane + j for lane in range(4))
                                          for j in range(16))


@pytest.mark.parametrize('cipher', ('present', 'SIMON', '', ['simon'], None, 1))
def test_invalid_cipher(cipher: object) -> None:
    with pytest.raises(ValueError, match='cipher'):
        geometry.wiring_sha(cast(str, cipher))
    with pytest.raises(ValueError, match='cipher'):
        geometry.parameter_count(cast(str, cipher), 1)


@pytest.mark.parametrize('rounds', (True, 0, 5, 6, -1, 1., '1', None))
def test_invalid_rounds(rounds: object) -> None:
    with pytest.raises(ValueError, match='rounds'):
        geometry.parameter_count('simon', cast(int, rounds))


def test_model_dependency_boundary() -> None:
    root = Path(geometry.__file__).parent
    for filename in ('__init__.py', 'geometry.py', 'model.py'):
        tree = ast.parse((root / filename).read_text())
        imports = [node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names]
        assert not any(any(word in name for word in (
            'ciphers', 'config', 'training', 'key_archive', 'artifacts', 'backups'))
                       for name in imports)
