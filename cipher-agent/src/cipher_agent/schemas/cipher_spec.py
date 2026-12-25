from __future__ import annotations

import string
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CipherFamily = Literal["SPN", "Feistel", "ARX", "Hybrid", "Unknown"]
BitOrder = Literal["MSB0", "LSB0"]

_HEX_DIGITS = frozenset(string.hexdigits)


def validate_block_bits(value: int) -> int:
    """Validate that a block size is a positive multiple of 8 bits and at least 16."""
    if value < 16 or value % 8 != 0:
        raise ValueError("block_bits must be a multiple of 8 and at least 16")
    return value


def validate_hex_string(value: str) -> str:
    """Validate a non-empty hexadecimal string with an optional 0x prefix."""
    if not isinstance(value, str):
        raise ValueError("hexadecimal value must be a string")
    if value != value.strip():
        raise ValueError("hexadecimal value must not contain surrounding whitespace")
    digits = value
    if digits.startswith(("0x", "0X")):
        digits = digits[2:]
    if not digits:
        raise ValueError("hexadecimal value must be non-empty")
    if any(ch not in _HEX_DIGITS for ch in digits):
        raise ValueError("hexadecimal value contains non-hex characters")
    return value


class KatVector(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plaintext_hex: str
    key_hex: str
    ciphertext_hex: str
    rounds: int = Field(ge=1)

    @field_validator("plaintext_hex", "key_hex", "ciphertext_hex")
    @classmethod
    def _validate_hex(cls, value: str) -> str:
        return validate_hex_string(value)


class WordLayout(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_words: int = Field(ge=1)
    word_bits: int = Field(ge=1)


class FinalRoundSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operations: list[str]
    has_bit_permutation: bool
    has_word_rotations: bool
    word_rotations: list[int]
    has_modular_addition: bool
    has_linear_mix: bool
    feistel_like: bool
    notes: str = ""


class CipherSpecIR(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    family: CipherFamily
    block_bits: int
    key_bits: int = Field(ge=8)
    total_rounds: int = Field(ge=1)
    bit_order: BitOrder = "MSB0"
    word_layout: WordLayout
    final_round: FinalRoundSpec
    recommended_input_diff_hex: str | None = None
    kat_vectors: list[KatVector] = Field(default_factory=list)
    source_path: str = ""
    source_sha256: str = ""

    @field_validator("block_bits")
    @classmethod
    def _validate_block_bits(cls, value: int) -> int:
        return validate_block_bits(value)

    @field_validator("recommended_input_diff_hex")
    @classmethod
    def _validate_recommended_diff(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_hex_string(value)


class SandboxVerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    ast_safe: bool
    roundtrip_ok: bool
    kat_status: Literal["PASS", "FAIL", "UNVERIFIED_NO_KAT"]
    avalanche_ok: bool
    code_sha256: str
    errors: list[str] = Field(default_factory=list)


class VerifiedCipherArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec: CipherSpecIR
    module_path: str
    code_sha256: str
    verification: SandboxVerificationReport
