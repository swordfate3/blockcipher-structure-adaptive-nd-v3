from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cipher_agent.schemas.cipher_spec import validate_block_bits

RepresentationKind = Literal["R0+", "R1_perm", "R2_fold", "R2_rot_fold", "R3_derived"]
GpdMode = Literal[
    "none",
    "feistel_branch_xor",
    "feistel_round_diff",
    "arx_keyless_word_unmix",
    "zero_key_linear_unmix",
]
StopBoundaryKind = Literal[
    "none",
    "no_gain_over_r0",
    "low_update_density",
    "keyed_stage1_only",
]


class CovScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cov_k1: float = Field(ge=0.0, le=1.0)
    cov_k3: float = Field(ge=0.0, le=1.0)
    cov_k7: float = Field(ge=0.0, le=1.0)
    mean_distance: float = Field(ge=0.0)
    pair_count: int = Field(ge=0)


class RepresentationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: RepresentationKind
    block_bits: int
    channels: int = Field(ge=1)
    length: int = Field(ge=1)
    bit_permutation: list[int] | None = None
    word_grid: tuple[int, int] | None = None
    inverse_word_rotations: list[int] | None = None
    derived_channel_expr: str | None = None
    derived_key_invariant: bool = False
    gpd_mode: GpdMode = "none"
    gpd_params: dict[str, int] | None = None
    cov_score: CovScore | None = None
    rationale: str = ""

    @field_validator("block_bits")
    @classmethod
    def _validate_block_bits(cls, value: int) -> int:
        return validate_block_bits(value)

    @field_validator("bit_permutation")
    @classmethod
    def _validate_permutation(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if len(value) != len(set(value)):
            raise ValueError("bit_permutation must not contain duplicates")
        return value

    @field_validator("word_grid")
    @classmethod
    def _validate_word_grid(cls, value: tuple[int, int] | None) -> tuple[int, int] | None:
        if value is None:
            return None
        rows, cols = value
        if rows < 1 or cols < 1:
            raise ValueError("word_grid entries must be positive")
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> RepresentationSpec:
        if self.bit_permutation is not None:
            expected = list(range(self.block_bits))
            if sorted(self.bit_permutation) != expected:
                raise ValueError("bit_permutation must be a bijection of range(block_bits)")
        if self.word_grid is not None:
            rows, cols = self.word_grid
            if rows * cols != self.block_bits:
                raise ValueError("word_grid product must equal block_bits")
        return self


class TopologyDiagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    block_bits: int
    coupling_pairs: list[tuple[int, int]]
    detected_word_grid: tuple[int, int] | None
    detected_word_rotations: list[int] | None
    detected_permutation: list[int] | None
    feistel_derived_verified: bool
    final_round_update_density: float | None = Field(default=None, ge=0.0, le=1.0)
    stop_boundary: StopBoundaryKind = "none"
    stop_boundary_reason: str = ""
    stage1_representation: str | None = None
    stage2_representation: str | None = None
    candidates: list[RepresentationSpec]
    selected_representation: str

    @field_validator("block_bits")
    @classmethod
    def _validate_block_bits(cls, value: int) -> int:
        return validate_block_bits(value)

    @field_validator("coupling_pairs")
    @classmethod
    def _validate_pairs(cls, value: list[tuple[int, int]]) -> list[tuple[int, int]]:
        for first, second in value:
            if first < 0 or second < 0:
                raise ValueError("coupling pair bit indices must be non-negative")
        return value
