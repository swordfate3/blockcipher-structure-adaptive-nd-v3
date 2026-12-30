from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cipher_agent.schemas.cipher_spec import validate_hex_string

ExecutionMode = Literal["demo_fast", "screen", "formal"]
AnalysisScope = Literal["both", "innovation1", "innovation2"]
ExtractorBackend = Literal["pi_sdk", "auto", "langchain"]
PeelerKind = Literal[
    "arx_carry_lstm",
    "spn_group_lstm",
    "generic_bit_bilstm",
    "feistel_branch_peeler",
]


class BudgetPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_mode: ExecutionMode = "demo_fast"
    analysis_scope: AnalysisScope = "both"
    extractor_backend: ExtractorBackend = "pi_sdk"
    max_extractor_tool_calls: int = Field(default=16, ge=1, le=64)
    device: str = Field(default="cpu", min_length=1)
    max_llm_calls: int = Field(default=20, ge=0)
    max_kat_repair_attempts: int = Field(default=3, ge=0)
    max_total_gpu_minutes: float = Field(default=30.0, ge=0.0)
    train_samples: int = Field(default=2048, ge=1)
    dev_samples: int = Field(default=512, ge=1)
    test_samples: int = Field(default=512, ge=1)
    batch_size: int = Field(default=128, ge=1)
    epochs: int = Field(default=3, ge=1)
    scan_train_samples: int = Field(default=1024, ge=1)
    scan_dev_samples: int = Field(default=256, ge=1)
    scan_test_samples: int = Field(default=256, ge=1)
    scan_epochs: int = Field(default=2, ge=1)
    max_scan_rounds: int = Field(default=8, ge=1)
    max_peel_rounds: int = Field(default=2, ge=1)
    peel_epochs: int = Field(default=3, ge=1)
    fusion_epochs: int = Field(default=3, ge=1)
    include_mlp_control: bool = True
    fixed_key_repeats: int = Field(default=1, ge=1)
    require_human_approval: bool = False
    seed: int = 20261225


class EpochPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    epoch: int = Field(ge=0)
    train_loss: float = Field(ge=0.0)
    dev_acc: float = Field(ge=0.0, le=1.0)
    dev_bce: float = Field(ge=0.0)
    peel_exact_acc: float | None = Field(default=None, ge=0.0, le=1.0)


class ArmResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm_name: str
    backbone: str
    representation_name: str
    param_count: int = Field(ge=0)
    trunk_readout_sha256: str
    best_epoch: int = Field(ge=0)
    dev_acc: float = Field(ge=0.0, le=1.0)
    dev_bce: float = Field(ge=0.0)
    test_acc: float = Field(ge=0.0, le=1.0)
    test_bce: float = Field(ge=0.0)
    wilson_ci_low: float = Field(ge=0.0, le=1.0)
    wilson_ci_high: float = Field(ge=0.0, le=1.0)
    learning_curve: list[EpochPoint]
    checkpoint_path: str
    checkpoint_sha256: str


class Innovation1Result(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cipher_name: str
    rounds: int = Field(ge=1)
    input_diff_hex: str
    selected_representation: str
    arms: list[ArmResult]
    baseline_vs_best_delta_acc: float
    mcnemar_chi2: float = Field(ge=0.0)
    mcnemar_p_value: float = Field(ge=0.0, le=1.0)
    status: str

    @field_validator("input_diff_hex")
    @classmethod
    def _validate_input_diff(cls, value: str) -> str:
        return validate_hex_string(value)


class RoundScanPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rounds: int = Field(ge=1)
    test_acc: float = Field(ge=0.0, le=1.0)
    test_bce: float = Field(ge=0.0)
    wilson_ci_low: float = Field(ge=0.0, le=1.0)
    wilson_ci_high: float = Field(ge=0.0, le=1.0)
    is_near_random: bool


class PeelProbeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    peel_rounds: int = Field(ge=1)
    peeler_kind: PeelerKind
    bit_acc: float = Field(ge=0.0, le=1.0)
    active_bit_acc: float | None = Field(default=None, ge=0.0, le=1.0)
    exact_block_acc: float = Field(ge=0.0, le=1.0)
    feasible: bool
    checkpoint_path: str
    checkpoint_sha256: str


class Innovation2ArmResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arm_name: str
    rounds: int = Field(ge=1)
    peel_rounds: int = Field(ge=0)
    test_acc: float = Field(ge=0.0, le=1.0)
    test_bce: float = Field(ge=0.0)
    wilson_ci_low: float = Field(ge=0.0, le=1.0)
    wilson_ci_high: float = Field(ge=0.0, le=1.0)
    peel_exact_acc: float | None = Field(default=None, ge=0.0, le=1.0)
    learning_curve: list[EpochPoint]


class Innovation2Result(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cipher_name: str
    input_diff_hex: str
    frontier_scan: list[RoundScanPoint]
    near_random_round: int = Field(ge=0)
    public_unmix_test_acc: float | None = Field(default=None, ge=0.0, le=1.0)
    peel_probes: list[PeelProbeResult]
    selected_peel_rounds: int = Field(ge=0)
    selected_peeler_kind: str | None
    arms: list[Innovation2ArmResult]
    status: str

    @field_validator("input_diff_hex")
    @classmethod
    def _validate_input_diff(cls, value: str) -> str:
        return validate_hex_string(value)
