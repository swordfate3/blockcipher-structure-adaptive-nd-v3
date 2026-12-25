# Innovation 3 LangGraph Neuro-Symbolic Block-Cipher Analysis Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Subagents must never run `git commit/push`, never modify `cipher-lab/`, and never launch real long GPU training.

**Goal:** Build the standalone `cipher-agent/` Python 3.12 package that takes a block cipher PDF paper or source file plus a `BudgetPolicy` and automatically executes verified cipher extraction, Innovation 1 final-round topology & representation analysis, Innovation 2 near-random frontier scanning & inverse peeling / soft-gated fusion, and read-only accuracy curve & evidence-bound reporting via a persistent LangGraph state machine.

**Architecture:** A LangGraph `StateGraph` backed by SQLite checkpointing orchestrates six strict deterministic tool subsystems under `cipher-agent/src/cipher_agent/`: (1) Pydantic v2 schemas, immutable append-only `RunStore`, and guarded LLM/Fake client; (2) PDF/source extraction and AST+subprocess+KAT sandbox verification; (3) deterministic final-round bit-coupling tracer (`P(E)`, `Cov_k1/k3/k7`, `d_bar`) and parameterized Innovation 1 dual-backbone (`FlexibleUnifiedRepResNet` / `FlexibleUnifiedRepMLP`) trainer; (4) Innovation 2 round frontier scanner, zero-key public unmix probe, structure-aligned peelers (`ARXCarryLSTM`/`SPNGroupLSTM`/`GenericBitBiLSTM`), and `sigmoid` soft-gated 1:5 LR end-to-end fusion trainer; (5) pluggable `ExecutionBackend`, cooperative `BudgetMeter`, LangGraph workflow with `interrupt` approval gates, and CLI (`check/analyze/resume/report`); (6) strictly read-only Matplotlib PNG+SVG accuracy curve generator and evidence-bound Markdown/HTML reporter.

**Tech Stack:** Python 3.12, Pydantic 2.14, LangChain Core 1.9, LangGraph 1.3 + `langgraph-checkpoint-sqlite` 3.2, `langchain-openai` 1.8, PyTorch 2.14+cu130, NumPy 2.5, `pypdf` 7.4, Matplotlib 3.11, `pytest`, `ruff`, `mypy --strict`.

**Spec:** `docs/superpowers/specs/2026-12-25-innovation3-langchain-agent-design.md`

---

## Global Constraints

1. Standalone directory `cipher-agent/` inside worktree `.worktrees/innovation3-agent` on branch `feat/innovation3-langchain-agent`; zero modifications to `cipher-lab/` or root `.venv`.
2. Python 3.12+, `ruff check .` (rules `E,F,I,UP`, line-length 100), `mypy` (`strict = true`), and `pytest` must all pass cleanly via `.worktrees/innovation3-agent/cipher-agent/.venv/bin/python`.
3. `python -B -m cipher_agent check` must not import `torch`, must not perform network calls, and must not create or write files.
4. Zero runtime secret leakage: CSPRNG-generated master keys, plaintext/ciphertext panels, and sample labels stay strictly inside `innovation1/data.py` and `innovation2/` runners; LLM prompts, LangGraph state, logs, and reports contain only public cipher specs, Public KAT vectors from the source document, and aggregate metrics.
5. Immutable append-only run artifacts: every run claims a unique `runs/<run-id>/`; retries/resumes write to `attempts/001/`, `attempts/002/`, ... without overwriting any existing file.
6. Sandbox security: generated cipher code is checked by an AST import/call allowlist (`typing`, `dataclasses`, `math`, `numpy`, `functools`, `itertools` only) and executed inside an isolated subprocess with `resource.setrlimit` memory/CPU caps and wall-clock timeout.
7. Read-only reporting: `reporting/charts.py` and `reporting/report.py` only read persisted JSON artifacts and SHA manifests; never call cipher encryption, model forward, or metric recomputation; set `MPLCONFIGDIR` to a writable temp directory if needed and force `matplotlib.use("Agg")`.
8. Innovation 1 fairness: `FlexibleUnifiedRepResNet` keeps constant `projection_flat = 8 * block_bits` and identical CPU FP32 `trunk + readout` SHA-256 across all compared representation arms; Innovation 1 uses independent random synthetic keys per pair; Innovation 2 uses fixed synthetic key with strictly disjoint TRAIN/DEV/TEST plaintext panels and zero cross-half mixing in `GeneralizedPeelPairNet`.

## Review Focus

1. **AST sandbox bypass via attribute/dunder introspection or built-in aliases**: Generated cipher code containing `__subclasses__`, `getattr`, `open`, `eval`, `exec`, `importlib`, or `__import__` must be rejected before execution. (Tested in Task 2)
2. **Runtime secret leakage into LangGraph state or reports**: No raw key bytes, hex key strings, or per-sample plaintext/ciphertext arrays may appear in `AnalysisState`, `state_trace.jsonl`, LLM prompt payloads, or final HTML/Markdown reports. (Tested in Task 1, Task 5, Task 6)
3. **Resume overwriting `attempts/001/` or re-running completed arms**: Interrupting mid-workflow and calling `resume` must preserve `attempts/001/` byte-for-byte, skip already-verified completed arms, and write resumed outputs into `attempts/002/`. (Tested in Task 1, Task 5)
4. **Cross-half information leakage in Innovation 2 `GeneralizedPeelPairNet`**: Perturbing ciphertext half $C'$ must produce exact zero change (0.0 max abs diff) in peeled logits for half $C$, and gradients from classification loss must flow non-zero into peeler parameters through `torch.sigmoid`. (Tested in Task 4)
5. **Non-writable `/home/node/.config/matplotlib` or missing CJK font crash in `reporting/`**: Chart generation must succeed cleanly in headless/restricted-home environments and export valid non-empty PNG and SVG files from saved JSON only. (Tested in Task 6)

---

## Dependency & Parallel Execution Graph

```text
Task 1 (Stage 1: schemas, storage, llm, configs)   [Sequential Foundation]
   ├──► Task 2 (Stage 2A: extraction + sandbox)    [Parallel]
   ├──► Task 3 (Stage 2B: topology + innovation1)  [Parallel]
   └──► Task 4 (Stage 2C: innovation2)             [Parallel]
           ├──► Task 5 (Stage 3A: execution + graph + cli + integration) [Parallel]
           └──► Task 6 (Stage 3B: reporting charts + report)             [Parallel]
```

---

### Task 1: Stage 1 — Foundation Schemas, Immutable RunStore & Guarded LLM Client

**Files:**
- Create: `cipher-agent/src/cipher_agent/__init__.py`
- Create: `cipher-agent/src/cipher_agent/schemas/__init__.py`
- Create: `cipher-agent/src/cipher_agent/schemas/cipher_spec.py`
- Create: `cipher-agent/src/cipher_agent/schemas/representation.py`
- Create: `cipher-agent/src/cipher_agent/schemas/experiment.py`
- Create: `cipher-agent/src/cipher_agent/schemas/state.py`
- Create: `cipher-agent/src/cipher_agent/storage/__init__.py`
- Create: `cipher-agent/src/cipher_agent/storage/run_store.py`
- Create: `cipher-agent/src/cipher_agent/storage/checkpoint.py`
- Create: `cipher-agent/src/cipher_agent/llm/__init__.py`
- Create: `cipher-agent/src/cipher_agent/llm/client.py`
- Create: `cipher-agent/src/cipher_agent/llm/fake.py`
- Create: `cipher-agent/configs/budget-smoke.json`
- Create: `cipher-agent/configs/budget-screen.json`
- Create: `cipher-agent/configs/budget-formal.json`
- Create: `cipher-agent/README.md`
- Test: `cipher-agent/tests/unit/test_schemas_unit.py`
- Test: `cipher-agent/tests/unit/test_storage_unit.py`
- Test: `cipher-agent/tests/unit/test_llm_unit.py`

**Interfaces:**
- Consumes: Standard library + `pydantic>=2.8` + `langchain_core` + `langchain_openai` + `langgraph.checkpoint.sqlite` (NO `torch` import anywhere in Task 1).
- Produces:
  - `cipher_agent.schemas.cipher_spec`:
    - `CipherFamily = Literal["SPN", "Feistel", "ARX", "Hybrid", "Unknown"]`
    - `BitOrder = Literal["MSB0", "LSB0"]`
    - `KatVector(BaseModel)`: `plaintext_hex: str`, `key_hex: str`, `ciphertext_hex: str`, `rounds: int`
    - `WordLayout(BaseModel)`: `num_words: int`, `word_bits: int`
    - `FinalRoundSpec(BaseModel)`: `operations: list[str]`, `has_bit_permutation: bool`, `has_word_rotations: bool`, `word_rotations: list[int]`, `has_modular_addition: bool`, `has_linear_mix: bool`, `feistel_like: bool`, `notes: str = ""`
    - `CipherSpecIR(BaseModel)`: `name: str`, `family: CipherFamily`, `block_bits: int`, `key_bits: int`, `total_rounds: int`, `bit_order: BitOrder = "MSB0"`, `word_layout: WordLayout`, `final_round: FinalRoundSpec`, `recommended_input_diff_hex: str | None = None`, `kat_vectors: list[KatVector] = []`, `source_path: str = ""`, `source_sha256: str = ""`
    - `SandboxVerificationReport(BaseModel)`: `passed: bool`, `ast_safe: bool`, `roundtrip_ok: bool`, `kat_status: Literal["PASS", "FAIL", "UNVERIFIED_NO_KAT"]`, `avalanche_ok: bool`, `code_sha256: str`, `errors: list[str] = []`
    - `VerifiedCipherArtifact(BaseModel)`: `spec: CipherSpecIR`, `module_path: str`, `code_sha256: str`, `verification: SandboxVerificationReport`
  - `cipher_agent.schemas.representation`:
    - `RepresentationKind = Literal["R0+", "R1_perm", "R2_fold", "R2_rot_fold", "R3_derived"]`
    - `CovScore(BaseModel)`: `cov_k1: float`, `cov_k3: float`, `cov_k7: float`, `mean_distance: float`, `pair_count: int`
    - `RepresentationSpec(BaseModel)`: `name: str`, `kind: RepresentationKind`, `block_bits: int`, `channels: int`, `length: int`, `bit_permutation: list[int] | None = None`, `word_grid: tuple[int, int] | None = None`, `inverse_word_rotations: list[int] | None = None`, `derived_channel_expr: str | None = None`, `derived_key_invariant: bool = False`, `cov_score: CovScore | None = None`, `rationale: str = ""`
    - `TopologyDiagnosis(BaseModel)`: `block_bits: int`, `coupling_pairs: list[tuple[int, int]]`, `detected_word_grid: tuple[int, int] | None`, `detected_word_rotations: list[int] | None`, `detected_permutation: list[int] | None`, `feistel_derived_verified: bool`, `candidates: list[RepresentationSpec]`, `selected_representation: str`
  - `cipher_agent.schemas.experiment`:
    - `ExecutionMode = Literal["demo_fast", "screen", "formal"]`
    - `BudgetPolicy(BaseModel)`: `execution_mode: ExecutionMode = "demo_fast"`, `device: str = "cpu"`, `max_llm_calls: int = 20`, `max_kat_repair_attempts: int = 3`, `max_total_gpu_minutes: float = 30.0`, `train_samples: int = 2048`, `dev_samples: int = 512`, `test_samples: int = 512`, `batch_size: int = 128`, `epochs: int = 3`, `scan_train_samples: int = 1024`, `scan_dev_samples: int = 256`, `scan_test_samples: int = 256`, `scan_epochs: int = 2`, `max_scan_rounds: int = 8`, `max_peel_rounds: int = 2`, `peel_epochs: int = 3`, `fusion_epochs: int = 3`, `include_mlp_control: bool = True`, `fixed_key_repeats: int = 1`, `require_human_approval: bool = False`, `seed: int = 20261225`
    - `EpochPoint(BaseModel)`: `epoch: int`, `train_loss: float`, `dev_acc: float`, `dev_bce: float`, `peel_exact_acc: float | None = None`
    - `ArmResult(BaseModel)`: `arm_name: str`, `backbone: str`, `representation_name: str`, `param_count: int`, `trunk_readout_sha256: str`, `best_epoch: int`, `dev_acc: float`, `dev_bce: float`, `test_acc: float`, `test_bce: float`, `wilson_ci_low: float`, `wilson_ci_high: float`, `learning_curve: list[EpochPoint]`, `checkpoint_path: str`, `checkpoint_sha256: str`
    - `Innovation1Result(BaseModel)`: `cipher_name: str`, `rounds: int`, `input_diff_hex: str`, `selected_representation: str`, `arms: list[ArmResult]`, `baseline_vs_best_delta_acc: float`, `mcnemar_chi2: float`, `mcnemar_p_value: float`, `status: str`
    - `RoundScanPoint(BaseModel)`: `rounds: int`, `test_acc: float`, `test_bce: float`, `wilson_ci_low: float`, `wilson_ci_high: float`, `is_near_random: bool`
    - `PeelProbeResult(BaseModel)`: `peel_rounds: int`, `peeler_kind: Literal["arx_carry_lstm", "spn_group_lstm", "generic_bit_bilstm"]`, `bit_acc: float`, `exact_block_acc: float`, `feasible: bool`, `checkpoint_path: str`, `checkpoint_sha256: str`
    - `Innovation2ArmResult(BaseModel)`: `arm_name: str`, `rounds: int`, `peel_rounds: int`, `test_acc: float`, `test_bce: float`, `wilson_ci_low: float`, `wilson_ci_high: float`, `peel_exact_acc: float | None = None`, `learning_curve: list[EpochPoint]`
    - `Innovation2Result(BaseModel)`: `cipher_name: str`, `input_diff_hex: str`, `frontier_scan: list[RoundScanPoint]`, `near_random_round: int`, `public_unmix_test_acc: float | None`, `peel_probes: list[PeelProbeResult]`, `selected_peel_rounds: int`, `selected_peeler_kind: str | None`, `arms: list[Innovation2ArmResult]`, `status: str`
  - `cipher_agent.schemas.state`:
    - `AnalysisState(TypedDict, total=False)` containing strictly public metadata and serialized models (never raw secrets/samples).
  - `cipher_agent.storage.run_store`:
    - `RunStore`: `claim(root: Path, run_id: str) -> RunStore`, `open_existing(root: Path, run_id: str) -> RunStore`, `start_attempt() -> Path`, `write_json_atomic(rel_path: str, payload: dict[str, Any]) -> tuple[Path, str]`, `write_text_atomic(rel_path: str, content: str) -> tuple[Path, str]`, `append_event(event: dict[str, Any]) -> None`, `record_artifact(key: str, path: Path) -> str`, `verify_manifest() -> bool`, `has_completed_step(step_name: str) -> bool`, `load_step_json(step_name: str) -> dict[str, Any] | None`.
  - `cipher_agent.storage.checkpoint`:
    - `open_sqlite_checkpointer(db_path: Path)` context manager wrapping `SqliteSaver.from_conn_string`.
  - `cipher_agent.llm.client`:
    - `LLMConfig(BaseModel)` (reads `CIPHER_AGENT_API_KEY`, `CIPHER_AGENT_BASE_URL`, `CIPHER_AGENT_MODEL`)
    - `GuardedLLMClient`: enforces `max_calls`, tracks call count & latency, supports `invoke_structured(messages, schema)` and `invoke_text(messages)`, raises `BudgetExceededError` when cap hit.
  - `cipher_agent.llm.fake`:
    - `FakeStructuredLLM`: deterministic offline test double returning scripted Pydantic objects / text responses by step or call sequence.

**Steps:**
- [ ] **Step 1:** Write failing unit tests in `tests/unit/test_schemas_unit.py`, `test_storage_unit.py`, `test_llm_unit.py` covering Pydantic validation (strict fields, invalid block_bits rejected), `RunStore.claim` refusing duplicate `run_id`, `start_attempt()` creating `attempts/001` then `attempts/002` without mutating `attempts/001`, SHA manifest verification, and `GuardedLLMClient` enforcing `max_calls` and rejecting secret-looking keys in state check helper.
- [ ] **Step 2:** Implement `schemas/`, `storage/`, `llm/`, budget presets (`configs/budget-{smoke,screen,formal}.json`), and `README.md`.
- [ ] **Step 3:** Run `ruff check .`, `mypy`, and `pytest tests/unit/test_schemas_unit.py tests/unit/test_storage_unit.py tests/unit/test_llm_unit.py -v`; confirm all green and zero `torch` import in `schemas`/`storage`/`llm`.

---

### Task 2: Stage 2A — Document/Source Ingestion, Cipher Codegen & Security Sandbox

**Files:**
- Create: `cipher-agent/src/cipher_agent/extraction/__init__.py`
- Create: `cipher-agent/src/cipher_agent/extraction/pdf_reader.py`
- Create: `cipher-agent/src/cipher_agent/extraction/prompts.py`
- Create: `cipher-agent/src/cipher_agent/extraction/sandbox.py`
- Create: `cipher-agent/src/cipher_agent/extraction/codegen.py`
- Test: `cipher-agent/tests/unit/test_extraction_unit.py`

**Interfaces:**
- Consumes: Task 1 (`CipherSpecIR`, `SandboxVerificationReport`, `VerifiedCipherArtifact`, `GuardedLLMClient`, `RunStore`).
- Produces:
  - `cipher_agent.extraction.pdf_reader`:
    - `IngestedDocument(BaseModel)`: `source_path: str`, `source_kind: Literal["pdf", "python", "c_cpp", "text"]`, `source_sha256: str`, `text: str`, `page_count: int`, `ocr_used: bool`
    - `read_source_document(path: Path, ocr_hook: Callable[[Path], str] | None = None) -> IngestedDocument` (handles `.pdf` via `pypdf`, `.py`, `.c/.h/.cpp/.hpp`, `.txt/.md`; falls back to `ocr_hook` if PDF text is empty).
  - `cipher_agent.extraction.sandbox`:
    - `check_ast_safety(source_code: str) -> list[str]` (returns list of violations; blocks disallowed imports, dunder attribute access like `__subclasses__`/`__globals__`/`__builtins__`, and calls to `eval`/`exec`/`open`/`compile`/`__import__`/`getattr`/`setattr`/`delattr`).
    - `verify_cipher_code(source_code: str, spec: CipherSpecIR, *, timeout_sec: float = 15.0, memory_limit_mb: int = 512) -> SandboxVerificationReport` (runs in isolated subprocess with `resource.setrlimit`, enforces protocol `expand_key`, `encrypt_round`, `encrypt_blocks`, `decrypt_blocks`, checks 64 random round-trips, verifies all Public KAT vectors if present, checks basic diffusion/non-constancy).
  - `cipher_agent.extraction.codegen`:
    - `GeneratedCipherBundle(BaseModel)`: `spec: CipherSpecIR`, `python_source: str`, `extraction_notes: str = ""`
    - `extract_and_verify_cipher(doc: IngestedDocument, llm: GuardedLLMClient, store: RunStore, *, max_repairs: int = 3, external_kats: list[KatVector] | None = None) -> VerifiedCipherArtifact` (bounded repair loop feeding exact sandbox/KAT failure diagnostics back to LLM; writes verified cipher module into `store` attempt dir).

**Steps:**
- [ ] **Step 1:** Write failing unit tests in `tests/unit/test_extraction_unit.py`:
  - `test_ast_safety_blocks_os_eval_dunder_and_getattr` (Review Focus #1)
  - `test_sandbox_passes_valid_toy_cipher_and_kat`
  - `test_sandbox_detects_wrong_kat_and_non_invertible_cipher`
  - `test_sandbox_enforces_timeout_on_infinite_loop`
  - `test_extract_and_verify_repairs_bad_first_attempt_within_cap`
  - `test_extract_and_verify_stops_after_max_repairs`
  - `test_pdf_and_c_source_reader` (using minimal synthetic PDF generated in-test via `pypdf` and a `.c` fixture).
- [ ] **Step 2:** Implement `pdf_reader.py`, `prompts.py`, `sandbox.py`, `codegen.py`.
- [ ] **Step 3:** Run `ruff check .`, `mypy`, and `pytest tests/unit/test_extraction_unit.py -v`.

---

### Task 3: Stage 2B — Innovation 1 Deterministic Topology Tracer & Generalized Dual-Backbone Runner

**Files:**
- Create: `cipher-agent/src/cipher_agent/topology/__init__.py`
- Create: `cipher-agent/src/cipher_agent/topology/tracer.py`
- Create: `cipher-agent/src/cipher_agent/topology/derived_check.py`
- Create: `cipher-agent/src/cipher_agent/topology/metrics.py`
- Create: `cipher-agent/src/cipher_agent/topology/planner.py`
- Create: `cipher-agent/src/cipher_agent/innovation1/__init__.py`
- Create: `cipher-agent/src/cipher_agent/innovation1/encoder.py`
- Create: `cipher-agent/src/cipher_agent/innovation1/models.py`
- Create: `cipher-agent/src/cipher_agent/innovation1/data.py`
- Create: `cipher-agent/src/cipher_agent/innovation1/runner.py`
- Test: `cipher-agent/tests/unit/test_topology_unit.py`
- Test: `cipher-agent/tests/unit/test_innovation1_unit.py`

**Interfaces:**
- Consumes: Task 1 (`CipherSpecIR`, `VerifiedCipherArtifact`, `RepresentationSpec`, `TopologyDiagnosis`, `CovScore`, `BudgetPolicy`, `Innovation1Result`, `RunStore`).
- Produces:
  - `cipher_agent.topology.metrics`:
    - `bit_positions_for_representation(rep: RepresentationSpec) -> list[int]` (maps MSB0 bit `0..block_bits-1` to spatial position `0..length-1`)
    - `compute_cov_score(coupling_pairs: Sequence[tuple[int, int]], rep: RepresentationSpec) -> CovScore`
  - `cipher_agent.topology.tracer`:
    - `trace_final_round_topology(cipher_module: Any, spec: CipherSpecIR, *, probe_samples: int = 32, seed: int = 17) -> tuple[list[tuple[int, int]], tuple[int, int] | None, list[int] | None, list[int] | None]` (deterministically perturbs each input bit of the final round across random states/round keys to derive direct output bit-coupling pairs `P(E)`, detect word grid `(m, w)`, optimize inverse word rotations `arg max Cov_k1`, and detect irregular bit permutation clustering).
  - `cipher_agent.topology.derived_check`:
    - `verify_key_cancelling_derived_channel(cipher_module: Any, spec: CipherSpecIR, expr_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], *, num_keys: int = 8) -> bool` (verifies public Feistel-style 1-round derived diff $D(C, C')$ is strictly invariant across independent round keys for fixed state pair).
  - `cipher_agent.topology.planner`:
    - `diagnose_and_plan_representations(artifact: VerifiedCipherArtifact, *, llm: GuardedLLMClient | None = None) -> TopologyDiagnosis` (combines deterministic tracing + optional LLM candidate enrichment, scores all candidates deterministically with `CovScore`, selects top representation while always retaining `R0+` baseline).
  - `cipher_agent.innovation1.encoder`:
    - `encode_bits(bits: torch.Tensor, rep: RepresentationSpec, derived_fn: Callable[[torch.Tensor], torch.Tensor] | None = None) -> torch.Tensor` (maps `[B, 1, 2, block_bits]` FP32 bits -> `[B, C, L]` deterministically).
  - `cipher_agent.innovation1.models`:
    - `FlexibleUnifiedRepResNet(channels_in: int, length: int, block_bits: int)` with `initialize_paired(shared_seed: int, adapter_seed: int)`, `trunk_readout_sha256() -> str`, `parameter_count() -> int`.
    - `FlexibleUnifiedRepMLP(channels_in: int, length: int, block_bits: int)` with `initialize_paired(...)`, `trunk_readout_sha256() -> str`, `parameter_count() -> int`.
  - `cipher_agent.innovation1.data`:
    - `probe_best_input_diff(cipher_module: Any, spec: CipherSpecIR, *, seed: int = 17) -> str` (fast deterministic low-round single-bit/word-boundary bias probe if paper omitted `recommended_input_diff_hex`).
    - `generate_random_key_pair_split(cipher_module: Any, spec: CipherSpecIR, rounds: int, input_diff_hex: str, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]` (keys generated internally via `np.random.Generator` / OS CSPRNG seed, never returned).
  - `cipher_agent.innovation1.runner`:
    - `wilson_interval(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]`
    - `mcnemar_exact_or_cc(baseline_correct: np.ndarray, candidate_correct: np.ndarray) -> tuple[float, float]`
    - `run_innovation1_experiment(artifact: VerifiedCipherArtifact, diagnosis: TopologyDiagnosis, budget: BudgetPolicy, store: RunStore, *, rounds: int | None = None, input_diff_hex: str | None = None) -> Innovation1Result`

**Steps:**
- [ ] **Step 1:** Write failing unit tests in `tests/unit/test_topology_unit.py` and `tests/unit/test_innovation1_unit.py`:
  - `test_cov_score_matches_thesis_ground_truth_for_speck_skinny_lea_present` (verifies exact `Cov_k1`/`Cov_k3`: `R0+`=0%, `R2` SPECK=100%, `R2_4x16` SKINNY=100%, `R2_4x32` LEA=0%, `R2_rot4x32` LEA=100%)
  - `test_tracer_recovers_word_grid_and_inverse_rotation_on_synthetic_arx`
  - `test_derived_check_accepts_feistel_diff_and_rejects_key_dependent_fn`
  - `test_flexible_resnet_and_mlp_paired_trunk_readout_sha256_identical_across_shapes`
  - `test_innovation1_runner_cpu_smoke_produces_valid_result_and_no_key_leak`
- [ ] **Step 2:** Implement `topology/` and `innovation1/`.
- [ ] **Step 3:** Run `ruff check .`, `mypy`, and `pytest tests/unit/test_topology_unit.py tests/unit/test_innovation1_unit.py -v`.

---

### Task 4: Stage 2C — Innovation 2 Frontier Scanner, Public Unmix, Peelers & Soft-Gated Fusion

**Files:**
- Create: `cipher-agent/src/cipher_agent/innovation2/__init__.py`
- Create: `cipher-agent/src/cipher_agent/innovation2/frontier.py`
- Create: `cipher-agent/src/cipher_agent/innovation2/public_unmix.py`
- Create: `cipher-agent/src/cipher_agent/innovation2/peelers.py`
- Create: `cipher-agent/src/cipher_agent/innovation2/fusion.py`
- Create: `cipher-agent/src/cipher_agent/innovation2/runner.py`
- Test: `cipher-agent/tests/unit/test_innovation2_unit.py`

**Interfaces:**
- Consumes: Task 1 (`VerifiedCipherArtifact`, `TopologyDiagnosis`, `RepresentationSpec`, `BudgetPolicy`, `Innovation2Result`, `RunStore`) and Task 3 (`encode_bits`, `FlexibleUnifiedRepResNet`, `wilson_interval`, `generate_random_key_pair_split`).
- Produces:
  - `cipher_agent.innovation2.frontier`:
    - `scan_direct_frontier(cipher_module: Any, spec: CipherSpecIR, rep: RepresentationSpec, input_diff_hex: str, budget: BudgetPolicy, *, start_round: int = 1) -> tuple[list[RoundScanPoint], int]` (sweeps rounds up to `min(spec.total_rounds, budget.max_scan_rounds)` and locates first near-random round `r_rand` where Wilson CI lower bound `<= 0.50` or `test_acc < 0.505`).
  - `cipher_agent.innovation2.public_unmix`:
    - `probe_public_unmix(cipher_module: Any, spec: CipherSpecIR, rep: RepresentationSpec, rounds: int, input_diff_hex: str, budget: BudgetPolicy) -> float | None` (applies zero-key single-round inverse decryption if `decrypt_blocks` exists and evaluates direct distinguisher test accuracy).
  - `cipher_agent.innovation2.peelers`:
    - `select_peeler_kind(spec: CipherSpecIR, diagnosis: TopologyDiagnosis) -> Literal["arx_carry_lstm", "spn_group_lstm", "generic_bit_bilstm"]`
    - `build_peeler(peeler_kind: str, block_bits: int, word_layout: WordLayout) -> nn.Module` (maps `[N, block_bits]` FP32 bits -> `[N, block_bits]` logits; `ARXCarryLSTM`, `SPNGroupLSTM`, `GenericBitBiLSTM`).
  - `cipher_agent.innovation2.fusion`:
    - `GeneralizedPeelPairNet(peeler: nn.Module, classifier: nn.Module, rep: RepresentationSpec, block_bits: int)`:
      - `forward_with_peel(inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]` (strictly independent per half `[2B, block_bits]`, `torch.sigmoid` soft gate, never hard threshold, encodes soft state pair with `rep` into `classifier`).
      - `build_differential_optimizer(net: GeneralizedPeelPairNet, *, base_lr: float = 1e-3, peeler_lr_ratio: float = 0.2) -> torch.optim.Optimizer` (1:5 differential LR).
  - `cipher_agent.innovation2.runner`:
    - `run_innovation2_experiment(artifact: VerifiedCipherArtifact, diagnosis: TopologyDiagnosis, best_rep: RepresentationSpec, input_diff_hex: str, budget: BudgetPolicy, store: RunStore, *, forced_round: int | None = None) -> Innovation2Result` (fixed synthetic key inside runner with strictly disjoint TRAIN/DEV/TEST plaintext panels; probes `k=1..max_peel_rounds`, runs direct vs public-unmix vs frozen-peel vs warm-start soft-gated E2E arms).

**Steps:**
- [ ] **Step 1:** Write failing unit tests in `tests/unit/test_innovation2_unit.py`:
  - `test_peel_pair_net_zero_cross_half_leakage` (Review Focus #4: changing `C'` leaves `peel_logits[:, 0, :]` identical with 0.0 diff)
  - `test_peel_pair_net_gradients_flow_through_sigmoid_to_peeler` (Review Focus #4)
  - `test_peeler_selection_matches_arx_spn_feistel_specs`
  - `test_fixed_key_panel_disjointness_and_no_key_in_result_json`
  - `test_innovation2_runner_cpu_smoke_scans_probes_and_runs_fusion`
- [ ] **Step 2:** Implement `frontier.py`, `public_unmix.py`, `peelers.py`, `fusion.py`, `runner.py`.
- [ ] **Step 3:** Run `ruff check .`, `mypy`, and `pytest tests/unit/test_innovation2_unit.py -v`.

---

### Task 5: Stage 3A — ExecutionBackend, Cooperative BudgetMeter, LangGraph Workflow & CLI

**Files:**
- Create: `cipher-agent/src/cipher_agent/execution/__init__.py`
- Create: `cipher-agent/src/cipher_agent/execution/budget.py`
- Create: `cipher-agent/src/cipher_agent/execution/backend.py`
- Create: `cipher-agent/src/cipher_agent/graph/__init__.py`
- Create: `cipher-agent/src/cipher_agent/graph/nodes.py`
- Create: `cipher-agent/src/cipher_agent/graph/edges.py`
- Create: `cipher-agent/src/cipher_agent/graph/workflow.py`
- Create: `cipher-agent/src/cipher_agent/cli.py`
- Create: `cipher-agent/src/cipher_agent/__main__.py`
- Test: `cipher-agent/tests/integration/test_workflow_e2e.py`
- Test: `cipher-agent/tests/unit/test_cli_unit.py`

**Interfaces:**
- Consumes: Task 1–4 + Task 6 (`render_all_charts`, `render_report` via clean call contract defined below).
- Produces:
  - `cipher_agent.execution.budget`: `BudgetMeter` (tracks wall seconds, LLM calls, repair rounds; `check_or_raise()`).
  - `cipher_agent.execution.backend`: `ExecutionBackend` Protocol + `LocalExecutionBackend` + `RemoteExecutionStub` (cleanly raising `NotImplementedError("REMOTE_BACKEND_NOT_CONFIGURED")` with documented hook contract).
  - `cipher_agent.graph.workflow`:
    - `build_analysis_graph(*, llm: GuardedLLMClient, store: RunStore, backend: ExecutionBackend, checkpointer: Any = None)` returning compiled LangGraph `StateGraph` implementing all nodes in Spec Section 4.2 (`ingest_input` -> `extract_cipher` <-> `verify_cipher_sandbox` -> optional `interrupt` -> `diagnose_topology` -> `plan_innovation1` -> optional `interrupt` -> `run_innovation1` -> `scan_frontier` -> `probe_innovation2` -> `run_innovation2_fusion`/`record_infeasible_boundary` -> `render_charts_and_report`).
  - `cipher_agent.cli`:
    - `main(argv: Sequence[str] | None = None) -> int` supporting subcommands:
      - `check --input <path> --budget <json>` (strictly no `torch` import, no file writes, validates input file + budget JSON + LLM env presence status)
      - `analyze --input <path> --budget <json> --root <dir> --run-id <id> [--input-diff HEX] [--rounds N] [--kat-file PATH] [--auto-approve]`
      - `resume --root <dir> --run-id <id> [--approve]`
      - `report --root <dir> --run-id <id>` (read-only re-render of charts & report from saved JSONs)

**Steps:**
- [ ] **Step 1:** Write failing tests in `tests/unit/test_cli_unit.py` and `tests/integration/test_workflow_e2e.py`:
  - `test_cli_check_does_not_import_torch_or_write_files`
  - `test_e2e_workflow_with_fake_llm_and_toy_cipher_produces_charts_and_report` (covers KAT repair on attempt 1 -> pass on attempt 2 -> Innovation 1 -> Innovation 2 -> charts + report)
  - `test_e2e_interrupt_and_resume_creates_attempt_002_without_modifying_attempt_001` (Review Focus #3)
  - `test_state_and_trace_contain_no_runtime_secrets` (Review Focus #2)
- [ ] **Step 2:** Implement `execution/`, `graph/`, `cli.py`, `__main__.py`.
- [ ] **Step 3:** Run `ruff check .`, `mypy`, and `pytest tests/unit/test_cli_unit.py tests/integration/test_workflow_e2e.py -v`.

---

### Task 6: Stage 3B — Read-Only Accuracy Curve Charts & Evidence-Bound Reporting

**Files:**
- Create: `cipher-agent/src/cipher_agent/reporting/__init__.py`
- Create: `cipher-agent/src/cipher_agent/reporting/charts.py`
- Create: `cipher-agent/src/cipher_agent/reporting/report.py`
- Test: `cipher-agent/tests/unit/test_reporting_unit.py`

**Interfaces:**
- Consumes: Task 1 (`RunStore`, `CipherSpecIR`, `TopologyDiagnosis`, `Innovation1Result`, `Innovation2Result`) + `matplotlib` (NO `torch`, NO cipher imports!).
- Produces:
  - `cipher_agent.reporting.charts`:
    - `ChartArtifacts(BaseModel)`: `innovation1_png: str | None`, `innovation1_svg: str | None`, `innovation2_frontier_png: str | None`, `innovation2_frontier_svg: str | None`, `innovation2_dynamics_png: str | None`, `innovation2_dynamics_svg: str | None`
    - `render_all_charts(run_dir: Path, out_dir: Path) -> ChartArtifacts` (strictly reads saved `innovation1_result.json`, `innovation2_result.json`, `topology_diagnosis.json` from `run_dir`, sets writable `MPLCONFIGDIR` if needed and headless `Agg` backend, generates PNG + SVG accuracy change curves).
  - `cipher_agent.reporting.report`:
    - `ReportArtifacts(BaseModel)`: `markdown_path: str`, `html_path: str`, `charts: ChartArtifacts`, `provenance_sha256: dict[str, str]`
    - `render_report(run_dir: Path, out_dir: Path, *, llm_summary: str | None = None) -> ReportArtifacts` (reads only saved JSONs and manifest, embeds SVG/PNG references and exact programmatic tables with `run_id` + JSON field path provenance, writes `report.md` and self-contained `report.html`).

**Steps:**
- [ ] **Step 1:** Write failing tests in `tests/unit/test_reporting_unit.py`:
  - `test_render_all_charts_and_report_with_readonly_mpl_home` (Review Focus #5: sets `HOME` to non-writable path, verifies valid non-empty PNG/SVG/MD/HTML created)
  - `test_reporting_never_imports_torch_or_cipher_modules` (Review Focus #2 & Global Constraint #7)
  - `test_report_embeds_exact_saved_metrics_and_run_id_provenance`
- [ ] **Step 2:** Implement `charts.py` and `report.py`.
- [ ] **Step 3:** Run `ruff check .`, `mypy`, and `pytest tests/unit/test_reporting_unit.py -v`.

---

## Verification Gate (Stage 4 & Stage 5)

1. Stage 4 independent read-only code review over full `cipher-agent/` diff (separate fresh session `subopenai/deepseek-flash:high` or `subopenai/glm:high` + main-agent cross-check).
2. Stage 5 controller fresh verification from `.worktrees/innovation3-agent/cipher-agent`:
   - `.venv/bin/python -m ruff check .`
   - `.venv/bin/python -m mypy`
   - `.venv/bin/python -m pytest -v`
   - Clean CLI check: `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -m cipher_agent check --input tests/fixtures/... --budget configs/budget-smoke.json`
   - Clean offline E2E smoke via `pytest tests/integration/test_workflow_e2e.py -v` and inspection of rendered PNG/SVG/HTML outputs.
