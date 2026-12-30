// Strict TypeScript mirrors of cipher_agent/web/schemas.py and the persisted
// cipher-agent JSON artifacts. All payloads are read-only projections of
// files on disk; fields marked optional/nullable may be absent on partial runs.

export interface PendingInterrupt {
  gate: string;
  message: string;
  payload: Record<string, unknown>;
}

export type AnalysisScope = "both" | "innovation1" | "innovation2";
export type ExtractorBackend = "pi_sdk" | "auto" | "langchain";

export interface RunSummary {
  run_id: string;
  status: string;
  cipher_name: string | null;
  analysis_scope?: AnalysisScope;
  attempts_count: number;
  has_innovation1: boolean;
  has_innovation2: boolean;
  interrupted: boolean;
  pending_gate: string | null;
  manifest_valid: boolean;
  created_at: string | null;
}

export interface BudgetPolicy {
  execution_mode: string;
  analysis_scope?: AnalysisScope;
  extractor_backend?: ExtractorBackend;
  max_extractor_tool_calls?: number;
  device: string;
  max_llm_calls: number;
  max_kat_repair_attempts: number;
  max_total_gpu_minutes: number;
  train_samples: number;
  dev_samples: number;
  test_samples: number;
  batch_size: number;
  epochs: number;
  scan_train_samples: number;
  scan_dev_samples: number;
  scan_test_samples: number;
  scan_epochs: number;
  max_scan_rounds: number;
  max_peel_rounds: number;
  peel_epochs: number;
  fusion_epochs: number;
  include_mlp_control: boolean;
  fixed_key_repeats: number;
  require_human_approval: boolean;
  seed: number;
}

export interface KatVector {
  plaintext_hex: string;
  key_hex: string;
  ciphertext_hex: string;
  rounds: number;
}

export interface WordLayout {
  num_words: number;
  word_bits: number;
}

export interface FinalRoundSpec {
  operations: string[];
  has_bit_permutation: boolean;
  has_word_rotations: boolean;
  word_rotations: number[];
  has_modular_addition: boolean;
  has_linear_mix: boolean;
  feistel_like: boolean;
  notes: string;
}

export interface CipherSpecIR {
  name: string;
  family: string;
  block_bits: number;
  key_bits: number;
  total_rounds: number;
  bit_order: string;
  word_layout: WordLayout;
  final_round: FinalRoundSpec;
  recommended_input_diff_hex: string | null;
  kat_vectors: KatVector[];
  source_path: string;
  source_sha256: string;
}

export interface SandboxVerificationReport {
  passed: boolean;
  ast_safe: boolean;
  roundtrip_ok: boolean;
  kat_status: string;
  avalanche_ok: boolean;
  code_sha256: string;
  errors: string[];
}

export interface VerifiedCipherArtifact {
  spec: CipherSpecIR;
  module_path: string;
  code_sha256: string;
  verification: SandboxVerificationReport;
}

export interface CovScore {
  cov_k1: number;
  cov_k3: number;
  cov_k7: number;
  mean_distance: number;
  pair_count: number;
}

export interface RepresentationSpec {
  name: string;
  kind: string;
  block_bits: number;
  channels: number;
  length: number;
  bit_permutation: number[] | null;
  word_grid: number[] | null;
  inverse_word_rotations: number[] | null;
  derived_channel_expr: string | null;
  derived_key_invariant: boolean;
  gpd_mode?: string;
  gpd_params?: Record<string, number> | null;
  cov_score: CovScore | null;
  rationale: string;
}

export interface TopologyDiagnosis {
  block_bits: number;
  coupling_pairs: number[][];
  detected_word_grid: number[] | null;
  detected_word_rotations: number[] | null;
  detected_permutation: number[] | null;
  feistel_derived_verified: boolean;
  final_round_update_density?: number | null;
  stop_boundary?: string;
  stop_boundary_reason?: string;
  stage1_representation?: string | null;
  stage2_representation?: string | null;
  candidates: RepresentationSpec[];
  selected_representation: string;
}

export interface EpochPoint {
  epoch: number;
  train_loss: number;
  dev_acc: number;
  dev_bce: number;
  peel_exact_acc: number | null;
}

export interface ArmResult {
  arm_name: string;
  backbone: string;
  representation_name: string;
  param_count: number;
  trunk_readout_sha256: string;
  best_epoch: number;
  dev_acc: number;
  dev_bce: number;
  test_acc: number;
  test_bce: number;
  wilson_ci_low: number;
  wilson_ci_high: number;
  learning_curve: EpochPoint[];
  checkpoint_path: string;
  checkpoint_sha256: string;
}

export interface Innovation1Result {
  cipher_name: string;
  rounds: number;
  input_diff_hex: string;
  selected_representation: string;
  arms: ArmResult[];
  baseline_vs_best_delta_acc: number;
  mcnemar_chi2: number;
  mcnemar_p_value: number;
  status: string;
}

export interface RoundScanPoint {
  rounds: number;
  test_acc: number;
  test_bce: number;
  wilson_ci_low: number;
  wilson_ci_high: number;
  is_near_random: boolean;
}

export interface PeelProbeResult {
  peel_rounds: number;
  peeler_kind: string;
  bit_acc: number;
  active_bit_acc?: number | null;
  exact_block_acc: number;
  feasible: boolean;
  checkpoint_path: string;
  checkpoint_sha256: string;
}

export interface Innovation2ArmResult {
  arm_name: string;
  rounds: number;
  peel_rounds: number;
  test_acc: number;
  test_bce: number;
  wilson_ci_low: number;
  wilson_ci_high: number;
  peel_exact_acc: number | null;
  learning_curve: EpochPoint[];
}

export interface Innovation2Result {
  cipher_name: string;
  input_diff_hex: string;
  frontier_scan: RoundScanPoint[];
  near_random_round: number;
  public_unmix_test_acc: number | null;
  peel_probes: PeelProbeResult[];
  selected_peel_rounds: number;
  selected_peeler_kind: string | null;
  arms: Innovation2ArmResult[];
  status: string;
}

export interface RunDetail {
  run_id: string;
  status: string;
  interrupted: boolean;
  pending_interrupt: PendingInterrupt | null;
  attempts: string[];
  selected_attempt: string | null;
  budget: BudgetPolicy | null;
  verified_cipher: VerifiedCipherArtifact | null;
  topology_diagnosis: TopologyDiagnosis | null;
  innovation1_result: Innovation1Result | null;
  innovation2_result: Innovation2Result | null;
  manifest_valid: boolean;
  report_files: string[];
  active_process: boolean;
}

export type ApiType = "openai-completions" | "openai-responses";

export type ThinkingLevel =
  | "off"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh"
  | "max";

export interface PiModelInfo {
  provider: string;
  model_id: string;
  name: string;
  api?: ApiType;
  base_url: string | null;
  reasoning: boolean;
  context_window: number | null;
  max_tokens: number | null;
  thinking_levels: string[];
  thinking_level_map: Record<string, string>;
}

export interface WebLLMOptions {
  provider?: string | null;
  base_url?: string | null;
  api_key?: string | null;
  model?: string | null;
  api_type?: ApiType | null;
  thinking_level?: ThinkingLevel | null;
  context_window?: number | null;
  max_tokens?: number | null;
  max_source_chars?: number | null;
  temperature?: number | null;
  timeout_sec?: number | null;
  max_retries?: number | null;
}

export interface LLMTestRequest {
  use_pi_ds_flash: boolean;
  llm_config: WebLLMOptions;
}

export interface LLMTestResponse {
  ok: boolean;
  model: string;
  api_type: string;
  base_url_host: string | null;
  thinking_level: string | null;
  reasoning_effort: string | null;
  latency_ms: number;
  reply_preview: string;
  error: string | null;
}

export interface LLMModelsRequest {
  base_url?: string | null;
  api_key?: string | null;
  use_env_fallback?: boolean;
  timeout_sec?: number;
}

export interface FetchedModelItem {
  id: string;
  display_name: string | null;
  owned_by: string | null;
  context_window: number | null;
  max_tokens: number | null;
}

export interface LLMModelsResponse {
  ok: boolean;
  base_url_host: string | null;
  models: FetchedModelItem[];
  latency_ms: number;
  error: string | null;
}

export interface HealthResponse {
  ok: boolean;
  runs_root: string;
  llm_configured: boolean;
  env_llm_configured?: boolean;
  llm_model: string;
  llm_base_url: string | null;
  llm_defaults?: Record<string, unknown>;
  pi_ds_flash_configured: boolean;
  pi_models?: PiModelInfo[];
  pi_extractor_ready?: boolean;
  pi_extractor_node_version?: string | null;
  pi_extractor_reason?: string | null;
  pdf_image_render_available?: boolean;
  cpu_count?: number;
  cpu_name?: string | null;
  gpu_hardware_detected?: boolean;
  gpu_memory_mib?: number | null;
  torch_installed?: boolean;
  torch_cuda_version?: string | null;
  recommended_device?: string;
  cuda_available: boolean;
  gpu_name: string | null;
  active_run_id: string | null;
  presets: Record<string, BudgetPolicy>;
}

export interface CheckResponse {
  ok: boolean;
  input_filename: string;
  input_sha256: string;
  input_size: number;
  budget_valid: boolean;
  execution_mode: string;
  device: string;
  llm_configured: boolean;
  llm_model: string;
  llm_provider?: string | null;
  llm_base_url_host?: string | null;
  llm_api_type?: string | null;
  llm_thinking_level?: string | null;
  llm_reasoning_effort?: string | null;
  llm_context_window?: number | null;
  llm_max_tokens?: number | null;
  llm_max_source_chars?: number | null;
  llm_timeout_sec?: number | null;
  llm_max_retries?: number | null;
}

export interface CreateRunResponse {
  ok: boolean;
  run_id: string;
  kind: string;
  pid: number;
  started_at: string;
  status: string;
}

export type ResumeAction = "approve" | "approve_all" | "reject";

export interface ResumeResponse {
  ok: boolean;
  run_id: string;
  action: ResumeAction;
  kind: string;
  pid: number;
  started_at: string;
  status: string;
}

export interface CancelResponse {
  ok: boolean;
  run_id: string;
  cancelled: boolean;
  pid: number | null;
  message: string;
}

export interface LogsResponse {
  run_id: string;
  active: boolean;
  lines: string[];
  truncated: boolean;
}

export interface ReportResponse {
  ok: boolean;
  run_id: string;
  report: Record<string, unknown>;
  report_files: string[];
}

export interface TraceEvent {
  event?: string;
  node?: string;
  run_id?: string;
  timestamp?: string;
  [key: string]: unknown;
}

export interface StreamStatusPayload {
  run_id: string;
  status: string;
  interrupted: boolean;
  pending_interrupt: PendingInterrupt | null;
  active_process: boolean;
  timestamp: string;
}

export interface CheckInput {
  inputFile: File;
  budgetJson: string;
  usePiDsFlash: boolean;
  llmConfigJson?: string | null;
}

export interface CreateRunInput {
  inputFile: File;
  katFile: File | null;
  runId: string;
  budgetJson: string;
  rounds: number | null;
  inputDiff: string | null;
  autoApprove: boolean;
  usePiDsFlash: boolean;
  llmConfigJson?: string | null;
}

export type TabKey = "new" | "live" | "results" | "compare";
