import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  Download,
  ExternalLink,
  FileText,
  FileWarning,
  Info,
  Layers,
  Loader2,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type {
  ArmResult,
  Innovation2ArmResult,
  PeelProbeResult,
  RunDetail,
  VerifiedCipherArtifact,
} from "../types/api";
import {
  ApiError,
  artifactUrl,
  fetchRun,
  postReport,
} from "../api/client";
import {
  boolLabel,
  fmtCi,
  fmtDelta,
  fmtInt,
  fmtNum,
  fmtPct,
  fmtVector,
  isFiniteNumber,
  scalarText,
  shortHash,
} from "../utils/format";
import { runStatusMeta, statusToneClass } from "../utils/status";
import {
  FrontierChart,
  LearningCurveChart,
  PeelDriftChart,
  TestAccuracyBarChart,
} from "./Charts";

interface ResultsDashboardViewProps {
  runId: string;
  onRunsRefresh?: () => void;
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : String(error);
}

function MissingBlock({
  icon: Icon = Info,
  title,
  desc,
}: {
  icon?: typeof Info;
  title: string;
  desc: string;
}) {
  return (
    <div className="empty-state">
      <div className="empty-icon">
        <Icon size={17} />
      </div>
      <div>
        <div className="empty-title">{title}</div>
        <div className="empty-desc">{desc}</div>
      </div>
    </div>
  );
}

function GateCard({
  label,
  ok,
  text,
}: {
  label: string;
  ok: boolean;
  text?: string;
}) {
  return (
    <div
      className="stat-card"
      style={{
        borderColor: ok ? "var(--green-border)" : "var(--red-border)",
        background: ok ? "var(--green-bg)" : "var(--red-bg)",
      }}
    >
      <div
        className="stat-label"
        style={{ display: "flex", alignItems: "center", gap: 5 }}
      >
        {ok ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
        {label}
      </div>
      <div
        className="stat-value small"
        style={{ color: ok ? "var(--green)" : "var(--red)" }}
      >
        {text ?? (ok ? "通过" : "未通过")}
      </div>
    </div>
  );
}

function VerifiedCipherSection({
  artifact,
}: {
  artifact: VerifiedCipherArtifact;
}) {
  const spec = artifact.spec;
  const verification = artifact.verification;
  if (!spec || !verification) {
    return (
      <MissingBlock
        icon={FileWarning}
        title="verified_cipher.json 结构不完整"
        desc="产物缺少 spec 或 verification 字段，无法展示密码规格与核验详情。"
      />
    );
  }
  const finalRound = spec.final_round;
  const wordLayout = spec.word_layout;
  const katVectors = Array.isArray(spec.kat_vectors) ? spec.kat_vectors : [];
  const operations = Array.isArray(finalRound?.operations)
    ? finalRound.operations
    : [];
  const errors = Array.isArray(verification.errors)
    ? verification.errors
    : [];

  return (
    <div className="grid-2">
      <div className="form-stack">
        <div className="kv-grid">
          <div className="kv-item">
            <div className="kv-label">算法名称</div>
            <div className="kv-value mono">{scalarText(spec.name)}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">家族 family</div>
            <div className="kv-value mono">{scalarText(spec.family)}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">分组位宽 block_bits</div>
            <div className="kv-value mono">{fmtInt(spec.block_bits)} bit</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">密钥位宽 key_bits</div>
            <div className="kv-value mono">{fmtInt(spec.key_bits)} bit</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">总轮数 total_rounds</div>
            <div className="kv-value mono">{fmtInt(spec.total_rounds)}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">位序 bit_order</div>
            <div className="kv-value mono">{scalarText(spec.bit_order)}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">字布局 word_layout</div>
            <div className="kv-value mono">
              {wordLayout
                ? `${wordLayout.num_words} × ${wordLayout.word_bits} bit`
                : "—"}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">推荐输入差分</div>
            <div className="kv-value mono">
              {spec.recommended_input_diff_hex ?? "—"}
            </div>
          </div>
        </div>

        {finalRound ? (
          <div className="kv-item">
            <div className="kv-label">末轮结构 FinalRoundSpec</div>
            <div className="chip-list mt-8">
              {operations.map((op, idx) => (
                <span className="chip" key={idx}>
                  <span className="chip-val">{op}</span>
                </span>
              ))}
            </div>
            <div className="kv-grid mt-8">
              <div className="kv-item">
                <div className="kv-label">bit_permutation</div>
                <div className="kv-value mono">
                  {boolLabel(finalRound.has_bit_permutation)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">word_rotations</div>
                <div className="kv-value mono">
                  {boolLabel(finalRound.has_word_rotations)} ·{" "}
                  {fmtVector(finalRound.word_rotations, 8)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">modular_addition</div>
                <div className="kv-value mono">
                  {boolLabel(finalRound.has_modular_addition)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">linear_mix / feistel</div>
                <div className="kv-value mono">
                  {boolLabel(finalRound.has_linear_mix)} /{" "}
                  {boolLabel(finalRound.feistel_like)}
                </div>
              </div>
            </div>
            {finalRound.notes ? (
              <div className="field-hint mt-8">{finalRound.notes}</div>
            ) : null}
          </div>
        ) : null}

        <div className="kv-item">
          <div className="kv-label">来源与指纹</div>
          <div className="kv-value mono break-all">
            source_path: {scalarText(spec.source_path)}
          </div>
          <div className="kv-value mono break-all mt-8">
            source_sha256: {scalarText(spec.source_sha256)}
          </div>
        </div>

        {katVectors.length > 0 ? (
          <div>
            <div className="field-label" style={{ marginBottom: 6 }}>
              公开 KAT 向量（{katVectors.length} 组）
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th className="num">rounds</th>
                    <th>plaintext_hex</th>
                    <th>key_hex</th>
                    <th>ciphertext_hex</th>
                  </tr>
                </thead>
                <tbody>
                  {katVectors.map((kat, idx) => (
                    <tr key={idx}>
                      <td className="num">{kat.rounds}</td>
                      <td className="mono">{kat.plaintext_hex}</td>
                      <td className="mono">{kat.key_hex}</td>
                      <td className="mono">{kat.ciphertext_hex}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : null}
      </div>

      <div className="form-stack">
        <div
          className={`notice-box ${verification.passed ? "success" : "warn"}`}
        >
          {verification.passed ? (
            <CheckCircle2 size={16} className="icon" />
          ) : (
            <AlertTriangle size={16} className="icon" />
          )}
          <span>
            四重沙箱核验总结果：
            <strong>{verification.passed ? "全部通过" : "存在未通过门禁"}</strong>
            {" · "}
            KAT_status=<code>{scalarText(verification.kat_status)}</code>
          </span>
        </div>

        <div className="grid-2">
          <GateCard label="AST 安全检查" ok={verification.ast_safe === true} />
          <GateCard label="可逆性回环" ok={verification.roundtrip_ok === true} />
          <GateCard
            label="KAT 向量一致性"
            ok={verification.kat_status === "PASS"}
            text={scalarText(verification.kat_status)}
          />
          <GateCard label="雪崩效应门禁" ok={verification.avalanche_ok === true} />
        </div>

        <div className="kv-item">
          <div className="kv-label">code_sha256</div>
          <div className="kv-value mono break-all">
            {scalarText(artifact.code_sha256 ?? verification.code_sha256)}
          </div>
        </div>
        <div className="kv-item">
          <div className="kv-label">module_path</div>
          <div className="kv-value mono break-all">
            {scalarText(artifact.module_path)}
          </div>
        </div>

        {errors.length > 0 ? (
          <div className="error-box">
            <AlertTriangle size={15} className="icon" />
            <div>
              <div className="text-strong">验真错误明细（{errors.length}）</div>
              {errors.map((err, idx) => (
                <div key={idx} className="mono break-all mt-8">
                  {String(err)}
                </div>
              ))}
            </div>
          </div>
        ) : (
          <div className="notice-box success">
            <ShieldCheck size={15} className="icon" />
            <span>无验真错误记录；AST、可逆性、KAT 与雪崩门禁均已完成检查。</span>
          </div>
        )}
      </div>
    </div>
  );
}

function isRunRootReportPath(relPath: string): boolean {
  return relPath.startsWith("report/");
}

function findReportPath(
  files: string[],
  suffix: string,
  attempt: string | null,
): string | null {
  const list = Array.isArray(files) ? files : [];
  const matches = list.filter((file) => file.toLowerCase().endsWith(suffix));
  if (attempt) {
    const scoped = matches.filter((file) =>
      file.startsWith(`attempts/${attempt}/`),
    );
    if (scoped.length > 0) return scoped[0];
    // Strict attempt isolation: only the run-root report/ directory may serve
    // as a fallback; never silently borrow another attempt's report.
    const rootReport = matches.filter((file) => isRunRootReportPath(file));
    if (rootReport.length > 0) return rootReport[0];
    return null;
  }
  return matches.length > 0 ? matches[0] : null;
}

function pickAttemptCharts(
  files: string[],
  attempt: string | null,
): string[] {
  const list = Array.isArray(files) ? files : [];
  const charts = list.filter((file) => /\.(png|svg)$/i.test(file));
  if (attempt) {
    const scoped = charts.filter((file) =>
      file.startsWith(`attempts/${attempt}/`),
    );
    if (scoped.length > 0) return scoped;
    // Strict attempt isolation: only fall back to run-root report/ charts.
    return charts.filter((file) => isRunRootReportPath(file));
  }
  return charts;
}

function fileName(relPath: string): string {
  const parts = relPath.split("/");
  return parts[parts.length - 1] ?? relPath;
}

function ArmsTable({ arms }: { arms: ArmResult[] }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>arm_name</th>
            <th>backbone</th>
            <th>representation</th>
            <th className="num">param_count</th>
            <th className="num">best_epoch</th>
            <th className="num">dev_acc</th>
            <th className="num">dev_bce</th>
            <th className="num">test_acc</th>
            <th className="num">test_bce</th>
            <th>Wilson 95% CI</th>
            <th>checkpoint_sha256</th>
            <th>trunk_readout_sha256</th>
          </tr>
        </thead>
        <tbody>
          {arms.map((arm) => (
            <tr key={arm.arm_name}>
              <td className="cell-strong mono">{arm.arm_name}</td>
              <td>{arm.backbone}</td>
              <td className="mono">{arm.representation_name}</td>
              <td className="num">{fmtInt(arm.param_count)}</td>
              <td className="num">{arm.best_epoch}</td>
              <td className="num">{fmtPct(arm.dev_acc, 2)}</td>
              <td className="num">{fmtNum(arm.dev_bce, 4)}</td>
              <td className="num cell-strong">{fmtPct(arm.test_acc, 2)}</td>
              <td className="num">{fmtNum(arm.test_bce, 4)}</td>
              <td className="num">
                {fmtCi(arm.wilson_ci_low, arm.wilson_ci_high, 2)}
              </td>
              <td className="hash-cell" title={arm.checkpoint_sha256}>
                {shortHash(arm.checkpoint_sha256, 12)}
              </td>
              <td className="hash-cell" title={arm.trunk_readout_sha256}>
                {shortHash(arm.trunk_readout_sha256, 12)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function PeelProbesTable({ probes }: { probes: PeelProbeResult[] }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th className="num">peel_rounds</th>
            <th>peeler_kind</th>
            <th className="num">bit_acc</th>
            <th className="num">exact_block_acc</th>
            <th>feasible</th>
            <th>checkpoint_sha256</th>
          </tr>
        </thead>
        <tbody>
          {probes.map((probe, idx) => (
            <tr key={`${probe.peel_rounds}-${probe.peeler_kind}-${idx}`}>
              <td className="num">{probe.peel_rounds}</td>
              <td className="mono">{probe.peeler_kind}</td>
              <td className="num">{fmtPct(probe.bit_acc, 2)}</td>
              <td className="num cell-strong">
                {fmtPct(probe.exact_block_acc, 2)}
              </td>
              <td>
                <span className={`tag ${probe.feasible ? "ok" : "bad"}`}>
                  {probe.feasible ? "可行" : "不可行"}
                </span>
              </td>
              <td className="hash-cell" title={probe.checkpoint_sha256}>
                {shortHash(probe.checkpoint_sha256, 14)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function FusionArmsTable({ arms }: { arms: Innovation2ArmResult[] }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>arm_name</th>
            <th className="num">rounds</th>
            <th className="num">peel_rounds</th>
            <th className="num">test_acc</th>
            <th className="num">test_bce</th>
            <th>Wilson 95% CI</th>
            <th className="num">peel_exact_acc</th>
          </tr>
        </thead>
        <tbody>
          {arms.map((arm, idx) => (
            <tr key={`${arm.arm_name}-${idx}`}>
              <td className="cell-strong mono">{arm.arm_name}</td>
              <td className="num">{arm.rounds}</td>
              <td className="num">{arm.peel_rounds}</td>
              <td className="num cell-strong">{fmtPct(arm.test_acc, 2)}</td>
              <td className="num">{fmtNum(arm.test_bce, 4)}</td>
              <td className="num">
                {fmtCi(arm.wilson_ci_low, arm.wilson_ci_high, 2)}
              </td>
              <td className="num">{fmtPct(arm.peel_exact_acc, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function ResultsDashboardView({
  runId,
  onRunsRefresh,
}: ResultsDashboardViewProps) {
  const [selectedAttempt, setSelectedAttempt] = useState<string | null>(null);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [rerendering, setRerendering] = useState(false);
  const [rerenderError, setRerenderError] = useState<string | null>(null);
  const [rerenderMessage, setRerenderMessage] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setDetail(null);
    fetchRun(runId, selectedAttempt)
      .then((next) => {
        if (cancelled) return;
        setDetail(next);
        setLoading(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(errorMessage(err));
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, selectedAttempt, reloadNonce]);

  const handleRerender = async () => {
    setRerendering(true);
    setRerenderError(null);
    setRerenderMessage(null);
    try {
      const result = await postReport(runId);
      const count = Array.isArray(result.report_files)
        ? result.report_files.length
        : 0;
      setRerenderMessage(`离线报告只读重渲染完成，当前可下载产物 ${count} 个。`);
      try {
        const next = await fetchRun(runId, selectedAttempt);
        setDetail(next);
      } catch {
        // Keep existing detail if the follow-up refresh fails.
      }
      onRunsRefresh?.();
    } catch (err) {
      setRerenderError(errorMessage(err));
    } finally {
      setRerendering(false);
    }
  };

  const activeAttempt = useMemo(() => {
    if (selectedAttempt) return selectedAttempt;
    if (detail?.selected_attempt) return detail.selected_attempt;
    if (detail && detail.attempts.length > 0) {
      return detail.attempts[detail.attempts.length - 1];
    }
    return null;
  }, [selectedAttempt, detail]);

  const reportFiles = detail?.report_files ?? [];
  const htmlPath = useMemo(
    () => findReportPath(reportFiles, "report.html", activeAttempt),
    [reportFiles, activeAttempt],
  );
  const mdPath = useMemo(
    () => findReportPath(reportFiles, "report.md", activeAttempt),
    [reportFiles, activeAttempt],
  );
  const charts = useMemo(
    () => pickAttemptCharts(reportFiles, activeAttempt),
    [reportFiles, activeAttempt],
  );
  const htmlFromRootFallback =
    htmlPath !== null &&
    activeAttempt !== null &&
    isRunRootReportPath(htmlPath);
  const mdFromRootFallback =
    mdPath !== null &&
    activeAttempt !== null &&
    isRunRootReportPath(mdPath);
  const chartsFromRootFallback =
    charts.length > 0 &&
    activeAttempt !== null &&
    charts.every((path) => isRunRootReportPath(path));

  const verified = detail?.verified_cipher ?? null;
  const topology = detail?.topology_diagnosis ?? null;
  const innovation1 = detail?.innovation1_result ?? null;
  const innovation2 = detail?.innovation2_result ?? null;
  const cipherName =
    verified?.spec?.name ?? innovation1?.cipher_name ?? innovation2?.cipher_name;
  const statusMeta = detail ? runStatusMeta(detail.status) : null;

  const selectedTopologyCandidate = useMemo(() => {
    if (!topology) return null;
    const selected = topology.selected_representation;
    const candidates = Array.isArray(topology.candidates)
      ? topology.candidates
      : [];
    return candidates.find((candidate) => candidate.name === selected) ?? null;
  }, [topology]);

  return (
    <div className="view">
      <div className="view-header">
        <div>
          <h1 className="view-title">
            <BarChart3 size={20} color="#1d4ed8" />
            结果看板
            <span className="mono" style={{ fontSize: 14, fontWeight: 600 }}>
              {runId}
            </span>
          </h1>
          <div className="view-sub">
            {cipherName ? `${cipherName} · ` : ""}
            严格只读已持久化的 JSON 产物与离线报告；不重跑加密、模型前向或重算指标。
          </div>
        </div>
        {detail && statusMeta ? (
          <div className="view-header-actions">
            <span className={statusToneClass(detail.status)}>
              {statusMeta.label} · {detail.status}
            </span>
          </div>
        ) : null}
      </div>

      {error ? (
        <div className="error-box">
          <AlertTriangle size={15} className="icon" />
          <span>加载结果详情失败：{error}</span>
          <button
            type="button"
            className="btn btn-sm"
            style={{ marginLeft: "auto" }}
            onClick={() => setReloadNonce((nonce) => nonce + 1)}
          >
            <RefreshCw size={13} /> 重试
          </button>
        </div>
      ) : null}

      {loading && !detail ? (
        <div className="card">
          <div className="loading-inline">
            <Loader2 size={16} className="spin" /> 正在加载只读结果详情…
          </div>
        </div>
      ) : null}

      {detail ? (
        <>
          {/* Toolbar */}
          <section className="card" style={{ padding: "14px 20px" }}>
            <div className="card-title-row" style={{ marginBottom: 10 }}>
              <div>
                <div className="card-title" style={{ fontSize: 14 }}>
                  <Layers size={15} className="icon" />
                  Attempt 选择与报告产物
                </div>
                <div className="card-sub">
                  切换 <code>attempts/</code> 历史以查看对应只读产物；每次 attempt
                  均保留独立记录。
                </div>
              </div>
              <span
                className={`pill ${
                  detail.manifest_valid ? "pill-success" : "pill-interrupted"
                }`}
                title="manifest.json 记录的每个产物 SHA-256 与大小核验结果"
              >
                {detail.manifest_valid ? (
                  <ShieldCheck size={12} />
                ) : (
                  <ShieldAlert size={12} />
                )}
                Manifest SHA-256{" "}
                {detail.manifest_valid ? "校验通过" : "未通过 / 缺失"}
              </span>
            </div>

            <div className="toolbar">
              <span className="field-label">Attempt：</span>
              {detail.attempts.length > 0 ? (
                <div className="attempt-switch">
                  {detail.attempts.map((attempt) => (
                    <button
                      key={attempt}
                      type="button"
                      className={`attempt-btn ${
                        activeAttempt === attempt ? "active" : ""
                      }`}
                      onClick={() => setSelectedAttempt(attempt)}
                      title={`查看 attempts/${attempt}`}
                    >
                      {attempt}
                    </button>
                  ))}
                </div>
              ) : (
                <span className="tag">无 attempts 目录（run 根目录产物）</span>
              )}

              {htmlPath ? (
                <>
                  <a
                    className="btn btn-sm"
                    href={artifactUrl(runId, htmlPath)}
                    target="_blank"
                    rel="noreferrer"
                    title={`打开 ${htmlPath}`}
                  >
                    <ExternalLink size={13} /> 打开 report.html
                  </a>
                  <a
                    className="btn btn-sm"
                    href={artifactUrl(runId, htmlPath)}
                    download="report.html"
                    title={`下载 ${htmlPath}`}
                  >
                    <Download size={13} /> 下载 HTML
                  </a>
                  <span className="tag" title={`相对路径来源：${htmlPath}`}>
                    来源 {htmlPath}
                  </span>
                  {htmlFromRootFallback ? (
                    <span className="tag warn">run 根目录 report/ 回退</span>
                  ) : null}
                </>
              ) : (
                <span className="tag">
                  {activeAttempt
                    ? `attempts/${activeAttempt} 暂无 report.html`
                    : "未生成 report.html"}
                </span>
              )}

              {mdPath ? (
                <>
                  <a
                    className="btn btn-sm"
                    href={artifactUrl(runId, mdPath)}
                    target="_blank"
                    rel="noreferrer"
                    title={`打开 ${mdPath}`}
                  >
                    <ExternalLink size={13} /> 打开 report.md
                  </a>
                  <a
                    className="btn btn-sm"
                    href={artifactUrl(runId, mdPath)}
                    download="report.md"
                    title={`下载 ${mdPath}`}
                  >
                    <Download size={13} /> 下载 MD
                  </a>
                  <span className="tag" title={`相对路径来源：${mdPath}`}>
                    来源 {mdPath}
                  </span>
                  {mdFromRootFallback ? (
                    <span className="tag warn">run 根目录 report/ 回退</span>
                  ) : null}
                </>
              ) : (
                <span className="tag">
                  {activeAttempt
                    ? `attempts/${activeAttempt} 暂无 report.md`
                    : "未生成 report.md"}
                </span>
              )}

              {charts.length > 0 ? (
                <a className="btn btn-sm" href="#artifact-gallery">
                  <FileText size={13} /> PNG / SVG 图表（{charts.length}）
                </a>
              ) : null}

              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  void handleRerender();
                }}
                disabled={rerendering}
                title="调用 POST /api/v1/runs/{run_id}/report 重渲染只读报告"
              >
                {rerendering ? (
                  <Loader2 size={13} className="spin" />
                ) : (
                  <RefreshCw size={13} />
                )}
                {rerendering ? "重渲染中…" : "重渲染离线报告"}
              </button>
            </div>

            {rerenderMessage ? (
              <div className="notice-box success mt-12">
                <CheckCircle2 size={15} className="icon" />
                <span>{rerenderMessage}</span>
              </div>
            ) : null}
            {rerenderError ? (
              <div className="error-box mt-12">
                <AlertTriangle size={15} className="icon" />
                <span>重渲染失败：{rerenderError}</span>
              </div>
            ) : null}

            {!verified && !innovation1 && !innovation2 ? (
              <div className="notice-box info mt-12">
                <Info size={15} className="icon" />
                <span>
                  该运行尚未产出 <code>verified_cipher.json</code> /{" "}
                  <code>innovation1_result.json</code> /{" "}
                  <code>innovation2_result.json</code>{" "}
                  结果；下方各区块将显示空态说明，可切换至「实时监控」查看事件时间线。
                </span>
              </div>
            ) : null}
          </section>

          {/* Block 1 */}
          <section className="card">
            <div className="card-title-row">
              <div>
                <div className="card-title">
                  <ShieldCheck size={16} className="icon" />
                  1 · 密码规格与四重沙箱 / KAT 核验
                </div>
                <div className="card-sub">
                  <code>verified_cipher.json</code> · CipherSpecIR 与
                  AST / 可逆性 / KAT / 雪崩门禁
                </div>
              </div>
              {verified ? (
                <div className="card-tags">
                  <span className="tag ok">
                    kat_status={scalarText(verified.verification?.kat_status)}
                  </span>
                  <span
                    className="tag"
                    title={verified.code_sha256 ?? verified.verification?.code_sha256}
                  >
                    code_sha256={shortHash(
                      verified.code_sha256 ?? verified.verification?.code_sha256,
                      12,
                    )}
                  </span>
                </div>
              ) : null}
            </div>
            {verified ? (
              <VerifiedCipherSection artifact={verified} />
            ) : (
              <MissingBlock
                icon={FileWarning}
                title="尚未产出密码规格与核验产物"
                desc="该运行可能仍在抽取阶段、抽取/核验失败，或尚未写入 verified_cipher.json。可前往「实时监控」查看沙箱核验事件与 KAT 修复记录。"
              />
            )}
          </section>

          {/* Block 2 */}
          <section className="card">
            <div className="card-title-row">
              <div>
                <div className="card-title">
                  <Layers size={16} className="icon" />
                  2 · 创新 1：末轮拓扑与双骨干准确率
                </div>
                <div className="card-sub">
                  <code>topology_diagnosis.json</code> ·{" "}
                  <code>innovation1_result.json</code>
                </div>
              </div>
            </div>

            {!topology ? (
              <MissingBlock
                icon={FileWarning}
                title="尚未完成末轮拓扑诊断"
                desc="缺少 topology_diagnosis.json；末轮耦合位对数、字网格、逆移位向量与候选表示对比表不可用。"
              />
            ) : (
              <div className="form-stack">
                <div className="stats-grid">
                  <div className="stat-card">
                    <div className="stat-label">耦合位对数 coupling_pairs</div>
                    <div className="stat-value">
                      {fmtInt(
                        Array.isArray(topology.coupling_pairs)
                          ? topology.coupling_pairs.length
                          : 0,
                      )}
                    </div>
                    <div className="stat-sub">block_bits={topology.block_bits}</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">检测字网格 word_grid</div>
                    <div className="stat-value">
                      {Array.isArray(topology.detected_word_grid)
                        ? `${topology.detected_word_grid[0]} × ${topology.detected_word_grid[1]}`
                        : "未检测到"}
                    </div>
                    <div className="stat-sub">detected_word_grid</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">逆移位向量 rotations</div>
                    <div
                      className="stat-value small"
                      title={
                        Array.isArray(topology.detected_word_rotations)
                          ? topology.detected_word_rotations.join(", ")
                          : undefined
                      }
                    >
                      {Array.isArray(topology.detected_word_rotations)
                        ? fmtVector(topology.detected_word_rotations, 12)
                        : "无"}
                    </div>
                    <div className="stat-sub">
                      detected_permutation=
                      {Array.isArray(topology.detected_permutation)
                        ? `${topology.detected_permutation.length} 项`
                        : "无"}
                    </div>
                  </div>
                  <div className="stat-card accent">
                    <div className="stat-label">选中表示 selected</div>
                    <div className="stat-value small">
                      {topology.selected_representation}
                    </div>
                    <div className="stat-sub">
                      {topology.final_round_update_density !== undefined &&
                      topology.final_round_update_density !== null
                        ? `更新密度 ${(topology.final_round_update_density * 100).toFixed(0)}% · `
                        : ""}
                      止步：{topology.stop_boundary ?? "none"}
                    </div>
                  </div>
                </div>
                {topology.stop_boundary_reason ? (
                  <div className="notice-box" style={{ marginBottom: 12 }}>
                    <Info size={14} className="icon" />
                    <span>
                      <strong>边界判定：</strong>
                      {topology.stop_boundary_reason}
                      {topology.stage1_representation
                        ? `（一级：${topology.stage1_representation}${
                            topology.stage2_representation
                              ? ` · 二级：${topology.stage2_representation}`
                              : ""
                          }）`
                        : ""}
                    </span>
                  </div>
                ) : null}

                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>表示 name</th>
                        <th>kind</th>
                        <th className="num">channels / length</th>
                        <th>word_grid</th>
                        <th>inverse_word_rotations</th>
                        <th className="num">pair_count</th>
                        <th className="num">Cov_k1</th>
                        <th className="num">Cov_k3</th>
                        <th className="num">Cov_k7</th>
                        <th className="num">mean_distance d̄</th>
                        <th>选中</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(Array.isArray(topology.candidates)
                        ? topology.candidates
                        : []
                      ).map((candidate) => {
                        const isSelected =
                          candidate.name === topology.selected_representation;
                        const cov = candidate.cov_score;
                        return (
                          <tr
                            key={candidate.name}
                            className={isSelected ? "row-selected" : ""}
                          >
                            <td className="cell-strong mono">{candidate.name}</td>
                            <td className="mono">{candidate.kind}</td>
                            <td className="num">
                              {candidate.channels} / {candidate.length}
                            </td>
                            <td className="mono">
                              {Array.isArray(candidate.word_grid)
                                ? `${candidate.word_grid[0]}×${candidate.word_grid[1]}`
                                : "—"}
                            </td>
                            <td
                              className="mono"
                              style={{ maxWidth: 220, whiteSpace: "normal" }}
                              title={
                                Array.isArray(candidate.inverse_word_rotations)
                                  ? candidate.inverse_word_rotations.join(", ")
                                  : undefined
                              }
                            >
                              {Array.isArray(candidate.inverse_word_rotations)
                                ? fmtVector(candidate.inverse_word_rotations, 8)
                                : "—"}
                            </td>
                            <td className="num">
                              {cov ? fmtInt(cov.pair_count) : "—"}
                            </td>
                            <td className="num">
                              {cov ? fmtNum(cov.cov_k1, 4) : "—"}
                            </td>
                            <td className="num cell-strong">
                              {cov ? fmtNum(cov.cov_k3, 4) : "—"}
                            </td>
                            <td className="num">
                              {cov ? fmtNum(cov.cov_k7, 4) : "—"}
                            </td>
                            <td className="num">
                              {cov ? fmtNum(cov.mean_distance, 4) : "—"}
                            </td>
                            <td>
                              {isSelected ? (
                                <span className="tag ok">已选中</span>
                              ) : (
                                <span className="tag">候选</span>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                {selectedTopologyCandidate ? (
                  <div className="field-hint">
                    选中表示 <code>{selectedTopologyCandidate.name}</code>：
                    {selectedTopologyCandidate.rationale || "无说明"}
                    {selectedTopologyCandidate.derived_channel_expr ? (
                      <>
                        {" · "}derived_channel_expr=
                        <code>{selectedTopologyCandidate.derived_channel_expr}</code>
                      </>
                    ) : null}
                    {" · "}derived_key_invariant=
                    {boolLabel(selectedTopologyCandidate.derived_key_invariant)}
                  </div>
                ) : null}
              </div>
            )}

            <div className="divider" />

            {!innovation1 ||
            !Array.isArray(innovation1.arms) ||
            innovation1.arms.length === 0 ? (
              <MissingBlock
                icon={FileWarning}
                title="尚未产出创新 1 训练结果"
                desc="缺少 innovation1_result.json 或 arms 为空；DEV 学习曲线、TEST 准确率 Wilson CI 柱状图与 McNemar 配对检验不可用。"
              />
            ) : (
              <div className="form-stack">
                <div className="stats-grid">
                  <div className="stat-card">
                    <div className="stat-label">算法 / 评估轮次</div>
                    <div className="stat-value small">
                      {innovation1.cipher_name} · {innovation1.rounds} 轮
                    </div>
                    <div className="stat-sub">status={innovation1.status}</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">输入差分 input_diff_hex</div>
                    <div className="stat-value small">
                      {innovation1.input_diff_hex}
                    </div>
                    <div className="stat-sub">arms={innovation1.arms.length}</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">选中表示</div>
                    <div className="stat-value small">
                      {innovation1.selected_representation}
                    </div>
                    <div className="stat-sub">
                      baseline_vs_best_delta_acc=
                      {fmtDelta(innovation1.baseline_vs_best_delta_acc, 6)}
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">
                      McNemar 配对检验 χ² / p
                    </div>
                    <div className="stat-value small">
                      χ²={fmtNum(innovation1.mcnemar_chi2, 4)}
                    </div>
                    <div className="stat-sub">
                      p={fmtNum(innovation1.mcnemar_p_value, 6)} ·{" "}
                      {innovation1.mcnemar_p_value < 0.05
                        ? "α=0.05 显著"
                        : "α=0.05 不显著"}
                    </div>
                  </div>
                </div>

                <div className="chart-grid">
                  <LearningCurveChart
                    title="各臂 DEV 学习曲线"
                    subtitle="随 epoch 的 DEV 准确率 / DEV BCE（可切换）"
                    arms={innovation1.arms}
                  />
                  <TestAccuracyBarChart
                    arms={innovation1.arms}
                    title="最终 TEST 准确率与 Wilson 95% CI"
                    subtitle="柱高为 TEST 准确率；误差棒为 Wilson 95% 置信区间，悬停查看 BCE"
                  />
                </div>

                <ArmsTable arms={innovation1.arms} />
              </div>
            )}
          </section>

          {/* Block 3 */}
          <section className="card">
            <div className="card-title-row">
              <div>
                <div className="card-title">
                  <Database size={16} className="icon" />
                  3 · 创新 2：近随机边界与逆剥离融合
                </div>
                <div className="card-sub">
                  <code>innovation2_result.json</code> · 逐轮前沿扫描、零密钥公开逆混合、剥离探测与融合对照
                </div>
              </div>
              {innovation2 ? (
                <div className="card-tags">
                  <span className="tag">
                    frontier_points={innovation2.frontier_scan?.length ?? 0}
                  </span>
                  <span
                    className={`tag ${
                      (innovation2.arms?.length ?? 0) > 0 ? "ok" : "warn"
                    }`}
                  >
                    fusion_arms={innovation2.arms?.length ?? 0}
                  </span>
                </div>
              ) : null}
            </div>

            {!innovation2 ? (
              <MissingBlock
                icon={FileWarning}
                title="尚未产出创新 2 结果"
                desc="缺少 innovation2_result.json；逐轮近随机前沿扫描、公开逆混合、逆剥离探测与融合对照均不可用。"
              />
            ) : (
              <div className="form-stack">
                <div className="stats-grid">
                  <div className="stat-card accent">
                    <div className="stat-label">近随机边界轮次 r_rand</div>
                    <div className="stat-value">
                      {innovation2.near_random_round}
                    </div>
                    <div className="stat-sub">near_random_round</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">零密钥公开逆混合准确率</div>
                    <div className="stat-value">
                      {innovation2.public_unmix_test_acc === null ||
                      innovation2.public_unmix_test_acc === undefined
                        ? "—"
                        : fmtPct(innovation2.public_unmix_test_acc, 2)}
                    </div>
                    <div className="stat-sub">public_unmix_test_acc</div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">选中剥离轮数</div>
                    <div className="stat-value">
                      {innovation2.selected_peel_rounds}
                    </div>
                    <div className="stat-sub">
                      selected_peel_rounds
                    </div>
                  </div>
                  <div className="stat-card">
                    <div className="stat-label">选中剥离器类型</div>
                    <div className="stat-value small">
                      {innovation2.selected_peeler_kind ?? "无（未通过门禁）"}
                    </div>
                    <div className="stat-sub">
                      status={innovation2.status} · diff=
                      {innovation2.input_diff_hex}
                    </div>
                  </div>
                </div>

                <FrontierChart
                  frontier={innovation2.frontier_scan ?? []}
                  nearRandomRound={
                    isFiniteNumber(innovation2.near_random_round)
                      ? innovation2.near_random_round
                      : 0
                  }
                  title="逐轮近随机前沿扫描"
                  subtitle="横轴为轮次，纵轴为 TEST 准确率；虚线为 50% 随机基线与 r_rand 竖线，悬停查看 Wilson 95% CI 与 BCE"
                />

                <div>
                  <div className="field-label" style={{ marginBottom: 6 }}>
                    逆剥离探测表（peel_probes）
                  </div>
                  {Array.isArray(innovation2.peel_probes) &&
                  innovation2.peel_probes.length > 0 ? (
                    <PeelProbesTable probes={innovation2.peel_probes} />
                  ) : (
                    <MissingBlock
                      icon={Info}
                      title="无逆剥离探测记录"
                      desc="peel_probes 为空，可能尚未执行剥离探测阶段。"
                    />
                  )}
                </div>

                <div>
                  <div className="field-label" style={{ marginBottom: 6 }}>
                    端到端融合对照臂（arms）
                  </div>
                  {!Array.isArray(innovation2.arms) ||
                  innovation2.arms.length === 0 ? (
                    <div className="notice-box warn">
                      <Info size={16} className="icon" />
                      <div>
                        <div className="text-strong">
                          未通过剥离可行性门禁，已按预算规则跳过融合阶段
                        </div>
                        <div className="mt-8" style={{ fontSize: 12, lineHeight: 1.55 }}>
                          {Array.isArray(innovation2.peel_probes) &&
                          innovation2.peel_probes.length > 0
                            ? "所有逆剥离探测的 feasible 均为 false"
                            : "无可用逆剥离探测记录"}
                          （selected_peel_rounds=
                          {innovation2.selected_peel_rounds}，
                          selected_peeler_kind=
                          {innovation2.selected_peeler_kind ?? "null"}）。
                          上方逐轮前沿扫描与零密钥公开逆混合结果仍完整保留；此处不绘制空融合曲线，避免无效图表或 NaN。
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="form-stack">
                      <FusionArmsTable arms={innovation2.arms} />
                      <div className="chart-grid">
                        <LearningCurveChart
                          title="融合训练动态"
                          subtitle="各融合对照臂随 epoch 的 DEV 准确率 / DEV BCE"
                          arms={innovation2.arms}
                        />
                        <PeelDriftChart
                          arms={innovation2.arms}
                          title="剥离整块精度漂移曲线"
                          subtitle="peel_exact_acc 随 epoch 变化（仅绘制非空点）"
                        />
                      </div>
                    </div>
                  )}
                </div>
              </div>
            )}
          </section>

          {/* Artifacts */}
          <section className="card" id="artifact-gallery">
            <div className="card-title-row">
              <div>
                <div className="card-title">
                  <FileText size={16} className="icon" />
                  图表与离线报告产物
                </div>
                <div className="card-sub">
                  全部产物经 <code>/api/v1/runs/{runId}/artifacts/…</code>{" "}
                  安全只读下载；PNG / SVG 可直接预览与保存。
                </div>
              </div>
              <div className="card-tags">
                <span className="tag">共 {reportFiles.length} 个产物</span>
                {activeAttempt ? (
                  <span className="tag">attempts/{activeAttempt}</span>
                ) : null}
                {chartsFromRootFallback ? (
                  <span className="tag warn">run 根目录 report/ 回退</span>
                ) : null}
              </div>
            </div>

            {charts.length === 0 ? (
              <MissingBlock
                icon={FileWarning}
                title={
                  activeAttempt
                    ? `attempts/${activeAttempt} 暂无 PNG / SVG 图表`
                    : "该运行尚未生成 PNG / SVG 图表"
                }
                desc={
                  activeAttempt
                    ? `已严格隔离 attempts/${activeAttempt}，不会回退到其他 attempt 的报告或图表；run 根目录 report/ 中亦无可用图表。可点击上方「重渲染离线报告」按只读产物重新生成。`
                    : "可点击上方「重渲染离线报告」按只读产物重新生成图表与 HTML/Markdown 报告。"
                }
              />
            ) : (
              <div className="artifact-grid">
                {charts.map((path) => {
                  const url = artifactUrl(runId, path);
                  const name = fileName(path);
                  return (
                    <div className="artifact-card" key={path}>
                      <div className="artifact-preview">
                        <img src={url} alt={name} loading="lazy" />
                      </div>
                      <div className="artifact-meta">
                        <div
                          className="artifact-name"
                          title={path}
                        >
                          {path}
                        </div>
                        <div className="link-row">
                          <a
                            className="btn btn-sm"
                            href={url}
                            target="_blank"
                            rel="noreferrer"
                          >
                            <ExternalLink size={12} /> 打开
                          </a>
                          <a
                            className="btn btn-sm"
                            href={url}
                            download={name}
                          >
                            <Download size={12} /> 下载
                          </a>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {reportFiles.length > 0 ? (
              <div className="mt-16">
                <div className="field-label" style={{ marginBottom: 6 }}>
                  全部可下载文件（JSON / JSONL / Python / 图表 / 报告）
                </div>
                <div
                  className="file-link-list"
                  style={{ maxHeight: 280, overflowY: "auto", paddingRight: 4 }}
                >
                  {reportFiles.map((path) => {
                    const url = artifactUrl(runId, path);
                    return (
                      <div className="file-link" key={path}>
                        <span className="path" title={path}>
                          {path}
                        </span>
                        <span className="flex-row" style={{ flex: "none", gap: 4 }}>
                          <a
                            href={url}
                            target="_blank"
                            rel="noreferrer"
                            title={`打开 ${path}`}
                            style={{ display: "inline-flex" }}
                          >
                            <ExternalLink size={13} />
                          </a>
                          <a
                            href={url}
                            download={fileName(path)}
                            title={`下载 ${path}`}
                            style={{ display: "inline-flex" }}
                          >
                            <Download size={13} />
                          </a>
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="field-hint mt-12">
                尚无 report_files 清单；可尝试重渲染报告或检查运行是否成功完成。
              </div>
            )}
          </section>
        </>
      ) : null}
    </div>
  );
}
