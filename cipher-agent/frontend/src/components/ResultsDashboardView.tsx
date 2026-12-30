import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronRight,
  Download,
  ExternalLink,
  FileText,
  Info,
  Layers,
  Loader2,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type {
  AnalysisScope,
  ArmResult,
  Innovation2ArmResult,
  PeelProbeResult,
  RepresentationSpec,
  RunDetail,
} from "../types/api";
import {
  ApiError,
  artifactUrl,
  fetchRun,
  postReport,
} from "../api/client";
import {
  fmtCi,
  fmtDelta,
  fmtInt,
  fmtNum,
  fmtPct,
  fmtVector,
  isFiniteNumber,
  scalarText,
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

function scopeLabel(scope: AnalysisScope): string {
  if (scope === "innovation1") return "仅创新 1";
  if (scope === "innovation2") return "仅创新 2";
  return "创新 1 + 创新 2";
}

function stopBoundaryLabel(code: string | undefined): string {
  switch (code) {
    case "stage2_gpd_applied":
      return "一级几何对齐 + 二级无密钥 GPD";
    case "low_update_density":
      return "低更新密度止步（保留 R0+）";
    case "full_whitening_or_keyed_carry":
      return "全状态加钥/模加进位止步于一级";
    case "no_public_final_round_coupling":
      return "末轮无公开耦合（保留 R0+）";
    default:
      return code ? code : "自动结构筛选";
  }
}

function peelerLabel(kind: string | null | undefined): string {
  switch (kind) {
    case "arx_carry_lstm":
      return "ARXCarryLSTM（ARX 进位对齐）";
    case "spn_group_lstm":
      return "SPNGroupLSTM（S 盒分组对齐）";
    case "generic_bit_bilstm":
      return "GenericBitBiLSTM（通用双向位级）";
    case "feistel_branch_peeler":
      return "FeistelBranchPeeler（Feistel 左右分支分离）";
    default:
      return kind ?? "—";
  }
}

function pickBestArm(arms: ArmResult[]): ArmResult | null {
  if (arms.length === 0) return null;
  return arms.reduce((best, cur) =>
    (cur.test_acc ?? 0) > (best.test_acc ?? 0) ? cur : best,
  );
}

function pickBestInn2Arm(
  arms: Innovation2ArmResult[],
): Innovation2ArmResult | null {
  if (arms.length === 0) return null;
  return arms.reduce((best, cur) =>
    (cur.test_acc ?? 0) > (best.test_acc ?? 0) ? cur : best,
  );
}

export default function ResultsDashboardView({
  runId,
  onRunsRefresh,
}: ResultsDashboardViewProps) {
  const [selectedAttempt, setSelectedAttempt] = useState<string>("");
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [rerenderPending, setRerenderPending] = useState(false);
  const [rerenderMessage, setRerenderMessage] = useState<string | null>(null);
  const [rerenderError, setRerenderError] = useState<string | null>(null);

  useEffect(() => {
    setSelectedAttempt("");
    setRerenderMessage(null);
    setRerenderError(null);
  }, [runId]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchRun(runId, selectedAttempt || undefined)
      .then((data) => {
        if (!cancelled) setDetail(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(errorMessage(err));
          setDetail(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, selectedAttempt]);

  const handleRerender = async () => {
    setRerenderPending(true);
    setRerenderMessage(null);
    setRerenderError(null);
    try {
      await postReport(runId);
      const updated = await fetchRun(runId, selectedAttempt || undefined);
      setDetail(updated);
      setRerenderMessage("已重新生成离线报告与静态图表。");
      onRunsRefresh?.();
    } catch (err) {
      setRerenderError(errorMessage(err));
    } finally {
      setRerenderPending(false);
    }
  };

  const reportFileMap = useMemo(() => {
    const files = detail?.report_files ?? [];
    const find = (suffix: string) =>
      files.find((item) => item.endsWith(suffix)) ?? null;
    return {
      html: find("report.html"),
      md: find("report.md"),
      inn1Png: find("innovation1_accuracy.png"),
      inn2FrontierPng: find("innovation2_frontier.png"),
      inn2DynamicsPng: find("innovation2_dynamics.png"),
    };
  }, [detail]);

  if (loading && detail === null) {
    return (
      <div className="loading-inline">
        <Loader2 size={16} className="spin" /> 正在加载运行 {runId} 的结果…
      </div>
    );
  }

  if (error && detail === null) {
    return (
      <div className="error-box">
        <AlertTriangle size={16} className="icon" />
        <span>加载结果失败：{error}</span>
      </div>
    );
  }

  if (!detail) return null;

  const statusMeta = runStatusMeta(detail.status);
  const attempts = Array.isArray(detail.attempts) ? detail.attempts : [];
  const rawScope = detail.budget?.analysis_scope;
  const analysisScope: AnalysisScope =
    rawScope === "innovation1" || rawScope === "innovation2"
      ? rawScope
      : "both";

  const verified = detail.verified_cipher;
  const spec = verified?.spec;
  const verification = verified?.verification;
  const diagnosis = detail.topology_diagnosis;
  const inn1 = detail.innovation1_result;
  const inn2 = detail.innovation2_result;

  const candidates: RepresentationSpec[] = Array.isArray(diagnosis?.candidates)
    ? diagnosis.candidates
    : [];
  const selectedRepObj =
    candidates.find((c) => c.name === diagnosis?.selected_representation) ??
    null;
  const baselineRepObj =
    candidates.find((c) => c.name === "R0+" || c.kind === "R0+") ?? null;

  const inn1Arms: ArmResult[] = Array.isArray(inn1?.arms) ? inn1.arms : [];
  const bestInn1Arm = pickBestArm(inn1Arms);

  const inn2Frontier = Array.isArray(inn2?.frontier_scan)
    ? inn2.frontier_scan
    : [];
  const inn2Probes: PeelProbeResult[] = Array.isArray(inn2?.peel_probes)
    ? inn2.peel_probes
    : [];
  const inn2Arms: Innovation2ArmResult[] = Array.isArray(inn2?.arms)
    ? inn2.arms
    : [];
  const bestInn2Arm = pickBestInn2Arm(inn2Arms);
  const hasPeelDrift = inn2Arms.some((arm) =>
    (arm.learning_curve ?? []).some((pt) => isFiniteNumber(pt.peel_exact_acc)),
  );

  const showInn1 = analysisScope !== "innovation2" || inn1 !== null;
  const showInn2 = analysisScope !== "innovation1" || inn2 !== null;

  const katStatus = verification?.kat_status ?? "—";
  const katOk = katStatus === "PASS";

  return (
    <div className="form-stack">
      {/* Compact Header */}
      <div className="page-header compact-header">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <h1 className="page-title mono" style={{ margin: 0 }}>
              {spec?.name ? `${spec.name}` : detail.run_id}
            </h1>
            <span className={statusToneClass(detail.status)}>
              {statusMeta.label}
            </span>
            <span className="tag">{scopeLabel(analysisScope)}</span>
            {spec?.name ? (
              <span className="field-hint mono">{detail.run_id}</span>
            ) : null}
          </div>
        </div>
        <div className="page-actions">
          {attempts.length > 1 ? (
            <select
              className="select mono"
              style={{ width: "auto" }}
              value={selectedAttempt || detail.selected_attempt || ""}
              onChange={(event) => setSelectedAttempt(event.target.value)}
            >
              {attempts.map((att) => (
                <option key={att} value={att}>
                  attempt {att}
                </option>
              ))}
            </select>
          ) : null}
          {reportFileMap.html ? (
            <a
              className="btn btn-sm"
              href={artifactUrl(detail.run_id, reportFileMap.html)}
              target="_blank"
              rel="noreferrer"
            >
              <ExternalLink size={13} />
              完整报告
            </a>
          ) : null}
          <button
            type="button"
            className="btn btn-sm"
            disabled={rerenderPending}
            onClick={handleRerender}
          >
            {rerenderPending ? (
              <Loader2 size={13} className="spin" />
            ) : (
              <RefreshCw size={13} />
            )}
            重绘图表
          </button>
        </div>
      </div>

      {rerenderMessage ? (
        <div className="success-box">
          <CheckCircle2 size={14} className="icon" />
          <span>{rerenderMessage}</span>
        </div>
      ) : null}
      {rerenderError ? (
        <div className="error-box">
          <AlertTriangle size={14} className="icon" />
          <span>{rerenderError}</span>
        </div>
      ) : null}

      {/* Block 1: Input Cipher & Selected Structure Overview */}
      <section className="card">
        <div className="card-title-row" style={{ marginBottom: 12 }}>
          <div className="card-title">
            <Layers size={16} className="icon" />
            算法识别与自动结构选择
          </div>
          {verification ? (
            <span className={`tag ${katOk ? "ok" : "warn"}`}>
              {katOk ? <CheckCircle2 size={12} /> : <Info size={12} />}
              KAT: {katStatus}
            </span>
          ) : null}
        </div>

        {!spec && !diagnosis ? (
          <div className="empty-state">
            <div className="empty-icon">
              <Info size={16} />
            </div>
            <div>
              <div className="empty-title">尚未生成算法规格与结构诊断</div>
              <div className="empty-desc">
                该运行可能仍在进行中或未通过抽取阶段。
              </div>
            </div>
          </div>
        ) : (
          <div className="structure-grid">
            {/* Column 1: Input Cipher */}
            <div className="structure-box">
              <div className="structure-box-label">输入密码算法</div>
              <div className="structure-box-main mono">
                {spec?.name ?? "—"}
              </div>
              <div className="structure-chips">
                {spec ? (
                  <>
                    <span className="tag">{spec.family}</span>
                    <span className="tag mono">
                      {spec.block_bits}b 分组 / {spec.key_bits}b 密钥
                    </span>
                    <span className="tag mono">{spec.total_rounds} 轮</span>
                    {spec.word_layout ? (
                      <span className="tag mono">
                        {spec.word_layout.num_words} × {spec.word_layout.word_bits}b
                      </span>
                    ) : null}
                  </>
                ) : null}
              </div>
              {spec?.final_round?.operations?.length ? (
                <div className="structure-sub">
                  末轮操作：
                  <span className="mono">
                    {spec.final_round.operations.join(" → ")}
                  </span>
                </div>
              ) : null}
            </div>

            {/* Column 2: Selected Structure for Innovation 1 */}
            <div className="structure-box highlight">
              <div className="structure-box-label">自动选定表示结构（创新 1）</div>
              <div className="structure-box-main mono">
                {diagnosis?.selected_representation ?? "—"}
              </div>
              <div className="structure-chips">
                {selectedRepObj ? (
                  <span className="tag ok mono">
                    形状 [{selectedRepObj.channels}, {selectedRepObj.length}]
                  </span>
                ) : null}
                {diagnosis?.detected_word_grid ? (
                  <span className="tag mono">
                    网格 {diagnosis.detected_word_grid.join("×")}
                  </span>
                ) : null}
                {isFiniteNumber(diagnosis?.final_round_update_density) ? (
                  <span className="tag mono">
                    更新密度 {fmtPct(diagnosis.final_round_update_density, 0)}
                  </span>
                ) : null}
              </div>
              <div className="structure-sub">
                判定：{stopBoundaryLabel(diagnosis?.stop_boundary)}
                {selectedRepObj?.cov_score ? (
                  <>
                    {" · "}
                    <span className="mono">
                      Cov_k3={fmtPct(selectedRepObj.cov_score.cov_k3, 1)}
                      {baselineRepObj?.cov_score
                        ? ` (基线 ${fmtPct(baselineRepObj.cov_score.cov_k3, 1)})`
                        : ""}
                    </span>
                  </>
                ) : null}
              </div>
            </div>

            {/* Column 3: Selected Peeler / Stage-2 info */}
            {showInn2 ? (
              <div className="structure-box">
                <div className="structure-box-label">逆剥离结构（创新 2）</div>
                <div className="structure-box-main mono" style={{ fontSize: 15 }}>
                  {inn2?.selected_peeler_kind
                    ? peelerLabel(inn2.selected_peeler_kind)
                    : inn2Probes[0]?.peeler_kind
                      ? peelerLabel(inn2Probes[0].peeler_kind)
                      : "等待/未探测"}
                </div>
                <div className="structure-chips">
                  {inn2 ? (
                    <>
                      <span className="tag mono">
                        近随机轮 r_rand={inn2.near_random_round}
                      </span>
                      <span className="tag mono">
                        逆剥离 k={inn2.selected_peel_rounds}
                      </span>
                    </>
                  ) : null}
                </div>
                <div className="structure-sub">
                  {inn2
                    ? inn2.selected_peel_rounds > 0
                      ? `已对 r=${inn2.near_random_round} 执行 ${inn2.selected_peel_rounds} 轮结构对齐逆剥离`
                      : "未通过剥离可行性门禁，未进入融合微调"
                    : "待创新 2 完成后展示剥离器选择结果"}
                </div>
              </div>
            ) : null}
          </div>
        )}

        {/* Collapsible detailed structure & candidate scoring table */}
        {(spec || candidates.length > 0) ? (
          <details className="clean-details">
            <summary>
              <ChevronRight size={14} className="details-chevron" />
              展开算法核验明细与全部候选表示评分（{candidates.length} 个候选）
            </summary>
            <div className="details-body form-stack">
              {diagnosis?.stop_boundary_reason ? (
                <div className="field-hint">
                  止步/选择说明：{diagnosis.stop_boundary_reason}
                </div>
              ) : null}
              {verification ? (
                <div className="structure-chips">
                  <span className={`tag ${verification.ast_safe ? "ok" : "warn"}`}>
                    AST 安全：{verification.ast_safe ? "通过" : "失败"}
                  </span>
                  <span className={`tag ${verification.roundtrip_ok ? "ok" : "warn"}`}>
                    可逆性：{verification.roundtrip_ok ? "通过" : "失败"}
                  </span>
                  <span className={`tag ${verification.avalanche_ok ? "ok" : "warn"}`}>
                    雪崩校验：{verification.avalanche_ok ? "通过" : "失败"}
                  </span>
                  <span className="tag">
                    KAT 向量：{spec?.kat_vectors?.length ?? 0} 组
                  </span>
                </div>
              ) : null}
              {candidates.length > 0 ? (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>表示</th>
                        <th>类型</th>
                        <th>形状</th>
                        <th className="num">Cov_k1</th>
                        <th className="num">Cov_k3</th>
                        <th className="num">平均位距 d̄</th>
                        <th>说明</th>
                      </tr>
                    </thead>
                    <tbody>
                      {candidates.map((cand) => {
                        const isSel = cand.name === diagnosis?.selected_representation;
                        return (
                          <tr key={cand.name} className={isSel ? "highlight-row" : ""}>
                            <td className="mono">
                              {cand.name} {isSel ? <span className="tag ok">选中</span> : null}
                            </td>
                            <td className="mono">{cand.kind}</td>
                            <td className="mono">[{cand.channels}, {cand.length}]</td>
                            <td className="num mono">
                              {cand.cov_score ? fmtPct(cand.cov_score.cov_k1, 1) : "—"}
                            </td>
                            <td className="num mono">
                              {cand.cov_score ? fmtPct(cand.cov_score.cov_k3, 1) : "—"}
                            </td>
                            <td className="num mono">
                              {cand.cov_score ? fmtNum(cand.cov_score.mean_distance, 2) : "—"}
                            </td>
                            <td>{cand.rationale || "—"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          </details>
        ) : null}
      </section>

      {/* Block 2: Innovation 1 — Accuracy Curves & Bar Comparison */}
      {showInn1 ? (
        <section className="card">
          <div className="card-title-row" style={{ marginBottom: 12 }}>
            <div>
              <div className="card-title">
                <BarChart3 size={16} className="icon" />
                创新 1：表示准确率结果
              </div>
              {inn1 ? (
                <div className="card-sub mono">
                  轮次 r={inn1.rounds} · 输入差分 0x{inn1.input_diff_hex} · 选定表示{" "}
                  {inn1.selected_representation}
                </div>
              ) : null}
            </div>
            {reportFileMap.inn1Png ? (
              <a
                className="btn btn-sm"
                href={artifactUrl(detail.run_id, reportFileMap.inn1Png)}
                target="_blank"
                rel="noreferrer"
              >
                <Download size={13} />
                下载 PNG
              </a>
            ) : null}
          </div>

          {!inn1 || inn1Arms.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">
                <Info size={16} />
              </div>
              <div>
                <div className="empty-title">暂无创新 1 准确率结果</div>
                <div className="empty-desc">
                  等待创新 1 完成训练后将在此直接展示准确率曲线与柱状图。
                </div>
              </div>
            </div>
          ) : (
            <div className="form-stack">
              {/* 3 compact KPI pills */}
              <div className="kpi-strip">
                <div className="kpi-card">
                  <div className="kpi-label">最优 TEST 准确率</div>
                  <div className="kpi-value mono">
                    {bestInn1Arm ? fmtPct(bestInn1Arm.test_acc, 2) : "—"}
                  </div>
                  <div className="kpi-sub mono">
                    {bestInn1Arm
                      ? `${bestInn1Arm.arm_name} · CI ${fmtCi(bestInn1Arm.wilson_ci_low, bestInn1Arm.wilson_ci_high)}`
                      : ""}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">相对 R0+ 基线增益</div>
                  <div
                    className="kpi-value mono"
                    style={{
                      color:
                        inn1.baseline_vs_best_delta_acc > 0
                          ? "var(--green)"
                          : undefined,
                    }}
                  >
                    {fmtDelta(inn1.baseline_vs_best_delta_acc)}
                  </div>
                  <div className="kpi-sub mono">
                    McNemar p = {fmtNum(inn1.mcnemar_p_value, 4)}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">对比实验臂数量</div>
                  <div className="kpi-value mono">{inn1Arms.length}</div>
                  <div className="kpi-sub">
                    选中表示：{inn1.selected_representation}
                  </div>
                </div>
              </div>

              {/* Primary Charts */}
              <div className="grid-2">
                <LearningCurveChart
                  title="准确率变化曲线（DEV Acc / BCE）"
                  subtitle="各表示随训练轮次（Epoch）的准确率变化"
                  arms={inn1Arms}
                />
                <TestAccuracyBarChart
                  title="最终 TEST 准确率对比"
                  subtitle="误差棒为 95% Wilson 置信区间"
                  arms={inn1Arms}
                />
              </div>

              {/* Collapsible Arm Table */}
              <details className="clean-details">
                <summary>
                  <ChevronRight size={14} className="details-chevron" />
                  展开创新 1 各实验臂详细数据表
                </summary>
                <div className="details-body table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>实验臂</th>
                        <th>骨干</th>
                        <th>表示</th>
                        <th className="num">DEV 准确率</th>
                        <th className="num">TEST 准确率</th>
                        <th className="num">95% CI</th>
                        <th className="num">TEST BCE</th>
                        <th className="num">参数量</th>
                      </tr>
                    </thead>
                    <tbody>
                      {inn1Arms.map((arm) => (
                        <tr key={arm.arm_name}>
                          <td className="mono">{arm.arm_name}</td>
                          <td className="mono">{arm.backbone}</td>
                          <td className="mono">{arm.representation_name}</td>
                          <td className="num mono">{fmtPct(arm.dev_acc, 2)}</td>
                          <td className="num mono">
                            <strong>{fmtPct(arm.test_acc, 2)}</strong>
                          </td>
                          <td className="num mono">
                            {fmtCi(arm.wilson_ci_low, arm.wilson_ci_high)}
                          </td>
                          <td className="num mono">{fmtNum(arm.test_bce, 4)}</td>
                          <td className="num mono">{fmtInt(arm.param_count)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </details>
            </div>
          )}
        </section>
      ) : null}

      {/* Block 3: Innovation 2 — Frontier & Peeling Accuracy */}
      {showInn2 ? (
        <section className="card">
          <div className="card-title-row" style={{ marginBottom: 12 }}>
            <div>
              <div className="card-title">
                <ShieldCheck size={16} className="icon" />
                创新 2：逐轮前沿准确率与逆剥离结果
              </div>
              {inn2 ? (
                <div className="card-sub mono">
                  输入差分 0x{inn2.input_diff_hex} · 近随机轮 r_rand=
                  {inn2.near_random_round} · 逆剥离轮数 k=
                  {inn2.selected_peel_rounds}
                </div>
              ) : null}
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              {reportFileMap.inn2FrontierPng ? (
                <a
                  className="btn btn-sm"
                  href={artifactUrl(detail.run_id, reportFileMap.inn2FrontierPng)}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Download size={13} />
                  前沿图 PNG
                </a>
              ) : null}
              {reportFileMap.inn2DynamicsPng ? (
                <a
                  className="btn btn-sm"
                  href={artifactUrl(detail.run_id, reportFileMap.inn2DynamicsPng)}
                  target="_blank"
                  rel="noreferrer"
                >
                  <Download size={13} />
                  融合图 PNG
                </a>
              ) : null}
            </div>
          </div>

          {!inn2 ? (
            <div className="empty-state">
              <div className="empty-icon">
                <Info size={16} />
              </div>
              <div>
                <div className="empty-title">暂无创新 2 前沿与剥离结果</div>
                <div className="empty-desc">
                  等待创新 2 完成后将在此展示逐轮准确率前沿图与剥离融合曲线。
                </div>
              </div>
            </div>
          ) : (
            <div className="form-stack">
              {/* 3 compact KPI pills */}
              <div className="kpi-strip">
                <div className="kpi-card">
                  <div className="kpi-label">近随机边界轮 r_rand</div>
                  <div className="kpi-value mono">r = {inn2.near_random_round}</div>
                  <div className="kpi-sub">
                    共扫描 {inn2Frontier.length} 个轮次
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">逆剥离器与剥离轮数</div>
                  <div className="kpi-value mono">
                    k = {inn2.selected_peel_rounds}
                  </div>
                  <div className="kpi-sub">
                    {peelerLabel(
                      inn2.selected_peeler_kind ?? inn2Probes[0]?.peeler_kind,
                    )}
                  </div>
                </div>
                <div className="kpi-card">
                  <div className="kpi-label">
                    {bestInn2Arm ? "最佳融合 TEST 准确率" : "公开逆混合准确率"}
                  </div>
                  <div className="kpi-value mono">
                    {bestInn2Arm
                      ? fmtPct(bestInn2Arm.test_acc, 2)
                      : isFiniteNumber(inn2.public_unmix_test_acc)
                        ? fmtPct(inn2.public_unmix_test_acc, 2)
                        : "—"}
                  </div>
                  <div className="kpi-sub mono">
                    {bestInn2Arm
                      ? `${bestInn2Arm.arm_name} · CI ${fmtCi(bestInn2Arm.wilson_ci_low, bestInn2Arm.wilson_ci_high)}`
                      : inn2.status}
                  </div>
                </div>
              </div>

              {/* Primary Frontier Chart (+ Fusion Dynamics when available) */}
              {inn2Arms.length > 0 ? (
                <div className="grid-2">
                  <FrontierChart
                    title="逐轮直接区分 TEST 准确率前沿"
                    subtitle="虚线为 50% 随机基线与定位近随机轮 r_rand"
                    frontier={inn2Frontier}
                    nearRandomRound={inn2.near_random_round}
                  />
                  <LearningCurveChart
                    title="冻结剥离 vs 软门控融合准确率"
                    subtitle="在 r_rand 轮上的三臂对照学习曲线"
                    arms={inn2Arms}
                  />
                </div>
              ) : (
                <>
                  <FrontierChart
                    title="逐轮直接区分 TEST 准确率前沿"
                    subtitle="虚线为 50% 随机基线与定位近随机轮 r_rand"
                    frontier={inn2Frontier}
                    nearRandomRound={inn2.near_random_round}
                  />
                  <div className="compact-notice">
                    <Info size={14} />
                    <span>
                      本运行逆剥离探测未通过可行性门禁（k=0），已按规则跳过融合微调阶段。
                    </span>
                  </div>
                </>
              )}

              {hasPeelDrift ? (
                <PeelDriftChart
                  title="软门控联合微调剥离精确率（peel_exact_acc）变化"
                  subtitle="监控 1:5 差异化学习率下逆剥离器的整块恢复精度"
                  arms={inn2Arms}
                />
              ) : null}

              {/* Collapsible Innovation 2 tables */}
              <details className="clean-details">
                <summary>
                  <ChevronRight size={14} className="details-chevron" />
                  展开创新 2 逐轮扫描、剥离探测与融合臂详细数据
                </summary>
                <div className="details-body form-stack">
                  {inn2Frontier.length > 0 ? (
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th className="num">轮次</th>
                            <th className="num">TEST 准确率</th>
                            <th className="num">95% CI</th>
                            <th className="num">TEST BCE</th>
                            <th>近随机判定</th>
                          </tr>
                        </thead>
                        <tbody>
                          {inn2Frontier.map((pt) => (
                            <tr
                              key={pt.rounds}
                              className={
                                pt.rounds === inn2.near_random_round
                                  ? "highlight-row"
                                  : ""
                              }
                            >
                              <td className="num mono">r={pt.rounds}</td>
                              <td className="num mono">
                                <strong>{fmtPct(pt.test_acc, 2)}</strong>
                              </td>
                              <td className="num mono">
                                {fmtCi(pt.wilson_ci_low, pt.wilson_ci_high)}
                              </td>
                              <td className="num mono">{fmtNum(pt.test_bce, 4)}</td>
                              <td>
                                {pt.is_near_random ? (
                                  <span className="tag warn">近随机边界</span>
                                ) : (
                                  <span className="tag ok">可区分</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : null}

                  {inn2Probes.length > 0 ? (
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th className="num">剥离轮数 k</th>
                            <th>剥离器</th>
                            <th className="num">逐比特精度</th>
                            <th className="num">整块精度</th>
                            <th>可行性门禁</th>
                          </tr>
                        </thead>
                        <tbody>
                          {inn2Probes.map((probe) => (
                            <tr key={`${probe.peel_rounds}-${probe.peeler_kind}`}>
                              <td className="num mono">k={probe.peel_rounds}</td>
                              <td className="mono">{probe.peeler_kind}</td>
                              <td className="num mono">
                                {fmtPct(probe.bit_acc, 2)}
                                {probe.active_bit_acc != null ? (
                                  <span className="muted">
                                    {" "}
                                    (F支 {fmtPct(probe.active_bit_acc, 2)})
                                  </span>
                                ) : null}
                              </td>
                              <td className="num mono">
                                {fmtPct(probe.exact_block_acc, 2)}
                              </td>
                              <td>
                                {probe.feasible ? (
                                  <span className="tag ok">通过</span>
                                ) : (
                                  <span className="tag warn">未通过</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : null}

                  {inn2Arms.length > 0 ? (
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>对照臂</th>
                            <th className="num">轮次</th>
                            <th className="num">剥离 k</th>
                            <th className="num">TEST 准确率</th>
                            <th className="num">95% CI</th>
                            <th className="num">TEST BCE</th>
                            <th className="num">剥离整块精度</th>
                          </tr>
                        </thead>
                        <tbody>
                          {inn2Arms.map((arm) => (
                            <tr key={arm.arm_name}>
                              <td className="mono">{arm.arm_name}</td>
                              <td className="num mono">r={arm.rounds}</td>
                              <td className="num mono">k={arm.peel_rounds}</td>
                              <td className="num mono">
                                <strong>{fmtPct(arm.test_acc, 2)}</strong>
                              </td>
                              <td className="num mono">
                                {fmtCi(arm.wilson_ci_low, arm.wilson_ci_high)}
                              </td>
                              <td className="num mono">{fmtNum(arm.test_bce, 4)}</td>
                              <td className="num mono">
                                {isFiniteNumber(arm.peel_exact_acc)
                                  ? fmtPct(arm.peel_exact_acc, 2)
                                  : "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : null}
                </div>
              </details>
            </div>
          )}
        </section>
      ) : null}

      {/* Minimal footer export links */}
      {(reportFileMap.md || reportFileMap.html) ? (
        <div className="export-bar">
          <span className="field-hint">
            <FileText size={13} style={{ verticalAlign: "middle", marginRight: 4 }} />
            产物校验：{detail.manifest_valid ? "Manifest SHA-256 通过" : "未校验"}
            {spec?.final_round?.word_rotations?.length
              ? ` · 末轮移位 ${fmtVector(spec.final_round.word_rotations)}`
              : ""}
            {verification?.errors?.length
              ? ` · 核验提示 ${verification.errors.length} 条`
              : ""}
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            {reportFileMap.md ? (
              <a
                className="btn btn-sm"
                href={artifactUrl(detail.run_id, reportFileMap.md)}
                target="_blank"
                rel="noreferrer"
              >
                <Download size={13} />
                report.md
              </a>
            ) : null}
            {reportFileMap.html ? (
              <a
                className="btn btn-sm"
                href={artifactUrl(detail.run_id, reportFileMap.html)}
                target="_blank"
                rel="noreferrer"
              >
                <ExternalLink size={13} />
                report.html
              </a>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* Hidden unused icon check safety */}
      {detail.status === "FAILED" && !spec ? (
        <div className="error-box">
          <XCircle size={15} className="icon" />
          <span>{scalarText(detail.status)}</span>
        </div>
      ) : null}
    </div>
  );
}
