import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Ban,
  BarChart3,
  Check,
  CheckCircle2,
  CircleDot,
  Clock,
  Info,
  Loader2,
  Play,
  RefreshCw,
  Settings,
  ShieldAlert,
  ShieldCheck,
  Square,
  Terminal,
  X,
  XCircle,
} from "lucide-react";
import type {
  BudgetPolicy,
  HealthResponse,
  PendingInterrupt,
  ResumeAction,
  RunDetail,
  StreamStatusPayload,
  TraceEvent,
} from "../types/api";
import {
  ApiError,
  cancelRun,
  fetchRun,
  fetchRunEvents,
  fetchRunLogs,
  openRunStream,
  postResume,
} from "../api/client";
import {
  buildLlmPayloadFromState,
  type LlmFormState,
} from "./LlmConfigCard";
import {
  boolLabel,
  fmtNum,
  fmtPct,
  fmtTime,
  scalarText,
  shortHash,
} from "../utils/format";
import {
  computePipeline,
  eventTitle,
  eventTone,
} from "../utils/pipeline";
import type { PipelineNodeState } from "../utils/pipeline";
import { gateLabel, runStatusMeta, statusToneClass } from "../utils/status";

interface LiveMonitorViewProps {
  runId: string;
  health?: HealthResponse | null;
  llmForm?: LlmFormState;
  onRunChanged: () => void;
  onOpenResults: () => void;
  onOpenLlmSettings?: () => void;
}

const TERMINAL_STATUSES = new Set([
  "SUCCEEDED",
  "FAILED_EXTRACTION",
  "FAILED_VERIFICATION",
  "REJECTED_BY_USER",
  "FAILED",
  "STOPPED_BUDGET",
]);

function errorMessage(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  return error instanceof Error ? error.message : String(error);
}

function nodeIcon(state: PipelineNodeState) {
  switch (state) {
    case "done":
      return <Check size={13} />;
    case "skipped":
      return <Check size={13} />;
    case "running":
      return <Loader2 size={13} className="spin" />;
    case "waiting":
      return <Clock size={13} />;
    case "failed":
      return <X size={13} />;
    case "stopped":
      return <Ban size={13} />;
    default:
      return <CircleDot size={13} />;
  }
}

interface ParsedKatError {
  katIndex: string;
  rounds: string;
  bitCount: string;
  positions: string[];
  expectedHex: string;
  actualHex: string;
}

function parseKatError(text: string): ParsedKatError | null {
  const match =
    /KAT\[(\d+)\] mismatch at rounds=(\d+):\s*(\d+)\s+bit\(s\) differ at positions \[([^\]]*)\];\s*expected_hex=([0-9a-fA-F]+)\s+actual_hex=([0-9a-fA-F]+)/.exec(
      text,
    );
  if (!match) return null;
  return {
    katIndex: match[1],
    rounds: match[2],
    bitCount: match[3],
    positions: match[4]
      .split(",")
      .map((part) => part.trim())
      .filter((part) => part.length > 0),
    expectedHex: match[5],
    actualHex: match[6],
  };
}

function KatErrorBlock({ raw }: { raw: string }) {
  const parsed = parseKatError(raw);
  if (!parsed) {
    return <div className="kat-error raw">{raw}</div>;
  }
  const shownPositions = parsed.positions.slice(0, 32);
  const remaining = parsed.positions.length - shownPositions.length;
  return (
    <div className="kat-error">
      <div className="kat-error-head">
        <XCircle size={13} />
        <span>KAT[{parsed.katIndex}] 不一致</span>
        <span className="tag warn">rounds={parsed.rounds}</span>
        <span className="tag warn">
          {parsed.bitCount} bit(s) differ
        </span>
      </div>
      <div className="kat-error-grid">
        <div>
          <span className="k">expected_hex=</span>
          <span>{parsed.expectedHex}</span>
        </div>
        <div>
          <span className="k">actual_hex=</span>
          <span>{parsed.actualHex}</span>
        </div>
      </div>
      {shownPositions.length > 0 ? (
        <div className="bit-positions">
          <span className="bp-label">差异位位置：</span>
          {shownPositions.map((pos, idx) => (
            <span className="bit-pos" key={`${pos}-${idx}`}>
              {pos}
            </span>
          ))}
          {remaining > 0 ? (
            <span className="bit-pos" title={parsed.positions.slice(32).join(", ")}>
              +{remaining}
            </span>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

const HIDDEN_EVENT_KEYS = new Set(["event", "timestamp", "node", "run_id"]);

function displayEventValue(key: string, value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "boolean") return boolLabel(value);
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return "—";
    if (key.endsWith("_acc")) return fmtPct(value, 2);
    if (Number.isInteger(value)) return String(value);
    return fmtNum(value, 4);
  }
  if (typeof value === "string") {
    if (key.endsWith("sha256")) return shortHash(value, 16);
    if (key.endsWith("_path") || key === "source_path" || key === "module_path") {
      const parts = value.split("/");
      return parts.length > 2 ? `…/${parts.slice(-2).join("/")}` : value;
    }
    if (value.length > 110) return `${value.slice(0, 110)}…`;
    return value;
  }
  const serialized = JSON.stringify(value);
  return serialized.length > 110 ? `${serialized.slice(0, 110)}…` : serialized;
}

function EventChips({ event }: { event: TraceEvent }) {
  const entries = Object.entries(event).filter(
    ([key]) => !HIDDEN_EVENT_KEYS.has(key),
  );
  if (entries.length === 0) return null;
  return (
    <div className="chip-list">
      {entries.map(([key, value]) => {
        const display = displayEventValue(key, value);
        const full =
          typeof value === "string"
            ? value
            : typeof value === "object" && value !== null
              ? JSON.stringify(value)
              : display;
        let chipClass = "chip";
        if (key === "passed" || key === "approved") {
          chipClass += value === true ? " success" : " warn";
        } else if (key === "kat_status") {
          chipClass += value === "PASS" ? " success" : " warn";
        }
        return (
          <span className={chipClass} key={key} title={full}>
            <span className="chip-key">{key}</span>
            <span className="chip-val">{display}</span>
          </span>
        );
      })}
    </div>
  );
}

function BudgetSummary({ budget }: { budget: BudgetPolicy }) {
  const rows: Array<[string, unknown]> = [
    ["execution_mode", budget.execution_mode],
    ["device", budget.device],
    ["epochs", budget.epochs],
    ["train_samples", budget.train_samples],
    ["dev_samples", budget.dev_samples],
    ["test_samples", budget.test_samples],
    ["batch_size", budget.batch_size],
    ["max_total_gpu_minutes", budget.max_total_gpu_minutes],
    ["max_llm_calls", budget.max_llm_calls],
    ["max_kat_repair_attempts", budget.max_kat_repair_attempts],
    ["scan_train_samples", budget.scan_train_samples],
    ["scan_dev_samples", budget.scan_dev_samples],
    ["scan_epochs", budget.scan_epochs],
    ["max_scan_rounds", budget.max_scan_rounds],
    ["max_peel_rounds", budget.max_peel_rounds],
    ["peel_epochs", budget.peel_epochs],
    ["fusion_epochs", budget.fusion_epochs],
    ["include_mlp_control", budget.include_mlp_control],
    ["require_human_approval", budget.require_human_approval],
    ["fixed_key_repeats", budget.fixed_key_repeats],
    ["seed", budget.seed],
  ];
  return (
    <div className="kv-grid">
      {rows.map(([key, value]) => (
        <div className="kv-item" key={key}>
          <div className="kv-label">{key}</div>
          <div className="kv-value mono">
            {typeof value === "boolean" ? boolLabel(value) : scalarText(value)}
          </div>
        </div>
      ))}
    </div>
  );
}

interface ApprovalCardProps {
  pending: PendingInterrupt;
  detail: RunDetail | null;
  busy: boolean;
  pendingAction: ResumeAction | null;
  error: string | null;
  onResume: (action: ResumeAction) => void;
}

function ApprovalCard({
  pending,
  detail,
  busy,
  pendingAction,
  error,
  onResume,
}: ApprovalCardProps) {
  const payload = pending.payload ?? {};
  const gate = pending.gate;
  const verification =
    payload.verification && typeof payload.verification === "object"
      ? (payload.verification as Record<string, unknown>)
      : detail?.verified_cipher?.verification
        ? (detail.verified_cipher.verification as unknown as Record<string, unknown>)
        : null;
  const budgetPayload =
    payload.budget && typeof payload.budget === "object"
      ? (payload.budget as BudgetPolicy)
      : detail?.budget;

  const actionButtons: Array<{
    action: ResumeAction;
    label: string;
    className: string;
    icon: typeof Play;
  }> = [
    {
      action: "approve",
      label: "放行当前门禁",
      className: "btn btn-success",
      icon: Play,
    },
    {
      action: "approve_all",
      label: "放行全部门禁",
      className: "btn btn-primary",
      icon: CheckCircle2,
    },
    {
      action: "reject",
      label: "拒绝并终止",
      className: "btn btn-danger",
      icon: Ban,
    },
  ];

  return (
    <section className="approval-card">
      <div className="approval-head">
        <div className="approval-icon">
          <ShieldAlert size={20} />
        </div>
        <div style={{ flex: 1, minWidth: 220 }}>
          <div className="approval-title">
            人工审批挂起 · {gateLabel(gate)}{" "}
            <span className="tag warn">{gate}</span>
          </div>
          <div className="approval-message">
            {pending.message ||
              "LangGraph 流水线已暂停，等待人工确认后继续执行。"}
          </div>
        </div>
        {detail?.active_process ? (
          <span className="pill pill-running">
            <Loader2 size={11} className="spin" /> 正在处理审批…
          </span>
        ) : (
          <span className="pill pill-interrupted">
            <Clock size={11} /> 等待人工决策
          </span>
        )}
      </div>

      <div className="approval-body">
        {gate === "approval_extraction" ? (
          <>
            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-label">算法名称</div>
                <div className="kv-value mono">
                  {scalarText(payload.cipher_name ?? detail?.verified_cipher?.spec?.name)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">KAT 状态</div>
                <div className="kv-value">
                  <span
                    className={`tag ${
                      (payload.kat_status ?? verification?.kat_status) === "PASS"
                        ? "ok"
                        : "warn"
                    }`}
                  >
                    {scalarText(payload.kat_status ?? verification?.kat_status)}
                  </span>
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">需要人工审批</div>
                <div className="kv-value mono">
                  {boolLabel(payload.require_human_approval)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">验真总结果</div>
                <div className="kv-value">
                  <span
                    className={`tag ${
                      verification?.passed === true ? "ok" : "bad"
                    }`}
                  >
                    {verification?.passed === true ? "PASSED" : "NOT PASSED"}
                  </span>
                </div>
              </div>
            </div>

            {verification ? (
              <>
                <div className="kv-grid">
                  <div className="kv-item">
                    <div className="kv-label">AST 安全</div>
                    <div className="kv-value mono">
                      {boolLabel(verification.ast_safe)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">可逆性回环</div>
                    <div className="kv-value mono">
                      {boolLabel(verification.roundtrip_ok)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">雪崩门禁</div>
                    <div className="kv-value mono">
                      {boolLabel(verification.avalanche_ok)}
                    </div>
                  </div>
                  <div className="kv-item">
                    <div className="kv-label">KAT 核验</div>
                    <div className="kv-value mono">
                      {scalarText(verification.kat_status)}
                    </div>
                  </div>
                </div>
                {typeof verification.code_sha256 === "string" ? (
                  <div className="kv-item">
                    <div className="kv-label">code_sha256</div>
                    <div className="kv-value mono break-all">
                      {verification.code_sha256}
                    </div>
                  </div>
                ) : null}
                {Array.isArray(verification.errors) &&
                verification.errors.length > 0 ? (
                  <div className="notice-box warn">
                    <AlertTriangle size={15} className="icon" />
                    <div>
                      <div className="text-strong">验真错误明细</div>
                      {verification.errors.map((err, idx) => (
                        <div key={idx} className="mono break-all mt-8">
                          {String(err)}
                        </div>
                      ))}
                    </div>
                  </div>
                ) : null}
              </>
            ) : null}
          </>
        ) : gate === "approval_training" ? (
          <>
            <div className="field-hint">
              请核对本次训练预算清单，确认后将进入创新 1 / 创新 2
              模型训练阶段：
            </div>
            {budgetPayload ? (
              <BudgetSummary budget={budgetPayload} />
            ) : (
              <pre className="payload-json">
                {JSON.stringify(payload, null, 2)}
              </pre>
            )}
          </>
        ) : (
          <pre className="payload-json">{JSON.stringify(payload, null, 2)}</pre>
        )}

        {error ? (
          <div className="error-box">
            <AlertTriangle size={15} className="icon" />
            <span>审批操作失败：{error}</span>
          </div>
        ) : null}
      </div>

      <div className="approval-actions">
        {actionButtons.map((item) => {
          const Icon = item.icon;
          const isBusy = busy;
          return (
            <button
              key={item.action}
              type="button"
              className={item.className}
              disabled={isBusy || pendingAction !== null}
              onClick={() => onResume(item.action)}
            >
              {pendingAction === item.action ? (
                <Loader2 size={15} className="spin" />
              ) : (
                <Icon size={15} />
              )}
              {item.label}
            </button>
          );
        })}
        <span className="field-hint">
          「放行当前门禁」仅继续当前节点；「放行全部门禁」将自动通过后续所有人工门禁。
        </span>
      </div>
    </section>
  );
}

export default function LiveMonitorView({
  runId,
  health,
  llmForm,
  onRunChanged,
  onOpenResults,
  onOpenLlmSettings,
}: LiveMonitorViewProps) {
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(true);
  const [detailError, setDetailError] = useState<string | null>(null);
  const [events, setEvents] = useState<TraceEvent[]>([]);
  const [liveStatus, setLiveStatus] = useState<StreamStatusPayload | null>(null);
  const [streamState, setStreamState] = useState<
    "connecting" | "open" | "reconnecting" | "closed"
  >("connecting");
  const [streamEpoch, setStreamEpoch] = useState(0);
  const [resumePending, setResumePending] = useState<ResumeAction | null>(null);
  const [resumeError, setResumeError] = useState<string | null>(null);

  const [confirmCancel, setConfirmCancel] = useState(false);
  const [cancelPending, setCancelPending] = useState(false);
  const [cancelNotice, setCancelNotice] = useState<string | null>(null);
  const [logsOpen, setLogsOpen] = useState(false);
  const [logsLoading, setLogsLoading] = useState(false);
  const [logLines, setLogLines] = useState<string[]>([]);
  const [logsTruncated, setLogsTruncated] = useState(false);
  const [logsError, setLogsError] = useState<string | null>(null);

  const seenEventsRef = useRef<Set<string>>(new Set());
  const statusSigRef = useRef<string>("");
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const mergeEvents = useCallback((incoming: TraceEvent[]) => {
    setEvents((prev) => {
      const seen = seenEventsRef.current;
      let changed = false;
      const next = [...prev];
      for (const event of incoming) {
        const key = JSON.stringify(event);
        if (seen.has(key)) continue;
        seen.add(key);
        next.push(event);
        changed = true;
      }
      if (!changed) return prev;
      next.sort((a, b) => {
        const ta = typeof a.timestamp === "string" ? a.timestamp : "";
        const tb = typeof b.timestamp === "string" ? b.timestamp : "";
        if (ta === tb) return 0;
        return ta < tb ? -1 : 1;
      });
      return next;
    });
  }, []);

  const loadDetail = useCallback(
    async (silent = false) => {
      if (!silent) setLoadingDetail(true);
      try {
        const next = await fetchRun(runId);
        if (!mountedRef.current) return;
        setDetail(next);
        setDetailError(null);
      } catch (error) {
        if (!mountedRef.current) return;
        if (!silent) setDetailError(errorMessage(error));
      } finally {
        if (!silent && mountedRef.current) setLoadingDetail(false);
      }
    },
    [runId],
  );

  // Reset state when switching run.
  useEffect(() => {
    seenEventsRef.current = new Set();
    statusSigRef.current = "";
    setDetail(null);
    setDetailError(null);
    setLoadingDetail(true);
    setEvents([]);
    setLiveStatus(null);
    setResumeError(null);
    setResumePending(null);
    setStreamState("connecting");

    let cancelled = false;
    fetchRun(runId)
      .then((next) => {
        if (cancelled) return;
        setDetail(next);
        setLoadingDetail(false);
      })
      .catch((error: unknown) => {
        if (cancelled) return;
        setDetailError(errorMessage(error));
        setLoadingDetail(false);
      });
    fetchRunEvents(runId)
      .then((list) => {
        if (cancelled) return;
        mergeEvents(list);
      })
      .catch(() => {
        // SSE stream is the primary event source; fallback fetch failure is non-fatal.
      });
    return () => {
      cancelled = true;
    };
  }, [runId, mergeEvents]);

  // SSE live stream; reconnect by bumping streamEpoch after approval actions.
  useEffect(() => {
    let closedByUs = false;
    statusSigRef.current = "";
    setStreamState("connecting");
    const source = openRunStream(runId, {
      onOpen: () => {
        if (!closedByUs) setStreamState("open");
      },
      onEvent: (event) => mergeEvents([event]),
      onStatus: (status) => {
        setLiveStatus(status);
        const sig = `${status.status}|${status.pending_interrupt?.gate ?? ""}|${status.active_process}`;
        if (sig !== statusSigRef.current) {
          statusSigRef.current = sig;
          void loadDetail(true);
          onRunChanged();
        }
        const terminal = TERMINAL_STATUSES.has(status.status);
        if (!status.active_process && (terminal || status.interrupted)) {
          closedByUs = true;
          source.close();
          setStreamState("closed");
        }
      },
      onError: () => {
        if (closedByUs) return;
        if (source.readyState === EventSource.CLOSED) {
          setStreamState("closed");
          fetchRunEvents(runId)
            .then((list) => mergeEvents(list))
            .catch(() => undefined);
          void loadDetail(true);
        } else {
          setStreamState("reconnecting");
        }
      },
    });
    return () => {
      closedByUs = true;
      source.close();
    };
  }, [runId, streamEpoch, mergeEvents, loadDetail, onRunChanged]);

  // Light polling fallback so status/artifacts converge even if SSE drops or
  // the freshly launched run directory has not been claimed yet.
  useEffect(() => {
    const timer = window.setInterval(() => {
      if (!detail) {
        void loadDetail(true);
        fetchRunEvents(runId)
          .then((list) => mergeEvents(list))
          .catch(() => undefined);
        return;
      }
      if (
        TERMINAL_STATUSES.has(detail.status) &&
        !detail.active_process &&
        !detail.interrupted
      ) {
        return;
      }
      const active =
        detail.active_process ||
        detail.status === "RUNNING" ||
        detail.status === "INTERRUPTED";
      if (active) {
        void loadDetail(true);
      }
      if (streamState !== "open") {
        fetchRunEvents(runId)
          .then((list) => mergeEvents(list))
          .catch(() => undefined);
      }
    }, 2000);
    return () => window.clearInterval(timer);
  }, [detail, loadDetail, mergeEvents, runId, streamState]);

  // Re-open the SSE stream if it closed while the run is still active.
  useEffect(() => {
    if (
      detail &&
      (detail.active_process || detail.status === "RUNNING") &&
      streamState === "closed"
    ) {
      setStreamEpoch((epoch) => epoch + 1);
    }
  }, [detail, streamState]);

  const loadLogs = useCallback(
    async (silent = false) => {
      if (!silent) setLogsLoading(true);
      try {
        const res = await fetchRunLogs(runId, 200);
        if (!mountedRef.current) return;
        setLogLines(res.lines);
        setLogsTruncated(res.truncated);
        setLogsError(null);
      } catch (error) {
        if (!mountedRef.current) return;
        if (!silent) setLogsError(errorMessage(error));
      } finally {
        if (!silent && mountedRef.current) setLogsLoading(false);
      }
    },
    [runId],
  );

  useEffect(() => {
    if (!logsOpen) return;
    void loadLogs(false);
    const active =
      (liveStatus?.active_process ?? detail?.active_process ?? false) === true;
    if (!active) return;
    const timer = window.setInterval(() => {
      void loadLogs(true);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [logsOpen, loadLogs, liveStatus?.active_process, detail?.active_process]);

  const handleCancel = async () => {
    setCancelPending(true);
    setCancelNotice(null);
    try {
      const res = await cancelRun(runId);
      setCancelNotice(res.message || "已停止当前任务");
      setConfirmCancel(false);
      await loadDetail(true);
      onRunChanged();
      if (logsOpen) {
        void loadLogs(true);
      }
    } catch (error) {
      setCancelNotice(`停止失败：${errorMessage(error)}`);
    } finally {
      setCancelPending(false);
    }
  };

  const handleResume = async (action: ResumeAction) => {
    setResumeError(null);
    setResumePending(action);
    try {
      let llmExtra:
        | { usePiDsFlash?: boolean; llmConfig?: ReturnType<typeof buildLlmPayloadFromState>["llmOptions"] }
        | undefined;
      if (llmForm) {
        const errs: string[] = [];
        const built = buildLlmPayloadFromState(
          llmForm,
          health?.pi_models ?? [],
          errs,
        );
        if (errs.length === 0) {
          llmExtra = {
            usePiDsFlash: built.usePiDsFlash,
            llmConfig: built.llmOptions,
          };
        }
      }
      await postResume(runId, action, llmExtra);
      statusSigRef.current = "";
      await loadDetail(true);
      onRunChanged();
      setStreamEpoch((epoch) => epoch + 1);
    } catch (error) {
      setResumeError(errorMessage(error));
    } finally {
      setResumePending(null);
    }
  };

  const pipeline = useMemo(
    () => computePipeline(events, detail, liveStatus),
    [events, detail, liveStatus],
  );

  const pendingInterrupt: PendingInterrupt | null =
    detail?.pending_interrupt ?? liveStatus?.pending_interrupt ?? null;
  const interrupted =
    pendingInterrupt !== null ||
    detail?.interrupted === true ||
    liveStatus?.interrupted === true;
  const currentStatus = liveStatus?.status ?? detail?.status ?? "UNKNOWN";
  const activeProcess = liveStatus?.active_process ?? detail?.active_process ?? false;
  const statusMeta = runStatusMeta(currentStatus);
  const cipherName =
    detail?.verified_cipher?.spec?.name ??
    (typeof detail?.pending_interrupt?.payload?.cipher_name === "string"
      ? detail.pending_interrupt.payload.cipher_name
      : null);

  const timeline = useMemo(
    () =>
      events
        .map((event, index) => ({ event, index }))
        .slice()
        .reverse(),
    [events],
  );

  const streamLabel =
    streamState === "open"
      ? "SSE 已连接"
      : streamState === "connecting"
        ? "SSE 连接中"
        : streamState === "reconnecting"
          ? "SSE 重连中"
          : "SSE 已断开";

  return (
    <div className="view">
      <div className="view-header">
        <div>
          <h1 className="view-title">
            <Activity size={20} color="#1d4ed8" />
            实时运行监控
            <span className="mono" style={{ fontSize: 14, fontWeight: 600 }}>
              {runId}
            </span>
          </h1>
          <div className="view-sub">
            {cipherName ? `${cipherName} · ` : ""}
            LangGraph 8 节点状态流转、SSE 事件流与人工审批门禁控制。
          </div>
        </div>
        <div className="view-header-actions">
          <span className={statusToneClass(currentStatus)}>
            {statusMeta.tone === "running" ? <span className="pulse-dot" /> : null}
            {statusMeta.label} · {currentStatus}
          </span>
          <span className={`pill pill-${activeProcess ? "running" : "neutral"}`}>
            <span className={`health-dot ${streamState === "open" ? "" : "off"}`} />
            {streamLabel}
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setLogsOpen((prev) => !prev)}
          >
            <Terminal size={13} /> {logsOpen ? "隐藏日志" : "子进程日志"}
          </button>
          {activeProcess ? (
            confirmCancel ? (
              <>
                <button
                  type="button"
                  className="btn btn-sm btn-danger"
                  disabled={cancelPending}
                  onClick={() => void handleCancel()}
                >
                  {cancelPending ? (
                    <Loader2 size={13} className="spin" />
                  ) : (
                    <Square size={12} />
                  )}
                  确认停止
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={cancelPending}
                  onClick={() => setConfirmCancel(false)}
                >
                  取消
                </button>
              </>
            ) : (
              <button
                type="button"
                className="btn btn-sm btn-danger"
                onClick={() => setConfirmCancel(true)}
              >
                <Square size={12} /> 停止任务
              </button>
            )
          ) : null}
          {currentStatus === "FAILED_EXTRACTION" && onOpenLlmSettings ? (
            <button
              type="button"
              className="btn btn-sm"
              onClick={onOpenLlmSettings}
            >
              <Settings size={13} /> 检查模型配置
            </button>
          ) : null}
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              void loadDetail(false);
              fetchRunEvents(runId)
                .then((list) => mergeEvents(list))
                .catch(() => undefined);
              if (logsOpen) void loadLogs(false);
              onRunChanged();
            }}
          >
            <RefreshCw size={13} /> 刷新
          </button>
          <button type="button" className="btn btn-sm" onClick={onOpenResults}>
            <BarChart3 size={13} /> 结果看板 <ArrowRight size={12} />
          </button>
        </div>
      </div>

      {cancelNotice ? (
        <div className="notice-box warn">
          <Info size={15} className="icon" />
          <span>{cancelNotice}</span>
        </div>
      ) : null}

      {logsOpen ? (
        <section className="card">
          <div className="card-title-row">
            <div>
              <div className="card-title">
                <Terminal size={15} className="icon" />
                子进程脱敏输出日志（最近 200 行）
              </div>
              <div className="card-sub">
                仅显示本次 Web 进程期内捕获的 stdout/stderr（已自动脱敏密钥）
                {logsTruncated ? " · 已截断更早输出" : ""}。
              </div>
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => void loadLogs(false)}
              disabled={logsLoading}
            >
              <RefreshCw size={12} className={logsLoading ? "spin" : ""} /> 刷新日志
            </button>
          </div>
          {logsError ? (
            <div className="error-box">
              <AlertTriangle size={14} className="icon" />
              <span>{logsError}</span>
            </div>
          ) : logLines.length === 0 ? (
            <div className="field-hint">
              暂无子进程控制台输出（历史已退出运行的控制台输出不会持久落盘，请查看下方持久化事件时间线）。
            </div>
          ) : (
            <pre className="log-terminal">{logLines.join("\n")}</pre>
          )}
        </section>
      ) : null}

      {detailError ? (
        <div className="error-box">
          <AlertTriangle size={15} className="icon" />
          <span>加载运行详情失败：{detailError}</span>
        </div>
      ) : null}

      {loadingDetail && !detail ? (
        <div className="card">
          <div className="loading-inline">
            <Loader2 size={16} className="spin" /> 正在加载运行详情…
          </div>
        </div>
      ) : null}

      {detail ? (
        <div className="card" style={{ padding: "12px 18px" }}>
          <div className="stats-grid" style={{ marginBottom: 0 }}>
            <div className="stat-card">
              <div className="stat-label">输入密码算法</div>
              <div className="stat-value small mono">
                {detail.verified_cipher?.spec?.name ?? "等待抽取…"}
              </div>
              <div className="stat-sub mono">
                {detail.verified_cipher?.spec
                  ? `${detail.verified_cipher.spec.family} · ${detail.verified_cipher.spec.block_bits}b / ${detail.verified_cipher.spec.total_rounds} 轮`
                  : "抽取完成后自动展示"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">选定末轮表示结构</div>
              <div className="stat-value small mono">
                {detail.topology_diagnosis?.selected_representation ?? "等待诊断…"}
              </div>
              <div className="stat-sub mono">
                {detail.topology_diagnosis?.detected_word_grid
                  ? `网格 ${detail.topology_diagnosis.detected_word_grid.join("×")}`
                  : detail.topology_diagnosis?.stop_boundary ?? "末轮耦合分析"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">运行范围与设备</div>
              <div className="stat-value small">
                {detail.budget?.analysis_scope === "innovation1"
                  ? "仅运行创新 1"
                  : detail.budget?.analysis_scope === "innovation2"
                    ? "仅运行创新 2"
                    : "创新 1 + 创新 2"}
              </div>
              <div className="stat-sub mono">
                {detail.budget
                  ? `${detail.budget.execution_mode} · ${detail.budget.device}`
                  : "—"}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">当前状态</div>
              <div className="stat-value small">
                <span className={statusToneClass(currentStatus)}>
                  {statusMeta.label}
                </span>
              </div>
              <div className="stat-sub">
                {pendingInterrupt
                  ? `待审批：${pendingInterrupt.gate}`
                  : `已记录 ${events.length} 条事件`}
              </div>
            </div>
          </div>
        </div>
      ) : null}

      {/* Pipeline */}
      <section className="card">
        <div className="card-title-row">
          <div>
            <div className="card-title">
              <Activity size={16} className="icon" />
              LangGraph 8 节点流水线
            </div>
            <div className="card-sub">
              根据 <code>state_trace.jsonl</code>{" "}
              事件流与当前门禁状态实时推导节点进度。
            </div>
          </div>
          <div className="card-tags">
            <span className="tag">事件 {events.length}</span>
            {pendingInterrupt ? (
              <span className="tag warn">等待 {pendingInterrupt.gate}</span>
            ) : null}
          </div>
        </div>
        <div className="pipeline">
          {pipeline.map((node, idx) => (
            <div
              key={node.id}
              className={`pipeline-node state-${node.state}`}
              title={`${node.id} · ${node.note}`}
            >
              <div className="node-top">
                <span className="node-index">{String(idx + 1).padStart(2, "0")}</span>
                <span className="node-icon">{nodeIcon(node.state)}</span>
              </div>
              <div className="node-label">{node.label}</div>
              <div className="node-short">{node.short}</div>
              <div className="node-note">{node.note}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Approval gate */}
      {interrupted && pendingInterrupt ? (
        <ApprovalCard
          pending={pendingInterrupt}
          detail={detail}
          busy={resumePending !== null || activeProcess}
          pendingAction={resumePending}
          error={resumeError}
          onResume={(action) => {
            void handleResume(action);
          }}
        />
      ) : null}

      {interrupted && !pendingInterrupt ? (
        <div className="notice-box warn">
          <AlertTriangle size={15} className="icon" />
          <span>
            运行处于中断状态，但未能从 <code>checkpoints.sqlite</code>{" "}
            解析出待审批门禁载荷；请检查检查点文件或稍后刷新。
          </span>
        </div>
      ) : null}

      {/* Timeline */}
      <section className="card">
        <div className="card-title-row">
          <div>
            <div className="card-title">
              <Clock size={16} className="icon" />
              实时事件时间线
            </div>
            <div className="card-sub">
              连接 <code>GET /api/v1/runs/{runId}/stream</code>（SSE），自动高亮
              KAT 失败差异位与修复成功记录。
            </div>
          </div>
          <div className="card-tags">
            <span className={`tag ${events.length > 0 ? "" : "warn"}`}>
              {events.length} 条事件
            </span>
          </div>
        </div>

        {events.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon">
              <Info size={17} />
            </div>
            <div>
              <div className="empty-title">暂无事件记录</div>
              <div className="empty-desc">
                {activeProcess
                  ? "任务已启动，正在等待首个状态事件写入 state_trace.jsonl…"
                  : "该运行目录下尚无 state_trace.jsonl 事件；任务可能尚未启动或已被清理。"}
              </div>
            </div>
          </div>
        ) : (
          <div className="timeline">
            {timeline.map(({ event, index }) => {
              const eventName = typeof event.event === "string" ? event.event : "event";
              const isVerification = eventName === "cipher_verification_attempt";
              const passed = event.passed === true;
              const attemptNumber =
                typeof event.attempt === "number" ? event.attempt : null;
              const errors = Array.isArray(event.errors)
                ? event.errors.filter(
                    (item): item is string => typeof item === "string",
                  )
                : [];
              const priorFailures = isVerification
                ? events
                    .slice(0, index)
                    .filter(
                      (item) =>
                        item.event === "cipher_verification_attempt" &&
                        item.passed !== true,
                    ).length
                : 0;
              return (
                <div
                  className={`trace-item tone-${eventTone(event)}`}
                  key={`${index}-${eventName}`}
                >
                  <div className="trace-head">
                    <span className="trace-title">{eventTitle(event)}</span>
                    <span className="trace-event-name">{eventName}</span>
                    {typeof event.node === "string" && event.node ? (
                      <span className="tag">{event.node}</span>
                    ) : null}
                    {isVerification ? (
                      <span className={`tag ${passed ? "ok" : "bad"}`}>
                        {passed ? "PASS" : scalarText(event.kat_status ?? "FAIL")}
                      </span>
                    ) : null}
                    <span className="trace-time">{fmtTime(event.timestamp)}</span>
                  </div>
                  <div className="trace-body">
                    {isVerification ? (
                      <>
                        <div className="kat-attempt-head">
                          <span className="tag">
                            attempt #{attemptNumber !== null ? attemptNumber : "?"}
                          </span>
                          {event.ast_safe !== undefined ? (
                            <span className="chip">
                              <span className="chip-key">ast_safe</span>
                              <span className="chip-val">
                                {boolLabel(event.ast_safe)}
                              </span>
                            </span>
                          ) : null}
                          {event.roundtrip_ok !== undefined ? (
                            <span className="chip">
                              <span className="chip-key">roundtrip_ok</span>
                              <span className="chip-val">
                                {boolLabel(event.roundtrip_ok)}
                              </span>
                            </span>
                          ) : null}
                          {event.avalanche_ok !== undefined ? (
                            <span className="chip">
                              <span className="chip-key">avalanche_ok</span>
                              <span className="chip-val">
                                {boolLabel(event.avalanche_ok)}
                              </span>
                            </span>
                          ) : null}
                          {typeof event.code_sha256 === "string" ? (
                            <span
                              className="chip"
                              title={event.code_sha256}
                            >
                              <span className="chip-key">code_sha256</span>
                              <span className="chip-val">
                                {shortHash(event.code_sha256, 14)}
                              </span>
                            </span>
                          ) : null}
                          {errors.length > 0 ? (
                            <span className="chip warn">
                              {errors.length} 条
                              {event.kat_status === "FAIL" ? " KAT 差异" : "核验错误"}
                            </span>
                          ) : null}
                          {passed ? (
                            <span className="chip success">
                              <ShieldCheck size={12} />
                              {priorFailures > 0
                                ? `修复成功（此前失败 ${priorFailures} 次）`
                                : event.kat_status === "PASS"
                                  ? "KAT 校验通过"
                                  : "沙箱校验通过（无 KAT）"}
                            </span>
                          ) : (
                            <span className="chip warn">
                              <AlertTriangle size={12} />
                              校验未通过，等待自动修复
                            </span>
                          )}
                        </div>
                        {errors.length > 0 ? (
                          <div className="kat-errors">
                            {errors.map((raw, errIdx) => (
                              <KatErrorBlock raw={raw} key={errIdx} />
                            ))}
                          </div>
                        ) : null}
                      </>
                    ) : (
                      <EventChips event={event} />
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}
