import type {
  PendingInterrupt,
  RunDetail,
  StreamStatusPayload,
  TraceEvent,
} from "../types/api";

export type PipelineNodeId =
  | "ingest_input"
  | "extract_and_verify"
  | "approval_extraction"
  | "diagnose_topology"
  | "approval_training"
  | "run_innovation1"
  | "run_innovation2"
  | "render_charts_and_report";

export const PIPELINE_NODES: ReadonlyArray<{
  id: PipelineNodeId;
  label: string;
  short: string;
}> = [
  { id: "ingest_input", label: "输入摄取", short: "ingest_input" },
  { id: "extract_and_verify", label: "抽取与核验", short: "extract_and_verify" },
  { id: "approval_extraction", label: "抽取审批门禁", short: "approval_extraction" },
  { id: "diagnose_topology", label: "末轮拓扑诊断", short: "diagnose_topology" },
  { id: "approval_training", label: "训练审批门禁", short: "approval_training" },
  { id: "run_innovation1", label: "创新 1 表示训练", short: "run_innovation1" },
  { id: "run_innovation2", label: "创新 2 边界与剥离", short: "run_innovation2" },
  { id: "render_charts_and_report", label: "图表与报告", short: "render_charts_and_report" },
];

export type PipelineNodeState =
  | "done"
  | "skipped"
  | "running"
  | "waiting"
  | "failed"
  | "stopped"
  | "pending";

export interface PipelineNodeStatus {
  id: PipelineNodeId;
  label: string;
  short: string;
  state: PipelineNodeState;
  note: string;
}

const TERMINAL_SUCCESS = new Set(["SUCCEEDED"]);
const TERMINAL_FAILURE = new Set([
  "FAILED_EXTRACTION",
  "FAILED_VERIFICATION",
  "REJECTED_BY_USER",
  "FAILED",
  "STOPPED_BUDGET",
]);

function isNodeId(value: unknown): value is PipelineNodeId {
  return (
    typeof value === "string" &&
    PIPELINE_NODES.some((node) => node.id === value)
  );
}

interface TraceAccumulator {
  done: Set<PipelineNodeId>;
  skipped: Set<PipelineNodeId>;
  failed: Set<PipelineNodeId>;
  stopped: Set<PipelineNodeId>;
  active: Set<PipelineNodeId>;
  failureReasons: Map<PipelineNodeId, string>;
}

function accumulate(events: TraceEvent[]): TraceAccumulator {
  const acc: TraceAccumulator = {
    done: new Set(),
    skipped: new Set(),
    failed: new Set(),
    stopped: new Set(),
    active: new Set(),
    failureReasons: new Map(),
  };
  for (const item of events) {
    const name = typeof item.event === "string" ? item.event : "";
    const nodeRaw = item.node;
    const node = isNodeId(nodeRaw) ? nodeRaw : null;
    switch (name) {
      case "input_ingested":
        acc.done.add("ingest_input");
        break;
      case "input_ingest_failed":
        acc.failed.add("ingest_input");
        acc.failureReasons.set("ingest_input", "输入摄取失败");
        break;
      case "cipher_extraction_started":
      case "cipher_verification_attempt":
        acc.active.add("extract_and_verify");
        break;
      case "cipher_verified":
      case "cipher_verified_node":
      case "cipher_artifact_reused":
        acc.done.add("extract_and_verify");
        acc.active.delete("extract_and_verify");
        break;
      case "cipher_extraction_failed_node":
        acc.failed.add("extract_and_verify");
        acc.failureReasons.set("extract_and_verify", "密码抽取或 KAT 修复失败");
        break;
      case "approval_extraction_not_required":
        acc.done.add("approval_extraction");
        acc.skipped.add("approval_extraction");
        break;
      case "approval_extraction_granted":
        acc.done.add("approval_extraction");
        acc.skipped.delete("approval_extraction");
        break;
      case "approval_extraction_rejected":
        acc.failed.add("approval_extraction");
        acc.failureReasons.set("approval_extraction", "用户拒绝抽取决策");
        break;
      case "topology_diagnosed":
      case "topology_diagnosis_reused":
        acc.done.add("diagnose_topology");
        break;
      case "approval_training_not_required":
        acc.done.add("approval_training");
        acc.skipped.add("approval_training");
        break;
      case "approval_training_granted":
        acc.done.add("approval_training");
        acc.skipped.delete("approval_training");
        break;
      case "approval_training_rejected":
        acc.failed.add("approval_training");
        acc.failureReasons.set("approval_training", "用户拒绝训练门禁");
        break;
      case "innovation1_completed":
      case "innovation1_reused":
        acc.done.add("run_innovation1");
        break;
      case "innovation1_skipped":
        acc.done.add("run_innovation1");
        acc.skipped.add("run_innovation1");
        break;
      case "innovation2_completed":
      case "innovation2_reused":
        acc.done.add("run_innovation2");
        break;
      case "innovation2_skipped":
        acc.done.add("run_innovation2");
        acc.skipped.add("run_innovation2");
        break;
      case "budget_stopped": {
        const target: PipelineNodeId = node ?? "run_innovation1";
        acc.stopped.add(target);
        acc.failureReasons.set(target, "预算耗尽，已停止该阶段");
        break;
      }
      case "report_rendered":
        acc.done.add("render_charts_and_report");
        break;
      default:
        if (node && name.endsWith("_reused")) {
          acc.done.add(node);
        }
        break;
    }
  }
  return acc;
}

export function computePipeline(
  events: TraceEvent[],
  detail: RunDetail | null,
  liveStatus: StreamStatusPayload | null,
): PipelineNodeStatus[] {
  const acc = accumulate(events);
  const status = liveStatus?.status ?? detail?.status ?? "UNKNOWN";
  const activeProcess = liveStatus?.active_process ?? detail?.active_process ?? false;

  const pending: PendingInterrupt | null =
    (liveStatus?.pending_interrupt as PendingInterrupt | null | undefined) ??
    detail?.pending_interrupt ??
    null;

  let waitingGate: PipelineNodeId | null = null;
  if (pending && isNodeId(pending.gate) && !acc.done.has(pending.gate)) {
    waitingGate = pending.gate;
  }

  const running = status === "RUNNING" || activeProcess;
  let runningNode: PipelineNodeId | null = null;
  if (running && waitingGate === null) {
    const ordered = PIPELINE_NODES.map((n) => n.id);
    const resolved = (id: PipelineNodeId) =>
      acc.done.has(id) ||
      acc.failed.has(id) ||
      acc.stopped.has(id) ||
      acc.skipped.has(id);
    // Prefer an explicitly active node from events.
    for (const id of ordered) {
      if (acc.active.has(id) && !resolved(id)) {
        runningNode = id;
        break;
      }
    }
    if (runningNode === null) {
      for (const id of ordered) {
        if (!resolved(id)) {
          runningNode = id;
          break;
        }
      }
    }
  }

  // If terminal failure happened without an explicit failing event, mark the
  // first unresolved node as failed so the pipeline never looks silently idle.
  if (TERMINAL_FAILURE.has(status) && acc.failed.size === 0 && acc.stopped.size === 0) {
    if (runningNode !== null) {
      acc.failed.add(runningNode);
      runningNode = null;
    } else {
      for (const node of PIPELINE_NODES) {
        if (!acc.done.has(node.id)) {
          acc.failed.add(node.id);
          acc.failureReasons.set(node.id, "运行在未完成状态下终止");
          break;
        }
      }
    }
  }

  const waitingIndex = waitingGate
    ? PIPELINE_NODES.findIndex((node) => node.id === waitingGate)
    : -1;

  return PIPELINE_NODES.map((node, index) => {
    let state: PipelineNodeState = "pending";
    let note = "";
    if (acc.failed.has(node.id)) {
      state = "failed";
      note = acc.failureReasons.get(node.id) ?? "失败";
    } else if (acc.stopped.has(node.id)) {
      state = "stopped";
      note = acc.failureReasons.get(node.id) ?? "预算停止";
    } else if (waitingGate === node.id) {
      state = "waiting";
      note = "等待人工审批";
    } else if (acc.done.has(node.id)) {
      state = acc.skipped.has(node.id) ? "skipped" : "done";
      if (acc.skipped.has(node.id)) {
        note =
          node.id === "run_innovation1" || node.id === "run_innovation2"
            ? "按所选范围跳过"
            : "无需审批，已跳过";
      } else {
        note = "已完成";
      }
    } else if (waitingIndex >= 0 && index < waitingIndex) {
      state = "done";
      note = "已完成";
    } else if (runningNode === node.id) {
      state = "running";
      note = "运行中";
    } else if (TERMINAL_SUCCESS.has(status)) {
      state = "done";
      note = "已完成";
    } else {
      state = "pending";
      note = "等待中";
    }
    return { ...node, state, note };
  });
}

const EVENT_TITLES: Record<string, string> = {
  input_ingested: "输入摄取完成",
  input_ingest_failed: "输入摄取失败",
  cipher_extraction_started: "开始抽取密码实现",
  pi_extraction_event: "Pi 提取器步骤",
  extractor_backend_fallback: "提取引擎回退至 LangChain",
  cipher_verification_attempt: "沙箱核验尝试",
  cipher_verified: "密码核验通过",
  cipher_artifact_reused: "复用已有核验产物",
  cipher_extraction_failed_node: "密码抽取失败",
  approval_extraction_not_required: "抽取门禁无需审批",
  approval_extraction_granted: "抽取门禁已放行",
  approval_extraction_rejected: "抽取门禁被拒绝",
  topology_diagnosed: "末轮拓扑诊断完成",
  topology_diagnosis_reused: "复用拓扑诊断结果",
  approval_training_not_required: "训练门禁无需审批",
  approval_training_granted: "训练门禁已放行",
  approval_training_rejected: "训练门禁被拒绝",
  input_diff_selected: "输入差分两阶段择优完成",
  innovation1_completed: "创新 1 表示训练完成",
  innovation1_reused: "复用创新 1 结果",
  innovation2_completed: "创新 2 边界与剥离完成",
  innovation2_reused: "复用创新 2 结果",
  budget_stopped: "预算耗尽停止",
  report_rendered: "图表与离线报告渲染完成",
};

export function eventTitle(event: TraceEvent): string {
  const name = typeof event.event === "string" ? event.event : "event";
  return EVENT_TITLES[name] ?? name;
}

export type EventTone = "neutral" | "success" | "warning" | "danger" | "info";

export function eventTone(event: TraceEvent): EventTone {
  const name = typeof event.event === "string" ? event.event : "";
  if (name === "cipher_verification_attempt") {
    return event.passed === true ? "success" : "warning";
  }
  if (
    name === "input_ingest_failed" ||
    name === "cipher_extraction_failed_node" ||
    name === "approval_extraction_rejected" ||
    name === "approval_training_rejected" ||
    name === "budget_stopped"
  ) {
    return "danger";
  }
  if (
    name === "input_ingested" ||
    name === "cipher_verified" ||
    name === "cipher_verified_node" ||
    name === "cipher_artifact_reused" ||
    name === "approval_extraction_granted" ||
    name === "approval_training_granted" ||
    name === "topology_diagnosed" ||
    name === "topology_diagnosis_reused" ||
    name === "innovation1_completed" ||
    name === "innovation1_reused" ||
    name === "innovation2_completed" ||
    name === "innovation2_reused" ||
    name === "report_rendered"
  ) {
    return "success";
  }
  if (
    name === "cipher_extraction_started" ||
    name === "pi_extraction_event" ||
    name === "input_diff_selected"
  ) {
    return "info";
  }
  if (name === "extractor_backend_fallback") {
    return "warning";
  }
  return "neutral";
}
