export type RunStatus =
  | "RUNNING"
  | "INTERRUPTED"
  | "SUCCEEDED"
  | "FAILED_EXTRACTION"
  | "FAILED_VERIFICATION"
  | "STOPPED_BUDGET"
  | "REJECTED_BY_USER"
  | "FAILED"
  | "INCOMPLETE"
  | "UNKNOWN"
  | (string & {});

export interface StatusMeta {
  label: string;
  tone: "success" | "running" | "interrupted" | "failed" | "neutral" | "stopped";
}

export function runStatusMeta(status: string | null | undefined): StatusMeta {
  switch (status) {
    case "SUCCEEDED":
      return { label: "已完成", tone: "success" };
    case "RUNNING":
      return { label: "运行中", tone: "running" };
    case "INTERRUPTED":
      return { label: "等待审批", tone: "interrupted" };
    case "STOPPED_BUDGET":
      return { label: "预算停止", tone: "stopped" };
    case "REJECTED_BY_USER":
      return { label: "已拒绝", tone: "failed" };
    case "FAILED_EXTRACTION":
      return { label: "抽取失败", tone: "failed" };
    case "FAILED_VERIFICATION":
      return { label: "核验失败", tone: "failed" };
    case "FAILED":
      return { label: "失败", tone: "failed" };
    case "INCOMPLETE":
      return { label: "未完成", tone: "neutral" };
    case "UNKNOWN":
      return { label: "未知", tone: "neutral" };
    default:
      return { label: status || "未知", tone: "neutral" };
  }
}

export function statusToneClass(status: string | null | undefined): string {
  return `pill pill-${runStatusMeta(status).tone}`;
}

export function gateLabel(gate: string | null | undefined): string {
  if (gate === "approval_extraction") return "抽取与验真门禁";
  if (gate === "approval_training") return "训练预算门禁";
  return gate || "人工审批";
}
