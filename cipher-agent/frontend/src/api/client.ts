import type {
  BudgetPolicy,
  CancelResponse,
  CheckInput,
  CheckResponse,
  CreateRunInput,
  CreateRunResponse,
  HealthResponse,
  LLMModelsRequest,
  LLMModelsResponse,
  LLMTestRequest,
  LLMTestResponse,
  LogsResponse,
  ReportResponse,
  ResumeAction,
  ResumeResponse,
  RunDetail,
  RunSummary,
  StreamStatusPayload,
  TraceEvent,
  WebLLMOptions,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(message: string, status: number, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

function formatDetail(detail: unknown): string {
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === "object") {
          const record = item as Record<string, unknown>;
          const loc = Array.isArray(record.loc) ? record.loc.join(".") : "";
          const msg = typeof record.msg === "string" ? record.msg : JSON.stringify(item);
          return loc ? `${loc}: ${msg}` : msg;
        }
        return String(item);
      })
      .join("；");
  }
  if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }
  return "";
}

async function parseError(response: Response): Promise<ApiError> {
  let detail: unknown = null;
  let text = "";
  try {
    text = await response.text();
  } catch {
    text = "";
  }
  if (text) {
    try {
      const parsed: unknown = JSON.parse(text);
      if (parsed && typeof parsed === "object" && "detail" in parsed) {
        detail = (parsed as { detail: unknown }).detail;
      } else {
        detail = parsed;
      }
    } catch {
      detail = text;
    }
  }
  const formatted = formatDetail(detail);
  const message = formatted
    ? `HTTP ${response.status} · ${formatted}`
    : `HTTP ${response.status} ${response.statusText || "请求失败"}`;
  return new ApiError(message, response.status, detail);
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, {
      cache: "no-store",
      ...init,
      headers: {
        Accept: "application/json",
        ...(init?.headers ?? {}),
      },
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new ApiError(`无法连接后端服务：${message}`, 0, null);
  }
  if (!response.ok) {
    throw await parseError(response);
  }
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError("后端返回了无法解析的 JSON 响应", response.status, null);
  }
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/v1/health");
}

export function fetchPresets(): Promise<Record<string, BudgetPolicy>> {
  return requestJson<Record<string, BudgetPolicy>>("/api/v1/presets");
}

export function fetchRuns(): Promise<RunSummary[]> {
  return requestJson<RunSummary[]>("/api/v1/runs");
}

export function fetchRun(runId: string, attempt?: string | null): Promise<RunDetail> {
  const query = attempt ? `?attempt=${encodeURIComponent(attempt)}` : "";
  return requestJson<RunDetail>(`/api/v1/runs/${encodeURIComponent(runId)}${query}`);
}

export function fetchRunEvents(runId: string): Promise<TraceEvent[]> {
  return requestJson<TraceEvent[]>(
    `/api/v1/runs/${encodeURIComponent(runId)}/events`,
  );
}

export function fetchRemoteLlmModels(
  input: LLMModelsRequest,
): Promise<LLMModelsResponse> {
  return requestJson<LLMModelsResponse>("/api/v1/llm/models", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
}

export function testLlmConnection(
  input: LLMTestRequest,
): Promise<LLMTestResponse> {
  return requestJson<LLMTestResponse>("/api/v1/llm/test", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
}

export function postCheck(input: CheckInput): Promise<CheckResponse> {
  const form = new FormData();
  form.append("input_file", input.inputFile, input.inputFile.name);
  form.append("budget_json", input.budgetJson);
  form.append("use_pi_ds_flash", input.usePiDsFlash ? "true" : "false");
  if (input.llmConfigJson) {
    form.append("llm_config_json", input.llmConfigJson);
  }
  return requestJson<CheckResponse>("/api/v1/check", {
    method: "POST",
    body: form,
  });
}

export const runCheck = postCheck;

export function createRun(input: CreateRunInput): Promise<CreateRunResponse> {
  const form = new FormData();
  form.append("input_file", input.inputFile, input.inputFile.name);
  if (input.katFile) {
    form.append("kat_file", input.katFile, input.katFile.name);
  }
  form.append("run_id", input.runId);
  form.append("budget_json", input.budgetJson);
  if (input.rounds !== null) {
    form.append("rounds", String(input.rounds));
  }
  if (input.inputDiff !== null && input.inputDiff !== "") {
    form.append("input_diff", input.inputDiff);
  }
  form.append("auto_approve", input.autoApprove ? "true" : "false");
  form.append("use_pi_ds_flash", input.usePiDsFlash ? "true" : "false");
  if (input.llmConfigJson) {
    form.append("llm_config_json", input.llmConfigJson);
  }
  return requestJson<CreateRunResponse>("/api/v1/runs", {
    method: "POST",
    body: form,
  });
}

export function postResume(
  runId: string,
  action: ResumeAction,
  llmExtra?: { usePiDsFlash?: boolean; llmConfig?: WebLLMOptions | null },
): Promise<ResumeResponse> {
  const payload: Record<string, unknown> = { action };
  if (llmExtra?.usePiDsFlash !== undefined) {
    payload.use_pi_ds_flash = llmExtra.usePiDsFlash;
  }
  if (llmExtra?.llmConfig && Object.keys(llmExtra.llmConfig).length > 0) {
    payload.llm_config = llmExtra.llmConfig;
  }
  return requestJson<ResumeResponse>(
    `/api/v1/runs/${encodeURIComponent(runId)}/resume`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}

export function cancelRun(runId: string): Promise<CancelResponse> {
  return requestJson<CancelResponse>(
    `/api/v1/runs/${encodeURIComponent(runId)}/cancel`,
    { method: "POST" },
  );
}

export function fetchRunLogs(runId: string, tail = 200): Promise<LogsResponse> {
  return requestJson<LogsResponse>(
    `/api/v1/runs/${encodeURIComponent(runId)}/logs?tail=${encodeURIComponent(String(tail))}`,
  );
}

export function postReport(runId: string): Promise<ReportResponse> {
  return requestJson<ReportResponse>(
    `/api/v1/runs/${encodeURIComponent(runId)}/report`,
    { method: "POST" },
  );
}

export function artifactUrl(runId: string, relPath: string): string {
  const encodedPath = relPath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
  return `/api/v1/runs/${encodeURIComponent(runId)}/artifacts/${encodedPath}`;
}

export function runStreamUrl(runId: string): string {
  return `/api/v1/runs/${encodeURIComponent(runId)}/stream`;
}

export type RunStreamHandlers = {
  onEvent: (event: TraceEvent) => void;
  onStatus: (status: StreamStatusPayload) => void;
  onHeartbeat?: (timestamp: string) => void;
  onOpen?: () => void;
  onError?: () => void;
};

export function openRunStream(
  runId: string,
  handlers: RunStreamHandlers,
): EventSource {
  const source = new EventSource(runStreamUrl(runId));
  source.addEventListener("open", () => handlers.onOpen?.());
  source.addEventListener("event", (raw) => {
    try {
      const parsed = JSON.parse((raw as MessageEvent<string>).data) as TraceEvent;
      if (parsed && typeof parsed === "object") {
        handlers.onEvent(parsed);
      }
    } catch {
      // Ignore malformed SSE payloads; backend already filters JSONL lines.
    }
  });
  source.addEventListener("status", (raw) => {
    try {
      const parsed = JSON.parse(
        (raw as MessageEvent<string>).data,
      ) as StreamStatusPayload;
      if (parsed && typeof parsed === "object") {
        handlers.onStatus(parsed);
      }
    } catch {
      // Ignore malformed status frames.
    }
  });
  source.addEventListener("heartbeat", (raw) => {
    try {
      const parsed = JSON.parse((raw as MessageEvent<string>).data) as {
        timestamp?: string;
      };
      handlers.onHeartbeat?.(parsed.timestamp ?? "");
    } catch {
      handlers.onHeartbeat?.("");
    }
  });
  source.addEventListener("error", () => handlers.onError?.());
  return source;
}
