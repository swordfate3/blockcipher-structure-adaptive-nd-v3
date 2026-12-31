import readline from "node:readline";

export type WireApiType = "openai-completions" | "openai-responses";
export type WireThinkingLevel =
  | "off"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh"
  | "max";

export interface StartLLMConfig {
  base_url: string;
  api_key: string;
  model: string;
  api_type: WireApiType;
  thinking_level?: WireThinkingLevel | null;
  context_window?: number | null;
  max_tokens?: number | null;
  temperature?: number | null;
  supports_vision?: boolean;
}

export interface DocumentMeta {
  source_name: string;
  source_kind: "pdf" | "python" | "c_cpp" | "text";
  page_count: number;
  text_chars: number;
  ocr_used: boolean;
  can_render_images: boolean;
  page_index?: string;
  recommended_pages?: number[];
  test_vector_pages?: number[];
  has_test_vectors_hint?: boolean;
  preview_text: string;
}

export interface ExternalKatVector {
  plaintext_hex: string;
  key_hex: string;
  ciphertext_hex: string;
  rounds: number;
}

export interface StartLimits {
  max_tool_calls: number;
  max_verify_attempts: number;
  timeout_sec: number;
}

export interface StartMessage {
  type: "start";
  document: DocumentMeta;
  external_kats: ExternalKatVector[];
  llm: StartLLMConfig;
  limits: StartLimits;
}

export interface ToolResponseContentText {
  type: "text";
  text: string;
}

export interface ToolResponseContentImage {
  type: "image";
  data: string;
  mimeType: string;
}

export type ToolResponseContentBlock =
  | ToolResponseContentText
  | ToolResponseContentImage;

export interface ToolResponseMessage {
  type: "tool_response";
  id: string;
  ok: boolean;
  content: ToolResponseContentBlock[];
  details?: Record<string, unknown>;
  error?: string;
}

export interface AbortMessage {
  type: "abort";
  reason?: string;
}

export type IncomingMessage = StartMessage | ToolResponseMessage | AbortMessage;

export interface VerifiedSubmission {
  spec: Record<string, unknown>;
  python_source: string;
  extraction_notes: string;
  code_sha256: string;
  kat_status: string;
}

export interface ExtractionStats {
  turns: number;
  tool_calls: number;
  verify_attempts: number;
  elapsed_sec: number;
}

interface PendingToolCall {
  resolve: (msg: ToolResponseMessage) => void;
  reject: (err: Error) => void;
}

export class NdjsonBridge {
  private readonly rl: readline.Interface;
  private readonly pending = new Map<string, PendingToolCall>();
  private startResolver: ((msg: StartMessage) => void) | null = null;
  private startRejecter: ((err: Error) => void) | null = null;
  private startMessage: StartMessage | null = null;
  private abortHandler: ((reason: string) => void) | null = null;
  private closed = false;
  private reqSeq = 0;

  constructor() {
    this.rl = readline.createInterface({
      input: process.stdin,
      crlfDelay: Infinity,
    });

    this.rl.on("line", (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      let parsed: IncomingMessage;
      try {
        parsed = JSON.parse(trimmed) as IncomingMessage;
      } catch (err) {
        this.emitError(`invalid JSON on stdin: ${String(err)}`);
        return;
      }
      this.handleMessage(parsed);
    });

    this.rl.on("close", () => {
      this.closed = true;
      const err = new Error("stdin closed unexpectedly");
      if (this.startRejecter) {
        const reject = this.startRejecter;
        this.startResolver = null;
        this.startRejecter = null;
        reject(err);
      }
      for (const [, entry] of this.pending) {
        entry.reject(err);
      }
      this.pending.clear();
    });
  }

  private handleMessage(msg: IncomingMessage): void {
    if (msg.type === "start") {
      if (this.startResolver) {
        const resolve = this.startResolver;
        this.startResolver = null;
        this.startRejecter = null;
        resolve(msg);
      } else {
        this.startMessage = msg;
      }
      return;
    }

    if (msg.type === "tool_response") {
      const entry = this.pending.get(msg.id);
      if (entry) {
        this.pending.delete(msg.id);
        entry.resolve(msg);
      }
      return;
    }

    if (msg.type === "abort") {
      if (this.abortHandler) {
        this.abortHandler(msg.reason || "aborted by host");
      }
    }
  }

  onAbort(handler: (reason: string) => void): void {
    this.abortHandler = handler;
  }

  waitForStart(): Promise<StartMessage> {
    if (this.startMessage) {
      const msg = this.startMessage;
      this.startMessage = null;
      return Promise.resolve(msg);
    }
    if (this.closed) {
      return Promise.reject(new Error("stdin already closed before start"));
    }
    return new Promise<StartMessage>((resolve, reject) => {
      this.startResolver = resolve;
      this.startRejecter = reject;
    });
  }

  send(payload: Record<string, unknown>): void {
    if (this.closed) return;
    process.stdout.write(`${JSON.stringify(payload)}\n`);
  }

  emitEvent(kind: string, data: Record<string, unknown> = {}): void {
    this.send({
      type: "event",
      kind,
      ...data,
    });
  }

  emitDone(submission: VerifiedSubmission, stats: ExtractionStats): void {
    this.send({
      type: "done",
      submission,
      stats,
    });
  }

  emitError(message: string, details?: Record<string, unknown>): void {
    this.send({
      type: "error",
      message,
      ...(details ? { details } : {}),
    });
  }

  requestTool(
    tool: string,
    args: Record<string, unknown>,
    signal?: AbortSignal,
  ): Promise<ToolResponseMessage> {
    if (this.closed) {
      return Promise.reject(new Error("bridge closed"));
    }
    if (signal?.aborted) {
      return Promise.reject(new Error("tool request aborted"));
    }

    const id = `req_${++this.reqSeq}`;
    return new Promise<ToolResponseMessage>((resolve, reject) => {
      const onAbort = () => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error("tool request aborted"));
        }
      };
      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }
      this.pending.set(id, {
        resolve: (msg) => {
          if (signal) signal.removeEventListener("abort", onAbort);
          resolve(msg);
        },
        reject: (err) => {
          if (signal) signal.removeEventListener("abort", onAbort);
          reject(err);
        },
      });
      this.send({
        type: "tool_request",
        id,
        tool,
        args,
      });
    });
  }

  close(): void {
    this.closed = true;
    this.rl.close();
  }
}
