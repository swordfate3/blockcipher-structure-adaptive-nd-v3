import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createAgentSession, createExtensionRuntime, ModelRuntime, SessionManager, SettingsManager, } from "@earendil-works/pi-coding-agent";
import { buildInitialUserPrompt, buildSystemPrompt } from "./prompts.js";
import { createExtractionTools, } from "./tools.js";
const RUNTIME_PROVIDER_ID = "cipher-runtime";
function sanitizeDiagText(text, secret) {
    let out = text ?? "";
    if (secret) {
        out = out.split(secret).join("[REDACTED]");
    }
    out = out.replace(/\bsk-[A-Za-z0-9_-]{8,}\b/g, "[REDACTED]");
    out = out.replace(/\bBearer\s+\S+/gi, "Bearer [REDACTED]");
    return out.slice(0, 800);
}
function summarizeAgentEnd(messages, secret) {
    const roles = {};
    let assistantMessages = 0;
    let assistantTextChars = 0;
    let lastAssistantTextChars = 0;
    let toolCallsInMessages = 0;
    const toolNames = [];
    let lastStopReason = null;
    let lastErrorMessage = null;
    let reasoningChars = 0;
    for (const raw of messages) {
        if (!raw || typeof raw !== "object")
            continue;
        const msg = raw;
        const role = typeof msg.role === "string" ? msg.role : "unknown";
        roles[role] = (roles[role] ?? 0) + 1;
        if (role === "assistant") {
            assistantMessages += 1;
            const content = Array.isArray(msg.content) ? msg.content : [];
            let textLen = 0;
            for (const rawBlock of content) {
                if (!rawBlock || typeof rawBlock !== "object")
                    continue;
                const block = rawBlock;
                if (block.type === "text" && typeof block.text === "string") {
                    textLen += block.text.length;
                }
                else if (block.type === "thinking" || block.type === "reasoning") {
                    const think = typeof block.thinking === "string"
                        ? block.thinking
                        : typeof block.text === "string"
                            ? block.text
                            : "";
                    reasoningChars += think.length;
                }
                else if (block.type === "toolCall") {
                    toolCallsInMessages += 1;
                    const name = typeof block.name === "string"
                        ? block.name
                        : block.function && typeof block.function === "object"
                            ? block.function.name
                            : undefined;
                    if (typeof name === "string")
                        toolNames.push(name);
                }
            }
            assistantTextChars += textLen;
            lastAssistantTextChars = textLen;
            if (typeof msg.stopReason === "string") {
                lastStopReason = msg.stopReason;
            }
            if (typeof msg.errorMessage === "string" && msg.errorMessage.trim()) {
                lastErrorMessage = sanitizeDiagText(msg.errorMessage, secret);
            }
        }
    }
    return {
        roles,
        assistant_messages: assistantMessages,
        assistant_text_chars: assistantTextChars,
        last_assistant_text_chars: lastAssistantTextChars,
        reasoning_chars: reasoningChars,
        tool_calls_in_messages: toolCallsInMessages,
        recent_tool_names: toolNames.slice(-10),
        last_stop_reason: lastStopReason,
        last_error_message: lastErrorMessage,
    };
}
function mapThinkingLevel(level) {
    if (!level)
        return undefined;
    return level;
}
export async function runPiExtractionSession(start, bridge) {
    const startedAt = Date.now();
    const tempRoot = fs.mkdtempSync(path.join(os.tmpdir(), "cipher-pi-ext-"));
    const workDir = path.join(tempRoot, "work");
    const agentDir = path.join(tempRoot, "agent");
    fs.mkdirSync(workDir, { recursive: true });
    fs.mkdirSync(agentDir, { recursive: true });
    const llm = start.llm;
    const apiType = llm.api_type === "openai-responses"
        ? "openai-responses"
        : "openai-completions";
    const thinkingLevel = mapThinkingLevel(llm.thinking_level);
    const reasoning = Boolean(thinkingLevel && thinkingLevel !== "off");
    const canRenderImages = Boolean(start.document.can_render_images && (llm.supports_vision ?? true));
    const contextWindow = llm.context_window ?? 128_000;
    const maxTokens = llm.max_tokens ?? 16_384;
    const modelRuntime = await ModelRuntime.create({
        authPath: path.join(agentDir, "auth.json"),
        modelsPath: null,
        refreshOnCreate: false,
        allowModelNetwork: false,
    });
    let sessionDispose = null;
    let timer = null;
    try {
        modelRuntime.registerProvider(RUNTIME_PROVIDER_ID, {
            name: "Cipher Agent Runtime",
            baseUrl: llm.base_url,
            api: apiType,
            models: [
                {
                    type: "chat",
                    id: llm.model,
                    name: llm.model,
                    api: apiType,
                    reasoning,
                    // Explicitly declare every level, including xhigh/max, so Pi's
                    // clampThinkingLevel preserves explicit high levels instead of
                    // silently clamping them to "high".
                    thinkingLevelMap: {
                        off: "none",
                        minimal: "minimal",
                        low: "low",
                        medium: "medium",
                        high: "high",
                        xhigh: "xhigh",
                        max: "max",
                    },
                    input: canRenderImages ? ["text", "image"] : ["text"],
                    contextWindow,
                    maxTokens,
                    cost: {
                        input: 0,
                        output: 0,
                        cacheRead: 0,
                        cacheWrite: 0,
                    },
                    ...(typeof llm.temperature === "number"
                        ? { samplingParams: { temperature: llm.temperature } }
                        : {}),
                },
            ],
        });
        await modelRuntime.setRuntimeApiKey(RUNTIME_PROVIDER_ID, llm.api_key);
        const model = modelRuntime.getModel(RUNTIME_PROVIDER_ID, llm.model);
        if (!model) {
            throw new Error(`failed to register runtime model '${llm.model}' in Pi ModelRuntime`);
        }
        const systemPrompt = buildSystemPrompt();
        const resourceLoader = {
            getExtensions: () => ({
                extensions: [],
                errors: [],
                runtime: createExtensionRuntime(),
            }),
            getSkills: () => ({ skills: [], diagnostics: [] }),
            getPrompts: () => ({ prompts: [], diagnostics: [] }),
            getThemes: () => ({ themes: [], diagnostics: [] }),
            getAgentsFiles: () => ({ agentsFiles: [] }),
            getSystemPrompt: () => systemPrompt,
            getSystemPromptSource: () => undefined,
            getAppendSystemPrompt: () => [],
            getAppendSystemPromptSources: () => [],
            extendResources: () => { },
            reload: async () => { },
        };
        const settingsManager = SettingsManager.inMemory({
            compaction: { enabled: true },
            retry: { enabled: true, maxRetries: 2 },
        });
        const toolState = {
            toolCalls: 0,
            explorationCalls: 0,
            verifyAttempts: 0,
            probesBeforeSubmit: 0,
            verifiedSubmission: null,
            lastVerificationErrors: [],
        };
        const customTools = createExtractionTools({
            bridge,
            maxToolCalls: Math.max(1, start.limits.max_tool_calls),
            maxVerifyAttempts: Math.max(1, start.limits.max_verify_attempts),
            maxProbesBeforeSubmit: 2,
            canRenderImages,
            state: toolState,
        });
        const { session } = await createAgentSession({
            cwd: workDir,
            agentDir,
            modelRuntime,
            model,
            ...(thinkingLevel ? { thinkingLevel } : {}),
            noTools: "builtin",
            customTools,
            resourceLoader,
            sessionManager: SessionManager.inMemory(workDir),
            settingsManager,
        });
        sessionDispose = () => session.dispose();
        let turns = 0;
        let abortedReason = null;
        let lastActivityAt = Date.now();
        let inPrompt = false;
        let stallAborted = false;
        let stallRecoveries = 0;
        let lastTerminalStopReason = null;
        let lastTerminalErrorMessage = null;
        let lastStopReason = null;
        let lengthRecoveries = 0;
        const maxLengthRecoveries = 2;
        const thinkingDowngrade = {
            max: "xhigh",
            xhigh: "high",
            high: "medium",
            medium: "low",
            low: "minimal",
        };
        const maxStallRecoveries = 2;
        const idleStallMs = Math.min(120_000, Math.max(45_000, Math.round(start.limits.timeout_sec * 1000 * 0.2)));
        const triggerAbort = (reason) => {
            if (abortedReason)
                return;
            abortedReason = reason;
            void session.abort();
        };
        bridge.onAbort((reason) => {
            triggerAbort(reason);
        });
        const timeoutMs = Math.max(10_000, Math.round(start.limits.timeout_sec * 1000));
        timer = setTimeout(() => {
            triggerAbort(`Pi extraction timed out after ${start.limits.timeout_sec}s`);
        }, timeoutMs);
        const stallWatcher = setInterval(() => {
            if (!inPrompt ||
                abortedReason ||
                toolState.verifiedSubmission ||
                stallAborted) {
                return;
            }
            const idleMs = Date.now() - lastActivityAt;
            if (idleMs >= idleStallMs) {
                stallAborted = true;
                bridge.emitEvent("turn_stall_abort", {
                    turn: turns,
                    idle_sec: Math.round(idleMs / 1000),
                    recovery: stallRecoveries + 1,
                });
                void session.abort();
            }
        }, 5_000);
        const unsubscribe = session.subscribe((event) => {
            lastActivityAt = Date.now();
            if (event.type === "turn_start") {
                turns += 1;
                bridge.emitEvent("turn_start", { turn: turns });
            }
            else if (event.type === "agent_end") {
                const summary = summarizeAgentEnd(event.messages ?? [], llm.api_key);
                if (typeof summary.last_stop_reason === "string" && summary.last_stop_reason) {
                    lastStopReason = summary.last_stop_reason;
                }
                bridge.emitEvent("agent_end_diagnostics", {
                    turn: turns,
                    will_retry: event.willRetry,
                    tool_state_calls: toolState.toolCalls,
                    verify_attempts: toolState.verifyAttempts,
                    ...summary,
                });
            }
            else if (event.type === "message_end") {
                const summary = summarizeAgentEnd([event.message], llm.api_key);
                if (typeof summary.last_stop_reason === "string" && summary.last_stop_reason) {
                    lastStopReason = summary.last_stop_reason;
                }
                if (typeof summary.last_stop_reason === "string" &&
                    summary.last_stop_reason !== "stop") {
                    lastTerminalStopReason = summary.last_stop_reason;
                    lastTerminalErrorMessage =
                        typeof summary.last_error_message === "string"
                            ? summary.last_error_message
                            : null;
                    bridge.emitEvent("assistant_message_end", {
                        turn: turns,
                        attempt_tool_calls: toolState.toolCalls,
                        verify_attempts: toolState.verifyAttempts,
                        ...summary,
                    });
                }
            }
            else if (event.type === "compaction_start") {
                bridge.emitEvent("compaction", { stage: "start" });
            }
            else if (event.type === "auto_retry_start") {
                bridge.emitEvent("retry", {
                    attempt: event.attempt,
                    max_attempts: event.maxAttempts,
                    delay_ms: event.delayMs,
                });
            }
        });
        const runPromptOnce = async (text) => {
            let currentPrompt = text;
            while (!abortedReason && !toolState.verifiedSubmission) {
                stallAborted = false;
                lastActivityAt = Date.now();
                lastStopReason = null;
                inPrompt = true;
                try {
                    await session.prompt(currentPrompt);
                }
                finally {
                    inPrompt = false;
                }
                if (toolState.verifiedSubmission || abortedReason) {
                    break;
                }
                if (stallAborted) {
                    stallRecoveries += 1;
                    if (stallRecoveries > maxStallRecoveries) {
                        throw new Error(`upstream LLM stalled ${stallRecoveries} times (> ${Math.round(idleStallMs / 1000)}s idle per turn)`);
                    }
                    currentPrompt =
                        "The previous model response stalled on the upstream server and was reset. Continue immediately from the information you already read and call `submit_and_verify_cipher` as soon as your implementation is ready.";
                    continue;
                }
                break;
            }
        };
        const runPromptWithStallRecovery = async (text) => {
            let currentPrompt = text;
            while (true) {
                await runPromptOnce(currentPrompt);
                if (toolState.verifiedSubmission ||
                    abortedReason ||
                    lastStopReason !== "length" ||
                    lengthRecoveries >= maxLengthRecoveries) {
                    break;
                }
                lengthRecoveries += 1;
                const previousLevel = String(session.thinkingLevel ?? "off");
                const nextLevel = thinkingDowngrade[previousLevel] ?? "minimal";
                try {
                    session.setThinkingLevel(nextLevel);
                }
                catch {
                    // Ignore thinking level transition errors and keep recovering.
                }
                bridge.emitEvent("length_recovery", {
                    turn: turns,
                    recovery: lengthRecoveries,
                    previous_thinking_level: previousLevel,
                    next_thinking_level: String(session.thinkingLevel ?? nextLevel),
                });
                currentPrompt =
                    "Your previous response stopped at the output length limit (stopReason=length). Keep ALL internal reasoning under 150 words from now on. Immediately call `read_document_pages` (to read candidate test-vector/spec pages) or `submit_and_verify_cipher` right now with your complete spec and python_source.";
            }
        };
        const effectiveThinkingLevel = session.thinkingLevel;
        const requestedThinkingLevel = thinkingLevel ?? "default";
        bridge.emitEvent("session_started", {
            model: llm.model,
            api_type: apiType,
            thinking_level: effectiveThinkingLevel,
            requested_thinking_level: requestedThinkingLevel,
            thinking_level_clamped: Boolean(thinkingLevel) &&
                thinkingLevel !== effectiveThinkingLevel,
            can_render_images: canRenderImages,
            idle_stall_sec: Math.round(idleStallMs / 1000),
            tools: customTools.map((t) => t.name),
        });
        try {
            const initialPrompt = buildInitialUserPrompt(start.document, start.external_kats);
            await runPromptWithStallRecovery(initialPrompt);
            for (let nudge = 1; nudge <= 2; nudge += 1) {
                if (toolState.verifiedSubmission ||
                    abortedReason ||
                    toolState.verifyAttempts >= start.limits.max_verify_attempts) {
                    break;
                }
                bridge.emitEvent("followup_nudge", {
                    nudge,
                    reason: "session finished without verified submission",
                });
                await runPromptWithStallRecovery(nudge === 1
                    ? "You have not passed submit_and_verify_cipher yet. Do NOT reply with code in plain text — call the tool `submit_and_verify_cipher` directly with `spec` (JSON object) and `python_source` (complete raw Python code), fixing any remaining errors."
                    : "Final reminder: call `submit_and_verify_cipher` now with your complete `spec` and `python_source` so deterministic sandbox verification can run.");
            }
        }
        finally {
            clearInterval(stallWatcher);
            unsubscribe();
        }
        if (abortedReason && !toolState.verifiedSubmission) {
            throw new Error(abortedReason);
        }
        if (!toolState.verifiedSubmission) {
            const lastErr = toolState.lastVerificationErrors.length > 0
                ? toolState.lastVerificationErrors.slice(0, 5).join("; ")
                : "agent finished without passing submit_and_verify_cipher";
            const terminalDiag = lastTerminalStopReason &&
                lastTerminalStopReason !== "toolUse" &&
                lastTerminalStopReason !== "stop"
                ? ` (last_stop_reason=${lastTerminalStopReason}${lastTerminalErrorMessage
                    ? `, last_error_message=${lastTerminalErrorMessage}`
                    : ""})`
                : "";
            throw new Error(`Pi extraction did not reach verified state: ${lastErr}${terminalDiag}`);
        }
        const elapsedSec = Math.max(0, (Date.now() - startedAt) / 1000);
        return {
            submission: toolState.verifiedSubmission,
            stats: {
                turns,
                tool_calls: toolState.toolCalls,
                verify_attempts: toolState.verifyAttempts,
                elapsed_sec: Number(elapsedSec.toFixed(3)),
            },
        };
    }
    finally {
        if (timer)
            clearTimeout(timer);
        if (sessionDispose) {
            try {
                sessionDispose();
            }
            catch {
                // Ignore cleanup errors
            }
        }
        try {
            await modelRuntime.dispose();
        }
        catch {
            // Ignore cleanup errors
        }
        try {
            fs.rmSync(tempRoot, { recursive: true, force: true });
        }
        catch {
            // Ignore cleanup errors
        }
    }
}
