import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createAgentSession, createExtensionRuntime, ModelRuntime, SessionManager, SettingsManager, } from "@earendil-works/pi-coding-agent";
import { buildInitialUserPrompt, buildSystemPrompt } from "./prompts.js";
import { createExtractionTools, } from "./tools.js";
const RUNTIME_PROVIDER_ID = "cipher-runtime";
function mapThinkingLevel(level) {
    if (!level)
        return undefined;
    if (level === "max")
        return "xhigh";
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
            verifiedSubmission: null,
            lastVerificationErrors: [],
        };
        const customTools = createExtractionTools({
            bridge,
            maxToolCalls: Math.max(1, start.limits.max_tool_calls),
            maxVerifyAttempts: Math.max(1, start.limits.max_verify_attempts),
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
        const unsubscribe = session.subscribe((event) => {
            if (event.type === "turn_start") {
                turns += 1;
                bridge.emitEvent("turn_start", { turn: turns });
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
        bridge.emitEvent("session_started", {
            model: llm.model,
            api_type: apiType,
            thinking_level: thinkingLevel ?? "default",
            can_render_images: canRenderImages,
            tools: customTools.map((t) => t.name),
        });
        try {
            const initialPrompt = buildInitialUserPrompt(start.document, start.external_kats);
            await session.prompt(initialPrompt);
            if (!toolState.verifiedSubmission &&
                !abortedReason &&
                toolState.verifyAttempts < start.limits.max_verify_attempts) {
                bridge.emitEvent("followup_nudge", {
                    reason: "session finished without verified submission",
                });
                await session.prompt("You have not passed submit_and_verify_cipher yet. Call submit_and_verify_cipher now with your complete CipherSpecIR and Python module (fixing any remaining verification errors).");
            }
        }
        finally {
            unsubscribe();
        }
        if (abortedReason && !toolState.verifiedSubmission) {
            throw new Error(abortedReason);
        }
        if (!toolState.verifiedSubmission) {
            const lastErr = toolState.lastVerificationErrors.length > 0
                ? toolState.lastVerificationErrors.slice(0, 5).join("; ")
                : "agent finished without passing submit_and_verify_cipher";
            throw new Error(`Pi extraction did not reach verified state: ${lastErr}`);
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
