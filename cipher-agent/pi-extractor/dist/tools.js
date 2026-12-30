import { Type } from "typebox";
function toPiContent(blocks) {
    const out = [];
    for (const block of blocks) {
        if (block.type === "text") {
            out.push({ type: "text", text: block.text });
        }
        else if (block.type === "image") {
            out.push({
                type: "image",
                data: block.data,
                mimeType: block.mimeType,
            });
        }
    }
    if (out.length === 0) {
        out.push({ type: "text", text: "(empty tool response)" });
    }
    return out;
}
export function createExtractionTools(options) {
    const { bridge, maxToolCalls, maxVerifyAttempts, canRenderImages, state, onVerified, } = options;
    async function invokeHostTool(toolName, args, signal) {
        const isSubmit = toolName === "submit_and_verify_cipher";
        if (isSubmit) {
            if (state.verifyAttempts >= maxVerifyAttempts) {
                return {
                    content: [
                        {
                            type: "text",
                            text: `ERROR: verification attempt budget exceeded (${state.verifyAttempts}/${maxVerifyAttempts}). Stop calling tools now.`,
                        },
                    ],
                    details: { ok: false, budget_exceeded: true },
                };
            }
            state.verifyAttempts += 1;
        }
        else {
            if (state.explorationCalls >= maxToolCalls) {
                return {
                    content: [
                        {
                            type: "text",
                            text: `EXPLORATION_BUDGET_REACHED (${state.explorationCalls}/${maxToolCalls}). You MUST call submit_and_verify_cipher now with your best complete CipherSpecIR and python_source.`,
                        },
                    ],
                    details: { ok: false, exploration_budget_reached: true },
                };
            }
            state.explorationCalls += 1;
        }
        state.toolCalls += 1;
        const eventDetail = {
            tool: toolName,
            tool_call_index: state.toolCalls,
            exploration_calls: state.explorationCalls,
            max_tool_calls: maxToolCalls,
            verify_attempts: state.verifyAttempts,
            max_verify_attempts: maxVerifyAttempts,
        };
        if (toolName === "search_document" && typeof args.query === "string") {
            eventDetail.query = args.query.slice(0, 80);
        }
        else if (toolName === "read_document_pages") {
            eventDetail.start_page = args.start_page;
            if (args.end_page !== undefined)
                eventDetail.end_page = args.end_page;
        }
        else if (toolName === "render_pdf_page_image") {
            eventDetail.page = args.page;
        }
        bridge.emitEvent("tool_call", eventDetail);
        const resp = await bridge.requestTool(toolName, args, signal);
        if (!resp.ok) {
            const errText = resp.error || `tool ${toolName} failed`;
            return {
                content: [{ type: "text", text: `ERROR: ${errText}` }],
                details: { ok: false, ...(resp.details ?? {}) },
            };
        }
        if (isSubmit && resp.details) {
            const passed = Boolean(resp.details.passed);
            if (passed && resp.details.submission) {
                state.verifiedSubmission = resp.details
                    .submission;
                state.lastVerificationErrors = [];
                onVerified?.();
            }
            else if (Array.isArray(resp.details.errors)) {
                state.lastVerificationErrors = resp.details.errors.map(String);
            }
        }
        const content = toPiContent(resp.content);
        if (!isSubmit) {
            const remaining = Math.max(0, maxToolCalls - state.explorationCalls);
            const remainingVerify = Math.max(0, maxVerifyAttempts - state.verifyAttempts);
            const nudge = remaining <= 3
                ? ` [Budget warning: only ${remaining} exploration call(s) left; call submit_and_verify_cipher soon (remaining submissions: ${remainingVerify}).]`
                : ` [Budget: exploration ${state.explorationCalls}/${maxToolCalls}, remaining submissions: ${remainingVerify}]`;
            content.push({ type: "text", text: nudge });
        }
        return {
            content,
            details: resp.details ?? {},
        };
    }
    const searchTool = {
        name: "search_document",
        label: "Search Document",
        description: "Search the input paper or source file by keyword or regex (case-insensitive) and return matching page/line snippets.",
        parameters: Type.Object({
            query: Type.String({
                description: "Keyword or regex to search for (e.g. 'test vector', 'S-box', 'key schedule', 'round constant').",
            }),
            regex: Type.Optional(Type.Boolean({
                description: "Set true to interpret query as a Python regular expression.",
            })),
            max_hits: Type.Optional(Type.Integer({
                minimum: 1,
                maximum: 30,
                description: "Maximum number of matches to return (default 12).",
            })),
        }),
        execute: async (_id, params, signal) => invokeHostTool("search_document", params, signal),
    };
    const readPagesTool = {
        name: "read_document_pages",
        label: "Read Document Pages",
        description: "Read exact page range from a PDF (1-indexed inclusive) or line range from a source/text file.",
        parameters: Type.Object({
            start_page: Type.Integer({
                minimum: 1,
                description: "1-indexed start page (PDF) or start line (source file).",
            }),
            end_page: Type.Optional(Type.Integer({
                minimum: 1,
                description: "1-indexed inclusive end page (PDF) or end line (source file). Defaults to start_page (or +120 lines for source files).",
            })),
        }),
        execute: async (_id, params, signal) => invokeHostTool("read_document_pages", params, signal),
    };
    const probeTool = {
        name: "probe_cipher_python",
        label: "Probe Cipher Python",
        description: "Run a short pure-Python diagnostic snippet inside the AST-checked numeric sandbox (allowed imports: math, numpy, typing, dataclasses, functools, itertools) to test S-box bijectivity, endianness, round constants, or single-round forward/inverse consistency. Print results to stdout.",
        parameters: Type.Object({
            code: Type.String({
                description: "Pure Python diagnostic snippet to execute in the isolated numeric sandbox.",
            }),
        }),
        execute: async (_id, params, signal) => invokeHostTool("probe_cipher_python", params, signal),
    };
    const submitTool = {
        name: "submit_and_verify_cipher",
        label: "Submit And Verify Cipher",
        description: "Submit the complete CipherSpecIR object and self-contained Python module for deterministic AST, roundtrip, KAT, and avalanche verification. Returns VERIFIED=true on pass or exact diagnostics on failure.",
        parameters: Type.Object({
            spec: Type.Record(Type.String(), Type.Unknown(), {
                description: "Complete CipherSpecIR JSON object.",
            }),
            python_source: Type.String({
                description: "Complete self-contained Python 3.12 cipher module implementing expand_key, encrypt_round, encrypt_blocks, decrypt_blocks.",
            }),
            extraction_notes: Type.Optional(Type.String({
                description: "Brief notes on conventions, bit-order conversions, or KAT sources.",
            })),
        }),
        execute: async (_id, params, signal) => invokeHostTool("submit_and_verify_cipher", params, signal),
    };
    const tools = [
        searchTool,
        readPagesTool,
        probeTool,
        submitTool,
    ];
    if (canRenderImages) {
        const renderPageTool = {
            name: "render_pdf_page_image",
            label: "Render PDF Page Image",
            description: "Render a specific PDF page (1-indexed) to a compact PNG image ONLY when a critical S-box table, bit diagram, or formula is unreadable in text (max 2 pages per run).",
            parameters: Type.Object({
                page: Type.Integer({
                    minimum: 1,
                    description: "1-indexed PDF page number to render.",
                }),
                dpi: Type.Optional(Type.Integer({
                    minimum: 96,
                    maximum: 180,
                    description: "Render DPI (default 110).",
                })),
            }),
            execute: async (_id, params, signal) => invokeHostTool("render_pdf_page_image", params, signal),
        };
        tools.splice(2, 0, renderPageTool);
    }
    return tools;
}
