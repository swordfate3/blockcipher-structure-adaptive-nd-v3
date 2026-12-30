import readline from "node:readline";
export class NdjsonBridge {
    rl;
    pending = new Map();
    startResolver = null;
    startRejecter = null;
    startMessage = null;
    abortHandler = null;
    closed = false;
    reqSeq = 0;
    constructor() {
        this.rl = readline.createInterface({
            input: process.stdin,
            crlfDelay: Infinity,
        });
        this.rl.on("line", (line) => {
            const trimmed = line.trim();
            if (!trimmed)
                return;
            let parsed;
            try {
                parsed = JSON.parse(trimmed);
            }
            catch (err) {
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
    handleMessage(msg) {
        if (msg.type === "start") {
            if (this.startResolver) {
                const resolve = this.startResolver;
                this.startResolver = null;
                this.startRejecter = null;
                resolve(msg);
            }
            else {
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
    onAbort(handler) {
        this.abortHandler = handler;
    }
    waitForStart() {
        if (this.startMessage) {
            const msg = this.startMessage;
            this.startMessage = null;
            return Promise.resolve(msg);
        }
        if (this.closed) {
            return Promise.reject(new Error("stdin already closed before start"));
        }
        return new Promise((resolve, reject) => {
            this.startResolver = resolve;
            this.startRejecter = reject;
        });
    }
    send(payload) {
        if (this.closed)
            return;
        process.stdout.write(`${JSON.stringify(payload)}\n`);
    }
    emitEvent(kind, data = {}) {
        this.send({
            type: "event",
            kind,
            ...data,
        });
    }
    emitDone(submission, stats) {
        this.send({
            type: "done",
            submission,
            stats,
        });
    }
    emitError(message, details) {
        this.send({
            type: "error",
            message,
            ...(details ? { details } : {}),
        });
    }
    requestTool(tool, args, signal) {
        if (this.closed) {
            return Promise.reject(new Error("bridge closed"));
        }
        if (signal?.aborted) {
            return Promise.reject(new Error("tool request aborted"));
        }
        const id = `req_${++this.reqSeq}`;
        return new Promise((resolve, reject) => {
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
                    if (signal)
                        signal.removeEventListener("abort", onAbort);
                    resolve(msg);
                },
                reject: (err) => {
                    if (signal)
                        signal.removeEventListener("abort", onAbort);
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
    close() {
        this.closed = true;
        this.rl.close();
    }
}
