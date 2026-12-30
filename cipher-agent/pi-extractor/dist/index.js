import { NdjsonBridge } from "./protocol.js";
import { runPiExtractionSession } from "./session.js";
async function main() {
    const bridge = new NdjsonBridge();
    try {
        const start = await bridge.waitForStart();
        const { submission, stats } = await runPiExtractionSession(start, bridge);
        bridge.emitDone(submission, stats);
        bridge.close();
    }
    catch (err) {
        const message = err instanceof Error ? err.message : String(err || "unknown error");
        bridge.emitError(message);
        bridge.close();
        process.exitCode = 1;
    }
}
void main();
