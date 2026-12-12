import { describe, expect, it } from "bun:test";
import { isEngineResponseFrame } from "../src/protocol";
import { TelemetryHub } from "../src/telemetry";

describe("prefill telemetry", () => {
  it("tracks live prefill percentage and rate from progress frames", async () => {
    const hub = new TelemetryHub();
    hub.begin("r1", { model: "m", promptTokens: 1000, maxTokens: 16 });
    await Bun.sleep(2);
    hub.progress("r1", 250, 1000);

    const view = hub.view();
    const session = view.sessions[0]!;
    expect(session.prefill_done).toBe(250);
    expect(session.prefill_total).toBe(1000);
    expect(session.prefill_tok_s).not.toBeNull();
    expect(session.prefill_tok_s!).toBeGreaterThan(0);

    hub.progress("r1", 1000, 1000);
    expect(hub.view().sessions[0]!.prefill_done).toBe(1000);
  });

  it("finalizes the prefill rate on the first decode token", async () => {
    const hub = new TelemetryHub();
    hub.begin("r2", { model: "m", promptTokens: 500, maxTokens: 16 });
    await Bun.sleep(2);
    hub.token("r2", { n: 1, prefillDone: true });

    const session = hub.view().sessions[0]!;
    expect(session.prefill_done).toBe(500);
    expect(session.prefill_tok_s).not.toBeNull();
    expect(session.ttft_ms).not.toBeNull();
  });

  it("accepts progress frames at the protocol boundary", () => {
    expect(isEngineResponseFrame({ op: "progress", req_id: "r", done: 1, total: 2 })).toBe(true);
    expect(isEngineResponseFrame({ op: "progress", req_id: "r" })).toBe(true);
    expect(isEngineResponseFrame({ op: "nope" })).toBe(false);
  });
});
