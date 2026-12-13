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

  it("stores the structured prefix/cache decision and snapshots", () => {
    const hub = new TelemetryHub();
    hub.begin("r3", { model: "m", promptTokens: 14332, maxTokens: 16 });
    hub.prefix("r3", {
      op: "prefix",
      req_id: "r3",
      prompt: 14332,
      cached: 839,
      lcp: 1,
      start: 0,
      hit: 0,
      restored: false,
      reset: true,
      snap_at: 3814,
      diverge: true,
      diverge_at: 1,
      cached_tok: 846,
      new_tok: 8678,
      snapshot_bytes: 1024,
      snapshots: [{ slot: 0, pos: 3814, system: true, pinned: false, bytes: 1024 }],
      slot_count: 2,
      budget_bytes: 2048,
    });

    const session = hub.view().sessions[0]!;
    expect(session.prefix?.reset).toBe(true);
    expect(session.prefix?.diverge_at).toBe(1);
    expect(session.prefix?.snapshots[0]?.pos).toBe(3814);
    expect(isEngineResponseFrame({ op: "prefix", req_id: "r" })).toBe(true);
  });
});
