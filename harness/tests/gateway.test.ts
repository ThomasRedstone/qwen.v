import { afterEach, describe, expect, it } from "bun:test";
import { createGateway, type Gateway, type GatewayConfig } from "../src/server";
import { collectDelta, FakeEngine, parseSse, toolCallFrom } from "./helpers/mock-engine";

const AUTH = { authorization: "Bearer secret" };
const CLEANUPS: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  while (CLEANUPS.length > 0) await CLEANUPS.pop()!();
});

async function startGateway(engine: FakeEngine, extra: Partial<GatewayConfig> = {}): Promise<Gateway> {
  const gateway = await createGateway({
    engine,
    port: 0,
    apiKey: "secret",
    hw: null,
    hwMetrics: false,
    telemetryIntervalMs: 50,
    ...extra,
  });
  CLEANUPS.push(() => gateway.stop());
  return gateway;
}

function chatBody(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    model: "qwen4-test",
    messages: [{ role: "user", content: "hi" }],
    stream: true,
    ...overrides,
  };
}

async function postChat(
  gateway: Gateway,
  body: Record<string, unknown>,
  init: RequestInit = {},
): Promise<Response> {
  return await fetch(`${gateway.url}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", ...AUTH },
    body: JSON.stringify(body),
    ...init,
  });
}

const TOOL_XML = [
  "<tool_call>",
  "<function=bash>",
  "<parameter=command>",
  "cat /etc/hosts",
  "</parameter>",
  "<parameter=timeout>",
  "30",
  "</parameter>",
  "<parameter=json>",
  "false",
  "</parameter>",
  "</function>",
  "</tool_call>",
].join("\n");

const BASH_TOOL = {
  type: "function",
  function: {
    name: "bash",
    parameters: {
      type: "object",
      properties: {
        command: { type: "string" },
        timeout: { type: "integer" },
        json: { type: "boolean" },
      },
    },
  },
};

// ---------------------------------------------------------------------------
// T11 — HTTP surface
// ---------------------------------------------------------------------------
describe("T11 OpenAI-compatible HTTP surface", () => {
  it("serves /v1/models and enforces the bearer token", async () => {
    const engine = new FakeEngine();
    const gateway = await startGateway(engine);

    const unauthorized = await fetch(`${gateway.url}/v1/models`);
    expect(unauthorized.status).toBe(401);

    const response = await fetch(`${gateway.url}/v1/models`, { headers: AUTH });
    expect(response.status).toBe(200);
    const body = (await response.json()) as {
      object: string;
      data: Array<{ id: string; context_window: number; quantization: string }>;
    };
    expect(body.object).toBe("list");
    expect(body.data[0]?.id).toBe("qwen4-test");
    expect(body.data[0]?.context_window).toBe(8192);
    expect(body.data[0]?.quantization).toBe("Q4_0");
  });

  it("streams reasoning, content and tool calls as OpenAI SSE chunks", async () => {
    const engine = new FakeEngine((reqId, _params, handlers) => {
      handlers.onToken?.({
        op: "tok",
        req_id: reqId,
        text: "reasoning",
        is_prefill_done: true,
        kv_used: 128,
        kv_hit_pct: 62.5,
      });
      handlers.onToken?.({ op: "tok", req_id: reqId, text: "</think>Hello", is_prefill_done: true });
      handlers.onToken?.({ op: "tok", req_id: reqId, text: TOOL_XML, is_prefill_done: true });
      handlers.onDone?.({
        op: "done",
        req_id: reqId,
        reason: "stop",
        tokens: 3,
        prompt_tokens: 11,
      });
    });
    const gateway = await startGateway(engine);

    const response = await postChat(gateway, chatBody({ tools: [BASH_TOOL] }));
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("text/event-stream");
    const { frames, done } = parseSse(await response.text());

    expect(done).toBe(true);
    expect(collectDelta(frames, "reasoning_content")).toBe("reasoning");
    expect(collectDelta(frames, "content")).toBe("Hello");

    const tool = toolCallFrom(frames);
    expect(tool).not.toBeNull();
    expect(tool!.name).toBe("bash");
    expect(JSON.parse(tool!.arguments)).toEqual({
      command: "cat /etc/hosts",
      timeout: 30,
      json: false,
    });
    expect(tool!.id.startsWith("call_")).toBe(true);

    const finish = frames.find(
      (frame) =>
        (frame["choices"] as Array<Record<string, unknown>> | undefined)?.[0]?.["finish_reason"] ===
        "tool_calls",
    );
    expect(finish).toBeDefined();

    const view = gateway.hub.view();
    expect(view.totals.requests).toBe(1);
    expect(view.last?.tokens).toBe(3);
  });

  it("reverses prompt escapes in streamed content", async () => {
    const tokenizer = {
      encode: (text: string) => Array.from(text, (_, index) => index),
      decode: () => "",
      addedTokens: ["<|image_pad|>"],
    };
    const engine = new FakeEngine((reqId, _params, handlers) => {
      handlers.onToken?.({
        op: "tok",
        req_id: reqId,
        text: "</think>A <\u200c|image_pad|> B",
        is_prefill_done: true,
      });
      handlers.onDone?.({ op: "done", req_id: reqId, reason: "stop", tokens: 1, prompt_tokens: 1 });
    });
    const gateway = await startGateway(engine, { tokenizer });
    const response = await postChat(gateway, chatBody());
    const { frames } = parseSse(await response.text());
    expect(collectDelta(frames, "content")).toBe("A <|image_pad|> B");
  });

  it("reverses prompt escapes in buffered content and tool arguments", async () => {
    const tokenizer = {
      encode: (text: string) => Array.from(text, (_, index) => index),
      decode: () => "",
      addedTokens: ["<|image_pad|>"],
    };
    const escapedTool = [
      "<tool_call>",
      "<function=bash>",
      "<parameter=command>",
      "echo <\u200c|image_pad|>",
      "</parameter>",
      "</function>",
      "</tool_call>",
    ].join("\n");
    const engine = new FakeEngine((reqId, _params, handlers) => {
      handlers.onToken?.({
        op: "tok",
        req_id: reqId,
        text: "</think>A <\u200c|image_pad|> B",
        is_prefill_done: true,
      });
      handlers.onToken?.({ op: "tok", req_id: reqId, text: escapedTool, is_prefill_done: true });
      handlers.onDone?.({ op: "done", req_id: reqId, reason: "stop", tokens: 1, prompt_tokens: 1 });
    });
    const gateway = await startGateway(engine, { tokenizer });
    const response = await postChat(gateway, chatBody({ stream: false, tools: [BASH_TOOL] }));
    const body = (await response.json()) as {
      choices: Array<{
        message: {
          content: string;
          tool_calls?: Array<{ function: { arguments: string } }>;
        };
      }>;
    };
    expect(body.choices[0]?.message.content).toBe("A <|image_pad|> B");
    const tool = body.choices[0]?.message.tool_calls?.[0];
    expect(tool).toBeDefined();
    expect(JSON.parse(tool!.function.arguments)).toEqual({ command: "echo <|image_pad|>" });
  });

  it("exposes structured prefix/cache telemetry", async () => {
    const engine = new FakeEngine((reqId, _params, handlers) => {
      handlers.onPrefix?.({
        op: "prefix",
        req_id: reqId,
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
      handlers.onToken?.({ op: "tok", req_id: reqId, text: "x", is_prefill_done: true });
      handlers.onDone?.({ op: "done", req_id: reqId, reason: "stop", tokens: 1 });
    });
    const gateway = await startGateway(engine);
    const response = await postChat(gateway, chatBody());
    expect(response.status).toBe(200);
    await response.text();

    const session = gateway.hub.view().last;
    expect(session?.prefix?.reset).toBe(true);
    expect(session?.prefix?.diverge_at).toBe(1);
    expect(session?.prefix?.snapshots[0]?.pos).toBe(3814);
  });

  it("returns a non-streaming completion with usage", async () => {
    const engine = new FakeEngine((reqId, _params, handlers) => {
      handlers.onToken?.({
        op: "tok",
        req_id: reqId,
        text: "</think>done",
        is_prefill_done: true,
      });
      handlers.onDone?.({
        op: "done",
        req_id: reqId,
        reason: "stop",
        tokens: 1,
        prompt_tokens: 7,
      });
    });
    const gateway = await startGateway(engine);

    const response = await postChat(gateway, chatBody({ stream: false }));
    expect(response.status).toBe(200);
    const body = (await response.json()) as {
      object: string;
      choices: Array<{
        message: {
          role: string;
          content: string | null;
          reasoning_content?: string;
          tool_calls?: Array<{ function: { name: string; arguments: string } }>;
        };
        finish_reason: string;
      }>;
      usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
    };
    expect(body.object).toBe("chat.completion");
    expect(body.choices[0]?.message.content).toBe("done");
    expect(body.choices[0]?.message.reasoning_content).toBeUndefined();
    expect(body.choices[0]?.finish_reason).toBe("stop");
    expect(body.usage).toEqual({ prompt_tokens: 7, completion_tokens: 1, total_tokens: 8 });
  });

  it("honours the engine's think markers from meta", async () => {
    const engine = new FakeEngine(
      (reqId, _params, handlers) => {
        handlers.onToken?.({
          op: "tok",
          req_id: reqId,
          text: "reason</reasoning>answer",
          is_prefill_done: true,
        });
        handlers.onDone?.({ op: "done", req_id: reqId, reason: "stop", tokens: 1 });
      },
      { think_open: "<think>", think_close: "</reasoning>" },
    );
    const gateway = await startGateway(engine);
    const response = await postChat(gateway, chatBody());
    const { frames } = parseSse(await response.text());
    expect(collectDelta(frames, "reasoning_content")).toBe("reason");
    expect(collectDelta(frames, "content")).toBe("answer");
  });

  it("sends exact prompt_ids when a tokenizer is configured", async () => {
    const engine = new FakeEngine();
    const gateway = await startGateway(engine, {
      tokenizer: { encode: () => [11, 22, 33], decode: () => "" },
    });
    const response = await postChat(gateway, chatBody());
    await response.text();
    expect(engine.requests[0]?.params.prompt_ids).toEqual([11, 22, 33]);
  });

  it("sends snapshot_at for the system/tools prefix", async () => {
    const engine = new FakeEngine();
    const gateway = await startGateway(engine, {
      tokenizer: {
        encode: (text: string) => Array.from({ length: text.length }, (_, i) => i + 1),
        decode: () => "",
      },
    });
    const response = await postChat(
      gateway,
      chatBody({
        messages: [
          { role: "system", content: "S" },
          { role: "user", content: "U" },
        ],
      }),
    );
    await response.text();
    expect(engine.requests[0]?.params.snapshot_at).toBe(
      "<|im_start|>system\nS<|im_end|>\n".length,
    );
    expect(engine.requests[0]?.params.prompt_ids?.length).toBeGreaterThan(
      engine.requests[0]?.params.snapshot_at ?? 0,
    );
  });

  it("maps an oversized prompt to HTTP 413", async () => {
    const engine = new FakeEngine();
    const gateway = await startGateway(engine);
    const response = await postChat(
      gateway,
      chatBody({
        messages: [{ role: "user", content: "x".repeat(40_000) }],
        max_tokens: 2048,
      }),
    );
    expect(response.status).toBe(413);
    const body = (await response.json()) as { error: { code: string } };
    expect(body.error.code).toBe("context_length_exceeded");
  });

  it("maps a malformed model-emitted tool call to HTTP 422", async () => {
    const engine = new FakeEngine((reqId, _params, handlers) => {
      handlers.onToken?.({
        op: "tok",
        req_id: reqId,
        text: "<tool_call><function=weather><parameter=meta>{x:1}</parameter></function></tool_call>",
        is_prefill_done: true,
      });
      handlers.onDone?.({ op: "done", req_id: reqId, reason: "stop", tokens: 1 });
    });
    const gateway = await startGateway(engine);
    const response = await postChat(
      gateway,
      chatBody({
        stream: false,
        tools: [
          {
            type: "function",
            function: {
              name: "weather",
              parameters: {
                type: "object",
                properties: { meta: { type: "object" } },
              },
            },
          },
        ],
      }),
    );
    expect(response.status).toBe(422);
    const body = (await response.json()) as { error: { code: string } };
    expect(body.error.code).toBe("tool_parse_error");
  });

  it("enforces the configured body cap", async () => {
    const engine = new FakeEngine();
    const gateway = await startGateway(engine, { maxBodyBytes: 64 });
    const response = await postChat(gateway, chatBody({ messages: [{ role: "user", content: "x".repeat(200) }] }));
    expect(response.status).toBe(413);
    const body = (await response.json()) as { error: { code: string } };
    expect(body.error.code).toBe("request_too_large");
  });

  it("cancels the engine when the client aborts the SSE stream", async () => {
    const engine = new FakeEngine((reqId, _params, handlers) => {
      handlers.onToken?.({
        op: "tok",
        req_id: reqId,
        text: "partial",
        is_prefill_done: true,
      });
      // Intentionally never completes.
    });
    const gateway = await startGateway(engine);
    const controller = new AbortController();
    const response = await postChat(gateway, chatBody(), { signal: controller.signal });
    const reader = response.body!.getReader();
    await reader.read(); // first SSE chunk
    controller.abort();
    await Bun.sleep(100);
    expect(engine.cancels.length).toBeGreaterThan(0);
  });

  it("serves health and returns 503 when the engine socket is missing", async () => {
    const gateway = await createGateway({
      engineSocket: `/tmp/qwen4-missing-${crypto.randomUUID()}.sock`,
      port: 0,
      hw: null,
      hwMetrics: false,
      engineReadyTimeoutMs: 150,
    });
    CLEANUPS.push(() => gateway.stop());

    const health = await fetch(`${gateway.url}/healthz`);
    expect(health.status).toBe(200);
    const healthBody = (await health.json()) as { engine: { connected: boolean } };
    expect(healthBody.engine.connected).toBe(false);

    const response = await postChat(gateway, chatBody());
    expect(response.status).toBe(503);
    const body = (await response.json()) as { error: { code: string } };
    expect(body.error.code).toBe("engine_unavailable");
  });
});

// ---------------------------------------------------------------------------
// T12 — HUD and telemetry websocket
// ---------------------------------------------------------------------------
describe("T12 HUD + telemetry websocket", () => {
  it("serves the single-file HUD", async () => {
    const gateway = await startGateway(new FakeEngine());
    const response = await fetch(`${gateway.url}/hud`, { headers: AUTH });
    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain("text/html");
    const html = await response.text();
    expect(html).toContain("QWEN4");
    expect(html).toContain('id="spark"');
    expect(html).toContain("data-phase=\"PREFILL\"");
    expect(html).toContain("Pipeline");
    expect(html).toContain('id="segHit"');
    expect(html).toContain('id="eta"');
    // Two-view redesign: F1 dashboard + F2 KV workspace with reciprocal cards.
    expect(html).toContain('id="viewF1"');
    expect(html).toContain('id="viewF2"');
    expect(html).toContain('id="kvSummaryCard"');
    expect(html).toContain('id="sesGroups"');
    expect(html).toContain('id="polRetention"');
  });

  it("exposes idle-only snapshot control over /control/cache", async () => {
    const engine = new FakeEngine();
    engine.cacheResult = {
      op: "cache_state",
      cmd_id: "",
      ok: true,
      error: "",
      action: "state",
      snapshots: [{ slot: 0, pos: 3814, system: true, pinned: true, bytes: 1024 }],
      snapshot_count: 1,
      slot_count: 2,
      budget_bytes: 2048,
      live_pos: 3814,
      cached: 3814,
      disk_snapshots: [],
      disk_count: 0,
      disk_bytes: 0,
      disk_budget_bytes: 0,
      disk_ttl_secs: 0,
      disk_high_water_pct: 90,
      disk_low_water_pct: 80,
      disk_dir: "",
    };
    const gateway = await startGateway(engine);

    const get = await fetch(`${gateway.url}/control/cache`, { headers: AUTH });
    expect(get.status).toBe(200);
    const state = (await get.json()) as {
      snapshot_count: number;
      snapshots: Array<{ pinned: boolean }>;
    };
    expect(state.snapshot_count).toBe(1);
    expect(state.snapshots[0]?.pinned).toBe(true);

    const pin = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "pin", slot: 0 }),
    });
    expect(pin.status).toBe(200);
    expect(engine.cacheCalls[engine.cacheCalls.length - 1]).toEqual({ action: "pin", slot: 0 });

    const load = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "load", id: "turn-64-1a2b3c4d" }),
    });
    expect(load.status).toBe(200);
    expect(engine.cacheCalls[engine.cacheCalls.length - 1]).toEqual({
      action: "load",
      id: "turn-64-1a2b3c4d",
    });

    const purge = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "purge" }),
    });
    expect(purge.status).toBe(200);
    expect(engine.cacheCalls[engine.cacheCalls.length - 1]).toEqual({ action: "purge" });

    const prune = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "prune" }),
    });
    expect(prune.status).toBe(200);
    expect(engine.cacheCalls[engine.cacheCalls.length - 1]).toEqual({ action: "prune" });

    const policy = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "policy", budget_mb: 4096, ttl_h: 24, high_water_pct: 85 }),
    });
    expect(policy.status).toBe(200);
    expect(engine.cacheCalls[engine.cacheCalls.length - 1]).toEqual({
      action: "policy",
      budget_mb: 4096,
      ttl_h: 24,
      high_water_pct: 85,
    });

    const badPolicy = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "policy", budget_mb: -1 }),
    });
    expect(badPolicy.status).toBe(400);

    const bad = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "nope" }),
    });
    expect(bad.status).toBe(400);
  });

  it("rejects snapshot control while a request is active", async () => {
    let release: (() => void) | undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const engine = new FakeEngine(async (reqId, _params, handlers) => {
      await gate;
      handlers.onToken?.({ op: "tok", req_id: reqId, text: "ok", is_prefill_done: true });
      handlers.onDone?.({ op: "done", req_id: reqId, reason: "stop", tokens: 1 });
    });
    const gateway = await startGateway(engine);
    const chat = postChat(gateway, chatBody({ stream: false }));
    await Bun.sleep(20);
    const res = await fetch(`${gateway.url}/control/cache`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ action: "state" }),
    });
    expect(res.status).toBe(409);
    release?.();
    await (await chat).text();
  });

  it("streams merged telemetry frames at ~10 Hz and reflects requests", async () => {
    const engine = new FakeEngine();
    const gateway = await startGateway(engine);
    const wsUrl = `${gateway.url.replace(/^http/, "ws")}/ws/telemetry?token=secret`;
    const socket = new WebSocket(wsUrl);
    CLEANUPS.push(() => socket.close());

    const frames: Array<Record<string, unknown>> = [];
    interface Waiter {
      predicate: (frame: Record<string, unknown>) => boolean;
      resolve: (frame: Record<string, unknown>) => void;
      reject: (error: Error) => void;
      timer: ReturnType<typeof setTimeout>;
    }
    const waiters = new Set<Waiter>();

    socket.addEventListener("message", (event) => {
      const frame = JSON.parse(String(event.data)) as Record<string, unknown>;
      frames.push(frame);
      for (const waiter of [...waiters]) {
        if (waiter.predicate(frame)) {
          clearTimeout(waiter.timer);
          waiters.delete(waiter);
          waiter.resolve(frame);
        }
      }
    });
    socket.addEventListener("error", () => {
      for (const waiter of [...waiters]) {
        clearTimeout(waiter.timer);
        waiter.reject(new Error("websocket error"));
      }
      waiters.clear();
    });

    const waitFor = (
      predicate: (frame: Record<string, unknown>) => boolean,
      timeoutMs = 1500,
    ): Promise<Record<string, unknown>> => {
      const existing = frames.find(predicate);
      if (existing !== undefined) return Promise.resolve(existing);
      return new Promise((resolve, reject) => {
        const waiter: Waiter = {
          predicate,
          resolve,
          reject,
          timer: setTimeout(() => {
            waiters.delete(waiter);
            reject(new Error("telemetry timeout"));
          }, timeoutMs),
        };
        waiters.add(waiter);
      });
    };

    const first = await waitFor(() => true);
    const engineInfo = first["engine"] as Record<string, unknown>;
    expect(engineInfo["model_id"]).toBe("qwen4-test");
    expect(Array.isArray(first["spark"])).toBe(true);

    const response = await postChat(gateway, chatBody());
    await response.text();

    const withRequest = await waitFor((frame) => {
      const totals = frame["totals"] as Record<string, unknown> | undefined;
      return Number(totals?.["requests"] ?? 0) >= 1;
    });
    const totals = withRequest["totals"] as Record<string, number>;
    expect(totals["requests"]).toBeGreaterThanOrEqual(1);

    // Seeding via GET /control/cache must flow into the telemetry frame so the
    // HUD can render KV state even when the engine only reports on demand.
    await fetch(`${gateway.url}/control/cache`, { headers: AUTH });
    const withCache = await waitFor((frame) => frame["cache"] !== null && frame["cache"] !== undefined);
    const cache = withCache["cache"] as Record<string, unknown>;
    expect(cache["op"]).toBe("cache_state");
    expect(cache["disk_high_water_pct"]).toBe(90);

    const before = frames.length;
    await Bun.sleep(250);
    expect(frames.length).toBeGreaterThan(before + 1);
  });
});
