import { afterEach, describe, expect, it } from "bun:test";
import { createGateway, type Gateway, type GatewayConfig } from "../src/server";
import { FakeEngine } from "./helpers/mock-engine";

const AUTH = { authorization: "Bearer secret" };
const CLEANUPS: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  while (CLEANUPS.length > 0) await CLEANUPS.pop()!();
});

async function startGateway(extra: Partial<GatewayConfig> = {}): Promise<Gateway> {
  const gateway = await createGateway({
    engine: new FakeEngine(),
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

async function postJson(url: string, body: unknown): Promise<Response> {
  return await fetch(url, {
    method: "POST",
    headers: { ...AUTH, "content-type": "application/json" },
    body: JSON.stringify(body),
  });
}

interface DebugPayload {
  enabled: boolean;
  entries: Array<{
    seq: number;
    method: string;
    path: string;
    query: string;
    status: number;
    request_headers: Record<string, string>;
    request_body: string;
    response_body: string;
    error: string | null;
  }>;
}

describe("GET /v1 index", () => {
  it("answers the base URL instead of a 404", async () => {
    const gateway = await startGateway();
    const response = await fetch(`${gateway.url}/v1`, { headers: AUTH });
    expect(response.status).toBe(200);
    const body = (await response.json()) as {
      object: string;
      model: string;
      endpoints: Record<string, string>;
    };
    expect(body.object).toBe("api");
    expect(body.model).toBe("qwen4-test");
    expect(body.endpoints["chat_completions"]).toBe("/v1/chat/completions");
  });

  it("serves a single model by id and rejects unknown ids", async () => {
    const gateway = await startGateway();
    const ok = await fetch(`${gateway.url}/v1/models/qwen4-test`, { headers: AUTH });
    expect(ok.status).toBe(200);
    expect(((await ok.json()) as { id: string }).id).toBe("qwen4-test");

    const missing = await fetch(`${gateway.url}/v1/models/not-a-model`, { headers: AUTH });
    expect(missing.status).toBe(404);
    expect(((await missing.json()) as { error: { code: string } }).error.code).toBe(
      "model_not_found",
    );
  });
});

describe("debug request log", () => {
  it("is disabled by default and captures nothing", async () => {
    const gateway = await startGateway();
    const response = await fetch(`${gateway.url}/debug/requests`, { headers: AUTH });
    const body = (await response.json()) as DebugPayload;
    expect(body.enabled).toBe(false);
    expect(body.entries).toHaveLength(0);
  });

  it("captures the raw request body and redacts auth when enabled", async () => {
    const gateway = await startGateway();
    const enabled = await postJson(`${gateway.url}/debug/enable`, { enabled: true });
    expect(((await enabled.json()) as { enabled: boolean }).enabled).toBe(true);

    const chatBody = {
      model: "qwen4-test",
      messages: [{ role: "user", content: "hello debug" }],
      stream: false,
    };
    const chat = await postJson(`${gateway.url}/v1/chat/completions`, chatBody);
    expect(chat.status).toBe(200);

    const response = await fetch(`${gateway.url}/debug/requests`, { headers: AUTH });
    const body = (await response.json()) as DebugPayload;
    expect(body.enabled).toBe(true);

    const entry = body.entries.find((item) => item.path === "/v1/chat/completions");
    expect(entry).toBeDefined();
    expect(entry!.status).toBe(200);
    expect(entry!.request_body).toContain('"model":"qwen4-test"');
    expect(entry!.request_body).toContain("hello debug");
    expect(entry!.request_headers["authorization"]).toBe("***");
    expect(entry!.error).toBeNull();
  });

  it("does not record its own polling and clears on request", async () => {
    const gateway = await startGateway();
    await postJson(`${gateway.url}/debug/enable`, { enabled: true });
    await postJson(`${gateway.url}/v1/chat/completions`, {
      model: "qwen4-test",
      messages: [{ role: "user", content: "one" }],
    });

    const first = (await (
      await fetch(`${gateway.url}/debug/requests`, { headers: AUTH })
    ).json()) as DebugPayload;
    const count = first.entries.length;
    expect(count).toBeGreaterThan(0);
    expect(first.entries.every((entry) => !entry.path.startsWith("/debug/"))).toBe(true);

    // Polling /debug/requests must not grow the log (no feedback loop).
    const second = (await (
      await fetch(`${gateway.url}/debug/requests`, { headers: AUTH })
    ).json()) as DebugPayload;
    expect(second.entries.length).toBe(count);

    await postJson(`${gateway.url}/debug/clear`, {});
    const cleared = (await (
      await fetch(`${gateway.url}/debug/requests`, { headers: AUTH })
    ).json()) as DebugPayload;
    expect(cleared.entries).toHaveLength(0);
  });

  it("redacts credentials in the query string", async () => {
    const gateway = await startGateway({ debug: true });
    await fetch(`${gateway.url}/v1?token=supersecret`, { headers: AUTH });
    const body = (await (
      await fetch(`${gateway.url}/debug/requests`, { headers: AUTH })
    ).json()) as DebugPayload;
    const entry = body.entries.find((item) => item.path === "/v1");
    expect(entry).toBeDefined();
    expect(entry!.query).toContain("token=***");
    expect(entry!.query).not.toContain("supersecret");
  });

  it("surfaces the debug panel in the HUD", async () => {
    const gateway = await startGateway({ debug: true });
    const html = await (await fetch(`${gateway.url}/hud`, { headers: AUTH })).text();
    expect(html).toContain('id="debugLog"');
    expect(html).toContain('id="debugToggle"');
    expect(html).toContain("/debug/requests");
  });
});
