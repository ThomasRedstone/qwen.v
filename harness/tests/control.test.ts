import { afterEach, describe, expect, it } from "bun:test";
import { createGateway, type Gateway, type GatewayConfig } from "../src/server";
import type { EngineControl, EngineStatus } from "../src/engine-supervisor";
import { FakeEngine } from "./helpers/mock-engine";

const AUTH = { authorization: "Bearer secret" };
const CLEANUPS: Array<() => Promise<void> | void> = [];

afterEach(async () => {
  while (CLEANUPS.length > 0) await CLEANUPS.pop()!();
});

function fakeControl(): { control: EngineControl; calls: string[]; cores: Array<string | undefined> } {
  const calls: string[] = [];
  const cores: Array<string | undefined> = [];
  let state: EngineStatus = {
    supported: true,
    state: "stopped",
    pid: null,
    ready: false,
    ctx: null,
    started_at: null,
    uptime_s: null,
    socket: "/tmp/test.sock",
    error: null,
    last_line: null,
    log: [],
  };
  const start = async (core?: string): Promise<EngineStatus> => {
    calls.push("start");
    cores.push(core);
    state = {
      ...state,
      state: "running",
      pid: 4242,
      ready: true,
      ctx: 32768,
      last_line: "READY uds=/tmp/test.sock",
      log: ["arena: ctx=32768 kv=Q8_0", "READY uds=/tmp/test.sock"],
    };
    return state;
  };
  const stop = async (): Promise<EngineStatus> => {
    calls.push("stop");
    state = {
      ...state,
      state: "stopped",
      pid: null,
      ready: false,
      ctx: null,
      log: [...state.log, "stopped"],
    };
    return state;
  };
  const control: EngineControl = {
    start,
    stop,
    restart: async (core?: string) => {
      calls.push("restart");
      await stop();
      return await start(core);
    },
    status: () => state,
    dispose: async () => {
      calls.push("dispose");
    },
  };
  return { control, calls, cores };
}

async function startGateway(extra: Partial<GatewayConfig>): Promise<Gateway> {
  const gateway = await createGateway({
    engine: new FakeEngine(),
    port: 0,
    apiKey: "secret",
    hw: null,
    hwMetrics: false,
    ...extra,
  });
  CLEANUPS.push(() => gateway.stop());
  return gateway;
}

describe("engine control plane", () => {
  it("reports status and starts/stops via HTTP", async () => {
    const { control, calls } = fakeControl();
    const gateway = await startGateway({ control });

    let response = await fetch(`${gateway.url}/control/engine`, { headers: AUTH });
    let body = (await response.json()) as Record<string, unknown>;
    expect(body["supported"]).toBe(true);
    expect(body["state"]).toBe("stopped");

    response = await fetch(`${gateway.url}/control/engine/start`, {
      method: "POST",
      headers: AUTH,
    });
    body = (await response.json()) as Record<string, unknown>;
    expect(body["ok"]).toBe(true);
    expect(body["state"]).toBe("running");
    expect(body["ctx"]).toBe(32768);

    response = await fetch(`${gateway.url}/control/engine/stop`, {
      method: "POST",
      headers: AUTH,
    });
    body = (await response.json()) as Record<string, unknown>;
    expect(body["state"]).toBe("stopped");
    expect(calls).toEqual(["start", "stop"]);
  });

  it("selects the engine artifact from the start body", async () => {
    const { control, cores } = fakeControl();
    const gateway = await startGateway({ control });
    const response = await fetch(`${gateway.url}/control/engine/start`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ core: "/tmp/model.gguf" }),
    });
    expect(response.status).toBe(200);
    expect(cores).toEqual(["/tmp/model.gguf"]);
  });

  it("selects the engine artifact from the restart body", async () => {
    const { control, cores } = fakeControl();
    const gateway = await startGateway({ control });
    const response = await fetch(`${gateway.url}/control/engine/restart`, {
      method: "POST",
      headers: { ...AUTH, "content-type": "application/json" },
      body: JSON.stringify({ core: "/tmp/model.gguf" }),
    });
    expect(response.status).toBe(200);
    expect(cores).toEqual(["/tmp/model.gguf"]);
  });

  it("requires auth on the control plane", async () => {
    const { control } = fakeControl();
    const gateway = await startGateway({ control });
    const response = await fetch(`${gateway.url}/control/engine`);
    expect(response.status).toBe(401);
  });

  it("reports unsupported and refuses to start when disabled", async () => {
    const gateway = await startGateway({ control: false });
    const status = await fetch(`${gateway.url}/control/engine`, { headers: AUTH });
    expect(((await status.json()) as { supported: boolean }).supported).toBe(false);

    const start = await fetch(`${gateway.url}/control/engine/start`, {
      method: "POST",
      headers: AUTH,
    });
    expect(start.status).toBe(404);
  });
});
