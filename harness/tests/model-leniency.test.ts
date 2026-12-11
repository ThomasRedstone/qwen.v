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
    ...extra,
  });
  CLEANUPS.push(() => gateway.stop());
  return gateway;
}

function chat(gateway: Gateway, model: string): Promise<Response> {
  return fetch(`${gateway.url}/v1/chat/completions`, {
    method: "POST",
    headers: { ...AUTH, "content-type": "application/json" },
    body: JSON.stringify({
      model,
      messages: [{ role: "user", content: "hi" }],
      stream: false,
      enable_thinking: false,
    }),
  });
}

describe("single-model id leniency", () => {
  it("accepts a client display-name model id by default", async () => {
    const gateway = await startGateway();
    const response = await chat(gateway, "qwen4 35B");
    expect(response.status).toBe(200);
    const body = (await response.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(body.choices[0]!.message.content).toBe("ok");
  });

  it("returns 404 model_not_found when enforcement is enabled", async () => {
    const gateway = await startGateway({ enforceModel: true });
    const response = await chat(gateway, "qwen4 35B");
    expect(response.status).toBe(404);
    const body = (await response.json()) as { error: { code: string } };
    expect(body.error.code).toBe("model_not_found");
  });
});
