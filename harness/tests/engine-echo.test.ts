import { afterEach, describe, expect, it } from "bun:test";
import { existsSync, unlinkSync } from "node:fs";
import { EngineClient } from "../src/engine-client";

const SERVE_ENGINE = new URL("../../bin/qwen4_serve", import.meta.url).pathname;
const GATE_ENGINE = new URL("../../bin/qwen4_gp107", import.meta.url).pathname;
const TOKENIZER = new URL("../../build/tokenizer.bin", import.meta.url).pathname;

const ENGINE = (await Bun.file(SERVE_ENGINE).exists()) ? SERVE_ENGINE : GATE_ENGINE;
const engineAvailable = (await Bun.file(ENGINE).exists()) && (await Bun.file(TOKENIZER).exists());

const cleanups: Array<() => Promise<void> | void> = [];
afterEach(async () => {
  while (cleanups.length > 0) await cleanups.pop()!();
});

describe("cross-language UDS echo", () => {
  it.skipIf(!engineAvailable)("runs the V bridge, detokenizer and Bun client end-to-end", async () => {
    const socket = `/tmp/qwen4-echo-${crypto.randomUUID()}.sock`;
    const proc = Bun.spawn({
      cmd: [ENGINE, "--uds-echo", socket, TOKENIZER],
      stdout: "pipe",
      stderr: "pipe",
    });
    cleanups.push(async () => {
      proc.kill();
      await proc.exited;
      try {
        unlinkSync(socket);
      } catch {
        // already gone
      }
    });

    let client: EngineClient | null = null;
    for (let attempt = 0; attempt < 100; attempt++) {
      if (existsSync(socket)) {
        try {
          client = new EngineClient({ path: socket, autoReconnect: false });
          await client.connect();
          break;
        } catch {
          client = null;
        }
      }
      await Bun.sleep(20);
    }
    expect(client).not.toBeNull();
    cleanups.push(() => client!.close());

    const meta = await client!.waitForReady(2000);
    expect(meta.model_id).toBe("qwen4-echo");
    expect(meta.think_open).toBe("<think>");
    expect(meta.think_close).toBe("</think>");

    const tokens: string[] = [];
    let done = false;
    let error: string | null = null;
    client!.generate(
      "echo-1",
      {
        prompt: "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        prompt_ids: [248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198],
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        max_tokens: 8,
        stop: ["<|im_end|>"],
        preserve_thinking: true,
      },
      {
        onToken: (frame) => tokens.push(frame.text),
        onDone: () => {
          done = true;
        },
        onError: (frame) => {
          error = frame.message;
        },
      },
    );

    for (let attempt = 0; attempt < 100 && !done && error === null; attempt++) {
      await Bun.sleep(20);
    }
    expect(error).toBeNull();
    expect(done).toBe(true);
    expect(tokens.join("")).toBe("Hello, world!");
  });

  it.skipIf(!engineAvailable)("writes a >256 KiB generate frame without stalling", async () => {
    const socket = `/tmp/qwen4-echo-${crypto.randomUUID()}.sock`;
    const proc = Bun.spawn({
      cmd: [ENGINE, "--uds-echo", socket, TOKENIZER],
      stdout: "pipe",
      stderr: "pipe",
    });
    cleanups.push(async () => {
      proc.kill();
      await proc.exited;
      try {
        unlinkSync(socket);
      } catch {
        // already gone
      }
    });

    let client: EngineClient | null = null;
    for (let attempt = 0; attempt < 100; attempt++) {
      if (existsSync(socket)) {
        try {
          client = new EngineClient({ path: socket, autoReconnect: false });
          await client.connect();
          break;
        } catch {
          client = null;
        }
      }
      await Bun.sleep(20);
    }
    expect(client).not.toBeNull();
    cleanups.push(() => client!.close());
    await client!.waitForReady(2000);

    // 30,512 ids + a 120 KB prompt is ~300 KB of NDJSON: a single Bun
    // socket.write of this size stalls, which used to leave the engine waiting
    // for a newline (the HUD stuck at PREFILL 0%).
    const promptIds = Array.from({ length: 30_512 }, (_, i) => i);
    let done = false;
    let error: string | null = null;
    let tokens = 0;
    client!.generate(
      "echo-large",
      {
        prompt: "y".repeat(120_000),
        prompt_ids: promptIds,
        temperature: 0.7,
        top_p: 0.95,
        top_k: 20,
        max_tokens: 8,
        stop: ["<|im_end|>"],
        preserve_thinking: true,
      },
      {
        onToken: () => {
          tokens++;
        },
        onDone: () => {
          done = true;
        },
        onError: (frame) => {
          error = frame.message;
        },
      },
    );
    for (let attempt = 0; attempt < 200 && !done && error === null; attempt++) {
      await Bun.sleep(50);
    }
    expect(error).toBeNull();
    expect(done).toBe(true);
    expect(tokens).toBeGreaterThan(0);
  });
});
