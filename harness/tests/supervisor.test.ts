import { afterAll, describe, expect, it } from "bun:test";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineSupervisor } from "../src/engine-supervisor";

const dir = mkdtempSync(join(tmpdir(), "qwen4-sup-"));
const script = join(dir, "fake-engine.sh");
writeFileSync(
  script,
  [
    "#!/bin/sh",
    'echo "artifact: 40 layers, experts Q3_K"',
    'echo "arena: ctx=32768 kv=Q8_0 fixed=1733.6 MiB"',
    'echo "READY uds=/tmp/fake.sock tokenizer=x engram=true"',
    "exec sleep 30",
    "",
  ].join("\n"),
);
chmodSync(script, 0o755);

afterAll(() => {
  try {
    rmSync(dir, { recursive: true, force: true });
  } catch {
    // ignore
  }
});

describe("EngineSupervisor", () => {
  it("spawns the engine, parses ctx/READY, and stops it", async () => {
    const supervisor = new EngineSupervisor({
      bin: script,
      core: "unused",
      tokenizerBin: "unused",
      socket: join(dir, "fake.sock"),
      threads: 1,
      allowSwap: false,
      cwd: dir,
      isConnected: () => false,
    });

    const started = await supervisor.start();
    expect(["starting", "running"]).toContain(started.state);

    let status = started;
    for (let i = 0; i < 30 && status.state !== "running"; i++) {
      await Bun.sleep(100);
      status = supervisor.status();
    }
    expect(status.state).toBe("running");
    expect(status.ready).toBe(true);
    expect(status.ctx).toBe(32768);
    expect(status.pid).not.toBeNull();

    const stopped = await supervisor.stop();
    expect(stopped.state).toBe("stopped");
    expect(stopped.pid).toBeNull();
  });
});
