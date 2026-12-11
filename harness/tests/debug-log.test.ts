import { describe, expect, it } from "bun:test";
import { DebugLog } from "../src/debug-log";

function req(path = "/v1/chat/completions"): Request {
  return new Request(`http://localhost${path}`, {
    method: "POST",
    headers: { authorization: "Bearer secret", "content-type": "application/json" },
  });
}

describe("DebugLog", () => {
  it("re-sends streaming entries until finished so the HUD can update them", () => {
    const log = new DebugLog(true, { maxBodyBytes: 1024 });
    const entry = log.begin(req(), new URL("http://localhost/v1/chat/completions"))!;
    log.setRequestBody(entry, '{"a":1}');
    log.end(
      entry,
      new Response("", { status: 200, headers: { "content-type": "text/event-stream" } }),
    );
    log.appendResponse(entry, "data: {}\n\n");

    const seq = entry.seq;
    expect(log.list(seq).some((e) => e.seq === seq)).toBe(true);
    log.markFinished(entry);
    // Recently-finished entries are still re-sent for a short window.
    expect(log.list(seq).some((e) => e.seq === seq)).toBe(true);
  });

  it("truncates request bodies and flags them separately", () => {
    const log = new DebugLog(true, { maxBodyBytes: 1024 });
    const entry = log.begin(req(), new URL("http://localhost/x"))!;
    log.setRequestBody(entry, "x".repeat(2000));
    expect(entry.request_body.length).toBe(1024);
    expect(entry.request_truncated).toBe(true);
    expect(entry.response_truncated).toBe(false);
  });

  it("redacts credentials in headers and query", () => {
    const log = new DebugLog(true);
    const entry = log.begin(req("/v1?token=secret"), new URL("http://localhost/v1?token=secret"))!;
    expect(entry.request_headers["authorization"]).toBe("***");
    expect(entry.query).toContain("token=***");
    expect(entry.query).not.toContain("secret");
  });
});
