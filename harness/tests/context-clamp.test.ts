import { describe, expect, it } from "bun:test";
import { HttpError } from "../src/errors";
import { prepareChatRequest } from "../src/qwen4-template";

const base = (extra: Record<string, unknown>): Record<string, unknown> => ({
  model: "qwen4-test",
  messages: [{ role: "user", content: "hi" }],
  ...extra,
});

describe("max_tokens context handling", () => {
  it("clamps an optimistic budget to the remaining context instead of rejecting", () => {
    const prepared = prepareChatRequest(base({ max_tokens: 8192 }), {
      maxCtx: 8192,
      modelId: "qwen4-test",
    });
    expect(prepared.max_tokens).toBeGreaterThan(0);
    expect(prepared.max_tokens).toBeLessThan(8192);
    expect(prepared.warnings.some((w) => w.includes("clamped"))).toBe(true);
  });

  it("clamps a budget larger than the whole context", () => {
    const prepared = prepareChatRequest(base({ max_tokens: 200_000 }), { maxCtx: 8192 });
    expect(prepared.max_tokens).toBeLessThan(8192);
  });

  it("still rejects a prompt that cannot fit on its own", () => {
    try {
      prepareChatRequest(
        { model: "qwen4-test", messages: [{ role: "user", content: "x".repeat(40_000) }] },
        { maxCtx: 8192 },
      );
      throw new Error("expected a context_length_exceeded error");
    } catch (err) {
      expect(err).toBeInstanceOf(HttpError);
      expect((err as HttpError).code).toBe("context_length_exceeded");
    }
  });
});
