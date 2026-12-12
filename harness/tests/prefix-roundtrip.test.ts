import { describe, expect, it } from "bun:test";
import { Qwen4StreamParser, type ParsedToolCall } from "../src/qwen4-parser";
import {
  prepareChatRequest,
  type ChatMessage,
} from "../src/qwen4-template";
import { Qwen4Tokenizer } from "../src/tokenizer";

const TOKENIZER_PATH =
  process.env["QWEN4_TOKENIZER"] ?? `${process.env["HOME"] ?? "."}/qwen4/tokenizer.json`;
const available = await Bun.file(TOKENIZER_PATH).exists();
const tokenizer = available ? await Qwen4Tokenizer.load(TOKENIZER_PATH) : null;

const MODEL = "qwen4-test";

function commonPrefix(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  let i = 0;
  while (i < n && a[i] === b[i]) i++;
  return i;
}

/**
 * Reproduces an append-only agentic turn at the token level.
 *
 * Turn 1 ends with a user request; the model answers with a reasoning trace and
 * one tool call. `cached` is exactly what the engine remembers after that turn:
 * prompt ids plus every forwarded token (the `<|im_end|>` stop token is not
 * forwarded). Turn 2 appends the tool result and a new user turn. The new prompt
 * must therefore begin with `cached`, and the engine should resume at
 * `cached.length` (an exact continuation) rather than falling back to the
 * system snapshot.
 */
describe("prefix reuse across an agentic turn", () => {
  it.skipIf(!available)("reuses the completed tool-call turn (>90% hit)", () => {
    const tools = [
      {
        name: "fs:read",
        description: "Read a UTF-8 text file from the workspace.",
        parameters: {
          type: "object",
          properties: {
            path: { type: "string" },
            start_line: { type: "integer" },
            end_line: { type: "integer" },
          },
        },
      },
    ];

    // A realistic system prompt + tool preamble (the cache's slot-0 snapshot).
    const system = Array.from(
      { length: 180 },
      (_, i) =>
        `Rule ${i + 1}: keep edits focused, preserve user changes, and explain failures precisely. `,
    ).join("");

    const prior: ChatMessage[] = [];
    const filler =
      "The runtime loads the weight artifact, resolves the CUDA kernels, and forwards each token " +
      "on the compute stream while a writer thread detokenizes ids into UTF-8 frames. ";
    for (let i = 0; i < 75; i++) {
      prior.push({ role: "user", content: `Question ${i}: summarize the module layout.` });
      prior.push({
        role: "assistant",
        reasoning: `The user wants layout summary ${i}.`,
        content: `Step ${i}: ${filler.repeat(5)}`,
      });
    }
    const toolTurn: ChatMessage = {
      role: "user",
      content: "Read src/main.rs and tell me what it does.",
    };

    const before: ChatMessage[] = [
      { role: "system", content: system },
      ...prior,
      toolTurn,
    ];
    const turn1 = prepareChatRequest(
      { model: MODEL, messages: before, tools },
      { modelId: MODEL, maxCtx: 32_768 },
    );
    const prompt1 = tokenizer!.encode(turn1.prompt);

    // Canonical Qwen4 generation after `<|im_start|>assistant\n<think>`:
    // trim(reasoning) + `</think>` + trim(content) + tool_calls (no separators).
    const generated =
      "I should read the file and summarize it.</think>" +
      "<tool_call>\n<function=fs:read>\n<parameter=path>\nsrc/main.rs\n</parameter>\n" +
      "<parameter=start_line>\n1\n</parameter>\n<parameter=end_line>\n40\n</parameter>\n" +
      "</function>\n</tool_call>";

    const parser = new Qwen4StreamParser({
      thinking: true,
      toolSchemas: { "fs:read": tools[0]!.parameters },
      idFactory: () => "call_1",
    });
    let reasoning = "";
    let content = "";
    const toolCalls: ParsedToolCall[] = [];
    for (const event of [...parser.feed(generated), ...parser.finish()]) {
      if (event.type === "reasoning") reasoning += event.text;
      else if (event.type === "content") content += event.text;
      else if (event.type === "tool_call") toolCalls.push(event.tool);
    }
    expect(toolCalls).toHaveLength(1);
    expect(toolCalls[0]!.arguments).toEqual({ path: "src/main.rs", start_line: 1, end_line: 40 });

    // The engine forwards generated tokens one at a time; the final `<|im_end|>`
    // stop token is sampled but never forwarded, so it is not in `cached`.
    const cached = [...prompt1, ...tokenizer!.encode(generated)];

    const after: ChatMessage[] = [
      { role: "system", content: system },
      ...prior,
      toolTurn,
      {
        role: "assistant",
        content,
        reasoning_content: reasoning,
        tool_calls: toolCalls.map((tc) => ({
          id: tc.id,
          type: "function",
          function: { name: tc.name, arguments: JSON.stringify(tc.arguments) },
        })),
      },
      { role: "tool", tool_call_id: "call_1", content: "fn main() { serve(); }" },
      { role: "user", content: "Now summarize the entry point." },
    ];
    const turn2 = prepareChatRequest(
      { model: MODEL, messages: after, tools },
      { modelId: MODEL, maxCtx: 32_768 },
    );
    const prompt2 = tokenizer!.encode(turn2.prompt);

    // The exact-continuation check the engine performs (gguf_model.prepare_prefix).
    const lcp = commonPrefix(prompt2, cached);
    expect(lcp).toBe(cached.length);

    // Snapshot positions: slot 0 is the system/tools prefix, slot 1 the turn.
    const systemPos = tokenizer!.encode(turn1.systemPrefix).length;
    const turnPos = cached.length;
    const exact = lcp === cached.length && prompt2.length > cached.length;
    const fallback = [systemPos, turnPos].filter((pos) => pos <= lcp).sort((a, b) => b - a)[0] ?? 0;
    const start = exact ? cached.length : fallback;
    const hitPct = (start * 100) / prompt2.length;

    console.log(
      `prefix round-trip: turn1=${prompt1.length} generated=${cached.length - prompt1.length} ` +
        `turn2=${prompt2.length} cached=${cached.length} system=${systemPos} lcp=${lcp} ` +
        `start=${start} hit=${hitPct.toFixed(1)}%`,
    );

    expect(prompt2.length).toBeGreaterThan(15_000);
    expect(hitPct).toBeGreaterThan(90);
  });
});
