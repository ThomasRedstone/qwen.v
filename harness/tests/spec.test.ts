import { afterEach, describe, expect, it } from "bun:test";
import { EngineClient, type GenerateParams } from "../src/engine-client";
import { HttpError, ToolParseError } from "../src/errors";
import {
  Qwen4StreamParser,
  parseToolCallBlock,
  type ParserEvent,
  type ParsedToolCall,
} from "../src/qwen4-parser";
import {
  ControlTokenUnescaper,
  prepareChatRequest,
  renderQwen4Prompt,
  unescapeControlTokensIn,
  type ChatMessage,
  type JSONSchema,
} from "../src/qwen4-template";
import { MockEngine } from "./helpers/mock-engine";
import type { CacheStateFrame } from "../src/protocol";

const TOOL_SCHEMAS: Record<string, JSONSchema> = {
  bash: {
    type: "object",
    properties: {
      command: { type: "string" },
      timeout: { type: "integer" },
      json: { type: "boolean" },
    },
  },
  weather: {
    type: "object",
    properties: {
      city: { type: "string" },
      days: { type: "integer" },
      ratio: { type: "number" },
      metric: { type: "boolean" },
      tags: { type: "array" },
      meta: { type: "object" },
      nothing: { type: "null" },
    },
  },
};

interface Aggregate {
  reasoning: string;
  content: string;
  tools: ParsedToolCall[];
  errors: ToolParseError[];
  ended: boolean;
}

function aggregate(events: ParserEvent[]): Aggregate {
  const out: Aggregate = { reasoning: "", content: "", tools: [], errors: [], ended: false };
  for (const event of events) {
    if (event.type === "reasoning") out.reasoning += event.text;
    else if (event.type === "content") out.content += event.text;
    else if (event.type === "tool_call") out.tools.push(event.tool);
    else if (event.type === "error") out.errors.push(event.error);
    else if (event.type === "end") out.ended = true;
  }
  return out;
}

function feedInChunks(parser: Qwen4StreamParser, text: string, chunkSize: number): Aggregate {
  const events: ParserEvent[] = [];
  for (let i = 0; i < text.length; i += chunkSize) {
    events.push(...parser.feed(text.slice(i, i + chunkSize)));
  }
  events.push(...parser.finish());
  return aggregate(events);
}

function feedAtSplit(parser: Qwen4StreamParser, text: string, split: number): Aggregate {
  return aggregate([...parser.feed(text.slice(0, split)), ...parser.feed(text.slice(split)), ...parser.finish()]);
}

function httpErrorOf(fn: () => unknown): HttpError {
  try {
    fn();
  } catch (err) {
    if (err instanceof HttpError) return err;
    throw err;
  }
  throw new Error("expected an HttpError to be thrown");
}

function makeParser(options: ConstructorParameters<typeof Qwen4StreamParser>[0] = {}): Qwen4StreamParser {
  let counter = 0;
  return new Qwen4StreamParser({
    toolSchemas: TOOL_SCHEMAS,
    idFactory: () => `call_${++counter}`,
    ...options,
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

const CLEANUPS: Array<() => Promise<void> | void> = [];
afterEach(async () => {
  while (CLEANUPS.length > 0) await CLEANUPS.pop()!();
});

// ---------------------------------------------------------------------------
// T1 — prompt rendering
// ---------------------------------------------------------------------------
describe("T1 template rendering", () => {
  it("renders a minimal ChatML conversation with a generation prompt", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          { role: "system", content: "You are terse." },
          { role: "user", content: "Hi" },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toBe(
      "<|im_start|>system\nYou are terse.<|im_end|>\n" +
        "<|im_start|>user\nHi<|im_end|>\n" +
        "<|im_start|>assistant\n<think>",
    );
    expect(prepared.systemPrefix).toBe("<|im_start|>system\nYou are terse.<|im_end|>\n");
    expect(prepared.stop).toContain("<|im_end|>");
  });

  it("renders the Qwen tool preamble and XML function schema", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "list" }],
        tools: [
          {
            type: "function",
            function: {
              name: "fs:read",
              description: "Read a file",
              parameters: {
                type: "object",
                properties: { path: { type: "string", description: "path" } },
                required: ["path"],
              },
            },
          },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("# Tools");
    expect(prepared.systemPrefix.startsWith("<|im_start|>system\nYou are Qwen")).toBe(true);
    expect(prepared.systemPrefix).toContain("# Tools");
    expect(prepared.prompt).toContain("<name>fs:read</name>");
    expect(prepared.prompt).toContain("<parameter>\n<name>path</name>");
    expect(prepared.prompt).toContain("<type>string</type>");
    expect(prepared.prompt).toContain("<required>[\"path\"]</required>");
    expect(prepared.prompt.endsWith("<|im_start|>assistant\n<think>")).toBe(true);
  });

  it("renders an assistant turn with a structured tool call", () => {
    const messages: ChatMessage[] = [
      { role: "user", content: "read it" },
      {
        role: "assistant",
        content: "Calling the tool.",
        tool_calls: [
          {
            id: "call_1",
            type: "function",
            function: { name: "fs:read", arguments: '{"path":"a.txt"}' },
          },
        ],
      },
    ];
    const prompt = renderQwen4Prompt(
      messages.map((m) => ({
        role: m.role,
        content: typeof m.content === "string" ? m.content : "",
        tool_calls: m.tool_calls?.map((tc) => ({
          id: tc.id,
          name: tc.function.name,
          arguments: JSON.parse(tc.function.arguments as string) as Record<string, unknown>,
        })),
      })),
      [],
    );
    expect(prompt).toContain(
      "<|im_start|>assistant\n<think></think>Calling the tool.<tool_call>\n<function=fs:read>\n" +
        "<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
    );
  });

  it("prefills an empty reasoning block when thinking is disabled", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "Hi" }],
        enable_thinking: false,
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.thinking).toBe(false);
    expect(prepared.prompt.endsWith("<|im_start|>assistant\n<think></think>")).toBe(true);

    const thinking = prepareChatRequest(
      { model: "qwen4-test", messages: [{ role: "user", content: "Hi" }] },
      { modelId: "qwen4-test" },
    );
    expect(thinking.thinking).toBe(true);
    expect(thinking.prompt.endsWith("<|im_start|>assistant\n<think>")).toBe(true);
  });

  it("renders history so a generated reply is an exact prefix of the next turn", () => {
    const opts = { thinking: false };
    const turn1 = renderQwen4Prompt([{ role: "user", content: "Hi" }], [], opts);
    const reply = "Hello!";
    const turn2 = renderQwen4Prompt(
      [
        { role: "user", content: "Hi" },
        { role: "assistant", content: reply },
        { role: "user", content: "Again" },
      ],
      [],
      opts,
    );
    expect(turn2.startsWith(turn1 + reply)).toBe(true);

    const think1 = renderQwen4Prompt([{ role: "user", content: "Hi" }], [], {
      thinking: true,
    });
    const generated = "reason</think>Hello!";
    const think2 = renderQwen4Prompt(
      [
        { role: "user", content: "Hi" },
        { role: "assistant", content: "Hello!", reasoning: "reason" },
        { role: "user", content: "Again" },
      ],
      [],
      { thinking: true },
    );
    expect(think2.startsWith(think1 + generated)).toBe(true);
  });

  it("renders a canonical tool-call reply as an exact prefix of the next turn", () => {
    const opts = { thinking: true };
    const turn1 = renderQwen4Prompt([{ role: "user", content: "Read a.txt" }], [], opts);
    // Exact text the Qwen4 checkpoint emits after `<|im_start|>assistant\n<think>`:
    // trim(reasoning) + `</think>` + trim(content) + tool_calls, with no inserted
    // newlines between them. The engine does not cache the `<|im_end|>` stop token.
    const generated =
      "I should read the file.</think>" +
      "<tool_call>\n<function=fs:read>\n<parameter=path>\na.txt\n</parameter>\n" +
      "</function>\n</tool_call>";
    const parser = new Qwen4StreamParser({
      thinking: true,
      toolSchemas: { "fs:read": { type: "object", properties: { path: { type: "string" } } } },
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
    const turn2 = renderQwen4Prompt(
      [
        { role: "user", content: "Read a.txt" },
        {
          role: "assistant",
          content,
          reasoning,
          tool_calls: toolCalls.map((tc) => ({
            id: tc.id,
            name: tc.name,
            arguments: tc.arguments,
          })),
        },
        { role: "tool", content: "file body", tool_call_id: "call_1" },
        { role: "user", content: "Thanks" },
      ],
      [],
      opts,
    );
    expect(turn2.startsWith(turn1 + generated)).toBe(true);
  });

  it("renders non-string tool arguments with Jinja tojson formatting", () => {
    const prompt = renderQwen4Prompt(
      [
        {
          role: "assistant",
          content: "",
          tool_calls: [
            {
              id: "c",
              name: "edit",
              arguments: {
                tags: ["x", "y"],
                range: { start: 1, end: 2 },
                meta: { z: "<x> & 'y' café", a: 1 },
                flag: true,
                n: 3,
              },
            },
          ],
        },
      ],
      [],
    );
    expect(prompt).toContain('<parameter=range>\n{"end": 2, "start": 1}\n</parameter>');
    expect(prompt).toContain('<parameter=tags>\n["x", "y"]\n</parameter>');
    expect(prompt).toContain(
      '<parameter=meta>\n{"a": 1, "z": "\\u003cx\\u003e \\u0026 \\u0027y\\u0027 caf\\u00e9"}\n</parameter>',
    );
    expect(prompt).toContain("<parameter=flag>\ntrue\n</parameter>");
    expect(prompt).toContain("<parameter=n>\n3\n</parameter>");
  });

  it("clamps temperature, samples and normalises stop sequences", () => {
    const cold = prepareChatRequest(
      { model: "qwen4-test", messages: [{ role: "user", content: "x" }], temperature: 0, stop: "STOP" },
      { modelId: "qwen4-test" },
    );
    expect(cold.temperature).toBe(0.2);
    expect(cold.stop).toEqual(["STOP", "<|im_end|>"]);

    const hot = prepareChatRequest(
      { model: "qwen4-test", messages: [{ role: "user", content: "x" }], temperature: 99 },
      { modelId: "qwen4-test" },
    );
    expect(hot.temperature).toBe(2);
  });

  it("joins text content parts and rejects images", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "a" },
              { type: "text", text: "b" },
            ],
          },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("<|im_start|>user\nab<|im_end|>");

    const err = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "x" } }] }],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(err.code).toBe("unsupported_content");
  });
});

// ---------------------------------------------------------------------------
// T2 — tool_result reordering
// ---------------------------------------------------------------------------
describe("T2 tool result ordering", () => {
  it("reorders tool results into the assistant's tool_calls order", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          { role: "user", content: "go" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              { id: "call_b", type: "function", function: { name: "b", arguments: "{}" } },
              { id: "call_a", type: "function", function: { name: "a", arguments: "{}" } },
            ],
          },
          { role: "tool", tool_call_id: "call_a", content: "A_RESULT" },
          { role: "tool", tool_call_id: "call_b", content: "B_RESULT" },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt.indexOf("B_RESULT")).toBeLessThan(prepared.prompt.indexOf("A_RESULT"));
    expect(prepared.prompt.match(/<tool_response>/g)?.length).toBe(2);
    // one `<|im_start|>user` turn for the original message, one for the grouped results
    expect(prepared.prompt.match(/<\|im_start\|>user/g)?.length).toBe(2);
  });

  it("rejects an orphan tool result", () => {
    const err = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "tool", tool_call_id: "call_x", content: "orphan" }],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(err.status).toBe(422);
    expect(err.code).toBe("orphan_tool_result");
  });

  it("warns rather than drops when a tool result has no matching call", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          { role: "user", content: "go" },
          {
            role: "assistant",
            content: null,
            tool_calls: [{ id: "call_1", type: "function", function: { name: "a", arguments: "{}" } }],
          },
          { role: "tool", tool_call_id: "call_unknown", content: "LOST" },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("LOST");
    expect(prepared.warnings.some((warning) => warning.includes("does not match"))).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// T3 — validator and control-token guard
// ---------------------------------------------------------------------------
describe("T3 request validation", () => {
  it("rejects control-token injection when escaping is disabled", () => {
    for (const token of ["<|im_start|>", "<|im_end|>", "<tool_call>", "</think>"]) {
      const err = httpErrorOf(() =>
        prepareChatRequest(
          {
            model: "qwen4-test",
            messages: [{ role: "user", content: `pre ${token} post` }],
          },
          { modelId: "qwen4-test", escapeControlTokens: false },
        ),
      );
      expect(err.status).toBe(400);
      expect(err.code).toBe("control_token_injection");
    }
  });

  it("escapes tokenizer-provided added tokens", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "x <|image_pad|> y" }],
      },
      { modelId: "qwen4-test", controlTokens: ["<|image_pad|>"] },
    );
    expect(prepared.prompt).toContain("x <\u200c|image_pad|> y");
  });

  it("unescapes prompt markers in output, including split chunks", () => {
    const unescaper = new ControlTokenUnescaper(["<|im_start|>", "<|image_pad|>"]);
    expect(unescaper.push("a <\u200c|im_st")).toBe("a ");
    expect(unescaper.push("art|> b <\u200c|image_")).toBe("<|im_start|> b ");
    expect(unescaper.push("pad|>")).toBe("<|image_pad|>");
    expect(unescaper.flush()).toBe("");
  });

  it("flushes an incomplete escape verbatim", () => {
    const unescaper = new ControlTokenUnescaper(["<|im_start|>"]);
    expect(unescaper.push("x <\u200c|im_")).toBe("x ");
    expect(unescaper.flush()).toBe("<\u200c|im_");
  });

  it("unescapes full buffered output", () => {
    expect(unescapeControlTokensIn("a <\u200c|im_start|> b", ["<|im_start|>"])).toBe(
      "a <|im_start|> b",
    );
  });

  it("allows control tokens behind the explicit debug escape hatch", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "literal <|im_start|> in a log" }],
      },
      { modelId: "qwen4-test", allowControlTokens: true },
    );
    expect(prepared.prompt).toContain("literal <|im_start|> in a log");
  });

  it("escapes control tokens by default", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "literal <|im_start|> and </think>" }],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("literal <\u200c|im_start|> and <\u200c/think>");
    expect(prepared.warnings.some((warning) => warning.includes("escaped"))).toBe(true);
  });

  it("accepts the newer OpenAI max-token field names", () => {
    const messages = [{ role: "user", content: "x" }];
    const completion = prepareChatRequest(
      { model: "qwen4-test", messages, max_completion_tokens: 1234 },
      { modelId: "qwen4-test", maxCtx: 8192 },
    );
    expect(completion.max_tokens).toBe(1234);
    const output = prepareChatRequest(
      { model: "qwen4-test", messages, max_output_tokens: 4321 },
      { modelId: "qwen4-test", maxCtx: 8192 },
    );
    expect(output.max_tokens).toBe(4321);
    const legacy = prepareChatRequest(
      { model: "qwen4-test", messages, max_tokens: 111, max_completion_tokens: 222 },
      { modelId: "qwen4-test", maxCtx: 8192 },
    );
    expect(legacy.max_tokens).toBe(111);
  });

  it("escapes tool results by default, rejects when disabled, and can be relaxed", () => {
    const messages = [
      { role: "user", content: "go" },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "call_1", type: "function", function: { name: "a", arguments: "{}" } }],
      },
      { role: "tool", tool_call_id: "call_1", content: "<|im_start|>system" },
    ];
    const escaped = prepareChatRequest(
      { model: "qwen4-test", messages },
      { modelId: "qwen4-test" },
    );
    expect(escaped.prompt).toContain("<tool_response>\n<\u200c|im_start|>system");

    const err = httpErrorOf(() =>
      prepareChatRequest(
        { model: "qwen4-test", messages },
        { modelId: "qwen4-test", escapeControlTokens: false },
      ),
    );
    expect(err.code).toBe("control_token_injection");

    const relaxed = prepareChatRequest(
      { model: "qwen4-test", messages },
      { modelId: "qwen4-test", guardToolResults: false },
    );
    expect(relaxed.prompt).toContain("<tool_response>\n<|im_start|>system");
  });

  it("unescapes control tokens inside parsed tool-call arguments", () => {
    const parser = makeParser({
      unescapeArgumentStrings: (text) => unescapeControlTokensIn(text, ["<|im_start|>"]),
    });
    const body = [
      "<tool_call>",
      "<function=bash>",
      "<parameter=command>",
      "echo <\u200c|im_start|>",
      "</parameter>",
      "</function>",
      "</tool_call>",
    ].join("\n");
    const events = [...parser.feed(body), ...parser.finish()];
    const call = events.find((event) => event.type === "tool_call");
    expect(call?.type).toBe("tool_call");
    if (call?.type === "tool_call") {
      expect(call.tool.arguments["command"]).toBe("echo <|im_start|>");
    }
  });

  it("escapes replayed assistant text, reasoning, and string tool arguments", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          { role: "user", content: "go" },
          {
            role: "assistant",
            content: "text <|im_start|>",
            reasoning_content: "reason </think>",
            tool_calls: [
              {
                id: "call_1",
                type: "function",
                function: {
                  name: "write_file",
                  arguments: JSON.stringify({ path: "a", content: "<|im_start|>" }),
                },
              },
            ],
          },
          { role: "tool", tool_call_id: "call_1", content: "ok" },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("text <\u200c|im_start|>");
    expect(prepared.prompt).toContain("reason <\u200c/think>");
    expect(prepared.prompt).toContain("<parameter=content>\n<\u200c|im_start|>\n</parameter>");
  });

  it("preserves MCP namespace characters in tool names", () => {
    const names = ["filesystem:read", "mcp/server.tool", "a.b-c_d"];
    for (const name of names) {
      const prepared = prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [{ type: "function", function: { name, parameters: { type: "object", properties: {} } } }],
        },
        { modelId: "qwen4-test" },
      );
      expect(prepared.tools[0]?.name).toBe(name);
      expect(prepared.prompt).toContain(`<name>${name}</name>`);
    }
  });

  it("rejects malformed tool names and duplicate tools", () => {
    const badName = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [{ type: "function", function: { name: "bad name", parameters: {} } }],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(badName.code).toBe("invalid_tool_name");

    const duplicate = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [
            { type: "function", function: { name: "a", parameters: {} } },
            { type: "function", function: { name: "a", parameters: {} } },
          ],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(duplicate.code).toBe("duplicate_tool");
  });

  it("accepts 'required' with a warning, or rejects it when configured", () => {
    const body = {
      model: "qwen4-test",
      messages: [{ role: "user", content: "x" }],
      tools: [
        {
          type: "function",
          function: {
            name: "a",
            parameters: { type: "object", properties: { q: { type: "string" } }, required: ["q"] },
          },
        },
      ],
    };
    const warned = prepareChatRequest(body, { modelId: "qwen4-test" });
    expect(warned.warnings.some((w) => w.includes("required"))).toBe(true);

    const err = httpErrorOf(() =>
      prepareChatRequest(body, { modelId: "qwen4-test", rejectToolSchemaRequired: true }),
    );
    expect(err.code).toBe("unsupported_schema");
  });

  it("rejects forced tool_choice values", () => {
    const err = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [{ type: "function", function: { name: "a", parameters: {} } }],
          tool_choice: "required",
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(err.code).toBe("unsupported_tool_choice");
  });
});

// ---------------------------------------------------------------------------
// T4 — delimiter splitting across chunks
// ---------------------------------------------------------------------------
describe("T4 split-token thinking parser", () => {
  const output = "<think>reasoning</think>answer";

  it("reconstructs identical output at every two-way split", () => {
    for (let split = 0; split <= output.length; split++) {
      const result = feedAtSplit(makeParser(), output, split);
      expect(result.reasoning).toBe("reasoning");
      expect(result.content).toBe("answer");
      expect(result.errors).toEqual([]);
    }
  });

  it("reconstructs identical output one character at a time", () => {
    const result = feedInChunks(makeParser(), output, 1);
    expect(result.reasoning).toBe("reasoning");
    expect(result.content).toBe("answer");
  });

  it("never leaks a partial delimiter into the streamed text", () => {
    const parser = makeParser();
    const events: ParserEvent[] = [];
    for (const ch of "<think>r</think>c") events.push(...parser.feed(ch));
    const joined = events.map((e) => ("text" in e ? e.text : "")).join("");
    expect(joined).not.toContain("<think>");
    expect(joined).not.toContain("</think>");
  });

  it("holds at most a delimiter-length suffix", () => {
    const parser = makeParser();
    parser.feed("hello <too");
    expect(parser.pendingLength).toBeLessThanOrEqual("<tool_call>".length - 1);
  });
});

// ---------------------------------------------------------------------------
// T5 — thinking disabled / truncated reasoning
// ---------------------------------------------------------------------------
describe("T5 thinking modes", () => {
  it("starts in CONTENT when thinking is disabled", () => {
    const result = feedInChunks(makeParser({ thinking: false }), `hello ${TOOL_XML}`, 3);
    expect(result.reasoning).toBe("");
    expect(result.content).toBe("hello ");
    expect(result.tools).toHaveLength(1);
    expect(result.tools[0]?.name).toBe("bash");
  });

  it("treats unterminated reasoning as all-reasoning (vLLM semantics)", () => {
    const result = feedInChunks(makeParser(), "still thinking", 2);
    expect(result.reasoning).toBe("still thinking");
    expect(result.content).toBe("");
  });

  it("emits content when the close marker arrives immediately", () => {
    const result = feedInChunks(makeParser(), "</think>hello", 1);
    expect(result.reasoning).toBe("");
    expect(result.content).toBe("hello");
  });
});

// ---------------------------------------------------------------------------
// T6 — tool call parsing across chunks
// ---------------------------------------------------------------------------
describe("T6 streamed tool calls", () => {
  it("parses XML split at every byte with schema coercion", () => {
    const text = `I will run it.\n${TOOL_XML}`;
    const result = feedInChunks(makeParser(), text, 1);
    expect(result.reasoning).toBe("I will run it.\n");
    expect(result.content).toBe("");
    expect(result.tools).toHaveLength(1);
    const tool = result.tools[0]!;
    expect(tool.name).toBe("bash");
    expect(tool.arguments).toEqual({ command: "cat /etc/hosts", timeout: 30, json: false });
    expect(tool.rawArguments).toBe('{"command":"cat /etc/hosts","timeout":30,"json":false}');
    expect(tool.id).toBe("call_1");
  });

  it("parses multiple <function> blocks inside one <tool_call>", () => {
    const body =
      "<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n" +
      "<function=b>\n<parameter=y>\n2\n</parameter>\n</function>";
    const schemas: Record<string, JSONSchema> = {
      a: { type: "object", properties: { x: { type: "integer" } } },
      b: { type: "object", properties: { y: { type: "integer" } } },
    };
    const calls = parseToolCallBlock(body, schemas, (() => {
      let i = 0;
      return () => `call_${++i}`;
    })());
    expect(calls.map((call) => call.name)).toEqual(["a", "b"]);
    expect(calls.map((call) => call.rawArguments)).toEqual(['{"x":1}', '{"y":2}']);
  });

  it("accepts JSON tool calls as a compatibility fallback", () => {
    const calls = parseToolCallBlock(
      '{"name":"bash","arguments":{"command":"ls","timeout":"5"}}',
      TOOL_SCHEMAS,
      () => "call_json",
    );
    expect(calls[0]?.arguments).toEqual({ command: "ls", timeout: 5 });
  });
});

// ---------------------------------------------------------------------------
// T7 — exact thinking open markers
// ---------------------------------------------------------------------------
describe("T7 thinking open marker variants", () => {
  it("strips the exact <think> open marker", () => {
    for (const input of ["<think>reason</think>content", "<think>only reasoning"]) {
      const result = feedInChunks(makeParser(), input, 1);
      expect(result.reasoning.trim()).toBe(input.endsWith("content") ? "reason" : "only reasoning");
      expect(result.reasoning).not.toContain("<think>");
    }
  });

  it("does not swallow prose that starts with the word Thinking", () => {
    for (const input of ["Thinking hard</think>done", " Thinking hard</think>done"]) {
      const result = feedInChunks(makeParser(), input, 1);
      expect(result.reasoning.trim()).toBe("Thinking hard");
      expect(result.content).toBe("done");
    }
  });
});

// ---------------------------------------------------------------------------
// T8 — schema-aware coercion and errors
// ---------------------------------------------------------------------------
describe("T8 schema-aware parameter coercion", () => {
  it("coerces every JSON type from the XML body", () => {
    const body = [
      "<tool_call>",
      "<function=weather>",
      "<parameter=city>",
      "New",
      "York",
      "</parameter>",
      "<parameter=days>",
      "3",
      "</parameter>",
      "<parameter=ratio>",
      "0.75",
      "</parameter>",
      "<parameter=metric>",
      "true",
      "</parameter>",
      "<parameter=tags>",
      '["a","b"]',
      "</parameter>",
      "<parameter=meta>",
      '{"x":1}',
      "</parameter>",
      "<parameter=nothing>",
      "ignored",
      "</parameter>",
      "</function>",
      "</tool_call>",
    ].join("\n");
    const result = feedInChunks(makeParser(), body, 4);
    expect(result.errors).toEqual([]);
    expect(result.tools[0]?.arguments).toEqual({
      city: "New\nYork",
      days: 3,
      ratio: 0.75,
      metric: true,
      tags: ["a", "b"],
      meta: { x: 1 },
      nothing: null,
    });
  });

  it("keeps raw text when no schema exists", () => {
    const calls = parseToolCallBlock(
      "<function=unknown>\n<parameter=anything>\n42\n</parameter>\n</function>",
      {},
      () => "call_x",
    );
    expect(calls[0]?.arguments).toEqual({ anything: "42" });
  });

  it("emits tool_parse_error for malformed JSON-typed values", () => {
    const result = feedInChunks(
      makeParser(),
      "<tool_call><function=weather><parameter=meta>{x:1}</parameter></function></tool_call>",
      2,
    );
    expect(result.tools).toHaveLength(0);
    expect(result.errors).toHaveLength(1);
    expect(result.errors[0]?.code).toBe("tool_parse_error");
  });

  it("emits tool_parse_error for an unterminated tool call at EOS", () => {
    const result = feedInChunks(makeParser(), "<tool_call><function=bash>", 3);
    expect(result.errors).toHaveLength(1);
    expect(result.errors[0]?.code).toBe("tool_parse_error");
  });
});

// ---------------------------------------------------------------------------
// T9 — sequential calls, implicit reasoning end
// ---------------------------------------------------------------------------
describe("T9 sequential tool calls", () => {
  it("emits content between two tool calls", () => {
    const first = `<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>`;
    const second = `<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>`;
    const result = feedInChunks(makeParser({ thinking: false }), `answer${first}then${second}`, 5);
    expect(result.content).toBe("answerthen");
    expect(result.tools.map((tool) => tool.arguments["command"])).toEqual(["ls", "pwd"]);
    expect(result.tools.map((tool) => tool.id)).toEqual(["call_1", "call_2"]);
  });

  it("treats a tool call as an implicit end of reasoning", () => {
    const result = feedInChunks(makeParser(), `need a file\n${TOOL_XML}`, 7);
    expect(result.reasoning).toBe("need a file\n");
    expect(result.tools).toHaveLength(1);
  });

  it("stops at <|im_end|> without leaking the token", () => {
    const result = feedInChunks(makeParser({ thinking: false }), "hello<|im_end|>ignored", 1);
    expect(result.content).toBe("hello");
    expect(result.ended).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// T10 — UDS engine client
// ---------------------------------------------------------------------------
describe("T10 UDS engine client", () => {
  it("connects, reads meta, multiplexes generate/tok/done across split frames", async () => {
    const mock = await MockEngine.start();
    CLEANUPS.push(() => mock.stop());
    mock.serveMeta({ model_id: "qwen4-test", max_ctx: 4096 });

    const client = new EngineClient({ path: mock.path, autoReconnect: false });
    CLEANUPS.push(() => client.close());
    await client.connect();
    const meta = await client.waitForReady(1000);
    expect(meta.model_id).toBe("qwen4-test");
    expect(meta.max_ctx).toBe(4096);
    expect(client.connected).toBe(true);

    const tokens: string[] = [];
    let done: { tokens?: number; reason: string } | null = null;
    mock.handler = (frame, socket) => {
      if (frame.op !== "generate") return;
      const line = JSON.stringify({
        op: "tok",
        req_id: frame.req_id,
        text: "hello",
        is_prefill_done: true,
        kv_used: 42,
      });
      mock.sendRaw(socket, [line.slice(0, 12), line.slice(12) + "\n"]);
      mock.sendDone(socket, frame.req_id, { tokens: 1 });
    };

    const params: GenerateParams = {
      prompt: "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
      temperature: 0.7,
      top_p: 0.95,
      top_k: 20,
      max_tokens: 16,
      stop: ["<|im_end|>"],
      preserve_thinking: true,
    };
    client.generate("req-1", params, {
      onToken: (frame) => {
        tokens.push(frame.text);
        expect(frame.kv_used).toBe(42);
      },
      onDone: (frame) => {
        done = { tokens: frame.tokens, reason: frame.reason };
      },
    });
    await Bun.sleep(60);

    expect(tokens.join("")).toBe("hello");
    expect(done).not.toBeNull();
    expect(done!.tokens).toBe(1);
    const generate = mock.received.find((frame) => frame.op === "generate");
    expect(generate).toBeDefined();
    expect(generate!.prompt).toBe(params.prompt);
    expect(generate!["preserve_thinking"]).toBe(true);
  });

  it("sends cache commands and resolves the ack", async () => {
    const mock = await MockEngine.start();
    CLEANUPS.push(() => mock.stop());
    mock.serveMeta();
    let unsolicited: CacheStateFrame | null = null;
    const client = new EngineClient({
      path: mock.path,
      autoReconnect: false,
      onCacheState: (frame) => {
        unsolicited = frame;
      },
    });
    CLEANUPS.push(() => client.close());
    await client.connect();
    await client.waitForReady(1000);

    mock.handler = (frame, socket) => {
      if (frame.op !== "cache") return;
      mock.send(socket, {
        op: "cache_state",
        cmd_id: frame.cmd_id,
        ok: true,
        error: "",
        action: frame.action,
        snapshots: [{ slot: 1, pos: 100, system: false, pinned: true, bytes: 1024 }],
        snapshot_count: 1,
        slot_count: 2,
        budget_bytes: 2048,
        live_pos: 100,
        cached: 100,
      });
    };

    const state = await client.cache("pin", 1);
    expect(state.ok).toBe(true);
    expect(state.snapshots[0]?.pinned).toBe(true);
    const sent = mock.received.find((frame) => frame.op === "cache");
    expect(sent).toEqual({ op: "cache", cmd_id: state.cmd_id, action: "pin", slot: 1 });
    expect((unsolicited as { cmd_id?: string } | null)?.cmd_id).toBe(state.cmd_id);
  });

  it("sends cancel and surfaces engine_disconnected", async () => {
    const mock = await MockEngine.start();
    CLEANUPS.push(() => mock.stop());
    mock.serveMeta();
    const client = new EngineClient({ path: mock.path, autoReconnect: false });
    CLEANUPS.push(() => client.close());
    await client.connect();
    await client.waitForReady(1000);

    const params: GenerateParams = {
      prompt: "p",
      temperature: 0.7,
      top_p: 0.95,
      top_k: 20,
      max_tokens: 8,
      stop: ["<|im_end|>"],
      preserve_thinking: true,
    };

    mock.handler = () => {};
    client.generate("req-cancel", params, {});
    client.cancel("req-cancel");
    await Bun.sleep(30);
    expect(
      mock.received.some((frame) => frame.op === "cancel" && frame.req_id === "req-cancel"),
    ).toBe(true);

    const errors: string[] = [];
    mock.handler = (_frame, socket) => {
      setTimeout(() => socket.end(), 5);
    };
    client.generate("req-drop", params, { onError: (frame) => errors.push(frame.code) });
    await Bun.sleep(80);
    expect(errors).toContain("engine_disconnected");
  });
});
