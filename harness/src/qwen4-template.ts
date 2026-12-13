/**
 * Request validation and Qwen4 prompt rendering.
 *
 * The renderer follows the Qwen3-Coder chat template (the XML tool dialect the
 * Qwen4 checkpoints use):
 *
 *   <|im_start|>assistant
 *   <tool_call>
 *   <function=name>
 *   <parameter=key>
 *   value
 *   </parameter>
 *   </function>
 *   </tool_call><|im_end|>
 *
 * Consecutive `tool` messages become ONE `<|im_start|>user` turn containing one
 * `<tool_response>` block per result, which is why tool results must be
 * reordered to match the assistant's `tool_calls[]` order before rendering.
 */

import {
  CONTROL_TOKENS,
  DEFAULT_MAX_CTX,
  DEFAULT_MAX_TOKENS,
  DEFAULT_MODEL_ID,
  DEFAULT_STOP,
  DEFAULT_TEMPERATURE,
  DEFAULT_TOP_K,
  DEFAULT_TOP_P,
  MAX_STOP_LENGTH,
  MAX_STOP_STRINGS,
  MAX_TEMPERATURE,
  MIN_TEMPERATURE,
} from "./protocol";
import { HttpError } from "./errors";

export const IM_START = "<|im_start|>";
export const IM_END = "<|im_end|>";
export const TOOL_OPEN = "<tool_call>";
export const TOOL_CLOSE = "</tool_call>";
export const TOOL_RESPONSE_OPEN = "<tool_response>";
export const TOOL_RESPONSE_CLOSE = "</tool_response>";

/** Default reasoning close marker. */
export const DEFAULT_THINK_CLOSE = "</think>";

/**
 * Reasoning open marker. The checkpoint's `added_tokens.json` maps `<think>` to
 * 248068 and `</think>` to 248069; the template normally puts the open marker
 * in the prompt, so only `</think>` appears in the streamed output.
 */
export const DEFAULT_THINK_OPEN = ["<think>"];

/**
 * Qwen's chat template always emits a think block. With reasoning off the
 * generation prompt ends `<|im_start|>assistant\n<think></think>`, which is the
 * same shape as a historical assistant turn rendered with empty reasoning
 * (`<think>{reasoning}</think>`). Keeping them identical is what lets the
 * prefix cache reuse a generated turn on the next request.
 */
export const NON_THINKING_PREFILL = "<think></think>";

/**
 * MCP tool names routinely contain `:`, `/` and `.` (e.g. `filesystem:read`).
 * Sanitising them breaks Zed routing, so the allowlist matches the real
 * namespace delimiters and names are preserved byte-for-byte in both
 * directions. Qwen's XML attributes tolerate all of these characters.
 */
export const TOOL_NAME_RE = /^[A-Za-z0-9_.:/-]{1,256}$/;

export interface JSONSchema {
  type?: string | string[];
  description?: string;
  properties?: Record<string, JSONSchema>;
  required?: string[];
  items?: JSONSchema;
  enum?: unknown[];
  [key: string]: unknown;
}

export interface ToolCall {
  id: string;
  type?: string;
  function: {
    name: string;
    /** OpenAI delivers a JSON string; bare objects are accepted too. */
    arguments: string | Record<string, unknown>;
  };
}

export interface ChatMessage {
  role: "system" | "developer" | "user" | "assistant" | "tool";
  content: unknown;
  name?: string;
  tool_call_id?: string;
  tool_calls?: ToolCall[];
  reasoning_content?: unknown;
  reasoning?: unknown;
}

export interface ToolDefinition {
  type?: string;
  function?: {
    name?: unknown;
    description?: unknown;
    parameters?: unknown;
  };
  name?: unknown;
  description?: unknown;
  parameters?: unknown;
}

export interface NormalizedTool {
  name: string;
  description?: string;
  parameters: JSONSchema;
}

export interface NormalizedMessage {
  role: ChatMessage["role"];
  content: string;
  name?: string;
  tool_call_id?: string;
  tool_calls?: NormalizedToolCall[];
  /** Preserved reasoning so historical assistant turns round-trip for the KV cache. */
  reasoning?: string;
}

export interface NormalizedToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface Qwen4TemplateOptions {
  modelId?: string;
  maxCtx?: number;
  defaultThinking?: boolean;
  allowControlTokens?: boolean;
  /** Neutralize reserved tokens in free-form text instead of rejecting it. */
  escapeControlTokens?: boolean;
  /** Extra reserved strings to escape (e.g. the tokenizer's added tokens). */
  controlTokens?: readonly string[];
  guardToolResults?: boolean;
  rejectToolSchemaRequired?: boolean;
  addGenerationPrompt?: boolean;
  thinkOpen?: string[];
  thinkClose?: string;
}

export interface PreparedRequest {
  model: string;
  prompt: string;
  /** The rendered system+tools block, empty when there is no system turn. */
  systemPrefix: string;
  stop: string[];
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  preserve_thinking: boolean;
  /** False means the parser starts in CONTENT rather than THINKING. */
  thinking: boolean;
  toolSchemas: Record<string, JSONSchema>;
  warnings: string[];
  promptTokensEstimate: number;
  stream: boolean;
  includeUsage: boolean;
  messages: NormalizedMessage[];
  tools: NormalizedTool[];
}

type JsonRecord = Record<string, unknown>;

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asRecord(value: unknown, what: string): JsonRecord {
  if (!isRecord(value)) {
    throw new HttpError(400, "invalid_request", `${what} must be a JSON object`);
  }
  return value;
}

export function contentToText(content: unknown, where: string): string {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    let out = "";
    for (const part of content) {
      if (typeof part === "string") {
        out += part;
        continue;
      }
      if (isRecord(part) && part["type"] === "text" && typeof part["text"] === "string") {
        out += part["text"];
        continue;
      }
      const type = isRecord(part) && typeof part["type"] === "string" ? part["type"] : "unknown";
      throw new HttpError(
        422,
        "unsupported_content",
        `${where}: content part type "${type}" is not supported; text only`,
      );
    }
    return out;
  }
  throw new HttpError(422, "unsupported_content", `${where}: content must be a string or text parts`);
}

function normalizeRole(value: unknown, where: string): ChatMessage["role"] {
  if (
    value === "system" ||
    value === "developer" ||
    value === "user" ||
    value === "assistant" ||
    value === "tool"
  ) {
    return value;
  }
  throw new HttpError(400, "invalid_role", `${where}: unsupported role ${JSON.stringify(value)}`);
}

function normalizeToolCalls(value: unknown, where: string): NormalizedToolCall[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) {
    throw new HttpError(400, "invalid_tool_calls", `${where}: tool_calls must be an array`);
  }
  const out: NormalizedToolCall[] = [];
  const seenIds = new Set<string>();
  for (const [i, raw] of value.entries()) {
    const tc = asRecord(raw, `${where}.tool_calls[${i}]`);
    const id = typeof tc["id"] === "string" && tc["id"].length > 0 ? tc["id"] : "";
    if (id === "") {
      throw new HttpError(400, "invalid_tool_calls", `${where}.tool_calls[${i}].id is required`);
    }
    if (seenIds.has(id)) {
      throw new HttpError(400, "invalid_tool_calls", `${where}: duplicate tool_call id ${id}`);
    }
    seenIds.add(id);
    const fn = asRecord(tc["function"], `${where}.tool_calls[${i}].function`);
    const name = fn["name"];
    if (typeof name !== "string" || !TOOL_NAME_RE.test(name)) {
      throw new HttpError(
        400,
        "invalid_tool_name",
        `${where}.tool_calls[${i}].function.name is not a valid MCP/Qwen tool name`,
      );
    }
    const rawArgs = fn["arguments"];
    let args: Record<string, unknown>;
    if (rawArgs === undefined || rawArgs === null) {
      args = {};
    } else if (typeof rawArgs === "string") {
      if (rawArgs.trim() === "") {
        args = {};
      } else {
        try {
          const parsed: unknown = JSON.parse(rawArgs);
          args = asRecord(parsed, `${where}.tool_calls[${i}].function.arguments`);
        } catch (err) {
          throw new HttpError(
            400,
            "invalid_tool_arguments",
            `${where}.tool_calls[${i}].function.arguments is not valid JSON`,
            { cause: err },
          );
        }
      }
    } else {
      args = asRecord(rawArgs, `${where}.tool_calls[${i}].function.arguments`);
    }
    out.push({ id, name, arguments: args });
  }
  return out;
}

function escapedControlToken(token: string): string {
  return token === "" ? "" : `${token[0]}\u200c${token.slice(1)}`;
}

function escapeControlTokensIn(text: string, tokens: readonly string[] = CONTROL_TOKENS): string {
  // A zero-width non-joiner after the first character keeps the text readable
  // but prevents the tokenizer's added-token matcher from emitting the real id.
  let out = text;
  for (const token of tokens) {
    if (token === "") continue;
    out = out.split(token).join(escapedControlToken(token));
  }
  return out;
}

/** Reverses {@link escapeControlTokensIn}; tokens must be longest-first. */
export function unescapeControlTokensIn(text: string, tokens: readonly string[]): string {
  let out = text;
  for (const token of tokens) {
    if (token === "") continue;
    out = out.split(escapedControlToken(token)).join(token);
  }
  return out;
}

/**
 * Streaming inverse of the prompt escape. Only a suffix that could still grow
 * into a known escaped marker is held back, so SSE deltas stay immediate and a
 * marker split across engine frames is restored as one unit. Apply after the
 * parser has classified the text, so a quoted `<tool_call>` cannot become one.
 */
export class ControlTokenUnescaper {
  private pending = "";
  private readonly markers: string[];

  constructor(private readonly tokens: readonly string[]) {
    this.markers = tokens.map(escapedControlToken).filter((marker) => marker !== "");
  }

  push(text: string): string {
    this.pending += text;
    const hold = this.ambiguousSuffix();
    if (hold === 0) {
      const out = unescapeControlTokensIn(this.pending, this.tokens);
      this.pending = "";
      return out;
    }
    const cut = this.pending.length - hold;
    const out = unescapeControlTokensIn(this.pending.slice(0, cut), this.tokens);
    this.pending = this.pending.slice(cut);
    return out;
  }

  flush(): string {
    const out = unescapeControlTokensIn(this.pending, this.tokens);
    this.pending = "";
    return out;
  }

  private ambiguousSuffix(): number {
    let hold = 0;
    for (const marker of this.markers) {
      const limit = Math.min(marker.length - 1, this.pending.length);
      for (let length = limit; length > hold; length--) {
        if (this.pending.endsWith(marker.slice(0, length))) {
          hold = length;
          break;
        }
      }
    }
    return hold;
  }
}

/**
 * Union of the template delimiters and the checkpoint's added tokens, longest
 * first so overlapping markers are replaced atomically. Deriving the second
 * half from `tokenizer.json` means new specials (vision/audio/FIM/...) are
 * guarded without editing a hardcoded list.
 */
export function mergeControlTokens(extra: readonly string[] | undefined): string[] {
  const all = new Set<string>(CONTROL_TOKENS);
  for (const token of extra ?? []) {
    if (token !== "") all.add(token);
  }
  return [...all].sort((a, b) => b.length - a.length);
}

interface ControlTokenPolicy {
  allowControlTokens: boolean;
  escapeControlTokens: boolean;
  controlTokens: readonly string[];
  warn: (message: string) => void;
}

/**
 * Neutralizes reserved structural strings in free-form text. Escaping is the
 * default because file contents, tool output, and replayed assistant turns may
 * legitimately contain them; rejecting would make the conversation permanently
 * unusable (the offending text is already in the history). `escapeControlTokens:
 * false` restores the strict 400 for callers that want to audit prompt text.
 */
function sanitizeControlTokens(text: string, where: string, opts: ControlTokenPolicy): string {
  if (opts.allowControlTokens) return text;
  const hit = opts.controlTokens.find((token) => text.includes(token));
  if (hit === undefined) return text;
  if (!opts.escapeControlTokens) {
    throw new HttpError(
      400,
      "control_token_injection",
      `${where} contains the reserved control token ${JSON.stringify(hit)}; ` +
        "escaping is disabled (QWEN4_ESCAPE_CONTROL_TOKENS=0). Remove it, or set " +
        "QWEN4_ALLOW_CONTROL_TOKENS=1 only for trusted debugging",
    );
  }
  opts.warn(`${where}: escaped reserved control token(s) in free-form text`);
  return escapeControlTokensIn(text, opts.controlTokens);
}

function normalizeMessages(
  value: unknown,
  opts: {
    guardToolResults: boolean
    allowControlTokens: boolean
    escapeControlTokens: boolean
    controlTokens: readonly string[]
    rejectRequired: boolean
    warn: (message: string) => void
  },
): NormalizedMessage[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new HttpError(400, "invalid_messages", "messages must be a non-empty array");
  }
  const out: NormalizedMessage[] = [];
  for (const [i, raw] of value.entries()) {
    const m = asRecord(raw, `messages[${i}]`);
    const role = normalizeRole(m["role"], `messages[${i}]`);
    const where = `messages[${i}]`;
    let content = contentToText(m["content"], `messages[${i}]`);

    // Tool results are data, not structure. Assistant text is included too:
    // replayed generated tokens must not be able to forge a turn boundary.
    if (role !== "tool" || opts.guardToolResults) {
      content = sanitizeControlTokens(content, where, opts);
    }

    const msg: NormalizedMessage = { role, content };
    if (role === "assistant") {
      const reasoning = m["reasoning_content"] ?? m["reasoning"];
      if (typeof reasoning === "string" && reasoning !== "") {
        msg.reasoning = sanitizeControlTokens(reasoning, `${where}.reasoning_content`, opts);
      }
    }
    if (typeof m["name"] === "string" && m["name"] !== "") msg.name = m["name"];
    if (role === "tool") {
      if (typeof m["tool_call_id"] !== "string" || m["tool_call_id"] === "") {
        throw new HttpError(400, "invalid_tool_call_id", `${where}: tool messages require tool_call_id`);
      }
      msg.tool_call_id = m["tool_call_id"];
    } else if (typeof m["tool_call_id"] === "string") {
      msg.tool_call_id = m["tool_call_id"];
    }
    if (role === "assistant") {
      const calls = normalizeToolCalls(m["tool_calls"], where);
      for (const call of calls) {
        for (const [key, value] of Object.entries(call.arguments)) {
          // String arguments are rendered verbatim inside `<parameter>`, so
          // they are another echo channel for generated control tokens.
          if (typeof value === "string") {
            call.arguments[key] = sanitizeControlTokens(
              value,
              `${where}.tool_calls[${call.id}].function.arguments.${key}`,
              opts,
            );
          }
        }
      }
      if (calls.length > 0) msg.tool_calls = calls;
    }
    out.push(msg);
  }
  return out;
}

/**
 * Reorders tool results and rejects orphans.
 *
 * OpenAI clients may batch tool results in any order. Qwen renders them under
 * one user turn without ids, so positional order is the only signal the model
 * gets. Unknown ids are kept (after the matched ones) and reported as warnings
 * rather than dropped, because dropping output silently is worse than a noisy
 * tool turn.
 */
export function reorderToolResults(
  messages: NormalizedMessage[],
  warn: (message: string) => void,
): NormalizedMessage[] {
  const out: NormalizedMessage[] = [];
  let i = 0;
  while (i < messages.length) {
    const msg = messages[i]!;
    if (msg.role === "assistant" && msg.tool_calls !== undefined) {
      out.push(msg);
      const expected = msg.tool_calls.map((tc) => tc.id);
      const following: NormalizedMessage[] = [];
      let j = i + 1;
      while (j < messages.length && messages[j]!.role === "tool") {
        following.push(messages[j]!);
        j++;
      }
      if (following.length === 0) {
        warn(`assistant message at index ${i} has tool_calls but no following tool results`);
      } else {
        const byId = new Map<string, NormalizedMessage[]>();
        for (const result of following) {
          const id = result.tool_call_id ?? "";
          const bucket = byId.get(id);
          if (bucket === undefined) byId.set(id, [result]);
          else bucket.push(result);
        }
        const ordered: NormalizedMessage[] = [];
        for (const id of expected) {
          const bucket = byId.get(id);
          const match = bucket?.shift();
          if (match === undefined) {
            warn(`missing tool result for tool_call id ${id}`);
          } else {
            ordered.push(match);
          }
        }
        const leftover = following.filter((m) => !ordered.includes(m));
        for (const m of leftover) {
          warn(`tool result ${m.tool_call_id ?? "<no id>"} does not match any tool_call; appended`);
          ordered.push(m);
        }
        out.push(...ordered);
      }
      i = j;
      continue;
    }
    if (msg.role === "tool") {
      throw new HttpError(
        422,
        "orphan_tool_result",
        "a tool message appears without a preceding assistant message containing tool_calls",
      );
    }
    out.push(msg);
    i++;
  }
  return out;
}

function normalizeTools(
  value: unknown,
  opts: { rejectRequired: boolean },
  warn: (message: string) => void,
): NormalizedTool[] {
  if (value === undefined || value === null) return [];
  if (!Array.isArray(value)) {
    throw new HttpError(400, "invalid_tools", "tools must be an array");
  }
  const out: NormalizedTool[] = [];
  const seen = new Set<string>();
  for (const [i, raw] of value.entries()) {
    const entry = asRecord(raw, `tools[${i}]`);
    const fn = isRecord(entry["function"]) ? entry["function"] : entry;
    const name = fn["name"];
    if (typeof name !== "string" || !TOOL_NAME_RE.test(name)) {
      throw new HttpError(
        400,
        "invalid_tool_name",
        `tools[${i}].function.name must match ${TOOL_NAME_RE.source}`,
      );
    }
    if (seen.has(name)) {
      throw new HttpError(400, "duplicate_tool", `duplicate tool name ${JSON.stringify(name)}`);
    }
    seen.add(name);

    let parameters: JSONSchema = { type: "object", properties: {} };
    if (fn["parameters"] !== undefined && fn["parameters"] !== null) {
      parameters = asRecord(fn["parameters"], `tools[${i}].function.parameters`) as JSONSchema;
    }
    if (parameters.type === undefined) parameters = { ...parameters, type: "object" };
    if (parameters.properties !== undefined && !isRecord(parameters.properties)) {
      throw new HttpError(
        400,
        "invalid_tool_schema",
        `tools[${i}].function.parameters.properties must be an object`,
      );
    }
    if (Array.isArray(parameters.required) && parameters.required.length > 0) {
      if (opts.rejectRequired) {
        throw new HttpError(
          422,
          "unsupported_schema",
          `tools[${i}] uses "required", which this engine profile does not support`,
        );
      }
      warn(
        `tools[${i}] (${name}) uses "required"; Qwen4 renders it as metadata, not a hard constraint`,
      );
    }
    out.push({
      name,
      description: typeof fn["description"] === "string" ? fn["description"] : undefined,
      parameters,
    });
  }
  return out;
}

function renderExtraKeys(value: unknown, handled: readonly string[]): string {
  if (!isRecord(value)) return "";
  let out = "";
  for (const [key, raw] of Object.entries(value)) {
    if (handled.includes(key)) continue;
    if (raw === undefined) continue;
    if (typeof raw === "object" && raw !== null) {
      out += `\n<${key}>${JSON.stringify(raw)}</${key}>`;
    } else {
      out += `\n<${key}>${String(raw)}</${key}>`;
    }
  }
  return out;
}

function renderToolPreamble(tools: NormalizedTool[]): string {
  if (tools.length === 0) return "";
  let out =
    "\n\n# Tools\n\nYou have access to the following functions:\n\n" +
    "<tools>";
  for (const tool of tools) {
    out += `\n<function>\n<name>${tool.name}</name>`;
    if (tool.description !== undefined) {
      out += `\n<description>${tool.description.trim()}</description>`;
    }
    out += "\n<parameters>";
    const props = tool.parameters.properties ?? {};
    for (const [paramName, fields] of Object.entries(props)) {
      out += "\n<parameter>";
      out += `\n<name>${paramName}</name>`;
      if (fields.type !== undefined) {
        out += `\n<type>${String(fields.type)}</type>`;
      }
      if (fields.description !== undefined) {
        out += `\n<description>${fields.description.trim()}</description>`;
      }
      out += renderExtraKeys(fields, ["name", "type", "description"]);
      out += "\n</parameter>";
    }
    out += renderExtraKeys(tool.parameters, ["type", "properties"]);
    out += "\n</parameters>";
    out += "\n</function>";
  }
  out += "\n</tools>";
  out +=
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" +
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\n" +
    "value_1\n</parameter>\n<parameter=example_parameter_2>\n" +
    "This is the value for the second parameter\nthat can span\nmultiple lines\n" +
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
    "- Function calls MUST follow the specified format: an inner <function=...></function> block " +
    "must be nested within <tool_call></tool_call> XML tags\n" +
    "- Required parameters MUST be specified\n" +
    "- You may provide optional reasoning for your function call in natural language BEFORE the " +
    "function call, but NOT after\n" +
    "- If there is no function call available, answer the question like normal with your current " +
    "knowledge and do not tell the user about function calls\n</IMPORTANT>";
  return out;
}

// Jinja's `tojson` (what the checkpoint template uses for non-string arguments)
// sorts keys, uses `, `/`: ` separators and HTML-escapes `<`, `>`, `&`, `'`.
function htmlSafeJson(value: unknown): string {
  const json = jsonWithSpaces(value).replaceAll("<", "\\u003c").replaceAll(">", "\\u003e")
    .replaceAll("&", "\\u0026")
    .replaceAll("'", "\\u0027");
  return json;
}

function jsonWithSpaces(value: unknown): string {
  if (value === null) return "null";
  if (typeof value === "string") return asciiJsonString(value);
  if (typeof value === "number") return Number.isFinite(value) ? JSON.stringify(value) : "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (Array.isArray(value)) return `[${value.map(jsonWithSpaces).join(", ")}]`;
  if (typeof value === "object") {
    const record = value as Record<string, unknown>;
    const fields = Object.keys(record)
      .sort()
      .map((key) => `${asciiJsonString(key)}: ${jsonWithSpaces(record[key])}`);
    return `{${fields.join(", ")}}`;
  }
  return "null";
}

// Python's json.dumps (and therefore Jinja's `tojson`) escapes non-ASCII by default.
function asciiJsonString(value: string): string {
  return JSON.stringify(value).replace(
    /[\u007f-\uffff]/g,
    (char) => `\\u${char.charCodeAt(0).toString(16).padStart(4, "0")}`,
  );
}

function renderArgumentValue(value: unknown): string {
  // Strings are rendered verbatim; everything else matches Jinja `tojson`.
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean" || value === null) {
    return JSON.stringify(value);
  }
  return htmlSafeJson(value);
}

export interface RenderedPrompt {
  prompt: string;
  systemPrefix: string;
}

export function renderQwen4PromptParts(
  messages: NormalizedMessage[],
  tools: NormalizedTool[],
  opts: { addGenerationPrompt?: boolean; thinking?: boolean } = {},
): RenderedPrompt {
  let system: string | undefined;
  let rest = messages;
  if (messages[0]?.role === "system") {
    system = messages[0].content;
    rest = messages.slice(1);
  }
  if (system === undefined && tools.length > 0) {
    system = "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";
  }

  let prompt = "";
  let systemPrefix = "";
  if (system !== undefined) {
    systemPrefix = `<|im_start|>system\n${system}${renderToolPreamble(tools)}<|im_end|>\n`;
    prompt += systemPrefix;
  }

  // The checkpoint template trims reasoning/content and appends content and
  // tool calls directly after `</think>` with no separator newline. Re-rendered
  // history must be byte-identical to the tokens the model generated, otherwise
  // the next request's LCP stops at this assistant turn and the prefix cache
  // falls back to the system snapshot.
  const thinkBlock = (reasoning: string | undefined): string =>
    `<think>${(reasoning ?? "").trim()}</think>`;

  for (let i = 0; i < rest.length; i++) {
    const msg = rest[i]!;
    const next = rest[i + 1];
    if (msg.role === "assistant" && msg.tool_calls !== undefined && msg.tool_calls.length > 0) {
      prompt += `<|im_start|>assistant\n${thinkBlock(msg.reasoning)}${msg.content.trim()}`;
      for (const tc of msg.tool_calls) {
        prompt += `<tool_call>\n<function=${tc.name}>\n`;
        for (const [key, value] of Object.entries(tc.arguments)) {
          prompt += `<parameter=${key}>\n${renderArgumentValue(value)}\n</parameter>\n`;
        }
        prompt += `</function>\n</tool_call>`;
      }
      prompt += `<|im_end|>\n`;
      continue;
    }
    if (msg.role === "tool") {
      if (rest[i - 1]?.role !== "tool") prompt += `<|im_start|>user\n`;
      prompt += `<tool_response>\n${msg.content}\n</tool_response>\n`;
      if (next?.role !== "tool") prompt += `<|im_end|>\n`;
      continue;
    }
    const role = msg.role === "developer" ? "system" : msg.role;
    if (role === "assistant") {
      prompt += `<|im_start|>assistant\n${thinkBlock(msg.reasoning)}${msg.content.trim()}<|im_end|>\n`;
    } else {
      prompt += `<|im_start|>${role}\n${msg.content}<|im_end|>\n`;
    }
  }

  if (opts.addGenerationPrompt !== false) {
    prompt += `<|im_start|>assistant\n`;
    prompt += opts.thinking === false ? NON_THINKING_PREFILL : "<think>";
  }
  return { prompt, systemPrefix };
}

export function renderQwen4Prompt(
  messages: NormalizedMessage[],
  tools: NormalizedTool[],
  opts: { addGenerationPrompt?: boolean; thinking?: boolean } = {},
): string {
  return renderQwen4PromptParts(messages, tools, opts).prompt;
}

function normalizeNumber(
  value: unknown,
  name: string,
  fallback: number,
  min: number,
  max: number,
): number {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new HttpError(400, "invalid_sampling_param", `${name} must be a finite number`, {
      param: name,
    });
  }
  return Math.min(max, Math.max(min, value));
}

function normalizeMaxTokens(value: unknown, maxCtx: number, name = "max_tokens"): number {
  if (value === undefined || value === null) return Math.min(DEFAULT_MAX_TOKENS, maxCtx);
  if (typeof value !== "number" || !Number.isInteger(value) || value < 1) {
    throw new HttpError(400, "invalid_max_tokens", `${name} must be a positive integer`, {
      param: name,
    });
  }
  // Clients commonly send a generation budget equal to (or above) the whole
  // context. Clamp it here; the remaining-room check below tightens it again.
  return Math.min(value, maxCtx);
}

export function normalizeStop(value: unknown): string[] {
  const raw: unknown[] =
    value === undefined || value === null ? [] : typeof value === "string" ? [value] : Array.isArray(value) ? value : [value];
  const out: string[] = [];
  for (const entry of raw) {
    if (typeof entry !== "string" || entry.length === 0) {
      throw new HttpError(400, "invalid_stop", "stop must be a string or an array of non-empty strings", {
        param: "stop",
      });
    }
    if (entry.length > MAX_STOP_LENGTH) {
      throw new HttpError(400, "invalid_stop", `stop sequences are limited to ${MAX_STOP_LENGTH} chars`, {
        param: "stop",
      });
    }
    out.push(entry);
  }
  for (const fallback of DEFAULT_STOP) {
    if (!out.includes(fallback)) out.push(fallback);
  }
  if (out.length > MAX_STOP_STRINGS) {
    throw new HttpError(400, "invalid_stop", `at most ${MAX_STOP_STRINGS} stop sequences are allowed`, {
      param: "stop",
    });
  }
  return out;
}

function readThinking(body: JsonRecord, fallback: boolean): boolean {
  if (typeof body["enable_thinking"] === "boolean") return body["enable_thinking"];
  const kwargs = body["chat_template_kwargs"];
  if (isRecord(kwargs) && typeof kwargs["enable_thinking"] === "boolean") {
    return kwargs["enable_thinking"];
  }
  if (body["reasoning_effort"] === "none" || body["reasoning_effort"] === "minimal") {
    return false;
  }
  return fallback;
}

export function estimateTokens(text: string): number {
  // Deliberately conservative: Qwen's tokenizer is ~3.5-4 bytes/token on
  // English and worse on CJK. This is only a guardrail, not billing.
  return Math.ceil(Buffer.byteLength(text, "utf8") / 4);
}

export function prepareChatRequest(
  body: unknown,
  options: Qwen4TemplateOptions = {},
): PreparedRequest {
  const req = asRecord(body, "request body");
  const maxCtx = options.maxCtx ?? DEFAULT_MAX_CTX;
  const model = typeof req["model"] === "string" && req["model"] !== "" ? req["model"] : options.modelId ?? DEFAULT_MODEL_ID;
  if (options.modelId !== undefined && model !== options.modelId) {
    throw new HttpError(404, "model_not_found", `model ${JSON.stringify(model)} is not loaded`, {
      param: "model",
    });
  }

  const warnings: string[] = [];
  const warn = (message: string): void => {
    warnings.push(message);
  };

  const allowControlTokens =
    options.allowControlTokens ?? process.env["QWEN4_ALLOW_CONTROL_TOKENS"] === "1";
  // Escaping is the default: file/tool content and replayed assistant turns may
  // contain reserved strings without bricking the conversation. Set
  // QWEN4_ESCAPE_CONTROL_TOKENS=0 to restore the strict 400.
  const escapeControlTokens =
    options.escapeControlTokens ?? process.env["QWEN4_ESCAPE_CONTROL_TOKENS"] !== "0";
  const controlTokens = mergeControlTokens(options.controlTokens);
  const guardToolResults = options.guardToolResults ?? true;

  const messages = normalizeMessages(req["messages"], {
    guardToolResults,
    allowControlTokens,
    escapeControlTokens,
    controlTokens,
    rejectRequired: options.rejectToolSchemaRequired ?? false,
    warn,
  });

  const toolChoice = req["tool_choice"];
  let tools = normalizeTools(
    req["tools"],
    { rejectRequired: options.rejectToolSchemaRequired ?? false },
    warn,
  );
  if (toolChoice !== undefined && toolChoice !== null) {
    if (toolChoice === "none") {
      if (tools.length > 0) warn("tool_choice=none: tool definitions were omitted from the prompt");
      tools = [];
    } else if (toolChoice !== "auto") {
      throw new HttpError(
        422,
        "unsupported_tool_choice",
        'only tool_choice="auto" or "none" is supported by this engine profile',
        { param: "tool_choice" },
      );
    }
  }

  const ordered = reorderToolResults(messages, warn);

  const temperature = normalizeNumber(
    req["temperature"],
    "temperature",
    DEFAULT_TEMPERATURE,
    MIN_TEMPERATURE,
    MAX_TEMPERATURE,
  );
  if (typeof req["temperature"] === "number" && req["temperature"] !== temperature) {
    warn(`temperature clamped to ${temperature}`);
  }
  const topP = normalizeNumber(req["top_p"], "top_p", DEFAULT_TOP_P, 0.01, 1);
  const topK = Math.round(normalizeNumber(req["top_k"], "top_k", DEFAULT_TOP_K, 1, 200));
  // OpenAI-compatible clients split across `max_tokens` (legacy),
  // `max_completion_tokens` (current) and `max_output_tokens`. Prefer them in
  // that order so Zed's model config is not silently ignored.
  const maxTokenKey = req["max_tokens"] !== undefined
    ? "max_tokens"
    : req["max_completion_tokens"] !== undefined
      ? "max_completion_tokens"
      : req["max_output_tokens"] !== undefined ? "max_output_tokens" : "max_tokens";
  const rawMaxTokens = req[maxTokenKey];
  const maxTokens = normalizeMaxTokens(rawMaxTokens, maxCtx, maxTokenKey);
  if (typeof rawMaxTokens === "number" && rawMaxTokens > maxCtx) {
    warn(`${maxTokenKey} ${rawMaxTokens} exceeds context ${maxCtx}; clamped`);
  }
  const preserveThinking = req["preserve_thinking"] !== false;
  if (!preserveThinking) {
    warn("preserve_thinking=false invalidates the KV prefix cache on every new user message");
  }
  const thinking = readThinking(req, options.defaultThinking ?? true);
  const stream = req["stream"] === true;
  const streamOptions = isRecord(req["stream_options"]) ? req["stream_options"] : {};
  const includeUsage = streamOptions["include_usage"] === true;

  const rendered = renderQwen4PromptParts(ordered, tools, {
    addGenerationPrompt: options.addGenerationPrompt,
    thinking,
  });
  const prompt = rendered.prompt;
  const stop = normalizeStop(req["stop"]);
  const promptTokensEstimate = estimateTokens(prompt);

  // A prompt that cannot fit is a hard error; a merely optimistic max_tokens is
  // clamped so clients that always ask for a large budget (e.g. agent tools)
  // still work instead of failing every turn with 413.
  if (promptTokensEstimate >= maxCtx) {
    throw new HttpError(
      413,
      "context_length_exceeded",
      `prompt (~${promptTokensEstimate} tokens) leaves no room in engine context ${maxCtx}; ` +
        "restart the engine with the GPU free (startup log shows 'arena: ctx=') to get 16k/32k",
    );
  }
  let effectiveMaxTokens = maxTokens;
  if (promptTokensEstimate + maxTokens > maxCtx) {
    effectiveMaxTokens = Math.max(1, maxCtx - promptTokensEstimate);
    warn(`max_tokens clamped to ${effectiveMaxTokens} to fit context ${maxCtx}`);
  }

  const toolSchemas: Record<string, JSONSchema> = {};
  for (const tool of tools) toolSchemas[tool.name] = tool.parameters;

  return {
    model,
    prompt,
    systemPrefix: rendered.systemPrefix,
    stop,
    temperature,
    top_p: topP,
    top_k: topK,
    max_tokens: effectiveMaxTokens,
    preserve_thinking: preserveThinking,
    thinking,
    toolSchemas,
    warnings,
    promptTokensEstimate,
    stream,
    includeUsage,
    messages: ordered,
    tools,
  };
}
