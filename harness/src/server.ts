/**
 * Bun gateway + HUD server.
 *
 *   GET  /v1                   API index (never a bare 404)
 *   POST /v1/chat/completions  OpenAI-compatible (stream + non-stream)
 *   GET  /v1/models[,/:id]
 *   GET  /healthz
 *   GET  /hud                  single-file telemetry HUD
 *   GET  /debug/requests       recent raw HTTP exchanges (debug mode)
 *   POST /debug/enable         toggle debug capture at runtime
 *   POST /debug/clear          drop captured exchanges
 *   GET  /control/engine       engine supervisor state (pid, ctx, log tail)
 *   POST /control/engine/{start,stop,restart}
 *   WS   /ws/telemetry         10 Hz merged engine/session/hardware frames
 *
 * The bare-metal engine only ever sees rendered prompts and NDJSON token
 * frames; all chat/tool semantics live here.
 */

import type { ServerWebSocket } from "bun";
import { DebugLog, type DebugEntry } from "./debug-log";
import { EngineClient, type CachePolicy, type InferenceEngine } from "./engine-client";
import { EngineSupervisor, type EngineControl } from "./engine-supervisor";
import { HttpError, errorBody } from "./errors";
import { HwMetrics, type HwSnapshot } from "./hw-metrics";
import {
  MAX_BODY_BYTES,
  DEFAULT_ENGINE_SOCKET,
  DEFAULT_MAX_CTX,
  ENGINE_ERROR_STATUS,
  PROTOCOL_VERSION,
  fallbackMeta,
  type DoneFrame,
  type EngineMeta,
  type ErrorFrame,
  type CacheAction,
} from "./protocol";
import { Qwen4StreamParser, type ParserEvent, type ParsedToolCall } from "./qwen4-parser";
import {
  ControlTokenUnescaper,
  mergeControlTokens,
  prepareChatRequest,
  unescapeControlTokensIn,
  type PreparedRequest,
} from "./qwen4-template";
import { TelemetryHub, type TelemetryView } from "./telemetry";
import { Qwen4Tokenizer, type TextTokenizer } from "./tokenizer";

const hudHtml = await Bun.file(new URL("./hud.html", import.meta.url)).text();

const CORS_HEADERS: Record<string, string> = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "authorization, content-type, x-api-key",
  "access-control-allow-methods": "GET, POST, OPTIONS",
};

const CACHE_ACTIONS = new Set([
  "state",
  "snap",
  "load",
  "pin",
  "unpin",
  "drop",
  "clear",
  "purge",
  "prune",
  "policy",
]);

export interface GatewayConfig {
  port?: number;
  hostname?: string;
  /** Inject a fake engine for tests; otherwise a UDS client is created. */
  engine?: InferenceEngine;
  engineSocket?: string;
  apiKey?: string;
  /** Exact BPE encoder for prompt IDs. Omit to disable prompt_ids. */
  tokenizer?: TextTokenizer | null;
  tokenizerPath?: string;
  maxBodyBytes?: number;
  allowControlTokens?: boolean;
  guardToolResults?: boolean;
  defaultThinking?: boolean;
  thinkOpen?: string[];
  thinkClose?: string;
  modelId?: string;
  maxCtx?: number;
  enforceModel?: boolean;
  hw?: HwMetrics | null;
  hwMetrics?: boolean;
  hwIntervalMs?: number;
  telemetryIntervalMs?: number;
  engineReadyTimeoutMs?: number;
  /** Capture raw HTTP exchanges for the HUD debug panel (env: QWEN4_DEBUG=1). */
  debug?: boolean;
  /** Engine lifecycle control; `false` disables it (env: QWEN4_CONTROL=0). */
  control?: EngineControl | false;
  /** Max requests waiting behind the single engine slot (env: QWEN4_QUEUE_DEPTH=6). */
  queueDepth?: number;
}

export interface Gateway {
  server: ReturnType<typeof Bun.serve>;
  url: string;
  port: number;
  engine: InferenceEngine;
  hub: TelemetryHub;
  hw: HwMetrics | null;
  debug: DebugLog;
  control: EngineControl | null;
  queue: SlotQueue;
  stop(): Promise<void>;
}

interface ChatCompletionId {
  id: string;
  created: number;
}

export type QueueStatus = "queued" | "active" | "cancelling";

interface QueueItem {
  id: string;
  enqueuedAt: number;
  promptTokens: number;
  label: string;
  status: QueueStatus;
  cancel?: (err: HttpError) => void;
}

interface QueueWaiter {
  item: QueueItem;
  resolve: () => void;
  reject: (err: HttpError) => void;
}

/** A single engine slot with a bounded FIFO of waiting requests. */
export class SlotQueue {
  private activeItem: QueueItem | null = null;
  private readonly waiting: QueueWaiter[] = [];

  constructor(private readonly maxDepth: number) {}

  get depth(): number {
    return this.waiting.length;
  }

  get busy(): boolean {
    return this.activeItem !== null;
  }

  get activeId(): string | null {
    return this.activeItem?.id ?? null;
  }

  snapshot(): Array<Record<string, unknown>> {
    const now = Date.now();
    const items = this.activeItem === null
      ? this.waiting.map((w) => w.item)
      : [this.activeItem, ...this.waiting.map((w) => w.item)];
    return items.map((item) => ({
      id: item.id,
      enqueued_at: item.enqueuedAt,
      prompt_tokens: item.promptTokens,
      label: item.label,
      status: item.status,
      wait_ms: Math.max(0, now - item.enqueuedAt),
    }));
  }

  /**
   * Acquire the engine slot. Returns null when the queue is full (caller -> 429).
   * `wait` resolves once this item becomes active; `cancel` removes a still-
   * waiting item and rejects its wait.
   */
  acquire(item: QueueItem): { wait: Promise<void>; cancel: (err: HttpError) => void } | null {
    if (this.activeItem === null) {
      item.status = "active";
      this.activeItem = item;
      return { wait: Promise.resolve(), cancel: () => {} };
    }
    if (this.waiting.length >= this.maxDepth) return null;

    let resolveFn!: () => void;
    let rejectFn!: (err: HttpError) => void;
    const wait = new Promise<void>((resolve, reject) => {
      resolveFn = resolve;
      rejectFn = reject;
    });
    const waiter: QueueWaiter = { item, resolve: resolveFn, reject: rejectFn };
    const cancel = (err: HttpError): void => {
      const index = this.waiting.indexOf(waiter);
      if (index < 0) return;
      this.waiting.splice(index, 1);
      item.status = "cancelling";
      rejectFn(err);
    };
    item.status = "queued";
    item.cancel = cancel;
    this.waiting.push(waiter);
    return { wait, cancel };
  }

  /** Cancel a queued (not yet dispatched) request by id. */
  cancelQueued(id: string): boolean {
    const waiter = this.waiting.find((w) => w.item.id === id);
    if (waiter === undefined) return false;
    waiter.item.cancel?.(new HttpError(499, "client_cancelled", "queued request cancelled"));
    return true;
  }

  /** Mark the active request as cancelling while the engine unwinds. */
  markCancelling(id: string): void {
    if (this.activeItem !== null && this.activeItem.id === id) this.activeItem.status = "cancelling";
  }

  /** Release the slot; promote the next waiting request, or go idle. */
  release(): void {
    this.activeItem = null;
    while (this.waiting.length > 0) {
      const waiter = this.waiting.shift()!;
      if (waiter.item.status === "cancelling") continue;
      waiter.item.status = "active";
      waiter.item.cancel = undefined;
      this.activeItem = waiter.item;
      waiter.resolve();
      return;
    }
  }
}

function json(body: unknown, status = 200, extraHeaders: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json; charset=utf-8", ...CORS_HEADERS, ...extraHeaders },
  });
}

function jsonError(err: unknown, extraHeaders: Record<string, string> = {}): Response {
  const { status, body } = errorBody(err);
  const headers = err instanceof HttpError ? { ...(err.headers ?? {}), ...extraHeaders } : extraHeaders;
  return json(body, status, headers);
}

function safeEqual(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

function bearerToken(req: Request, url: URL): string {
  const header = req.headers.get("authorization");
  if (header !== null) {
    const match = /^Bearer\s+(.+)$/i.exec(header.trim());
    if (match !== null) return match[1]!.trim();
  }
  const apiKeyHeader = req.headers.get("x-api-key");
  if (apiKeyHeader !== null && apiKeyHeader !== "") return apiKeyHeader.trim();
  return url.searchParams.get("token") ?? "";
}

async function readBody(req: Request, maxBytes: number): Promise<string> {
  const declared = req.headers.get("content-length");
  if (declared !== null) {
    const length = Number(declared);
    if (Number.isFinite(length) && length > maxBytes) {
      throw new HttpError(413, "request_too_large", `request body exceeds ${maxBytes} bytes`);
    }
  }
  const buffer = await req.arrayBuffer();
  if (buffer.byteLength > maxBytes) {
    throw new HttpError(413, "request_too_large", `request body exceeds ${maxBytes} bytes`);
  }
  return new TextDecoder().decode(buffer);
}

function warningsHeader(warnings: string[]): Record<string, string> {
  if (warnings.length === 0) return {};
  const value = warnings
    .join(" | ")
    .replace(/[^\x20-\x7E]/g, "?")
    .slice(0, 1800);
  return { "x-qwen4-warnings": value };
}

function engineErrorStatus(code: string): number {
  return ENGINE_ERROR_STATUS[code] ?? 502;
}

/** Short client tag for the queue/telemetry (e.g. "zed", "curl"). */
function clientLabel(req: Request): string {
  const ua = req.headers.get("user-agent") ?? "";
  if (/zed/i.test(ua)) return "zed";
  if (/curl/i.test(ua)) return "curl";
  return ua === "" ? "http" : ua.slice(0, 24);
}

function finishReasonFor(done: DoneFrame, toolCalls: ParsedToolCall[]): string {
  if (toolCalls.length > 0) return "tool_calls";
  switch (done.reason) {
    case "length":
      return "length";
    case "error":
      return "error";
    case "abort":
    case "stop":
    default:
      return "stop";
  }
}

export async function createGateway(config: GatewayConfig = {}): Promise<Gateway> {
  const maxBodyBytes = config.maxBodyBytes ?? MAX_BODY_BYTES;
  const apiKey = config.apiKey ?? process.env["QWEN4_API_KEY"];
  const defaultThinking =
    config.defaultThinking ?? (process.env["QWEN4_DEFAULT_THINKING"] !== "0");
  const thinkClose = config.thinkClose ?? process.env["QWEN4_THINK_CLOSE"];
  const thinkOpenEnv = process.env["QWEN4_THINK_OPEN"];
  const thinkOpen =
    config.thinkOpen ??
    (thinkOpenEnv === undefined || thinkOpenEnv === ""
      ? undefined
      : thinkOpenEnv.split("|").filter((entry) => entry !== ""));
  const tokenizerPath = config.tokenizerPath ?? process.env["QWEN4_TOKENIZER"];
  let tokenizer: TextTokenizer | null;
  if (config.tokenizer !== undefined) {
    tokenizer = config.tokenizer;
  } else if (tokenizerPath !== undefined && tokenizerPath !== "") {
    try {
      tokenizer = await Qwen4Tokenizer.load(tokenizerPath);
      console.log(`[tokenizer] loaded ${tokenizerPath}`);
    } catch (err) {
      console.warn(
        `[tokenizer] failed to load ${tokenizerPath}: ${err instanceof Error ? err.message : String(err)}`,
      );
      tokenizer = null;
    }
  } else {
    tokenizer = null;
  }
  // The prompt escapes reserved strings with a ZWNJ; the response path reverses
  // those escapes after parsing. Both sides use the same merged token set.
  const controlTokens = mergeControlTokens(tokenizer?.addedTokens);
  const hub = new TelemetryHub();
  const slots = new SlotQueue(
    config.queueDepth ?? Number(process.env["QWEN4_QUEUE_DEPTH"] ?? 6),
  );
  const debugMaxBytes = Number(process.env["QWEN4_DEBUG_MAX_BYTES"] ?? "");
  const debug = new DebugLog(
    config.debug ??
      (process.env["QWEN4_DEBUG"] === "1" || process.env["QWEN4_DEBUG"] === "true"),
    Number.isFinite(debugMaxBytes) && debugMaxBytes > 0
      ? { maxBodyBytes: debugMaxBytes }
      : {},
  );
  const enforceModel = config.enforceModel ?? process.env["QWEN4_ENFORCE_MODEL"] === "1";
  const ownsEngine = config.engine === undefined;
  const engine =
    config.engine ??
    new EngineClient({
      path: config.engineSocket ?? process.env["QWEN4_ENGINE_SOCKET"] ?? DEFAULT_ENGINE_SOCKET,
      onStatus: (connected, meta) => {
        if (!connected) {
          hub.cacheState(null);
          console.warn(`[engine] disconnected${meta === null ? "" : ` (${meta.model_id})`}`);
        } else if (meta !== null) {
          console.log(
            `[engine] ready model=${meta.model_id} quant=${meta.quant} ctx=${meta.max_ctx}`,
          );
          void engine
            .cache("state")
            .then((state) => hub.cacheState(state))
            .catch(() => {});
          if (meta.max_ctx < 16384) {
            console.warn(
              `[engine] ctx=${meta.max_ctx} is small; agent prompts (Zed system+tools) often exceed it. ` +
                "Free VRAM and restart (both engines auto-size from the boot-time VRAM plan; " +
                "watch for 'arena: ctx='). GGUF also honors QWEN4_CTX as an override.",
            );
          }
        }
      },
      onCacheState: (frame) => hub.cacheState(frame),
      firstFrameMs: Number(process.env["QWEN4_ENGINE_FIRST_FRAME_MS"] ?? 60000),
      cancelGraceMs: Number(process.env["QWEN4_CANCEL_GRACE_MS"] ?? 5000),
    });
  if (ownsEngine) {
    void (engine as EngineClient).connect().catch((err: unknown) => {
      console.warn(
        `[engine] initial connect failed: ${err instanceof Error ? err.message : String(err)}`,
      );
    });
  }

  let control: EngineControl | null;
  if (config.control === false) {
    control = null;
  } else if (config.control !== undefined) {
    control = config.control;
  } else if (ownsEngine && process.env["QWEN4_CONTROL"] !== "0") {
    const repoRoot = new URL("../../", import.meta.url).pathname;
    const home = process.env["HOME"] ?? "";
    control = new EngineSupervisor({
      bin: process.env["QWEN4_ENGINE_BIN"] ?? `${repoRoot}bin/qwen4_serve`,
      core: process.env["QWEN4_CORE"] ?? `${home}/qwen4/qwen4_core.q4e`,
      tokenizerBin: process.env["QWEN4_TOKENIZER_BIN"] ?? `${repoRoot}build/tokenizer.bin`,
      socket: config.engineSocket ?? process.env["QWEN4_ENGINE_SOCKET"] ?? DEFAULT_ENGINE_SOCKET,
      threads: Number(process.env["QWEN4_THREADS"] ?? 6) || 6,
      allowSwap: process.env["QWEN4_ALLOW_SWAP"] !== "0",
      cwd: repoRoot,
      isConnected: () => engine.connected,
    });
  } else {
    control = null;
  }

  let hw: HwMetrics | null;
  if (config.hw !== undefined) hw = config.hw;
  else if (config.hwMetrics === false) hw = null;
  else hw = new HwMetrics({ intervalMs: config.hwIntervalMs ?? 500 });
  hw?.start();

  const clients = new Set<ServerWebSocket<unknown>>();
  const startedAt = Date.now();

  function currentMeta(): EngineMeta {
    if (engine.meta !== null) return engine.meta;
    const meta = fallbackMeta();
    if (config.modelId !== undefined) meta.model_id = config.modelId;
    if (config.maxCtx !== undefined) meta.max_ctx = config.maxCtx;
    return meta;
  }

  function controlView(): Record<string, unknown> {
    if (control === null) return { supported: false };
    const s = control.status();
    return {
      supported: true,
      state: s.state,
      pid: s.pid,
      ready: s.ready,
      ctx: s.ctx,
      started_at: s.started_at,
      uptime_s: s.uptime_s,
      socket: s.socket,
      core: s.core ?? null,
      artifacts: s.artifacts ?? [],
      error: s.error,
      last_line: s.last_line,
      log: s.log.slice(-40),
    };
  }

  function telemetryFrame(): Record<string, unknown> {
    const view: TelemetryView = hub.view();
    const meta: EngineMeta = currentMeta();
    return {
      ts: Date.now(),
      uptime_s: Math.round((Date.now() - startedAt) / 1000),
      protocol: PROTOCOL_VERSION,
      engine: {
        connected: engine.connected,
        model_id: meta.model_id,
        quant: meta.quant,
        max_ctx: meta.max_ctx,
        engine_version: meta.engine_version,
      },
      session: view.last,
      sessions: view.sessions,
      totals: view.totals,
      spark: view.spark,
      cache: view.cache,
      queue: slots.snapshot(),
      debug: { enabled: debug.enabled, count: debug.count },
      control: controlView(),
      hw: (hw?.snapshot() ?? null) as HwSnapshot | null,
    };
  }

  function authorized(req: Request, url: URL): boolean {
    if (apiKey === undefined || apiKey === "") return true;
    return safeEqual(bearerToken(req, url), apiKey);
  }

  function unauthorized(): Response {
    return json(
      { error: { message: "invalid API key", type: "authentication_error", code: "invalid_api_key" } },
      401,
      { "www-authenticate": "Bearer" },
    );
  }

  async function handleChat(req: Request, entry: DebugEntry | null): Promise<Response> {
    const raw = await readBody(req, maxBodyBytes);
    debug.setRequestBody(entry, raw);
    let body: unknown;
    try {
      body = JSON.parse(raw);
    } catch (err) {
      throw new HttpError(400, "invalid_json", "request body is not valid JSON", { cause: err });
    }

    if (engine.waitForReady !== undefined) {
      await engine.waitForReady(config.engineReadyTimeoutMs ?? 5000);
    } else if (!engine.connected) {
      throw new HttpError(503, "engine_unavailable", "engine is not connected");
    }

    const meta = engine.meta;
    const maxCtx = meta?.max_ctx ?? config.maxCtx ?? DEFAULT_MAX_CTX;
    const templateOptions = {
      modelId: enforceModel ? meta?.model_id ?? config.modelId ?? undefined : undefined,
      maxCtx,
      allowControlTokens: config.allowControlTokens,
      guardToolResults: config.guardToolResults,
      controlTokens,
      defaultThinking,
    };
    const prepared = prepareChatRequest(body, templateOptions);
    const promptIds = tokenizer?.encode(prepared.prompt);
    const promptTokens = promptIds?.length ?? prepared.promptTokensEstimate;
    let snapshotAt = 0;
    if (tokenizer !== null && prepared.systemPrefix !== "") {
      const prefixIds = tokenizer.encode(prepared.systemPrefix);
      if (prefixIds.length > 0 && (promptIds === undefined || prefixIds.length <= promptIds.length)) {
        snapshotAt = prefixIds.length;
      }
    }
    if (promptIds !== undefined) {
      if (promptIds.length >= maxCtx) {
        throw new HttpError(
          413,
          "context_length_exceeded",
          `prompt (${promptIds.length} tokens) leaves no room in engine context ${maxCtx}; ` +
            "restart the engine with the GPU free (startup log shows 'arena: ctx=') to get 16k/32k",
        );
      }
      if (promptIds.length + prepared.max_tokens > maxCtx) {
        const clamped = Math.max(1, maxCtx - promptIds.length);
        prepared.max_tokens = clamped;
        prepared.warnings.push(
          `max_tokens clamped to ${clamped} to fit the exact prompt (${promptIds.length} tokens)`,
        );
      }
    }

    const completion: ChatCompletionId = {
      id: `chatcmpl-${crypto.randomUUID().replaceAll("-", "")}`,
      created: Math.floor(Date.now() / 1000),
    };
    const reqId = `req_${crypto.randomUUID().replaceAll("-", "")}`;
    const headers = warningsHeader(prepared.warnings);

    // Single engine slot: queue instead of racing requests into the engine.
    // The watchdog arms only when generate() is actually dispatched (below).
    const job: QueueItem = {
      id: reqId,
      enqueuedAt: Date.now(),
      promptTokens,
      label: clientLabel(req),
      status: "queued",
    };
    const granted = slots.acquire(job);
    if (granted === null) {
      throw new HttpError(429, "queue_full", `engine is busy; queue is full (${slots.depth} waiting)`, {
        headers: { "retry-after": "5" },
      });
    }
    const queuedAbort = (): void => {
      granted.cancel(new HttpError(499, "client_cancelled", "client aborted while queued"));
    };
    if (req.signal.aborted) {
      queuedAbort();
    }
    req.signal.addEventListener("abort", queuedAbort, { once: true });
    try {
      await granted.wait;
    } catch (err) {
      req.signal.removeEventListener("abort", queuedAbort);
      throw err;
    }
    req.signal.removeEventListener("abort", queuedAbort);

    let released = false;
    const release = (): void => {
      if (released) return;
      released = true;
      slots.release();
    };
    if (req.signal.aborted) {
      release();
      throw new HttpError(499, "client_cancelled", "client aborted");
    }

    hub.begin(reqId, {
      model: prepared.model,
      promptTokens,
      maxTokens: prepared.max_tokens,
    });

    try {
      if (prepared.stream) {
        return streamCompletion(
          engine,
          prepared,
          promptIds,
          promptTokens,
          snapshotAt,
          completion,
          reqId,
          req.signal,
          headers,
          entry,
          release,
        );
      }
      return await collectCompletion(
        engine,
        prepared,
        promptIds,
        promptTokens,
        snapshotAt,
        completion,
        reqId,
        req.signal,
        headers,
        release,
      );
    } catch (err) {
      release();
      throw err;
    }
  }

  function streamCompletion(
    activeEngine: InferenceEngine,
    prepared: PreparedRequest,
    promptIds: number[] | undefined,
    promptTokens: number,
    snapshotAt: number,
    completion: ChatCompletionId,
    reqId: string,
    signal: AbortSignal,
    extraHeaders: Record<string, string>,
    entry: DebugEntry | null,
    release: () => void,
  ): Response {
    const encoder = new TextEncoder();
    const parser = new Qwen4StreamParser({
      thinking: prepared.thinking,
      toolSchemas: prepared.toolSchemas,
      thinkOpen: activeEngine.meta?.think_open ? [activeEngine.meta.think_open] : thinkOpen,
      thinkClose: activeEngine.meta?.think_close ?? thinkClose,
      unescapeArgumentStrings: (text) => unescapeControlTokensIn(text, controlTokens),
    });
    const reasoningOut = new ControlTokenUnescaper(controlTokens);
    const contentOut = new ControlTokenUnescaper(controlTokens);
    let closed = false;
    let finished = false;
    let toolCallIndex = 0;
    const toolCalls: ParsedToolCall[] = [];
    let completionTokens = 0;
    let sawError = false;
    let sawEnd = false;

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        const writeRaw = (text: string): void => {
          if (closed) return;
          try {
            controller.enqueue(encoder.encode(text));
            debug.appendResponse(entry, text);
          } catch {
            closed = true;
          }
        };
        const send = (payload: unknown): void => {
          writeRaw(`data: ${JSON.stringify(payload)}\n\n`);
        };
        const close = (): void => {
          if (closed) return;
          closed = true;
          debug.markFinished(entry);
          try {
            controller.close();
          } catch {
            // already closed by the consumer
          }
        };
        const chunk = (delta: Record<string, unknown>, finishReason: string | null = null) => ({
          id: completion.id,
          object: "chat.completion.chunk",
          created: completion.created,
          model: prepared.model,
          choices: [{ index: 0, delta, finish_reason: finishReason }],
        });

        const flushReasoning = (): void => {
          const text = reasoningOut.flush();
          if (text !== "") send(chunk({ reasoning_content: text }));
        };
        const flushContent = (): void => {
          const text = contentOut.flush();
          if (text !== "") send(chunk({ content: text }));
        };

        const emit = (events: ParserEvent[]): void => {
          for (const event of events) {
            switch (event.type) {
              case "reasoning": {
                const text = reasoningOut.push(event.text);
                if (text !== "") send(chunk({ reasoning_content: text }));
                break;
              }
              case "content": {
                // Content begins after `</think>`: flush reasoning first so a
                // held-back escape suffix cannot arrive out of order.
                flushReasoning();
                const text = contentOut.push(event.text);
                if (text !== "") send(chunk({ content: text }));
                break;
              }
              case "tool_call": {
                flushReasoning();
                flushContent();
                toolCalls.push(event.tool);
                send(
                  chunk({
                    tool_calls: [
                      {
                        index: toolCallIndex++,
                        id: event.tool.id,
                        type: "function",
                        function: {
                          name: event.tool.name,
                          arguments: event.tool.rawArguments,
                        },
                      },
                    ],
                  }),
                );
                break;
              }
              case "end":
                flushReasoning();
                flushContent();
                sawEnd = true;
                break;
              case "error": {
                flushReasoning();
                flushContent();
                sawError = true;
                send(event.error.toJSON());
                break;
              }
            }
          }
        };

        const finish = (done: DoneFrame): void => {
          // Release on the engine terminal even if the client already aborted.
          release();
          if (finished) return;
          finished = true;
          emit(parser.finish());
          flushReasoning();
          flushContent();
          const reason = sawError && toolCalls.length === 0 ? "error" : finishReasonFor(done, toolCalls);
          hub.finish(reqId, {
            reason,
            tokens: done.tokens ?? completionTokens,
            promptTokens: done.prompt_tokens,
            elapsedMs: done.elapsed_ms,
            errorCode: sawError ? "tool_parse_error" : undefined,
          });
          send(chunk({}, reason));
          if (prepared.includeUsage) {
            const usedPromptTokens = done.prompt_tokens ?? promptTokens;
            const outputTokens = done.tokens ?? completionTokens;
            send({
              id: completion.id,
              object: "chat.completion.chunk",
              created: completion.created,
              model: prepared.model,
              choices: [],
              usage: {
                prompt_tokens: usedPromptTokens,
                completion_tokens: outputTokens,
                total_tokens: usedPromptTokens + outputTokens,
              },
            });
          }
          writeRaw("data: [DONE]\n\n");
          close();
          release();
        };

        const fail = (frame: ErrorFrame): void => {
          release();
          if (finished) return;
          finished = true;
          flushReasoning();
          flushContent();
          hub.fail(reqId, frame.code);
          send({
            error: {
              message: frame.message,
              type: "server_error",
              code: frame.code,
            },
          });
          writeRaw("data: [DONE]\n\n");
          close();
        };

        // OpenAI clients expect a role delta before any content.
        send(chunk({ role: "assistant", content: "" }));

        const abort = (): void => {
          if (finished) return;
          finished = true;
          slots.markCancelling(reqId);
          activeEngine.cancel(reqId);
          hub.fail(reqId, "client_cancelled");
          close();
          // Do not release here: wait for the engine's terminal frame.
        };
        if (signal.aborted) {
          abort();
          return;
        }
        signal.addEventListener("abort", abort, { once: true });

        try {
          activeEngine.generate(
            reqId,
            {
              prompt: prepared.prompt,
              ...(promptIds === undefined ? {} : { prompt_ids: promptIds }),
              ...(snapshotAt > 0 ? { snapshot_at: snapshotAt } : {}),
              temperature: prepared.temperature,
              top_p: prepared.top_p,
              top_k: prepared.top_k,
              max_tokens: prepared.max_tokens,
              stop: prepared.stop,
              preserve_thinking: prepared.preserve_thinking,
            },
            {
              onToken: (frame) => {
                if (finished) return;
                completionTokens += frame.n_tokens ?? 1;
                hub.token(reqId, {
                  n: frame.n_tokens ?? 1,
                  prefillDone: frame.is_prefill_done,
                  kvUsed: frame.kv_used,
                  kvHitPct: frame.kv_hit_pct,
                  phase: parser.phase,
                });
                emit(parser.feed(frame.text));
              },
              onProgress: (frame) => {
                if (!finished) hub.progress(reqId, frame.done, frame.total);
              },
              onPrefix: (frame) => {
                if (!finished) hub.prefix(reqId, frame);
              },
              onDone: (frame) => finish(frame),
              onError: (frame) => fail(frame),
            },
          );
        } catch (err) {
          fail({
            op: "err",
            req_id: reqId,
            code: "engine_write_failed",
            message: err instanceof Error ? err.message : String(err),
            fatal: true,
          });
        }
        if (sawEnd) {
          // Defensive: the engine should send `done`, but a stop token seen
          // inside the text means generation is over regardless.
          finish({ op: "done", req_id: reqId, reason: "stop" });
        }
      },
      cancel() {
        if (!finished) {
          finished = true;
          slots.markCancelling(reqId);
          activeEngine.cancel(reqId);
          hub.fail(reqId, "client_cancelled");
        }
        closed = true;
        debug.markFinished(entry);
      },
    });

    return new Response(stream, {
      status: 200,
      headers: {
        "content-type": "text/event-stream; charset=utf-8",
        "cache-control": "no-cache, no-transform",
        connection: "keep-alive",
        "x-accel-buffering": "no",
        "x-request-id": completion.id,
        ...CORS_HEADERS,
        ...extraHeaders,
      },
    });
  }

  async function collectCompletion(
    activeEngine: InferenceEngine,
    prepared: PreparedRequest,
    promptIds: number[] | undefined,
    promptTokens: number,
    snapshotAt: number,
    completion: ChatCompletionId,
    reqId: string,
    signal: AbortSignal,
    extraHeaders: Record<string, string>,
    release: () => void,
  ): Promise<Response> {
    const parser = new Qwen4StreamParser({
      thinking: prepared.thinking,
      toolSchemas: prepared.toolSchemas,
      thinkOpen: activeEngine.meta?.think_open ? [activeEngine.meta.think_open] : thinkOpen,
      thinkClose: activeEngine.meta?.think_close ?? thinkClose,
      unescapeArgumentStrings: (text) => unescapeControlTokensIn(text, controlTokens),
    });

    const result = await new Promise<
      | {
          ok: true;
          done: DoneFrame;
          reasoning: string;
          content: string;
          toolCalls: ParsedToolCall[];
          completionTokens: number;
        }
      | { ok: false; error: HttpError }
    >((resolve) => {
      let reasoning = "";
      let content = "";
      const toolCalls: ParsedToolCall[] = [];
      let completionTokens = 0;
      let parseError: HttpError | null = null;
      let settled = false;

      const settle = (
        value:
          | {
              ok: true;
              done: DoneFrame;
              reasoning: string;
              content: string;
              toolCalls: ParsedToolCall[];
              completionTokens: number;
            }
          | { ok: false; error: HttpError },
      ): void => {
        if (settled) return;
        settled = true;
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      };

      const onAbort = (): void => {
        slots.markCancelling(reqId);
        activeEngine.cancel(reqId);
        hub.fail(reqId, "client_cancelled");
        settle({
          ok: false,
          error: new HttpError(499, "client_cancelled", "client aborted the request"),
        });
      };
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });

      const absorb = (events: ParserEvent[]): void => {
        for (const event of events) {
          if (event.type === "reasoning") reasoning += event.text;
          else if (event.type === "content") content += event.text;
          else if (event.type === "tool_call") toolCalls.push(event.tool);
          else if (event.type === "error") parseError = event.error;
        }
      };

      activeEngine.generate(
        reqId,
        {
          prompt: prepared.prompt,
          ...(promptIds === undefined ? {} : { prompt_ids: promptIds }),
          ...(snapshotAt > 0 ? { snapshot_at: snapshotAt } : {}),
          temperature: prepared.temperature,
          top_p: prepared.top_p,
          top_k: prepared.top_k,
          max_tokens: prepared.max_tokens,
          stop: prepared.stop,
          preserve_thinking: prepared.preserve_thinking,
        },
        {
          onToken: (frame) => {
            if (settled) return;
            completionTokens += frame.n_tokens ?? 1;
            hub.token(reqId, {
              n: frame.n_tokens ?? 1,
              prefillDone: frame.is_prefill_done,
              kvUsed: frame.kv_used,
              kvHitPct: frame.kv_hit_pct,
              phase: parser.phase,
            });
            absorb(parser.feed(frame.text));
          },
          onProgress: (frame) => {
            if (!settled) hub.progress(reqId, frame.done, frame.total);
          },
          onPrefix: (frame) => {
            if (!settled) hub.prefix(reqId, frame);
          },
          onDone: (done) => {
            release();
            if (settled) return;
            absorb(parser.finish());
            reasoning = unescapeControlTokensIn(reasoning, controlTokens);
            content = unescapeControlTokensIn(content, controlTokens);
            hub.finish(reqId, {
              reason: done.reason,
              tokens: done.tokens ?? completionTokens,
              promptTokens: done.prompt_tokens,
              elapsedMs: done.elapsed_ms,
              errorCode: parseError === null ? undefined : "tool_parse_error",
            });
            if (parseError !== null) settle({ ok: false, error: parseError });
            else
              settle({
                ok: true,
                done,
                reasoning,
                content,
                toolCalls,
                completionTokens,
              });
          },
          onError: (frame) => {
            release();
            if (settled) return;
            hub.fail(reqId, frame.code);
            settle({
              ok: false,
              error: new HttpError(engineErrorStatus(frame.code), frame.code, frame.message),
            });
          },
        },
      );
    });

    if (!result.ok) {
      return jsonError(result.error, { "x-request-id": completion.id, ...extraHeaders });
    }

    const { done, reasoning, content, toolCalls, completionTokens } = result;
    const finishReason = finishReasonFor(done, toolCalls);
    const usedPromptTokens = done.prompt_tokens ?? promptTokens;
    const outputTokens = done.tokens ?? completionTokens;
    const message: Record<string, unknown> = {
      role: "assistant",
      content: content === "" ? null : content,
      tool_calls:
        toolCalls.length === 0
          ? undefined
          : toolCalls.map((tool) => ({
              id: tool.id,
              type: "function",
              function: { name: tool.name, arguments: tool.rawArguments },
            })),
    };
    if (reasoning !== "") message["reasoning_content"] = reasoning;

    return json(
      {
        id: completion.id,
        object: "chat.completion",
        created: completion.created,
        model: prepared.model,
        choices: [{ index: 0, message, finish_reason: finishReason }],
        usage: {
          prompt_tokens: usedPromptTokens,
          completion_tokens: outputTokens,
          total_tokens: usedPromptTokens + outputTokens,
        },
      },
      200,
      { "x-request-id": completion.id, ...extraHeaders },
    );
  }

  const server = Bun.serve({
    port: config.port ?? Number(process.env["QWEN4_PORT"] ?? 8000),
    hostname: config.hostname ?? process.env["QWEN4_HOST"] ?? "127.0.0.1",
    idleTimeout: 0,
    async fetch(req, srv) {
      const url = new URL(req.url);
      // Never let the debug panel observe its own polling (a feedback loop).
      const entry =
        url.pathname.startsWith("/debug/") || url.pathname.startsWith("/control/")
          ? null
          : debug.begin(req, url);
      const respond = (response: Response): Response => {
        debug.end(entry, response);
        return response;
      };

      if (req.method === "OPTIONS") {
        return respond(new Response(null, { status: 204, headers: CORS_HEADERS }));
      }

      if (url.pathname === "/ws/telemetry") {
        if (!authorized(req, url)) return respond(unauthorized());
        if (srv.upgrade(req)) return undefined;
        return respond(
          json({ error: { message: "websocket upgrade failed", code: "upgrade_failed" } }, 400),
        );
      }

      if (url.pathname === "/hud") {
        if (!authorized(req, url)) return respond(unauthorized());
        return respond(
          new Response(hudHtml, {
            status: 200,
            headers: {
              "content-type": "text/html; charset=utf-8",
              "cache-control": "no-store",
              ...CORS_HEADERS,
            },
          }),
        );
      }

      if (url.pathname === "/") {
        return respond(Response.redirect(`${url.origin}/hud`, 302));
      }

      if (!authorized(req, url)) return respond(unauthorized());

      try {
        if (url.pathname === "/healthz") {
          const meta = currentMeta();
          return respond(
            json({
              ok: true,
              engine: {
                connected: engine.connected,
                model: meta.model_id,
                quant: meta.quant,
                max_ctx: meta.max_ctx,
                engine_version: meta.engine_version,
              },
              debug: debug.enabled,
              uptime_s: Math.round((Date.now() - startedAt) / 1000),
              hud: true,
            }),
          );
        }

        // A bare GET /v1 (or /v1/) must not be a 404: OpenAI clients and
        // humans probe the base URL before calling /v1/models.
        if ((url.pathname === "/v1" || url.pathname === "/v1/") && req.method === "GET") {
          const meta = currentMeta();
          return respond(
            json({
              object: "api",
              provider: "qwen4-local",
              protocol: PROTOCOL_VERSION,
              model: meta.model_id,
              models: [meta.model_id],
              endpoints: {
                models: "/v1/models",
                chat_completions: "/v1/chat/completions",
                health: "/healthz",
                hud: "/hud",
                debug: debug.enabled ? "/debug/requests" : null,
              },
            }),
          );
        }

        if (url.pathname === "/v1/models" && req.method === "GET") {
          const meta = currentMeta();
          return respond(
            json({
              object: "list",
              data: [
                {
                  id: meta.model_id,
                  object: "model",
                  created: 0,
                  owned_by: "qwen4-local",
                  context_window: meta.max_ctx,
                  quantization: meta.quant,
                  engine_version: meta.engine_version,
                  max_batch: meta.max_batch ?? 1,
                },
              ],
            }),
          );
        }

        if (url.pathname.startsWith("/v1/models/") && req.method === "GET") {
          const id = decodeURIComponent(url.pathname.slice("/v1/models/".length));
          const meta = currentMeta();
          if (id !== meta.model_id) {
            throw new HttpError(
              404,
              "model_not_found",
              `model ${JSON.stringify(id)} is not loaded (serving ${JSON.stringify(meta.model_id)})`,
              { param: "model" },
            );
          }
          return respond(
            json({
              id: meta.model_id,
              object: "model",
              created: 0,
              owned_by: "qwen4-local",
              context_window: meta.max_ctx,
              quantization: meta.quant,
              engine_version: meta.engine_version,
              max_batch: meta.max_batch ?? 1,
            }),
          );
        }

        if (url.pathname === "/v1/chat/completions") {
          if (req.method !== "POST") {
            throw new HttpError(405, "method_not_allowed", "use POST");
          }
          return respond(await handleChat(req, entry));
        }

        if (url.pathname === "/debug/requests" && req.method === "GET") {
          const sinceRaw = url.searchParams.get("since");
          const since = sinceRaw === null ? 0 : Number(sinceRaw) || 0;
          return respond(
            json({ enabled: debug.enabled, entries: debug.enabled ? debug.list(since) : [] }),
          );
        }

        if (url.pathname === "/debug/enable" && req.method === "POST") {
          let enabled = !debug.enabled;
          const on = url.searchParams.get("on");
          if (on !== null) enabled = on === "1" || on === "true" || on === "on";
          try {
            const raw = await readBody(req, 64 * 1024);
            if (raw.trim() !== "") {
              const parsed = JSON.parse(raw) as { enabled?: unknown };
              if (typeof parsed.enabled === "boolean") enabled = parsed.enabled;
            }
          } catch {
            // Query string or the default wins if the body is absent/invalid.
          }
          debug.setEnabled(enabled);
          return respond(json({ enabled: debug.enabled }));
        }

        if (url.pathname === "/debug/clear" && req.method === "POST") {
          debug.clear();
          return respond(json({ enabled: debug.enabled, cleared: true }));
        }

        if (url.pathname === "/control/engine" && req.method === "GET") {
          return respond(json(controlView()));
        }

        if (url.pathname === "/control/cache" && req.method === "GET") {
          const cached = hub.cacheView();
          if (cached !== null) return respond(json(cached));
          const state = await engine.cache("state");
          hub.cacheState(state);
          return respond(json(state));
        }

        if (url.pathname === "/control/queue" && req.method === "GET") {
          return respond(json({ depth: slots.depth, busy: slots.busy, items: slots.snapshot() }));
        }

        if (url.pathname === "/control/queue/cancel" && req.method === "POST") {
          let id = "";
          try {
            const body = (await req.json()) as { id?: unknown } | null;
            if (body !== null && typeof body.id === "string") id = body.id;
          } catch {
            // fall through to invalid_request below
          }
          if (id === "") throw new HttpError(400, "invalid_request", "id is required");
          const cancelled = slots.cancelQueued(id);
          return respond(json({ ok: cancelled, cancelled, id }));
        }

        if (url.pathname === "/control/cache" && req.method === "POST") {
          let action = "";
          let slot: number | undefined;
          let id: string | undefined;
          const policy: CachePolicy = {};
          try {
            const body = (await req.json()) as {
              action?: unknown;
              slot?: unknown;
              id?: unknown;
              budget_mb?: unknown;
              ttl_h?: unknown;
              high_water_pct?: unknown;
            } | null;
            if (body !== null && typeof body.action === "string") action = body.action;
            if (body !== null && typeof body.id === "string" && body.id !== "") id = body.id;
            if (body !== null && body.slot !== undefined) {
              if (typeof body.slot !== "number" || !Number.isInteger(body.slot) || body.slot < 0) {
                throw new HttpError(400, "invalid_slot", "slot must be a non-negative integer");
              }
              slot = body.slot;
            }
            for (const key of ["budget_mb", "ttl_h", "high_water_pct"] as const) {
              const value = body?.[key];
              if (value === undefined) continue;
              if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
                throw new HttpError(400, "invalid_policy", `${key} must be a non-negative integer`);
              }
              policy[key] = value;
            }
          } catch (err) {
            if (err instanceof HttpError) throw err;
            throw new HttpError(400, "invalid_request", "cache command body must be JSON");
          }
          if (!CACHE_ACTIONS.has(action)) {
            throw new HttpError(
              400,
              "invalid_cache_action",
              `action must be one of ${[...CACHE_ACTIONS].join(", ")}`,
            );
          }
          // Read-only and disk-only (`.qkv`) actions are safe during a
          // generation; RAM-slot and live-state mutations are not.
          const diskOnly =
            action === "state" ||
            action === "prune" ||
            action === "purge" ||
            action === "policy" ||
            ((action === "pin" || action === "unpin" || action === "drop") && id !== undefined);
          const busy = slots.busy || slots.depth > 0 || hub.activeCount > 0;
          if (!diskOnly && busy) {
            throw new HttpError(
              409,
              "engine_busy",
              "this cache action mutates live/RAM state; wait for the queue to drain",
            );
          }
          if (busy) {
            // The engine services control commands only between requests, so a
            // disk-only action can be enqueued without blocking this HTTP call on
            // a long generation. Its ack updates the hub when it finally runs.
            void engine.cache(action as CacheAction, slot, id, policy).catch(() => {});
            const cached = hub.cacheView();
            return respond(
              json(cached === null
                ? { op: "cache_state", ok: true, action, queued: true }
                : { ...cached, queued: true }),
            );
          }
          const state = await engine.cache(action as CacheAction, slot, id, policy);
          hub.cacheState(state);
          if (!state.ok) {
            throw new HttpError(
              409,
              "cache_command_failed",
              state.error === "" ? `cache ${action} failed` : state.error,
            );
          }
          return respond(json(state));
        }

        if (url.pathname === "/control/engine/start" && req.method === "POST") {
          if (control === null) {
            throw new HttpError(404, "control_disabled", "engine control is disabled (QWEN4_CONTROL=0)");
          }
          let core: string | undefined;
          try {
            const body = (await req.json()) as { core?: unknown } | null;
            if (body && typeof body.core === "string") core = body.core;
          } catch {
            // Start accepts an optional {"core": "..."} body; absent is fine.
          }
          await control.start(core);
          return respond(json({ ok: true, ...controlView() }));
        }

        if (url.pathname === "/control/engine/stop" && req.method === "POST") {
          if (control === null) {
            throw new HttpError(404, "control_disabled", "engine control is disabled (QWEN4_CONTROL=0)");
          }
          await control.stop();
          return respond(json({ ok: true, ...controlView() }));
        }

        if (url.pathname === "/control/engine/restart" && req.method === "POST") {
          if (control === null) {
            throw new HttpError(404, "control_disabled", "engine control is disabled (QWEN4_CONTROL=0)");
          }
          let core: string | undefined;
          try {
            const body = (await req.json()) as { core?: unknown } | null;
            if (body && typeof body.core === "string") core = body.core;
          } catch {
            // Restart accepts an optional {"core": "..."} body; absent is fine.
          }
          await control.restart(core);
          return respond(json({ ok: true, ...controlView() }));
        }

        throw new HttpError(404, "not_found", `no route for ${req.method} ${url.pathname}`);
      } catch (err) {
        debug.setError(entry, err);
        if (err instanceof HttpError) return respond(jsonError(err));
        console.error("[gateway]", err);
        return respond(jsonError(err));
      }
    },
    websocket: {
      open(ws) {
        clients.add(ws as ServerWebSocket<unknown>);
        try {
          ws.send(JSON.stringify(telemetryFrame()));
        } catch {
          clients.delete(ws as ServerWebSocket<unknown>);
        }
      },
      close(ws) {
        clients.delete(ws as ServerWebSocket<unknown>);
      },
      message(ws, message) {
        if (message === "ping") {
          try {
            ws.send(JSON.stringify(telemetryFrame()));
          } catch {
            clients.delete(ws as ServerWebSocket<unknown>);
          }
        }
      },
    },
  });

  const telemetryInterval = setInterval(() => {
    if (clients.size === 0) return;
    let payload: string;
    try {
      payload = JSON.stringify(telemetryFrame());
    } catch (err) {
      console.error("[telemetry] failed to build frame", err);
      return;
    }
    for (const ws of clients) {
      try {
        ws.send(payload);
      } catch {
        clients.delete(ws);
      }
    }
  }, config.telemetryIntervalMs ?? 100);
  if (typeof telemetryInterval === "object" && "unref" in telemetryInterval) {
    (telemetryInterval as { unref?: () => void }).unref?.();
  }

  return {
    server,
    url: server.url.toString().replace(/\/$/, ""),
    port: server.port ?? config.port ?? 8000,
    engine,
    hub,
    hw,
    debug,
    control,
    queue: slots,
    async stop() {
      clearInterval(telemetryInterval);
      hw?.stop();
      // Do not call ws.close()/terminate() here: in Bun 1.3.x, closing a
      // WebSocket immediately before server.stop() leaves the drain pending.
      // stop(true) closes the sockets itself and resolves promptly.
      clients.clear();
      await control?.dispose();
      engine.close();
      await server.stop(true);
    },
  };
}

if (import.meta.main) {
  const gateway = await createGateway();
  console.log(`qwen4 harness listening on ${gateway.url}`);
  console.log(`  OpenAI:  ${gateway.url}/v1`);
  console.log(`  HUD:     ${gateway.url}/hud`);
  console.log(`  Engine:  ${gateway.engine instanceof EngineClient ? gateway.engine.path : "injected"}`);
  if (gateway.control !== null) {
    console.log(`  Control: ${gateway.control.status().state} (start/stop from ${gateway.url}/hud)`);
  }
  if (gateway.debug.enabled) {
    console.log(`  Debug:   ON (raw API log at ${gateway.url}/debug/requests)`);
  }
  const shutdown = async (signal: string): Promise<void> => {
    console.log(`\n${signal}: shutting down`);
    await gateway.stop();
    process.exit(0);
  };
  process.on("SIGINT", () => void shutdown("SIGINT"));
  process.on("SIGTERM", () => void shutdown("SIGTERM"));
}
