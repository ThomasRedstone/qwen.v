/**
 * UDS client for the bare-metal engine. One NDJSON frame per line in each
 * direction; requests are multiplexed by `req_id`.
 */

import { HttpError } from "./errors";
import {
  MAX_FRAME_BYTES,
  PROTOCOL_VERSION,
  isEngineResponseFrame,
  type DoneFrame,
  type EngineMeta,
  type ErrorFrame,
  type GenerateFrame,
  type CacheAction,
  type CacheCommandFrame,
  type CacheStateFrame,
  type PrefixFrame,
  type ProgressFrame,
  type TokenFrame,
} from "./protocol";

/** Runtime retention override for the `policy` cache action. */
export type CachePolicy = Partial<
  Pick<CacheCommandFrame, "budget_mb" | "ttl_h" | "high_water_pct">
>;

export interface GenerateParams {
  prompt: string;
  prompt_ids?: number[];
  snapshot_at?: number;
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens: number;
  stop: string[];
  preserve_thinking: boolean;
}

export interface GenerateHandlers {
  onToken?: (frame: TokenFrame) => void;
  onPrefix?: (frame: PrefixFrame) => void;
  onProgress?: (frame: ProgressFrame) => void;
  onDone?: (frame: DoneFrame) => void;
  onError?: (frame: ErrorFrame) => void;
}

export interface InferenceEngine {
  readonly meta: EngineMeta | null;
  readonly connected: boolean;
  generate(reqId: string, params: GenerateParams, handlers: GenerateHandlers): void;
  cancel(reqId: string): void;
  /** Snapshot control; resolves with the engine's full cache state. */
  cache(action: CacheAction, slot?: number, id?: string, policy?: CachePolicy): Promise<CacheStateFrame>;
  close(): void;
  waitForReady?(timeoutMs?: number): Promise<EngineMeta>;
}

export interface EngineClientOptions {
  path: string;
  connectTimeoutMs?: number;
  reconnectDelayMs?: number;
  maxReconnectDelayMs?: number;
  autoReconnect?: boolean;
  onStatus?: (connected: boolean, meta: EngineMeta | null) => void;
  onMeta?: (meta: EngineMeta) => void;
  /** Unsolicited (auto-capture) and ack cache states for telemetry. */
  onCacheState?: (frame: CacheStateFrame) => void;
  /** Fail a request that produces no engine frame within this many ms (0 disables). */
  firstFrameMs?: number;
  /** Force-release a cancelled request if the engine never acknowledges it (0 disables). */
  cancelGraceMs?: number;
}

interface CacheWaiter {
  resolve: (frame: CacheStateFrame) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

interface Waiter {
  resolve: (meta: EngineMeta) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

export class EngineClient implements InferenceEngine {
  readonly path: string;
  private readonly connectTimeoutMs: number;
  private readonly reconnectDelayMs: number;
  private readonly maxReconnectDelayMs: number;
  private readonly autoReconnect: boolean;
  private readonly onStatus: ((connected: boolean, meta: EngineMeta | null) => void) | undefined;
  private readonly onMeta: ((meta: EngineMeta) => void) | undefined;
  private readonly onCacheState: ((frame: CacheStateFrame) => void) | undefined;
  private readonly firstFrameMs: number;
  private readonly cancelGraceMs: number;

  private socket: Bun.Socket<undefined> | null = null;
  private decoder = new TextDecoder();
  private rx = "";
  private metaValue: EngineMeta | null = null;
  private waiters: Waiter[] = [];
  private inflight = new Map<string, GenerateHandlers>();
  private frameTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private cancelTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private writeChain: Promise<void> = Promise.resolve();
  private cacheWaiters = new Map<string, CacheWaiter>();
  private connecting: Promise<void> | null = null;
  private closedByUser = false;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private attempts = 0;

  constructor(options: EngineClientOptions) {
    this.path = options.path;
    this.connectTimeoutMs = options.connectTimeoutMs ?? 5000;
    this.reconnectDelayMs = options.reconnectDelayMs ?? 250;
    this.maxReconnectDelayMs = options.maxReconnectDelayMs ?? 5000;
    this.autoReconnect = options.autoReconnect ?? true;
    this.onStatus = options.onStatus;
    this.onMeta = options.onMeta;
    this.onCacheState = options.onCacheState;
    this.firstFrameMs = options.firstFrameMs ?? 60000;
    this.cancelGraceMs = options.cancelGraceMs ?? 5000;
  }

  get meta(): EngineMeta | null {
    return this.metaValue;
  }

  get connected(): boolean {
    return this.socket !== null;
  }

  /** Opens the socket; resolves once connected, not once `meta` arrives. */
  connect(): Promise<void> {
    if (this.socket !== null) return Promise.resolve();
    if (this.connecting !== null) return this.connecting;
    this.closedByUser = false;
    this.connecting = this.open()
      .catch((err: unknown) => {
        if (!this.closedByUser && this.autoReconnect) this.scheduleReconnect();
        throw err;
      })
      .finally(() => {
        this.connecting = null;
      });
    return this.connecting;
  }

  async waitForReady(timeoutMs = this.connectTimeoutMs): Promise<EngineMeta> {
    if (this.metaValue !== null && this.socket !== null) return this.metaValue;
    if (this.socket === null) void this.connect().catch(() => {});
    return await new Promise<EngineMeta>((resolve, reject) => {
      const waiter: Waiter = {
        resolve,
        reject,
        timer: setTimeout(() => {
          const index = this.waiters.indexOf(waiter);
          if (index >= 0) this.waiters.splice(index, 1);
          reject(
            new HttpError(503, "engine_unavailable", `engine did not send meta within ${timeoutMs} ms`),
          );
        }, timeoutMs),
      };
      this.waiters.push(waiter);
    });
  }

  generate(reqId: string, params: GenerateParams, handlers: GenerateHandlers): void {
    if (this.socket === null) {
      handlers.onError?.({
        op: "err",
        req_id: reqId,
        code: "engine_unavailable",
        message: "engine is not connected",
        fatal: true,
      });
      return;
    }
    const frame: GenerateFrame = {
      op: "generate",
      req_id: reqId,
      prompt: params.prompt,
      ...(params.prompt_ids === undefined ? {} : { prompt_ids: params.prompt_ids }),
      ...(params.snapshot_at === undefined ? {} : { snapshot_at: params.snapshot_at }),
      temperature: params.temperature,
      top_p: params.top_p,
      top_k: params.top_k,
      max_tokens: params.max_tokens,
      stop: params.stop,
      preserve_thinking: params.preserve_thinking,
      protocol: PROTOCOL_VERSION,
    };
    this.inflight.set(reqId, handlers);
    this.write(frame, reqId, handlers);
    if (this.inflight.has(reqId)) this.armFirstFrameTimer(reqId);
  }

  /** Fail a request that the engine never starts answering (silent stalls). */
  private armFirstFrameTimer(reqId: string): void {
    this.clearFrameTimer(reqId);
    if (this.firstFrameMs <= 0) return;
    const timer = setTimeout(() => {
      this.frameTimers.delete(reqId);
      const handlers = this.inflight.get(reqId);
      if (handlers === undefined) return;
      this.inflight.delete(reqId);
      handlers.onError?.({
        op: "err",
        req_id: reqId,
        code: "engine_stalled",
        message: `engine produced no output within ${this.firstFrameMs} ms`,
        fatal: true,
      });
    }, this.firstFrameMs);
    (timer as { unref?: () => void }).unref?.();
    this.frameTimers.set(reqId, timer);
  }

  private clearFrameTimer(reqId: string | undefined): void {
    if (reqId === undefined || reqId === "") return;
    const timer = this.frameTimers.get(reqId);
    if (timer !== undefined) {
      clearTimeout(timer);
      this.frameTimers.delete(reqId);
    }
  }

  cancel(reqId: string): void {
    if (this.socket === null) return;
    if (!this.inflight.has(reqId)) return;
    // Keep the inflight handler: the engine emits done/err after unwinding, and
    // the gateway releases its single slot on that terminal (not before, which
    // would push the next request into a still-busy engine).
    this.clearFrameTimer(reqId);
    this.armCancelGrace(reqId);
    // Queue behind any in-progress generate write so the frames never interleave.
    this.enqueueRaw(`${JSON.stringify({ op: "cancel", req_id: reqId })}\n`);
  }

  private armCancelGrace(reqId: string): void {
    this.clearCancelTimer(reqId);
    if (this.cancelGraceMs <= 0) return;
    const timer = setTimeout(() => {
      this.cancelTimers.delete(reqId);
      const handlers = this.inflight.get(reqId);
      if (handlers === undefined) return;
      this.inflight.delete(reqId);
      handlers.onError?.({
        op: "err",
        req_id: reqId,
        code: "engine_cancel_timeout",
        message: `engine did not acknowledge cancel within ${this.cancelGraceMs} ms`,
        fatal: true,
      });
    }, this.cancelGraceMs);
    (timer as { unref?: () => void }).unref?.();
    this.cancelTimers.set(reqId, timer);
  }

  private clearCancelTimer(reqId: string | undefined): void {
    if (reqId === undefined || reqId === "") return;
    const timer = this.cancelTimers.get(reqId);
    if (timer !== undefined) {
      clearTimeout(timer);
      this.cancelTimers.delete(reqId);
    }
  }

  cache(action: CacheAction, slot?: number, id?: string, policy?: CachePolicy): Promise<CacheStateFrame> {
    if (this.socket === null) {
      return Promise.reject(new HttpError(503, "engine_unavailable", "engine is not connected"));
    }
    const cmdId = `cache_${crypto.randomUUID()}`;
    const frame: CacheCommandFrame = {
      op: "cache",
      cmd_id: cmdId,
      action,
      ...(slot === undefined ? {} : { slot }),
      ...(id === undefined || id === "" ? {} : { id }),
      ...(policy ?? {}),
    };
    return new Promise<CacheStateFrame>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.cacheWaiters.delete(cmdId);
        reject(new HttpError(504, "engine_timeout", `engine did not answer cache ${action}`));
      }, 5000);
      this.cacheWaiters.set(cmdId, { resolve, reject, timer });
      this.enqueueRaw(`${JSON.stringify(frame)}\n`);
    });
  }

  /** Serialize a single control frame behind any in-progress generate write. */
  private enqueueRaw(line: string): void {
    this.writeChain = this.writeChain
      .then(async () => {
        const socket = this.socket;
        if (socket === null) throw new Error("engine is not connected");
        socket.write(line);
        await Bun.sleep(0);
      })
      .catch(() => {
        // The cache waiter times out; cancel is best-effort.
      });
  }

  close(): void {
    this.closedByUser = true;
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.failInflight("engine_closed", "gateway shut down");
    const socket = this.socket;
    this.socket = null;
    try {
      socket?.end();
    } catch {
      // already closed
    }
    this.rejectWaiters(new HttpError(503, "engine_unavailable", "gateway shut down"));
    this.rejectCacheWaiters(new HttpError(503, "engine_unavailable", "gateway shut down"));
    this.onStatus?.(false, this.metaValue);
  }

  private async open(): Promise<void> {
    const socket = await new Promise<Bun.Socket<undefined>>((resolve, reject) => {
      const timer = setTimeout(() => {
        reject(new HttpError(503, "engine_unavailable", `connect to ${this.path} timed out`));
      }, this.connectTimeoutMs);

      Bun.connect({
        unix: this.path,
        socket: {
          open: (s) => {
            clearTimeout(timer);
            resolve(s);
          },
          data: (_s, data) => {
            this.consume(data);
          },
          close: () => {
            this.handleClose();
          },
          error: (_s, error) => {
            this.handleClose(error);
          },
          connectError: (_s, error) => {
            clearTimeout(timer);
            reject(error);
          },
          binaryType: "uint8array",
        },
      }).catch((err: unknown) => {
        clearTimeout(timer);
        reject(err);
      });
    });

    this.socket = socket;
    if (this.closedByUser) {
      // close() raced with an in-flight connect; do not resurrect the link.
      this.socket = null;
      try {
        socket.end();
      } catch {
        // already closed
      }
      return;
    }
    this.attempts = 0;
    this.onStatus?.(true, this.metaValue);
  }

  private write(frame: GenerateFrame, reqId: string, handlers: GenerateHandlers): void {
    let line: string;
    try {
      line = `${JSON.stringify(frame)}\n`;
    } catch (err) {
      this.failWrite(reqId, handlers, err);
      return;
    }
    // A single large Socket.write (hundreds of KiB) to a Unix socket overruns
    // Bun's send buffer and can leave the engine waiting for a newline forever.
    // Stream the frame in bounded chunks, yielding between them so the socket
    // drains, and serialize writes so concurrent requests cannot interleave.
    this.writeChain = this.writeChain
      .then(async () => {
        const chunk = 16 * 1024;
        let off = 0;
        while (off < line.length) {
          let end = Math.min(line.length, off + chunk);
          if (end < line.length) {
            const c = line.charCodeAt(end - 1);
            if (c >= 0xd800 && c <= 0xdbff) end -= 1; // keep surrogate pairs intact
          }
          const socket = this.socket;
          if (socket === null) throw new Error("engine is not connected");
          socket.write(line.slice(off, end));
          off = end;
          // A real yield (not just a microtask) lets the kernel drain the send
          // buffer before the next chunk, so Bun never has to buffer the whole
          // frame (which is what stalls large writes).
          await Bun.sleep(1);
        }
      })
      .catch((err: unknown) => {
        this.failWrite(reqId, handlers, err);
      });
  }

  private failWrite(reqId: string, handlers: GenerateHandlers, err: unknown): void {
    this.inflight.delete(reqId);
    handlers.onError?.({
      op: "err",
      req_id: reqId,
      code: "engine_write_failed",
      message: err instanceof Error ? err.message : String(err),
      fatal: true,
    });
  }

  private consume(data: Uint8Array | Buffer | string): void {
    this.rx += typeof data === "string" ? data : this.decoder.decode(data, { stream: true });
    for (;;) {
      const newline = this.rx.indexOf("\n");
      if (newline < 0) break;
      const line = this.rx.slice(0, newline).replace(/\r$/, "");
      this.rx = this.rx.slice(newline + 1);
      if (line.trim() === "") continue;
      if (line.length > MAX_FRAME_BYTES) {
        this.protocolError(`engine frame exceeded ${MAX_FRAME_BYTES} bytes`);
        continue;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
      } catch (err) {
        this.protocolError(`engine sent invalid NDJSON: ${err instanceof Error ? err.message : err}`);
        continue;
      }
      this.dispatch(parsed);
    }
    if (this.rx.length > MAX_FRAME_BYTES) {
      this.rx = "";
      this.protocolError("engine line buffer overflow");
    }
  }

  private dispatch(value: unknown): void {
    if (!isEngineResponseFrame(value)) {
      this.protocolError("engine sent an unknown frame");
      return;
    }
    switch (value.op) {
      case "meta": {
        this.metaValue = value;
        this.onMeta?.(value);
        for (const waiter of this.waiters.splice(0)) {
          clearTimeout(waiter.timer);
          waiter.resolve(value);
        }
        this.onStatus?.(this.connected, value);
        return;
      }
      case "prefix": {
        this.clearFrameTimer(value.req_id);
        this.inflight.get(value.req_id)?.onPrefix?.(value);
        return;
      }
      case "tok": {
        this.clearFrameTimer(value.req_id);
        this.inflight.get(value.req_id)?.onToken?.(value);
        return;
      }
      case "progress": {
        this.clearFrameTimer(value.req_id);
        this.inflight.get(value.req_id)?.onProgress?.(value);
        return;
      }
      case "done": {
        this.clearFrameTimer(value.req_id);
        this.clearCancelTimer(value.req_id);
        const handlers = this.inflight.get(value.req_id);
        this.inflight.delete(value.req_id);
        handlers?.onDone?.(value);
        return;
      }
      case "cache_state": {
        const waiter = this.cacheWaiters.get(value.cmd_id);
        if (waiter !== undefined) {
          clearTimeout(waiter.timer);
          this.cacheWaiters.delete(value.cmd_id);
          waiter.resolve(value);
        }
        this.onCacheState?.(value);
        return;
      }
      case "err": {
        // An empty req_id is a connection-level error (e.g. the engine could not
        // decode the generate frame); fail every in-flight request instead of
        // dropping it and leaving the HUD stuck in PREFILL forever.
        const rid = typeof value.req_id === "string" ? value.req_id : "";
        if (rid !== "") {
          this.clearFrameTimer(rid);
          this.clearCancelTimer(rid);
          const handlers = this.inflight.get(rid);
          if (value.fatal !== false) this.inflight.delete(rid);
          handlers?.onError?.(value);
        } else {
          this.failInflight(value.code, value.message);
        }
        return;
      }
    }
  }

  private protocolError(message: string): void {
    this.failInflight("engine_protocol_error", message);
    this.rejectCacheWaiters(new HttpError(503, "engine_protocol_error", message));
  }

  private failInflight(code: string, message: string): void {
    for (const timer of this.frameTimers.values()) clearTimeout(timer);
    this.frameTimers.clear();
    for (const timer of this.cancelTimers.values()) clearTimeout(timer);
    this.cancelTimers.clear();
    const pending = [...this.inflight.entries()];
    this.inflight.clear();
    for (const [reqId, handlers] of pending) {
      handlers.onError?.({ op: "err", req_id: reqId, code, message, fatal: true });
    }
  }

  private handleClose(error?: Error): void {
    if (this.socket === null) return;
    this.socket = null;
    this.rx = "";
    this.decoder = new TextDecoder();
    this.failInflight("engine_disconnected", error?.message ?? "engine socket closed");
    this.rejectWaiters(
      new HttpError(503, "engine_unavailable", error?.message ?? "engine socket closed"),
    );
    this.rejectCacheWaiters(
      new HttpError(503, "engine_unavailable", error?.message ?? "engine socket closed"),
    );
    this.onStatus?.(false, this.metaValue);
    if (!this.closedByUser && this.autoReconnect) this.scheduleReconnect();
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null || this.closedByUser) return;
    const delay = Math.min(
      this.maxReconnectDelayMs,
      this.reconnectDelayMs * 2 ** Math.min(this.attempts, 6),
    );
    this.attempts++;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      void this.connect().catch(() => this.scheduleReconnect());
    }, delay);
    if (typeof this.reconnectTimer === "object" && "unref" in this.reconnectTimer) {
      (this.reconnectTimer as { unref?: () => void }).unref?.();
    }
  }

  private rejectWaiters(error: Error): void {
    for (const waiter of this.waiters.splice(0)) {
      clearTimeout(waiter.timer);
      waiter.reject(error);
    }
  }

  private rejectCacheWaiters(error: Error): void {
    for (const waiter of this.cacheWaiters.values()) {
      clearTimeout(waiter.timer);
      waiter.reject(error);
    }
    this.cacheWaiters.clear();
  }
}
