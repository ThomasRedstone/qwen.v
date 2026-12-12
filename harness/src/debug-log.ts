/**
 * Ring buffer of recent HTTP exchanges for the HUD debug panel.
 *
 * Capturing raw bodies means storing prompts and completions, so this is
 * deliberately opt-in (`QWEN4_DEBUG=1`, or toggled at runtime from the HUD).
 * When disabled every method is a cheap no-op and no request is retained.
 */

export interface DebugEntry {
  seq: number;
  ts: string;
  method: string;
  path: string;
  query: string;
  status: number;
  duration_ms: number;
  /** True once the response content-type is `text/event-stream`. */
  sse: boolean;
  /** Bytes written for a streamed response (full SSE length). */
  bytes_out: number;
  /** A body (request or response) was clipped at `maxBodyBytes`. */
  truncated: boolean;
  request_truncated: boolean;
  response_truncated: boolean;
  /** False while an SSE response is still streaming. */
  finished: boolean;
  finished_at: number | null;
  error: string | null;
  request_headers: Record<string, string>;
  request_body: string;
  response_body: string;
}

export interface DebugLogOptions {
  maxEntries?: number;
  maxBodyBytes?: number;
}

const DEFAULT_MAX_ENTRIES = 50;
const DEFAULT_MAX_BODY_BYTES = 128 * 1024;
const RECENT_FINISHED_MS = 10_000;
const REDACT_HEADERS = new Set(["authorization", "x-api-key", "cookie", "set-cookie"]);
const REDACT_QUERY = new Set(["token", "api_key", "apikey", "key"]);

/** Keeps the query string useful for debugging but masks credentials. */
function redactQuery(url: URL): string {
  if (url.search === "") return "";
  const copy = new URLSearchParams();
  url.searchParams.forEach((value, key) => {
    copy.append(key, REDACT_QUERY.has(key.toLowerCase()) ? "***" : value);
  });
  return copy.toString();
}

export class DebugLog {
  private active: boolean;
  private readonly maxEntries: number;
  private readonly maxBodyBytes: number;
  private readonly entries: DebugEntry[] = [];
  private readonly startedAt = new Map<number, number>();
  private nextSeq = 1;

  constructor(enabled: boolean, options: DebugLogOptions = {}) {
    this.active = enabled;
    this.maxEntries = Math.max(1, options.maxEntries ?? DEFAULT_MAX_ENTRIES);
    this.maxBodyBytes = Math.max(1024, options.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES);
  }

  get enabled(): boolean {
    return this.active;
  }

  setEnabled(enabled: boolean): void {
    this.active = enabled;
  }

  get count(): number {
    return this.entries.length;
  }

  /** Starts an entry for an HTTP request, or returns null when disabled. */
  begin(req: Request, url: URL): DebugEntry | null {
    if (!this.active) return null;
    const headers: Record<string, string> = {};
    req.headers.forEach((value, key) => {
      const lower = key.toLowerCase();
      headers[lower] = REDACT_HEADERS.has(lower) ? "***" : value;
    });
    const seq = this.nextSeq++;
    this.startedAt.set(seq, Date.now());
    return {
      seq,
      ts: new Date().toISOString(),
      method: req.method,
      path: url.pathname,
      query: redactQuery(url),
      status: 0,
      duration_ms: 0,
      sse: false,
      bytes_out: 0,
      truncated: false,
      request_truncated: false,
      response_truncated: false,
      finished: false,
      finished_at: null,
      error: null,
      request_headers: headers,
      request_body: "",
      response_body: "",
    };
  }

  setRequestBody(entry: DebugEntry | null, raw: string): void {
    if (entry === null) return;
    entry.request_body = this.clip(raw, entry);
    if (raw.length > this.maxBodyBytes) {
      entry.request_truncated = true;
      entry.truncated = true;
    }
  }

  /** Appends streamed response text (SSE preview) and counts all bytes. */
  appendResponse(entry: DebugEntry | null, text: string): void {
    if (entry === null) return;
    entry.bytes_out += Buffer.byteLength(text, "utf8");
    if (entry.response_body.length >= this.maxBodyBytes) {
      entry.truncated = true;
      entry.response_truncated = true;
      return;
    }
    const room = this.maxBodyBytes - entry.response_body.length;
    if (text.length <= room) {
      entry.response_body += text;
    } else {
      entry.response_body += text.slice(0, room);
      entry.truncated = true;
      entry.response_truncated = true;
    }
  }

  setError(entry: DebugEntry | null, error: unknown): void {
    if (entry === null) return;
    entry.error = error instanceof Error ? error.message : String(error);
  }

  /** Finalizes the entry and stores it in the ring. */
  end(entry: DebugEntry | null, response: Response): void {
    if (entry === null) return;
    entry.status = response.status;
    entry.duration_ms = Date.now() - (this.startedAt.get(entry.seq) ?? Date.now());
    this.startedAt.delete(entry.seq);
    const contentType = response.headers.get("content-type") ?? "";
    entry.sse = contentType.includes("text/event-stream");
    if (!entry.sse) {
      if (contentType.includes("application/json")) {
        // Buffered JSON: read a clone so the client's body is untouched.
        try {
          void response
            .clone()
            .text()
            .then((text) => {
              entry.response_body = this.clip(text, entry);
              if (text.length > this.maxBodyBytes) {
                entry.response_truncated = true;
                entry.truncated = true;
              }
              this.markFinished(entry);
            })
            .catch(() => {
              this.markFinished(entry);
            });
        } catch {
          this.markFinished(entry);
        }
      } else {
        this.markFinished(entry);
      }
    }
    this.entries.push(entry);
    if (this.entries.length > this.maxEntries) this.entries.shift();
    if (this.active) {
      const extra = entry.error === null ? "" : ` error=${entry.error}`;
      console.log(`[debug] ${entry.method} ${entry.path} -> ${entry.status} ${entry.duration_ms}ms${extra}`);
    }
  }

  /** Marks an SSE entry complete so it stops being re-sent to the HUD. */
  markFinished(entry: DebugEntry | null): void {
    if (entry === null || entry.finished) return;
    entry.finished = true;
    entry.finished_at = Date.now();
  }

  list(since = 0): DebugEntry[] {
    const now = Date.now();
    return this.entries.filter((entry) => {
      if (entry.seq > since) return true;
      // Re-send streaming entries, and recently-finished ones so the HUD can
      // apply the final response body instead of freezing at the first chunk.
      if (!entry.finished) return true;
      return entry.finished_at !== null && now - entry.finished_at < RECENT_FINISHED_MS;
    });
  }

  clear(): void {
    this.entries.length = 0;
    this.startedAt.clear();
  }

  private clip(text: string, entry: DebugEntry): string {
    if (text.length <= this.maxBodyBytes) return text;
    entry.truncated = true;
    return text.slice(0, this.maxBodyBytes);
  }
}
