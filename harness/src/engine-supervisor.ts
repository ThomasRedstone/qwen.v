/**
 * Engine lifecycle control for the HUD.
 *
 * The gateway owns the `qwen4_serve --serve-uds` child process: start, stop,
 * restart, plus a bounded log tail so the operator can see `arena: ctx=...`
 * and `READY` without a second terminal. The engine is a separate process on
 * purpose — it keeps multi-GB weights resident while the gateway restarts.
 *
 * Starting processes is powerful, so callers must already be authenticated and
 * control is disabled with `QWEN4_CONTROL=0`.
 */

import { existsSync, readdirSync, rmSync, statSync } from "node:fs";

export type EngineState = "stopped" | "starting" | "running" | "stopping" | "error";

export interface EngineStatus {
  supported: boolean;
  state: EngineState;
  pid: number | null;
  ready: boolean;
  ctx: number | null;
  started_at: number | null;
  uptime_s: number | null;
  socket: string;
  /** Artifact path the engine is (or will be) started from. */
  core?: string | null;
  /** Candidate artifacts discovered on this host (.q4e / .gguf). */
  artifacts?: string[];
  error: string | null;
  last_line: string | null;
  log: string[];
}

export interface EngineControl {
  start(core?: string): Promise<EngineStatus>;
  stop(): Promise<EngineStatus>;
  restart(core?: string): Promise<EngineStatus>;
  status(): EngineStatus;
  dispose(): Promise<void>;
}

export interface EngineSupervisorConfig {
  bin: string;
  core: string;
  tokenizerBin: string;
  socket: string;
  threads: number;
  /** Pass `--allow-swap` (needed when the host is close to the RAM guard). */
  allowSwap: boolean;
  /** Working directory for the child (defaults to the current directory). */
  cwd?: string;
  /** Should report whether the gateway currently has a live engine connection. */
  isConnected?: () => boolean;
  maxLogLines?: number;
}

interface ChildProc {
  pid: number;
  exited: Promise<number>;
  kill(signal?: string | number): void;
  stdout: ReadableStream<Uint8Array> | null;
  stderr: ReadableStream<Uint8Array> | null;
}

const DEFAULT_MAX_LOG_LINES = 200;
const STOP_GRACE_MS = 8000;

/** Candidate engine artifacts on this host: env overrides + `~/qwen4/*.{q4e,gguf}`. */
function discoverArtifacts(primary: string): string[] {
  const out = new Set<string>();
  const add = (p?: string | null) => {
    if (p && p.trim() !== "" && existsSync(p)) out.add(p);
  };
  const home = process.env["HOME"] ?? "";
  add(process.env["QWEN4_CORE"]);
  add(process.env["QWEN4_GGUF"]);
  add(primary);
  add(`${home}/qwen4/qwen4_core.q4e`);
  for (const p of (process.env["QWEN4_ARTIFACTS"] ?? "").split(":")) add(p);
  try {
    for (const f of readdirSync(`${home}/qwen4`)) {
      if (f.endsWith(".gguf") || f.endsWith(".q4e")) add(`${home}/qwen4/${f}`);
    }
  } catch {
    // no ~/qwen4 directory; env/defaults above still apply
  }
  return [...out];
}

export class EngineSupervisor implements EngineControl {
  private readonly bin: string;
  private core: string;
  private readonly artifacts: string[];
  private readonly tokenizerBin: string;
  private readonly socket: string;
  private readonly threads: number;
  private readonly allowSwap: boolean;
  private readonly cwd: string | undefined;
  private readonly isConnected: () => boolean;
  private readonly maxLogLines: number;

  private proc: ChildProc | null = null;
  private state: EngineState = "stopped";
  private ready = false;
  private ctx: number | null = null;
  private pid: number | null = null;
  private startedAt: number | null = null;
  private error: string | null = null;
  private log: string[] = [];
  private lastLine: string | null = null;

  constructor(config: EngineSupervisorConfig) {
    this.bin = config.bin;
    this.core = config.core;
    this.artifacts = discoverArtifacts(config.core);
    this.tokenizerBin = config.tokenizerBin;
    this.socket = config.socket;
    this.threads = config.threads;
    this.allowSwap = config.allowSwap;
    this.cwd = config.cwd;
    this.isConnected = config.isConnected ?? (() => false);
    this.maxLogLines = Math.max(20, config.maxLogLines ?? DEFAULT_MAX_LOG_LINES);
  }

  status(): EngineStatus {
    const running = this.state === "running" || this.state === "starting";
    const uptime =
      running && this.startedAt !== null
        ? Math.round((Date.now() - this.startedAt) / 1000)
        : null;
    return {
      supported: true,
      state: this.state,
      pid: this.pid,
      ready: this.ready,
      ctx: this.ctx,
      started_at: this.startedAt,
      uptime_s: uptime,
      socket: this.socket,
      core: this.core,
      artifacts: this.artifacts,
      error: this.error,
      last_line: this.lastLine,
      log: this.log.slice(-100),
    };
  }

  async start(core?: string): Promise<EngineStatus> {
    if (core !== undefined && core.trim() !== "") {
      // Select the engine by artifact: .q4e vs .gguf is inferred by --serve-uds.
      this.core = core.trim();
    }
    if (this.proc !== null) return this.status();
    if (this.isConnected()) {
      // An engine started outside the gateway is already serving the socket.
      this.state = "running";
      return this.status();
    }

    this.removeStaleSocket();
    this.state = "starting";
    this.ready = false;
    this.ctx = null;
    this.error = null;
    this.log = [];
    this.lastLine = null;
    this.startedAt = Date.now();

    const cmd = [
      this.bin,
      "--serve-uds",
      this.core,
      this.tokenizerBin,
      String(this.threads),
      this.socket,
    ];
    if (this.allowSwap) cmd.push("--allow-swap");

    try {
      const proc = Bun.spawn({
        cmd,
        cwd: this.cwd,
        stdout: "pipe",
        stderr: "pipe",
        env: { ...process.env },
      }) as unknown as ChildProc;
      this.proc = proc;
      this.pid = proc.pid;
      if (proc.stdout !== null) void this.pump(proc.stdout);
      if (proc.stderr !== null) void this.pump(proc.stderr);
      void proc.exited.then((code) => this.onExit(proc, code)).catch(() => {});
    } catch (err) {
      this.proc = null;
      this.pid = null;
      this.state = "error";
      this.error = err instanceof Error ? err.message : String(err);
    }
    return this.status();
  }

  async stop(): Promise<EngineStatus> {
    const proc = this.proc;
    if (proc === null) {
      this.state = "stopped";
      this.ready = false;
      this.pid = null;
      return this.status();
    }

    this.state = "stopping";
    try {
      proc.kill("SIGTERM");
    } catch {
      // already gone
    }
    const force = setTimeout(() => {
      try {
        proc.kill("SIGKILL");
      } catch {
        // already gone
      }
    }, STOP_GRACE_MS);
    try {
      await proc.exited;
    } finally {
      clearTimeout(force);
    }
    if (this.proc === proc) {
      this.proc = null;
      this.pid = null;
    }
    this.ready = false;
    this.state = "stopped";
    return this.status();
  }

  async restart(core?: string): Promise<EngineStatus> {
    await this.stop();
    return await this.start(core);
  }

  async dispose(): Promise<void> {
    await this.stop();
  }

  private removeStaleSocket(): void {
    try {
      if (existsSync(this.socket) && statSync(this.socket).isSocket()) {
        rmSync(this.socket);
      }
    } catch {
      // Best effort: the engine will report a bind error if it is still there.
    }
  }

  private onLine(line: string): void {
    const text = line.replace(/\r$/, "");
    if (text === "") return;
    this.log.push(text);
    if (this.log.length > this.maxLogLines) this.log.shift();
    this.lastLine = text;

    const ctx = /ctx=(\d+)/.exec(text);
    if (ctx !== null) this.ctx = Number(ctx[1]);

    if (text.includes("READY uds=")) {
      this.ready = true;
      if (this.state === "starting") this.state = "running";
    }
    if (/\b(failed|fatal)\b/i.test(text) && !text.includes("WARNING")) {
      this.error = text;
    }
  }

  private onExit(proc: ChildProc, code: number): void {
    if (this.proc === proc) {
      this.proc = null;
      this.pid = null;
    }
    this.ready = false;
    if (this.state === "stopping" || code === 0) {
      this.state = "stopped";
    } else {
      this.state = "error";
      if (this.error === null) this.error = `engine exited with code ${code}`;
    }
  }

  private async pump(stream: ReadableStream<Uint8Array>): Promise<void> {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let newline = buffer.indexOf("\n");
        while (newline >= 0) {
          this.onLine(buffer.slice(0, newline));
          buffer = buffer.slice(newline + 1);
          newline = buffer.indexOf("\n");
        }
      }
      if (buffer !== "") this.onLine(buffer);
    } catch {
      // The stream can reject when the child is killed; state follows `exited`.
    }
  }
}
