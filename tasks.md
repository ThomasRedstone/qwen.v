# Tasks / Investigations

> Recorded from the operator's investigation on 2026-12-12 and updated as work
> landed. Phase 1 (EINTR retry + snapshot-preserving error path) is implemented;
> see **Phase 1 implemented** and **Status** below. The JSONL trace remains a
> proposal. This file tracks the GSQ-RCO agentic-prefill investigation, not the
> Phase 6 prefill experiment (`docs/GGUF_PHASE6.md`).

## GSQ-RCO agentic prefill: cache miss + EINTR shutdown

### Observed HUD state

| Field | Value |
| --- | --- |
| Prompt | `17,508 / 17,508 tok (100%)` |
| KV HIT | `4,289` |
| PREFILLED | `1,520` |
| REMAINING | `0` |
| Elapsed | `159.07 s` |
| Finish | `DONE · error` |
| Engine | `qwen4-35b-a3b-iq3_xxs` / `IQ3_XXS` (GGUF) |

### Arithmetic

- Prompt: **17,508** tokens.
- Reused prefix (correct): **4,289** tokens.
- Tokens that still needed prefill: `17,508 - 4,289 = 13,219`.
- Tokens actually prefilled: **1,520**.
- Remaining shown: **0** → the request terminated, it did not finish.

### Phase 0 findings (2026-12-12, evidence captured)

Times are `+02:00` local; the Zed thread DB stores UTC.

1. **The `EINTR` is real and confirmed.** `~/.local/share/zed/logs/Zed.log`
   records at `07:51:01`:
   - `Turn execution failed: io_uring_enter(wait): errno 4`
   - `Error in model response stream: io_uring_enter(wait): errno 4`

   `telemetry.log` records the same message as `Agent Panel Error Shown` and a
   turn of `2,169,183 ms` (36.2 min, exactly `07:14:52 → 07:51:01`). This is
   the engine's `err` frame (`code=internal`), not `client_cancelled`: the
   gateway uses `idleTimeout: 0`, no disconnect/unavailable event was logged,
   and the engine stayed connected and kept serving other requests.
2. **The 4,289 hit was correct, not a cache divergence.** Zed's own usage for
   the preceding turn is `input_tokens=4,101`, `output_tokens=188` →
   `4,101 + 188 = 4,289`. The 17,508-token prompt is that exact continuation
   plus ~13.2k genuinely new tokens from four `read_file` tool results
   (`README.md`, `BLUEPRINT.md`, `CONTEXT_CONTRACT.md`, `Makefile`; ~68.5 KB of
   raw results). There is no renderer/template mismatch in this run; the old
   `start=3814` was the system snapshot. Keep the `lcp`/`diverge_at` line, but
   do not treat this boundary as a bug.
3. **Zed retried the same request five times** (`attempt` 0–4) across the
   36 min. Each attempt ran ~159 s ≈ 1,520 tokens at 9.6 tok/s and then hit
   `EINTR`; the HUD showed the last attempt. The failure is repeatable per
   attempt, not a one-off.
4. **The error path is more destructive than a cancel.** On an internal error
   `serve_uds.v` calls `clear_prefix_cache()`, which clears the live `cached`
   **and every snapshot** (`src/prefix_cache.v:282`, `src/gguf_model.v:2338`).
   The `server.cancelled()` path only clears `cached`. So one `EINTR` throws
   away the warm system + turn snapshots, and every retry starts over from the
   4,289/3,814 boundary.
5. **The serving binary carries Boehm GC.** `bin/qwen4_serve` is built with
   `-prod -cc gcc` (no `-gc none`) and links `GC_suspend_sigaction` /
   `v_gc_init`; `bin/qwen4_gp107` is `-gc none`. Boehm stops/restarts mutator
   threads with `SIGPWR`/`SIGXCPU` without `SA_RESTART`, so a GC cycle in the
   framing/detokenization thread can interrupt the prefill thread blocked in
   `io_uring_enter(..., GETEVENTS)`. This is the leading, code-consistent
   source of `errno 4`; only a live trace can name the exact signal.
6. **Why the `prefix:` line is gone.** It is printed to stdout without a
   flush; with stdout piped/redirected libc buffers it, the supervisor keeps
   only a 200-line in-memory ring (`engine-supervisor.ts`), and `run-local.sh`
   truncates `/tmp/qwen4-engine.log` with `>`. The failed run was
   supervisor-started, so `cached=`/`restored=` never reached disk. The exact
   arithmetic in item 2 makes them unnecessary for this diagnosis.
7. **Secondary finding:** repeated `failed to generate thread title: messages[0]
   contains the reserved control token "<|im_start|>"` (HTTP 400). Zed's title
   request includes text containing the literal marker (likely a pasted log).
   `QWEN4_ESCAPE_CONTROL_TOKENS=1` neutralizes it without changing the main
   request.
8. **Recovered payloads:** thread `31b0f5e3-…` is in
   `~/.local/share/zed/threads/threads.db` (SQLite; `data` is zstd). It holds
   the user message, two agent turns, and their tool results; extracted to
   `/tmp/zed-thread-31b0.json` via a read-only `mode=ro&immutable=1` query.
   The failing continuation itself was never persisted (DB `updated_at`
   `05:24 UTC`, failure `05:51 UTC`).

### Phase 1 implemented (2026-12-12)

- `src/engram_io.v`: `enter_or_retry()` wraps every `io_uring_enter`
  (`acquire`, `submit_uring`, `wait_slot`, `begin_rows`, `wait_rows`) and retries
  on `EINTR`; `submit_pread()` retries `pread`. Retries increment
  `EngramIo.eintr_retries` and log sparsely (`retries=1`, then every 1000) so a
  live run proves the source without flooding stdout. Non-`EINTR` failures keep
  their old error/fallback behaviour.
- `src/serve_uds.v`: an internal error now clears only `cached` on both the
  `.q4e` and GGUF paths; token-keyed snapshots survive, so the next attempt can
  restore the best snapshot instead of cold-prefilling the conversation.
- Validation:
  - `make bin/qwen4_serve` clean; `v test src/uds/ src/prefix/` pass;
    `bun run typecheck` clean; `bun test` 87 pass.
  - `./bin/qwen4_serve --test-engram …` PASS.
  - Forced `EINTR` with `strace -e inject=io_uring_enter:error=EINTR:when=1+3`:
    **10,019 injected EINTRs, selftest PASS** (retry log fires).
  - Forced pread backend (`io_uring_setup` → `EPERM`) plus
    `pread64:error=EINTR:when=5000+7`: **841 injected EINTRs, PASS**.
- Remaining work is listed under **Status**.

### Suggested fixes (evaluated)

- **Retry `EINTR` (implemented):** in `src/engram_io.v` every `io_uring_enter`
  (and the `O_DIRECT` `pread` fallback) is now retried on `EINTR`; any other
  negative return still surfaces as a structured error.
  ```c
  do { ret = io_uring_enter(...); } while (ret == -1 && errno == EINTR);
  ```
- **Cache boundary: no fix needed.** The 4,289 hit was correct append-only
  reuse (see Phase 0 item 2); keep the token dump only for future regressions.
- **Prefer `.q4e` for agentic work:** switch `QWEN4_CORE` / the HUD artifact to
  `$HOME/qwen4/qwen4_core.q4e` and compare cold/warm prefill and crash
  behaviour.
- **Do not force a 13k cold prefill on every turn (implemented):** token-keyed
  snapshots are no longer wiped by an internal error, so a retry restores the
  best snapshot. Verify via the `prefix:` line (`cached`, `lcp`, `start`,
  `hit`, `restored`, `reset`).
- **Add cancellation/heartbeat checks** so a stuck prefill can be aborted and
  diagnosed rather than appearing to hang.

## Proposed structured trace (JSONL)

Goal: replace screenshot transcription with a timeline that shows the cache
decision, the exact divergent token, prefill heartbeat, and the failing syscall.

### 1. Gateway (`harness/src/server.ts`)

One line per request, after tokenization:

```json
{
  "ts": "2026-12-13T08:00:00Z",
  "req_id": "req_...",
  "http_status": 200,
  "prompt_tokens": 17508,
  "cache_key": "…prompt_cache_key…",
  "messages_hash": "sha256:…",
  "rendered_prompt_hash": "sha256:…",
  "system_prefix_tokens": 3814,
  "error": null
}
```

- `messages_hash` changing without `rendered_prompt_hash` changing (or vice
  versa) isolates the client vs. template renderer.
- `system_prefix_tokens` makes `snapshot_at` regressions visible.

### 2. Engine prefix decision (`src/prefix_cache.v`)

One line per `prepare_prefix()`:

```json
{
  "ts": "2026-12-13T08:00:00Z",
  "req_id": "req_...",
  "cached_len": 17508,
  "new_ids_len": 17508,
  "lcp": 4289,
  "resume_start": 4289,
  "snapshot_restored": true,
  "snapshot_slot": 1,
  "divergence_index": 4289,
  "context_before": [248068, 198],
  "context_at": 4289,
  "context_after": [30, 31, 32],
  "divergence_tokens": [846, 8678]
}
```

The `divergence_context` is the smoking gun: `198` is a newline, `248068` is
`<think>`, etc.

### 3. Prefill heartbeat (`src/serve_uds.v` / `prefill_*`)

Every batch (or every 256 tokens), append:

```json
{
  "ts": "2026-12-13T08:00:00Z",
  "req_id": "req_...",
  "batch_index": 6,
  "tokens_processed": 1520,
  "elapsed_ms": 159000,
  "tokens_per_sec": 9.6,
  "io_uring_status": "ok" | "interrupted" | "-1/errno=4",
  "vram_used_mb": 3414
}
```

A final line on failure should include `errno`, `phase` (`prefill`/`decode`),
and whether it was retried.

### 4. Tokenizer dump (opt-in, per request)

- `trace/req_<id>_prompt_ids.json` — the exact `prompt_ids` array.
- `trace/req_<id>_rendered_prompt.txt` — the exact rendered string.
- Then a small diff script finds the first differing token/index between
  consecutive turns.

### Implementation sketch (for later)

TypeScript:

```ts
import { appendFileSync } from "fs";
const trace = (obj: unknown) =>
  appendFileSync("trace_gateway.jsonl", JSON.stringify({ ts: Date.now(), ...obj }) + "\n");
```

V:

```v
import os
import time

fn (mut m Model) trace_prefix(lcp int, new_ids []u32) {
	mut f := os.open_append('trace_engine.jsonl') or { return }
	defer { f.close() }
	mut context := ''
	if lcp > 0 && lcp < new_ids.len {
		start := if lcp > 2 { lcp - 2 } else { 0 }
		end := if lcp + 2 < new_ids.len { lcp + 2 } else { new_ids.len }
		context = '${new_ids[start..end]}'
	}
	f.writeln('{"time":"${time.now()}","cached_len":${m.prefix.cached.len},"new_len":${new_ids.len},"lcp":${lcp},"context":"${context}"}') or {}
}
```

## Next-run capture (no code changes)

The failure evidence is transient. To capture a live repro, line-buffer the
engine and tee it, keep the gateway output, and dump the debug ring before any
restart.

```sh
# 1. engine: line-buffered so prefix: lines reach disk immediately
rm -f /tmp/engine.sock
stdbuf -oL -eL ./bin/qwen4_serve --serve-uds "$CORE" build/tokenizer.bin 6 \
  /tmp/engine.sock --allow-swap 2>&1 | tee -a /tmp/qwen4-engine-$TS.log

# 2. optional: prove the signal source (slower; use only for the repro)
strace -ff -tt -s 200 \
  -e trace=io_uring_enter,io_uring_register,io_uring_setup,pread64 \
  -e signal=all -o /tmp/qwen4-strace-$TS.log \
  stdbuf -oL -eL ./bin/qwen4_serve --serve-uds "$CORE" build/tokenizer.bin 6 \
  /tmp/engine.sock --allow-swap

# 3. gateway: full bodies + control tokens neutralized
cd harness
QWEN4_TOKENIZER="$HOME/qwen4/tokenizer.json" \
QWEN4_DEBUG=1 QWEN4_DEBUG_MAX_BYTES=2097152 \
QWEN4_ESCAPE_CONTROL_TOKENS=1 \
bun run src/server.ts 2>&1 | tee -a /tmp/qwen4-gateway-$TS.log

# 4. after the failure, before restarting anything (ring is 50 entries)
curl -s http://127.0.0.1:8000/debug/requests > /tmp/qwen4-debug-$TS.json
curl -s http://127.0.0.1:8000/control/engine > /tmp/qwen4-control-$TS.json
```

Notes:
- The engine error string is only sent over UDS → SSE (Zed shows it); it is not
  printed by the engine and the HUD stores only `code`, so keep the gateway
  stream (or Zed's log) too.
- `stdbuf -oL` is what makes `prefix:` lines durable; without it a `SIGTERM`
  can discard the buffered tail.
- Optional A/B for the GC hypothesis (diagnostic only): run once with
  `GC_DONT_GC=1`. It disables collection, so treat it as a probe, not a fix.
- Re-running with the same two turns on `.q4e` vs GGUF should now produce the
  same LCP/`hit` (same harness and tokenizer); a difference would isolate a
  GGUF snapshot bug.

## Status

- [x] Resolve the 4,289 boundary: it is `4,101 in + 188 out`, i.e. correct
      append-only reuse; the 13.2k difference is new `read_file` output.
- [x] Confirm the `EINTR`: `io_uring_enter(wait): errno 4` (not
      `client_cancelled`, not a gateway timeout).
- [ ] Name the interrupting signal (`strace -e signal=all` / `GC_DONT_GC=1`).
- [x] Add `EINTR` retry loops in `engram_io.v` (and `pread`), with a structured
      error for non-`EINTR` failures.
- [x] Stop wiping snapshots on an internal error (only clear `cached`).
- [ ] Flush/emit the `prefix:` and fatal-error lines so they survive a kill.
- [ ] Decide whether the trace is always-on (bounded ring) or env-gated
      (`QWEN4_TRACE=1`).
- [ ] Re-test on `.q4e` vs IQ3_XXS GGUF.
