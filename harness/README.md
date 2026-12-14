# Qwen4 Agentic Harness

A zero-runtime-dependency Bun project that sits between an agentic client (Zed +
MCP tools) and the bare-metal Qwen4 engine in the parent directory. It owns
everything the engine deliberately does not: HTTP/SSE, Qwen4 prompt rendering,
streaming reasoning/tool-call parsing, cancellation, and live telemetry.

```text
Zed Agent (+ MCP)                             Browser / phone HUD
POST /v1/chat/completions (SSE)               GET /hud + WS /ws/telemetry
             │                                           ▲
             ▼                                           │ 10 Hz merged frames
┌────────────────────────────────────────────────────────┴─────────┐
│                    BUN GATEWAY + HUD (:8000)                     │
│  auth + validation · Qwen4 renderer · streaming parser · telemetry│
└───────────────────────────────────┬──────────────────────────────┘
                                    │ NDJSON over Unix socket
                                    │ /tmp/engine.sock
                                    ▼
┌───────────────────────────────────────────────────────────────────┐
│                    BARE-METAL INFERENCE ENGINE                    │
│  weights · KV/prefix cache · raw prompt in · raw token text out   │
└───────────────────────────────────────────────────────────────────┘
```

## Quickstart

```sh
cd harness
bun test          # T1–T12 + tokenizer + cross-language echo, no GPU required
bun run demo      # fake engine + HUD on http://127.0.0.1:8000/hud
```

With the real engine:

```sh
# 1. Pack the V detokenizer once (5.6 MB; no JSON parsing at engine runtime)
python3 ../tools/export_tokenizer.py $HOME/qwen4/tokenizer.json ../build/tokenizer.bin

# 2. Start the engine first — it LISTENS on the socket and keeps weights loaded
#    (prints READY once weights are mapped; the gateway reports 503 until then)
../bin/qwen4_serve --serve-uds $HOME/qwen4/qwen4_core.q4e ../build/tokenizer.bin 6 /tmp/engine.sock
# (add --allow-swap only when the experts+2 GiB RAM guard would otherwise refuse)

# 3. Start the gateway with the exact BPE encoder (separate terminal)
QWEN4_TOKENIZER=$HOME/qwen4/tokenizer.json bun run start
# HUD:    http://127.0.0.1:8000/hud
# OpenAI: http://127.0.0.1:8000/v1
# Health: http://127.0.0.1:8000/healthz
```

Or run **only** the gateway and let the HUD drive the engine: open
`http://127.0.0.1:8000/hud` and use the **Engine Control** card (START / STOP /
RESTART), or `POST /control/engine/start`. The card lists the artifacts discovered on
this host (`.q4e` and `.gguf`); picking one selects the engine, because
`qwen4_serve --serve-uds` infers GGUF vs `.q4e` from the file extension. A start can
also carry a body, `POST /control/engine/start {"core":"…"}`. The gateway spawns
`bin/qwen4_serve` with `QWEN4_CORE`/`QWEN4_TOKENIZER_BIN` and streams its startup log
(including `ctx=…`) into the card. Set `QWEN4_CONTROL=0` to disable this.

The HUD has two reciprocal views, switchable from the top tabs or with
`F1`/`F2` (`1`/`2`, `Alt+1`/`Alt+2`): **`[F1] ENGINE & DASHBOARD`** (engine
control, pipeline, GPU/host telemetry, API request log) and **`[F2] KV &
SESSIONS`** (storage budget, retention policy, session list, inspector, audit
log). Each view embeds a compact card that expands into the other; `/` focuses
the session filter and `Esc` clears it or returns to F1.

The KV workspace manages the cache in two tiers. RAM rows come from the live
snapshots: `SAVE SNAPSHOT`/`NEW SESSION` capture the live prefix, and rows offer
`LOAD`/`PIN`/`UNPIN`/`OFFLOAD`/`×`. Disk rows are the persistent warm tier
targeted by snapshot `id`; `/` filters, a single click selects into the
inspector, and a double click promotes a disk snapshot into RAM. `PRUNE STALE`
deletes TTL-expired unpinned snapshots, `PURGE ALL DISK` deletes all unpinned
snapshots, and `DRY RUN` logs what a prune would reclaim. `CONFIG` edits the
disk budget, TTL, and high-water mark at runtime. This is idle-only: the gateway
returns `409 engine_busy` during a generate. The same API is available at
`GET /control/cache` and
`POST /control/cache {"action":"snap|load|pin|unpin|drop|clear|purge|prune","slot":1}`
or `{"action":"load|pin|unpin|drop","id":"turn-64-1a2b3c4d"}`, plus
`{"action":"policy","budget_mb":4096,"ttl_h":24,"high_water_pct":90}`.

RAM snapshots are process-local. Disk snapshots survive a restart and are
restored automatically when no RAM slot matches, so switching Zed threads or
restarting the engine resumes from a warm prefix. Each file carries a
fingerprint (`model:quant:ctx:core-size:mtime`); after a rebuild or requantize,
old files are hidden (not deleted). Unpinned snapshots are reaped by TTL (age
since last use) and by LRU when the budget is exceeded; pinned ones are exempt.
There is no compression. Set `QWEN4_KV_DIR` (default `$HOME/.cache/qwen4/kv`),
`QWEN4_KV_MAX_MB` (default `2048`), `QWEN4_KV_TTL_H` (default `72`, `0`
disables TTL), `QWEN4_KV_HIGH_WATER_PCT` (default `90`; LRU evicts down to
`high - 10`), or `QWEN4_KV_DISK=0` to disable the tier. Run
`bin/qwen4_serve --test-kv-disk [dir]` for a GPU-free
write/read/CRC/fingerprint/pin/TTL selftest.

### Concurrency

The engine runs **one request at a time**. The gateway owns a single-flight FIFO
queue (`QWEN4_QUEUE_DEPTH`, default `6`): a second concurrent completion waits
instead of racing into the engine, and overflow returns `429 queue_full` with
`Retry-After: 5`. The first-frame watchdog is armed only when a request is
dispatched. A client abort removes a queued request without touching the engine;
an aborted active request cancels and frees the slot as the engine unwinds.
Read-only and disk-only cache actions are allowed during a generation; RAM/live
mutations return `409`. There is no mid-generation preemption or batching.
Snapshot creation is skipped below `QWEN4_KV_MIN_SNAP_TOKENS` so tiny auxiliary
requests (thread titles) don't evict the two RAM slots or write junk `.qkv`
files.

Point an OpenAI-compatible agent at `http://127.0.0.1:8000/v1` with model id
`qwen4-35b-a3b` (or whatever the engine reports in `meta.model_id`). If
`QWEN4_API_KEY` is set, send `Authorization: Bearer <key>`; the HUD accepts
`/hud?token=<key>` and `/ws/telemetry?token=<key>`.

## Layout

| Path | Role |
| --- | --- |
| `src/server.ts` | `Bun.serve`: routes, SSE framing, engine lifecycle, WS broadcast |
| `src/engine-client.ts` | NDJSON Unix-socket client (`generate`/`cancel`/`cache`/`meta`) |
| `src/qwen4-template.ts` | Validation, tool-result reorder, ChatML/XML rendering |
| `src/tokenizer.ts` | Exact byte-level BPE prompt encoder (validated vs HF) |
| `src/qwen4-parser.ts` | Streaming FSM: reasoning / content / `<tool_call>` |
| `src/telemetry.ts` | TTFT, tok/s, phase, KV stats, rolling sparkline |
| `src/debug-log.ts` | Opt-in raw HTTP capture for the HUD request log (auth redacted) |
| `src/engine-supervisor.ts` | Spawns/stops the engine and tails its log for the HUD |
| `src/hw-metrics.ts` | `nvidia-smi` CSV + `/proc/stat` + `/proc/meminfo` |
| `src/hud.html` | Single-file monochrome HUD + canvas sparkline |
| `tests/spec.test.ts` | T1–T10 |
| `tests/gateway.test.ts` | T11–T12 |
| `tests/helpers/mock-engine.ts` | Scripted UDS engine + in-process fake engine |
| `tests/tokenizer.test.ts` | BPE IDs vs HuggingFace fixtures |
| `tests/engine-echo.test.ts` | Bun → V UDS bridge → binary detokenizer |
| `scripts/demo.ts` | Fake-engine HUD demo (`bun run demo`) |
| `docs/PROTOCOL.md` | Authoritative wire contract |
| `protocol/engine_protocol.h` | Op strings/limits for the V/CUDA engine side |
| `../src/uds/` | V UDS bridge, binary detokenizer, UTF-8 buffer |
| `../src/serve_uds.v` | `--serve-uds` / `--uds-echo` engine commands |
| `../tools/export_tokenizer.py` | `tokenizer.json` → `build/tokenizer.bin` |

## Configuration

| Env var | Default | Meaning |
| --- | --- | --- |
| `QWEN4_ENGINE_SOCKET` | `/tmp/engine.sock` | Engine Unix socket |
| `QWEN4_ENGINE_FIRST_FRAME_MS` | `60000` | Fail a request if the engine sends no frame (prefix/progress/tok) within this window after dispatch; `0` disables |
| `QWEN4_PORT` | `8000` | HTTP port |
| `QWEN4_HOST` | `127.0.0.1` | Bind address (keep loopback unless auth is set) |
| `QWEN4_API_KEY` | unset | If set, `Bearer` auth is required for `/v1/*`, `/hud`, WS |
| `QWEN4_TOKENIZER` | unset | Path to `tokenizer.json`; required by the V engine (`prompt_ids`) |
| `QWEN4_DEFAULT_THINKING` | `1` | `0` starts the parser in `CONTENT` |
| `QWEN4_THINK_OPEN` | `<think>` | Pipe-separated open markers to strip |
| `QWEN4_THINK_CLOSE` | `</think>` | Reasoning close marker |
| `QWEN4_ALLOW_CONTROL_TOKENS` | unset | `1` disables the injection guard entirely (the tokenizer then emits real control ids; trusted debugging only) |
| `QWEN4_ESCAPE_CONTROL_TOKENS` | `1` | `0` restores hard rejection (400) of reserved tokens; the default neutralizes them in free-form text with a zero-width non-joiner |
| `QWEN4_ENFORCE_MODEL` | `0` | `1` rejects a `model` id that does not match `meta.model_id` (404); `0` accepts any id (single-model local servers, e.g. Zed's display name) |
| `QWEN4_DEBUG` | unset | `1` captures raw HTTP exchanges for the HUD request log |
| `QWEN4_DEBUG_MAX_BYTES` | `131072` | Per-body cap for the debug log (raise for long agent prompts) |
| `QWEN4_CONTROL` | `1` | `0` disables HUD start/stop/restart of the engine |
| `QWEN4_ENGINE_BIN` | `bin/qwen4_serve` | Engine binary the HUD spawns |
| `QWEN4_CORE` | `$HOME/qwen4/qwen4_core.q4e` | Default artifact the HUD spawns (`.q4e` **or** `.gguf`) |
| `QWEN4_GGUF` / `QWEN4_ARTIFACTS` | unset | Extra artifacts to offer in the HUD picker (`QWEN4_ARTIFACTS` is `:`-separated) |
| `QWEN4_CTX` | unset | GGUF context override; unset auto-sizes from the boot-time VRAM plan (same 4096→32768 ladder as `.q4e`) |
| `QWEN4_ENGRAM` | sibling `qwen4_engram.bin` | GGUF Engram/PLE file |
| `QWEN4_TOKENIZER_BIN` | `build/tokenizer.bin` | Engine detokenizer sidecar (not `QWEN4_TOKENIZER`) |
| `QWEN4_THREADS` | `6` | Engine CPU threads |
| `QWEN4_ALLOW_SWAP` | `1` | `0` omits `--allow-swap` from the spawn |
| `QWEN4_KV_DIR` | `$HOME/.cache/qwen4/kv` | Persistent KV snapshot directory (warm tier) |
| `QWEN4_KV_MAX_MB` | `2048` | Disk snapshot budget; LRU-evicts unpinned entries past it |
| `QWEN4_KV_TTL_H` | `72` | Reap unpinned disk snapshots older than this many hours (`0` disables) |
| `QWEN4_KV_HIGH_WATER_PCT` | `90` | LRU evicts when usage exceeds this % of budget, down to `high - 10`% |
| `QWEN4_KV_MIN_SNAP_TOKENS` | `2048` | Skip snapshots below this position so tiny requests don't churn RAM slots / `.qkv` (`0` disables) |
| `QWEN4_KV_DISK` | `1` | `0` disables the disk tier (RAM-only snapshots) |
| `QWEN4_QUEUE_DEPTH` | `6` | Requests queued behind the single engine slot; overflow returns `429 queue_full` |

`createGateway()` also accepts overrides (`thinkOpen`, `thinkClose`,
`defaultThinking`, `maxCtx`, `modelId`, `guardToolResults`,
`rejectToolSchemaRequired`, `maxBodyBytes`, `engine`, `hw`, …) for tests or
embedding.

## HTTP surface

| Route | Notes |
| --- | --- |
| `GET /v1` | API index (models/chat/hud links); never a bare 404 |
| `POST /v1/chat/completions` | OpenAI-compatible, streaming and non-streaming |
| `GET /v1/models` | Model id, context window, quantization, engine version |
| `GET /v1/models/:id` | Single model, or `404 model_not_found` |
| `GET /healthz` | Engine link state + uptime (includes `debug`) |
| `GET /control/queue` | Active + queued requests (`id`, `status`, `wait_ms`, `prompt_tokens`, `label`) |
| `POST /control/queue/cancel` | `{"id":"req_…"}` — drop a still-queued request (never dispatched) |
| `GET /hud` | Monochrome HUD, including the API request log when debug is on |
| `GET /debug/requests` | Recent raw HTTP exchanges (`?since=<seq>`), redacted auth |
| `POST /debug/enable` | Toggle capture at runtime (`{"enabled":true}`) |
| `POST /debug/clear` | Drop captured exchanges |
| `GET /control/engine` | Engine supervisor state: state, pid, ctx, ready, log tail |
| `POST /control/engine/start` | Spawn `qwen4_serve --serve-uds` (optional `{"core"}` picks the artifact) |
| `POST /control/engine/stop` | SIGTERM the engine (SIGKILL after 8 s) |
| `POST /control/engine/restart` | stop + start |
| `WS /ws/telemetry` | Merged engine/session/host frames, ~10 Hz |

Debug capture is opt-in. Start with `QWEN4_DEBUG=1`, or use the HUD's
**ENABLE DEBUG** button (which calls `POST /debug/enable`). Each entry shows the
method, status, duration, request headers (auth masked), the raw request body,
and a JSON or SSE-preview response. This is the fastest way to see exactly what
an agent such as Zed sent when it reports a generic "unexpected error".

Streaming emits standard `chat.completion.chunk` objects:

- `delta.reasoning_content` for the thinking trace,
- `delta.content` for the answer,
- `delta.tool_calls[]` with `{index, id, type:"function", function:{name, arguments}}`,
  where `arguments` is a JSON string,
- a final chunk with `finish_reason` (`stop`/`length`/`tool_calls`/`error`),
- `[DONE]`.

Validation failures are JSON errors with OpenAI-shaped bodies. Pre-stream
failures use real HTTP statuses (`400`, `401`, `413`, `422`, `503`). Once an SSE
stream is open, an engine or tool parse failure is sent as a `data: {"error":…}`
frame followed by `[DONE]`, because the status line is already committed.

## Prompt and parser behaviour

- Rendering follows the **Qwen3-Coder** template (the XML tool dialect):
  `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`.
  Consecutive `tool` messages collapse into one `<|im_start|>user` turn with
  multiple `<tool_response>` blocks, so tool results are reordered to match the
  assistant's `tool_calls[]` order before rendering.
- This checkpoint's added tokens are `<|im_start|>` 248045, `<|im_end|>` 248046,
  `<tool_call>` 248058, `</tool_call>` 248059, `<tool_response>` 248066,
  `</tool_response>` 248067, `<think>` 248068, `</think>` 248069. The engine
  stops on 248044 (`<|endoftext|>`) and 248046. (These are **not** the Qwen3
  `151xxx` ids.)
- With `enable_thinking:false` the prompt prefills the empty reasoning block
  `<think>\n\n</think>\n\n`, and the parser starts in `CONTENT`.
- The Bun encoder produces exact `prompt_ids`; the V writer thread detokenizes
  ids, buffers incomplete UTF-8, and frames `tok.text` off the decode thread.
- Tool-call parameter values are coerced using the request's JSON Schema
  (`integer`, `number`, `boolean`, `object`, `array`, `null`), and malformed
  values become `tool_parse_error`.
- The parser starts in `THINKING`, holds only an ambiguous delimiter suffix
  (≤ delimiter length), flushes everything else immediately, treats
  `<tool_call>` as an implicit end of reasoning, and supports open markers both
  in the prompt and at the start of the stream.
- Tool names are validated against `[A-Za-z0-9_.:/-]` and preserved byte for
  byte, so MCP namespaces (`filesystem:read`, `mcp/server.tool`) route correctly.
- Every assistant turn, including history, is rendered with the checkpoint's
  think block (`<think>{reasoning}</think>`, or `<think></think>` when reasoning
  is off) and the generation prompt ends with `<think>` (or `<think></think>`).
  This is required for KV prefix reuse: a generated reply must be an exact
  prefix of the next request's prompt. `tests/spec.test.ts` asserts that
  `turn1 + reply` is a prefix of `turn2`.
  Any free-form text containing `<|im_start|>`, `<|im_end|>`, `<tool_call>`,
  `<tool_response>`, or think markers is neutralized with a zero-width
  non-joiner by default (user, system, tool, assistant, reasoning, and replayed
  string tool arguments). Set `QWEN4_ESCAPE_CONTROL_TOKENS=0` to reject with
  `400 control_token_injection` instead, or `QWEN4_ALLOW_CONTROL_TOKENS=1` to
  pass the raw tokens through (trusted debugging only). The guard set is the
  template delimiters plus the loaded tokenizer's `added_tokens`, so
  checkpoint-specific specials (vision, audio, FIM, `file_sep`, ...) are covered
  without maintaining a second list. On the way out, the gateway reverses those
  escapes **after** the parser has classified the text, so API output is
  lossless and an invisible ZWNJ cannot leak into files or patches.

## Tests (T1–T12)

| ID | Coverage |
| --- | --- |
| T1 | ChatML rendering, tool preamble, assistant XML calls, sampling clamps |
| T2 | Tool-result reorder, orphan rejection, unmatched-id warning |
| T3 | Injection guard, MCP names, schema `required` policy, `tool_choice` |
| T4 | Every two-way and byte-at-a-time split of think delimiters |
| T5 | Thinking disabled, truncated reasoning, immediate close marker |
| T6 | XML tool calls split at every byte, multi-function blocks, JSON fallback |
| T7 | `<think>`, newline/space-prefixed and absent open markers |
| T8 | Schema coercion for every JSON type; `tool_parse_error` paths |
| T9 | Sequential calls, content between calls, implicit reasoning end, `<|im_end|>` |
| T10 | Real UDS client against a split-frame mock engine; cancel; disconnect |
| T11 | Models/auth, streaming SSE, non-stream usage, 413/422, body cap, abort, offline 503 |
| T12 | HUD HTML, WS telemetry cadence and request totals |
| Prefix | LCP/snapshot-ring logic; `make test-prefix` runs the real-logits gate |

`bun run typecheck` (TypeScript 7, `strict`) is clean.

Gates:

```sh
make test-uds      # V prefix/uds unit tests + this Bun suite
make test-prefix PREFIX_ALLOW_SWAP=1   # real-logits equivalence; auto-selects a nonzero core
```

`PREFIX_CORE=/path/to/core.q4e` overrides the artifact. `--allow-swap` (or
`QWEN4_NO_RAM_GUARD=1`) is the explicit opt-in past the `experts + 2 GiB` guard.
`PREFIX_NO_REBUILD=1` reuses the existing `bin/qwen4_serve` (useful while an
unrelated source file is mid-edit).

## Design decisions and spec deviations

1. **Tokenizer split.** The `.q4e` artifact carries no tokenizer, and V 0.5.3's
   regex engine rejects Qwen's `\p{L}`/lookahead pre-tokenizer. The gateway runs
   the exact byte-level BPE encoder (IDs match `tokenizers` on every fixture), and
   the engine detokenizes ids from a 5.6 MB binary sidecar. This keeps the
   engine's zero-allocation decode loop intact: ids go through a channel to a
   writer thread, which does detokenization, UTF-8 buffering, JSON and socket I/O.
   `bin/qwen4_serve` is a GC build for the long-lived control threads;
   `bin/qwen4_gp107` stays `-gc none` for the deterministic gates.
2. **Template is verified, not guessed.** The renderer mirrors the public
   Qwen3-Coder Jinja template and the checkpoint's `response_template`, which
   declares `<think>` / `</think>` and the `<tool_call>` XML grammar.
3. **MCP names keep their namespaces.** The allowlist was expanded instead of
   aliasing, so the name returned to Zed is exactly the name it sent.
4. **`required` is accepted with a warning.** The Qwen template renders it as
   metadata (`<required>…</required>`), and MCP schemas use it heavily.
   `rejectToolSchemaRequired: true` restores the stricter v1 behaviour.
5. **TTFT only starts on a post-prefill frame.** `is_prefill_done:false` frames
   do not start the clock; engines that omit the field are treated as
   post-prefill.
6. **`preserve_thinking:false` is allowed but warned.** Dropping earlier
   assistant reasoning mutates history and invalidates the KV prefix cache,
   which is the main reason to keep the default `true`.
7. **Streaming tool calls are emitted whole.** Arguments are assembled until
   `</tool_call>` and sent as one `arguments` JSON string. This is valid OpenAI
   streaming and avoids exposing partial XML to the client.
8. **Prefix reuse restores state, it does not truncate KV.** An exact
   continuation keeps the live state and skips the cached prefix. Otherwise it
   restores the highest snapshot whose *stored token prefix* matches the new
   prompt, then prefills the suffix. A snapshot is self-contained: GDN
   recurrent+conv, PLE conv, indexer rolling sums, **and** the positional QSA
   K/V + indexer-K caches. That last part is what makes cross-session restore
   sound — a short auxiliary request overwrites the live positional KV, and
   restoring a conversation's snapshot puts its KV back too. Two snapshots are
   C-malloc'd lazily on first capture (host RAM, not VRAM): slot 0 is the
   system/tools prefix (`snapshot_at`), slot 1 is the longest completed turn.
   Matching by tokens (not by the last request's LCP) means a short auxiliary
   request cannot invalidate a long conversation, and a shorter turn never
   evicts a longer snapshot. The first `tok` frame carries `kv_hit_pct` (prompt
   tokens skipped).
9. **Rendered history must be byte-identical to the generated turn.** The
   checkpoint's Jinja template renders an assistant body as
   `<|im_start|>assistant\n<think>{trim(reasoning)}</think>{trim(content)}{tool_calls}<|im_end|>`
   with no separators, and non-string arguments use Jinja `tojson` (sorted
   keys, `, `/`: `, HTML/ASCII escaping). Any extra newline or re-serialization
   changes the token stream, so the next request's LCP stops at that turn and
   the prefix cache falls back to the system snapshot. Engine logs now print
   `lcp=` and the first divergent token ids to make this diagnosable.

## Known gaps / next steps

- `make test-prefix` was executed against the real nonzero core
  `$HOME/qwen4/qwen4_core.q4e` with `PREFIX_ALLOW_SWAP=1`:
  `PREFIX snapshot-bytes PASS`; exact, turn and system restores all reported
  `cos=1.000000000` and `max_delta=0`. The synthetic `build/full` core is
  zero-weight, so the gate refuses it (cold logits all zero); `PREFIX_CORE`
  auto-prefers the real core.
- The tree-wide rebuild previously blocked by `src/gguf_model.v` now compiles
  cleanly, so plain `make test-prefix` rebuilds `bin/qwen4_serve` without
  `PREFIX_NO_REBUILD=1`.
- Snapshots are host RAM, not VRAM: roughly 459 MiB per slot at 32k for GGUF
  (63 MiB recurrent + ~396 MiB QSA KV/indexer) and ~433 MiB for `.q4e`. Both
  slots are lazy, so a short-context run or a run that never snapshots pays
  nothing.
- Only `<|im_end|>`/`<|endoftext|>` are stop tokens. User-supplied stop strings
  are accepted but not yet enforced in V.
- `top_p`/`top_k` are forwarded; the current V sampler uses temperature only.
- The gate ran real 35B prefills (300/100/64-token sequences), not a full
  conversation/generation; the UDS protocol path is covered by
  `tests/engine-echo.test.ts`.
- Optional request timeout and per-request cancellation budget.
