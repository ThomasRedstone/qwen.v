# Held-out pinned-expert hit rate (`.q4e` vs GGUF `IQ3_XXS`)

Branch `main` (originally `feature/gguf-iq3-xxs`). Engine instrumentation: `pin_hits` / `pin_total` /
`ncpu_hist` in `src/model.v` and `GgufProf.{moe_hits,moe_pinnable,moe_total,ncpu_hist}`
in `src/gguf_model.v`; `QWEN4_KV_CTX` override in `src/arena.v`. Counters are reset
after prefill, so every number below is **decode-only** (per-token routing), not a
prompt artefact.

## TL;DR

**The Phase 5b-2 gap is not hit-rate decay.** Held-out routing survives almost as
well on GGUF as on `.q4e`:

| | in-domain (trace) | held-out mean | decay |
|---|---|---|---|
| `.q4e` (all 40 layers) | 41.6% | **30.8%** | −26% |
| GGUF (pinnable 17 layers) | 43.2% | **33.5%** | −22% |

The gap is **structural coverage**: GGUF can only pin the 17 layers whose
`gate`/`up`/`down` are all `IQ3_S`, so its VRAM hits cover only **~23% of all
routed calls** (vs `.q4e`'s ~31% across all 40 layers), and its `IQ3_S` CPU
fallback is slower per byte than `.q4e`'s `Q3_K` (GGUF `moe_cpu` ≈ 52 ms vs
`.q4e` `cpu_moe` ≈ 17 ms per token, prose/4096). Hitting a pinned expert still
saves real time, so the thread-pool barrier is **not** eating the gain.

## Blocker that invalidated the first `.q4e` run

`hitrate.py` pointed at `build/full/qwen4_core.q4e` (Dec 9 07:19), a **sparse
synthetic zero-weight fixture** (`make synthetic-full`; manifest `"source":
"synthetic", "sparse": true`), not the canonical
`$QWEN4_HOME/qwen4_core.q4e` (Dec 9 16:23; different md5). The synthetic zeros
decode `TOK 0` (the token `'!'`) at every step for every prompt, so all prompts
collapsed to the same route and produced an identical, meaningless **13.4%**. The
harness now uses the canonical artifact and aborts on a degenerate (single-token)
decode so this cannot silently recur.

Cross-check: wrapping each corpus in the chat template (`--no-think`) gives the
same held-out rates (prose 36.1 / code 23.8 / math 33.8), confirming the numbers
are not sensitive to prompt framing.

## Held-out matrix (`ctx`, decode-only)

Corpora `build/eval/hold{prose,code,math}.ids` (256 tokens each, freshly written,
disjoint from the trace prompt); `trace` = `build/ref/prompt_ids.txt` (in-domain).
`n=16` decode tokens (`n=8` for trace).

### `.q4e` — `route_cal.json`, 1440 experts, all 40 layers pinnable

| ctx | prose | code | math | trace |
|---|---|---|---|---|
| 4096 | 38.9% | 22.1% | 31.3% | 41.6% |
| 32768 | 38.1% | 21.9% | 31.5% | 41.0% |

Coverage of all routed calls == hit% (every layer is pinnable).

### GGUF `IQ3_XXS` — `tools/data/iq3_router_freq.txt`, 912 (4k) / 655 (32k) experts, 17 full-`IQ3_S` layers

hit% is over **pinnable calls** (17 layers); coverage is over **all 40 layers**.

| ctx | prose | code | math | trace |
|---|---|---|---|---|
| 4096 hit / cov | 13.7 / 5.8 | 58.0 / 24.6 | 28.9 / 12.3 | 43.2 / 18.4 |
| 32768 hit / cov | 10.3 / 4.4 | 48.6 / 20.6 | 20.9 / 8.9 | 32.9 / 14.0 |

GGUF's pinned set is smaller at 32k because the larger KV cache leaves less spare
VRAM (655 vs 912 experts).

## Rebalanced pin order

The original table was traced on a **code-heavy** prompt, which is why held-out code
hit 58.0% while prose hit only 13.7%. `tools/data/iq3_router_freq.txt` is now traced on
a **1:1:1 prose/code/math** corpus (1,500 tokens, fresh text distinct from the held-out
eval corpora; 3,899 entries, 204,000 selections over the 17 full-`IQ3_S` layers).
Held-out hit / coverage over all 40 layers:

| ctx | order | prose | code | math | mean cov |
|---|---|---|---|---|---|
| 4096 | old | 13.7 / 5.8 | 58.0 / 24.6 | 28.9 / 12.3 | 14.2 |
| 4096 | **balanced** | **36.4** / 15.5 | 56.2 / 23.9 | **69.7** / 29.6 | **23.0** |
| 32768 | old | 10.3 / 4.4 | 48.6 / 20.6 | 20.9 / 8.9 | 11.3 |
| 32768 | **balanced** | **29.8** / 12.7 | 47.8 / 20.3 | **58.0** / 24.6 | **19.2** |

Prose rises ~2.7× and math ~2.4× while code barely moves — exactly the intended effect
of removing the code bias. The high math hit is genuine domain concentration (the
decoded math continuation is fresh prose about Euler's formula, not a loop).

## Marginal value of a hit (interleaved A/B, prose, ctx=4096)

`pin,nopin,pin,nopin,…` in one burst (3 reps) to hold host load constant;
`moe_cpu` = CPU-pool ms/token. Host is under external load, so **medians**:

| engine | pin ms | nopin ms | saved | hit% | ms / 10% hit |
|---|---|---|---|---|---|
| `.q4e` | 17.03 | 25.71 | 8.68 | 38.9 | **2.23** |
| GGUF | 52.08 | 101.99 | 49.91 | 13.7 (5.8 cov) | 36.4 / 10% pinnable ≈ 86 / 10% coverage |

`.q4e` average CPU experts/token drops from 8/8 (unpinned) to 4.89/8 (pinned).
GGUF absolute `moe_cpu` is noisy (pin samples 98.8 / 48.9 / 52.1 ms) because its
GPU shared-expert work overlaps the CPU pool and external load swings ~2×; the
integer hit%/coverage counts are the reliable figures.

## Reading the gap

- **Hit-rate decay:** both engines lose ~22–26% of in-domain hit rate on held-out
  prompts. Real, but small and roughly equal — it does not explain the gap.
- **Coverage:** `.q4e` serves ~31% of all routed calls from VRAM; GGUF serves
  ~14% (mean), because only 17/40 layers are full-`IQ3_S` and its pin set is
  smaller. This is the dominant term.
- **Per-byte CPU cost:** GGUF `IQ3_S` AVX2 decode is slower than `.q4e` `Q3_K`, so
  every miss costs more (GGUF `moe_cpu` ≈ 3× `.q4e` `cpu_moe`).
- **Thread-pool barrier:** not the cause — a hit still saves ~2.2 ms per 10% on
  `.q4e`, and GGUF saves even more per hit because misses are costlier.

Raising GGUF coverage would need partial-`IQ3_S` pinning on the other 23 layers
(shelved: <2 ms ROI at current VRAM) or a denser pin order. Neither changes the
conclusion: keep both engines; `.q4e` is faster on this host, GGUF is the
quality/RSS win.

## Reproduction (harness lives in gitignored `build/eval/`)

```
# held-out corpora -> ids (build/eval/hold*.ids), then:
python3 build/eval/hitrate.py q4e      # .q4e matrix -> build/eval/hitrate_q4e.json
python3 build/eval/hitrate.py gguf     # GGUF matrix -> build/eval/hitrate_gguf.json
python3 build/eval/hitrate.py table    # combined table
python3 build/eval/ab_moe.py           # interleaved pinned/unpinned moe_cpu A/B

# single-run forms
QWEN4_KV_CTX=4096 QWEN4_PIN_EXPERTS=0 ./bin/qwen4_gp107 --profile-stages "$QWEN4_HOME/qwen4_core.q4e" <ids> 16 0
./bin/qwen4_gp107 --gguf-profile "$QWEN4_HOME/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" <ids> 16 "$QWEN4_HOME/qwen4_engram.bin" 4096 [--gguf-pin-mb 0]
```

Note: `make determinism` now defaults to the canonical
`$(HOME)/qwen4/qwen4_core.q4e` (it checks bit-identity only; override with
`CORE_BIN=...` for synthetic/checkpoint workflows).

## Router telemetry is decode-only (by design)

`.q4e` records the router histogram only for `B=1` decode steps
(`forward_token` → `route_record`). **Batched prefill does not record**: the
per-token loop that used to live in `pf_moe` was removed, so a `ROUTE_DUMP` taken
after a prompt contains exactly the generated tokens — a decode trace by
construction. (`pf_moe` did iterate the per-token packets, so the older note here
claiming it wrote "one packet repeated for every token" was inaccurate — but the
loop is gone anyway, so prompt tokens cannot enter a calibration.)

One sharp edge: `GEN` sends prompts shorter than 32 ids through the per-token
decode path, which *is* recorded. Calibration prompts must be **≥ 32 ids** (all
three seeds below are 43–56).

### Balanced decode-only `route_cal` A/B (2026-12) — no gain, keep the shipped table

Built `build/eval/route_cal_balanced.json` from three greedy 500-token
continuations (fresh prose/code/math seeds, zero overlap with the held-out
eval prompts), decode-only tracing, 1,500 tokens total, **8,957 nonzero**
`(layer, expert)` entries vs the shipped 9,561 — schema-identical.

Held-out decode hit % (16 decode tokens, `--profile-stages`, engine
`QWEN4_PIN_FILE`), `cpu_moe` = mean of the three prompts:

| ctx | cal | prose | code | math | mean | cpu_moe ms/tok |
|---|---|---|---|---|---|---|
| 4096 | shipped | 38.9 | 22.1 | 31.3 | **30.8** | 17.08 |
| 4096 | balanced | 21.5 | 16.7 | 34.5 | 24.2 | 19.13 |
| 32768 | shipped | 38.1 | 21.9 | 31.5 | **30.5** | 21.19 |
| 32768 | balanced | 24.2 | 16.8 | 32.3 | 24.4 | 21.45 |

**Verdict: no speedup — the shipped `build/route_cal.json` stays.** The balanced
pin set shares only **37.5 %** (540/1440) of the shipped experts and is *more*
concentrated on its own trace (self-coverage 52.9 % vs 44.1 %), because 500 greedy
tokens from a single seed are self-similar (the math continuation had 128 unique
tokens in 500, max single-token repeat 48). Cross-coverage is ~27–29 % both ways.
Three seeds are too few to cover held-out routing; the negative result is about
the corpus, not the decode-only method.

Notes: shipped hit % reproduces the committed baseline exactly (38.9/22.1/31.3 at
4k), which validates the harness. Runs started from `loadavg 0.90` / 22.5 GiB but
the engine's own 6 threads pushed 1m to 2.2–4.3 during the matrix, so `cpu_moe` is
noisier than the hit rates (routing is deterministic; hit % is exact). Greedy
token streams diverge between the two pin sets at token 7/64 — the pinned experts
run on the GPU Q3_K path instead of CPU AVX2, so the arithmetic path (not the
routing) differs.

### 27-seed decode-only `route_cal` A/B (2026-12) — still no win, shipped table stays

Follow-up to the 3-seed negative result: `build/eval/route_cal_27seed.json`, built
from **9 distinct seeds per domain × 3 domains × 100 greedy decode tokens =
2,700 decode tokens**, every seed ≥ 49 token ids (so `GEN` takes the batched
prefill path and prompt tokens are never recorded). Merged: **9,494 nonzero**
`(layer, expert)` entries (shipped 9,561; target 9,000–10,000).

Diversity guard: domain-level unique tokens **prose 42.7 % / code 41.4 % /
math 33.7 %**; per-seed unique is 60–78 of 100 in every domain (min 60), and the
math continuations decode to coherent, topic-distinct explanations — the lower
domain figure is shared function words across 900 formula-light tokens, not
looping.

`build/eval/route_cal_blend.json` = 50/50 per-layer normalised sum of the shipped
and 27-seed tables (each row scaled to 1e6 total before summing).

Held-out decode hit % (16 tokens/prompt, `--profile-stages`, `QWEN4_PIN_FILE`):

| ctx | cal | prose | code | math | mean | cpu_moe mean |
|---|---|---|---|---|---|---|
| 4096 | shipped | 38.9 | 22.1 | 31.3 | **30.8** | 23.32 |
| 4096 | 27seed | 25.9 | 13.4 | 41.2 | 26.8 | 23.90 |
| 4096 | blend | 34.7 | 17.2 | 33.9 | 28.6 | 21.00 |
| 32768 | shipped | 38.1 | 21.9 | 31.5 | **30.5** | 17.02 |
| 32768 | 27seed | 25.0 | 13.1 | 41.2 | 26.4 | 17.49 |
| 32768 | blend | 34.6 | 17.5 | 31.9 | 28.0 | 19.85 |

**Verdict: keep the shipped `build/route_cal.json`.** Neither candidate beats it
on *code* hit % (22.1 vs 13.4 / 17.2) or on the 3-domain mean (30.8 vs 26.8 /
28.6), so the commit rule did not fire and the calibration file was not replaced.
The 27-seed table's only win is **math (+9.9 pp)**, bought with prose (−13.0 pp)
and code (−8.7 pp): its corpus is a balanced *mixture*, while held-out routing is
domain-correlated — a 3-domain mean maximiser is not the right objective for a
single pin set that must serve any prompt.

Unprofiled decode (round 2, same load band): shipped 25.13, 27seed 24.97, blend
25.44 tok/s — indistinguishable, as expected: the pin sets shift `cpu_moe` by a
couple of ms but the GPU/CPU overlap absorbs it. Static route calibration is
closed; `build/route_cal.json` remains the shipped table.

## C2 — dynamic async expert cache (`QWEN4_PIN_DYNAMIC=1` by default; `=0` opts out)

Static calibration caps held-out coverage at ~30 %: the shipped `route_cal.json`
is a single fixed set, and held-out routing is domain-correlated, so no
re-calibration wins on all three domains (above). C2 makes the resident set a
*function of what the session actually routes*: a deterministic sliding-window
LRU cache that swaps hot experts into the same VRAM pin slab over the PCIe link,
concurrently with decode, and **0 extra VRAM** (reuses the 1440-slot slab).

**Default-on since this follow-up:** `QWEN4_PIN_DYNAMIC` now defaults to `1` and
`QWEN4_DYN_K` to `2` (the quiet-host optimum). `QWEN4_PIN_DYNAMIC=0` restores the
static `route_cal.json` behaviour byte-for-byte. Pinned staging is sized by the
effective cap (`2 × K` experts), so the default costs 5.2 MiB pinned host RAM
rather than 20.6 MiB.

### Stage 0 — offline simulator (go/no-go gate)

`build/eval/sim_c2_lru.py` on 3 × 128 held-out decode tokens (`build/eval/traces_c2.json`,
captured with `QWEN4_ROUTE_TRACE=1`), initialized from the shipped `route_cal.json`
(1,440 slots):

| policy | prose | code | math | mean | swaps/tok |
|---|---|---|---|---|---|
| static `route_cal` | 35.8 | 20.2 | 28.3 | 28.1 | 0 |
| LRU W=32 K=4 warm160 | 61.6 | 52.2 | 62.9 | 58.9 | 4.0 |
| **LRU W=32 K=8 warm160** | **66.2** | **61.2** | **66.7** | **64.7** | 7.6 |

Passed the gate (code ≥ 45 %, mean ≥ 45 %) → Stage 1.

### Implementation (deterministic, stream-ordered)

* Promotion: an expert with ≥2 hits in the last 32 tokens becomes a per-layer
  proposal; the global top-`K` (by last-seen tick, ties → window hits → layer)
  is staged into pinned host memory and H2D'd into the victim slot. The victim
  is the resident with the oldest last-seen / lowest window count.
* Swap traffic runs on a **dedicated `dsw` stream**; the per-layer router packet
  DtoH stays on `dma` so swaps never queue ahead of it. `compute` waits on
  `dyn_ev_swap` before layer 0 of the next token.
* The host copy is a 4-thread AVX2 copy into a **double-buffered** staging ring
  (2 × K × 1.29 MiB pinned host RAM: 5.2 MiB at the default K=2), overlapping the
  248k-row LM head.
* The schedule depends only on token index + routing ids: `dyn_commit()` is a
  stream wait, never a wall-clock poll, so two runs are bit-identical.
* Warm-160: after a cold prefill (≥32 new tokens) the top prefill-routed
  experts are promoted; counters are part of the prefix snapshot.
* `QWEN4_DYN_K=<0..8>` caps swaps/token (default **2**; 0 = machinery on,
  swapping off) and is the A/B knob used below.
  `QWEN4_ROUTE_TRACE=1` (`RTRACE <tok> <layer> <e0..e7>`) stays as a
  zero-cost-when-off diagnostic.

Four correctness bugs were found and fixed while bringing this up:

1. `dyn_upload_batch()` overwrote a victim slot but never cleared the *evicted*
   expert's `pin_slot` entry, so the engine kept running the evicted expert's id
   against the new weights (silent garbage on every warm burst / restore).
2. Batched prefill issued pinned experts (pass 1) ahead of streamed experts
   (pass 2), so the FP accumulation order into `ydelta` depended on the pin set.
   Under `QWEN4_PIN_DYNAMIC=1` prefill now issues every active expert in
   ascending id order (residency-independent, so cold vs restored prefill is
   bit-identical). `=0` keeps the old two-pass path byte-for-byte.
3. Restore/RESET discarded a pending swap H2D instead of committing it, letting
   `slot_map` drift from VRAM; both now `dyn_commit()` first.
4. `dyn_apply_warm()` could pick the same victim slot twice inside one
   not-yet-flushed batch; victims are now tracked for the pass.

`PREFIX selftest` passes **bit-exactly** (`cos = 1.000000000`, `max_delta = 0`)
with `QWEN4_PIN_DYNAMIC=0` *and* `=1`, including the mid-prefill system
snapshot, the turn-snapshot restore and the slot-0 divergent branch.

### Stage 1/2 — held-out hit rate and clean A/B

Hit rate (`--profile-stages`, 128 decode tokens):

| ctx | env | prose | code | math | mean |
|---|---|---|---|---|---|
| 4096 | static | 39.4 | 21.3 | 27.7 | 29.5 |
| 4096 | **dynamic K=8** | **64.5** | **59.1** | **65.0** | **62.9** |
| 32768 | static | 35.9 | 20.7 | 29.0 | 28.5 |
| 32768 | **dynamic K=8** | **66.4** | **57.5** | **64.1** | **62.7** |

Clean A/B (interleaved, no `nvidia-smi` sampler — a polling thread adds CPU
contention that unfairly penalises the CPU-heavy static path), steady-state
decode `tok/s`, `ctx=4096`, 128 tokens:

| prompt | static | dyn K=8 | dyn K=2 |
|---|---|---|---|
| prose | 25.03 | 25.88 | **26.14** |
| code | 23.19 | 25.82 | **25.88** |
| math | 24.33 | 25.66 | **26.07** |
| **mean** | **24.18** | **25.79** | **26.03** |

`cpu_moe` drops 15.7–19.9 ms → 7.4–7.8 ms; `sync_ms` (the per-layer packet
DtoH, which now waits behind the GPU-side pinned-expert work) rises 13.5–14.0 →
16.0–18.9 ms. `ctx=32768` shows the same shape (static 20.3–25.0, K=8 25.7–25.8,
K=2 23.9–26.1 tok/s).

Memory (`nvidia-smi` @100 ms + `/proc/<pid>/status`): peak VRAM **3,292 MiB**
(4k) / **3,644 MiB** (32k) — identical to static, `+0 MiB`; `RssAnon` 13,495 MiB,
`RssFile` 104 MiB, `VmSwap` **0 kB**.

### Reading the result

The cache does what the simulator said it would — mean held-out coverage
doubles, 29.5 % → 62.9 %, and most tokens now have 0–3 CPU misses instead of
4–8 — but the **quiet-host** decode gain is only ~+7 % mean (+11–21 % on code),
because pinned work shifts from the (overlapped) 6-thread CPU path onto the GPU,
which is already the critical path at ~0.7 ms/layer. `K=2` is the quiet-host
optimum (fewer swaps, better CPU/GPU balance); `K=8` maximises hit rate and is
the better choice when the host is contended — the same table measured *with* a
100 ms `nvidia-smi` sampler (i.e. with external CPU load) gave static
21.8/20.0/20.9 → dynamic 23.3/25.3/25.3 tok/s (+7–27 %), which is the real
regime for a desktop running a browser.

C2 is **default-on** now (`QWEN4_PIN_DYNAMIC=1 QWEN4_DYN_K=2`); on a quiet host
that is the optimum, and `QWEN4_DYN_K=8` maximises hit rate under load.
`QWEN4_PIN_DYNAMIC=0` restores the static pin set.

### Gates

Run with no env overrides (i.e. the new default): `tools/tests/test_gguf.py`
22/22 · `make gate0` 170/170 · `make driver` G1.1 (libcuda-only) ·
`./build/gpu_parity all` PASS · `make determinism` bit-identical ·
`make test-prefix` (`QWEN4_PREFIX_SELFTEST=1`) bit-exact (`cos = 1.0`,
`max_delta = 0`). With `QWEN4_PIN_DYNAMIC=0` the token stream reproduces the
pre-C2 output exactly; with `=1` it is bit-identical across independent runs.
