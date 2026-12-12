# Held-out pinned-expert hit rate (`.q4e` vs GGUF `IQ3_XXS`)

Branch `feature/gguf-iq3-xxs`. Engine instrumentation: `pin_hits` / `pin_total` /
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
`/home/john/qwen4/qwen4_core.q4e` (Dec 9 16:23; different md5). The synthetic zeros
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
QWEN4_KV_CTX=4096 QWEN4_PIN_EXPERTS=0 ./bin/qwen4_gp107 --profile-stages /home/john/qwen4/qwen4_core.q4e <ids> 16 0
./bin/qwen4_gp107 --gguf-profile /home/john/qwen4/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf <ids> 16 /home/john/qwen4/qwen4_engram.bin 4096 [--gguf-pin-mb 0]
```

Note: `make determinism` now defaults to the canonical
`$(HOME)/qwen4/qwen4_core.q4e` (it checks bit-identity only; override with
`CORE_BIN=...` for synthetic/checkpoint workflows).

## Known pitfall: do not regenerate `route_cal.json` from prefill `ROUTE_DUMP`

`.q4e` **batched prefill** records a single router packet per layer for the whole
prompt (`src/model.v` prefill `route_record` loop), so a `--serve ROUTE_DUMP` over a
long prompt writes one packet repeated for every token. Any histogram built from it
shows only ~8 experts/layer and pins to near-100% self-coverage. Use the committed
`build/route_cal.json` (a real 1835-token calibration); token-by-token decode traces
are the only valid source for a new calibration.
