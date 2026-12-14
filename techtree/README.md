# Tech Tree Dashboard

A dependency-free dashboard for the Qwen4-35B-A3B optimization research tree on the
GTX 1050 Ti 4 GB + i7-8750H host. It shows:

- **HUD metrics** for the selected path: decode, 2k prefill TTFT, VRAM, host RSS,
  PPL, and total effort.
- **Lane-based SVG tech tree** with prerequisite and conflict edges, hover
  upstream/downstream highlighting, and taken/ready/locked/trap states. It uses a
  five-column grid (left spine + Quick Wins / Core Upgrades / Capstones / Endgame)
  in a zoomable, scrollable canvas (`−`, `+`, `Fit`, `1:1`, Ctrl/Cmd-wheel zoom,
  and click-drag pan).
- **Path taken** strip and a node inspector with prerequisites, deltas, and source.
- **Dead ends**, including the measured MTP verify table and the VRAM-ceiling trap.
- **Workload mode** for the A6 MTP probe: coding/JSON vs prose. It is a scenario
  readout only and never changes the path metrics.
- **Branch E · model swap** for Swift Qwen4-35B-A3B: accuracy/token benchmarks,
  quant caveats, and the local adoption gates. It is a parallel artifact, not an
  additive node.

## Run

Open `index.html` directly:

```sh
xdg-open techtree/index.html
```

Or serve it, which is useful if the browser is strict about local files:

```sh
python3 -m http.server 8080
# http://127.0.0.1:8080/techtree/
```

No build step, no npm install, no third-party scripts or fonts. `data.js` is a classic
script so the dashboard works from `file://`.

## Files

| File | Purpose |
| --- | --- |
| `index.html` | Page shell and section structure |
| `data.js` | Tech-tree nodes, presets, traps, provenance |
| `app.js` | State, path math, lane SVG, HUD/inspector renderers |
| `style.css` | HUD/SVG dashboard styling, responsive layout |
| `validate.mjs` | Dataset and preset-math validation |

## Status semantics

| Status | Meaning |
| --- | --- |
| `UNLOCKED` | A root phase baseline (`T1` Decode / `T2` Prefill) |
| `READY` | All prerequisites are taken; click to add it to the path |
| `LOCKED` | At least one prerequisite is missing |
| `TAKEN` | On the current path |
| `CONFLICT` | Mutually exclusive with a taken node |
| `IN PROGRESS` | Amber, dashed, unselectable; wired for WIP, currently unused (6a is a NO-GO) |
| `DEAD END` | Documented trap; inspect it and optionally log a probe |
| `FORK` | Architectural branch with a tradeoff, not a dead end |
| `PROBED` | A dead end was explored; it never changes the metrics |

Clicking a READY or TAKEN node toggles it; clicking a LOCKED or DEAD END node selects
it without changing the path. The inspector action button performs the same operation.
Removing a prerequisite cascades to its dependents. The URL hash stores the selected
path, probes, selection, and MTP scenario, so **Copy Link** shares the state.

## Engine selector

The **Engine** switch above the presets filters the graph, presets, dead ends, path
chips, and inspector to one engine. Shared nodes appear in both.

| engine | owned nodes | baseline preset | measured baseline |
| --- | --- | --- | --- |
| GGUF IQ3_XXS | A1, A3, A4, A5, A6, B3, B4, B5, C1, C3, C4 | GGUF Baseline | 85.2 ms / 11.73 tok/s · PPL 2.276 · 10.26 GB |
| `.q4e` (Q3_K) | A7, A8, A9, B1, B2, B6, B7, C2, D1, D2 | Current .q4e Baseline | 49.9 ms / 20.05 tok/s · PPL 2.519 · 13.94 GB |
| shared | T1, T2, A2 | — | — |

`T0` is dropped. **`T2` Prefill** sits in the top prefill band and **`T1` Decode** in
the lower decode band of a dedicated left baseline column. The lanes are separated
vertically by phase too: the top band holds Branch A (`A1`–`A9`) plus the Branch B
prefill kernels (`B6`, `B7`); the lower band holds Branch B decode (`B1`–`B5`),
Branch C (`C1`–`C4`), and Branch D (`D1`, `D2`). `T1` anchors the additive decode model
(75.8 ms base), `T2` anchors prefill/TTFT, cross-cutting nodes (`A2`, `A6`, `A8`,
`D1`) require both, and all presets include `T1,T2` with unchanged path math.

`B1` is **partial and landed**: greedy GPU argmax already ships in both engines,
`528f202` fused the decode HC/shared glue (launches ~2,140→~1,860, +1.5%) and
`77dab05` batched routed gate/up/swiglu/combine (679→~340 launches, gate+up
33.5→42.3 GB/s, quiet A/B 26.02→27.19 tok/s, +4.5%), all bit-identical; remaining
work is temp>0 GPU sampling/top-k, QSA KV round-trip and PLE gather. `B2` is a **measured NO-GO**: the B2a CUDA-graph
prototype (`1b9aad4`, opt-in `QWEN4_CUDA_GRAPHS=1`) was perf-neutral on sm_61 (27.24 off
vs 26.96 on tok/s) and reverted; the libcuda surface stays closed at 24 (`docs/Q4E_B2A.md`).
Neither is on the canonical path.

The HUD's **Decode Speed** is the additive model for the selected engine; the
`measured …` badge under it is the real scorecard baseline (`.q4e` 20.05 tok/s on the
pre-C2 default; quiet default after C2+B1 is ~27.2 tok/s). In the `.q4e` view the
model number is still anchored to 75.8 ms, so it reads lower than the measured
20.05 tok/s until `D1` is re-anchored on a quiet host.

## Canonical decode model

The dashboard uses the clean, non-double-counted additive model, filtered to the
selected engine. `T1` is the decode anchor; `T2` carries the separate prefill/TTFT
side:

```text
decode_ms  = 75.8 + sum(decodeDelta of taken nodes owned by the selected engine)
prefill_ms = prefillBaseMs(engine) + sum(prefillDeltaMs of taken nodes)
2K TTFT    = 2,048 × prefill_ms / 1,000 seconds
```

Engine prefill bases: GGUF `78.37 ms/tok` (12.8 tok/s; matches the `A1` 12.76→13.80
measurement) and `.q4e` `27.66 ms/tok` (36.2 tok/s at 2K, from the `A7` `pf_b=256`
baseline). Per-node prefill deltas are `A1 -5.91`, `A3 -22.6`, `A7 -1.21`,
`B6 -1.65`, `B7 -1.50`, and `A9 -16.31 ms/tok`; decode-only nodes are `0` and say
so explicitly. `A2` is a cache-hit warm-TTFT overlay (GGUF 0.133 s / `.q4e` 2.44 s)
rather than a steady-state per-token delta. `A8` has no `@2K` delta and only unlocks
64K–128K context; `A5` is withdrawn after the 6a NO-GO.

`C1` is a measured dead end (7c neutral), so the old `-3.0 ms` and the C1/D1
interaction no longer apply. `D1` is mutually exclusive with `B3`, `B4`, and `C3`.
`B5` (Phase 7a/7b) is a **measured** `-3.45 ms` on GGUF; `C2` (`.q4e`, default-on
since `766de48`) is a measured `-2.80 ms`. The 75.8 ms base is shared for now:
`.q4e` deltas are not yet re-anchored to its 49.9 ms measured baseline.

Preset checks (validated by `validate.mjs`):

| Path | Engine | Decode | Prefill @2K | Effort |
| --- | --- | ---: | ---: | ---: |
| GGUF Baseline | GGUF | 72.35 ms / 13.8 tok/s | 72.46 ms / 13.8 tok/s · 148 s | 4.7 d |
| Quick-Win Polish (.q4e) | `.q4e` | 70.8 ms / 14.1 tok/s | 27.66 ms / 36.2 tok/s · 57 s | 7.0 d |
| Max Zero-Copy GGUF | GGUF | 63.85 ms / 15.7 tok/s | 49.86 ms / 20.1 tok/s · 102 s | 18.7 d |
| Current .q4e Baseline | `.q4e` | 73.0 ms / 13.7 tok/s | 27.66 ms / 36.2 tok/s · 57 s | 5.5 d |
| Prefill Endgame (.q4e) | `.q4e` | 75.8 ms / 13.2 tok/s | 6.99 ms / 143 tok/s · 14 s | 25.0 d |
| Linear RCO Endgame | `.q4e` | 34.5 ms / 29.0 tok/s | 27.66 ms / 36.2 tok/s · 57 s | 17.5 d |

`A1` is measured: 12.76→13.80 tok/s on a 256-token prompt. `A2` is measured too:
warm TTFT **0.133 s vs 45.49 s cold** on a 512-token shared prefix, hit=99%, VRAM
unchanged. `B5` is measured too: **−3.45 ms/tok** (7a −1.99, 7b −1.47), quiet decode
~13.8–14.2 tok/s. `C4`/7c is measured and **neutral** on real decode (−4.4 % only when
cache-resident); `C1` is retired as a dead end. `A4`/`A5` chunked prefill are withdrawn:
Phase 6a is a NO-GO (pin-ON
~22% slower; pin-OFF within noise), so there is no uncached-prefill win yet. `A7` is
Done · measured (`00d75e1`): `pf_b=2048` with the prefill overlay tail-aliased into
`d_pin_pool` `[1307..1440)` (133 slots = 170.7 MiB, keeping 1,307 pinned experts live and
`pin = 1440` intact at 32K ctx), `decodeDelta: 0`. Measured vs `pf_b=256` baseline
(bit-exact): **1.05x @2K (36.15→37.8 t/s, diag 26.98 ms/tok)**, **1.35x @8K (22.2→29.9)**,
**1.32x @16K (21.5→28.3, diag 35.32 ms/tok)**. Diagnostic findings: the 4–6.5x MoE-only
projection is falsified (~2x ceiling on current kernels); the N=8 DMA ring at `pf_b=256`
was neutral (36.15→36.25 t/s), and Pass-1 pinned (3.85 ms/exp) vs Pass-2 unpinned
(4.21 ms/exp) proved the 9.46 ms/tok ring wait is GPU GEMM compute backpressure, not
PCIe. Breakdown @16K (35.32 ms/tok): `moe_q3k` 11.35 ms (~177 GFLOP/s), `qsa_index`
6.44 ms (+6.26 ms from 2K), `dense_q4_0` ~5.8 ms (~505 GFLOP/s), `hc` 4.87 ms
(1.31M launches/chunk), `qsa_attend` 2.76 ms, `gdn_core` 1.69 ms, `router` 0.69 ms,
`ple` 0.67 ms. On top of A7 (`.q4e`, Branch B, `decodeDelta: 0`, `pin = 1440`
preserved): **B7** register-tiled sm_61 `__dp4a` MMQ **landed** in `4cbec65` and was
re-verified (`PF_M_TILE` 4→8 with `q4_unpack_soa`, `PF_M_TILE_Q3K` 8→16 with SMEM
`srow`, `__launch_bounds__(256,3)`, bit-exact, zero extra VRAM; `qwen4_gemm_q3k`
54 regs / 0 spills / 7,680 B smem, `qwen4_gemm_q4_0_soa` 53 regs / 0 spills →
4 CTAs/SM each; gate0 179, `gpu_parity` cos=1.0, determinism bit-identical; isolated
`q3kbench` M=16 531.6 µs/chunk ≈ 186 GFLOP/s). **B6** Batched QSA & Non-MoE Prefill
is **Partially Landed (B6a + B6b done; B6c remaining)**, `decodeDelta: 0`, `pin = 1440`
preserved:
- **B6a landed (`407d8e5`)**: `qwen4_qsa_index_score_batch` (warp-per-token + 32-group
  SMEM K tile, 32 regs / 16 KiB SMEM / 0 spills), `qwen4_qsa_topk512_batch`
  (`__ballot_sync` ascending compaction, 38 regs / 1.1 KiB / 0 spills), and
  `qwen4_qsa_attend_q8_dev` / `_q4_dev` (device-resident `n_active`, removing
  ~143k DtoH syncs @ 16K). Aliased in dead `pv.moe_pkt_dev` (5.25 MiB); 0 extra VRAM,
  pin == 1440. Bit-exact (`18,15` / `15,15`; 179/179 gate0). Measured (`407d8e5`):
  **2K 42.9 t/s** (attn 5.81 → 5.12 ms/tok, sum 23.28 ms/tok); **16K 37.8 t/s**
  (attn 13.36 → 6.53 ms/tok, −6.83 ms/tok, sum 26.45 ms/tok).
- **B6b landed (uncommitted working tree; no B6b commit in git log yet)**:
  `qwen4_head_norm_rope_batch`, `qwen4_qsa_kv_append_q8_batch`,
  `qwen4_qsa_attend_q8_batch` (8-split bit-exact, cooperative 8-token dequantized
  float tile in 16 KiB SMEM, 45 regs / 0 spills / 4 CTAs/SM),
  `qwen4_qsa_reduce_gate_batch` (28 regs), plus single-shot 32 KiB RoPE upload ring
  (`h_rope_batch`). Aliased in dead `pv.ydelta_dev` (~8.49 of 16 MiB); 0 extra VRAM,
  pin == 1440. Bit-identical (0.0 max logit diff on 2K Q8; `18,15` / `15,15`;
  179/179 gate0). Measured: **2K 42.4 t/s** (attn 5.21 ms/tok, load ~3); **16K attn
  5.40 ms/tok raw** under heavy host load (~9.6) = **~4.2 ms/tok load-normalized**
  (total B6a + B6b 16K attn drop: **13.36 → ~4.2 ms/tok, ~−9.2 ms/tok**).
  Latent CPU `quant_kv_q8` in-place K block-0 aliasing bug surfaced during B6b;
  mirrored in B6b for parity and **queued as a standalone bugfix** (no standalone
  `fix(qsa)` `quant_kv_q8` commit in git log).
- **B6c remaining (candidate)**: Batched HC (1.31M → 7.7k launches/chunk), 4-way
  V-row tiled `qwen4_gdn_step_batch_v2` (127 → ~56 regs, 64× state traffic cut),
  chunk-batched router, and batched PLE (~5.9 ms/tok remaining target, 0 extra VRAM).

Full-stack
A7 + B7 + B6 projects 35.32→~8.2 ms/tok (~122 t/s @16K, 135 s cold TTFT vs 579 s
today; ~143 t/s @2K), and **A9 Prefill Endgame** is the matching prefill-only capstone
on top of A7+B6+B7 (adds the B6c endgame, post-B7 pf_b/pf_mc/DMA re-tune, and
MoE/attention overlap; `decodeDelta: 0`, 0 new VRAM, pin = 1440). `A8` (Sparse QSA KV Ring) is
a **candidate** for lossless 64K-128K context via a 16K-32K VRAM KV ring + pinned-RAM
sparse gather of QSA's fixed 2,048-token indexer pick; the `prefix_cache`/`kv_disk` tier
has landed, so the coordination hold is cleared, but A8 itself is still unimplemented. The HUD's host-RSS
denominator is the 30 GB DDR4 installed in the host, not a measured cap.

## MTP workload mode

`A6` is not a path node. Logging it as a probe enables the Coding/JSON and
Prose/Analysis scenario buttons. They update the A6 card and the HUD probe badge, but
the decode/prefill/VRAM/RSS/PPL figures stay on the canonical path model. The measured
B=2..4 table is always visible in the dead-end card.

## Measurement progress

The 2026-12-12 round added decode-only pin counters to both engines (`06d9fee`),
centralized the artifact directory in `QWEN4_HOME` (`40392ce`), shipped A1
(`2f54603`), A2 (`7ba35b8`), A2.1 prefix+EINTR (`8a6ed9c`), the Phase 6a-1
grouped MoE kernel (`20760eb`), and Phase 6a chunked prefill (`ad79bed`, NO-GO)
on `main`. The dashboard's **Measurement Progress** panel tracks:

- **Done:** hit-rate instrumentation + held-out report; stale-artifact root cause +
  degenerate-stream guard; canonical `CORE_BIN` + determinism; `QWEN4_HOME` config
  layer and config verification; balanced router-frequency trace (`b3dd507`); **A1**
  (`2f54603`); **A2 prefix cache** (`7ba35b8`); **A2.1 snapshots + EINTR**
  (`8a6ed9c`); **Phase 6a-1 grouped kernel** (`20760eb`); **Phase 6a chunked prefill**
  (`ad79bed`, measured NO-GO); stale `READY` assertion fix (`ad79bed`); **Phase 7a/7b
  GPU decode** (`9cf2027`, `2a1c22a`, −3.45 ms/tok); **Phase 7c CPU IQ* decode**
  (`f6dc4b2`, bit-identical, real decode neutral); final scorecard (`cd42a83`);
  static route calibration closed (`4ef7961`, `9ade1bd`); **C2 dynamic cache**
  (`fff7706`, default-on since `766de48`, +7 %); **B1a/B1b `.q4e` GPU glue +
  batched routed MoE** (`528f202`, `77dab05`, bit-identical, +4.5 % quiet
  decode); **D1 imatrix tooling** (`0f4c7dd` plan, `d4520be` quantisers,
  `3a567e9` packer `--core-only`/`--imatrix`, gate0 178); **A7 prefill tail-alias**
  (`5b19ac8`/`00d75e1`); **B7 register-tiled sm_61 `__dp4a` MMQ** (`4cbec65`,
  re-verified: 54/53 regs 0 spills 4 CTAs/SM, gate0 179, 2K 41.4–42.9 / 16K
  35.3–37.8 t/s); **B6a batched QSA indexer + topk512** (`407d8e5`, bit-exact, 0 new
  VRAM, 2K 41.4–42.9 / 16K 35.3–37.8 t/s); **B6b batched QSA sparse attention +
  head_norm/KV append** (uncommitted working tree, bit-exact, 0 new VRAM, pin 1440,
  2K 42.4 @load~3 / 16K 30.2 @load~9.6, attention ~4.2 ms/tok normalized);
  **T1 Decode / T2 Prefill root baselines**
  in a dedicated left column (`T0` dropped; presets include T1/T2).
- **In progress:** D1 after its tooling landings — imatrix collector + corpus,
  60 GB FP8 streaming pack, PPL/bench validation.
- **Candidate:** B6c (batched HC + gdn_step_batch_v2 + router/PLE); partial-`IQ3_S`
  pinning for the 14 non-full layers; A3 GPU dp4a GEMM; A8 sparse QSA KV ring;
  **A9 Prefill Endgame** (prefill-only capstone on A7+B6+B7); remaining B1 items
  (temp>0 GPU sampling/top-k, QSA KV round-trip, PLE gather).
- **Next:** B7 (gemm_q3k + gemm_q4_0_soa v2 register-tiled `__dp4a` MMQ) → B6c
  (batched HC + gdn_step_batch_v2 + router/PLE).
- **Ring diagnostic:** temporary 2K counters (reverted) measured `ev_sync` 8.16 of
  10.48 ms/tok MoE, CPU copy 0.29, GEMM launch 0.03, stream sync 0.35 (unpinned
  5,260 / pinned 611 expert-layer events). The 2-slot ring wait is GPU compute
  backpressure, not PCIe/copy; widening the ring is not warranted until MoE compute
  drops much further.
- **Blocked:** the R2/R3 linear RCO build (no BF16 shards, 22 GB free, missing
  kernels); 6b until A3 or a pinned-expert path changes the balance.

### A1 shipped (`main 2f54603`)

- `forward_token(tok, temp, need_logits=false)` advances KV/GDN/PLE but skips
  `gguf_hc_final` + `gguf_head`.
- Wired into `--gguf-gen`, `--gguf-profile`, `--gguf-serve`, and the UDS GGUF arm;
  logits/NLL/router-trace keep logits on.
- Real 256-token prompt: **24/24 tokens bit-identical**, prefill **12.76→13.80 tok/s**,
  `head=7.36 ms/token`. `test_gguf.py` 19/19, `gate0` 160/160.

### A2/A2.1 shipped

**A2** (`7ba35b8`) reuses `PrefixCache`/`PrefixSnapshot` with dynamic region sizes.
Real IQ3_XXS UDS smoke on a 512-token shared prefix: restore hit=99%, **warm TTFT
0.133 s vs 45.49 s cold**, emitted text identical, VRAM unchanged at 3,650 MiB.
20/20 `test_gguf.py`, gate0 161/161 at that commit.

**A2.1/A3** (`8a6ed9c`) adds token-keyed snapshots with positional QSA KV + indexer K,
longest-prefix eviction, lcp/diverge logging, structured prefix frames, and EINTR
retries in `io_uring_enter`/`pread`. Internal errors now keep snapshots and clear only
the live prefix. Residual tasks: name the interrupting signal, flush prefix/fatal
lines, choose trace gating, retest `.q4e` vs GGUF. Because KV/indexer-K are now in the
snapshot, per-slot size grows ~11.6 MiB per 1k cached tokens beyond the 63.10 MiB
state-only base.

### Phase 6a-1 / 6a

`20760eb` adds `avx2_moe_chunk_gguf`: bucket `(token,rank)` pairs by expert so each
IQ* gate/up/down block is decoded once. It is bit-identical to looping the per-token
kernel across all six IQ types plus a mixed triple, and 1T == 6T. CPU suite 27/27.

`ad79bed` wires the layer-major driver (`forward_prefill_chunk`,
`--gguf-prefill-chunk B`, default `1`) and measures it on real IQ3_XXS
(512-token prompt, ctx 4096):

| config | chunk 1 | chunk 128 | chunk 256 |
| --- | ---: | ---: | ---: |
| pin ON | 10.09 | 8.00 | 7.91 |
| pin OFF (A, load ~5.2) | 8.81 | — | 7.94 |
| pin OFF (B, load ~7.6) | 5.62 | — | 6.96 |
| pin OFF (earlier) | 9.58 | — | 8.94 |

Greedy tokens are bit-identical and VRAM is 3,650/3,654/3,658 MiB, so the regression
is throughput. With pinning ON the chunk path is reproducibly ~22% slower; with
pinning OFF the sign flips with host load, so the honest pin-OFF statement is
“within noise, no reproducible gain”. The isolated grouped kernel is only 5.4%
faster at B=256: amortization saturates at M≈8, the chunk path bypasses `pin_slab`
and forfeits concurrent GPU-pinned hits, and GDN/router/shared/PLE stay per token.
**NO-GO: keep the kernel, do not ship the driver; 6b is not greenlit.** The GPU
dp4a batch GEMM (tech-tree A3) is still pending.

Held-out hit rates (decode-only):

| engine | ctx | prose | code | math | trace |
| --- | ---: | ---: | ---: | ---: | ---: |
| `.q4e` (all 40 layers) | 4096 | 38.9% | 22.1% | 31.3% | 41.6% |
| `.q4e` | 32768 | 38.1% | 21.9% | 31.5% | 41.0% |

GGUF hit / coverage, old vs balanced `b3dd507` trace:

| ctx | order | prose | code | math | mean cov |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4096 | old | 13.7 / 5.8% | 58.0 / 24.6% | 28.9 / 12.3% | 14.2% |
| 4096 | **balanced** | **36.4 / 15.5%** | 56.2 / 23.9% | **69.7 / 29.6%** | **23.0%** |
| 32768 | old | 10.3 / 4.4% | 48.6 / 20.6% | 20.9 / 8.9% | 11.3% |
| 32768 | **balanced** | **29.8 / 12.7%** | 47.8 / 20.3% | **58.0 / 24.6%** | **19.2%** |

The balanced trace narrows the **structural coverage** gap without crashing code:
GGUF mean coverage is 14.2→23.0% at 4k and 11.3→19.2% at 32k, while code stays
~56% at 4k. `.q4e` still pins all 40 layers (~31% of routed calls), and GGUF's
`IQ3_S` misses cost more per byte. A hit still saves real time (`.q4e` ≈ 2.23 ms
per 10% hit). Keep both engines.

`C2` is now a measured `.q4e` win (default-on since `766de48`), not a projection; it
is in the `Current .q4e Baseline` and `Linear RCO Endgame` presets, since the GGUF
path still uses static pinning. The T1/T2 baselines carry the `06d9fee` verification
note.

### Phase 7c shipped; CPU side closed

7c (`f6dc4b2`) adds a 2× `c`-loop unroll in the five hot IQ dots plus fused
`gate`+`up` (bit-identical, 0 added spills). The microbenchmark improves, but real
decode does not:

| | old (`735565d`) | 7c |
| --- | ---: | ---: |
| `--bench-iq` 120-tensor mix | 36.2 ms / 10.47 GB/s | **34.6 ms / 10.95 GB/s** (−4.4 %) |
| real IQ3_XXS `moe_cpu` | 38.48 / 40.07 ms | 38.68 / 40.34 ms (neutral) |
| real greedy tokens | `2539373480582268146` | identical |

The win is real only where the working set is cache-resident (8 experts ≈ 11 MB);
real decode streams ~12 GB and is **DRAM/TLB-bound**. `IQ1_M` was unchanged as the
control. The `_mm_prefetch` probe was neutral (82.6 vs 82.3 ms) and was dropped.
`C1` is therefore retired as a dead end, and `C4` is marked done/neutral.

**GGUF hardware ceiling is closed:** GPU (`7a`+`7b`, −3.45 ms; ~0.1 ms left on
`ssm_beta_alpha`), CPU (`7c`, DRAM/TLB-bound at ~38.5–40 ms), and GGUF prefill
(`6a` NO-GO; `A2`/`A3` warm cache). The `.q4e` prefill path has since moved on:
A7 + B7 + B6a measure 2K 42.9 / 16K 37.8 tok/s, with B6b landed in the working tree
(bit-exact 2K 42.4 @load~3 / 16K 30.2 @load~9.6; normalized attention ~4.2 ms/tok vs
6.53) and B6c remaining.

**Final scorecard** (`cd42a83`, 512-token held-out, ctx 4096, medians):

| metric | GGUF IQ3_XXS | `.q4e` |
| --- | ---: | ---: |
| decode | 11.73 tok/s (85.2 ms) | **20.05 tok/s** (49.9 ms) |
| cold 512-tok TTFT | 41.77 s | **13.82 s** |
| warm restore TTFT | 6.13 s | **2.44 s** |
| PPL | **2.276** | 2.519 |
| peak VRAM | 3,646 MiB | 3,640 MiB |
| peak RSS | **10.26 GB** | 13.94 GB |

Both fit the 4 GB card; GGUF wins quality and RSS, `.q4e` wins speed. (The HUD's
13.8 tok/s is the additive-model projection; the scorecard is the held-out benchmark.)

### C2 dynamic expert cache (`.q4e`, default-on)

C2 (`fff7706`) replaces static pinning with a deterministic sliding-window LRU into
the existing 1440-slot slab. It became **default-on** in `766de48`
(`QWEN4_PIN_DYNAMIC=1`, `QWEN4_DYN_K=2`; `=0` restores static route_cal
byte-for-byte). It is **bit-exact** and adds **0 VRAM** (~5.2 MiB pinned staging at
K=2; ~11 MiB host total):

| | static | C2 K=8 | C2 K=2 |
| --- | ---: | ---: | ---: |
| held-out coverage @4k | 29.5 % | **62.9 %** | — |
| held-out coverage @32k | 28.5 % | **62.7 %** | — |
| `cpu_moe` | 15.7–19.9 ms | 7.4–7.8 ms | 7.4–7.8 ms |
| decode mean | 24.18 tok/s | 25.79 | **26.03** |

`sync_ms` rises 13.5–14.0 → 16.0–18.9 ms as pinned work moves onto the GPU critical
path. K=2 is the quiet-host optimum; K=8 is better under load (+7–27 %). Default is
on since `766de48`; the cache only arms when `dyn_init_cache()` succeeds, and `=0`
reproduces pre-C2 byte-for-byte. Static route calibration is closed: balanced,
27-seed, and blended tables all lose to the shipped `route_cal.json`.

Next: **B7 (gemm_q3k + gemm_q4_0_soa v2 register-tiled `__dp4a` MMQ) → B6c
(batched HC + gdn_step_batch_v2 + router/PLE)**; then **D1** imatrix collector +
60 GB pack, **A3** GPU dp4a GEMM, and **P5** partial-IQ3_S pinning. B1a/B1b landed the `.q4e`
HC/shared fusions and batched routed MoE (bit-identical, quiet decode
26.02→27.19 tok/s); remaining B1 items are temp>0 GPU sampling/top-k, QSA KV
round-trip and PLE gather.

### Configuration layer

`QWEN4_HOME` is now the single artifact-directory variable. `.env` is local and
gitignored; `.env.example` documents it. `tools/qwen4_home.py` resolves
`QWEN4_HOME`, then `.env`, then falls back to `~/qwen4`. The Makefile, `chat.py`,
`bench_router_skew.py`, `export_tokenizer.py`, and docs use it. No tracked absolute
home-path literals remain; 12 local, gitignored `build/eval` + `build/ref`
measurement scripts still carry literals.

Verification:

- `.env` and `.env.example` are unquoted; `make -n determinism` expands cleanly and
  `qwen4_home.py` returns the canonical core.
- `chat.py --gguf` without `--engram` resolves the sibling `qwen4_engram.bin`; the
  engine boots `READY engram=true layers=40 gdn=30 qsa=10 pin=912` and a real
  end-to-end run is clean.

### Latest audit (`main 407d8e5` + uncommitted B6b working tree)

| check | result |
| --- | --- |
| `make gate0` | **179 passed** (B7 re-verify; 178 with D1 tooling `3a567e9`; 170 core) |
| `test_gguf.py` | **22/22** |
| `make driver` | SELFTEST PASS; G1.1 libcuda-only |
| `./build/gpu_parity all` | PARITY PASS (incl. B7 tiles, B6a qsa, B1 hcple/moe3) |
| `make determinism` | **bit-identical** on the canonical core |
| Phase 6a | NO-GO; greedy tokens bit-identical |
| Phase 7a | 39.6→70.2 GB/s; −1.99 ms; 0 spills |
| Phase 7b | 646→325 launches; −1.47 ms; 0 spills |
| Phase 7c | −4.4 % bench-iq; real `moe_cpu` neutral; 0 spills |
| Scorecard | GGUF 11.73 vs `.q4e` 20.05 tok/s (pre-C2 default) |
| C2 | default-on since `766de48`; coverage 29.5→62.9 %; `cpu_moe` 7.4–7.8 ms; bit-exact |
| B1a/B1b | HC/shared fusions + batched routed MoE; launches ~2,140→~340; quiet decode 26.02→27.19 tok/s; bit-identical |
| D1 tooling | plan + weighted Q4_0/Q3_K quantisers + `--core-only`/`--imatrix` packer; v2 core pending |
| Prefill A7+B7+B6a | quiet 2K 42.9 tok/s [23.28 ms/tok], 16K 37.8 [26.45 ms/tok]; busy-host 2K 41.4–42.6 / 16K 35.3 [28.31]; bit-exact (18,15 / 15,15) |
| B6b working tree | 4 kernels; head_norm bit-diff 0; KV append byte-exact; 8-split attend bit-diff 0 (bn {1,17,64}, N {64,2048,4096,16384}); 45 regs / 0 spills / 4 CTAs/SM; 16 KiB smem tile |
| B6b gates | `gpu_parity qsa`/`all` PASS; `make driver` SELFTEST PASS / G1.1; `make determinism` bit-identical; `gate0` **179 passed**; pin n=1440/10240 preserved |
| B6b benchmarks | 2K tokens 18,15 at 42.4 tok/s [23.55 ms/tok; hc 7.49, attn 5.21, moe 10.47, ple 0.38] @load~3; 16K tokens 15,15 at 30.2 tok/s [33.09 ms/tok; hc 11.57, attn 5.40, moe 15.58, ple 0.54] @load~9.6 (~4.2 normalized attn) |
| B6b scratch | aliases dead `pv.ydelta_dev` (16 MiB; ~8.49 MiB used): 0 new VRAM, pin = 1440 preserved |
| B7 resources | q3k 54 regs / 0 spills / 7,680 B smem; q4_0_soa 53 regs / 0 spills → 4 CTAs/SM each |
| DMA ring diagnostic | ev_sync 8.16 of 10.48 ms/tok MoE (2K) = GPU compute backpressure, not PCIe/copy; ring widening deferred |
| Baselines | T1 Decode and T2 Prefill are zero-delta roots in a dedicated column; T0 dropped; presets include T1/T2 |
| route_cal 27-seed/blend | no gain; shipped table stays |

Other audit notes:

- Tech-tree A3 (batched GPU dp4a GEMM) is still pending. The `8a6ed9c` commit label
  “A3” is prefix snapshots/HUD, not this node.
- 6b is not greenlit. Revisit chunking only if a pinned-expert bucket path or A3 GPU
  batch GEMM changes the compute/bandwidth balance.
- A2.1 residuals from `tasks.md`: name the interrupting signal, flush prefix/fatal
  lines, choose trace gating, retest `.q4e` vs GGUF.
- `docs/GGUF_PHASE6.md` records the NO-GO; `tasks.md` now reflects the implemented
  Phase 1. Phase 7c landed (`f6dc4b2`); `C1` is retired as a dead end. C2 landed
  (`fff7706`) and is default-on since `766de48` (`QWEN4_PIN_DYNAMIC=0` opts out).
- B1a (`528f202`) + B1b (`77dab05`) landed; B7 (`4cbec65`) and B6a (`407d8e5`)
  landed on `.q4e` prefill. B6b (head_norm/RoPE batch, Q8_0 KV append, sparse attend
  batch, reduce/gate batch, dead `pv.ydelta_dev` scratch alias) is landed in the
  uncommitted working tree; B6c is the remaining B6 sub-stage. D1 tooling
  (`0f4c7dd`, `d4520be`, `3a567e9`) is in; collector + 60 GB pack remain.
- B6b parity quirk: the latent CPU `quant_kv_q8` in-place K block-0 aliasing bug
  (fp16 scale write overwrites the low 16 bits of the first K float before
  quantisation) surfaced during B6b. GPU `qwen4_qsa_kv_append_q8_batch` mirrors that
  byte so the KV cache matches the decode/CPU path exactly; V is unaffected. No
  standalone `fix(qsa)` `quant_kv_q8` commit is in git log, so it is queued as a
  standalone bugfix (fixing the CPU alias would change existing outputs/tokens).
- B6c remaining candidate: Batched HC (1.31M → 7.7k launches/chunk), 4-way V-row
  tiled `qwen4_gdn_step_batch_v2` (127 → ~56 regs, 64× state traffic cut),
  chunk-batched router, and batched PLE (~5.9 ms/tok remaining target, 0 extra VRAM).
- T1 Decode and T2 Prefill are root baselines in a dedicated left column (`T0`
  dropped); cross-cutting A2/A6/A8/D1 require both. B7 verification resources,
  gate0 179, busy/quiet benchmark ranges, and the DMA-ring diagnostic are recorded on
  the B7 card and P25/P27.

### Earlier post-merge gates (`main d65abdb`)

| gate | result |
| --- | --- |
| `make driver` | SELFTEST PASS; G1.1 libcuda-only |
| `./build/gpu_parity all` | PARITY PASS |
| `make gate0` | **160 passed** |
| `make determinism` | **G5.2 PASS (bit-identical)** on canonical core via `.env` |

The conftest `src/` subdirectory fix was already in `115603a`, an ancestor of
`40392ce`. The earlier merge was `main d65abdb`; A1 landed as `2f54603`, A2 as
`7ba35b8`, A2.1/A3 as `8a6ed9c` (current `main`). `feature/gguf-iq3-xxs` tip is
`f2ee9dd` (techtree) above `40392ce`. To merge without techtree, stop at `40392ce`.

## Dead ends

`A4` (expert-grouped chunked MoE prefill, Phase 6a) is a measured NO-GO on real
IQ3_XXS: with pinning ON it is reproducibly ~22% slower (10.09→8.00→7.91 tok/s at
chunk 1/128/256); with pinning OFF the sign flips with host load (8.81 vs 7.94,
5.62 vs 6.96, 9.58 vs 8.94), so there is no reproducible gain. The grouped kernel
is bit-identical but only 5.4% faster in isolation at B=256; amortization saturates
at M≈8, the chunk path bypasses `pin_slab`, and GDN/router/shared/PLE stay per token.
`A5` is blocked as a result.

`C1` (AVX2 prefetch + gate/up fusion) is a measured dead end. 7c implemented the
2× `c`-unroll and fused `gate`+`up`: the 11 MB bench-iq improves −4.4 %, but real
12 GB streaming decode is unchanged (`moe_cpu` 38.48/40.07 → 38.68/40.34 ms). The
prefetch probe was neutral and dropped. Keep the bit-identical fusion, but do not
count it as a decode win. `C4` records the shipped implementation.

`A6` (native MTP via `blk.40.nextn`) is a trap on this host because verification
re-reads experts from CPU memory: B=2 touches 14.2 experts/layer (1.78x weight bytes),
B=3 touches 19.7 (2.46x), and each draft step costs about 9.2 ms. Break-even needs
roughly >75% acceptance; prose is slower.

`C3` (multi-type IQ2_S + IQ3_XXS pinning) cannot add pin bytes at 3,650 / 4,096 MiB.
It only redistributes the same 1,176 MiB slab for about 2 ms (~+0.4 tok/s) at the cost
of two new kernels and six dev-days.

Static route calibration (`4ef7961`, `9ade1bd`) is closed: balanced, 27-seed, and
blended tables all lose to the shipped `route_cal.json` on the held-out 3-domain
mean. The static table stays; C2's dynamic cache is the answer.

## MTP rescue lab

A6 stays a dead end. The rescue lab tracks separate experiments, not path nodes:

| ID | Experiment | Status | Read |
| --- | --- | --- | --- |
| `R0` | Router-predictor-only MTP | Candidate | Best first try: skip lm_head, use the MTP layer as a prefetch trigger (~1.8 ms vs 9.2 ms draft) |
| `R1` | Expert budgeting at verification | Candidate · lossy | Directly attacks the 1.78x / 2.46x CPU reads, but changes the target distribution; PPL and acceptance must be re-measured |
| `R2` | Verification prefetch / coalescing | Conditional | Reported gains are from other hardware/batch regimes; this host is near the DDR4 ceiling |
| `R3` | Cost-aware draft length | Conditional | A guardrail, not an upside; useful only after R0/R1 shows a real gain |
| `R4` | Larger batch verification | Out of scope | Single-user 4 GB rig; no batch to amortize |
| `R5` | Prompt Lookup Decoding (PLD) | Conditional | Zero-VRAM suffix-match drafter, but it inherits A6's verify amplification (B=4-8 → 3.3-7.2x experts); not unblocked. DtoD DeltaNet rollback (62.8 MiB = 125.6 MiB r+w at 93.8 GB/s ≈ 1.4 ms) is unbuilt |
| `R6` | Cross-layer CPU deferral | Conditional · lossy | Overlap L's ranks 5-8 CPU misses with L+1's GPU attn/GDN, injecting one layer late; KLD-gated, zero experts dropped. Serialized GPU non-MoE window is ~12.5 ms/token across all layers, so it can hide ~3.8–7.4 ms/token of cpu_moe if KLD passes; not bit-exact |

The break-even table is a calibration, not a prediction. It uses the same CPU/GPU
cost split as the MTP trap analysis and asks: **if the expert cap still yields this
acceptance, does the MTP step beat 75.8 ms/token?** It deliberately does not assume
that acceptance survives capping. Capping experts changes the target distribution, so
the `+0.000` PPL claim no longer applies. The experiment plan in the dashboard is the
go/no-go sequence.

## Branch E · model swap

Swift Qwen4-35B-A3B is a post-trained checkpoint, not an optimization node on the base
IQ3_XXS path. The release reports 26-54% fewer thinking tokens at xhigh and +0.1 to
+7.1pp on most benchmarks. Three distinctions matter:

- **The speed gain is task-level.** At equal decode tok/s, 26-54% fewer thinking tokens
  implies roughly 1.35-2.17x task speedup. It is not a higher per-token decode rate.
- **Lower effort is a trap.** The release recommends xhigh; Swift low is 82.22% vs base
  low 84.24% on GPQA-D, so dropping effort gives up the Swift advantage.
- **Lower quant is conditional.** Q4_K_M is 33.6 GiB, larger than the 30 GB host;
  Q8_0 and BF16 are larger still. The local GSQ-RCO IQ3_S quant is not benchmarked in
  the release, so its quality/perf must be measured locally.

The swap is a fork: verify tokenizer/Engram/ngram compatibility, run
`--gguf-check --validate`, measure local PPL/bench and decode tok/s on IQ3_S,
re-profile the static expert pin set, and keep base IQ3_XXS as a fallback.

## Archived: vkllm (triaged)

`Topurrra/vkllm` (a separate C11 + Vulkan engine for the same Qwen4-35B-A3B) was
triaged and is **not** a tree node or a Branch F panel. Its `.vklm` files
(26.8-32.7 GB) do not fit the 22 GB free disk, and the 4 GB / 30 GB box is an
unmeasured edge case for it. The useful pieces were folded into existing nodes:

- **F5 (prefix snapshots)** -> folded into **A2** as an A2.2 candidate
  (N semantic boundary checkpoints + pinned host RAM + COW QSA KV; `decodeDelta 0`,
  aimed at multi-prefix switching / rewind TTFT, not linear continuation).
- **F4 (imatrix)** -> recorded on **D1** as an external quality gate
  (Q3 ~ +3.2% PPL / 0.095 KL; iq2_mix ~ +9.2% PPL / 0.208 KL; iq2_mix overlaps
  C3's measured trap).
- **F3 (MTP / DFlash2)** -> recorded on **A6** as independent corroboration
  (vkllm's DFlash2 regressed 5.4 -> 5.1 words/s on a 4-core laptop).
- **F1 / F2 / F6** dropped or archived (engine, hot-expert cache already covered by
  C2, Vulkan backend has no GP107 upside).

No Branch F data or panel is maintained; the D-branch slot at `x=160, y=532` is left
free rather than spending it on a blocked IQ2-codebook duplicate of C3 + D1.

## Validate

```sh
node techtree/validate.mjs
```

The validator checks duplicate ids, unknown branches, missing prerequisites, cycles,
unreachability from the root baselines (`T1`/`T2`), trap/preset separation, D1
conflicts, and that every preset's expected ms/tok/s/dev-days matches the additive
model.

## Provenance and caveats

Snapshot: `main` at `407d8e5` (`techtree` commit `a8c81e9`) plus the uncommitted B6b
working tree, 2026-12-14. The measurement rounds are documented in
`docs/PIN_HITRATE.md`, `docs/Q4E_PHASE_B1.md`, `docs/Q4E_B2A.md`, and
`docs/Q4E_D1_IMATRIX.md`; this dashboard only documents them.

The baseline is measured: 75.8 ms/token (13.2 tok/s), 155 s for a 2k prefill (12.8–13.2 t/s prefill depending on A1),
3,650 MiB VRAM, 2.7 GiB anon RSS, and 2.276 teacher-forced PPL on the real IQ3_XXS
shard. Decode deltas for other nodes are projections from the research notes. The MTP
table is a calibrated research result; it is not a new benchmark from this dashboard.
See `BLUEPRINT.md`, `docs/GGUF_PHASE0.md`, `docs/GGUF_PHASE5.md`, and
`docs/GGUF_USAGE.md` for the underlying engine work.

The rescue-lab ideas labeled “as supplied” are treated as hypotheses from the research
note, not reproduced results. In particular, the reported SpecMoE/SP-MoE/Specter
throughput gains are not assumed to transfer to this host.

The earlier draft used a different, more conservative linear model for the D1 path
(B1/B2/C1 at -1.5 ms each and D2 at -1.1 ms), which produced about 33.1 ms / 30.2
tok/s instead of the canonical 30.5 ms / 32.8 tok/s. This dataset deliberately uses
the canonical model and records the difference here so the two views do not silently
drift.
