# Phase 6 — batched GGUF prefill

Status: **6a implemented and measured → NO-GO.** The grouped-MoE kernel works,
is bit-identical, and is 5.4 % *faster* in isolation, but the layer-major chunk
driver yields no reproducible end-to-end prefill gain (the A/B sign flips with host
load) and is clearly worse when expert pinning is on. Chunked prefill therefore
stays **opt-in** (`--gguf-prefill-chunk`, default `1` = today's path) and **6b is
not greenlit**. See §12 for the numbers.

## 1. Problem

The GGUF engine has no batched prefill: `src/gguf_model.v::prefill_ids` is a
loop of `forward_token`, so every prompt token pays the full per-token cost.
Measured on the real `IQ3_XXS` (quiet host) that is ~69–75 ms/token ≈ **13 tok/s**;
under external load (~loadavg 9 on the 6-core i7-8750H) it drops to **8 tok/s**,
because the dominant stage is the 6-thread AVX2 routed MoE.

## 2. Grounded cost model (from `build/ref/shard1.json.tensors`)

| stage | bytes/token | rate | ms/token | nature |
|---|---|---|---|---|
| dense GPU (hc/gdn/qsa/ple/head, **head skipped by A1**) | ~1,408 MiB | ~60 GB/s | ~24 | weight-read bound; **weights shared across tokens** |
| routed MoE (CPU AVX2, IQ3_S) | 362.2 MiB | ~8 GB/s | ~45 | weight-read bound; **8 of 256 experts/token** |
| `output.weight` Q6_K (final token only) | 417 MiB | ~50 GB/s | 7.4 | not on prompt tokens |
| **total prefill** | | | **~69** | |

Dense bytes by type: Q8_0 470 / Q6_K 457 / Q5_K 374 / IQ4_XS 196 / Q4_K 122 /
BF16 121 / F32 87 MiB. Routed: IQ3_S 7,260 / IQ2_S 1,848 / IQ3_XXS 980 /
IQ2_XXS 726 / IQ2_XS 666 / IQ1_M 112 MiB on disk (per-token = ×8/256).

## 3. The two amortization opportunities

1. **Dense weights are token-invariant.** Running one GEMM of `[B × K] · [K × N]`
   reads the weight matrix once for B tokens instead of B times. Dense cost per
   token collapses from ~24 ms toward the GP107 compute floor (~2–4 ms/token at
   B≥64). This is a straightforward, low-risk win.
2. **Routed experts repeat within a big chunk.** With top-8 of 256 experts and a
   chunk of B prompt tokens, the expected number of tokens sharing one expert is
   `B·8/256 = B/32`. Grouping tokens by expert per layer lets one weight read
   serve that whole group:

   | B | tokens/expert | routed MiB/token | routed ms/token |
   |---|---|---|---|
   | 32 | 1 | 362 | 45 |
   | 64 | 2 | 181 | 23 |
   | 128 | 4 | 91 | 11 |
   | 256 | 8 | 45 | 5.7 |
   | 512 | 16 | 23 | 2.8 |

   **Caveat — compute ceiling:** IQ3_S decode is memory-bound at ~8 GB/s
   (≈37 GFLOP/s roofline), while AVX2 fp32 sustains ~100–200 GFLOP/s. At M≈8
   activations/expert the grouped kernel becomes compute-bound, so amortization
   saturates around **M≈8** → ≈**6–10 ms/token**, not 2.8. B=256 is the sweet spot.

**Realistic end state:** dense ~3–5 + routed ~6–10 + attention/recurrence glue
~2–4 ≈ **12–18 ms/token → ~55–85 tok/s prefill** (vs 13 today), memory/AVX2-bound.
This is the honest ceiling without new quant formats or more VRAM.

## 4. Hard constraint: GDN is a sequential recurrence

30 of 40 layers are GDN: `S_t = f(S_{t-1}, x_t)` plus a k=4 conv and a ring
buffer. Tokens cannot be processed in parallel *through* the recurrence. The
chunked prefill must therefore be **layer-major**:

```
for each chunk of B tokens:
  h[0..B] <- embed(chunk)
  for layer l in 0..39:
    x[0..B]  = h                                      # all tokens ready
    # ---- batched projections (weights read once) ----
    qkvz[0..B] = GEMM(attn_qkv_gate, x[0..B])         # GDN
    # ---- sequential recurrence over t (cheap) ----
    for t in 0..B: conv+step(S, ring, qkvz[t])        # GDN
    y[0..B]  = GEMM(ssm_out, o[0..B])                 # GDN
    # ---- (QSA: batched q/k/v GEMM; attention/indexer per token or batched) ----
    # ---- HC pre/post: batched GEMM ----
    # ---- MoE ----
    logits[0..B] = GEMM(ffn_gate_inp, x[0..B])        # router, batched
    groups = group_by_expert(top8(logits[0..B]))      # per layer
    for expert e with tokens T_e:
        read gate/up/down weights once; for t in T_e: gate/up->swiglu->down
    # GPU-pinned experts: same grouping, batched on GPU
    h <- h + y + moe
```

The recurrence work (conv + 32-head state update) is tiny next to the
projections, so serializing it per layer is acceptable. QSA attention can be a
batched causal GEMM later, or stay per-token in 6a.

## 5. Work breakdown (staged, each independently shippable/gated)

### Phase 6a — grouped routed MoE (biggest single win, CPU-only)
- New `avx2_moe_layer_gguf_batch(layer, B, top8[], expert_groups[], y_out[B])`:
  for each expert, load each IQ3_S/IQ2 block **once** and apply it to the group's
  token activations (M = group size, N = 2048/512, K = 2048/512). Reuse the
  existing per-type block decoders; add an M-loop inside the block walk.
- Batched router: `gguf_gemv(ffn_gate_inp)` → GEMM over B rows (F32 [2048,256],
  trivial), then `router_top8` per row on host.
- GPU-pinned experts: batch the assigned tokens through the existing IQ3_S GPU
  kernel (loop or a small batched variant).
- Expected: routed 45 → **6–10 ms/token** at B=256 → prefill ≈ 24+8 ≈ 32 ms ≈
  **30 tok/s** (≈2.3×). Gate: identical greedy tokens vs per-token prefill on
  synthetic + real; `cos ≥ 0.9999` on the layer output.

### Phase 6b — batched dense GEMM (GPU)
- New cooperative GEMMs per type: Q8_0 (470 MiB), Q6_K (457), Q5_K (374),
  IQ4_XS (196), Q4_K (122), BF16 (121), F32 (87): `M=B, N, K` with the weight
  tile loaded once, Q8_1 activations per token. Reuse Phase-5a block layouts.
- Batched `quant_q8_1` for B rows; batched GDN `attn_qkv_gate` + `ssm_out`
  (keep conv/step sequential); batched QSA `q/k/v/output` projections.
- Expected: dense 24 → **3–5 ms/token** at B≥64.

### Phase 6c — batched HC + shared expert + PLE/embed
- HC `hc_*_down_inject [8192,260]` + `hc_*_up` GEMM over B rows; the `/4`,
  SiLU, `2*sigmoid` elementwise on B rows.
- Shared expert GEMM batched; gate scalar per token.
- PLE: `ple_key/value` GEMM over B rows, but conv/tok_hist stay sequential.

### Phase 6d — batched QSA causal attention (optional)
- The indexer top-k + `qsa_attend` per token is ~5–8 ms/token; batch it into a
  causal masked attention over the chunk. Only needed once 6a–6c land.

### Phase 6e — parallel scan for GDN (optional, research)
- Associative scan over the k=4 conv + linear recurrence would let the whole
  chunk be token-parallel. High effort, moderate payoff over 6a–6d.

## 6. Memory budget

Per-chunk activation scratch (B=256): `h` 2 MiB, largest projection output
`[B][12288]` f32 = 12 MiB, MoE intermediates `[B][512]` = 0.5 MiB, router
`[B][256]`. **Peak ≈ 12–16 MiB.** This must fit VRAM headroom: the pinned GGUF
sits at 3,650/4,096 MiB, so prefill scratch would force shrinking the pin slab by
~16 MiB (trivial) or allocating scratch from the existing slab. Host-side group
lists are ~B·8 entries (8 KiB at B=256). No multi-GB allocations.

## 7. Correctness plan

- Batched projections use Q8_1-per-token (same as decode) — not the `.q4e` Q8_K
  path — to keep parity tight. Target `cos ≥ 0.9999` vs per-token prefill and
  **identical greedy token streams** (the bar `.q4e` prefill already meets).
- Recurrence stays sequential ⇒ bit-identical GDN state/conv; QSA KV positional.
- Gates: `test_gguf.py` gains `test_gguf_prefill_batch` (B vs per-token tokens +
  logits), `make gate0`, `gpu_parity all`, `make determinism`, and a real
  `--gguf-gen` token-stream diff at B=1 vs B=256.
- Interaction with A1/A2: prompt tokens still skip the head (A1); the final token
  and all decode tokens keep it; A2 prefix cache still restores/positions the
  chunk start.

## 8. CLI / plumbing

- `--gguf-prefill-batch B` (default: auto, e.g. 256, clamp to remaining ctx);
  `B=1` reproduces today's path exactly (fallback/AB).
- `--gguf-gen`, `--gguf-profile`, `--gguf-serve`, and the UDS arm prefill in
  chunks; `--gguf-profile` gains `prefill_ms/token` and a `batch=` line.
- Prefix cache: chunked prefill fills `pos..pos+B`; snapshots unchanged.

## 9. Effort & risk

> Outcome: 6a landed (kernel + chunk driver, opt-in) and **failed its gate** — see §12.

- 6a: medium (one CPU kernel + grouping + router batch); highest ROI.
- 6b: large (7 GEMM variants + 7 batched quant/plumbing).
- 6c/6d: medium each. 6e: research.
- Risks: GEMM register pressure on 6 SMs; Q8_1 batch quant accuracy; grouping
  bookkeeping overhead; VRAM scratch vs pin slab; keeping decode bit-identical.
- **Go/no-go after 6a:** if grouped MoE at B=256 does not reach ≈10 ms/token
  routed on real weights, stop — 6b's dense win alone is not worth the kernel
  surface.

## 10. Expected result

| milestone | prefill ms/token | tok/s (B=256) |
|---|---|---|
| today | ~69–75 | 8–13 |
| 6a | ~32 | ~30 |
| 6a+6b | ~10–14 | ~70–100 |
| +6d | ~8–12 | ~85–125 |

Not a llama.cpp-class batched prefill (that needs GPU-resident experts), but a
2–9× prefill improvement at **zero extra VRAM** and **no new quant formats**.

*(Measured reality: 0× — see §12.)*

## 12. Phase 6a result — grouped MoE + layer-major chunk driver (NO-GO)

### What was built

- `csrc/avx2_moe.c::avx2_moe_chunk_gguf` — buckets the `8 × B` routed entries by
expert, decodes each expert's blocks **once** across its bucket, for **all six**
routed `IQ*` types. Validated in isolation: chunk == per-token **bit-identical**,
`1T == 6T` **bit-identical**, 27/27 CPU suite (`--chunkgguf` mode,
`test_gguf_chunk_gguf`).
- `src/gguf_model.v::forward_prefill_chunk` + `gguf_prefill_range` — layer-major
chunk driver. Per-token GPU dense/GDN/QSA/HC/shared-expert kernels stay as-is;
only routed MoE is grouped. PLE (`submit`/`inject`) stays strictly sequential at
layer 1; final head runs only on the last token (A1).
- `--gguf-prefill-chunk <B>`, wired into `--gguf-gen` and `--gguf-profile`.
**Default `B = 1` reproduces the serial path exactly** (not wired into
`--gguf-serve`/UDS).
- `tools/tests/test_gguf.py::test_gguf_prefill_batch` (`B=4/16` == `B=1`).

### Real `IQ3_XXS`, 512-token prompt (`holdprose.ids` + `holdmath.ids`), ctx 4096

| config | prefill tok/s | ms/token |
|---|---|---|
| pin ON, chunk 1 (default) | 10.09 | 99.1 |
| pin ON, chunk 128 | 8.00 | 125.0 |
| pin ON, chunk 256 | 7.91 | 126.4 |
| **pin OFF, chunk 1** (fair isolation) | 9.58 *(re-confirmed 8.81 @ load 5)* | 104.4 |
| **pin OFF, chunk 256** (fair isolation) | 8.94 *(re-confirmed 7.94 @ load 5)* | 111.9 |

- Greedy tokens are **bit-identical** across chunk 1 / 128 / 256.
- Peak VRAM: 3,650 / 3,654 / 3,658 MiB (chunk 128/256 overshoot the 3,650 target
by ~4–8 MiB because of the chunk scratch).
- Synthetic model with no pinned MoE: chunk 16 is ~**2× faster** (110 vs 55 tok/s)
— the grouped kernel does amortize when nothing is given up.

### Attribution (measured)

The host was under external load during these runs (loadavg 5–8), and decode
`moe_cpu` swings 2.3× between *identical* runs, so end-to-end A/B alone cannot
resolve a ~10 % difference. Two further measurements pin the cause down.

1. **The grouped kernel itself is slightly *faster*.** Same synthetic `IQ3_S`
   weights, same process, `top-8 of 256` experts, `B = 256` (M ≈ 8
   tokens/expert), 6 threads — `--chunkgguf` now prints its own timing:

   ```
   CHUNKGGUF TIME per_token=2.269 ms/tok chunk=2.147 ms/tok ratio=0.946
   ```

   So batching is worth **−5.4 %** on the CPU MoE, not a loss. The amortization
   does happen; it is small precisely because M ≈ 8 is where `IQ3_S` decode
   saturates, exactly as the §3 caveat predicted.

2. **The end-to-end delta is layer-major driver overhead, and it is within noise.**
   `--gguf-profile` now profiles the prefill chunks too and prints
   `PREFILL STAGES ms/token`. Pin OFF, 512-token prompt:

   | stage | chunk 1 | chunk 256 |
   |---|---|---|
   | hc | 12.85 | 11.38 |
   | gdn | 17.93 | 15.05 |
   | qsa | 6.40 | 5.44 |
   | ple | 0.71 | 1.18 |
   | moe_gpu (router+shared+syncs+D2H) | 6.49 | 6.63 |
   | moe_cpu | 147.50 | 130.57 |
   | head | 0.02 | 0.01 |

   The GPU-side stages have the same shape in both paths (±10 %, i.e. noise), so
   the layer-major loop adds **no measurable GPU/sync overhead**: it performs the
   same per-token router + shared-expert work, one sync of each stream, and two
   host copies per token per layer as the serial path.

   Repeated unprofiled A/B, same prompt, same session:

   | pair | loadavg | chunk 1 | chunk 256 | winner |
   |---|---|---|---|---|
   | A | ~5.2 | 8.81 | 7.94 | chunk 1 (−10 %) |
   | B | ~7.6 | 5.62 | 6.96 | chunk 256 (+24 %) |
   | earlier session | quiet-ish | 9.58 | 8.94 | chunk 1 (−7 %) |

   ⇒ **no reproducible gain**: the sign flips with host load, so the honest
   statement is "within noise, no win", not "10 % slower".

3. **With pinning ON the chunk path is reproducibly worse** (10.09 → 7.91 tok/s in
   every run), because it routes all 8 experts to the CPU pool and bypasses the
   pin slab entirely.

### Why it does not pay

1. **Amortization saturates at M ≈ 8.** The grouped kernel's −5.4 % *is* the whole
   prize at `B = 256`; larger B buys nothing (§3 caveat confirmed).
2. **The chunk path forfeits GPU-pinned experts**, which are the prefill win we
   already have: pinned hits run concurrently behind CPU misses.
3. **The layer-major loop cannot shorten the critical path.** GDN's recurrence,
   the router/shared expert, and PLE all stay per token, so the driver adds
   bookkeeping without removing serialization.

### Gates (green)

`test_gguf.py` 22/22 · `make gate0` **170 passed** · `make driver` G1.1 clean ·
`./build/gpu_parity all` PASS · `make determinism` bit-identical.

### Consequence

- Keep the kernel + driver as **opt-in**; no default-path change, no VRAM cost when
  `B = 1` (`chunk_h`/pinned scratch are lazily allocated only when `B > 1`).
- Do **not** build 6b on this result. A real prefill win needs GPU-resident
  experts (`llama.cpp`-class) or A2 warm-prefix reuse, not CPU grouping.

## 11. Decision needed

Implement 6a first (de-risk grouped MoE) and re-measure before committing to the
6b kernel surface? Or defer Phase 6 and rely on A2 warm-prefix reuse for the
gateway workload?

**Answered by measurement:** 6a was implemented first, and the measured result
(§12) is that grouping does not pay on this hardware/runtime. Phase 6b is **not**
greenlit. A2 warm-prefix reuse remains the effective prefill lever.
