# Phase 7 — `B=1` decode latency audit (scoping)

Status: **audit at HEAD; 7a/7b in progress (uncommitted).** Candidate B (small-`n_out`
Q8_0 wide kernel) is in the working tree; candidate A (HC glue fusion) is not yet.
Nothing is committed, gated, or measured.

Phase 6 is closed at `ad79bed` (`docs/GGUF_PHASE6.md` §12: grouped CPU MoE is 5.4 %
faster in isolation, but the chunked driver is reproducibly ~22% worse with pinning
ON (10.09→7.91 tok/s) and within noise with pinning OFF). 6b is not greenlit. The
remaining latency is in **decode**.

## 1. Quiet decode budget (real `IQ3_XXS`, ctx 4096)

| bucket | ms/token | source |
|---|---|---|
| routed MoE (`moe_cpu`, 6-thread AVX2) | **~45** | Phase 4b/5 baseline, `362 MiB/tok @ ~8 GB/s` |
| dense GPU total (`hc`+`gdn`+`qsa`+`head`+`ple`+`moe_gpu`) | **~39.9** | Phase 5a-2 measured |
| **total** | **~85** | ≈ 11.7 tok/s warm |

`--gguf-bench` (today, `iters=20`) resolves the dense GPU side into per-signature
costs, `38.50 ms/token @ 49.6 GB/s aggregate`:

| signature | type | cnt | MiB/tok | GB/s | ms/token |
|---|---|---|---|---|---|
| `2048→248320` (`output.weight`) | Q6_K | 1 | 397.9 | 50.2 | **8.31** |
| `2048→12288` (`attn_qkv_gate`) | Q4_K/IQ4_XS/Q5_K | 6/10/14 | 439.5 | 44–55 | **9.60** |
| `8192→260` (`hc_*_down_inject`) | Q8_0 | 80 | 172.7 | **39.6** | **4.57** |
| `4096→2048` (`ssm_out`+`attn_output`) | Q6_K/Q5_K/Q4_K/IQ4_XS | 40 | 217.6 | 45–53 | **5.34** |
| `256→8192` (`hc_*_up`) | Q8_0 | 80 | 170.0 | 68.5 | **2.60** |
| `2048→512` (`ffn_{gate,up}_shexp`) | Q8_0 | 80 | 85.0 | 48.1 | **1.85** |
| `512→2048` (`ffn_down_shexp`) | Q8_0 | 40 | 42.5 | 37.6 | **1.18** |
| `2048→256` (`ffn_gate_inp`) | F32 | 40 | 80.0 | 87.0 | **0.96** |
| `2048→8192` (`attn_q`, QSA) | IQ4_XS/Q5_K/Q4_K | 10 | 60.5 | 51–55 | **1.97** |
| `2048→64` (`ssm_beta_alpha`) | BF16 | 30 | 7.5 | 40.3 | **0.20** |

## 2. The three audit questions

### 2.1 Logits DtoH + argmax: 0.31–0.37 ms/token — **not worth a kernel**

`--gguf-profile` now separates `sync=` (argmax over 248,320 logits + 4-byte D2H +
stream sync) from `head=` (the `Q6_K` GEMV):

| run | `head` | `sync` |
|---|---|---|
| chunk 1 (load ~5) | 8.72 | **0.37** |
| chunk 256 (load ~7.6) | 7.34 | **0.31** |

Argmax is already GPU-side; only a 4-byte copy plus a sync remains. The `B1`
"GPU-side argmax/sampling" item is therefore worth **≤0.4 ms** and should be
dropped. Sampling (temp > 0) still copies `vsize × 4 B ≈ 1 MB` to host, but greedy
decode (what `--gguf-serve` uses at `temp=0`) does not.

### 2.2 HC non-GEMV glue: ~7.1 ms/token across 646 launches

Per token: `40 layers × (hc_pre_attn + hc_post + hc_pre_ffn + hc_post)`.

| per call | kernels |
|---|---|
| `gguf_hc_pre` ×2/layer | `rmsnorm_grouped`, `quant_q8_1(xn)`, `sigmoid_scale(inj)`, `silu_scale`, `quant_q8_1(mid)`, `sigmoid_scale(up)`, `hc_reduce` = **7 non-GEMV** + 2 GEMV |
| `gguf_hc_post` ×2/layer | `hc_post` = **1** |
| `hc_final` + head (1/token) | `rmsnorm_grouped`, `silu_scale`, `sigmoid_scale`, `hc_reduce`, `quant_q8_1`, `argmax` = 6 |

→ **646 non-GEMV launches + 163 GEMVs per token.**

Measured HC GEMV cost (from `--gguf-bench`): `hc_down_inject` 4.57 + `hc_up` 2.60 +
`output_hc_{down,up}` 0.10 = **7.27 ms**. Phase 4b's HC total was **14.40 ms**, so
the non-GEMV glue is **~7.1 ms/token ≈ 49 % of the HC budget**, i.e. **~11 µs per
launch** — launch/sync bound, not data bound (each glue kernel touches 4–32 KB).

### 2.3 `moe_cpu`: ~45 ms/token quiet — still the single largest item

Today's host is under external load (loadavg 5.8), which inflates every CPU number:

```
bench-iq, 6 threads, loadavg 5.8:
  IQ3_S 3.49 GB/s   (quiet baseline: ~8 GB/s)
  exact 120-tensor mix: 179.3 ms/token  2.11 GB/s  (378.4 MB/token)
```

So a live `--gguf-profile` says `moe_cpu=106–242 ms/token` and wall decode is
3.6–8.2 tok/s for *identical* code. Quiet baseline (~13.84 GB/s on Q3_K, ~8 GB/s on
IQ3_S) remains the number to optimise; any C1 change must be A/B'd on a quiet host.

## 3. Ranked candidates (A/B in progress, C not started)

| # | change | expected | confidence |
|---|---|---|---|
| **A** | **HC glue fusion** (`src/gguf_model.v` + 3–4 fused kernels in `csrc/gguf_sm61.cu`): `rmsnorm+quant` → 1, `silu+quant` → 1, `sigmoid+hc_reduce` → 1, and fusing `hc_post(ffn)` with the next layer's `hc_pre(attn)` → 1. 646 → ~440 launches. | **2–3 ms** (`hc` 14.4 → ~11.5–12.5) | high — launch-bound, no math change |
| **B** | **`[8192,260]` small-`n_out` dispatch**: 1 row per warp (or split-K) for `hc_*_down_inject`; it sits at **39.6 GB/s**, the worst dense signature, and costs 4.57 ms | **~1.5 ms** (→ ~60 GB/s) | medium — Phase 5a deferred this; it now clears the >0.5 ms / <65 GB/s bar |
| **C** | **CPU `IQ*` decode**: `_mm_prefetch` of the next block + single-pass `gate`/`up` activation handling in `csrc/avx2_moe.c` | **2–4.5 ms** (5–10 % of 45) | medium — needs quiet-host A/B; 6 format decoders to touch |
| — | GPU-side argmax/sampling | ≤0.4 ms | **dropped** (§2.1) |
| — | `ssm_beta_alpha` split-K | ~0.1 ms (0.20 ms total) | dropped |

Order: **A → B → C**. A and B are in progress in the working tree (B's wide kernel is
present; A is not yet); C is not started. A is the largest safe GPU-side win with no
numerical change;
B is a small dispatch tweak already justified by the bench; C is the biggest pool
but needs a quiet host and touches all six `IQ*` decoders.

## 4. Gates for any of the above

`tools/tests/test_gguf.py`, `make gate0` (≥170), `make driver` (G1.1), `./build/gpu_parity all`,
`.q4e` `make determinism`, plus `cuobjdump -res-usage` (0 spills) for new kernels, and
bit-identical greedy tokens vs the current build.
