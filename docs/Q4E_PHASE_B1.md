# B1 — `.q4e` decode GPU glue audit + fusions

Scope: `B=1` decode on the canonical `.q4e`, ctx 4096, C2 dynamic pinning at the
default `K=2`. No GGUF changes, no new `libcuda` symbols, no extra VRAM.

## Step 1 — read-only audit

`--profile-stages` (serialised per stage, so each number is GPU busy time for
that stage), code prompt, 48 decode tokens:

| stage | ms/token | kernels/token | notes |
|---|---|---|---|
| `hc_pre` (2 × 40 calls) | 5.29 | 560 | 7 dependent launches each |
| `gdn` (30 layers) | 9.40 | 330 | qkvz 4.86, step 1.42, out 2.02 |
| `qsa` (10 layers) | 3.02 | 160 | + 2 DtoH + 2 HtoD + a stream sync per layer (KV quant) |
| `hc_post` (80) | 0.46 | 80 | already one launch |
| `router` (40) | 1.20 | 80 | score (8 CTAs) → top8 (1 CTA) → packet DtoH |
| `shared` (40) | 1.90 | 280 | 3 GEMVs + swiglu + quant + gate |
| `ple` (1) | 0.81 | 9 | 2 GEMVs + 7 glue kernels + engram gather |
| `head` | 3.01 | 9 | LM-head GEMV itself ≈ 2.8 ms |
| `embed` | 0.01 | 0 | HtoD only |
| **fixed total** | **≈25.2** | **≈1,499** | routed-MoE adds ≈4·kk+2 per layer |

Findings that shaped the work:

1. **Sampling is already GPU-side.** Greedy decode runs `qwen4_argmax_f32` on
   the device and copies back 4 bytes; the head stage is dominated by the
   248k-row LM head GEMV (272 MB at the 96.6 GB/s the device sustains for that
   shape). No GPU sampling work needed.
2. **The HC block is the glue hotspot.** Each `hc_pre` is seven dependent tiny
   kernels (norm → quant → down → inject → quant → up → reduce) and costs
   66 µs, of which the two GEMVs are only ~33 µs (measured in isolation:
   `qwen4_hc_down` 68.4 GB/s, `qwen4_hc_up` 73.2 GB/s). The rest is
   launch-to-completion latency of ~5–9 µs per hop, 80 hops deep per token.
3. **The generic Q4_0 GEMV is healthy on the dense shapes.** `--bench-gemv`
   (extended with the production shapes): 2048→466033 96.6 GB/s, 2048→512
   86.6, 512→2048 53.1, 8192→256 62.6, 256→8192 29.3 (the short-`n_in` shape is
   only used by the dedicated `hc_up`, which is 73.2), 2048→8 (GDN `b`/`a`)
   2.5 GB/s but 4 µs/launch — latency-bound, nothing to win.

## Step 2 — fusions (all exact, no new VRAM)

| kernel | replaces | effect |
|---|---|---|
| `qwen4_hc_norm_quant` (existing GGUF kernel) | `rmsnorm_grouped` + `quant_q8_1` | one hop less per `hc_pre` |
| `qwen4_hc_down_inj` (new) | `hc_down` + `hc_inject` | down rows and the 4 injection blocks share one launch (grid = 8 + `hc_streams`) |
| `qwen4_hc_reduce_quant` (new) | `hc_reduce` + `quant_q8_1` | produces `mixed` **and** its Q8_1, so GDN/QSA (40 layers) and the LM-head path no longer launch their own quantiser |
| `qwen4_swiglu_quant_q8_1` (new) | `swiglu_f32` + `quant_q8_1` | shared expert, 40 layers |
| `qwen4_moe_add3` (new) | `add_residual` ×2 | `x_out = y_shared + (y_delta + y_gpu)` in one launch; same fp32 add order, only when CPU misses exist |

Kernel launches per token: **≈2,140 → ≈1,860 (−~280)**; the fixed part (all
non-routed work) goes 1,499 → 1,256.

Rejected after measurement: quantising the 256-wide bottleneck inside the up
GEMV (`hc_up_f32`). Even with a per-CTA shared-memory quantiser it costs
~0.3 ms/token (the prologue serialises each CTA ahead of its dot), so
`quant_q8_1(mid) + hc_up` stays. The kernel was removed again.

### Parity

* `build/gpu_parity hcple` now checks each fusion against the kernels it
  replaces on the same inputs: `hc_down_inj` bn/inj, `hc_reduce_quant`
  mixed/q8/d8/s8 — **max|d| = 0, 0 byte mismatches**.
* `cuobjdump -res-usage`: `hc_down_inj` 41 regs, `hc_reduce_quant` 56,
  `swiglu_quant_q8_1` 48, `moe_add3` 11 — all **STACK 0 / LOCAL 0** (0 spills).
* Full-model decode on the 3 held-out prompts is **bit-identical** to the
  pre-B1 binary (`766de48`), 64 greedy tokens each.

## Step 3 — quiet-host A/B (`loadavg 1m ≈ 2`, interleaved, no `nvidia-smi` sampling)

| prompt | pre-B1 tok/s | B1 tok/s | Δ |
|---|---|---|---|
| prose | 26.89 | **27.16** | +1.0 % |
| code | 26.46 | **26.90** | +1.7 % |
| math | 26.21 | **26.68** | +1.8 % |
| **mean** | **26.52** | **26.91** | **+1.5 %** |

Per-stage GPU time (profile, code): `hc_pre` 5.29 → **4.89**, `qsa` 3.02 →
2.95, `gdn` 9.40 → 9.33, `shared` 1.90 → 1.87, `head` 3.01 → 3.01. Peak VRAM
3,292 MiB (**+0 MiB**), `VmSwap` 0 kB. Token streams identical across repeats.

The gain is small because the GPU time is mostly GEMV/`gdn_step`/attention, not
glue; the remaining launch-bound items are the QSA KV CPU round-trip
(2 DtoH + CPU quant + 2 HtoD + a stream sync per layer, ~0.2–0.25 ms/token) and
the `ple` gather (CPU quantiser), both of which change numerics-sensitive code
and are better attacked by **B2 (CUDA graphs)**, which removes the per-launch
cost wholesale instead of one hop at a time.

## Gates (no env overrides)

`make gate0` 170/170 · `make driver` G1.1 (libcuda-only) ·
`./build/gpu_parity all` PASS · `make determinism` bit-identical ·
`make test-prefix` bit-exact (`cos = 1.0`, `max_delta = 0`).

The decode path stays launch-regular for B2: no host-side branching between
kernels in a layer, fixed grid/block per shape, and the C2 swap upload is the
only asynchronously-timed work.

---

# B1b — batched routed GPU MoE

The decode MoE loop launched `4·kk + 3` kernels per layer (gate/up/swiglu/down
per expert, plus quant/zero/combine). With the default C2 `K=2` that is
**679 launches/token** of tiny, latency-bound Q3_K GEMVs.

## Measured before (Step 1a: `--bench-gemv` gained a Q3_K arm)

| shape | per-expert |
|---|---|
| 2048 → 512 (gate, up) | **39.1 GB/s** (12 µs) |
| 512 → 2048 (down) | **24.0 GB/s** (19 µs) |

On an 8-expert pool (10.8 MiB, so it streams instead of hitting L2) the honest
figures are gate+up **33.5 GB/s** and down **21.7 GB/s**.

## What shipped

Three new kernels, all with **fixed 8-slot grids** driven by a tiny device
`meta` packet (`[0]=kk`, `[1]=use_delta`, `[2..9]=slot ids`, `[10..17]=weights`),
so the launch shape never depends on the routing and B2 can capture them:

* `qwen4_moe_gate_up` — every active slot's gate and up in one launch
  (grid `(n_out/8, 8, 2)`; `blockIdx.z` selects gate/up). The per-row dot is the
  `qwen4_gemm_q3k` single-token body verbatim.
* `qwen4_moe_swiglu_quant` — `silu(gate)*up → block_q8_K` for all slots.
* `qwen4_moe_combine` — `out = y_shared + (y_delta + y_gpu)` (or
  `y_shared + y_gpu` when `meta[1] == 0`), the exact fp32 order of the old
  `zero + kk scatter-accumulates + add_residual` chain.

**The down GEMV deliberately stays one launch per expert.** Batching it into a
single 8-slot grid measured **18.5 vs 21.7 GB/s** (interleaving eight expert
streams confuses DRAM row locality), so the ordered per-expert scatter — which
is also what keeps the accumulation bit-exact — is kept.

Result: **679 → ≈340 launches/token** (`kk + 5` per layer), gate+up
**33.5 → 42.3 GB/s** (+26 %). Gate/up GPU time ≈ 3.76 → 2.98 ms/token; the
remaining ~2.9 ms of down is unchanged.

## Parity

* `./build/gpu_parity moe3` (new): batched gate/up/mid vs the per-expert chain
  and `moe_combine` vs the `add_residual` chain — **0 mismatches** (`max|d| = 0`).
* `cuobjdump -res-usage`: `moe_gate_up` 50 regs, `moe_swiglu_quant` 21,
  `moe_combine` 12 — all **STACK 0 / LOCAL 0**.
* Decode on the 3 held-out prompts is **bit-identical** to `528f202`.

## Quiet-host A/B

Host IO pressure made most runs unusable; the clean window (loadavg 0.98,
5-min 1.97, no sampler) gave, on the 3 held-out prompts (128 tokens, ctx 4096,
default `K=2`):

| prompt | pre-B1b | batched |
|---|---|---|
| prose | 26.44 | **27.73** |
| code | 26.42 | **27.27** |
| math | 25.20 | **26.57** |
| **mean** | **26.02** | **27.19 (+4.5 %)** |

An ABBA-ordered repeat during rising host load agreed on direction
(mean 23.41 → 24.36, +4.1 %). Peak VRAM unchanged (**3,292 MiB** @4k,
**3,644 MiB** @32k), `VmSwap` 0.

## Pin-cap lift (`pin_default_max`) — measured, **not** taken

At ctx 4096 the auto-sizer leaves 744 MiB of the pin budget unused because
`pin_default_max = 1440`; `QWEN4_PIN_MAX=1800` loads **1,719 slots** (+279) and
raises held-out coverage **43.8 % → 47.6 %** (load-independent). But `cpu_moe`
fell only ~0.6 ms while `add_res` rose ~1.0 ms — extra GPU-pinned work costs
more than the CPU it saves at `K=2` — and the tok/s difference was inside the
host-noise band. Per the commit rule it stays at 1440; re-test on a quiet host
if desired (`QWEN4_PIN_MAX` is the knob).
