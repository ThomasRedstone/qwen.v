# Phase 5a — GGUF GPU bandwidth & small-dimension pass

Scope: the GGUF `sm_61` GEMV kernels in `csrc/gguf_sm61.cu`. `.q4e` decode/prefill
and the 24-symbol `libcuda` surface are untouched.

## Tooling: `--gguf-bench`

`qwen4_gp107 --gguf-bench <model.gguf> [iters]` opens the real shard, groups every
GPU tensor by `(ggml_type, n_in, n_out)`, times one representative with `iters`
back-to-back launches on one stream, and reports GB/s plus a weight-weighted
`ms/token`. This is the diagnostic that drives the optimizations below.

## Real `IQ3_XXS` shard — isolated GEMV bandwidth

Measured on the GTX 1050 Ti (GDDR5). `ms/tok` is the per-token cost of that
signature; the TOTAL is the per-token GPU weight-read budget (≈ `hc+gdn+qsa+head`).

| Signature | tensors | MiB | before GB/s | after GB/s | before ms | after ms |
|---|---|---|---|---|---|---|
| Q6_K `[248320,2048]` (lm_head) | 1 | 397.9 | 50.1 | 48.5 | 8.33 | 8.60 |
| Q8_0 `[8192,260]` (hc_down_inject) | 80 | 172.7 | 44.2 | 43.9 | 4.10 | 4.12 |
| Q8_0 `[256,8192]` (hc_up) | 80 | 170.0 | **23.3** | **72.5** | 7.65 | **2.49** |
| Q8_0 `[2048,512]` (attn_k/v) | 80 | 85.0 | 53.4 | 53.5 | 1.67 | 1.67 |
| Q5_K `[2048,12288]` (qkv) | 14 | 231.0 | 49.8 | 47.5 | 4.87 | 5.10 |
| IQ4_XS `[2048,12288]` | 10 | 127.5 | **12.6** | **28.6** | 10.65 | **4.67** |
| Q5_K `[4096,2048]` (ssm_out) | 20 | 110.0 | 44.5 | 42.5 | 2.71 | 2.71 |
| Q4_K `[2048,12288]` (qkv, GDN) | 6 | 81.0 | 56.8 | 57.0 | 1.50 | 1.49 |
| F32 `[2048,256]` (router) | 40 | 80.0 | 88.8 | 88.9 | 0.95 | 0.94 |
| Q6_K `[4096,2048]` (ssm_out) | 9 | 59.1 | 47.4 | 47.2 | 1.31 | 1.31 |
| IQ4_XS `[2048,8192]` | 6 | 51.0 | 11.8 | 27.7 | 4.52 | **1.93** |
| BF16 `[2048,512]` | 30 | 60.0 | 84.1 | 84.1 | 0.75 | 0.75 |
| Q8_0 `[512,2048]` (ssm_out) | 40 | 42.5 | 40.3 | 40.5 | 1.11 | 1.10 |
| IQ4_XS `[4096,2048]` | 4 | 17.0 | 11.4 | 25.6 | 1.56 | **0.70** |
| **TOTAL** | | 1822 | **35.4** | — | **53.9** | **40.4** |

The two shipped wins cut the per-token GPU weight-read budget **53.9 → 40.4 ms
(−25%)**; the real `--gguf-profile` shows `hc 14.4→9.5`, `gdn 23.9→17.4`,
`qsa 7.8→5.5`, `head ~7.6` (GPU total **53.7 → 39.9 ms, −26%**), and warm
`--gguf-serve`/`--gguf-gen` rises from ~8.9 to ~11.0 tok/s.

## What changed

1. **Q8_0 short-`n_in` path (hc_up).** For `n_in ≤ 256` (`nb ≤ 8`) the general
   kernel leaves 24 of 32 lanes idle (one lane per 32-weight sub-block). A
   dedicated branch maps **8 lanes per row × 4 rows per warp** (0 idle lanes) with
   a 3-step width-8 `__shfl_down_sync` reduce. `[256,8192]`: **23.3 → 72.5 GB/s**.
2. **IQ4_XS LUT de-serialization.** `k_iq4nl[16]` was `__constant__`; real
   data-dependent nibble indices serialise the constant cache up to 32-way per
   warp (the parity harness's uniform `0x11` weights hid this, benching ~49 GB/s).
   Moving the 16-byte table to cached `__device__` memory recovered
   **~12 → ~28 GB/s** on every IQ4_XS tensor.

## Gates

- `gpu_parity ggufk` — 11/11 cases `cos = 1.0000000`, now including the required
  `n_in=256` (hc_up), `n_out=260` (hc_down_inject) and `n_out=64` (ssm_beta_alpha)
  shapes, plus a second Q6_K `[4096,2048]` case (2-byte-aligned offset).
- ptxas: **0 spills / 0 local** on all `gguf` kernels; registers Q8_0 61,
  IQ4_XS 64, Q5_K 64, Q4_K 56, BF16 48, F32 46, Q6_K 96.
- Clean-worktree: `test_gguf.py` 16/16, `make gate0` 157 passed, `make driver`
  G1.1 clean, `./build/gpu_parity all` PASS, `.q4e make determinism` bit-identical.
  `--gguf-gen` repeats are deterministic and the token stream is unchanged from
  Phase 4b (`126,234,…`).

## Remaining targets (not in this pass)

The coalesced warp-cooperative rewrites for the still-~45-50 GB/s types
(Q6_K lm_head, Q5_K, Q4_K, general Q8_0) and their `n_out ≤ 512` / split-K
dispatch geometry were profiled here but left for a follow-up; they are the next
~8-10 ms/token on the GPU. `moe_cpu` (~48 ms warm) is the decode bottleneck, not
the GPU.

## Phase 5a-2 — IQ4_XS shuffle LUT, Q6_K occupancy, parity fixture fix

**IQ4_XS (195.5 MiB).** Two changes: (1) vectorised the 16-byte `qs` sub-block
read into four `uint32` loads (was 32 scalar byte loads); (2) replaced the
`__device__` `k_iq4nl[16]` memory lookups with a **warp-register shuffle LUT**
(`qlut = k_iq4nl[lane & 15]`; lookup = `__shfl_sync(0xFFFFFFFF, qlut, nibble, 16)`).
The outer loop is warp-uniform and inactive lanes still run the shuffle and mask
only the final accumulate, so the collective stays converged for `nb32 < 32`
(e.g. the `n_in=256` load-dispatch test) — a naive shuffle broke there.
**~28 → ~60 GB/s** on every IQ4_XS tensor.

**Q6_K (457.0 MiB).** Rewrote 7 rows/warp → **4 rows/warp** with
`__launch_bounds__(256,4)`, dropping register count **96 → 64** (0 spill) and
doubling SM occupancy (25% → 50%). `lm_head` 48.5 → 56.2 GB/s.

**Parity fixture.** `IQ4_XS` case moved from `pad=1` (odd; the vectorised load
needs 2-byte alignment, as do the other K-quants) to `pad=2`. The `gpu_parity`
`[gguf bench]` now fills weights with a random LCG stream instead of `0x11`, so
its bandwidth numbers reflect real (data-dependent) nibble indices.

Updated `--gguf-bench` on the real shard:

| Signature | MiB | before (5a) GB/s | after GB/s | before ms | after ms |
|---|---|---|---|---|---|
| Q6_K `[248320,2048]` | 397.9 | 48.5 | 56.2 | 8.33 | 7.42 |
| Q8_0 `[8192,260]` | 172.7 | 43.9 | 43.3 | 4.12 | 4.18 |
| Q8_0 `[256,8192]` | 170.0 | 72.5 | 71.8 | 2.49 | 2.48 |
| Q5_K `[2048,12288]` | 231.0 | 47.5 | 48.4 | 5.10 | 5.00 |
| IQ4_XS `[2048,12288]` | 127.5 | 27.7 | **59.9** | 4.67 | **2.23** |
| Q6_K `[4096,2048]` | 59.1 | 47.2 | 48.6 | 1.31 | 1.27 |
| IQ4_XS `[2048,8192]` | 51.0 | 25.6 | **60.2** | 1.93 | **0.89** |
| IQ4_XS `[4096,2048]` | 17.0 | 11.4 | **58.7** | 0.70 | **0.30** |
| **TOTAL** | 1822 | 47.3 (40.4 ms) | **54.2 (35.2 ms)** | | |

Real `--gguf-profile` (warm): `gdn 17.4→14.7`, `qsa 5.5→4.5`, `head 7.6→7.4`,
`hc 9.5→9.4`; warm tok/s **~11.0 → ~11.7**. Token stream unchanged vs Phase 4b
(`126,234,…`), repeats deterministic. Registers (0 spills): Q8_0 61, IQ4_XS 64,
Q6_K 64, Q5_K 64, Q4_K 56, BF16 48, F32 46.

**Q5_K / Q4_K not rewritten.** After Q6_K's occupancy doubling moved `lm_head`
by only ~2% and Q8_0 (simplest decode) tops out at ~68 GB/s, the measurements show
these K-quants are **decode-ALU-bound, not coalescing/occupancy-bound** (Q5_K's
richer `qh` decode runs slower than Q4_K's, and both already issue coalesced
`uint32` loads). The 8-lane/super-block geometry change does not reduce decode
alu, so it is very unlikely to reach the 75 GB/s target; it was left out rather
than landed unverified. A real win here needs cheaper per-weight decode
(e.g. precomputed shared-memory dequant tables), which is a follow-up.

## Phase 5b (part 1) — IQ3_S GPU kernel + routed-expert audit

**Audit (`build/ref/shard1.json.tensors`).** Of the 40 routed layers, **17 have all three
projections IQ3_S** (gate+up+down), 14 are partial-IQ3_S (mostly `down`-only; `blk.35`
is gate+up only), 9 have no IQ3_S. Per-expert size (110 B / 256 wts) is **0.4297 MiB
per projection, 1.289 MiB** for a full 3-projection expert. The `rco-allocation.txt`
manifest is a per-tensor type allocation, not a router-frequency trace, so a hot-expert
pin order needs a runtime trace.

**New kernel `qwen4_gemv_gguf_iq3_s`** (`csrc/gguf_sm61.cu`): consumes untouched IQ3_S
blocks (`d | qs[64] | qh[8] | signs[32] | scales[4]` = 110 B) + Q8_1 activations. The
512-entry `iq3s_grid` lives in `__device__` memory (`csrc/iq3s_gpu.h`), not
`__constant__`, to avoid the data-dependent-index serialization seen with `k_iq4nl`.
Signs are applied to the Q8_1 activation bytes (`__vsub4` per-4-byte negation) so the
unsigned grid stays the unsigned dp4a operand, matching AVX2 `dot1_iq3_s`.

- `gpu_parity ggufk`: `IQ3_S [512,2048]` and `[2048,512]` both **`cos = 1.0000000`**
  (random weights, `pad=2` non-4-aligned).
- `cuobjdump -res-usage`: **59 regs, 0 spills / 0 local**.
- Isolated bandwidth ~**31 GB/s** — honest note: below the 50-65 target because the
  IQ3_S decode (9-bit index build + grid gather + per-4-byte sign mask + dp4a) is
  decode-ALU-bound on GP107, like the other K/IQ types.

**Not yet wired (remaining Phase 5b).** The static hot-expert VRAM pinning itself — the
`GgufModel` pin slab, `--gguf-pin-mb`, the GPU-pinned-expert path (gate/up→SiLU→q8_1→down
→weighted add) running concurrently with the CPU `avx2` misses, and the closed-loop
cos/pin-MB/tok-s report — was **not landed in this increment**. The kernel above is the
verified prerequisite. Measured ceiling: at `--ctx 4096` the Arena-v2 slab leaves
~1,100–1,200 MiB (≈ 900 full IQ3_S experts), at `--ctx 32768` ~800–900 MiB (≈ 700).

## Phase 5b (part 2) — static hot-expert VRAM pinning (hybrid GPU/CPU MoE)

Wired the prerequisite `qwen4_gemv_gguf_iq3_s` into a static pin slab so a subset
of full-IQ3_S routed experts runs **entirely on the GPU, concurrently with the
6-thread AVX2 CPU misses**.

**What landed**

- `csrc/avx2_moe.c` — `avx2_moe_layer_gguf_n(pool, pkt, n_active, ...)`: evaluates
  only the first `n_active` `(expert_id, weight)` pairs (the caller compacts the
  misses into the packet). `n_active == 0` zeroes `y` and does not wake the pool.
  `avx2_moe_layer_gguf` is now a thin `n_active = 8` wrapper, so `1T == 6T` and all
  existing MoE tests are untouched.
- `csrc/aux_sm61.cu` / `csrc/api.h` — `qwen4_axpy_f32(y, x, w, n)` (`y += w*x`) for
  the per-hit weighted accumulate. `qwen4_axpy_f32` generated cleanly (52 kernels).
- `src/gguf_model.v` — `GgufMoe` pin slab + flat `pin_slot[40*256]i32`; `gguf_moe_pin()`
  (auto budget = free VRAM − 384 MiB, `--gguf-pin-mb 0` disables, `-1`/default auto);
  `--gguf-pin-order <file>` frequency table; `gguf_moe_step(layer, ...)` partitions the
  8 routed ids into GPU hits (`pin_slot >= 0`) and CPU misses, enqueues the GPU hits
  (gate/up → `swiglu_f32` → `quant_q8_1` → down → `axpy`) on the compute stream, then
  runs `avx2_moe_layer_gguf_n(n_cpu)` on the pool **while the GPU works**, and sums
  `sdown + h_y + y_gpu` with two `add_residual`s.
- `--gguf-trace-router <gguf> <ids|@file> <n> <out> [engram] [ctx]` — counts real router
  selections per full-IQ3_S layer during a real forward and writes `layer expert count`.
- `tools/tests/test_gguf.py::test_gguf_moe_pin_parity` — all-IQ3_S synthetic model,
  logits with `--gguf-pin-mb 0` vs pinned; asserts the pin engages and the two agree.

**Hot-expert trace (real IQ3_XXS).** Encoded a 1,122-token mixed prose+code prompt
(`harness/src/tokenizer.ts`), ran it through the real model with pinning off:
**3,779 distinct (layer, expert) pairs, 152,592 selections** over the 17 full layers.
The distribution is strongly skewed — the top 912 experts (the max that fits at
`ctx 4096`) cover **72.3% of full-layer routed calls** (98 of 136 per token), vs ~0%
for the uniform `0..K` fallback. Trace: `build/ref/iq3_router_freq.txt` (generated,
gitignored — regenerate with `--gguf-trace-router`).

**Measured (`ctx 4096`, 24-token profile, same method as the Phase 4b baseline)**

| config | `moe_cpu` ms/tok | `moe_gpu` | tok/s |
| --- | --- | --- | --- |
| `--gguf-pin-mb 0` (CPU only) | 49.1 / 51.8 | 2.8 | 11.2 / 10.9 |
| `--gguf-pin-order …/iq3_router_freq.txt` | 45.3 / 47.5 | 2.8 | 11.7 / 11.4 |

`hc/gdn/qsa/ple/head` are unchanged; `moe_gpu` is unchanged because the pinned GEMVs
run inside the CPU interval and are fully hidden. Pin slab: **912 experts, 1,175.6 MiB**;
peak VRAM **3,650 MiB** (fits under the 384 MiB reserve), `VmSwap: 0 kB`. Greedy token
stream is **identical** to the no-pin run (`126,234,…`), i.e. determinism is preserved.

**Honest scope of the win.** `moe_cpu` drops ~9–11% (≈4–5 ms/token) for ~+4–5% tok/s, not
the 13.3–14.1 tok/s stretch target. Only **17 of 40** layers are full-IQ3_S (pinnable); the
other 23 stay 100% CPU, and at `ctx 4096` the ~1.1–1.2 GiB pin budget caps the slab at ~53
experts/layer. CPU savings are also sublinear: when `n_cpu` shrinks the 6-thread pool's
per-layer fixed cost dominates. Bigger wins need either a larger VRAM budget (lower ctx /
smaller reserve), pinning partial-IQ3_S layers (needs per-projection mixed-type experts on
GPU), or a Q8_K-activation GPU IQ3_S kernel to remove the Q8_1↔Q8_K re-quant drift (the
only reason the synthetic pin-vs-CPU parity is ~0.9999 rather than bit-identical).

**Gates.** `test_gguf.py` 17/17 (incl. the new pin parity), `make gate0` 158 passed,
`make driver` G1.1 clean, `./build/gpu_parity all` PASS, `.q4e` `make determinism`
bit-identical. `.q4e` paths, `conftest.py`, and the 24-symbol `libcuda` surface untouched.

## Phase 5c — quality/perplexity A/B vs `qwen4_core.q4e`

Both engines run the identical Engram (`qwen4_engram.bin`) and tokenizer, greedy,
sequentially (never concurrently; `sync` + `MemAvailable ≥ 18 GiB` before each
`.q4e` boot). The GGUF engine auto-pins 912 hot IQ3_S experts.

### Teacher-forced NLL / PPL (512 tokens/domain, 3 domains)

| domain | NLL g | NLL q4e | PPL IQ3_XXS | PPL .q4e | Δ PPL |
| --- | ---: | ---: | ---: | ---: | ---: |
| prose | 1.4965 | 1.7016 | 4.466 | 5.483 | **−18.5%** |
| code | 0.2834 | 0.2947 | 1.328 | 1.343 | −1.1% |
| math | 0.6872 | 0.7751 | 1.988 | 2.171 | −8.4% |
| **overall** | **0.8224** | **0.9238** | **2.276** | **2.519** | **−9.65%** |

Top-1 accuracy 77.4% (IQ3_XXS) vs 76.5% (.q4e); cross-model top-1 agreement 85.5%.
The 5 largest per-token |ΔNLL| are all early/low-context or rare-token positions
(e.g. math pos 413 → target 888: 5.18 vs 13.75), where the two quantizations
disagree most.

### Automatically graded hard-task battery (8 prompts, `--serve`, `RESET` between)

| task | IQ3_XXS | .q4e |
| --- | --- | --- |
| 1 TTLLRUCache (10 API unit tests) | pass | pass |
| 2 fix interval-merge + Dijkstra (unit tests) | pass | pass |
| 3 branchless C `utf8_decode` (gcc -Wall -Wextra -Werror + unit tests) | **fail** | **fail** |
| 4 pipe-fill clock time (2:00 PM) | pass | pass |
| 5 CRT (n=808) | pass | pass |
| 6 knights/knaves (unique assignment) | pass | pass |
| 7 strict JSON schema | pass | pass |
| 8 2k-context 3-fact synthesis (116) | pass | pass |
| **score** | **7/8** | **7/8** |

Task 3 fails for both: IQ3_XXS compiles cleanly but rejects valid 2-byte sequences
(continuation-bit bug); .q4e produces complete code but miscomputes the sequence
length for ASCII and trips two cosmetic `-Werror` warnings. (Note: the CRT prompt's
stated "521" is arithmetically wrong — 521≢5 mod 11, ≢2 mod 13; the correct smallest
solution is **808**, which both models produced and the grader checks.)

### Speed & resources (greedy decode, `--gen` / `--gguf-gen`, warm)

| metric | IQ3_XXS (GGUF) | `.q4e` |
| --- | ---: | ---: |
| decode | ~13.2 tok/s | **~24.8 tok/s** |
| peak VRAM | 3650 MiB | 3644 MiB |
| peak host RSS | **2.7 GiB** | 13.3 GiB |
| VmSwap | 0 | 0 |

### Bug found and fixed during the A/B

Both `--serve` loops consumed the first post-prompt token before emitting it, so
every interactive reply lost its first token (e.g. the opening `[` of JSON or the
opening code fence). Fixed in `gen_streamed` and the GGUF serve loop to emit the
first predicted token while keeping `pos`/token counts identical (`--gen`, the
oracle and `make determinism` are untouched; all serve tests stay green). The same
off-by-one was fixed in `--gguf-gen` and `--gguf-profile`, so every GGUF generation
path now emits the true first token `g0` (`.q4e --gen` stays oracle-compatible).
`test_serve_emits_first_token` locks in that `--gguf-serve` and `--gguf-gen` agree
on the full token stream.

### Verdict

IQ3_XXS is a **meaningful quality upgrade** over `.q4e` (−9.65% overall PPL, −18.5%
on prose) at **~5× lower host RSS** (2.7 vs 13.3 GiB), with equal VRAM and an equal
7/8 hard-task score — but it decodes **~1.9× slower** (13 vs 25 tok/s), because the
IQ3_S AVX2 routed-expert path and the fewer pinnable (full-IQ3_S) layers cost more
than `.q4e`'s Q3_K + wider pinning. **Keep both:** `.q4e` remains the fast path,
IQ3_XXS the quality / low-RAM path.
