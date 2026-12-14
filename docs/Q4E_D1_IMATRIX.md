# D1 — Imatrix Linear RCO for `.q4e v2` (implementation plan)

Goal: close part of the `.q4e v1` → GGUF PPL gap (`2.519 → 2.276`, `+0.243`) by
choosing **activation-weighted** quantization scales for the existing `Q3_K`
(routed) and `Q4_0` (dense) blocks, **without** changing the binary layout or
any runtime kernel — decode must stay at `27.2 tok/s`, `gpu_parity cos=1.0`,
`make determinism` bit-identical.

This document is the plan only; no `src/`/`csrc/` changes yet.

## Status (preflight result)

- **Source is reachable and shape-aligned.** `tools/repack.py --check-hf
  Qwen/Qwen4-35B-A3B-FP8` succeeds: 33 shards, 64,361 tensors, **unfused**
  experts, `128x128` FP8 `weight_scale_inv`, 30,848 `F8_E4M3` tensors, PLE
  engram scale (`BF16`, shape `[1]`) in shard 1. No `FAIL`. Weights are **not**
  on disk — it is a 60.16 GB streaming download.
- **Disk is sufficient after one cleanup.** Clearing only
  `build/tmp/pytest-of-john` (+4.1 GiB) brought `/home` to **23 GiB free**. A
  **core-only** streaming pack is `14.39 GiB` output + `≤1.82 GiB` (one shard in
  flight) = `16.2 GiB`, leaving `+6.8 GiB` margin.
- **`$QWEN4_HOME` stays intact.** The working
  `Qwen4-…-IQ3_XXS-00001-of-00002.gguf`, `qwen4_core.q4e`, and
  `qwen4_engram.bin` are **not touched**; v2 **reuses** the existing engram (the
  engram table is not part of the `Q3_K`/`Q4_0` story and is already `Q4_0`).
- **v1 packer is pure RTN.** `q4format.quantize`: `d = mx / -8`, `codes =
  round(x/d)+8`. `q3kformat.quantize`: per-16 `dl = max|x|/4`, fp16 super-scale
  with 6-bit multiplier, `q = clamp(round(x/dl), -4, 3)`. Neither uses
  activation statistics. D1 replaces only the **scale choice** (and therefore
  the codes) — the block size, section offsets, and header are unchanged.

Byte map of `qwen4_core.q4e` (14.39 GiB): routed **Q3_K = 13.20 GiB (89.6 %)**;
dense `Q4_0` = 918 MiB; `lmhead` 273 MiB; `embed` 273 MiB; `shared` 68 MiB.

## 1. Batched-prefill imatrix collector

Collect input second moments `I_j = Σ_t x_f32[t, j]²` over a balanced corpus,
using the engine's existing **layer-major batched prefill** (`prefill_chunk` →
`pf_hc_*/pf_gdn/pf_qsa/pf_moe`), not the 27 tok/s decode loop.

- **Corpus:** `45 × 512 = 23,040` tokens (`15` prose / `15` code / `15` math),
  freshly authored with **zero overlap** with the 1,536-token PPL eval or the
  8-task battery. At ~37 tok/s batched prefill this is **~10 min**; output is a
  few f64 arrays (~48 MB, see below).
- **Where to accumulate:** at each GEMV/GEMM input, on the **f32 activation
  before the q8_K/q8_1 quantiser** (the value the kernel conceptually consumes),
  add `Σ_t x_t,j²` into host `f64` buffers. Only additive reductions — zero
  allocations in the hot loop, one fixed-size buffer per tensor group.
- **What to record:**
  - **Routed `gate`+`up`:** one `[2048]` per layer (40 × 2048) — the 2048-d MoE
    input is shared by both projections, so a single vector.
  - **Routed `down`:** per-expert `[512]` (40 × 256 × 512 ≈ 41.9 MB) from the
    `silu*up` mid. Because each expert only sees its routed tokens, the
    per-expert moments are sparse; apply a **layer-mean ridge prior**
    `I_down[e] ← (n_e·I_e + λ·n̄·Ī_layer) / (n_e + λ)` (small `λ`, e.g. 64) so
    cold experts don't get a degenerate scale.
  - **`Q4_0` dense / `lm_head` / `shared`:** inputs to `hc_attn`/`hc_mlp`,
    `gdn` qkv/z/b/a (`2048`) and out (`value_dim`), `qsa` q/k/v/idx (`2048`),
    shared gate/up (`2048`) + down (`512`), and the LM-head input (`2048`).
    This group is only `1.23 GiB / 8.5 %` of weights, free during the same pass.
- **Output:** a compact `build/d1/imatrix.npz` (or `.bin`) keyed by tensor name;
  consumed by the offline quantiser. Per-tensor groups are independent, so
  collection can be sharded/rerun without cross-dependency.
- **Caveat:** the collector runs on **v1 weights** (Q3_K/Q4_0), so the moments
  are slightly biased versus the FP8 source. For a *relative* importance
  weighting this is acceptable and is what `llama-imatrix` effectively does on a
  quantised model.

## 2. Weighted quantiser math (`tools/q3kformat.py`, `tools/q4format.py`)

New functions alongside the RTN ones, e.g. `quantize_weighted(x, I)` and
`quantize_q3k_weighted(x, I)`, emitting the **exact same** byte layout (so the
existing decoders validate them byte-for-byte in `test_pack_fp8`/`test_kernels`).
The heavy lifting is a small **C/OpenMP helper** (see below), not NumPy.

**Single-pass full core.** One streaming pass over the 60 GB FP8 shards
quantises **both** groups while each shard is resident:

- routed `Q3_K` experts (89.6 % of weight bytes) — imatrix-weighted;
- `Q4_0` `dense`/`lm_head`/`shared` (8.5 %) — imatrix-weighted in the same pass;
- `embed` — **unweighted MSE-optimal** `Q4_0` (imatrix `I_j` is not meaningful for
  the token embedding rows, so use the plain-MSE scale search, which still beats
  RTN).

No second download; the same shard is packed to core and discarded.

- **Weighted Q4_0 (per 32-weight block):** choose the fp16 scale `d` minimising
  `E(d) = Σ_j I_j · (w_j − d·q_j(d))²`, `q_j(d) = clamp(round(w_j/d), −8, 7)`.
  - Candidate set: `d ∈ { w_signedmax / k }` for `k` in a small neighborhood
    around 8 (e.g. `k = 7.5 … 9.0` in 0.25 steps) — a `make_qx_quants`-style
    search. **Round `d` to fp16 first, recompute codes with the fp16 `d`** so
    `encode(dequant(encode(x))) == encode(x)` stays exact.
  - 1-pass coordinate refinement: try the two neighbouring fp16 scales and keep
    the one with the lower weighted error.
- **Weighted Q3_K (per 256-weight super-block, 16 sub-blocks of 16):** the
  global fp16 `d_all` plus per-sub-block 6-bit multiplier `m_s ∈ [0,31]`,
  `dl_s = d16·m_s`, `q = clamp(round(w/dl_s), −4, 3)`. Choose `d_all` minimising
  `E = Σ_s Σ_{j∈s} I_j·(w_j − dl_s·q_j)²`:
  - For each candidate `d_all`: set `m_s ← clamp(round(max|w_s| / (4·d16)), 0,
    31)`, compute codes + weighted error.
  - Candidate `d_all` range centered on the RTN `dmax/31` (a `make_q3_quants`
    style sweep).
  - 1-pass coordinate: nudge each `m_s` by ±1 and keep the lower-error value.
- **Importance alignment:** `I_j` indexes the **input channel** `j`. For
  `gate`/`up`/dense/`lm_head` the block's 32 (or 256) columns are consecutive
  input channels → `I` is the layer vector. For `down`, each weight row is an
  output channel but the block still spans 32 input columns of the `[512]` mid
  → use the per-expert (ridge-damped) `I_down[e]` broadcast across rows.

### Speed estimate — C/OpenMP upfront (6-core i7-8750H, per full model)

`tools/d1_quant.c` is built once with
`gcc -O3 -march=native -fopenmp -shared -fPIC -o build/libd1_quant.so
tools/d1_quant.c` and loaded through `ctypes`. It does the per-block weighted
scale search + 1-pass coordinate refinement with fp16-rounded scales and emits
raw `Q4_0`/`Q3_K` block bytes in the exact v1 layout.

| step | measured (this host, 12 HW threads) |
|---|---|
| dequant FP8 → f32 (streamed) | I/O bound, shared |
| `Q4_0` weighted (~2.85 B params, 89 M blocks) | ~0.8 min |
| `Q3_K` weighted (~32.2 B params, 126 M super-blocks) | ~14 min |
| **quant math total** | **~15 min** |
| download 60 GB + write 14.39 GiB | network-bound, dominant |

Measured `tools/tests/test_d1_quant.py::test_q3k_throughput`: ~38 M params/s,
so 32.2 B routed params ≈ 14 min (the 19-candidate ±coordinate search is the
cost, not I/O). This is above the initial 2–4 min guess but still small next to
the 60 GB download; trimming `Q3_GRID` to ~9 candidates roughly halves it at a
small quality cost if that trade is wanted. NumPy is used **only** as the test
reference (it byte-matches the C helper on the same grids).

## 3. `--core-only` streaming flag for `tools/repack.py`

`pack_hf` currently pre-truncates and writes **both** `qwen4_core.q4e` and
`qwen4_engram.bin` (the latter is `10.73 GiB`). For v2 we must not do that.

- Add `--core-only` (alias `--skip-engram`): open/truncate/write **only** the
  core; skip every PLE `ngram_embedding.*` tensor during packing; never create a
  second engram file. Saves `10.73 GiB` write and the pre-truncate footprint.
- **Fresh output dir:** `--out build/d1` (its own `.pack_progress.json`; the
  one in `$QWEN4_HOME` lists all 33 shards "done" and would resume-skip
  everything). Download each shard on demand and **delete after packing**
  (`--keep-shards` off) to bound peak disk to `14.39 + ≤1.82 GiB`.
- After packing, the artifact is `build/d1/qwen4_core.q4e`; copy to
  `$QWEN4_HOME/qwen4_core_v2.q4e` (a build step, not this preflight). Runtime
  selects it with the existing `--core <path>`; the engram stays v1's.

## Validation (after implementation)

1. **Structural:** `tools/repack.py --verify build/d1` and the byte-exact
   round-trip tests (`test_pack_fp8`, `test_kernels`) on a tiny weighted fixture.
2. **Speed unchanged:** `./build/gpu_parity all` (`cos=1.0`), `make determinism`
   bit-identical, `--gen` decode at **27.2 tok/s**.
3. **Quality:** `--eval-nll` 1,536-token PPL (prose/code/math) v2 vs v1 —
   target: close a measurable part of `+0.243`; plus the 8-task hard battery.

## PPL-gap caveat (scope boundary)

The `+0.243` gap has two parts: **(1)** routed `Q3_K` RTN vs the GGUF's
IQ3_S/IQ2 codebooks (89.6 % of bytes — **D1's target**), and **(2)** `Q4_0`
`lm_head`/`embed`/dense vs the GGUF's `Q6_K`/`BF16`/`Q8_0` (10.4 % of bytes but
high PPL leverage). D1's weighted linear RCO can meaningfully improve (1) but
**cannot** fix (2) without changing tensor types (new kernels, breaking the
`27.2 tok/s` / zero-kernel-change constraint). So run **routed-only weighted RCO
first** to measure ROI; if the residual gap is the `Q4_0` `lm_head`/`embed`
precision, that is a separate format upgrade, not D1.
