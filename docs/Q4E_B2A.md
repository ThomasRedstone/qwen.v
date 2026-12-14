# B2a — `.q4e` CUDA graphs (opt-in, default off)

Scope: replay the 30 GDN-layer decode blocks as CUDA graphs to shave per-launch
overhead, and prove (or disprove) the sm_61 graph win *before* touching QSA/RoPE.
Gate: `QWEN4_CUDA_GRAPHS=1` (default `0`). No GGUF changes, no extra VRAM, and
the `.q4e` decode path is byte-identical with the gate off.

## What is captured

Each GDN layer (`l % 4 != 3`) enqueues a fixed, pos-independent, single-stream,
host-sync-free block of **21 launches**:

```
hc_pre(attn) (5) -> gdn (10) -> hc_post (1) -> hc_pre(mlp) (5)
```

Every pointer in that block is arena-stable and each kernel reads whatever the
previous eager stage left in scratch, so the captured DAG never changes and
replaying it is exact. QSA layers stay eager: their RoPE / KV-write / indexer
offsets depend on `pos`, so their launch block is not replay-safe.

- Capture is lazy on the first decode token; every later token replays the graph
  via `cuGraphLaunch`.
- The 8-slot routed-MoE `down` became `qwen4_moe_down_slot` (slot index as a
  kernel argument, early-exit when `slot >= kk`) so the MoE launch shape is
  static. It is bit-identical to the per-expert `qwen4_gemm_q3k` it replaces and
  has 0 spills (`REG:50 STACK:0 SHARED:7168`).

## Driver surface

Added the 7 graph entry points to the closed `libcuda` surface (24 → 31):
`cuStreamBeginCapture`, `cuStreamEndCapture`, `cuGraphInstantiateWithFlags`
(the CUDA 12 macro alias for the flags=0 form of `cuGraphInstantiate_v2`),
`cuGraphLaunch`, `cuGraphUpload`, `cuGraphExecDestroy`, `cuGraphDestroy`.
`make driver` stays libcuda-only (no `libcudart` / `libcublas`).

## Correctness

| gate | result |
|---|---|
| 3 held-out prompts × 64 tokens, graphs on vs off | **bit-identical** |
| default (`=0`) vs pre-B2a | **bit-identical** |
| `make determinism` (`=0` and `=1`) | bit-identical |
| `make driver` G1.1 | libcuda-only, 31-symbol PASS |
| `test_cuda_drv.py` | 7/7 |

## Performance — NEUTRAL on sm_61

A quiet-host A/B was not achievable during bring-up: the host ran at load
2.7–6.9 and the same binary swung 15–27 tok/s with no code change, so a ~2 %
effect is below the noise floor. Best-case (least-interfered) samples: graphs off
**27.24 tok/s**, graphs on **26.96 tok/s**; 160-token interleaved medians off
**19.54** / on **19.70**. No measurable gain either way.

This matches the model: `.q4e` decode is GPU-bound on large GEMVs and the host
already enqueues ahead of the device, so Pascal graph-replay overhead (~5–8 µs
per graph × 30 graphs/token) cancels the per-launch savings it removes.

**Default stays off.** B2b (`d_pos` device scalar + capturing the 10 QSA layers)
is not worth pursuing on this GPU-only-bound workload.
