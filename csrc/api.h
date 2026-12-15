/*
 * api.h — the single source of truth for the kernel ABI.
 *
 * Every .cu in this directory includes this header, so nvcc rejects a kernel
 * whose definition drifts from its prototype (wrong arity, wrong pointer depth,
 * a pointer where a float belongs, ...).
 *
 * tools/gen_kernels.py parses the prototypes below and generates
 * src/kernels.v: a KernelTable of cuModuleGetFunction handles plus one launch
 * method per kernel that stages kernelParams in a fixed [N]voidptr stack array.
 * Adding or changing a kernel means editing exactly this file and re-running
 * `make kernels`; the Python gate fails if src/kernels.v is stale.
 *
 * Type mapping used by the generator (keep prototypes in this vocabulary):
 *   <anything> *        -> u64   (a CUdeviceptr; never a host pointer)
 *   int                 -> i32
 *   unsigned            -> u32
 *   float               -> f32
 * By-value structs are deliberately unsupported: cuLaunchKernel takes an array
 * of pointers, and a struct copy would need an owner the ABI does not define.
 *
 * QSA note: qwen4_qsa_append_kv applies partial RoPE to dims [0, rope_dims)
 * (rope_dims = 64 = 0.25 * head_dim) and qwen4_qsa_indexer_append applies it to
 * the pooled group key. q_norm/k_norm are NOT yet in this ABI; they land with
 * the QSA prep kernel, before model.v binds these wrappers.
 */

#ifndef QWEN4_API_H
#define QWEN4_API_H

#include <stdint.h>

#include "moe_packet.cuh"

#ifdef __cplusplus
#define QW4_KERNEL extern "C" __global__
#else
#error "api.h declares __global__ kernels and is CUDA C++ only"
#endif

/* ---- dense GEMV (Q4_0 weights x Q8_1 activations) ---------------------- */

QW4_KERNEL void qwen4_gemv_q4_0(const uint8_t *w, const int8_t *q8,
                                const float *d8, int n_in, int n_out,
                                float *y);

/* ---- HyperConnection low-rank mix -------------------------------------- */

QW4_KERNEL void qwen4_hc_down(const uint8_t *w, const int8_t *q8,
                              const float *d8, int n_in, int n_out,
                              float *bn);

QW4_KERNEL void qwen4_hc_up(const uint8_t *w, const int8_t *q8,
                            const float *d8, int n_in, int n_out,
                            float *y);

QW4_KERNEL void qwen4_hc_reduce(const float *u, const float *xn,
                                float *mixed, int d, int streams);

// B1: fused decode-path HC glue. Same arithmetic and fp32 order as the kernels
// they replace, so logits are unchanged.
//
// qwen4_hc_down_inj: qwen4_hc_down + qwen4_hc_inject in one launch (they share
// the Q8_1 activations); grid = ceil(n_out/32) + streams blocks.
QW4_KERNEL void qwen4_hc_down_inj(const uint8_t *w_down, const uint8_t *w_inj,
                                  const int8_t *q8, const float *d8,
                                  int n_in, int n_out, float *bn, float *inj,
                                  int streams);

// qwen4_hc_reduce_quant: mixed = mean_s u[s]*xn[s] plus Q8_1 of mixed, so the
// consumer (GDN/QSA/LM-head GEMV) can skip its own quantise kernel.
QW4_KERNEL void qwen4_hc_reduce_quant(const float *u, const float *xn,
                                      float *mixed, int8_t *q, float *dq,
                                      float *sq, int n, int streams);

QW4_KERNEL void qwen4_hc_inject(const uint8_t *w, const int8_t *q8,
                                const float *d8, float *inj, int n,
                                int streams);

QW4_KERNEL void qwen4_hc_post(float *h, const float *inj, const float *y,
                              int d);

// Fused GGUF HC glue (Phase 7b). Each replaces a chain of memory-bound kernels
// with the same arithmetic, in the same fp32 order, so results are unchanged.
//
// qwen4_hc_norm_quant: grouped RMSNorm -> xn, then Q8_1 quantise xn. One CTA per
// group; the group's 32-element blocks are quantised by threads 0..group/32.
QW4_KERNEL void qwen4_hc_norm_quant(const float *x, const float *w, float *y,
                                    int8_t *q, float *d, float *s,
                                    int n_groups, int group, float eps);

// qwen4_hc_down_split: inj[s] = 2*sigmoid(down[low+s]*inv), down[i] =
// silu(down[i]*inv) for i < low, then Q8_1 quantise down[0..low).
QW4_KERNEL void qwen4_hc_down_split(float *down, float *inj, int8_t *q,
                                    float *d, float *s, int low, int streams,
                                    float inv);

// qwen4_hc_sig_reduce: mixed[j] = mean_s sigmoid(u[s,j]) * xn[s,j] (fuses
// qwen4_sigmoid_scale(1,1) + qwen4_hc_reduce).
QW4_KERNEL void qwen4_hc_sig_reduce(const float *u, const float *xn,
                                    float *mixed, int d, int streams);

/* ---- router: Q8_1 + 256-way scorer -> top-8 -> MoeDispatchPacket -------- */

// Stage 1: quantise x to Q8_1, publish it in the packet and score all 256
// experts from the SoA Q8_0 router weights. grid.x = 8, block = 256.
QW4_KERNEL void qwen4_router_score(const float *x, const uint8_t *w_router,
                                  float *logits, MoeDispatchPacket *pkt);

// Stage 2: top-8 + norm_topk_prob softmax over the 256 scores. grid = 1.
QW4_KERNEL void qwen4_router_top8(const float *logits, MoeDispatchPacket *pkt);

/* ---- QSA (sparse attention) -------------------------------------------- */

// (1 + w) RMSNorm per head, then HF rotate_half over the first `rot` dims:
// dims d and d + rot/2 pair, so `cos`/`sin` hold rot/2 entries. Used for the
// attention q (16 x 256, rot 64), attention k (2 x 256, rot 64) and the
// indexer q (4 x 128, rot 64). In-place x == y is safe.
QW4_KERNEL void qwen4_head_norm_rope_f32(const float *x, const float *w,
                                         const float *cos, const float *sin,
                                         float *y, int n_heads, int head_dim,
                                         int rot, float eps);

// Batched prefill variant: one (head, token) block; `rope` holds 128 f32 per
// token (cos/sin at pos and group start). grid=(n_heads, n_tok).
QW4_KERNEL void qwen4_head_norm_rope_batch(const float *x, const float *w,
                                           const float *rope, float *y,
                                           int n_heads, int head_dim, int rot,
                                           float eps, int n_tok, int x_stride,
                                           int y_stride);

// Store one token's already normed+roped K and raw V. The cache is laid out
// [ctx][H_KV][head_dim]; grid.x picks the KV head.
QW4_KERNEL void qwen4_qsa_append_kv(float *k_cache, float *v_cache,
                                    const float *k_new, const float *v_new,
                                    int pos);

// Batched GPU-side Q8_0 KV append for prefill. grid=(bn, QSA_HKV), block=256;
// one warp per 32-dim Q8_0 block, byte-exact vs the CPU quantiser.
QW4_KERNEL void qwen4_qsa_kv_append_q8_batch(const float *k_new,
                                             const float *v_new,
                                             uint8_t *k_cache,
                                             uint8_t *v_cache,
                                             int pos0, int bn);

// Accumulate one token's indexer k into the rolling sum; when the group
// completes (pos % ratio == ratio-1): mean-pool -> (1+w) RMSNorm -> RoPE at the
// group's first position. `cos`/`sin` must be indexed at that first position
// (pos - ratio + 1) and hold rot/2 entries.
QW4_KERNEL void qwen4_qsa_indexer_append(float *idx_cache, float *roll_sum,
                                         const float *k_tok,
                                         const float *k_norm_w,
                                         const float *cos, const float *sin,
                                         float eps, int pos, int rot);

QW4_KERNEL void qwen4_qsa_index(const float *q_idx, const float *idx_cache,
                                int n_valid, int bypass, float *scores,
                                uint16_t *active_groups, int *n_active);

// B6a batched indexer for prefill micro-chunks: one warp per query token,
// 32 key groups per CTA in shared K; bit-exact score order vs qwen4_qsa_index.
QW4_KERNEL void qwen4_qsa_index_score_batch(const float *q_idx,
                                            const float *idx_cache,
                                            float *scores, int bn, int q_stride,
                                            int pos0, int ngroups_max,
                                            int stride_g);
QW4_KERNEL void qwen4_qsa_topk512_batch(const float *scores,
                                        uint16_t *active_groups,
                                        int *n_active, int pos0, int stride_g);

QW4_KERNEL void qwen4_qsa_attend_q8(const float *q, const uint8_t *k,
                                    const uint8_t *v, const uint16_t *active,
                                    int n_active, int tail_from, int n_tail,
                                    float *pO, float *pm, float *pl);

QW4_KERNEL void qwen4_qsa_attend_q4(const float *q, const uint8_t *k,
                                    const uint8_t *v, const uint16_t *active,
                                    int n_active, int tail_from, int n_tail,
                                    float *pO, float *pm, float *pl);

QW4_KERNEL void qwen4_qsa_attend_q8_dev(const float *q, const uint8_t *k,
                                        const uint8_t *v, const uint16_t *active,
                                        const int *n_active_dev, int tail_from,
                                        int n_tail, float *pO, float *pm, float *pl);
QW4_KERNEL void qwen4_qsa_attend_q4_dev(const float *q, const uint8_t *k,
                                        const uint8_t *v, const uint16_t *active,
                                        const int *n_active_dev, int tail_from,
                                        int n_tail, float *pO, float *pm, float *pl);

// B6b batched Q8_0 sparse attention for prefill micro-chunks. grid=(2, n_splits,
// bn), block=256; 16 attended tokens staged per barrier, warp-per-q-head.
QW4_KERNEL void qwen4_qsa_attend_q8_batch(const float *q, int q_stride,
                                          const uint8_t *k_cache,
                                          const uint8_t *v_cache,
                                          const uint16_t *active_groups,
                                          const int *n_active_dev,
                                          int pos0, int bn, int n_splits,
                                          float *part_o, float *part_m,
                                          float *part_l);

QW4_KERNEL void qwen4_qsa_reduce_gate(const float *pO, const float *pm,
                                      const float *pl, const float *gate,
                                      float *y);

// Batched split merge + sigmoid gate; grid=(qsa_hq, bn), block=256.
QW4_KERNEL void qwen4_qsa_reduce_gate_batch(const float *part_o,
                                            const float *part_m,
                                            const float *part_l,
                                            const float *gate, float *y,
                                            int q_stride, int n_splits,
                                            int bn);

/* ---- PLE (per-layer embedding) ----------------------------------------- */

// gated[s][j] = sigmoid(signed_sqrt(|key[s] . query[s]| / sqrt(d))) * value[j]
QW4_KERNEL void qwen4_ple_gate(const float *key, const float *query,
                               const float *value, float *gated, int d);

// Depthwise causal conv, kernel 4, dilation 3, silu. `state` is 9 per channel.
QW4_KERNEL void qwen4_ple_conv(const float *x, const float *w, float *state,
                               float *y, int channels);

/* ---- Gated DeltaNet ---------------------------------------------------- */

QW4_KERNEL void qwen4_gdn_step(float *S, const float *q, const float *k,
                               const float *v, const float *decay,
                               const float *beta, const float *z,
                               const float *norm_w, float *y, float eps);

// GGUF tiled V-order: v-head hv pairs with q/k-head hv % 16 (not hv >> 1).
QW4_KERNEL void qwen4_gdn_step_tiled(float *S, const float *q, const float *k,
                                     const float *v, const float *decay,
                                     const float *beta, const float *z,
                                     const float *norm_w, float *y, float eps);

QW4_KERNEL void qwen4_gdn_l2norm(float *q, float *k, int n_heads,
                                 int head_dim, float eps);

QW4_KERNEL void qwen4_gdn_gates(const float *a, const float *b,
                                const float *a_log, const float *dt_bias,
                                float *decay, float *beta, int n);

QW4_KERNEL void qwen4_conv_step(float *ring, const float *w, const float *x,
                                float *y, int nch, int k);

/* ---- batched prefill (multi-token) ------------------------------------- */

// y[t][o] = x_q8_1[t] . W[o]. Weights are GPU Q4_0 SoA. PF_M_TILE tokens/warp.
// grid = (ceil(n_out / warps_per_block), ceil(n_tok / PF_M_TILE)), block = 256.
QW4_KERNEL void qwen4_gemm_q4_0_soa(const uint8_t *w, const int8_t *q8,
                                   const float *d8, int n_tok, int n_in,
                                   int n_out, float *y);

// B7.2 2D register-tiled Q4_0 MMQ. BN=64, BM=32, BK=32, block=128;
// grid = (ceil(n_out/64), ceil(n_tok/32)).
QW4_KERNEL void qwen4_gemm_q4_0_soa_2d(const uint8_t *w, const int8_t *q8,
                                      const float *d8, int n_tok, int n_in,
                                      int n_out, float *y);

// fp32[t][n_in] -> block_q8_K[t][n_in/256]. grid = (n_in/256, n_tok).
QW4_KERNEL void qwen4_quant_q8k_batch(const float *x, uint8_t *out,
                                     int n_tok, int n_in);

// Q8_K from the Q8_1 dispatch packet (same quantisation the decode path uses).
QW4_KERNEL void qwen4_quant_q8k_from_pkt(const uint8_t *pkts, uint8_t *out,
                                        int n_tok, int n_in);

// Batched Q8_1 for the batched Q4_0 gemms. grid = (ceil(nb/256), n_tok).
QW4_KERNEL void qwen4_quant_q8_1_batch(const float *x, int8_t *q, float *d,
                                      int n_tok, int n);

// y[t] *= sigmoid(w . x_t) for the shared expert. grid = n_tok blocks.
QW4_KERNEL void qwen4_shared_expert_gate_batch(const uint8_t *w,
                                              const int8_t *q8,
                                              const float *d8, float *y,
                                              int n_tok, int n);

// Q3_K batched matmul. in_idx gathers activation rows (NULL == identity).
// scatter=0: y[t*n_out+r]=acc;  scatter=1: y[out_idx[t]*n_out+r]+=out_w[t]*acc.
QW4_KERNEL void qwen4_gemm_q3k(const uint8_t *w, const uint8_t *xq8k,
                              const int *in_idx, const int *out_idx,
                              const float *out_w, int n_tok, int n_in,
                              int n_out, float *y, int scatter);

// B7.2 2D register-tiled Q3_K MMQ. BN=64, BM=32, BK=32, block=128;
// grid = (ceil(n_out/64), ceil(n_tok/32)). Used for M > 8.
QW4_KERNEL void qwen4_gemm_q3k_2d(const uint8_t *w, const uint8_t *xq8k,
                                  const int *in_idx, const int *out_idx,
                                  const float *out_w, int n_tok, int n_in,
                                  int n_out, float *y, int scatter);

// mid[t][j] = silu(g)*u then Q8_K. grid = (n_ff/256, n_tok).
QW4_KERNEL void qwen4_swiglu_quant_q8k(const float *g, const float *u,
                                      uint8_t *out, int n_tok, int n_ff);

// Batted routed-expert decode kernels. All take a tiny device `meta` packet
// ([0]=kk, [1]=use_delta, [2..9]=slot ids, [10..17]=weights as f32 bits) and use
// fixed 8-slot grids with `slot >= kk` early exit, so the launch shape never
// depends on the routing and a CUDA graph can capture it unchanged.
//
// qwen4_moe_gate_up: one Q3_K GEMV per (slot, gate/up) in a single launch.
// grid = (ceil(n_out/8), 8, 2), block = 256. gu = [2][8][n_out].
QW4_KERNEL void qwen4_moe_gate_up(const uint8_t *w_pool, const int *meta,
                                 const uint8_t *xq8k, float *gu, int n_in,
                                 int n_out, int expert_stride, int gu_off);

// qwen4_moe_swiglu_quant: silu(gate)*up -> block_q8_K for every active slot.
// grid = (n_ff/256, 8), block = 256. mid = [8][n_ff/256][292 B].
QW4_KERNEL void qwen4_moe_swiglu_quant(const float *gu, uint8_t *mid,
                                      const int *meta, int n_ff);

// qwen4_moe_combine: g = sum_j w[j]*ys[j]; out = y_shared + (y_delta + g)
// (or y_shared + g when use_delta == 0) -- the exact fp32 order of the old
// zero + kk scatter-accumulates + add_residual chain.
QW4_KERNEL void qwen4_moe_combine(const float *y_shared, const float *y_delta,
                                 const float *ys, const int *meta,
                                 float *out, int n);

// b-step Gated DeltaNet; S[hv][v][k] read/written once per chunk.
QW4_KERNEL void qwen4_gdn_step_batch(float *S, const float *q, const float *k,
                                    const float *v, const float *decay,
                                    const float *beta, const float *z,
                                    const float *norm_w, float *y, int b,
                                    float eps);

/* ---- GGUF AoS block GEMVs (Phase 2a) ----------------------------------- */
// Untouched on-disk GGUF block layouts against Q8_1 activations (q8/d8, and s8
// = d8*sum(q8) for the K-quants' min term). Same geometry as qwen4_gemv_q4_0:
// block = 256, 4 rows/warp, grid.x = ceil(n_out / 32).
QW4_KERNEL void qwen4_gemv_gguf_q8_0(const uint8_t *w, const int8_t *q8,
                                     const float *d8, int n_in, int n_out,
                                     float *y);
// Small-n_out / long-K shape (e.g. hc_*_down_inject [8192,260]): one row per
// warp, 4 rows per 128-thread CTA, grid.x = ceil(n_out / 4).
QW4_KERNEL void qwen4_gemv_gguf_q8_0_wide(const uint8_t *w, const int8_t *q8,
                                         const float *d8, int n_in, int n_out,
                                         float *y);
QW4_KERNEL void qwen4_gemv_gguf_q4_k(const uint8_t *w, const int8_t *q8,
                                     const float *d8, const float *s8,
                                     int n_in, int n_out, float *y);
QW4_KERNEL void qwen4_gemv_gguf_q5_k(const uint8_t *w, const int8_t *q8,
                                     const float *d8, const float *s8,
                                     int n_in, int n_out, float *y);
QW4_KERNEL void qwen4_gemv_gguf_q6_k(const uint8_t *w, const int8_t *q8,
                                     const float *d8, int n_in, int n_out,
                                     float *y);
QW4_KERNEL void qwen4_gemv_gguf_iq4_xs(const uint8_t *w, const int8_t *q8,
                                       const float *d8, int n_in, int n_out,
                                       float *y);
QW4_KERNEL void qwen4_gemv_gguf_iq3_s(const uint8_t *w, const int8_t *q8,
                                      const float *d8, int n_in, int n_out,
                                      float *y);
QW4_KERNEL void qwen4_gemv_gguf_f32(const float *w, const float *x, int n_in,
                                    int n_out, float *y);
QW4_KERNEL void qwen4_gemv_gguf_bf16(const uint16_t *w, const float *x,
                                     int n_in, int n_out, float *y);

// Split a fused per-head [q(HD) | gate(HD)] projection into contiguous q/gate.
QW4_KERNEL void qwen4_qsa_deinterleave_qg(const float *x, float *q, float *gate,
                                          int n_heads, int head_dim);

/* ---- activations / plumbing -------------------------------------------- */

QW4_KERNEL void qwen4_quant_q8_1(const float *x, int8_t *q, float *d,
                                 float *s, int n);

QW4_KERNEL void qwen4_rmsnorm_f32(const float *x, const float *w, float *y,
                                  int n, float eps);

QW4_KERNEL void qwen4_rmsnorm_grouped_f32(const float *x, const float *w,
                                          float *y, int n_groups, int group,
                                          float eps);

QW4_KERNEL void qwen4_shared_expert_gate(const uint8_t *w, const int8_t *q8,
                                         const float *d8, float *y, int n);

// y[i] *= sigmoid(w . x) for FP32 weights (GGUF ffn_gate_inp_shexp).
QW4_KERNEL void qwen4_shared_expert_gate_f32(const float *w, const float *x,
                                             float *y, int n);

QW4_KERNEL void qwen4_add_residual(const float *a, const float *b, float *y,
                                   int n);

// y += w * x (GPU-pinned expert weighted accumulate).
QW4_KERNEL void qwen4_axpy_f32(float *y, const float *x, float w, int n);

QW4_KERNEL void qwen4_swiglu_f32(const float *g, const float *u, float *y,
                                 int n);

// B1: silu(g)*u plus Q8_1 of the result (was qwen4_swiglu_f32 +
// qwen4_quant_q8_1). One CTA handles the whole d_ff row through shared memory.
QW4_KERNEL void qwen4_swiglu_quant_q8_1(const float *g, const float *u,
                                        float *y, int8_t *q, float *dq,
                                        float *sq, int n);

// y = silu(x * scale); y = out_scale * sigmoid(x * in_scale). GGUF HC post-ops.
QW4_KERNEL void qwen4_silu_scale(const float *x, float *y, int n, float scale);
QW4_KERNEL void qwen4_sigmoid_scale(const float *x, float *y, int n,
                                    float in_scale, float out_scale);

QW4_KERNEL void qwen4_argmax_f32(const float *x, int *out, int n);

// y[0..n) = 0 (used to clear the GPU MoE scatter accumulator).
QW4_KERNEL void qwen4_zero_f32(float *y, int n);

/* Read-only streaming ceiling for G1.2: xor-accumullates uint4 words so the
 * loads cannot be elided; the store is data-dependent and never taken. */
QW4_KERNEL void qwen4_stream_bw(const void *p, int n4, unsigned *sink);

/* ---- B6c prefill micro-chunk batching ---------------------------------- */

// HyperConnection batch variants (bit-identical to the per-token kernels).
QW4_KERNEL void qwen4_hc_norm_quant_batch(const float *x, const float *w,
                                          float *y, int8_t *q, float *d,
                                          int n_tok, int n_groups, int group,
                                          float eps);
QW4_KERNEL void qwen4_hc_down_batch(const uint8_t *w, const int8_t *q8,
                                    const float *d8, int n_in, int n_out,
                                    int n_tok, float *bn);
QW4_KERNEL void qwen4_hc_inject_batch(const uint8_t *w, const int8_t *q8,
                                      const float *d8, float *inj, int n,
                                      int streams, int n_tok);
QW4_KERNEL void qwen4_hc_up_batch(const uint8_t *w, const int8_t *q8,
                                  const float *d8, int n_in, int n_out,
                                  int n_tok, float *y);
QW4_KERNEL void qwen4_hc_reduce_batch(const float *u, const float *xn,
                                      float *mixed, int d, int streams,
                                      int n_tok);
QW4_KERNEL void qwen4_hc_post_batch(float *h, const float *inj,
                                    const float *y, int d, int streams,
                                    int n_tok);

/* ---- B8b fused/weight-reused HyperConnection prefill ---------------- */

// hc_post + next 4-stream RMSNorm + Q8_1 quant in one pass over H.
QW4_KERNEL void qwen4_hc_post_norm_quant_batch(float *h, const float *inj,
                                               const float *y, const float *w,
                                               float *xn, int8_t *q, float *d,
                                               int n_tok, int n_groups,
                                               int group, float eps);
// Weight-reused hc_down partial sums (8 decode-lane residue classes).
// grid=(ceil(n_out/64), ceil(n_tok/32), 8), block=128.
QW4_KERNEL void qwen4_hc_down_2d(const uint8_t *w, const int8_t *q8,
                                 const float *d8, int n_in, int n_out,
                                 int n_tok, float *part);
// Tree-reduce the 8 residue partials, silu, then Q8_1 quantise mid.
// grid=(n_tok), block=256 (n_out <= 256).
QW4_KERNEL void qwen4_hc_down_combine(const float *part, int n_out,
                                      int n_tok, float *mid, int8_t *midq,
                                      float *midd8);
// Weight-reused hc_up (sigmoid). grid=(ceil(n_out/64), ceil(n_tok/32)),
// block=256.
QW4_KERNEL void qwen4_hc_up_2d(const uint8_t *w, const int8_t *q8,
                               const float *d8, int n_in, int n_out,
                               int n_tok, float *y);
// hc_reduce + Q8_1 quant of the mixed 2048 vector. grid=(ceil(d/256), n_tok).
QW4_KERNEL void qwen4_hc_reduce_quant_batch(const float *u, const float *xn,
                                            float *mixed, int8_t *q, float *dq,
                                            int d, int streams, int n_tok);

// GDN batch variants: conv/l2norm/gates + tiled recurrence + norm/gate.
QW4_KERNEL void qwen4_conv_step_batch(float *ring, const float *w,
                                      const float *x, float *y, int n_tok,
                                      int nch, int k);
QW4_KERNEL void qwen4_gdn_l2norm_batch(float *qkv, int keydim, int n_tok,
                                       int qkv_stride, int n_heads,
                                       int head_dim, float eps);
QW4_KERNEL void qwen4_gdn_gates_batch(const float *a, const float *b,
                                      const float *a_log,
                                      const float *dt_bias, float *decay,
                                      float *beta, int n_tok, int n);
QW4_KERNEL void qwen4_gdn_step_batch_v2(float *S, const float *q,
                                        const float *k, const float *v,
                                        int t_stride, const float *decay,
                                        const float *beta, float *out,
                                        int bn);
QW4_KERNEL void qwen4_gdn_norm_gate_batch(float *o, const float *z,
                                          const float *norm_w, int bn,
                                          float eps);

// Router batch variants.
QW4_KERNEL void qwen4_router_quant_pkt_batch(const float *x,
                                             uint8_t *packets, int n_tok);
QW4_KERNEL void qwen4_router_score_batch(const uint8_t *packets,
                                         const uint8_t *w_router,
                                         float *logits, int n_tok);
QW4_KERNEL void qwen4_router_top8_batch(const float *logits,
                                        uint8_t *packets, int n_tok);

// PLE batch variants + generic batched grouped RMSNorm.
QW4_KERNEL void qwen4_rmsnorm_grouped_batch(const float *x, const float *w,
                                            float *y, int n_groups, int group,
                                            float eps, int n_tok,
                                            int x_stride, int y_stride);
QW4_KERNEL void qwen4_ple_gate_batch(const float *key, const float *query,
                                     const float *value, float *gated, int d,
                                     int n_tok, int key_stride, int val_stride);
QW4_KERNEL void qwen4_ple_conv_batch(const float *x, const float *w,
                                     float *state, float *y, int n_tok,
                                     int channels);
QW4_KERNEL void qwen4_ple_unpack_q8_batch(const uint8_t *packets, int8_t *q8,
                                          float *d8, int n_tok, int pkt_bytes,
                                          int n);

#endif /* QWEN4_API_H */
