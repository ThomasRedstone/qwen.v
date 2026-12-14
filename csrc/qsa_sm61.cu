// qsa_sm61.cu — Qwen Sparse Attention for the 10 full-attention layers.
//
// Verified against transformers' modeling_qwen4_moe.py, not inferred:
//   * q_proj is [H_Q][2][head_dim] (q and the sigmoid gate interleaved per head);
//     this kernel takes `q` and `gate` as separate buffers and leaves the split
//     to the repacker, so a wrong guess costs one line.
//   * indexer q/k split BY SIZE: q = 4*128, k = 1*128.
//   * the indexer cache is ONE 128-dim key per *group*: mean-pooled over
//     compress_ratio tokens, then RMSNorm, then RoPE at the group's first
//     position. Incomplete groups accumulate in a rolling sum.
//   * score = sum_h relu(q_h . k_g) / sqrt(128)   (relu per head, sum after)
//   * RoPE is HF rotate_half over the first `rot` dims (rot = 64 = 0.25 * 256
//     even for the 128-dim indexer heads): dim d pairs with d + rot/2, so the
//     `cos`/`sin` arrays hold rot/2 entries. Adjacent-pair rotation is wrong.
//   * The pooled indexer key is mean -> (1 + w) RMSNorm -> RoPE(at group start).
//   * group_budget = 2048 // 4 = 512, and select_compression_indices also appends
//     up to 3 *tail* tokens outside the budget. Those are the most recent causal
//     tokens and dropping them breaks coherence past 2048, not just parity.
//
// GQA is 8:1, so a block loads one KV tile once (2 KiB shared) and reuses it
// across 8 q-heads. grid=(2,8): x picks the q-head group (hence the kv head),
// y is the split-KV index; 16 blocks keep all 5 GP107 SMs fed.

#include "common_sm61.cuh"
#include "api.h"

#define QSA_HEAD_GROUPS 2
#define QSA_HEADS_PER_BLOCK (QWEN4_QSA_HQ / QSA_HEAD_GROUPS) /* 8 */
#define QSA_SPLITS 8
#define QSA_LANES 32
#define QSA_DIMS_PER_LANE (QWEN4_QSA_HEAD_DIM / QSA_LANES) /* 8 */
#define QSA_GROUP_BUDGET (QWEN4_INDEXER_BUDGET / QWEN4_INDEXER_RATIO) /* 512 */

static_assert(QWEN4_QSA_HQ == 16, "q-head count");
static_assert(QWEN4_QSA_HKV == 2, "kv-head count");
static_assert(QWEN4_QSA_HEAD_DIM == 256, "attention head_dim");
static_assert(QWEN4_QSA_HQ / QWEN4_QSA_HKV == QSA_HEADS_PER_BLOCK,
              "one block must cover exactly the q-heads of one kv-head");
static_assert(QWEN4_INDEXER_HEAD_DIM == 128, "indexer head_dim");
static_assert(QWEN4_INDEXER_HEADS == 4, "indexer q-heads");
static_assert(QWEN4_INDEXER_RATIO == 4, "group indexing assumes ratio 4");
static_assert(QWEN4_INDEXER_BUDGET % QWEN4_INDEXER_RATIO == 0, "budget must tile");

// ---------------------------------------------------------------- helpers

// One KV element. Q8_0 blocks are 34 B (fp16 d + 32 i8), Q4_0 blocks 18 B.
template <bool Q4>
__device__ __forceinline__ float kv_at(const uint8_t *base, int elem) {
    const int blk = elem >> 5;
    const int off = elem & 31;
    const uint8_t *b = base + (size_t)blk * (Q4 ? 18 : 34);
    const uint16_t h = (uint16_t)b[0] | ((uint16_t)b[1] << 8);
    const float d = __half2float(__ushort_as_half(h));
    if (!Q4) return d * (float)(int)(int8_t)b[2 + off];
    const int nib = off < 16 ? (b[2 + off] & 0x0F) : (b[2 + off - 16] >> 4);
    return d * (float)(nib - 8);
}

// ------------------------------------------------------------------ prep

// (1 + w) RMSNorm per head, then rotate_half over the first `rot` dims.
// grid.x = one block per head; block = 256. `w` is shared across heads and has
// head_dim entries. In-place (x == y) is safe: x is staged into shared first.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_head_norm_rope_f32(const float *__restrict__ x, const float *__restrict__ w,
                         const float *__restrict__ cos, const float *__restrict__ sin,
                         float *__restrict__ y,
                         int n_heads, int head_dim, int rot, float eps) {
    __shared__ float xn[QWEN4_QSA_HEAD_DIM];
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const float *xh = x + (size_t)h * head_dim;
    float *yh = y + (size_t)h * head_dim;

    float ss = 0.0f;
    for (int i = t; i < head_dim; i += blockDim.x) ss += xh[i] * xh[i];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();

    const float sc = red[0];
    for (int i = t; i < head_dim; i += blockDim.x) xn[i] = xh[i] * sc * (1.0f + w[i]);
    __syncthreads();

    const int half = rot >> 1;
    for (int i = t; i < head_dim; i += blockDim.x) {
        if (i < half) {
            const float a = xn[i], b = xn[i + half];
            yh[i] = a * cos[i] - b * sin[i];
        } else if (i < rot) {
            const int j = i - half;
            yh[i] = xn[i] * cos[j] + xn[j] * sin[j];
        } else {
            yh[i] = xn[i];
        }
    }
}

// Batched (token, head) variant for prefill micro-chunks. `rope` holds 128 f32
// per token: cos_pos[32], sin_pos[32], cos_grp[32], sin_grp[32]. grid=(n_heads,bn).
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_head_norm_rope_batch(const float *__restrict__ x, const float *__restrict__ w,
                           const float *__restrict__ rope, float *__restrict__ y,
                           int n_heads, int head_dim, int rot, float eps,
                           int n_tok, int x_stride, int y_stride) {
    __shared__ float xn[QWEN4_QSA_HEAD_DIM];
    __shared__ float red[32];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_heads || t >= n_tok) return;
    const int tid = threadIdx.x;
    const float *xh = x + (size_t)t * x_stride + (size_t)h * head_dim;
    float *yh = y + (size_t)t * y_stride + (size_t)h * head_dim;
    const float *cos = rope + (size_t)t * 128;
    const float *sin = cos + 32;

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) ss += xh[i] * xh[i];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();

    const float sc = red[0];
    for (int i = tid; i < head_dim; i += blockDim.x) xn[i] = xh[i] * sc * (1.0f + w[i]);
    __syncthreads();

    const int half = rot >> 1;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        if (i < half) {
            const float a = xn[i], b = xn[i + half];
            yh[i] = a * cos[i] - b * sin[i];
        } else if (i < rot) {
            const int j = i - half;
            yh[i] = xn[i] * cos[j] + xn[j] * sin[j];
        } else {
            yh[i] = xn[i];
        }
    }
}

// ------------------------------------------------------------------ append

// One token's K and V. K is already normed and rotated by
// qwen4_head_norm_rope_f32; this kernel only stores. grid.x = KV head.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_append_kv(float *__restrict__ k_cache, float *__restrict__ v_cache,
                    const float *__restrict__ k_new, const float *__restrict__ v_new,
                    int pos) {
    const int hk = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= QWEN4_QSA_HEAD_DIM) return;

    const size_t off = ((size_t)pos * QWEN4_QSA_HKV + hk) * QWEN4_QSA_HEAD_DIM + d;
    const size_t src = (size_t)hk * QWEN4_QSA_HEAD_DIM + d;
    k_cache[off] = k_new[src];
    v_cache[off] = v_new[src];
}

// Batched GPU-side Q8_0 KV append for prefill: one warp per 32-dim Q8_0 block,
// grid=(bn, QSA_HKV), block=256. Matches the CPU quant_kv_q8 bytes exactly
// (amax/127 half scale, nearbyintf, [-127,127] clamp, zero-block special case).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_qsa_kv_append_q8_batch(const float *__restrict__ k_new,
                             const float *__restrict__ v_new,
                             uint8_t *__restrict__ k_cache,
                             uint8_t *__restrict__ v_cache,
                             int pos0, int bn) {
    const int t = blockIdx.x;
    const int hk = blockIdx.y;
    if (t >= bn || hk >= QWEN4_QSA_HKV) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 32-dim block within the 256-dim head
    const int lane = tid & 31;
    const int nb = QWEN4_QSA_HEAD_DIM / 32; /* 8 */
    if (warp >= nb) return;

    const size_t src = (size_t)t * (QWEN4_QSA_HKV * QWEN4_QSA_HEAD_DIM)
                     + (size_t)hk * QWEN4_QSA_HEAD_DIM + (size_t)warp * 32 + lane;
    const float kv = k_new[src];
    const float vv = v_new[src];
    float ak = fabsf(kv), av = fabsf(vv);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, mask));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, mask));
    }

    const size_t base = (size_t)(pos0 + t)
                      * (QWEN4_QSA_HKV * nb * 34)
                      + (size_t)(hk * nb + warp) * 34;
    uint8_t *kb = k_cache + base;
    uint8_t *vb = v_cache + base;

    uint16_t kd = 0, vd = 0;
    int kq = 0, vq = 0;
    if (ak > 0.0f) {
        const __half h = __float2half_rn(ak / 127.0f);
        kd = __half_as_ushort(h);
        float kx = kv;
        // Existing CPU quant_kv_q8 quantises K in place: writing the fp16
        // scale at dst[0..1] overwrites the low 16 bits of src[0] (K block 0,
        // element 0) before it is read. Mirror that byte for bit parity with
        // the decode/CPU KV cache.
        if (hk == 0 && warp == 0 && lane == 0) {
            uint32_t bits = __float_as_uint(kx);
            bits = (bits & 0xffff0000u) | (uint32_t)kd;
            kx = __uint_as_float(bits);
        }
        int q = (int)nearbyintf(kx * (127.0f / ak));
        kq = q > 127 ? 127 : (q < -127 ? -127 : q);
    }
    if (av > 0.0f) {
        const __half h = __float2half_rn(av / 127.0f);
        vd = __half_as_ushort(h);
        int q = (int)nearbyintf(vv * (127.0f / av));
        vq = q > 127 ? 127 : (q < -127 ? -127 : q);
    }
    if (lane == 0) {
        kb[0] = (uint8_t)(kd & 0xff);
        kb[1] = (uint8_t)(kd >> 8);
        vb[0] = (uint8_t)(vd & 0xff);
        vb[1] = (uint8_t)(vd >> 8);
    }
    kb[2 + lane] = (uint8_t)(int8_t)kq;
    vb[2 + lane] = (uint8_t)(int8_t)vq;
}

// Accumulate the current token's indexer k into a per-layer rolling sum; when
// the group completes (pos % ratio == ratio-1) pool -> (1+w) RMSNorm -> RoPE ->
// store. `roll_sum` is [128] per layer and must persist across tokens.
// `cos`/`sin` are at the group's FIRST position and hold rot/2 entries.
// block must be exactly QWEN4_INDEXER_HEAD_DIM (128).
// Headers: 10 QSA layers x 128 x 4 B = 5 KiB of rolling sums.
extern "C" __global__ void __launch_bounds__(128, 2)
qwen4_qsa_indexer_append(float *__restrict__ idx_cache,   // [ngroups][128]
                         float *__restrict__ roll_sum,    // [128], persists
                         const float *__restrict__ k_tok, // [128], this token
                         const float *__restrict__ k_norm_w, // [128], (1+w)
                         const float *__restrict__ cos, const float *__restrict__ sin,
                         float eps, int pos, int rot) {
    const int d = threadIdx.x;
    __shared__ float mean[QWEN4_INDEXER_HEAD_DIM];
    __shared__ float red[32];

    const float acc = roll_sum[d] + k_tok[d];
    roll_sum[d] = acc;

    /* incomplete group: keep accumulating, nothing to write yet */
    if ((pos % QWEN4_INDEXER_RATIO) != QWEN4_INDEXER_RATIO - 1) return;

    mean[d] = acc / (float)QWEN4_INDEXER_RATIO;
    __syncthreads();

    /* (1 + w) RMSNorm, matching Qwen4MoeTextRMSNorm */
    float ss = mean[d] * mean[d];
    ss = warp_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    if (d == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = rsqrtf(s / (float)QWEN4_INDEXER_HEAD_DIM + eps);
    }
    __syncthreads();
    mean[d] = mean[d] * red[0] * (1.0f + k_norm_w[d]);
    __syncthreads();

    /* rotate_half over the first `rot` dims: d pairs with d + rot/2 */
    const int group = pos / QWEN4_INDEXER_RATIO;
    float *dst = idx_cache + (size_t)group * QWEN4_INDEXER_HEAD_DIM;
    const int half = rot >> 1;
    if (d < half) {
        const float a = mean[d], b = mean[d + half];
        dst[d] = a * cos[d] - b * sin[d];
    } else if (d < rot) {
        const int j = d - half;
        dst[d] = mean[d] * cos[j] + mean[j] * sin[j];
    } else {
        dst[d] = mean[d];
    }
    roll_sum[d] = 0.0f; /* ready for the next group */
}

// ------------------------------------------------------------------ index

extern "C" __global__ void __launch_bounds__(256, 1)
qwen4_qsa_index(const float *__restrict__ q_idx,
                const float *__restrict__ idx_cache,
                int n_valid, int bypass,
                float *__restrict__ scores,
                uint16_t *__restrict__ active_groups,
                int *__restrict__ n_active) {
    const int ngroups = n_valid / QWEN4_INDEXER_RATIO;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    for (int g = warp; g < ngroups; g += nwarps) {
        const float *k = idx_cache + (size_t)g * QWEN4_INDEXER_HEAD_DIM;
        float tot = 0.0f;
        for (int h = 0; h < QWEN4_INDEXER_HEADS; ++h) {
            const float *qh = q_idx + (size_t)h * QWEN4_INDEXER_HEAD_DIM;
            float ps = 0.0f;
            for (int d = lane; d < QWEN4_INDEXER_HEAD_DIM; d += QSA_LANES)
                ps += qh[d] * k[d];
            ps = warp_sum(ps);
            tot += ps > 0.0f ? ps : 0.0f; /* relu per head, before the sum */
        }
        if (lane == 0) scores[g] = tot * rsqrtf((float)QWEN4_INDEXER_HEAD_DIM);
    }
    __syncthreads();

    if (bypass || ngroups <= QSA_GROUP_BUDGET) {
        for (int g = threadIdx.x; g < ngroups; g += blockDim.x)
            active_groups[g] = (uint16_t)g;
        if (threadIdx.x == 0) *n_active = ngroups;
        return;
    }

    __shared__ int hist[257];
    for (int i = threadIdx.x; i <= 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();

    for (int g = threadIdx.x; g < ngroups; g += blockDim.x) {
        const unsigned u = __float_as_uint(scores[g]);
        const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        atomicAdd(&hist[key >> 24], 1);
    }
    __syncthreads();

    __shared__ int cutoff_bin;
    if (threadIdx.x == 0) {
        int acc = 0;
        int bin = 255;
        for (; bin > 0; --bin) {
            if (acc + hist[bin] >= QSA_GROUP_BUDGET) break;
            acc += hist[bin];
        }
        cutoff_bin = bin;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int pass = 0; pass < 2 && n < QSA_GROUP_BUDGET; ++pass) {
            for (int g = 0; g < ngroups && n < QSA_GROUP_BUDGET; ++g) {
                const unsigned u = __float_as_uint(scores[g]);
                const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                const int bin = (int)(key >> 24);
                if (pass == 0 ? bin > cutoff_bin : bin == cutoff_bin)
                    active_groups[n++] = (uint16_t)g;
            }
        }
        *n_active = n;
    }
}

// -------------------------------------------------------- batched index (B6a)
//
// Batched over a prefill micro-chunk (bn <= 64 tokens) with one warp per query
// token and 32 key groups staged per CTA in shared memory. Per group it
// reproduces qwen4_qsa_index's exact lane-strided 4-term FMA chain and warp_sum
// tree, so scores are bit-identical to the single-token kernel; topk then uses
// the same top-byte cutoff/tie order so active_groups and n_active are bit-exact.
#define QSA_BATCH_G 32

extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_qsa_index_score_batch(const float *__restrict__ q_idx,
                            const float *__restrict__ idx_cache,
                            float *__restrict__ scores,
                            int bn, int q_stride, int pos0,
                            int ngroups_max, int stride_g) {
    __shared__ __align__(16) float smem_k[QSA_BATCH_G][QWEN4_INDEXER_HEAD_DIM];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int t_glob = blockIdx.y * 8 + warp;
    const int g_base = blockIdx.x * QSA_BATCH_G;
    const bool active_tok = t_glob < bn;
    const int ngroups_t = active_tok ? (pos0 + t_glob + 1) / QWEN4_INDEXER_RATIO : 0;

    float qv[4][4];
    if (active_tok) {
        const float *qt = q_idx + (size_t)t_glob * (size_t)q_stride;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float *qh = qt + (size_t)h * QWEN4_INDEXER_HEAD_DIM;
            qv[h][0] = qh[lane + 0];
            qv[h][1] = qh[lane + 32];
            qv[h][2] = qh[lane + 64];
            qv[h][3] = qh[lane + 96];
        }
    } else {
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            qv[h][0] = 0.0f; qv[h][1] = 0.0f; qv[h][2] = 0.0f; qv[h][3] = 0.0f;
        }
    }

    // Cooperative K tile load: 256 threads x 4 float4 = 32 rows x 128 floats.
    for (int i = 0; i < 4; ++i) {
        const int idx4 = tid + i * 256;
        const int row = idx4 >> 5;          // 0..31
        const int col = (idx4 & 31) << 2;   // 0..124 step 4
        const int g = g_base + row;
        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g < ngroups_max) {
            kv = *reinterpret_cast<const float4 *>(
                idx_cache + (size_t)g * QWEN4_INDEXER_HEAD_DIM + col);
        }
        *reinterpret_cast<float4 *>(&smem_k[row][col]) = kv;
    }
    __syncthreads();

    if (!active_tok) return;
    for (int gl = 0; gl < QSA_BATCH_G; ++gl) {
        const int g = g_base + gl;
        if (g >= stride_g) break;
        if (g < ngroups_t) {
            const float *ks = &smem_k[gl][0];
            const float k0 = ks[lane + 0];
            const float k1 = ks[lane + 32];
            const float k2 = ks[lane + 64];
            const float k3 = ks[lane + 96];
            float tot = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float ps = 0.0f;
                ps = fmaf(qv[h][0], k0, ps);
                ps = fmaf(qv[h][1], k1, ps);
                ps = fmaf(qv[h][2], k2, ps);
                ps = fmaf(qv[h][3], k3, ps);
                ps = warp_sum(ps);
                tot += fmaxf(0.0f, ps);
            }
            if (lane == 0)
                scores[(size_t)t_glob * stride_g + g] =
                    tot * rsqrtf((float)QWEN4_INDEXER_HEAD_DIM);
        } else if (lane == 0) {
            scores[(size_t)t_glob * stride_g + g] = -INFINITY;
        }
    }
}

// One CTA (256 threads) per query token. Replicates qwen4_qsa_index's top-byte
// cutoff histogram and its two-pass ordering: all groups with bin > cutoff in
// ascending g, then the first tie_quota groups with bin == cutoff in ascending
// g. n_active is written on device so attend needs no host round-trip.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_qsa_topk512_batch(const float *__restrict__ scores,
                        uint16_t *__restrict__ active_groups,
                        int *__restrict__ n_active,
                        int pos0, int stride_g) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t = blockIdx.x;
    const int ngroups_t = (pos0 + t + 1) / QWEN4_INDEXER_RATIO;
    const int budget = QSA_GROUP_BUDGET;
    uint16_t *out = active_groups + (size_t)t * budget;

    if (ngroups_t <= budget) {
        for (int g = tid; g < ngroups_t; g += blockDim.x) out[g] = (uint16_t)g;
        if (tid == 0) n_active[t] = ngroups_t;
        return;
    }

    const float *row = scores + (size_t)t * stride_g;
    __shared__ int hist[256];
    __shared__ int s_cutoff;
    __shared__ int s_gt;
    __shared__ int s_quota;
    __shared__ int s_wgt[8];
    __shared__ int s_weq[8];

    for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    for (int g = tid; g < ngroups_t; g += blockDim.x) {
        const unsigned u = __float_as_uint(row[g]);
        const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        atomicAdd(&hist[key >> 24], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int bin = 255;
        for (; bin > 0; --bin) {
            if (acc + hist[bin] >= budget) break;
            acc += hist[bin];
        }
        s_cutoff = bin;
        s_gt = acc;
        s_quota = budget - acc;
    }
    __syncthreads();

    const int cutoff = s_cutoff;
    const int n_gt = s_gt;
    const int quota = s_quota;
    int gt_base = 0;
    int eq_seen = 0;
    const unsigned lane_lt = (lane == 0) ? 0u : ((1u << lane) - 1u);

    for (int base = 0; base < ngroups_t; base += blockDim.x) {
        const int g = base + tid;
        const bool valid = g < ngroups_t;
        int bin = -1;
        if (valid) {
            const unsigned u = __float_as_uint(row[g]);
            const unsigned key = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            bin = (int)(key >> 24);
        }
        const bool is_gt = valid && (bin > cutoff);
        const bool is_eq = valid && (bin == cutoff);
        const unsigned m_gt = __ballot_sync(0xffffffffu, is_gt);
        const unsigned m_eq = __ballot_sync(0xffffffffu, is_eq);
        if (lane == 0) {
            s_wgt[warp] = __popc(m_gt);
            s_weq[warp] = __popc(m_eq);
        }
        __syncthreads();

        int wgt_off = 0, weq_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) { wgt_off += s_wgt[w]; weq_off += s_weq[w]; }
        }
        if (is_gt) {
            out[gt_base + wgt_off + __popc(m_gt & lane_lt)] = (uint16_t)g;
        } else if (is_eq) {
            const int er = eq_seen + weq_off + __popc(m_eq & lane_lt);
            if (er < quota) out[n_gt + er] = (uint16_t)g;
        }
        int cgt = 0, ceq = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) { cgt += s_wgt[w]; ceq += s_weq[w]; }
        gt_base += cgt;
        eq_seen += ceq;
        __syncthreads();
    }
    if (tid == 0) n_active[t] = n_gt + quota;
}

// ----------------------------------------------------------------- attend

// One token through the online-softmax loop. Kept as a forceinline device
// function so the group loop and the tail loop share it without duplicating
// barriers; both loops are uniform per block, so __syncthreads is safe.
template <bool Q4>
__device__ __forceinline__ void attend_one(
    const uint8_t *__restrict__ k_cache, const uint8_t *__restrict__ v_cache,
    int tok, int kv_head, const float *q_reg, float *o_reg, float &m, float &l,
    float *sk, float *sv) {
    const int lane = threadIdx.x & 31;
    const int base = (tok * QWEN4_QSA_HKV + kv_head) * QWEN4_QSA_HEAD_DIM;

    for (int d = threadIdx.x; d < QWEN4_QSA_HEAD_DIM; d += blockDim.x) {
        sk[d] = kv_at<Q4>(k_cache, base + d);
        sv[d] = kv_at<Q4>(v_cache, base + d);
    }
    __syncthreads();

    float ps = 0.0f;
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        ps += q_reg[i] * sk[lane + i * QSA_LANES];
    ps = warp_sum(ps) * rsqrtf((float)QWEN4_QSA_HEAD_DIM);
    // warp_sum leaves the full reduction only in lane 0; every lane needs the
    // same score so the online-softmax running stats (m, e, corr, l) stay
    // identical across the warp. Without this broadcast, o_reg diverges per lane
    // as soon as a split covers more than one token.
    ps = __shfl_sync(0xffffffffu, ps, 0);

    const float mn = fmaxf(m, ps);
    const float e = __expf(ps - mn);
    const float corr = __expf(m - mn);
    l = l * corr + e;
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        o_reg[i] = o_reg[i] * corr + e * sv[lane + i * QSA_LANES];
    m = mn;
    __syncthreads();
}

template <bool Q4>
__device__ __forceinline__ void attend_body(
    const float *__restrict__ q, const uint8_t *__restrict__ k_cache,
    const uint8_t *__restrict__ v_cache, const uint16_t *__restrict__ active_groups,
    int n_active, int tail_from, int n_tail,
    float *__restrict__ pO, float *__restrict__ pm, float *__restrict__ pl) {
    const int group = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h_local = warp;
    const int h_global = group * QSA_HEADS_PER_BLOCK + h_local;
    const int kv_head = group;

    __shared__ float sk[QWEN4_QSA_HEAD_DIM];
    __shared__ float sv[QWEN4_QSA_HEAD_DIM];

    float q_reg[QSA_DIMS_PER_LANE];
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        q_reg[i] = q[(size_t)h_global * QWEN4_QSA_HEAD_DIM + lane + i * QSA_LANES];

    float o_reg[QSA_DIMS_PER_LANE];
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i) o_reg[i] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    const int n_tokens = n_active * QWEN4_INDEXER_RATIO;
    const int per = (n_tokens + QSA_SPLITS - 1) / QSA_SPLITS;
    const int t0 = split * per;
    const int t1 = min(t0 + per, n_tokens);

    for (int i = t0; i < t1; ++i) {
        const int g = i >> 2;
        const int tok = (int)active_groups[g] * QWEN4_INDEXER_RATIO + (i & 3);
        attend_one<Q4>(k_cache, v_cache, tok, kv_head, q_reg, o_reg, m, l, sk, sv);
    }

    /* Up to ratio-1 incomplete trailing tokens, outside the group budget.
     * Split 0 owns them; they are the most recent causal tokens and must be
     * attended even when the group budget is full. */
    if (split == 0) {
        for (int j = 0; j < n_tail; ++j)
            attend_one<Q4>(k_cache, v_cache, tail_from + j, kv_head, q_reg, o_reg, m, l, sk, sv);
    }

    const int slot = (split * QSA_HEAD_GROUPS + group) * QSA_HEADS_PER_BLOCK + h_local;
    float *dst = pO + (size_t)slot * QWEN4_QSA_HEAD_DIM;
#pragma unroll
    for (int i = 0; i < QSA_DIMS_PER_LANE; ++i)
        dst[lane + i * QSA_LANES] = o_reg[i];
    if (lane == 0) {
        pm[slot] = m;
        pl[slot] = l;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_attend_q8(const float *q, const uint8_t *k, const uint8_t *v,
                    const uint16_t *active, int n_active, int tail_from, int n_tail,
                    float *pO, float *pm, float *pl) {
    attend_body<false>(q, k, v, active, n_active, tail_from, n_tail, pO, pm, pl);
}

extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_attend_q4(const float *q, const uint8_t *k, const uint8_t *v,
                    const uint16_t *active, int n_active, int tail_from, int n_tail,
                    float *pO, float *pm, float *pl) {
    attend_body<true>(q, k, v, active, n_active, tail_from, n_tail, pO, pm, pl);
}

// Device-n_active variants for batched prefill: n_active is read from the
// device buffer written by qwen4_qsa_topk512_batch, eliminating the per-token
// 4 B DtoH + cuStreamSynchronize round-trip.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_attend_q8_dev(const float *q, const uint8_t *k, const uint8_t *v,
                        const uint16_t *active, const int *n_active_dev,
                        int tail_from, int n_tail,
                        float *pO, float *pm, float *pl) {
    attend_body<false>(q, k, v, active, *n_active_dev, tail_from, n_tail, pO, pm, pl);
}

extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_attend_q4_dev(const float *q, const uint8_t *k, const uint8_t *v,
                        const uint16_t *active, const int *n_active_dev,
                        int tail_from, int n_tail,
                        float *pO, float *pm, float *pl) {
    attend_body<true>(q, k, v, active, *n_active_dev, tail_from, n_tail, pO, pm, pl);
}

// ------------------------------------------------------------ batched attend (B6b)

// Batched Q8_0 sparse attention for a prefill micro-chunk. grid=(kv_heads,
// n_splits, bn), block=256: warp w owns q-head kvh*8+w. 8 attended tokens are
// cooperatively dequantised into shared floats per barrier (mirroring attend_one
// exactly), so the 8 warps reuse K/V with zero inner __syncthreads and the
// per-split online-softmax partials stay bit-identical to the per-token path.
#define QSA_BATCH_TILE_T 8

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_qsa_attend_q8_batch(const float *__restrict__ q, int q_stride,
                          const uint8_t *__restrict__ k_cache,
                          const uint8_t *__restrict__ v_cache,
                          const uint16_t *__restrict__ active_groups,
                          const int *__restrict__ n_active_dev,
                          int pos0, int bn, int n_splits,
                          float *__restrict__ part_o,
                          float *__restrict__ part_m,
                          float *__restrict__ part_l) {
    __shared__ float sk[QSA_BATCH_TILE_T][QWEN4_QSA_HEAD_DIM];
    __shared__ float sv[QSA_BATCH_TILE_T][QWEN4_QSA_HEAD_DIM];

    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int t = blockIdx.z;
    if (kvh >= QWEN4_QSA_HKV || t >= bn || split >= n_splits) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_h = kvh * QSA_HEADS_PER_BLOCK + warp;

    const int n_act = n_active_dev[t];
    const int pos = pos0 + t;
    const int n_valid = pos + 1;
    const int ngroups = n_valid / QWEN4_INDEXER_RATIO;
    const int tail_from = ngroups * QWEN4_INDEXER_RATIO;
    const int n_tail = n_valid - tail_from;
    const int n_tokens = n_act * QWEN4_INDEXER_RATIO;
    const int per = (n_tokens + n_splits - 1) / n_splits;
    const int i0 = split * per;
    const int i1 = (i0 + per < n_tokens) ? (i0 + per) : n_tokens;
    const int base_len = (i1 > i0) ? (i1 - i0) : 0;
    const int total = base_len + (split == 0 ? n_tail : 0);

    // Same lane->dim mapping (lane + i*32) and per-lane order as attend_one so
    // the per-split online-softmax partials are bit-identical.
    float q_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        q_reg[i] = q[(size_t)t * q_stride + (size_t)q_h * QWEN4_QSA_HEAD_DIM
                   + (size_t)(lane + i * 32)];
    float o_reg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;
    float m_i = -INFINITY, l_i = 0.0f;

    const int tok_cache_stride = QWEN4_QSA_HKV * (QWEN4_QSA_HEAD_DIM / 32) * 34;
    const int head_cache_off = kvh * (QWEN4_QSA_HEAD_DIM / 32) * 34;
    const int d_blk = tid >> 5;          // Q8_0 block for dim tid
    const int d_off = tid & 31;
    const int d_blk_byte = d_blk * 34;

    for (int k0 = 0; k0 < total; k0 += QSA_BATCH_TILE_T) {
        const int tile_n = (total - k0 < QSA_BATCH_TILE_T) ? (total - k0) : QSA_BATCH_TILE_T;
        // Cooperative exact dequant of tile_n tokens into shared floats: one
        // thread per head-dim, coalesced within each 32-element Q8_0 block.
#pragma unroll 1
        for (int s = 0; s < tile_n; ++s) {
            const int k = k0 + s;
            int tok;
            if (k < base_len) {
                const int ii = i0 + k;
                const int g = ii >> 2;
                const int ag = (int)active_groups[(size_t)t * QSA_GROUP_BUDGET + g];
                tok = ag * QWEN4_INDEXER_RATIO + (ii & 3);
            } else {
                tok = tail_from + (k - base_len);
            }
            const size_t off = (size_t)tok * tok_cache_stride + head_cache_off
                             + (size_t)d_blk_byte;
            const uint8_t *kb = k_cache + off;
            const uint8_t *vb = v_cache + off;
            const uint16_t hk = (uint16_t)kb[0] | ((uint16_t)kb[1] << 8);
            const uint16_t hv = (uint16_t)vb[0] | ((uint16_t)vb[1] << 8);
            sk[s][tid] = __half2float(__ushort_as_half(hk))
                       * (float)(int)(int8_t)kb[2 + d_off];
            sv[s][tid] = __half2float(__ushort_as_half(hv))
                       * (float)(int)(int8_t)vb[2 + d_off];
        }
        __syncthreads();

#pragma unroll 1
        for (int s = 0; s < tile_n; ++s) {
            float partial = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                partial += q_reg[i] * sk[s][lane + i * 32];
            partial = warp_sum(partial) * rsqrtf((float)QWEN4_QSA_HEAD_DIM);
            partial = __shfl_sync(0xffffffffu, partial, 0);

            const float mn = fmaxf(m_i, partial);
            const float e = __expf(partial - mn);
            const float corr = __expf(m_i - mn);
            l_i = l_i * corr + e;

#pragma unroll
            for (int i = 0; i < 8; ++i)
                o_reg[i] = o_reg[i] * corr + e * sv[s][lane + i * 32];
            m_i = mn;
        }
        __syncthreads();
    }

    const int slot_o = (t * n_splits + split) * QWEN4_QSA_HQ + q_h;
    float *dst = part_o + (size_t)slot_o * QWEN4_QSA_HEAD_DIM;
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[lane + i * 32] = o_reg[i];
    if (lane == 0) {
        part_m[slot_o] = m_i;
        part_l[slot_o] = l_i;
    }
}

// ------------------------------------------------------------ reduce/gate

__device__ __forceinline__ int slot_of(int head, int split) {
    return (split * QSA_HEAD_GROUPS + head / QSA_HEADS_PER_BLOCK) * QSA_HEADS_PER_BLOCK
           + head % QSA_HEADS_PER_BLOCK;
}

// Batched split merge + sigmoid gate for prefill micro-chunks. grid=(qsa_hq, bn),
// block=256 (one dimension per thread). Layout matches attend_q8_batch:
// partial slot = (t*n_splits + split)*qsa_hq + head.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_qsa_reduce_gate_batch(const float *__restrict__ part_o,
                            const float *__restrict__ part_m,
                            const float *__restrict__ part_l,
                            const float *__restrict__ gate,
                            float *__restrict__ y,
                            int q_stride, int n_splits, int bn) {
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (head >= QWEN4_QSA_HQ || t >= bn || d >= QWEN4_QSA_HEAD_DIM) return;

    float M = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const int idx = (t * n_splits + s) * QWEN4_QSA_HQ + head;
        M = fmaxf(M, part_m[idx]);
    }
    float L = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int idx = (t * n_splits + s) * QWEN4_QSA_HQ + head;
        const float w = __expf(part_m[idx] - M);
        L += part_l[idx] * w;
        acc += part_o[(size_t)idx * QWEN4_QSA_HEAD_DIM + d] * w;
    }
    const size_t gidx = (size_t)t * q_stride + (size_t)head * QWEN4_QSA_HEAD_DIM + d;
    const float g = 1.0f / (1.0f + __expf(-gate[gidx]));
    y[(size_t)t * (QWEN4_QSA_HQ * QWEN4_QSA_HEAD_DIM)
      + (size_t)head * QWEN4_QSA_HEAD_DIM + d] = g * (acc / L);
}

// Merge the QSA_SPLITS partials by log-sum-exp, then y = sigmoid(gate) * O.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_qsa_reduce_gate(const float *__restrict__ pO, const float *__restrict__ pm,
                      const float *__restrict__ pl, const float *__restrict__ gate,
                      float *__restrict__ y) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;

    float M = -INFINITY;
#pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) M = fmaxf(M, pm[slot_of(head, s)]);

    float L = 0.0f;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < QSA_SPLITS; ++s) {
        const int slot = slot_of(head, s);
        const float w = __expf(pm[slot] - M);
        L += pl[slot] * w;
        acc += pO[(size_t)slot * QWEN4_QSA_HEAD_DIM + d] * w;
    }
    const float g = 1.0f / (1.0f + __expf(-gate[(size_t)head * QWEN4_QSA_HEAD_DIM + d]));
    y[(size_t)head * QWEN4_QSA_HEAD_DIM + d] = g * (acc / L);
}
