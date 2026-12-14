// prefill_sm61.cu — batched (multi-token) kernels for the prefill path.
//
// Decode runs one token at a time; prefill feeds a whole prompt chunk. The
// matmuls reuse the exact same on-disk/layout as decode:
//   * GPU-resident Q4_0 (dense spine, shared experts) is SoA: [qs|d] per tensor
//     (common_sm61.cuh), read here with the same int4 / dp4a primitives.
//   * Routed experts are Q3_K (110 B / 256 weights) staged into VRAM; the block
//     dot reproduces ggml's `dequantize_row_q3_K` integer math against Q8_K
//     activations, exactly like the AVX2 `dot1_q3_k` (avx2_moe.c).
//
// All five kernels are standalone inputs to model.v's prefill_chunk() (Step 3);
// nothing here is called from the decode path.
//
//   qwen4_gemm_q4_0_soa     : y[t][o] = x_q8_1[t] . W[o]   (4 tokens/warp)
//   qwen4_quant_q8k_batch   : fp32[t][n] -> block_q8_K[t][n/256]
//   qwen4_gemm_q3k          : y = X_q8_K[gather] . W, dense or weighted scatter
//   qwen4_swiglu_quant_q8k  : silu(g)*u -> block_q8_K (fused SiLU then Q8_K)
//   qwen4_gdn_step_batch    : b-step Gated DeltaNet, state held in registers
//
// Q8_K reader: a block_q8_K is 292 B { float d; int8_t qs[256]; int16_t bsums[16]; }.
// The gemm path decodes the signed 3-bit weight and applies (u-4), so it needs
// neither bsums nor the -4 correction term the AVX2 path folds in.

#include "common_sm61.cuh"
#include "api.h"

#define PF_M_TILE 8        /* tokens per warp in the batched gemms */
#define PF_M_TILE_Q3K 16   /* tokens per warp for the Q3_K gemm (max tile) */
#define PF_Q8K_BYTES 292u  /* float d + 256 i8 + 16 i16 */

// Unpack one 32-weight Q4_0 int4 block into the 8 int32 words consumed by
// __dp4a. The unpack is identical to q4_dot32_soa() in common_sm61.cuh, but
// hoisted out of the token loop so it runs once per block instead of once per
// token.
__device__ __forceinline__ void q4_unpack_soa(const int4 v, int wv[8]) {
    const uint32_t bb[4] = {(uint32_t)v.x, (uint32_t)v.y, (uint32_t)v.z, (uint32_t)v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int w = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = i * 4 + k;
            const int j = idx & 15;
            const int byte = (int)((bb[j >> 2] >> ((j & 3) * 8)) & 0xFF);
            const int nib = (idx < 16) ? (byte & 0x0F) : (byte >> 4);
            w |= ((nib - 8) & 0xFF) << (8 * k);
        }
        wv[i] = w;
    }
}

// grid = (ceil(n_out / warps_per_block), ceil(n_tok / PF_M_TILE)), block = 256.
extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_gemm_q4_0_soa(const uint8_t *__restrict__ w,
                    const int8_t *__restrict__ q8,
                    const float *__restrict__ d8,
                    int n_tok, int n_in, int n_out,
                    float *__restrict__ y) {
    const int nb = n_in >> 5;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const int t0 = blockIdx.y * PF_M_TILE;

    const size_t qs_row = (size_t)nb * 16;
    const uint8_t *qs_r = w + (size_t)r * qs_row;
    const uint16_t *dp_r =
        reinterpret_cast<const uint16_t *>(w + (size_t)n_out * qs_row) + (size_t)r * nb;

    float acc[PF_M_TILE];
#pragma unroll
    for (int m = 0; m < PF_M_TILE; ++m) acc[m] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const int4 v = __ldg(reinterpret_cast<const int4 *>(qs_r + (size_t)b * 16));
        const float wd = q4_scale_soa(dp_r + b);
        int wv[8];
        q4_unpack_soa(v, wv);
#pragma unroll
        for (int m = 0; m < PF_M_TILE; ++m) {
            const int t = t0 + m;
            if (t >= n_tok) continue;
            const int8_t *qb = q8 + (size_t)t * n_in + (b << 5);
            const float xd = d8[(size_t)t * nb + b];
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) s = __dp4a(wv[i], q8_word(qb, i * 4), s);
            acc[m] += (float)s * wd * xd;
        }
    }
#pragma unroll
    for (int m = 0; m < PF_M_TILE; ++m) acc[m] = warp_sum(acc[m]);
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < PF_M_TILE; ++m) {
            const int t = t0 + m;
            if (t < n_tok) y[(size_t)t * n_out + r] = acc[m];
        }
    }
}

// ---- B7.2 2D register-tiled + SMEM-staged dp4a MMQ ----------------------
//
// Output tile BN=64 rows x BM=32 tokens per 128-thread CTA with a 16x8 thread
// grid: tx = tid & 15 owns 4 rows, ty = tid >> 4 owns 4 tokens, so each thread
// holds a 4x4 accumulator tile. A BK=32 fragment is staged cooperatively into
// padded shared memory (stride 9 words keeps the tx-spaced weight row reads
// conflict-free); the inner loop is pure LDS.32 -> __dp4a.
#define PF_BN2D 64
#define PF_BM2D 32
#define PF_STRIDE2D 9

extern "C" __global__ void __launch_bounds__(128, 7)
qwen4_gemm_q4_0_soa_2d(const uint8_t *__restrict__ w,
                       const int8_t *__restrict__ q8,
                       const float *__restrict__ d8,
                       int n_tok, int n_in, int n_out,
                       float *__restrict__ y) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nb = n_in >> 5;
    const int t0 = blockIdx.y * PF_BM2D;
    const int n0 = blockIdx.x * PF_BN2D;

    __shared__ int smem_w[PF_BN2D][PF_STRIDE2D];
    __shared__ float smem_wd[PF_BN2D];
    __shared__ int smem_x[PF_BM2D][PF_STRIDE2D];
    __shared__ float smem_xd[PF_BM2D];

    const int rows[4] = {tx, tx + 16, tx + 32, tx + 48};
    const int toks[4] = {ty * 4, ty * 4 + 1, ty * 4 + 2, ty * 4 + 3};

    float fsum[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) fsum[r][c] = 0.0f;

    const size_t qs_row = (size_t)nb * 16;
    const uint16_t *dp_base = reinterpret_cast<const uint16_t *>(
        w + (size_t)n_out * qs_row);
    const int w_row = tid; // used by tid < 64
    const int w_glob = n0 + w_row;
    const bool w_ok = tid < PF_BN2D && w_glob < n_out;
    const int a_id = tid - PF_BN2D; // used by tid >= 64
    const int x_m = a_id >> 1;
    const int x_half = a_id & 1;
    const int x_glob = t0 + x_m;
    const bool x_ok = tid >= PF_BN2D && x_glob < n_tok;

    for (int b = 0; b < nb; ++b) {
        if (tid < PF_BN2D) {
            int wv[8];
            if (w_ok) {
                const int4 v = __ldg(reinterpret_cast<const int4 *>(
                    w + (size_t)w_glob * qs_row + (size_t)b * 16));
                q4_unpack_soa(v, wv);
                smem_wd[w_row] = q4_scale_soa(dp_base + (size_t)w_glob * nb + b);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) wv[i] = 0;
                smem_wd[w_row] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) smem_w[w_row][i] = wv[i];
        } else {
            int xv[4] = {0, 0, 0, 0};
            if (x_ok) {
                const int8_t *qb = q8 + (size_t)x_glob * n_in + (size_t)b * 32
                                      + x_half * 16;
                const int4 x4 = __ldg(reinterpret_cast<const int4 *>(qb));
                xv[0] = x4.x; xv[1] = x4.y; xv[2] = x4.z; xv[3] = x4.w;
                if (x_half == 0) smem_xd[x_m] = d8[(size_t)x_glob * nb + b];
            } else if (x_half == 0) {
                smem_xd[x_m] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) smem_x[x_m][x_half * 4 + i] = xv[i];
        }
        __syncthreads();

        int isum[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) isum[r][c] = 0;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int wv[4], xv[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) wv[r] = smem_w[rows[r]][kk];
#pragma unroll
            for (int c = 0; c < 4; ++c) xv[c] = smem_x[toks[c]][kk];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    isum[r][c] = __dp4a(wv[r], xv[c], isum[r][c]);
        }
        float wd[4], xd[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) wd[r] = smem_wd[rows[r]];
#pragma unroll
        for (int c = 0; c < 4; ++c) xd[c] = smem_xd[toks[c]];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                fsum[r][c] += (float)isum[r][c] * wd[r] * xd[c];
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int gr = n0 + rows[r];
        if (gr >= n_out) continue;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int tt = t0 + toks[c];
            if (tt < n_tok) y[(size_t)tt * n_out + gr] = fsum[r][c];
        }
    }
}

// Q8_K quantiser, one 256-weight super-block per (block, token).
// grid = (n_in / 256, n_tok), block = 256.  Matches avx2_moe_quantize_q8_k.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_quant_q8k_batch(const float *__restrict__ x, uint8_t *__restrict__ out,
                      int n_tok, int n_in) {
    const int nb = n_in >> 8;
    const int t = blockIdx.y;
    const int k = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const float *xb = x + (size_t)t * n_in + (size_t)k * 256;

    __shared__ int8_t sq[256];
    __shared__ float ared[8];

    const float v = xb[tid];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) ared[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(ared[0], ared[1]), fmaxf(ared[2], ared[3])),
                       fmaxf(fmaxf(ared[4], ared[5]), fmaxf(ared[6], ared[7])));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(v * id);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    sq[tid] = (int8_t)q;

    uint8_t *o = out + ((size_t)t * nb + k) * PF_Q8K_BYTES;
    if (tid == 0) *reinterpret_cast<float *>(o) = d;
    __syncthreads();
    o[4 + tid] = (uint8_t)sq[tid];
    if (tid < 16) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += (int)sq[tid * 16 + i];
        *reinterpret_cast<int16_t *>(o + 260 + tid * 2) = (int16_t)sum;
    }
}

// Q8_K from the dispatch packet's Q8_1 activation (Q8_1 -> fp32 -> Q8_K).
// This is exactly what the per-token decode path feeds the Q3_K experts, so the
// batched GPU MoE consumes the identical activation quantisation and only the
// accumulation order differs. grid = (n_in/256, n_tok), block = 256.
// Packet layout: int8_t x_q8[2048] at 0, float d8[64] at 2048 (moe_packet.cuh).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_quant_q8k_from_pkt(const uint8_t *__restrict__ pkts, uint8_t *__restrict__ out,
                         int n_tok, int n_in) {
    const int nb = n_in >> 8;
    const int t = blockIdx.y;
    const int k = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const uint8_t *pkt = pkts + (size_t)t * 2624u;
    const int8_t *xq = reinterpret_cast<const int8_t *>(pkt);
    const float *d8 = reinterpret_cast<const float *>(pkt + 2048);
    const int base = k * 256;

    __shared__ int8_t sq[256];
    __shared__ float ared[8];

    const float v = d8[(base + tid) >> 5] * (float)xq[base + tid];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) ared[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(ared[0], ared[1]), fmaxf(ared[2], ared[3])),
                       fmaxf(fmaxf(ared[4], ared[5]), fmaxf(ared[6], ared[7])));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(v * id);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    sq[tid] = (int8_t)q;

    uint8_t *o = out + ((size_t)t * nb + k) * PF_Q8K_BYTES;
    if (tid == 0) *reinterpret_cast<float *>(o) = d;
    __syncthreads();
    o[4 + tid] = (uint8_t)sq[tid];
    if (tid < 16) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += (int)sq[tid * 16 + i];
        *reinterpret_cast<int16_t *>(o + 260 + tid * 2) = (int16_t)sum;
    }
}

// fp16 weight scale of a Q3_K block (bytes 108..109).
__device__ __forceinline__ float q3k_d(const uint8_t *blk) {
    return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(blk + 108)));
}

// The four packed 6-bit-scale words of a block. `blk` is the 16-byte-aligned
// shared tile, so the three source words are 4-byte aligned (unlike the raw
// 110-byte stride in global memory).
__device__ __forceinline__ void q3k_scale_words(const uint8_t *blk, uint32_t &a0,
                                                uint32_t &a1, uint32_t &a2,
                                                uint32_t &a3) {
    const uint32_t w0 = *reinterpret_cast<const uint32_t *>(blk + 96);
    const uint32_t w1 = *reinterpret_cast<const uint32_t *>(blk + 100);
    const uint32_t tmp = *reinterpret_cast<const uint32_t *>(blk + 104);
    a0 = (w0 & 0x0f0f0f0fu) | ((tmp & 0x03030303u) << 4);
    a1 = (w1 & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    a2 = ((w0 >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    a3 = ((w1 >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
}

__device__ __forceinline__ int q3k_scale_pick(uint32_t a0, uint32_t a1, uint32_t a2,
                                             uint32_t a3, int s) {
    const uint32_t aw = (s < 4) ? a0 : ((s < 8) ? a1 : ((s < 12) ? a2 : a3));
    return (int)((aw >> ((s & 3) * 8)) & 0xFFu) - 32;
}

// grid = (ceil(n_out / 8), ceil(n_tok / PF_M_TILE_Q3K)), block = 256 (8 warps,
// one output row per warp).
//
// Each warp stages the 110-byte block_q3_K for its row into a 112-byte shared
// tile *once* per super-block and then reuses the unpacked weights across every
// token in the tile (up to 16). A lane owns 4 weights in sub-block s0 = lane>>2
// and the 4 aligned weights in s1 = s0 + 8; both halves share the same qs byte
// window (32B apart) and the same hmask bytes (bits c and c+4). Consecutive
// 4-weight groups land as one int32, so `dp4a` consumes them directly; the
// [0..7] nibble is turned into signed [-4..3] with three borrow-free ops.
//
// in_idx : gather row into xq8k (NULL == identity).
// scatter: 0 -> y[t*n_out + r] = acc;  1 -> y[out_idx[t]*n_out + r] += out_w[t]*acc.
extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_gemm_q3k(const uint8_t *__restrict__ w,      // [n_out][nb] block_q3_K (110 B)
               const uint8_t *__restrict__ xq8k,   // [rows][nb] block_q8_K (292 B)
               const int *__restrict__ in_idx,     // [n_tok] or NULL
               const int *__restrict__ out_idx,    // [n_tok] (scatter)
               const float *__restrict__ out_w,    // [n_tok] (scatter)
               int n_tok, int n_in, int n_out,
               float *__restrict__ y, int scatter) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const int nb = n_in >> 8;
    const int t0 = blockIdx.y * PF_M_TILE_Q3K;

    __shared__ __align__(16) uint8_t smem[8][8][112]; // [warp][super-block][112 B]
    __shared__ uint32_t srow[8][PF_M_TILE_Q3K];       // [warp][token] gather rows
    uint8_t (*wsm)[112] = smem[warp];

    const uint8_t *wrow = w + (size_t)r * nb * 110;

    // This lane's 8 weights: 4 in sub-block s0, 4 in s1 = s0 + 8.
    const int s0 = lane >> 2;               // 0..7
    const int p = (lane & 3) << 2;          // 0,4,8,12 within the sub-block
    const int half = s0 & 1;                // qs/hmask byte window selector
    const int shift = ((s0 >> 1) & 3) * 2;  // qs 2-bit shift (same for s1)
    const int cbit = s0 >> 1;               // hmask bit for s0; s1 uses cbit+4
    const int qs_off = 32 + half * 16 + p;  // qs 4-byte chunk within the block
    const int hm_off = half * 16 + p;       // hmask 4-byte chunk
    const int xoff = (s0 >> 1) * 32 + half * 16 + p; // weight base for s0

    int tcount = n_tok - t0;
    if (tcount > PF_M_TILE_Q3K) tcount = PF_M_TILE_Q3K;

    // Row indices stay in shared memory (0 registers): hoisting BM 64-bit
    // xq_row pointers into registers would spill at BM=16 on sm_61.
    if (tcount > 1 && lane < tcount) {
        const int tok = t0 + lane;
        srow[warp][lane] = (uint32_t)(in_idx ? in_idx[tok] : tok);
    }

    float fsum[PF_M_TILE_Q3K];
#pragma unroll
    for (int t = 0; t < PF_M_TILE_Q3K; ++t) fsum[t] = 0.0f;

    // Stage every super-block of this row up front: 2*nb independent 2-byte
    // loads are issued before the single __syncwarp(), which is what lifts the
    // memory-level parallelism high enough to leave the latency-bound regime.
    for (int k = 0; k < nb; ++k) {
        const uint16_t *s16 = reinterpret_cast<const uint16_t *>(wrow + (size_t)k * 110);
        uint16_t *d16 = reinterpret_cast<uint16_t *>(wsm[k]);
        d16[lane] = s16[lane];
        if (lane < 23) d16[lane + 32] = s16[lane + 32];
    }
    __syncwarp();

    // Single-token fast path (the static-pinning decode case): no 8-way
    // predicated token loop, one scalar accumulator.
    if (tcount == 1) {
        const int tok = t0;
        const int row = in_idx ? in_idx[tok] : tok;
        float f = 0.0f;
        for (int k = 0; k < nb; ++k) {
            const uint8_t *blk = wsm[k];
            uint32_t sa0, sa1, sa2, sa3;
            q3k_scale_words(blk, sa0, sa1, sa2, sa3);
            const int sc0 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0);
            const int sc1 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0 + 8);
            const uint32_t q0 = *reinterpret_cast<const uint32_t *>(blk + qs_off);
            const uint32_t q1 = *reinterpret_cast<const uint32_t *>(blk + qs_off + 32);
            const uint32_t h = *reinterpret_cast<const uint32_t *>(blk + hm_off);
            const uint32_t u0 =
                ((q0 >> shift) & 0x03030303u) | (((h >> cbit) & 0x01010101u) << 2);
            const uint32_t u1 =
                ((q1 >> shift) & 0x03030303u) | (((h >> (cbit + 4)) & 0x01010101u) << 2);
            const int w0 = (int)(((u0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
            const int w1 = (int)(((u1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
            const uint8_t *xb = xq8k + ((size_t)row * nb + k) * PF_Q8K_BYTES;
            const float xd = *reinterpret_cast<const float *>(xb);
            const int8_t *xq = reinterpret_cast<const int8_t *>(xb + 4);
            const int a0 = *reinterpret_cast<const int *>(xq + xoff);
            const int a1 = *reinterpret_cast<const int *>(xq + xoff + 128);
            const int pk = sc0 * __dp4a(w0, a0, 0) + sc1 * __dp4a(w1, a1, 0);
            f += (float)pk * q3k_d(blk) * xd;
        }
        f = warp_sum(f);
        if (lane == 0) {
            if (scatter) y[(size_t)out_idx[tok] * n_out + r] += out_w[tok] * f;
            else y[(size_t)tok * n_out + r] = f;
        }
        return;
    }

    const size_t row_stride = (size_t)nb * PF_Q8K_BYTES;
    for (int k = 0; k < nb; ++k) {
        const uint8_t *blk = wsm[k];
        uint32_t sa0, sa1, sa2, sa3;
        q3k_scale_words(blk, sa0, sa1, sa2, sa3);
        const int sc0 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0);
        const int sc1 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0 + 8);
        const float wd = q3k_d(blk);

        const uint32_t q0 = *reinterpret_cast<const uint32_t *>(blk + qs_off);
        const uint32_t q1 = *reinterpret_cast<const uint32_t *>(blk + qs_off + 32);
        const uint32_t h = *reinterpret_cast<const uint32_t *>(blk + hm_off);

        const uint32_t u0 = ((q0 >> shift) & 0x03030303u) | (((h >> cbit) & 0x01010101u) << 2);
        const uint32_t u1 =
            ((q1 >> shift) & 0x03030303u) | (((h >> (cbit + 4)) & 0x01010101u) << 2);
        // u in [0..7] -> signed (u-4) in [-4..3], no cross-byte borrow.
        const int w0 = (int)(((u0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
        const int w1 = (int)(((u1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
        const size_t k_off = (size_t)k * PF_Q8K_BYTES;

#pragma unroll
        for (int t = 0; t < PF_M_TILE_Q3K; ++t) {
            if (t < tcount) {
                const uint8_t *xb = xq8k + (size_t)srow[warp][t] * row_stride + k_off;
                const float xd = *reinterpret_cast<const float *>(xb);
                const int8_t *xq = reinterpret_cast<const int8_t *>(xb + 4);
                const int a0 = *reinterpret_cast<const int *>(xq + xoff);
                const int a1 = *reinterpret_cast<const int *>(xq + xoff + 128);
                const int pk = sc0 * __dp4a(w0, a0, 0) + sc1 * __dp4a(w1, a1, 0);
                fsum[t] += (float)pk * wd * xd;
            }
        }
    }

    // One full-warp reduction per token (tcount is warp-uniform).
#pragma unroll
    for (int t = 0; t < PF_M_TILE_Q3K; ++t) {
        if (t < tcount) fsum[t] = warp_sum(fsum[t]);
    }

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < PF_M_TILE_Q3K; ++t) {
            if (t < tcount) {
                const int tok = t0 + t;
                if (scatter) y[(size_t)out_idx[tok] * n_out + r] += out_w[tok] * fsum[t];
                else y[(size_t)tok * n_out + r] = fsum[t];
            }
        }
    }
}

// Unpack one 4-weight chunk from a Q3_K sub-block using preloaded q/h words.
__device__ __forceinline__ int q3k_unpack4(uint32_t q, uint32_t h, int shift,
                                           int hbit) {
    const uint32_t u = ((q >> shift) & 0x03030303u) |
                       (((h >> hbit) & 0x01010101u) << 2);
    return (int)(((u | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
}

// B7.2 Q3_K 2D MMQ. The raw 110-byte block is staged into aligned SMEM once per
// 256-weight superblock (its odd-byte stride is not 4-byte aligned in global
// memory); each of the 8 BK=32 tiles then unpacks two 16-weight sub-blocks into
// smem_w/smem_ws and reads 32 gathered activation rows from SMEM. Accumulation
// is split over kk=0..3 / kk=4..7 so each sub-block applies its own scale.
extern "C" __global__ void __launch_bounds__(128, 6)
qwen4_gemm_q3k_2d(const uint8_t *__restrict__ w,
                  const uint8_t *__restrict__ xq8k,
                  const int *__restrict__ in_idx,
                  const int *__restrict__ out_idx,
                  const float *__restrict__ out_w,
                  int n_tok, int n_in, int n_out,
                  float *__restrict__ y, int scatter) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nb_super = n_in >> 8;
    const size_t row_stride = (size_t)nb_super * PF_Q8K_BYTES;
    const int t0 = blockIdx.y * PF_BM2D;
    const int n0 = blockIdx.x * PF_BN2D;

    const int rows[4] = {tx, tx + 16, tx + 32, tx + 48};
    const int toks[4] = {ty * 4, ty * 4 + 1, ty * 4 + 2, ty * 4 + 3};

    __shared__ __align__(16) uint8_t smem_blk[PF_BN2D][112];
    __shared__ int smem_w[PF_BN2D][PF_STRIDE2D];
    __shared__ int8_t smem_ws[PF_BN2D][2];
    __shared__ int smem_x[PF_BM2D][PF_STRIDE2D];
    __shared__ float smem_xd[PF_BM2D];

    float fsum[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) fsum[r][c] = 0.0f;

    // Weight loaders: two threads per output row (tid>>1 = row, tid&1 = half /
    // sub-block index). Activation loaders: four threads per token (tid>>2 =
    // local token, tid&3 = 8-byte quarter).
    const int w_row = tid >> 1;
    const int w_half = tid & 1;
    const int w_glob = n0 + w_row;
    const bool w_ok = w_glob < n_out;
    const int x_m = tid >> 2;
    const int x_q = tid & 3;
    const int x_tok = t0 + x_m;
    const bool x_ok = x_tok < n_tok;
    const int x_grow = x_ok ? (in_idx ? in_idx[x_tok] : x_tok) : 0;

    for (int k = 0; k < nb_super; ++k) {
        // Stage the raw 110-byte block for 64 rows using 2-byte aligned copies.
        if (w_ok) {
            const uint8_t *src = w + (size_t)w_glob * (size_t)nb_super * 110
                                   + (size_t)k * 110;
            const int off0 = w_half * 56;
            const int off1 = w_half == 0 ? 56 : 110;
            for (int off = off0; off < off1; off += 2) {
                *reinterpret_cast<uint16_t *>(&smem_blk[w_row][off]) =
                    *reinterpret_cast<const uint16_t *>(src + off);
            }
        } else {
            const int off0 = w_half * 56;
            const int off1 = w_half == 0 ? 56 : 110;
            for (int off = off0; off < off1; off += 2)
                *reinterpret_cast<uint16_t *>(&smem_blk[w_row][off]) = 0;
        }
        __syncthreads();

        const uint8_t *wraw = smem_blk[w_row];

        for (int pr = 0; pr < 8; ++pr) {
            const int s = (pr << 1) + w_half;
            const int s7 = s & 7;
            const int shift = ((s7 >> 1) & 3) * 2;
            const int hbit = (s7 >> 1) + (s >= 8 ? 4 : 0);
            const int qbase = 32 + w_half * 16 + (s >= 8 ? 32 : 0);
            const int hbase = w_half * 16;
            if (w_ok) {
                uint32_t sa0, sa1, sa2, sa3;
                q3k_scale_words(wraw, sa0, sa1, sa2, sa3);
                smem_ws[w_row][w_half] =
                    (int8_t)q3k_scale_pick(sa0, sa1, sa2, sa3, s);
                const int4 q4 = *reinterpret_cast<const int4 *>(wraw + qbase);
                const int4 h4 = *reinterpret_cast<const int4 *>(wraw + hbase);
                smem_w[w_row][w_half * 4 + 0] =
                    q3k_unpack4((uint32_t)q4.x, (uint32_t)h4.x, shift, hbit);
                smem_w[w_row][w_half * 4 + 1] =
                    q3k_unpack4((uint32_t)q4.y, (uint32_t)h4.y, shift, hbit);
                smem_w[w_row][w_half * 4 + 2] =
                    q3k_unpack4((uint32_t)q4.z, (uint32_t)h4.z, shift, hbit);
                smem_w[w_row][w_half * 4 + 3] =
                    q3k_unpack4((uint32_t)q4.w, (uint32_t)h4.w, shift, hbit);
            } else {
                smem_ws[w_row][w_half] = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    smem_w[w_row][w_half * 4 + i] = 0;
            }

            int xw0 = 0, xw1 = 0;
            float xscale = 0.0f;
            if (x_ok) {
                const uint8_t *xb = xq8k + (size_t)x_grow * row_stride
                                      + (size_t)k * PF_Q8K_BYTES;
                const uint8_t *ap = xb + 4 + pr * 32 + x_q * 8;
                xw0 = *reinterpret_cast<const int *>(ap);
                xw1 = *reinterpret_cast<const int *>(ap + 4);
                if (x_q == 0) xscale = *reinterpret_cast<const float *>(xb);
            }
            smem_x[x_m][x_q * 2 + 0] = xw0;
            smem_x[x_m][x_q * 2 + 1] = xw1;
            if (x_q == 0) smem_xd[x_m] = xscale;
            __syncthreads();

            int isum[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) isum[r][c] = 0;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                int wv[4], xv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) wv[r] = smem_w[rows[r]][kk];
#pragma unroll
                for (int c = 0; c < 4; ++c) xv[c] = smem_x[toks[c]][kk];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        isum[r][c] = __dp4a(wv[r], xv[c], isum[r][c]);
            }
            float xd[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) xd[c] = smem_xd[toks[c]];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ws = (int)smem_ws[rows[r]][0];
                const float wdr = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t *>(smem_blk[rows[r]] + 108)));
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    fsum[r][c] += (float)(isum[r][c] * ws) * wdr * xd[c];
            }

#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) isum[r][c] = 0;
#pragma unroll
            for (int kk = 4; kk < 8; ++kk) {
                int wv[4], xv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) wv[r] = smem_w[rows[r]][kk];
#pragma unroll
                for (int c = 0; c < 4; ++c) xv[c] = smem_x[toks[c]][kk];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        isum[r][c] = __dp4a(wv[r], xv[c], isum[r][c]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ws = (int)smem_ws[rows[r]][1];
                const float wdr = __half2float(__ushort_as_half(
                    *reinterpret_cast<const uint16_t *>(smem_blk[rows[r]] + 108)));
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    fsum[r][c] += (float)(isum[r][c] * ws) * wdr * xd[c];
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int gr = n0 + rows[r];
        if (gr >= n_out) continue;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int tt = t0 + toks[c];
            if (tt >= n_tok) continue;
            if (scatter)
                y[(size_t)out_idx[tt] * n_out + gr] += out_w[tt] * fsum[r][c];
            else
                y[(size_t)tt * n_out + gr] = fsum[r][c];
        }
    }
}

// Batched Q8_1 (one thread per 32-block, one grid.y per token). Bit-identical
// per block to qwen4_quant_q8_1 / avx2_moe_quantize_q8_1 (amax/127, id=127/amax,
// round-half-even, clamp [-128,127]) so gemm_q4_0_soa matches the per-token gemv.
// grid = (ceil(nb/256), n_tok), block = 256.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_quant_q8_1_batch(const float *__restrict__ x, int8_t *__restrict__ q,
                       float *__restrict__ d, int n_tok, int n) {
    const int nb = n >> 5;
    const int t = blockIdx.y;
    if (t >= n_tok) return;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;

    const float *xb = x + (size_t)t * n + (size_t)b * 32;
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xb[j]));
    float *dq = d + (size_t)t * nb + b;
    int8_t *qq = q + (size_t)t * n + (size_t)b * 32;
    if (amax == 0.0f) {
        *dq = 0.0f;
        for (int j = 0; j < 32; ++j) qq[j] = 0;
        return;
    }
    const float db = amax / 127.0f;
    const float id = 127.0f / amax;
    for (int j = 0; j < 32; ++j) {
        int v = __float2int_rn(xb[j] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        qq[j] = (int8_t)v;
    }
    *dq = db;
}

// Batched shared-expert gate: y[t][i] *= sigmoid(w . x_t). grid = n_tok blocks of
// 256. Weights are GPU Q4_0 SoA; q8/d8 are the batched Q8_1 from the gate/up
// pass (or a fresh qwen4_quant_q8_1_batch of x).
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_shared_expert_gate_batch(const uint8_t *__restrict__ w,
                               const int8_t *__restrict__ q8,
                               const float *__restrict__ d8,
                               float *__restrict__ y, int n_tok, int n) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    const int nb = n >> 5;
    const int tid = threadIdx.x;
    const uint8_t *qs = w;
    const uint16_t *dp = reinterpret_cast<const uint16_t *>(w + (size_t)nb * 16);
    const int8_t *qt = q8 + (size_t)t * n;
    const float *dt = d8 + (size_t)t * nb;

    float acc = 0.0f;
    for (int b = tid; b < nb; b += blockDim.x)
        acc += (float)q4_dot32_soa(qs + (size_t)b * 16, qt + ((size_t)b << 5)) *
               q4_scale_soa(dp + b) * dt[b];
    acc = warp_sum(acc);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += red[i];
        red[0] = 1.0f / (1.0f + __expf(-s));
    }
    __syncthreads();
    const float g = red[0];
    float *yt = y + (size_t)t * n;
    for (int i = tid; i < n; i += blockDim.x) yt[i] *= g;
}

// Fused SiLU(gate)*up -> Q8_K. grid = (n_ff/256, n_tok), block = 256.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_swiglu_quant_q8k(const float *__restrict__ g, const float *__restrict__ u,
                       uint8_t *__restrict__ out, int n_tok, int n_ff) {
    const int nb = n_ff >> 8;
    const int t = blockIdx.y;
    const int k = blockIdx.x;
    if (t >= n_tok) return;
    const int tid = threadIdx.x;
    const size_t off = (size_t)t * n_ff + (size_t)k * 256;

    __shared__ int8_t sq[256];
    __shared__ float ared[8];

    const float gv = g[off + tid];
    const float v = (gv / (1.0f + __expf(-gv))) * u[off + tid];   /* silu * up */
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) ared[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(ared[0], ared[1]), fmaxf(ared[2], ared[3])),
                       fmaxf(fmaxf(ared[4], ared[5]), fmaxf(ared[6], ared[7])));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(v * id);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    sq[tid] = (int8_t)q;

    uint8_t *o = out + ((size_t)t * nb + k) * PF_Q8K_BYTES;
    if (tid == 0) *reinterpret_cast<float *>(o) = d;
    __syncthreads();
    o[4 + tid] = (uint8_t)sq[tid];
    if (tid < 16) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += (int)sq[tid * 16 + i];
        *reinterpret_cast<int16_t *>(o + 260 + tid * 2) = (int16_t)sum;
    }
}

// Batched Gated DeltaNet: one block per v-head, 8 warps, 16 v-rows/warp. Each
// lane holds k4 = k[4l..] and every one of its warp's 16 rows' state float4 for
// the whole `b`-step chunk, so S is read and written exactly once per chunk
// instead of once per token. Per token the gated RMSNorm needs all 128 v-rows,
// so o is staged in shared and finished after a single __syncthreads().
// grid = (QWEN4_GDN_HV), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_gdn_step_batch(float *__restrict__ S,        // [HV][hd][hd] FP32
                     const float *__restrict__ q,  // [b][HK][hd]
                     const float *__restrict__ k,
                     const float *__restrict__ v,  // [b][HV][hd]
                     const float *__restrict__ decay, // [b][HV]
                     const float *__restrict__ beta,
                     const float *__restrict__ z,  // [b][HV][hd]
                     const float *__restrict__ norm_w, // [hd]
                     float *__restrict__ y,        // [b][HV][hd]
                     int b, float eps) {
    const int HV = QWEN4_GDN_HV, HK = QWEN4_GDN_HK, hd = QWEN4_GDN_HEAD_DIM;
    const int hv = blockIdx.x;
    const int hk = hv >> 1;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    float *Sh = S + (size_t)hv * hd * hd;
    __shared__ float so[QWEN4_GDN_HEAD_DIM];
    __shared__ float red[QWEN4_GDN_HEAD_DIM / 32];

    float4 s4[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = warp + i * 8;
        s4[i] = __ldg(reinterpret_cast<const float4 *>(Sh + (size_t)r * hd) + lane);
    }

    for (int tt = 0; tt < b; ++tt) {
        const float *qh = q + ((size_t)tt * HK + hk) * hd;
        const float *kh = k + ((size_t)tt * HK + hk) * hd;
        const float4 k4 = __ldg(reinterpret_cast<const float4 *>(kh) + lane);
        const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qh) + lane);
        const float dec = decay[(size_t)tt * HV + hv];
        const float bet = beta[(size_t)tt * HV + hv];
        const float *vt = v + ((size_t)tt * HV + hv) * hd;

#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r = warp + i * 8;
            const float svr = __ldg(vt + r);
            s4[i].x *= dec; s4[i].y *= dec; s4[i].z *= dec; s4[i].w *= dec;
            float vhat = warp_sum_all(s4[i].x * k4.x + s4[i].y * k4.y +
                                      s4[i].z * k4.z + s4[i].w * k4.w);
            const float dv = bet * (svr - vhat);
            s4[i].x += dv * k4.x; s4[i].y += dv * k4.y;
            s4[i].z += dv * k4.z; s4[i].w += dv * k4.w;
            const float ov = warp_sum_all(s4[i].x * q4.x + s4[i].y * q4.y +
                                          s4[i].z * q4.z + s4[i].w * q4.w);
            if (lane == 0) so[r] = ov;
        }
        __syncthreads();

        /* gated RMSNorm over all 128 v-dims of this token */
        float ss = (t < hd) ? so[t] * so[t] : 0.0f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
        if ((t & 31) == 0) red[t >> 5] = ss;
        __syncthreads();
        if (t == 0) {
            float sm = 0.0f;
#pragma unroll
            for (int i = 0; i < (int)(QWEN4_GDN_HEAD_DIM / 32); ++i) sm += red[i];
            red[0] = rsqrtf(sm / (float)hd + eps);
        }
        __syncthreads();
        if (t < hd) {
            const size_t yo = ((size_t)tt * HV + hv) * hd + t;
            y[yo] = so[t] * red[0] * norm_w[t] * (1.0f / (1.0f + __expf(-z[yo])));
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int r = warp + i * 8;
        reinterpret_cast<float4 *>(Sh + (size_t)r * hd)[lane] = s4[i];
    }
}

// ------------------------------------------------------- batched routed MoE
//
// The decode path used to launch 4*kk + 2 tiny kernels per layer (one Q3_K GEMV
// per expert per projection). At kk = 3.5 that is ~679 launches/token of
// 39/24 GB/s latency-bound work. These four kernels cover every active slot in
// one launch each, with a fixed 8-slot grid so the shape never depends on the
// routing (`meta[0]` = kk, early exit for slot >= kk). The per-row dot is the
// exact qwen4_gemm_q3k single-token body, and the combine reproduces the old
// zero + per-expert scatter-accumulate + add_residual fp32 order, so the result
// is bit-identical.

// qwen4_moe_gate_up: grid = (ceil(n_out/8), 8, 2), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_moe_gate_up(const uint8_t *__restrict__ w_pool,
                  const int *__restrict__ meta,
                  const uint8_t *__restrict__ xq8k,
                  float *__restrict__ gu,
                  int n_in, int n_out, int expert_stride, int gu_off) {
    const int slot = blockIdx.y;
    if (slot >= meta[0]) return;
    const int which = blockIdx.z;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int r = blockIdx.x * (blockDim.x >> 5) + warp;
    if (r >= n_out) return;
    const int nb = n_in >> 8;

    __shared__ __align__(16) uint8_t smem[8][8][112];
    uint8_t (*wsm)[112] = smem[warp];

    const uint8_t *w = w_pool + (size_t)meta[2 + slot] * expert_stride +
                       (size_t)which * gu_off;
    const uint8_t *wrow = w + (size_t)r * nb * 110;

    const int s0 = lane >> 2;
    const int p = (lane & 3) << 2;
    const int half = s0 & 1;
    const int shift = ((s0 >> 1) & 3) * 2;
    const int cbit = s0 >> 1;
    const int qs_off = 32 + half * 16 + p;
    const int hm_off = half * 16 + p;
    const int xoff = (s0 >> 1) * 32 + half * 16 + p;

    for (int k = 0; k < nb; ++k) {
        const uint16_t *s16 = reinterpret_cast<const uint16_t *>(wrow + (size_t)k * 110);
        uint16_t *d16 = reinterpret_cast<uint16_t *>(wsm[k]);
        d16[lane] = s16[lane];
        if (lane < 23) d16[lane + 32] = s16[lane + 32];
    }
    __syncwarp();

    float f = 0.0f;
    for (int k = 0; k < nb; ++k) {
        const uint8_t *blk = wsm[k];
        uint32_t sa0, sa1, sa2, sa3;
        q3k_scale_words(blk, sa0, sa1, sa2, sa3);
        const int sc0 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0);
        const int sc1 = q3k_scale_pick(sa0, sa1, sa2, sa3, s0 + 8);
        const uint32_t q0 = *reinterpret_cast<const uint32_t *>(blk + qs_off);
        const uint32_t q1 = *reinterpret_cast<const uint32_t *>(blk + qs_off + 32);
        const uint32_t h = *reinterpret_cast<const uint32_t *>(blk + hm_off);
        const uint32_t u0 = ((q0 >> shift) & 0x03030303u) | (((h >> cbit) & 0x01010101u) << 2);
        const uint32_t u1 =
            ((q1 >> shift) & 0x03030303u) | (((h >> (cbit + 4)) & 0x01010101u) << 2);
        const int w0 = (int)(((u0 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
        const int w1 = (int)(((u1 | 0x80808080u) - 0x04040404u) ^ 0x80808080u);
        const uint8_t *xb = xq8k + (size_t)k * PF_Q8K_BYTES;
        const float xd = *reinterpret_cast<const float *>(xb);
        const int8_t *xq = reinterpret_cast<const int8_t *>(xb + 4);
        const int a0 = *reinterpret_cast<const int *>(xq + xoff);
        const int a1 = *reinterpret_cast<const int *>(xq + xoff + 128);
        const int pk = sc0 * __dp4a(w0, a0, 0) + sc1 * __dp4a(w1, a1, 0);
        f += (float)pk * q3k_d(blk) * xd;
    }
    f = warp_sum(f);
    if (lane == 0) gu[(size_t)(which * 8 + slot) * n_out + r] = f;
}

// qwen4_moe_swiglu_quant: grid = (n_ff/256, 8), block = 256.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_moe_swiglu_quant(const float *__restrict__ gu, uint8_t *__restrict__ mid,
                       const int *__restrict__ meta, int n_ff) {
    const int slot = blockIdx.y;
    if (slot >= meta[0]) return;
    const int nb = n_ff >> 8;
    const int k = blockIdx.x;
    if (k >= nb) return;
    const int tid = threadIdx.x;
    const size_t goff = (size_t)slot * n_ff + (size_t)k * 256;
    const size_t uoff = (size_t)(8 + slot) * n_ff + (size_t)k * 256;

    __shared__ int8_t sq[256];
    __shared__ float ared[8];

    const float gv = gu[goff + tid];
    const float v = (gv / (1.0f + __expf(-gv))) * gu[uoff + tid]; /* silu * up */
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, o));
    if ((tid & 31) == 0) ared[tid >> 5] = a;
    __syncthreads();
    float amax = fmaxf(fmaxf(fmaxf(ared[0], ared[1]), fmaxf(ared[2], ared[3])),
                       fmaxf(fmaxf(ared[4], ared[5]), fmaxf(ared[6], ared[7])));
    const float d = amax / 127.0f;
    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = (int)nearbyintf(v * id);
    q = q > 127 ? 127 : (q < -128 ? -128 : q);
    sq[tid] = (int8_t)q;

    uint8_t *o = mid + ((size_t)slot * nb + k) * PF_Q8K_BYTES;
    if (tid == 0) *reinterpret_cast<float *>(o) = d;
    __syncthreads();
    o[4 + tid] = (uint8_t)sq[tid];
    if (tid < 16) {
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum += (int)sq[tid * 16 + i];
        *reinterpret_cast<int16_t *>(o + 260 + tid * 2) = (int16_t)sum;
    }
}

// qwen4_moe_combine: grid = (ceil(n/256), 1), block = 256. y_gpu already holds
// the ordered per-expert weighted accumulation (the down GEMV is still issued
// once per slot, in slot order, so the fp32 sum is unchanged).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_moe_combine(const float *__restrict__ y_shared,
                  const float *__restrict__ y_delta,
                  const float *__restrict__ y_gpu,
                  const int *__restrict__ meta,
                  float *__restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = meta[1] ? (y_delta[i] + y_gpu[i]) : y_gpu[i];
    out[i] = y_shared[i] + t;
}

// ---------------------------------------------------------- B6c GDN batching
//
// Prefill GDN micro-chunk helpers. Each one is the exact single-token body
// with a sequential token loop (conv/state) or a token grid dimension, keeping
// the fp32 expression and reduction order identical.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_conv_step_batch(float *__restrict__ ring, const float *__restrict__ w,
                      const float *__restrict__ x, float *__restrict__ y,
                      int n_tok, int nch, int k) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= nch) return;
    float *r = ring + (size_t)c * (k - 1);
    const float *wc = w + (size_t)c * k;
    for (int tt = 0; tt < n_tok; ++tt) {
        const float xc = x[(size_t)tt * nch + c];
        float a = xc * wc[k - 1];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (j < k - 1) a += r[j] * wc[j];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (j + 1 < k - 1) r[j] = r[j + 1];
        }
        r[k - 2] = xc;
        y[(size_t)tt * nch + c] = a / (1.0f + __expf(-a));
    }
}

extern "C" __global__ void __launch_bounds__(128, 2)
qwen4_gdn_l2norm_batch(float *__restrict__ qkv, int keydim, int n_tok,
                       int qkv_stride, int n_heads, int head_dim, float eps) {
    __shared__ float red[8];
    const int g = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int t = threadIdx.x;
    float *qg = qkv + (size_t)tok * qkv_stride + (size_t)g * head_dim;
    float *kg = qg + keydim;
    float sq = warp_sum(qg[t] * qg[t]);
    float sk = warp_sum(kg[t] * kg[t]);
    if ((t & 31) == 0) {
        red[t >> 5] = sq;
        red[4 + (t >> 5)] = sk;
    }
    __syncthreads();
    if (t == 0) {
        float a = 0.0f, b = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) {
            a += red[i];
            b += red[4 + i];
        }
        red[0] = rsqrtf(a + eps) * rsqrtf((float)head_dim);
        red[1] = rsqrtf(b + eps);
    }
    __syncthreads();
    qg[t] = qg[t] * red[0];
    kg[t] = kg[t] * red[1];
}

extern "C" __global__ void __launch_bounds__(32, 1)
qwen4_gdn_gates_batch(const float *__restrict__ a, const float *__restrict__ b,
                      const float *__restrict__ a_log,
                      const float *__restrict__ dt_bias,
                      float *__restrict__ decay, float *__restrict__ beta,
                      int n_tok, int n) {
    const int tok = blockIdx.x;
    if (tok >= n_tok) return;
    const int h = threadIdx.x;
    if (h >= n) return;
    const float av = a[(size_t)tok * n + h];
    const float bv = b[(size_t)tok * n + h];
    const float x = av + dt_bias[h];
    const float sp = x > 20.0f ? x : log1pf(__expf(x));
    const float g = -__expf(a_log[h]) * sp;
    decay[(size_t)tok * n + h] = __expf(g);
    beta[(size_t)tok * n + h] = 1.0f / (1.0f + __expf(-bv));
}

extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_gdn_step_batch_v2(float *__restrict__ S,
                        const float *__restrict__ q,
                        const float *__restrict__ k,
                        const float *__restrict__ v,
                        int t_stride,
                        const float *__restrict__ decay,
                        const float *__restrict__ beta,
                        float *__restrict__ out, int bn) {
    const int HV = QWEN4_GDN_HV, hd = QWEN4_GDN_HEAD_DIM;
    const int hv = blockIdx.x;
    const int tile = blockIdx.y;
    const int hk = hv >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = tile * 32 + warp * 4;

    float4 s4[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        s4[r] = __ldg(reinterpret_cast<const float4 *>(
                    S + ((size_t)hv * hd + row) * hd) + lane);
    }

    for (int tt = 0; tt < bn; ++tt) {
        const float *qh = q + (size_t)tt * t_stride + (size_t)hk * hd;
        const float *kh = k + (size_t)tt * t_stride + (size_t)hk * hd;
        const float *vt = v + (size_t)tt * t_stride + (size_t)hv * hd;
        const float4 k4 = __ldg(reinterpret_cast<const float4 *>(kh) + lane);
        const float4 q4 = __ldg(reinterpret_cast<const float4 *>(qh) + lane);
        const float dec = decay[(size_t)tt * HV + hv];
        const float bet = beta[(size_t)tt * HV + hv];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = row0 + r;
            const float svr = __ldg(vt + row);
            s4[r].x *= dec; s4[r].y *= dec; s4[r].z *= dec; s4[r].w *= dec;
            float vhat = warp_sum_all(s4[r].x * k4.x + s4[r].y * k4.y +
                                      s4[r].z * k4.z + s4[r].w * k4.w);
            const float dv = bet * (svr - vhat);
            s4[r].x += dv * k4.x; s4[r].y += dv * k4.y;
            s4[r].z += dv * k4.z; s4[r].w += dv * k4.w;
            const float ov = warp_sum_all(s4[r].x * q4.x + s4[r].y * q4.y +
                                          s4[r].z * q4.z + s4[r].w * q4.w);
            if (lane == 0)
                out[((size_t)tt * HV + hv) * hd + row] = ov;
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = row0 + r;
        reinterpret_cast<float4 *>(S + ((size_t)hv * hd + row) * hd)[lane] = s4[r];
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_gdn_norm_gate_batch(float *__restrict__ o, const float *__restrict__ z,
                          const float *__restrict__ norm_w, int bn, float eps) {
    const int hv = blockIdx.x;
    const int tt = blockIdx.y;
    if (tt >= bn) return;
    const int hd = QWEN4_GDN_HEAD_DIM;
    const int t = threadIdx.x;
    __shared__ float red[8];
    float *ot = o + ((size_t)tt * QWEN4_GDN_HV + hv) * hd;
    const float *zt = z + ((size_t)tt * QWEN4_GDN_HV + hv) * hd;
    float ss = (t < hd) ? ot[t] * ot[t] : 0.0f;
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += red[i];
        red[0] = rsqrtf(s / (float)hd + eps);
    }
    __syncthreads();
    if (t < hd)
        ot[t] = ot[t] * red[0] * norm_w[t] * (1.0f / (1.0f + __expf(-zt[t])));
}
