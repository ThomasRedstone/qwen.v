// hc_mix_sm61.cu — HyperConnection low-rank mixer (343 M params in total,
// ~20% of dense decode traffic) and the four-stream residual update.
//
// Verified against transformers' Qwen4MoeTextGatedResidual. With
//   xn   = grouped RMSNorm(h, group = hidden_size)          # (1 + w)
//   mid  = silu(W_down @ xn / hc_count)                     # [hc_lowrank]
//   u    = sigmoid(W_up @ mid)                              # [hc_count*D]
//   m[j] = mean_s u[s, j] * xn[s, j]                        # [D]
//   inj  = 2 * sigmoid(W_inject @ xn / hc_count)            # [hc_count]
// the decoder layer runs the block on m, then
//   h[s, j] = h[s, j] + inj[s] * block_out[j]
//
// The three GEMV-shaped pieces stay separate launches: a fused single-block
// version cannot fill 5 SMs for the 8192-wide up-projection, and the 1 KiB
// bottleneck round trip is cheaper than that idle time.
//
// Norm is NOT applied here: callers run qwen4_rmsnorm_grouped_f32 first and
// feed xn to both the down projection and the injection.

#include "common_sm61.cuh"
#include "api.h"

static_assert(QWEN4_HC_STREAMS * QWEN4_D_MODEL == 8192,
              "hc input width must be HC_STREAMS * D_MODEL");
static_assert(QWEN4_HC_LOWRANK == 256, "hc_down assumes a 256-wide bottleneck");

// b[row] = silu((W_down[row, :] . xn) / hc_count), row in [0, 256).
//
// Rows are split 4-per-warp with 8 lanes each: a lane owns one 16-byte Q4_0
// SoA block per step, so a warp's 8 lanes read a contiguous 128-byte run of a
// row (one cache line) instead of 8 rows 4 KiB apart. The old 1-thread/row
// form touched one 32-byte sector per 16-byte load and ran 1 block on 1 SM.
__device__ __forceinline__ float q4_soa_row_part(const uint8_t *rowqs,
                                                const uint16_t *rowd,
                                                const int8_t *q8,
                                                const float *d8,
                                                int nb, int lane8) {
    float acc = 0.0f;
    for (int b = lane8; b < nb; b += 8) {
        const int s = q4_dot32_soa(rowqs + (size_t)b * 16, q8 + ((size_t)b << 5));
        acc += (float)s * q4_scale_soa(rowd + b) * __ldg(d8 + b);
    }
    return acc;
}

// Sum a value across the 8 lanes that own one row (width 8 keeps groups apart).
__device__ __forceinline__ float row_reduce8(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    return v;
}

extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_down(const uint8_t *__restrict__ w,
              const int8_t *__restrict__ q8,
              const float *__restrict__ d8,
              int n_in, int n_out,
              float *__restrict__ bn) {
    const int t = threadIdx.x;
    const int rl = (t & 31) & 7;   /* lane inside its row */
    const int rw = (t & 31) >> 3;  /* row inside the warp */
    const int row = blockIdx.x * 32 + (t >> 5) * 4 + rw;
    const int nb = n_in >> 5;
    const int r = row < n_out ? row : 0;

    const uint8_t *rowqs = w + (size_t)r * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w + (size_t)n_out * (size_t)nb * 16) +
                           (size_t)r * nb;

    const float acc = row_reduce8(q4_soa_row_part(rowqs, rowd, q8, d8, nb, rl));
    if (row < n_out && rl == 0) bn[row] = silu(acc / (float)QWEN4_HC_STREAMS);
}

// y[row] = sigmoid(W_up[row, :] . mid), row in [0, 8192).
// nb = 8 here, so each lane consumes exactly one block and the 3-step shuffle
// replaces what used to be 1 warp/row with 24 of 32 lanes idle.
extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_up(const uint8_t *__restrict__ w,
            const int8_t *__restrict__ q8,
            const float *__restrict__ d8,
            int n_in, int n_out,
            float *__restrict__ y) {
    const int t = threadIdx.x;
    const int rl = (t & 31) & 7;
    const int rw = (t & 31) >> 3;
    const int row = blockIdx.x * 32 + (t >> 5) * 4 + rw;
    const int nb = n_in >> 5;
    const int r = row < n_out ? row : 0;

    const uint8_t *rowqs = w + (size_t)r * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w + (size_t)n_out * (size_t)nb * 16) +
                           (size_t)r * nb;

    const float acc = row_reduce8(q4_soa_row_part(rowqs, rowd, q8, d8, nb, rl));
    if (row < n_out && rl == 0) y[row] = 1.0f / (1.0f + __expf(-acc));
}

// mixed[j] = mean over streams of u[s, j] * xn[s, j]
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_reduce(const float *__restrict__ u, const float *__restrict__ xn,
                float *__restrict__ mixed, int d, int streams) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) acc += u[(size_t)s * d + j] * xn[(size_t)s * d + j];
    mixed[j] = acc / (float)streams;
}

// inj[s] = 2 * sigmoid((W_inject[s, :] . xn) / hc_count). Q4_0 weights x Q8_1 xn.
// grid.x = hc_count (one block per stream), block = 256.
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_hc_inject(const uint8_t *__restrict__ w, const int8_t *__restrict__ q8,
                const float *__restrict__ d8, float *__restrict__ inj,
                int n, int streams) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    const int nb = n >> 5;
    const int t = threadIdx.x;
    const uint8_t *row = w + (size_t)s * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(w + (size_t)streams * (size_t)nb * 16)
                           + (size_t)s * nb;

    float acc = 0.0f;
    for (int b = t; b < nb; b += blockDim.x) {
        acc += (float)q4_dot32_soa(row + (size_t)b * 16, q8 + ((size_t)b << 5)) * q4_scale_soa(rowd + b) * d8[b];
    }
    acc = warp_sum(acc);
    if ((t & 31) == 0) red[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
        inj[s] = 2.0f / (1.0f + __expf(-sum / (float)streams));
    }
}

// h[s, j] += inj[s] * y[j]. grid covers hc_count * d.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_post(float *__restrict__ h, const float *__restrict__ inj,
              const float *__restrict__ y, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = d * QWEN4_HC_STREAMS;
    if (i >= total) return;
    const int s = i / d;
    h[i] += inj[s] * y[i - s * d];
}

// ---------------------------------------------------------------- fused glue
//
// Phase 7b: the GGUF HC block ran 16 small kernels per layer (7 in each hc_pre,
// 1 in each hc_post). Each chain below is fused into one launch with the exact
// same fp32 arithmetic, so the intermediate values are unchanged.

// Grouped RMSNorm -> xn, then Q8_1 quantise xn (was rmsnorm_grouped + quant_q8_1).
// One CTA per group; threads 0..group/32 each own one 32-element block, quantised
// with qwen4_quant_q8_1's exact arithmetic (amax/127, 127/amax, round-half-even).
extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_hc_norm_quant(const float *__restrict__ x, const float *__restrict__ w,
                    float *__restrict__ y, int8_t *__restrict__ q,
                    float *__restrict__ d, float *__restrict__ s,
                    int n_groups, int group, float eps) {
    __shared__ float red[32];
    const int g = blockIdx.x;
    const int t = threadIdx.x;
    const float *xg = x + (size_t)g * group;
    float *yg = y + (size_t)g * group;
    const float *wg = w + (size_t)g * group;

    float ss = 0.0f;
    for (int i = t; i < group; i += blockDim.x) ss += xg[i] * xg[i];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
        red[0] = rsqrtf(sum / (float)group + eps);
    }
    __syncthreads();

    const float sc = red[0];
    for (int i = t; i < group; i += blockDim.x) yg[i] = xg[i] * sc * (1.0f + wg[i]);
    __syncthreads();

    const int nb = group >> 5;
    if (t >= nb) return;
    const int boff = g * nb + t;
    const float *xb = yg + (size_t)t * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(xb[j]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        d[boff] = 0.0f;
        s[boff] = 0.0f;
        for (int j = 0; j < 32; ++j) q[(size_t)boff * 32 + j] = 0;
        return;
    }
    const float db = amax / 127.0f;
    const float id = 127.0f / amax;
    int isum = 0;
    for (int j = 0; j < 32; ++j) {
        int v = __float2int_rn(xb[j] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        q[(size_t)boff * 32 + j] = (int8_t)v;
        isum += v;
    }
    d[boff] = db;
    s[boff] = db * (float)isum;
}

// inj[s] = 2*sigmoid(down[low+s]*inv); down[i] = silu(down[i]*inv) for i < low;
// then Q8_1 quantise down[0..low). Was sigmoid_scale + silu_scale + quant_q8_1.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_down_split(float *__restrict__ down, float *__restrict__ inj,
                    int8_t *__restrict__ q, float *__restrict__ d,
                    float *__restrict__ s, int low, int streams, float inv) {
    const int t = threadIdx.x;
    if (blockIdx.x != 0) return;
    if (t < streams) inj[t] = 2.0f / (1.0f + __expf(-down[low + t] * inv));
    __syncthreads();
    if (t < low) down[t] = silu(down[t] * inv);
    __syncthreads();

    const int nb = low >> 5;
    if (t >= nb) return;
    const float *xb = down + (size_t)t * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(xb[j]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        d[t] = 0.0f;
        s[t] = 0.0f;
        for (int j = 0; j < 32; ++j) q[(size_t)t * 32 + j] = 0;
        return;
    }
    const float db = amax / 127.0f;
    const float id = 127.0f / amax;
    int isum = 0;
    for (int j = 0; j < 32; ++j) {
        int v = __float2int_rn(xb[j] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        q[(size_t)t * 32 + j] = (int8_t)v;
        isum += v;
    }
    d[t] = db;
    s[t] = db * (float)isum;
}

// mixed[j] = mean_s sigmoid(u[s,j]) * xn[s,j]. Was sigmoid_scale(1,1) +
// hc_reduce; the sigmoid is never materialised, so the products are identical.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_sig_reduce(const float *__restrict__ u, const float *__restrict__ xn,
                    float *__restrict__ mixed, int d, int streams) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) {
        const float g = 1.0f / (1.0f + __expf(-u[(size_t)s * d + j]));
        acc += g * xn[(size_t)s * d + j];
    }
    mixed[j] = acc / (float)streams;
}

// ------------------------------------------------------------- B1 fusions
//
// The decode HC block is a chain of tiny dependent kernels: each hop costs a
// full launch-to-completion latency (~6 us on the GP107) even though it moves
// only a few KiB. These three kernels remove hops without changing a single
// fp32 operation, so the results are bit-identical.

// qwen4_hc_down + qwen4_hc_inject in one launch (both read the same Q8_1
// activations). blockIdx < down_blocks runs the bottleneck rows; the next
// `streams` blocks run the injection reduction exactly as qwen4_hc_inject.
extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_down_inj(const uint8_t *__restrict__ w_down,
                  const uint8_t *__restrict__ w_inj,
                  const int8_t *__restrict__ q8,
                  const float *__restrict__ d8,
                  int n_in, int n_out,
                  float *__restrict__ bn,
                  float *__restrict__ inj,
                  int streams) {
    const int nb = n_in >> 5;
    const int down_blocks = (n_out + 31) >> 5;
    const int t = threadIdx.x;

    if (blockIdx.x >= (unsigned)down_blocks) {
        __shared__ float red[32];
        const int s = blockIdx.x - down_blocks;
        const uint8_t *row = w_inj + (size_t)s * (size_t)nb * 16;
        const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                                   w_inj + (size_t)streams * (size_t)nb * 16) +
                               (size_t)s * nb;
        float acc = 0.0f;
        for (int b = t; b < nb; b += blockDim.x) {
            acc += (float)q4_dot32_soa(row + (size_t)b * 16, q8 + ((size_t)b << 5)) *
                   q4_scale_soa(rowd + b) * d8[b];
        }
        acc = warp_sum(acc);
        if ((t & 31) == 0) red[t >> 5] = acc;
        __syncthreads();
        if (t == 0) {
            float sum = 0.0f;
            for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
            inj[s] = 2.0f / (1.0f + __expf(-sum / (float)streams));
        }
        return;
    }

    const int rl = (t & 31) & 7;
    const int rw = (t & 31) >> 3;
    const int row = blockIdx.x * 32 + (t >> 5) * 4 + rw;
    const int r = row < n_out ? row : 0;
    const uint8_t *rowqs = w_down + (size_t)r * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w_down + (size_t)n_out * (size_t)nb * 16) +
                           (size_t)r * nb;
    const float acc = row_reduce8(q4_soa_row_part(rowqs, rowd, q8, d8, nb, rl));
    if (row < n_out && rl == 0) bn[row] = silu(acc / (float)QWEN4_HC_STREAMS);
}

// mixed[j] = mean_s u[s,j] * xn[s,j], then Q8_1 of `mixed`. One CTA covers 256
// mixed elements = 8 quant blocks; the mixed values go through shared memory so
// the quantiser sees exactly the fp32 values qwen4_quant_q8_1 would have read.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_reduce_quant(const float *__restrict__ u, const float *__restrict__ xn,
                      float *__restrict__ mixed, int8_t *__restrict__ q,
                      float *__restrict__ dq, float *__restrict__ sq,
                      int n, int streams) {
    __shared__ float sh[256];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    if (j < n) {
        for (int s = 0; s < streams; ++s) acc += u[(size_t)s * n + j] * xn[(size_t)s * n + j];
        acc = acc / (float)streams;
        mixed[j] = acc;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();

    const int nb_local = blockDim.x >> 5;
    const int tq = threadIdx.x;
    if (tq >= nb_local) return;
    const int boff = blockIdx.x * nb_local + tq;
    if (boff * 32 >= n) return;
    const float *xb = &sh[tq * 32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float a = fabsf(xb[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        dq[boff] = 0.0f;
        sq[boff] = 0.0f;
        for (int i = 0; i < 32; ++i) q[(size_t)boff * 32 + i] = 0;
        return;
    }
    const float db = amax / 127.0f;
    const float id = 127.0f / amax;
    int isum = 0;
    for (int i = 0; i < 32; ++i) {
        int v = __float2int_rn(xb[i] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        q[(size_t)boff * 32 + i] = (int8_t)v;
        isum += v;
    }
    dq[boff] = db;
    sq[boff] = db * (float)isum;
}

// ------------------------------------------------------------- B6c batching
//
// Prefill micro-chunk variants of the HC chain above. One launch covers all
// `bn` tokens instead of one launch per token; every kernel keeps the exact
// fp32 expression and reduction order of its single-token counterpart so
// prefill stays bit-identical to the per-token decode path.

extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_hc_norm_quant_batch(const float *__restrict__ x, const float *__restrict__ w,
                          float *__restrict__ y, int8_t *__restrict__ q,
                          float *__restrict__ d, int n_tok, int n_groups,
                          int group, float eps) {
    __shared__ float red[32];
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int g = blockIdx.x;
    const int t = threadIdx.x;
    const size_t token_elems = (size_t)n_groups * (size_t)group;
    const float *xg = x + (size_t)tok * token_elems + (size_t)g * group;
    float *yg = y + (size_t)tok * token_elems + (size_t)g * group;
    const float *wg = w + (size_t)g * group;

    float ss = 0.0f;
    for (int i = t; i < group; i += blockDim.x) ss += xg[i] * xg[i];
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
        red[0] = rsqrtf(sum / (float)group + eps);
    }
    __syncthreads();
    const float sc = red[0];
    for (int i = t; i < group; i += blockDim.x) yg[i] = xg[i] * sc * (1.0f + wg[i]);
    __syncthreads();

    const int nb = group >> 5;
    if (t >= nb) return;
    const int boff = (tok * n_groups + g) * nb + t;
    const float *xb = yg + (size_t)t * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(xb[j]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        d[boff] = 0.0f;
        for (int j = 0; j < 32; ++j) q[(size_t)boff * 32 + j] = 0;
        return;
    }
    const float db = amax / 127.0f;
    const float id = 127.0f / amax;
    for (int j = 0; j < 32; ++j) {
        int v = __float2int_rn(xb[j] * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        q[(size_t)boff * 32 + j] = (int8_t)v;
    }
    d[boff] = db;
}

extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_down_batch(const uint8_t *__restrict__ w,
                    const int8_t *__restrict__ q8,
                    const float *__restrict__ d8,
                    int n_in, int n_out, int n_tok,
                    float *__restrict__ bn) {
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int t = threadIdx.x;
    const int rl = (t & 31) & 7;
    const int rw = (t & 31) >> 3;
    const int row = blockIdx.x * 32 + (t >> 5) * 4 + rw;
    const int nb = n_in >> 5;
    const int r = row < n_out ? row : 0;
    const uint8_t *rowqs = w + (size_t)r * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w + (size_t)n_out * (size_t)nb * 16) +
                           (size_t)r * nb;
    const int8_t *q8t = q8 + (size_t)tok * n_in;
    const float *d8t = d8 + (size_t)tok * nb;
    const float acc = row_reduce8(q4_soa_row_part(rowqs, rowd, q8t, d8t, nb, rl));
    if (row < n_out && rl == 0)
        bn[(size_t)tok * n_out + row] = silu(acc / (float)QWEN4_HC_STREAMS);
}

extern "C" __global__ void __launch_bounds__(256, 2)
qwen4_hc_inject_batch(const uint8_t *__restrict__ w,
                      const int8_t *__restrict__ q8,
                      const float *__restrict__ d8,
                      float *__restrict__ inj,
                      int n, int streams, int n_tok) {
    __shared__ float red[32];
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int s = blockIdx.x;
    const int nb = n >> 5;
    const int t = threadIdx.x;
    const uint8_t *row = w + (size_t)s * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w + (size_t)streams * (size_t)nb * 16) +
                           (size_t)s * nb;
    const int8_t *q8t = q8 + (size_t)tok * n;
    const float *d8t = d8 + (size_t)tok * nb;
    float acc = 0.0f;
    for (int b = t; b < nb; b += blockDim.x)
        acc += (float)q4_dot32_soa(row + (size_t)b * 16, q8t + ((size_t)b << 5)) *
               q4_scale_soa(rowd + b) * d8t[b];
    acc = warp_sum(acc);
    if ((t & 31) == 0) red[t >> 5] = acc;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
        inj[(size_t)tok * streams + s] = 2.0f / (1.0f + __expf(-sum / (float)streams));
    }
}

extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_up_batch(const uint8_t *__restrict__ w,
                  const int8_t *__restrict__ q8,
                  const float *__restrict__ d8,
                  int n_in, int n_out, int n_tok,
                  float *__restrict__ y) {
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int t = threadIdx.x;
    const int rl = (t & 31) & 7;
    const int rw = (t & 31) >> 3;
    const int row = blockIdx.x * 32 + (t >> 5) * 4 + rw;
    const int nb = n_in >> 5;
    const int r = row < n_out ? row : 0;
    const uint8_t *rowqs = w + (size_t)r * (size_t)nb * 16;
    const uint16_t *rowd = reinterpret_cast<const uint16_t *>(
                               w + (size_t)n_out * (size_t)nb * 16) +
                           (size_t)r * nb;
    const int8_t *q8t = q8 + (size_t)tok * n_in;
    const float *d8t = d8 + (size_t)tok * nb;
    const float acc = row_reduce8(q4_soa_row_part(rowqs, rowd, q8t, d8t, nb, rl));
    if (row < n_out && rl == 0)
        y[(size_t)tok * n_out + row] = 1.0f / (1.0f + __expf(-acc));
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_reduce_batch(const float *__restrict__ u, const float *__restrict__ xn,
                      float *__restrict__ mixed, int d, int streams, int n_tok) {
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    const float *ut = u + (size_t)tok * streams * d;
    const float *xt = xn + (size_t)tok * streams * d;
    float acc = 0.0f;
    for (int s = 0; s < streams; ++s) acc += ut[(size_t)s * d + j] * xt[(size_t)s * d + j];
    mixed[(size_t)tok * d + j] = acc / (float)streams;
}

extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_post_batch(float *__restrict__ h, const float *__restrict__ inj,
                    const float *__restrict__ y, int d, int streams, int n_tok) {
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = d * streams;
    if (i >= total) return;
    const int s = i / d;
    float *ht = h + (size_t)tok * total;
    const float *it = inj + (size_t)tok * streams;
    const float *yt = y + (size_t)tok * d;
    ht[i] += it[s] * yt[i - s * d];
}

// ------------------------------------------------------------- B8b fusions
//
// All B8b kernels keep the exact per-token fp32 expression and reduction order
// of their unfused B6c counterparts (bit-identical). The matmuls use the same
// 64-row x 32-token BK=32 register-tiled layout as pf_gemm's 2D MMQ:
//   * qwen4_hc_down_2d splits the 8192-wide K across the 8 decode lanes as
//     blockIdx.z (blocks b = z, z+8, ...), keeping all 6 SMs busy while every
//     residue partial matches the 8-lane accumulation order of hc_down_batch.
//     qwen4_hc_down_combine replays row_reduce8's tree, silu and the Q8_1
//     quant of mid.
//   * qwen4_hc_up_2d (nb = 8) stages the 8 weight blocks in bit-reversed order
//     (0,4,2,6,1,5,3,7) and accumulates the lane-pair tree so sigmoid matches
//     row_reduce8 bit for bit.

#define HC_BN2D 64
#define HC_BM2D 32
#define HC_STRIDE2D 9

static_assert(QWEN4_D_MODEL <= 2048, "post_norm_quant holds one stream in 8 regs/thread");

__device__ __forceinline__ void hc_q4_unpack_soa(const int4 v, int wv[8]) {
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

// Fused hc_post(sub-layer k) + next sub-layer's 4-stream RMSNorm + Q8_1 quant.
// Reads/updates H once instead of post(H)->H->norm(H), and emits the exact xn,
// q8 and d8 the separate qwen4_hc_post_batch + qwen4_hc_norm_quant_batch pair
// would have produced.
extern "C" __global__ void __launch_bounds__(256, 3)
qwen4_hc_post_norm_quant_batch(float *__restrict__ h,
                               const float *__restrict__ inj,
                               const float *__restrict__ y,
                               const float *__restrict__ w,
                               float *__restrict__ xn,
                               int8_t *__restrict__ q,
                               float *__restrict__ d,
                               int n_tok, int n_groups, int group, float eps) {
    __shared__ float red[32];
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int g = blockIdx.x;
    const int t = threadIdx.x;
    const size_t token_elems = (size_t)n_groups * (size_t)group;
    float *hg = h + (size_t)tok * token_elems + (size_t)g * group;
    const float *yt = y + (size_t)tok * group;
    const float inj_s = inj[(size_t)tok * n_groups + g];
    float *yg = xn + (size_t)tok * token_elems + (size_t)g * group;
    const float *wg = w + (size_t)g * group;

    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = t + k * 256;
        if (i < group) {
            const float v = hg[i] + inj_s * yt[i];
            hg[i] = v;
            vals[k] = v;
            ss += v * v;
        } else {
            vals[k] = 0.0f;
        }
    }
    ss = warp_sum(ss);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) sum += red[i];
        red[0] = rsqrtf(sum / (float)group + eps);
    }
    __syncthreads();
    const float sc = red[0];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = t + k * 256;
        if (i < group) yg[i] = vals[k] * sc * (1.0f + wg[i]);
    }
    __syncthreads();

    // One warp per 32-element Q8_1 block: coalesced read of xn, warp max, and
    // coalesced byte writes (same arithmetic as quant_q8_1).
    const int nb = group >> 5;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int nwarps = (int)(blockDim.x >> 5);
    for (int b = warp; b < nb; b += nwarps) {
        const size_t boff = (size_t)(tok * n_groups + g) * nb + b;
        const float x = yg[(size_t)b * 32 + lane];
        float amax = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        int8_t qv = 0;
        float db = 0.0f;
        if (amax != 0.0f) {
            db = amax / 127.0f;
            const float id = 127.0f / amax;
            int v = __float2int_rn(x * id);
            v = v > 127 ? 127 : (v < -128 ? -128 : v);
            qv = (int8_t)v;
        }
        q[boff * 32 + lane] = qv;
        if (lane == 0) d[boff] = db;
    }
}

// hc_down partial sums (8192 -> 256) split across the 8 decode lanes.
// grid = (ceil(n_out/64), ceil(n_tok/32), 8), block = 128.
// blockIdx.z selects the residue class of 32-weight blocks (b = z; b < nb;
// b += 8), reproducing lane z's exact fp32 accumulation order from
// qwen4_hc_down_batch; the tree reduction happens in qwen4_hc_down_combine.
extern "C" __global__ void __launch_bounds__(128, 6)
qwen4_hc_down_2d(const uint8_t *__restrict__ w,
                 const int8_t *__restrict__ q8,
                 const float *__restrict__ d8,
                 int n_in, int n_out, int n_tok,
                 float *__restrict__ part) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nb = n_in >> 5;
    const int res = blockIdx.z;
    const int t0 = blockIdx.y * HC_BM2D;
    const int n0 = blockIdx.x * HC_BN2D;

    __shared__ int smem_w[HC_BN2D][HC_STRIDE2D];
    __shared__ float smem_wd[HC_BN2D];
    __shared__ int smem_x[HC_BM2D][HC_STRIDE2D];
    __shared__ float smem_xd[HC_BM2D];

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
    const int w_row = tid;
    const int w_glob = n0 + w_row;
    const bool w_ok = tid < HC_BN2D && w_glob < n_out;
    const int a_id = tid - HC_BN2D;
    const int x_m = a_id >> 1;
    const int x_half = a_id & 1;
    const int x_glob = t0 + x_m;
    const bool x_ok = tid >= HC_BN2D && x_glob < n_tok;

    for (int b = res; b < nb; b += 8) {
        if (tid < HC_BN2D) {
            int wv[8];
            if (w_ok) {
                const int4 v = __ldg(reinterpret_cast<const int4 *>(
                    w + (size_t)w_glob * qs_row + (size_t)b * 16));
                hc_q4_unpack_soa(v, wv);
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
            if (tt < n_tok)
                part[((size_t)res * n_tok + tt) * n_out + gr] = fsum[r][c];
        }
    }
}

// Replay row_reduce8's tree over the 8 residue partials, then silu and the
// Q8_1 quantisation of mid. grid = (n_tok), block = 256 (one token per CTA;
// n_out <= 256, matching QWEN4_HC_LOWRANK).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_down_combine(const float *__restrict__ part,
                      int n_out, int n_tok,
                      float *__restrict__ mid,
                      int8_t *__restrict__ midq,
                      float *__restrict__ midd8) {
    __shared__ float sm[256];
    const int tok = blockIdx.x;
    if (tok >= n_tok) return;
    const int row = threadIdx.x;
    float m = 0.0f;
    if (row < n_out) {
        float v[8];
#pragma unroll
        for (int res = 0; res < 8; ++res)
            v[res] = part[((size_t)res * n_tok + tok) * n_out + row];
        const float a0 = v[0] + v[4];
        const float a1 = v[2] + v[6];
        const float a2 = v[1] + v[5];
        const float a3 = v[3] + v[7];
        const float acc = (a0 + a1) + (a2 + a3);
        m = silu(acc / (float)QWEN4_HC_STREAMS);
        mid[(size_t)tok * n_out + row] = m;
    }
    sm[row] = m;
    __syncthreads();

    const int nb = n_out >> 5;
    const int warp = row >> 5;
    const int lane = row & 31;
    for (int bo = warp; bo < nb; bo += 8) {
        const float x = sm[bo * 32 + lane];
        float amax = fabsf(x);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        int8_t qv = 0;
        float db = 0.0f;
        if (amax != 0.0f) {
            db = amax / 127.0f;
            const float id = 127.0f / amax;
            int v = __float2int_rn(x * id);
            v = v > 127 ? 127 : (v < -128 ? -128 : v);
            qv = (int8_t)v;
        }
        midq[(size_t)tok * n_out + bo * 32 + lane] = qv;
        if (lane == 0) midd8[(size_t)tok * nb + bo] = db;
    }
}

// hc_up (256 -> 8192, sigmoid), bit-exact to hc_up_batch's 8-lane shuffle tree.
// nb = 8, so each lane of hc_up_batch owns exactly one 32-weight block and
// row_reduce8 combines them as ((p0+p4)+(p2+p6)) + ((p1+p5)+(p3+p7)).
// grid = (ceil(n_out/64), ceil(n_tok/32)), block = 256; each thread owns a
// 4-row x 2-token tile. Blocks are visited in pair order (0,4),(2,6),(1,5),
// (3,7) so the accumulator tree matches row_reduce8's pairing.
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_up_2d(const uint8_t *__restrict__ w,
               const int8_t *__restrict__ q8,
               const float *__restrict__ d8,
               int n_in, int n_out, int n_tok,
               float *__restrict__ y) {
    const int tid = threadIdx.x;
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int nb = n_in >> 5;
    const int t0 = blockIdx.y * HC_BM2D;
    const int n0 = blockIdx.x * HC_BN2D;

    __shared__ int smem_w[HC_BN2D][HC_STRIDE2D];
    __shared__ float smem_wd[HC_BN2D];
    __shared__ int smem_x[HC_BM2D][HC_STRIDE2D];
    __shared__ float smem_xd[HC_BM2D];

    const int rows[4] = {tx, tx + 16, tx + 32, tx + 48};
    const int toks[2] = {ty * 2, ty * 2 + 1};

    const size_t qs_row = (size_t)nb * 16;
    const uint16_t *dp_base = reinterpret_cast<const uint16_t *>(
        w + (size_t)n_out * qs_row);
    const int w_row = tid;
    const int w_glob = n0 + w_row;
    const bool w_ok = tid < HC_BN2D && w_glob < n_out;
    const int a_id = tid - HC_BN2D;
    const int x_m = a_id >> 1;
    const int x_half = a_id & 1;
    const int x_glob = t0 + x_m;
    const bool x_ok = tid >= HC_BN2D && tid < 2 * HC_BN2D && x_glob < n_tok;

    float acc_l[4][2], acc_r[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            acc_l[r][c] = 0.0f;
            acc_r[r][c] = 0.0f;
        }

#pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        const int base = ((pair & 1) << 1) | ((pair >> 1) & 1);
        float p0[4][2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int b = base + half * 4;
            if (tid < HC_BN2D) {
                int wv[8];
                if (b < nb && w_ok) {
                    const int4 v = __ldg(reinterpret_cast<const int4 *>(
                        w + (size_t)w_glob * qs_row + (size_t)b * 16));
                    hc_q4_unpack_soa(v, wv);
                    smem_wd[w_row] = q4_scale_soa(dp_base + (size_t)w_glob * nb + b);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) wv[i] = 0;
                    smem_wd[w_row] = 0.0f;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) smem_w[w_row][i] = wv[i];
            } else if (tid < 2 * HC_BN2D) {
                int xv[4] = {0, 0, 0, 0};
                if (b < nb && x_ok) {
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

            int isum[4][2];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 2; ++c) isum[r][c] = 0;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int wv[4], xv[2];
#pragma unroll
                for (int r = 0; r < 4; ++r) wv[r] = smem_w[rows[r]][kk];
#pragma unroll
                for (int c = 0; c < 2; ++c) xv[c] = smem_x[toks[c]][kk];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 2; ++c)
                        isum[r][c] = __dp4a(wv[r], xv[c], isum[r][c]);
            }
            float wd[4], xd[2];
#pragma unroll
            for (int r = 0; r < 4; ++r) wd[r] = smem_wd[rows[r]];
#pragma unroll
            for (int c = 0; c < 2; ++c) xd[c] = smem_xd[toks[c]];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    // Exact rounding of hc_up_batch's FMUL + FFMA(acc=0) per
                    // lane: round(s*wd) then round(*xd), no contraction into
                    // the tree additions.
                    const float p = __fmul_rn(__fmul_rn((float)isum[r][c], wd[r]),
                                              xd[c]);
                    if (half == 0) p0[r][c] = p;
                    else p0[r][c] = __fadd_rn(p0[r][c], p);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                if (pair == 0) acc_l[r][c] = p0[r][c];
                else if (pair == 1) acc_l[r][c] = __fadd_rn(acc_l[r][c], p0[r][c]);
                else if (pair == 2) acc_r[r][c] = p0[r][c];
                else acc_r[r][c] = __fadd_rn(acc_r[r][c], p0[r][c]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int gr = n0 + rows[r];
        if (gr >= n_out) continue;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tt = t0 + toks[c];
            if (tt < n_tok) {
                const float val = __fadd_rn(acc_l[r][c], acc_r[r][c]);
                y[(size_t)tt * n_out + gr] = 1.0f / (1.0f + __expf(-val));
            }
        }
    }
}

// Fused hc_reduce (u*xn stream mean) + Q8_1 quant of the mixed 2048 vector.
// grid = (ceil(d/256), n_tok), block = 256. Bit-exact to hc_reduce_batch then
// qwen4_quant_q8_1_batch (mixed, q8 and d8).
extern "C" __global__ void __launch_bounds__(256, 4)
qwen4_hc_reduce_quant_batch(const float *__restrict__ u,
                            const float *__restrict__ xn,
                            float *__restrict__ mixed,
                            int8_t *__restrict__ q,
                            float *__restrict__ dq,
                            int d, int streams, int n_tok) {
    __shared__ float sh[256];
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    if (j < d) {
        const float *ut = u + (size_t)tok * streams * d;
        const float *xt = xn + (size_t)tok * streams * d;
        for (int s = 0; s < streams; ++s) acc += ut[(size_t)s * d + j] * xt[(size_t)s * d + j];
        acc = acc / (float)streams;
        mixed[(size_t)tok * d + j] = acc;
    }
    sh[threadIdx.x] = acc;
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = d >> 5;
    const int boff = blockIdx.x * (blockDim.x >> 5) + warp;
    if (boff >= nb) return;
    const float x = sh[warp * 32 + lane];
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    int8_t qv = 0;
    float db = 0.0f;
    if (amax != 0.0f) {
        db = amax / 127.0f;
        const float id = 127.0f / amax;
        int v = __float2int_rn(x * id);
        v = v > 127 ? 127 : (v < -128 ? -128 : v);
        qv = (int8_t)v;
    }
    q[(size_t)tok * d + (size_t)boff * 32 + lane] = qv;
    if (lane == 0) dq[(size_t)tok * nb + boff] = db;
}
