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
