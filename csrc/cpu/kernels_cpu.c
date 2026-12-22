/* CPU versions of the kernels the GGUF runtime launches (AVX2 + FMA + F16C).
 *
 * Each function has the prototype in csrc/api.h and the semantics of the .cu
 * kernel of the same name; the grid shape is a GPU detail and is ignored.
 * Results differ from the GPU only by floating-point summation order and by
 * CUDA's approximate __expf/rsqrtf.
 */
#include "kernels_cpu.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

#include "../iq_tables.h"

#define D_HEAD ((int)QWEN4_QSA_HEAD_DIM)
#define KV_BLOCK 34 /* Q8_0: fp16 scale + 32 codes */

/* ---------------------------------------------------------------- helpers */

static inline float fp16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}

static inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

/* exp(x), about 2 ulp; saturates outside [-87.3, 88.3] instead of inf/denormal. */
static inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

static inline __m256 neg8(__m256 x) { return _mm256_xor_ps(x, _mm256_set1_ps(-0.0f)); }
static inline __m256 sigmoid8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp8(neg8(x))));
}
static inline __m256 silu8(__m256 x) {
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), exp8(neg8(x))));
}
static inline float sigmoid1(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float silu1(float x) { return x / (1.0f + expf(-x)); }

static inline float dot_f32(const float *a, const float *b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float t = hsum8(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; i < n; i++) t += a[i] * b[i];
    return t;
}

/* ------------------------------------------------------------ vector ops */

void qwen4_zero_f32(float *y, int n) { memset(y, 0, (size_t)n * sizeof *y); }

void qwen4_add_residual(const float *a, const float *b, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = a[i] + b[i];
}

void qwen4_axpy_f32(float *y, const float *x, float w, int n) {
    for (int i = 0; i < n; i++) y[i] += w * x[i];
}

void qwen4_silu_scale(const float *x, float *y, int n, float scale) {
    const __m256 s = _mm256_set1_ps(scale);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, silu8(_mm256_mul_ps(_mm256_loadu_ps(x + i), s)));
    for (; i < n; i++) y[i] = silu1(x[i] * scale);
}

void qwen4_swiglu_f32(const float *g, const float *u, float *y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(silu8(_mm256_loadu_ps(g + i)),
                                              _mm256_loadu_ps(u + i)));
    for (; i < n; i++) y[i] = silu1(g[i]) * u[i];
}

void qwen4_shared_expert_gate_f32(const float *w, const float *x, float *y, int n) {
    const float g = sigmoid1(dot_f32(w, x, n));
    for (int i = 0; i < n; i++) y[i] *= g;
}

void qwen4_argmax_f32(const float *x, int *out, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i; /* ties keep the lower index */
    *out = best;
}

/* Q8_1 per 32: d = amax/127, codes round half to even, s = d * sum(codes). */
void qwen4_quant_q8_1(const float *x, int8_t *q, float *d, float *s, int n) {
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int b = 0; b < n / 32; b++, x += 32, q += 32) {
        const __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8);
        const __m256 v2 = _mm256_loadu_ps(x + 16), v3 = _mm256_loadu_ps(x + 24);
        const __m256 m = _mm256_max_ps(
            _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask)),
            _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask)));
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        const float amax = _mm_cvtss_f32(_mm_max_ss(h, _mm_movehdup_ps(h)));
        if (!(amax > 0.0f)) {
            memset(q, 0, 32);
            d[b] = s[b] = 0.0f;
            continue;
        }
        const __m256 id = _mm256_set1_ps(127.0f / amax);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, id));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, id));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, id));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, id));
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        _mm256_storeu_si256((__m256i *)q, _mm256_permutevar8x32_epi32(p, perm));
        const __m256i t = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
        int lanes[8], sum = 0;
        _mm256_storeu_si256((__m256i *)lanes, t);
        for (int k = 0; k < 8; k++) sum += lanes[k];
        d[b] = amax / 127.0f;
        s[b] = d[b] * (float)sum;
    }
}

void qwen4_rmsnorm_grouped_f32(const float *x, const float *w, float *y, int n_groups,
                               int group, float eps) {
    for (int g = 0; g < n_groups; g++, x += group, w += group, y += group) {
        const float r = 1.0f / sqrtf(dot_f32(x, x, group) / (float)group + eps);
        for (int i = 0; i < group; i++) y[i] = x[i] * r * (1.0f + w[i]);
    }
}

/* ------------------------------------------------------ hyper-connections */

void qwen4_hc_norm_quant(const float *x, const float *w, float *y, int8_t *q, float *d,
                         float *s, int n_groups, int group, float eps) {
    qwen4_rmsnorm_grouped_f32(x, w, y, n_groups, group, eps);
    qwen4_quant_q8_1(y, q, d, s, n_groups * group);
}

void qwen4_hc_down_split(float *down, float *inj, int8_t *q, float *d, float *s, int low,
                         int streams, float inv) {
    for (int t = 0; t < streams; t++) inj[t] = 2.0f * sigmoid1(down[low + t] * inv);
    qwen4_silu_scale(down, down, low, inv);
    qwen4_quant_q8_1(down, q, d, s, low);
}

void qwen4_hc_sig_reduce(const float *u, const float *xn, float *mixed, int d, int streams) {
    const float inv = 1.0f / (float)streams;
    int j = 0;
    for (; j + 8 <= d; j += 8) {
        __m256 a = _mm256_setzero_ps();
        for (int s = 0; s < streams; s++) {
            const size_t o = (size_t)s * d + j;
            a = _mm256_fmadd_ps(sigmoid8(_mm256_loadu_ps(u + o)), _mm256_loadu_ps(xn + o), a);
        }
        _mm256_storeu_ps(mixed + j, _mm256_mul_ps(a, _mm256_set1_ps(inv)));
    }
    for (; j < d; j++) {
        float a = 0.0f;
        for (int s = 0; s < streams; s++)
            a += sigmoid1(u[(size_t)s * d + j]) * xn[(size_t)s * d + j];
        mixed[j] = a * inv;
    }
}

void qwen4_hc_post(float *h, const float *inj, const float *y, int d) {
    for (int s = 0; s < (int)QWEN4_HC_STREAMS; s++, h += d)
        for (int j = 0; j < d; j++) h[j] += inj[s] * y[j];
}

/* ----------------------------------------------------------------- router */

void qwen4_router_top8(const float *logits, MoeDispatchPacket *pkt) {
    float v[QWEN4_TOP_K];
    int id[QWEN4_TOP_K], n = 0;
    const int k = (int)QWEN4_TOP_K;
    for (int i = 0; i < (int)QWEN4_N_EXPERTS; i++) {
        const float x = logits[i];
        if (n == k && !(x > v[k - 1])) continue; /* ties keep the lower index */
        int p = n < k ? n++ : k - 1;
        for (; p > 0 && x > v[p - 1]; p--) { v[p] = v[p - 1]; id[p] = id[p - 1]; }
        v[p] = x;
        id[p] = i;
    }
    float w[QWEN4_TOP_K], sum = 0.0f;
    for (int i = 0; i < k; i++) sum += w[i] = expf(v[i] - v[0]);
    for (int i = 0; i < k; i++) {
        pkt->weight[i] = w[i] / sum;
        pkt->expert_id[i] = (uint16_t)id[i];
    }
}

/* -------------------------------------------------------------------- QSA */

void qwen4_qsa_deinterleave_qg(const float *x, float *q, float *gate, int n_heads, int head_dim) {
    const size_t n = (size_t)head_dim;
    for (int h = 0; h < n_heads; h++) {
        memcpy(q + h * n, x + 2 * h * n, n * sizeof *q);
        memcpy(gate + h * n, x + (2 * h + 1) * n, n * sizeof *gate);
    }
}

/* rotate_half over the first `rot` dims; dst may be src. */
static void rope(const float *src, float *dst, const float *c, const float *s, int dim, int rot) {
    const int half = rot >> 1;
    for (int i = 0; i < half; i++) {
        const float a = src[i], b = src[i + half];
        dst[i] = a * c[i] - b * s[i];
        dst[i + half] = b * c[i] + a * s[i];
    }
    if (dst != src) memcpy(dst + rot, src + rot, (size_t)(dim - rot) * sizeof *dst);
}

void qwen4_head_norm_rope_f32(const float *x, const float *w, const float *cos, const float *sin,
                              float *y, int n_heads, int head_dim, int rot, float eps) {
    for (int h = 0; h < n_heads; h++, x += head_dim, y += head_dim) {
        const float r = 1.0f / sqrtf(dot_f32(x, x, head_dim) / (float)head_dim + eps);
        for (int i = 0; i < head_dim; i++) y[i] = x[i] * r * (1.0f + w[i]);
        rope(y, y, cos, sin, head_dim, rot);
    }
}

void qwen4_qsa_indexer_append(float *idx_cache, float *roll_sum, const float *k_tok,
                              const float *k_norm_w, const float *cos, const float *sin,
                              float eps, int pos, int rot) {
    enum { N = QWEN4_INDEXER_HEAD_DIM, R = QWEN4_INDEXER_RATIO };
    for (int i = 0; i < N; i++) roll_sum[i] += k_tok[i];
    if (pos % R != R - 1) return;
    float *dst = idx_cache + (size_t)(pos / R) * N, mean[N];
    for (int i = 0; i < N; i++) mean[i] = roll_sum[i] / (float)R;
    const float r = 1.0f / sqrtf(dot_f32(mean, mean, N) / (float)N + eps);
    for (int i = 0; i < N; i++) mean[i] *= r * (1.0f + k_norm_w[i]);
    rope(mean, dst, cos, sin, N, rot);
    memset(roll_sum, 0, N * sizeof *roll_sum);
}

typedef struct { const float *q, *cache; float *scores; } index_job;

static void index_range(void *ctx, int a, int b) {
    enum { N = QWEN4_INDEXER_HEAD_DIM };
    const index_job *j = ctx;
    const float inv = 1.0f / sqrtf((float)N);
    for (int g = a; g < b; g++) {
        float tot = 0.0f;
        for (int h = 0; h < (int)QWEN4_INDEXER_HEADS; h++) {
            const float p = dot_f32(j->q + (size_t)h * N, j->cache + (size_t)g * N, N);
            tot += p > 0.0f ? p : 0.0f;
        }
        j->scores[g] = tot * inv;
    }
}

/* Top byte of the order-preserving unsigned image of a float. */
static inline int score_bin(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (int)(((u & 0x80000000u) ? ~u : (u | 0x80000000u)) >> 24);
}

void qwen4_qsa_index(const float *q_idx, const float *idx_cache, int n_valid, int bypass,
                     float *scores, uint16_t *active_groups, int *n_active) {
    enum { BUDGET = QWEN4_INDEXER_BUDGET / QWEN4_INDEXER_RATIO };
    const int ng = n_valid / (int)QWEN4_INDEXER_RATIO;
    index_job j = {q_idx, idx_cache, scores};
    cpu_parallel(ng, ng / 64 + 1, index_range, &j);
    if (bypass || ng <= BUDGET) {
        for (int g = 0; g < ng; g++) active_groups[g] = (uint16_t)g;
        *n_active = ng;
        return;
    }
    int hist[256] = {0};
    for (int g = 0; g < ng; g++) hist[score_bin(scores[g])]++;
    int cutoff = 255;
    for (int acc = 0; cutoff > 0 && acc + hist[cutoff] < BUDGET; cutoff--) acc += hist[cutoff];
    int n = 0;
    for (int pass = 0; pass < 2; pass++)
        for (int g = 0; g < ng && n < BUDGET; g++) {
            const int bin = score_bin(scores[g]);
            if (pass == 0 ? bin > cutoff : bin == cutoff) active_groups[n++] = (uint16_t)g;
        }
    *n_active = n;
}

enum { SPLITS = 8, KV_HEADS = QWEN4_QSA_HKV, PER_KV = QWEN4_QSA_HQ / QWEN4_QSA_HKV };

typedef struct {
    const float *q;
    const uint8_t *k, *v;
    const uint16_t *active;
    int n_active, tail_from, n_tail;
    float *pO, *pm, *pl;
} attend_job;

static inline void kv_row(const uint8_t *cache, int tok, int kv_head, float *out) {
    const uint8_t *b = cache + ((size_t)tok * KV_HEADS + kv_head) * (D_HEAD / 32) * KV_BLOCK;
    for (int i = 0; i < D_HEAD / 32; i++, b += KV_BLOCK) {
        const __m256 d = _mm256_set1_ps(fp16(b));
        for (int o = 0; o < 32; o += 8) {
            const __m256i c = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(b + 2 + o)));
            _mm256_storeu_ps(out + i * 32 + o, _mm256_mul_ps(d, _mm256_cvtepi32_ps(c)));
        }
    }
}

/* One online-softmax step for the 8 query heads that share this kv head. */
static void attend_tok(const attend_job *j, int tok, int group, float *o, float *m, float *l) {
    float k[QWEN4_QSA_HEAD_DIM], v[QWEN4_QSA_HEAD_DIM];
    kv_row(j->k, tok, group, k);
    kv_row(j->v, tok, group, v);
    const float inv = 1.0f / sqrtf((float)D_HEAD);
    for (int h = 0; h < PER_KV; h++) {
        const float ps = dot_f32(j->q + (size_t)(group * PER_KV + h) * D_HEAD, k, D_HEAD) * inv;
        float *oh = o + (size_t)h * D_HEAD;
        if (ps > m[h]) { /* new maximum: rescale what is accumulated */
            const float c = expf(m[h] - ps); /* 0 on the first token, m = -inf */
            for (int i = 0; i < D_HEAD; i++) oh[i] = oh[i] * c + v[i];
            l[h] = l[h] * c + 1.0f;
            m[h] = ps;
        } else {
            const float e = expf(ps - m[h]);
            for (int i = 0; i < D_HEAD; i++) oh[i] += e * v[i];
            l[h] += e;
        }
    }
}

static void attend_range(void *ctx, int a, int b) {
    const attend_job *j = ctx;
    const int ratio = QWEN4_INDEXER_RATIO;
    const int n_tokens = j->n_active * ratio, per = (n_tokens + SPLITS - 1) / SPLITS;
    for (int t = a; t < b; t++) {
        const int split = t / KV_HEADS, group = t % KV_HEADS;
        const size_t slot = (size_t)t * PER_KV;
        float *o = j->pO + slot * D_HEAD, *m = j->pm + slot, *l = j->pl + slot;
        memset(o, 0, (size_t)PER_KV * D_HEAD * sizeof *o);
        for (int h = 0; h < PER_KV; h++) { m[h] = -INFINITY; l[h] = 0.0f; }
        const int t1 = (split + 1) * per < n_tokens ? (split + 1) * per : n_tokens;
        for (int i = split * per; i < t1; i++)
            attend_tok(j, j->active[i / ratio] * ratio + i % ratio, group, o, m, l);
        if (split == 0)
            for (int i = 0; i < j->n_tail; i++) attend_tok(j, j->tail_from + i, group, o, m, l);
    }
}

void qwen4_qsa_attend_q8(const float *q, const uint8_t *k, const uint8_t *v,
                         const uint16_t *active, int n_active, int tail_from, int n_tail,
                         float *pO, float *pm, float *pl) {
    attend_job j = {q, k, v, active, n_active, tail_from, n_tail, pO, pm, pl};
    cpu_parallel(SPLITS * KV_HEADS, n_active / 2 + 1, attend_range, &j);
}

void qwen4_qsa_reduce_gate(const float *pO, const float *pm, const float *pl, const float *gate,
                           float *y) {
    for (int head = 0; head < (int)QWEN4_QSA_HQ; head++, gate += D_HEAD, y += D_HEAD) {
        float M = -INFINITY, L = 0.0f, acc[QWEN4_QSA_HEAD_DIM] = {0};
        for (int s = 0; s < SPLITS; s++) M = fmaxf(M, pm[s * (int)QWEN4_QSA_HQ + head]);
        for (int s = 0; s < SPLITS; s++) {
            const int slot = s * (int)QWEN4_QSA_HQ + head;
            const float w = expf(pm[slot] - M); /* 0 for an empty split */
            if (w == 0.0f) continue;
            L += pl[slot] * w;
            const float *o = pO + (size_t)slot * D_HEAD;
            for (int i = 0; i < D_HEAD; i++) acc[i] += o[i] * w;
        }
        const __m256 inv = _mm256_set1_ps(1.0f / L);
        for (int i = 0; i < D_HEAD; i += 8)
            _mm256_storeu_ps(y + i, _mm256_mul_ps(sigmoid8(_mm256_loadu_ps(gate + i)),
                                                  _mm256_mul_ps(_mm256_loadu_ps(acc + i), inv)));
    }
}

/* -------------------------------------------------------------------- PLE */

void qwen4_ple_gate(const float *key, const float *query, const float *value, float *gated, int d) {
    for (int s = 0; s < (int)QWEN4_HC_STREAMS; s++, key += d, query += d, gated += d) {
        const float g = dot_f32(key, query, d) / sqrtf((float)d);
        const float sg = sigmoid1(copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g));
        for (int i = 0; i < d; i++) gated[i] = sg * value[i];
    }
}

void qwen4_ple_conv(const float *x, const float *w, float *state, float *y, int channels) {
    for (int c = 0; c < channels; c++, w += 4, state += 9) {
        const float xc = x[c];
        y[c] = w[0] * state[0] + w[1] * state[3] + w[2] * state[6] + w[3] * xc;
        memmove(state, state + 1, 8 * sizeof *state);
        state[8] = xc;
    }
    qwen4_silu_scale(y, y, channels, 1.0f);
}

/* -------------------------------------------------------------------- GDN */

void qwen4_conv_step(float *ring, const float *w, const float *x, float *y, int nch, int k) {
    for (int c = 0; c < nch; c++, ring += k - 1, w += k) {
        const float xc = x[c];
        float a = xc * w[k - 1];
        for (int j = 0; j < k - 1; j++) a += ring[j] * w[j];
        for (int j = 0; j + 1 < k - 1; j++) ring[j] = ring[j + 1];
        ring[k - 2] = xc;
        y[c] = a;
    }
    qwen4_silu_scale(y, y, nch, 1.0f);
}

void qwen4_gdn_l2norm(float *q, float *k, int n_heads, int head_dim, float eps) {
    const float inv = 1.0f / sqrtf((float)head_dim);
    for (int h = 0; h < n_heads; h++, q += head_dim, k += head_dim) {
        const float rq = inv / sqrtf(dot_f32(q, q, head_dim) + eps);
        const float rk = 1.0f / sqrtf(dot_f32(k, k, head_dim) + eps);
        for (int i = 0; i < head_dim; i++) { q[i] *= rq; k[i] *= rk; }
    }
}

void qwen4_gdn_gates(const float *a, const float *b, const float *a_log, const float *dt_bias,
                     float *decay, float *beta, int n) {
    for (int i = 0; i < n; i++) {
        const float x = a[i] + dt_bias[i];
        const float sp = x > 20.0f ? x : log1pf(expf(x));
        decay[i] = expf(-expf(a_log[i]) * sp);
        beta[i] = sigmoid1(b[i]);
    }
}

typedef struct {
    float *S;
    const float *q, *k, *v, *decay, *beta, *z, *norm_w;
    float *y, eps;
} gdn_job;

static void gdn_range(void *ctx, int a, int b) {
    enum { N = QWEN4_GDN_HEAD_DIM };
    const gdn_job *j = ctx;
    for (int hv = a; hv < b; hv++) {
        const int hk = hv & ((int)QWEN4_GDN_HK - 1);
        const float *q = j->q + (size_t)hk * N, *k = j->k + (size_t)hk * N;
        const float *v = j->v + (size_t)hv * N, *z = j->z + (size_t)hv * N;
        float *y = j->y + (size_t)hv * N, o[N];
        const float dec = j->decay[hv], beta = j->beta[hv];
        for (int r = 0; r < N; r++) {
            float *s = j->S + ((size_t)hv * N + r) * N;
            const float dv = beta * (v[r] - dec * dot_f32(s, k, N));
            const __m256 vd = _mm256_set1_ps(dec), vv = _mm256_set1_ps(dv);
            __m256 a0 = _mm256_setzero_ps(), a1 = a0;
            for (int i = 0; i < N; i += 16) {
                const __m256 n0 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(k + i),
                                                  _mm256_mul_ps(vd, _mm256_loadu_ps(s + i)));
                const __m256 n1 = _mm256_fmadd_ps(vv, _mm256_loadu_ps(k + i + 8),
                                                  _mm256_mul_ps(vd, _mm256_loadu_ps(s + i + 8)));
                _mm256_storeu_ps(s + i, n0);
                _mm256_storeu_ps(s + i + 8, n1);
                a0 = _mm256_fmadd_ps(n0, _mm256_loadu_ps(q + i), a0);
                a1 = _mm256_fmadd_ps(n1, _mm256_loadu_ps(q + i + 8), a1);
            }
            o[r] = hsum8(_mm256_add_ps(a0, a1));
        }
        const __m256 rn = _mm256_set1_ps(1.0f / sqrtf(dot_f32(o, o, N) / (float)N + j->eps));
        for (int i = 0; i < N; i += 8)
            _mm256_storeu_ps(y + i, _mm256_mul_ps(
                _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(o + i), rn),
                              _mm256_loadu_ps(j->norm_w + i)),
                sigmoid8(_mm256_loadu_ps(z + i))));
    }
}

void qwen4_gdn_step_tiled(float *S, const float *q, const float *k, const float *v,
                          const float *decay, const float *beta, const float *z,
                          const float *norm_w, float *y, float eps) {
    gdn_job j = {S, q, k, v, decay, beta, z, norm_w, y, eps};
    cpu_parallel((int)QWEN4_GDN_HV, (int)QWEN4_GDN_HV, gdn_range, &j);
}

/* ------------------------------------------------------------- GGUF GEMV */

typedef struct {
    const uint8_t *w;
    const int8_t *q8;
    const float *d8, *s8, *x;
    int n_in;
    size_t row;
    float *y;
} gemv_job;

typedef float (*row_fn)(const gemv_job *j, const uint8_t *w);

static inline __m256i loadi(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }

/* sum of signed w * signed x as 8 x i32; |w| <= 127 */
static inline __m256i dot_i8(__m256i w, __m256i x) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(x, w)),
                             _mm256_set1_epi16(1));
}
static inline __m256i dot_u8(__m256i w, __m256i x) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
}
static inline __m256 fma_i32(__m256 acc, __m256i v, float scale) {
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(scale), acc);
}

static inline float row_q8_0(const gemv_job *j, const uint8_t *w) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < j->n_in / 32; b++, w += 34)
        acc = fma_i32(acc, dot_i8(loadi(w + 2), loadi(j->q8 + 32 * b)), fp16(w) * j->d8[b]);
    return hsum8(acc);
}

/* 6-bit scales and mins packed into 12 bytes, shared by Q4_K and Q5_K. */
static inline void k4_unpack(const uint8_t *sc, uint8_t *scale, uint8_t *min) {
    for (int i = 0; i < 4; i++) {
        scale[i] = sc[i] & 63;
        min[i] = sc[4 + i] & 63;
        scale[4 + i] = (uint8_t)((sc[8 + i] & 15) | ((sc[i] >> 2) & 0x30));
        min[4 + i] = (uint8_t)((sc[8 + i] >> 4) | ((sc[4 + i] >> 2) & 0x30));
    }
}

static inline float k4_mins(const uint8_t *min, const float *s8) {
    const __m256 m = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)min)));
    return hsum8(_mm256_mul_ps(m, _mm256_loadu_ps(s8)));
}

static inline float row_q4_k(const gemv_job *j, const uint8_t *w) {
    const __m256i lo = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();
    float mins = 0.0f;
    for (int b = 0; b < j->n_in / 256; b++, w += 144) {
        uint8_t sc[8], mn[8];
        k4_unpack(w + 4, sc, mn);
        const float d = fp16(w), *d8 = j->d8 + 8 * b;
        const int8_t *q = j->q8 + 256 * b;
        for (int s = 0; s < 8; s += 2) {
            const __m256i v = loadi(w + 16 + 16 * s);
            acc = fma_i32(acc, dot_u8(_mm256_and_si256(v, lo), loadi(q + 32 * s)), d * sc[s] * d8[s]);
            acc = fma_i32(acc, dot_u8(_mm256_and_si256(_mm256_srli_epi16(v, 4), lo),
                                      loadi(q + 32 * s + 32)), d * sc[s + 1] * d8[s + 1]);
        }
        mins += fp16(w + 2) * k4_mins(mn, j->s8 + 8 * b);
    }
    return hsum8(acc) - mins;
}

static inline float row_q5_k(const gemv_job *j, const uint8_t *w) {
    const __m256i lo = _mm256_set1_epi8(15), one = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    float mins = 0.0f;
    for (int b = 0; b < j->n_in / 256; b++, w += 176) {
        uint8_t sc[8], mn[8];
        k4_unpack(w + 4, sc, mn);
        const float d = fp16(w), *d8 = j->d8 + 8 * b;
        const int8_t *q = j->q8 + 256 * b;
        const __m256i qh = loadi(w + 16);
        for (int s = 0; s < 8; s++) {
            __m256i v = loadi(w + 48 + 32 * (s >> 1));
            if (s & 1) v = _mm256_srli_epi16(v, 4);
            const __m256i hi = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(s)), one);
            v = _mm256_or_si256(_mm256_and_si256(v, lo), _mm256_slli_epi16(hi, 4));
            acc = fma_i32(acc, dot_u8(v, loadi(q + 32 * s)), d * sc[s] * d8[s]);
        }
        mins += fp16(w + 2) * k4_mins(mn, j->s8 + 8 * b);
    }
    return hsum8(acc) - mins;
}

static inline float row_q6_k(const gemv_job *j, const uint8_t *w) {
    const __m256i lo = _mm256_set1_epi8(15), three = _mm256_set1_epi8(3);
    const __m256i bias = _mm256_set1_epi8(32);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < j->n_in / 256; b++, w += 210) {
        const int8_t *sc = (const int8_t *)w + 192, *q = j->q8 + 256 * b;
        const float d = fp16(w + 208), *d8 = j->d8 + 8 * b;
        for (int s = 0; s < 8; s++) {
            /* 128 weights share 64 ql bytes and 32 qh bytes: nibble by 64s, 2-bit field by 32s */
            const int half = s >> 2, part = s & 3;
            __m256i l = loadi(w + 64 * half + 32 * (part & 1));
            if (part & 2) l = _mm256_srli_epi16(l, 4);
            const __m256i h = _mm256_and_si256(
                _mm256_srl_epi16(loadi(w + 128 + 32 * half), _mm_cvtsi32_si128(2 * part)), three);
            const __m256i v = _mm256_sub_epi8(
                _mm256_or_si256(_mm256_and_si256(l, lo), _mm256_slli_epi16(h, 4)), bias);
            const __m256i p = _mm256_maddubs_epi16(
                _mm256_sign_epi8(v, v), _mm256_sign_epi8(loadi(q + 32 * s), v));
            const __m256i scale = _mm256_set_m128i(_mm_set1_epi16(sc[2 * s + 1]),
                                                   _mm_set1_epi16(sc[2 * s]));
            acc = fma_i32(acc, _mm256_madd_epi16(p, scale), d * d8[s]);
        }
    }
    return hsum8(acc);
}

static inline float row_iq4_xs(const gemv_job *j, const uint8_t *w) {
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113));
    const __m128i lo = _mm_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < j->n_in / 256; b++, w += 136) {
        const float d = fp16(w), *d8 = j->d8 + 8 * b;
        const unsigned sh = w[2] | (unsigned)w[3] << 8;
        for (int s = 0; s < 8; s++) {
            const int nib = (w[4 + (s >> 1)] >> (4 * (s & 1))) & 15;
            const int scale = (nib | (int)((sh >> (2 * s)) & 3) << 4) - 32;
            const __m128i raw = _mm_loadu_si128((const __m128i *)(w + 8 + 16 * s));
            const __m128i a = _mm_and_si128(raw, lo), c = _mm_and_si128(_mm_srli_epi16(raw, 4), lo);
            const __m256i idx = _mm256_set_m128i(c, a); /* low nibbles: weights 0-15 */
            acc = fma_i32(acc, dot_i8(_mm256_shuffle_epi8(lut, idx), loadi(j->q8 + 256 * b + 32 * s)),
                          d * (float)scale * d8[s]);
        }
    }
    return hsum8(acc);
}

static inline float row_iq3_s(const gemv_job *j, const uint8_t *w) {
    float acc = 0.0f;
    for (int b = 0; b < j->n_in / 256; b++, w += 110) {
        const float d = fp16(w), *d8 = j->d8 + 8 * b;
        const uint8_t *qs = w + 2, *qh = w + 66, *signs = w + 74, *sc = w + 106;
        for (int c = 0; c < 8; c++) {
            const int8_t *x = j->q8 + 256 * b + 32 * c;
            int sum = 0;
            for (int t = 0; t < 8; t++) {
                const int8_t *g = iq3s_grid[qs[8 * c + t] | ((qh[c] >> t) & 1) << 8];
                const int sb = signs[4 * c + (t >> 1)] >> (4 * (t & 1));
                for (int e = 0; e < 4; e++) sum += ((sb >> e) & 1 ? -g[e] : g[e]) * x[4 * t + e];
            }
            acc += d * (float)(1 + 2 * ((sc[c >> 1] >> (4 * (c & 1))) & 15)) * d8[c] * (float)sum;
        }
    }
    return acc;
}

static inline float row_f32(const gemv_job *j, const uint8_t *w) {
    return dot_f32((const float *)(const void *)w, j->x, j->n_in);
}

static inline float row_bf16(const gemv_job *j, const uint8_t *w) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    int i = 0;
#define BF(o) _mm256_castsi256_ps(_mm256_slli_epi32( \
        _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(w + 2 * (o)))), 16))
    for (; i + 16 <= j->n_in; i += 16) {
        s0 = _mm256_fmadd_ps(BF(i), _mm256_loadu_ps(j->x + i), s0);
        s1 = _mm256_fmadd_ps(BF(i + 8), _mm256_loadu_ps(j->x + i + 8), s1);
    }
#undef BF
    float t = hsum8(_mm256_add_ps(s0, s1));
    for (; i < j->n_in; i++) {
        uint32_t u = (uint32_t)(w[2 * i] | w[2 * i + 1] << 8) << 16;
        float f;
        memcpy(&f, &u, 4);
        t += f * j->x[i];
    }
    return t;
}

/* Below this a core finishes sooner than the fork-join costs. */
#define BYTES_PER_THREAD 32768

static void gemv(gemv_job *j, int n_out, cpu_range_fn fn) {
    const size_t want = j->row * (size_t)n_out / BYTES_PER_THREAD + 1;
    cpu_parallel(n_out, want < 1024 ? (int)want : 1024, fn, j);
}

#define ROWS(kind)                                                             \
    static void rows_##kind(void *ctx, int a, int b) {                         \
        const gemv_job *j = ctx;                                               \
        for (int r = a; r < b; r++) j->y[r] = row_##kind(j, j->w + r * j->row); \
    }
ROWS(q8_0) ROWS(q4_k) ROWS(q5_k) ROWS(q6_k) ROWS(iq4_xs) ROWS(iq3_s) ROWS(f32) ROWS(bf16)

#define GEMV_Q8(name, kind, block, bytes)                                                \
    void qwen4_gemv_gguf_##name(const uint8_t *w, const int8_t *q8, const float *d8,     \
                                int n_in, int n_out, float *y) {                         \
        gemv_job j = {w, q8, d8, NULL, NULL, n_in, (size_t)(n_in / (block)) * (bytes), y}; \
        gemv(&j, n_out, rows_##kind);                                                    \
    }
#define GEMV_Q8S(name, bytes)                                                            \
    void qwen4_gemv_gguf_##name(const uint8_t *w, const int8_t *q8, const float *d8,     \
                                const float *s8, int n_in, int n_out, float *y) {        \
        gemv_job j = {w, q8, d8, s8, NULL, n_in, (size_t)(n_in / 256) * (bytes), y};     \
        gemv(&j, n_out, rows_##name);                                                    \
    }
GEMV_Q8(q8_0, q8_0, 32, 34)
GEMV_Q8(q8_0_wide, q8_0, 32, 34)
GEMV_Q8(q6_k, q6_k, 256, 210)
GEMV_Q8(iq4_xs, iq4_xs, 256, 136)
GEMV_Q8(iq3_s, iq3_s, 256, 110)
GEMV_Q8S(q4_k, 144)
GEMV_Q8S(q5_k, 176)

void qwen4_gemv_gguf_f32(const float *w, const float *x, int n_in, int n_out, float *y) {
    gemv_job j = {(const uint8_t *)w, NULL, NULL, NULL, x, n_in, (size_t)n_in * 4, y};
    gemv(&j, n_out, rows_f32);
}
void qwen4_gemv_gguf_bf16(const uint16_t *w, const float *x, int n_in, int n_out, float *y) {
    gemv_job j = {(const uint8_t *)w, NULL, NULL, NULL, x, n_in, (size_t)n_in * 2, y};
    gemv(&j, n_out, rows_bf16);
}
