// D1 offline weighted quantisers: imatrix-weighted scale search for the exact
// v1 block layouts (Q4_0 18-byte/32, Q3_K 110-byte/256). Emits raw AoS block
// bytes that decode bit-identically under tools/q4format.py / q3kformat.py, so
// the runtime kernels are untouched.
//
// Build:
//   gcc -O3 -march=native -fopenmp -shared -fPIC -o build/libd1_quant.so \
//       tools/d1_quant.c -lm
//
// Importance: `imp_cols` is a length-`n_cols` vector of per-input-channel
// second moments I_j = sum_t x[t,j]^2 (>= 0). A block spans BLOCK consecutive
// input columns of one row (n_cols is a multiple of BLOCK), so its weights use
// imp_cols[col0 .. col0+BLOCK). `imp_cols == NULL` means unweighted (I_j = 1),
// giving the plain-MSE scale for the token embedding.
//
// Guarantee: the RTN scale (f = 1.0 candidate, same rounding as the Python
// references) is always included, so the weighted result's weighted MSE is
// <= RTN's.

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef _Float16 half_t;

static inline float hr(float x) { return (float)(half_t)x; }  // round to fp16
static inline uint16_t hbits(float x) {                       // fp16 bit pattern
    half_t h = (half_t)x;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}
static inline float favg(float a) { return a < 0 ? -a : a; }
static inline int iclamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
// Q4_0 reference rounding: round-half-up (q4format.trunc(x/d + 8.5)).
static inline int rnd_up(float y) { return (int)floorf(y + 0.5f); }
// Q3_K reference rounding: round-half-to-even (q3kformat np.rint).
static inline int rnd_even(float y) { return (int)nearbyintf(y); }

// Candidate scale multipliers around the RTN base. Includes 1.0 (RTN).
// Q4_0 is capped at 1.06: with |d| <= |d0|*1.066 the block's max-magnitude
// element keeps q=-8, so dmax(decode) == d and Q4 round-trips byte-idempotently
// (exactly like the v1 RTN codec). Larger scales would clip the max element.
static const float Q4_GRID[] = {
    0.70f, 0.75f, 0.80f, 0.82f, 0.84f, 0.86f, 0.88f, 0.90f, 0.92f, 0.94f, 0.96f,
    0.98f, 1.00f, 1.02f, 1.04f, 1.06f};
static const int Q4_N = (int)(sizeof(Q4_GRID) / sizeof(Q4_GRID[0]));

static const float Q3_GRID[] = {
    0.80f, 0.83f, 0.86f, 0.88f, 0.90f, 0.92f, 0.94f, 0.96f, 0.98f, 1.00f,
    1.02f, 1.04f, 1.06f, 1.08f, 1.10f, 1.12f, 1.15f, 1.18f, 1.20f};
static const int Q3_N = (int)(sizeof(Q3_GRID) / sizeof(Q3_GRID[0]));

// ---------------------------------------------------------------- Q4_0 (32)

static float q4_err(const float *w, const float *imp, float d, int *codes) {
    float e = 0.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    for (int j = 0; j < 32; ++j) {
        int q = (d != 0.0f) ? rnd_up(w[j] * inv) : 0;
        q = iclamp(q, -8, 7);
        if (codes) codes[j] = q + 8;
        float diff = w[j] - (float)q * d;
        float wgt = imp ? imp[j] : 1.0f;
        e += wgt * diff * diff;
    }
    return e;
}

void d1_q4_weighted(const float *w, const float *imp_cols, long n_blocks, int n_cols,
                    unsigned char *out) {
    const int blocks_per_row = n_cols / 32;
#pragma omp parallel for schedule(static)
    for (long b = 0; b < n_blocks; ++b) {
        const float *wb = w + b * 32;
        const float *ib = imp_cols ? imp_cols + (b % blocks_per_row) * 32 : NULL;

        int mxi = 0;
        float mxabs = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = favg(wb[j]);
            if (a > mxabs) { mxabs = a; mxi = j; }
        }
        float d0 = hr(wb[mxi] / -8.0f);

        int best_codes[32];
        float best_e = q4_err(wb, ib, d0, best_codes);
        float best_d = d0;

        for (int gi = 0; gi < Q4_N; ++gi) {
            float f = Q4_GRID[gi];
            if (f == 1.0f) continue;
            float d = hr(d0 * f);
            if (d == best_d) continue;
            int codes[32];
            float e = q4_err(wb, ib, d, codes);
            if (e < best_e) {
                best_e = e;
                best_d = d;
                memcpy(best_codes, codes, sizeof(codes));
            }
        }
        // 1-pass coordinate refine: nudge the scale down 1% (never above the
        // 1.06 cap, preserving the max-extreme idempotency invariant).
        {
            float d = hr(best_d * 0.99f);
            if (favg(d) <= favg(d0) * 1.066f && d != best_d) {
                int codes[32];
                float e = q4_err(wb, ib, d, codes);
                if (e < best_e) {
                    best_e = e;
                    best_d = d;
                    memcpy(best_codes, codes, sizeof(codes));
                }
            }
        }

        unsigned char *o = out + b * 18;
        uint16_t bits = hbits(best_d);
        o[0] = (unsigned char)(bits & 0xFF);
        o[1] = (unsigned char)(bits >> 8);
        for (int j = 0; j < 16; ++j) {
            o[2 + j] = (unsigned char)((best_codes[j] & 0x0F) | ((best_codes[j + 16] & 0x0F) << 4));
        }
    }
}

// ------------------------------------------------------------- Q3_K (256)

static void q3_pack_scales(const unsigned char s6[16], unsigned char r[12]) {
    for (int i = 0; i < 4; ++i) {
        r[i] = (unsigned char)((s6[i] & 0x0F) | ((s6[i + 8] & 0x0F) << 4));
        r[4 + i] = (unsigned char)((s6[4 + i] & 0x0F) | ((s6[12 + i] & 0x0F) << 4));
        r[8 + i] = (unsigned char)(((s6[i] >> 4) & 0x03) | (((s6[4 + i] >> 4) & 0x03) << 2)
                                   | (((s6[8 + i] >> 4) & 0x03) << 4) | (((s6[12 + i] >> 4) & 0x03) << 6));
    }
}

// Fill u[256] (0..7) and m[16] for a given fp16 d; return weighted MSE.
static float q3_eval(const float *w, const float *imp, float d, int *u, int *m,
                     const float maxabs[16]) {
    float e = 0.0f;
    for (int s = 0; s < 16; ++s) {
        float ideal = maxabs[s] / 4.0f;
        int ms = (d != 0.0f) ? iclamp(rnd_even(ideal / d), 0, 31) : 0;
        m[s] = ms;
        float dl = d * (float)ms;
        float inv = dl != 0.0f ? 1.0f / dl : 0.0f;
        for (int j = 0; j < 16; ++j) {
            int idx = s * 16 + j;
            int q = (dl != 0.0f) ? rnd_even(w[idx] * inv) : 0;
            q = iclamp(q, -4, 3);
            u[idx] = q + 4;
            float diff = w[idx] - (float)q * dl;
            float wgt = imp ? imp[idx] : 1.0f;
            e += wgt * diff * diff;
        }
    }
    return e;
}

static float q3_suberr(const float *wsub, const float *isub, float d, int ms) {
    float dl = d * (float)ms;
    float inv = dl != 0.0f ? 1.0f / dl : 0.0f;
    float e = 0.0f;
    for (int j = 0; j < 16; ++j) {
        int q = (dl != 0.0f) ? rnd_even(wsub[j] * inv) : 0;
        q = iclamp(q, -4, 3);
        float diff = wsub[j] - (float)q * dl;
        float wgt = isub ? isub[j] : 1.0f;
        e += wgt * diff * diff;
    }
    return e;
}

void d1_q3k_weighted(const float *w, const float *imp_cols, long n_blocks, int n_cols,
                     unsigned char *out) {
    const int blocks_per_row = n_cols / 256;
#pragma omp parallel for schedule(static)
    for (long b = 0; b < n_blocks; ++b) {
        const float *wb = w + b * 256;
        const float *ib = imp_cols ? imp_cols + (b % blocks_per_row) * 256 : NULL;

        float maxabs[16];
        float dmax_ideal = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float ma = 0.0f;
            for (int j = 0; j < 16; ++j) {
                float a = favg(wb[s * 16 + j]);
                if (a > ma) ma = a;
            }
            maxabs[s] = ma;
            float ideal = ma / 4.0f;
            if (ideal > dmax_ideal) dmax_ideal = ideal;
        }
        float d0 = hr(dmax_ideal > 0.0f ? dmax_ideal / 31.0f : 0.0f);

        int best_u[256], best_m[16];
        float best_e = q3_eval(wb, ib, d0, best_u, best_m, maxabs);
        float best_d = d0;

        for (int gi = 0; gi < Q3_N; ++gi) {
            float f = Q3_GRID[gi];
            if (f == 1.0f) continue;
            float d = hr(d0 * f);
            if (d == best_d) continue;
            int u[256], m[16];
            float e = q3_eval(wb, ib, d, u, m, maxabs);
            if (e < best_e) {
                best_e = e;
                best_d = d;
                memcpy(best_u, u, sizeof(u));
                memcpy(best_m, m, sizeof(m));
            }
        }
        // 1-pass coordinate refinement: each sub-block's multiplier +/-1.
        for (int s = 0; s < 16; ++s) {
            const float *wsub = wb + s * 16;
            const float *isub = ib ? ib + s * 16 : NULL;
            int cur = best_m[s];
            float cur_e = q3_suberr(wsub, isub, best_d, cur);
            for (int delta = -1; delta <= 1; delta += 2) {
                int cand = iclamp(cur + delta, 0, 31);
                if (cand == cur) continue;
                float ce = q3_suberr(wsub, isub, best_d, cand);
                if (ce < cur_e) {
                    cur_e = ce;
                    cur = cand;
                }
            }
            best_m[s] = cur;
        }
        // Recompute codes so u is consistent with the refined m.
        for (int s = 0; s < 16; ++s) {
            float dl = best_d * (float)best_m[s];
            float inv = dl != 0.0f ? 1.0f / dl : 0.0f;
            for (int j = 0; j < 16; ++j) {
                int idx = s * 16 + j;
                int q = (dl != 0.0f) ? rnd_even(wb[idx] * inv) : 0;
                q = iclamp(q, -4, 3);
                best_u[idx] = q + 4;
            }
        }

        unsigned char *o = out + b * 110;
        unsigned char hm[32] = {0}, qs[64] = {0}, s6[16];
        for (int s = 0; s < 16; ++s) {
            int g = s >> 3;
            int lane = s & 1;
            int shift = 2 * ((s >> 1) & 3);
            int bit = s >> 1;
            for (int j = 0; j < 16; ++j) {
                int u = best_u[s * 16 + j];
                int low2 = u & 0x03;
                int high = (u >> 2) & 0x01;
                qs[g * 32 + lane * 16 + j] |= (unsigned char)(low2 << shift);
                hm[lane * 16 + j] |= (unsigned char)(high << bit);
            }
            s6[s] = (unsigned char)(best_m[s] + 32);
        }
        unsigned char sc[12];
        q3_pack_scales(s6, sc);
        memcpy(o, hm, 32);
        memcpy(o + 32, qs, 64);
        memcpy(o + 96, sc, 12);
        uint16_t bits = hbits(best_d);
        o[108] = (unsigned char)(bits & 0xFF);
        o[109] = (unsigned char)(bits >> 8);
    }
}
