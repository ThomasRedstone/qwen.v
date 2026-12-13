// avx2_iq.h — non-VNNI AVX2 routed-expert dot kernels for the 6 IQ GGUF types
// used by ISTA-DASLab's Qwen4-35B-A3B-GSQ-RCO (IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/
// IQ2_XS/IQ1_M). Included by avx2_moe.c after fp16_to_f32/block_q8_K exist.
//
// Every element->grid/sign/scale mapping was derived and verified bit-exact
// against gguf.quants.dequantize (0.0 max diff over random blocks).
//
// Fast five (IQ3_S/IQ2_S/IQ3_XXS/IQ2_XXS/IQ2_XS, 99% of routed bytes) reduce to
//   value = d * {1,0.25,0.125} * (1 + 2*sc) * grid_u8 * sign * x
// so a 256-weight super-block is an int32 accumulate of
//   madd_epi16( maddubs_epi16(grid_u8, sign_epi8(x, sign)), (1+2sc)_i16 )
// Index assembly and grid fetch are branchless: 9/10-bit indices via
// cvtepu8/sllv, 32 weights via one vpgatherdd (IQ3) or vpgatherdq (IQ2); signs
// expand from 4 bytes with pshufb+and+cmpeq+or (no table, no setr chains).
// The {1,0.25,0.125} factor is folded once into the final float multiply.

#pragma once
#include "iq_tables.h"

static inline uint16_t iq_ld16(const uint8_t *b, int o) { return (uint16_t)(b[o] | (b[o + 1] << 8)); }
static inline uint32_t iq_ld32(const uint8_t *b, int o) {
    return (uint32_t)b[o] | ((uint32_t)b[o + 1] << 8) | ((uint32_t)b[o + 2] << 16) | ((uint32_t)b[o + 3] << 24);
}

static const int8_t iq_ones8[8] = {1, 1, 1, 1, 1, 1, 1, 1};

static inline int32_t iq_dot8(const int8_t *w8, const int8_t *a8) {
    __m128i w = _mm_loadl_epi64((const __m128i *)w8);
    __m128i a = _mm_loadl_epi64((const __m128i *)a8);
    __m256i p = _mm256_madd_epi16(_mm256_cvtepi8_epi16(w), _mm256_cvtepi8_epi16(a));
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline int32_t iq_hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* 4 packed sign bytes (bit=1 -> -1) -> 32 int8 lanes of +1/-1 (pshufb/and/cmpeq/or). */
static inline __m256i iq_sign_vec4(uint32_t sb) {
    static const uint8_t shufm[32] = {
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static const uint8_t bitsm[32] = {
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
        1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128};
    __m256i b = _mm256_set1_epi32((int)sb);
    __m256i shuf = _mm256_shuffle_epi8(b, _mm256_loadu_si256((const __m256i *)shufm));
    __m256i bm = _mm256_loadu_si256((const __m256i *)bitsm);
    __m256i isneg = _mm256_cmpeq_epi8(_mm256_and_si256(shuf, bm), bm);
    return _mm256_or_si256(isneg, _mm256_set1_epi8(1));
}

/* 8 decoded grid indices -> 32 unsigned weight bytes (4 per entry). */
static inline __m256i iq_gather8x4(const int8_t g[][4], __m256i idx) {
    return _mm256_i32gather_epi32((const int *)g, idx, 4);
}
/* 4 decoded grid indices -> 32 unsigned weight bytes (8 per entry). */
static inline __m256i iq_gather4x8(const int8_t g[][8], __m128i idx) {
    return _mm256_i32gather_epi64((const long long *)g, idx, 8);
}

#define IQ_QK 256

/* ---------------------------------------------------------------- IQ3_S (110 B) */
static inline float dot1_iq3_s(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    const __m256i shifts = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i m256 = _mm256_set1_epi32(256);
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 110;
        const float d = fp16_to_f32(iq_ld16(b, 0));
        const uint8_t *qs = b + 2, *qh = b + 66, *sgn = b + 74, *scb = b + 106;
        const int8_t *xk = x[k].qs;
        __m256i accv = _mm256_setzero_si256();
        /* 2x unrolled: both gathers are issued before either is consumed, so the
         * ~22 cy gather latency of one overlaps the other. Integer accumulation
         * is associative, hence the result is bit-identical to the rolled loop.
         * `unroll 1` keeps GCC from fully unrolling (8 gathers) and spilling. */
#pragma GCC unroll 1
        for (int c = 0; c < 8; c += 2) {
            __m256i i0 = _mm256_or_si256(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * c))),
                _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[c]), shifts), m256));
            __m256i i1 = _mm256_or_si256(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * c + 8))),
                _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[c + 1]), shifts), m256));
            const __m256i g0 = iq_gather8x4(iq3s_grid, i0);
            const __m256i g1 = iq_gather8x4(iq3s_grid, i1);
            uint32_t sb0, sb1;
            __builtin_memcpy(&sb0, sgn + 4 * c, 4);
            __builtin_memcpy(&sb1, sgn + 4 * c + 4, 4);
            const __m256i p0 = _mm256_maddubs_epi16(
                g0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c)),
                                     iq_sign_vec4(sb0)));
            const __m256i p1 = _mm256_maddubs_epi16(
                g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c + 32)),
                                     iq_sign_vec4(sb1)));
            const int sc0 = (scb[c >> 1] >> (4 * (c & 1))) & 0xF;
            const int sc1 = (scb[(c + 1) >> 1] >> (4 * ((c + 1) & 1))) & 0xF;
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p0, _mm256_set1_epi16((short)(1 + 2 * sc0))));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)(1 + 2 * sc1))));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_S (82 B) */
static inline float dot1_iq2_s(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    const __m128i shifts = _mm_setr_epi32(8, 6, 4, 2);
    const __m128i m300 = _mm_set1_epi32(0x300);
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 82;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.125f;
        const uint8_t *qs = b + 2, *sgn = b + 34, *qh = b + 66, *scb = b + 74;
        const int8_t *xk = x[k].qs;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c += 2) {
            __m128i i0 = _mm_or_si128(
                _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)iq_ld32(qs, 4 * c))),
                _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh[c]), shifts), m300));
            __m128i i1 = _mm_or_si128(
                _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)iq_ld32(qs, 4 * c + 4))),
                _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(qh[c + 1]), shifts), m300));
            const __m256i g0 = iq_gather4x8(iq2s_grid, i0);
            const __m256i g1 = iq_gather4x8(iq2s_grid, i1);
            uint32_t sb0, sb1;
            __builtin_memcpy(&sb0, sgn + 4 * c, 4);
            __builtin_memcpy(&sb1, sgn + 4 * c + 4, 4);
            const __m256i p0 = _mm256_maddubs_epi16(
                g0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c)),
                                     iq_sign_vec4(sb0)));
            const __m256i p1 = _mm256_maddubs_epi16(
                g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c + 32)),
                                     iq_sign_vec4(sb1)));
            const short lo0 = (short)(1 + 2 * (scb[c] & 0xF)), hi0 = (short)(1 + 2 * (scb[c] >> 4));
            const short lo1 = (short)(1 + 2 * (scb[c + 1] & 0xF)), hi1 = (short)(1 + 2 * (scb[c + 1] >> 4));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p0, _mm256_setr_epi16(
                lo0, lo0, lo0, lo0, lo0, lo0, lo0, lo0, hi0, hi0, hi0, hi0, hi0, hi0, hi0, hi0)));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p1, _mm256_setr_epi16(
                lo1, lo1, lo1, lo1, lo1, lo1, lo1, lo1, hi1, hi1, hi1, hi1, hi1, hi1, hi1, hi1)));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ3_XXS (98 B) */
static inline float dot1_iq3_xxs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 98;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.25f;
        const uint8_t *qs = b + 2, *sc = b + 66;
        const int8_t *xk = x[k].qs;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c += 2) {
            const __m256i i0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * c)));
            const __m256i i1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * c + 8)));
            const __m256i g0 = iq_gather8x4(iq3xxs_grid, i0);
            const __m256i g1 = iq_gather8x4(iq3xxs_grid, i1);
            const uint32_t sw0 = iq_ld32(sc, 4 * c), sw1 = iq_ld32(sc, 4 * c + 4);
            const uint32_t sb0 = (uint32_t)ksigns_iq2xs[(sw0 >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(sw0 >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(sw0 >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(sw0 >> 21) & 0x7F] << 24);
            const uint32_t sb1 = (uint32_t)ksigns_iq2xs[(sw1 >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(sw1 >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(sw1 >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(sw1 >> 21) & 0x7F] << 24);
            const __m256i p0 = _mm256_maddubs_epi16(
                g0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c)),
                                     iq_sign_vec4(sb0)));
            const __m256i p1 = _mm256_maddubs_epi16(
                g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c + 32)),
                                     iq_sign_vec4(sb1)));
            const int scl0 = (int)((sw0 >> 28) & 0xF);
            const int scl1 = (int)((sw1 >> 28) & 0xF);
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p0, _mm256_set1_epi16((short)(1 + 2 * scl0))));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)(1 + 2 * scl1))));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_XS (74 B) */
static inline float dot1_iq2_xs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 74;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.125f;
        const uint8_t *qs = b + 2, *scb = b + 66;
        const int8_t *xk = x[k].qs;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c += 2) {
            const __m128i i0 = _mm_and_si128(
                _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * c))),
                _mm_set1_epi32(511));
            const __m128i i1 = _mm_and_si128(
                _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8 * (c + 1)))),
                _mm_set1_epi32(511));
            const __m256i g0 = iq_gather4x8(iq2xs_grid, i0);
            const __m256i g1 = iq_gather4x8(iq2xs_grid, i1);
            uint16_t a0 = iq_ld16(qs, 8 * c + 0), a1 = iq_ld16(qs, 8 * c + 2),
                     a2 = iq_ld16(qs, 8 * c + 4), a3 = iq_ld16(qs, 8 * c + 6);
            uint16_t b0 = iq_ld16(qs, 8 * (c + 1) + 0), b1 = iq_ld16(qs, 8 * (c + 1) + 2),
                     b2 = iq_ld16(qs, 8 * (c + 1) + 4), b3 = iq_ld16(qs, 8 * (c + 1) + 6);
            const uint32_t sb0 = (uint32_t)ksigns_iq2xs[(a0 >> 9) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(a1 >> 9) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(a2 >> 9) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(a3 >> 9) & 0x7F] << 24);
            const uint32_t sb1 = (uint32_t)ksigns_iq2xs[(b0 >> 9) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(b1 >> 9) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(b2 >> 9) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(b3 >> 9) & 0x7F] << 24);
            const __m256i p0 = _mm256_maddubs_epi16(
                g0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c)),
                                     iq_sign_vec4(sb0)));
            const __m256i p1 = _mm256_maddubs_epi16(
                g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c + 32)),
                                     iq_sign_vec4(sb1)));
            const short lo0 = (short)(1 + 2 * (scb[c] & 0xF)), hi0 = (short)(1 + 2 * (scb[c] >> 4));
            const short lo1 = (short)(1 + 2 * (scb[c + 1] & 0xF)), hi1 = (short)(1 + 2 * (scb[c + 1] >> 4));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p0, _mm256_setr_epi16(
                lo0, lo0, lo0, lo0, lo0, lo0, lo0, lo0, hi0, hi0, hi0, hi0, hi0, hi0, hi0, hi0)));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p1, _mm256_setr_epi16(
                lo1, lo1, lo1, lo1, lo1, lo1, lo1, lo1, hi1, hi1, hi1, hi1, hi1, hi1, hi1, hi1)));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ2_XXS (66 B) */
static inline float dot1_iq2_xxs(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 66;
        const float d = fp16_to_f32(iq_ld16(b, 0)) * 0.125f;
        const uint8_t *qs = b + 2;
        const int8_t *xk = x[k].qs;
        __m256i accv = _mm256_setzero_si256();
        for (int c = 0; c < 8; c += 2) {
            const uint32_t e0 = iq_ld32(qs, 8 * c), e1 = iq_ld32(qs, 8 * c + 8);
            const uint32_t o0 = iq_ld32(qs, 8 * c + 4), o1 = iq_ld32(qs, 8 * c + 12);
            const __m128i i0 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)e0));
            const __m128i i1 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)e1));
            const __m256i g0 = iq_gather4x8(iq2xxs_grid, i0);
            const __m256i g1 = iq_gather4x8(iq2xxs_grid, i1);
            const uint32_t sb0 = (uint32_t)ksigns_iq2xs[(o0 >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(o0 >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(o0 >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(o0 >> 21) & 0x7F] << 24);
            const uint32_t sb1 = (uint32_t)ksigns_iq2xs[(o1 >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(o1 >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(o1 >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(o1 >> 21) & 0x7F] << 24);
            const __m256i p0 = _mm256_maddubs_epi16(
                g0, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c)),
                                     iq_sign_vec4(sb0)));
            const __m256i p1 = _mm256_maddubs_epi16(
                g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xk + 32 * c + 32)),
                                     iq_sign_vec4(sb1)));
            const int scl0 = (int)((o0 >> 28) & 0xF);
            const int scl1 = (int)((o1 >> 28) & 0xF);
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p0, _mm256_set1_epi16((short)(1 + 2 * scl0))));
            accv = _mm256_add_epi32(accv, _mm256_madd_epi16(p1, _mm256_set1_epi16((short)(1 + 2 * scl1))));
        }
        acc += d * x[k].d * (float)iq_hsum(accv);
    }
    return acc;
}

/* ---------------------------------------------------------------- IQ1_M (56 B) */
// grid values are {-1,0,1}, so sign_epi8(x, grid) == grid*x; the +-0.125 delta is
// a second sign vector (0xFF per group when qh&8) scaled by 0.125. Both share the
// per-16 (1+2*sc) integer scale and one per-block d*x.d float multiply.
static inline float dot1_iq1_m(const void *W, const block_q8_K *x, int nb) {
    const uint8_t *w = (const uint8_t *)W;
    const __m256i ones = _mm256_set1_epi8(1);
    float acc = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *b = w + (size_t)k * 56;
        const uint8_t *qs = b, *qh = b + 32, *sc = b + 48;
        const uint16_t s0 = iq_ld16(sc, 0), s1 = iq_ld16(sc, 2),
                       s2 = iq_ld16(sc, 4), s3 = iq_ld16(sc, 6);
        const uint16_t dbits = (uint16_t)(((s0 & 0xF000) >> 12) | ((s1 & 0xF000) >> 8) |
                                          ((s2 & 0xF000) >> 4) | (s3 & 0xF000));
        const float d = fp16_to_f32(dbits);
        __m256i ag = _mm256_setzero_si256(), ad = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            int idxv[4]; uint32_t sb = 0;
            for (int i = 0; i < 4; i++) {
                const int g = 4 * c + i;
                const int qhv = (qh[g >> 1] >> (4 * (g & 1))) & 0xFF;
                idxv[i] = qs[g] | ((qhv & 0x07) << 8);
                if (qhv & 0x08) sb |= 0xFFu << (8 * i);
            }
            const __m128i idx = _mm_setr_epi32(idxv[0], idxv[1], idxv[2], idxv[3]);
            const __m256i gv = _mm256_i32gather_epi64((const long long *)iq1s_grid, idx, 8);
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(x[k].qs + 32 * c));
            const int p0 = 2 * c, p1 = 2 * c + 1;
            const uint16_t w0 = iq_ld16(sc, 2 * (p0 >> 2)), w1 = iq_ld16(sc, 2 * (p1 >> 2));
            const short lo = (short)(2 * ((w0 >> (3 * (p0 & 3))) & 7) + 1);
            const short hi = (short)(2 * ((w1 >> (3 * (p1 & 3))) & 7) + 1);
            const __m256i svec = _mm256_setr_epi16(lo,lo,lo,lo,lo,lo,lo,lo, hi,hi,hi,hi,hi,hi,hi,hi);
            ag = _mm256_add_epi32(ag, _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones, _mm256_sign_epi8(xv, gv)), svec));
            ad = _mm256_add_epi32(ad, _mm256_madd_epi16(
                _mm256_maddubs_epi16(ones, _mm256_sign_epi8(xv, iq_sign_vec4(sb))), svec));
        }
        acc += d * x[k].d * ((float)iq_hsum(ag) + 0.125f * (float)iq_hsum(ad));
    }
    return acc;
}

/* ------------------------------------------------- fused gate+up (Phase 7c)
 *
 * `gate` and `up` share the activation block (`x[k].qs`), so a single pass loads
 * it once, issues the two gathers back-to-back (two independent ~22 cy chains),
 * and keeps two integer accumulators. Each accumulator sees the same per-block
 * additions in the same `k` order as two `dot1_*` calls, so results are
 * bit-identical. Only the 5 hot types are fused; IQ1_M (2 tensors, <1% of routed
 * bytes) falls back to two dot1 calls in the dispatcher below. */

static inline void dot2_iq3_s(const void *Wg, const void *Wu, const block_q8_K *x, int nb,
                              float *og, float *ou) {
    const uint8_t *wg = (const uint8_t *)Wg, *wu = (const uint8_t *)Wu;
    const __m256i shifts = _mm256_setr_epi32(8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i m256 = _mm256_set1_epi32(256);
    float ag = 0.0f, au = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *bg = wg + (size_t)k * 110, *bu = wu + (size_t)k * 110;
        const float dg = fp16_to_f32(iq_ld16(bg, 0)), du = fp16_to_f32(iq_ld16(bu, 0));
        const uint8_t *qg = bg + 2, *hg = bg + 66, *sg = bg + 74, *cg = bg + 106;
        const uint8_t *qu = bu + 2, *hu = bu + 66, *su = bu + 74, *cu = bu + 106;
        const int8_t *xk = x[k].qs;
        __m256i accg = _mm256_setzero_si256(), accu = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xk + 32 * c));
            __m256i ig = _mm256_or_si256(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qg + 8 * c))),
                _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(hg[c]), shifts), m256));
            __m256i iu = _mm256_or_si256(
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qu + 8 * c))),
                _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(hu[c]), shifts), m256));
            const __m256i gg = iq_gather8x4(iq3s_grid, ig);
            const __m256i gu = iq_gather8x4(iq3s_grid, iu);
            uint32_t sbg, sbu;
            __builtin_memcpy(&sbg, sg + 4 * c, 4);
            __builtin_memcpy(&sbu, su + 4 * c, 4);
            const __m256i pg = _mm256_maddubs_epi16(gg, _mm256_sign_epi8(xv, iq_sign_vec4(sbg)));
            const __m256i pu = _mm256_maddubs_epi16(gu, _mm256_sign_epi8(xv, iq_sign_vec4(sbu)));
            const int scg = (cg[c >> 1] >> (4 * (c & 1))) & 0xF;
            const int scu = (cu[c >> 1] >> (4 * (c & 1))) & 0xF;
            accg = _mm256_add_epi32(accg, _mm256_madd_epi16(pg, _mm256_set1_epi16((short)(1 + 2 * scg))));
            accu = _mm256_add_epi32(accu, _mm256_madd_epi16(pu, _mm256_set1_epi16((short)(1 + 2 * scu))));
        }
        ag += dg * x[k].d * (float)iq_hsum(accg);
        au += du * x[k].d * (float)iq_hsum(accu);
    }
    *og = ag;
    *ou = au;
}

static inline void dot2_iq2_s(const void *Wg, const void *Wu, const block_q8_K *x, int nb,
                              float *og, float *ou) {
    const uint8_t *wg = (const uint8_t *)Wg, *wu = (const uint8_t *)Wu;
    const __m128i shifts = _mm_setr_epi32(8, 6, 4, 2);
    const __m128i m300 = _mm_set1_epi32(0x300);
    float ag = 0.0f, au = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *bg = wg + (size_t)k * 82, *bu = wu + (size_t)k * 82;
        const float dg = fp16_to_f32(iq_ld16(bg, 0)) * 0.125f;
        const float du = fp16_to_f32(iq_ld16(bu, 0)) * 0.125f;
        const uint8_t *qg = bg + 2, *sg = bg + 34, *hg = bg + 66, *cg = bg + 74;
        const uint8_t *qu = bu + 2, *su = bu + 34, *hu = bu + 66, *cu = bu + 74;
        const int8_t *xk = x[k].qs;
        __m256i accg = _mm256_setzero_si256(), accu = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xk + 32 * c));
            __m128i ig = _mm_or_si128(
                _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)iq_ld32(qg, 4 * c))),
                _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(hg[c]), shifts), m300));
            __m128i iu = _mm_or_si128(
                _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)iq_ld32(qu, 4 * c))),
                _mm_and_si128(_mm_sllv_epi32(_mm_set1_epi32(hu[c]), shifts), m300));
            const __m256i gg = iq_gather4x8(iq2s_grid, ig);
            const __m256i gu = iq_gather4x8(iq2s_grid, iu);
            uint32_t sbg, sbu;
            __builtin_memcpy(&sbg, sg + 4 * c, 4);
            __builtin_memcpy(&sbu, su + 4 * c, 4);
            const __m256i pg = _mm256_maddubs_epi16(gg, _mm256_sign_epi8(xv, iq_sign_vec4(sbg)));
            const __m256i pu = _mm256_maddubs_epi16(gu, _mm256_sign_epi8(xv, iq_sign_vec4(sbu)));
            const short log = (short)(1 + 2 * (cg[c] & 0xF)), hig = (short)(1 + 2 * (cg[c] >> 4));
            const short lou = (short)(1 + 2 * (cu[c] & 0xF)), hiu = (short)(1 + 2 * (cu[c] >> 4));
            accg = _mm256_add_epi32(accg, _mm256_madd_epi16(pg, _mm256_setr_epi16(
                log, log, log, log, log, log, log, log, hig, hig, hig, hig, hig, hig, hig, hig)));
            accu = _mm256_add_epi32(accu, _mm256_madd_epi16(pu, _mm256_setr_epi16(
                lou, lou, lou, lou, lou, lou, lou, lou, hiu, hiu, hiu, hiu, hiu, hiu, hiu, hiu)));
        }
        ag += dg * x[k].d * (float)iq_hsum(accg);
        au += du * x[k].d * (float)iq_hsum(accu);
    }
    *og = ag;
    *ou = au;
}

static inline void dot2_iq3_xxs(const void *Wg, const void *Wu, const block_q8_K *x, int nb,
                                float *og, float *ou) {
    const uint8_t *wg = (const uint8_t *)Wg, *wu = (const uint8_t *)Wu;
    float ag = 0.0f, au = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *bg = wg + (size_t)k * 98, *bu = wu + (size_t)k * 98;
        const float dg = fp16_to_f32(iq_ld16(bg, 0)) * 0.25f;
        const float du = fp16_to_f32(iq_ld16(bu, 0)) * 0.25f;
        const uint8_t *qg = bg + 2, *cg = bg + 66;
        const uint8_t *qu = bu + 2, *cu = bu + 66;
        const int8_t *xk = x[k].qs;
        __m256i accg = _mm256_setzero_si256(), accu = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xk + 32 * c));
            const __m256i gg = iq_gather8x4(iq3xxs_grid,
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qg + 8 * c))));
            const __m256i gu = iq_gather8x4(iq3xxs_grid,
                _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(qu + 8 * c))));
            const uint32_t swg = iq_ld32(cg, 4 * c), swu = iq_ld32(cu, 4 * c);
            const uint32_t sbg = (uint32_t)ksigns_iq2xs[(swg >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(swg >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(swg >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(swg >> 21) & 0x7F] << 24);
            const uint32_t sbu = (uint32_t)ksigns_iq2xs[(swu >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(swu >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(swu >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(swu >> 21) & 0x7F] << 24);
            const __m256i pg = _mm256_maddubs_epi16(gg, _mm256_sign_epi8(xv, iq_sign_vec4(sbg)));
            const __m256i pu = _mm256_maddubs_epi16(gu, _mm256_sign_epi8(xv, iq_sign_vec4(sbu)));
            const int sclg = (int)((swg >> 28) & 0xF), sclu = (int)((swu >> 28) & 0xF);
            accg = _mm256_add_epi32(accg, _mm256_madd_epi16(pg, _mm256_set1_epi16((short)(1 + 2 * sclg))));
            accu = _mm256_add_epi32(accu, _mm256_madd_epi16(pu, _mm256_set1_epi16((short)(1 + 2 * sclu))));
        }
        ag += dg * x[k].d * (float)iq_hsum(accg);
        au += du * x[k].d * (float)iq_hsum(accu);
    }
    *og = ag;
    *ou = au;
}

static inline void dot2_iq2_xxs(const void *Wg, const void *Wu, const block_q8_K *x, int nb,
                                float *og, float *ou) {
    const uint8_t *wg = (const uint8_t *)Wg, *wu = (const uint8_t *)Wu;
    float ag = 0.0f, au = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *bg = wg + (size_t)k * 66, *bu = wu + (size_t)k * 66;
        const float dg = fp16_to_f32(iq_ld16(bg, 0)) * 0.125f;
        const float du = fp16_to_f32(iq_ld16(bu, 0)) * 0.125f;
        const uint8_t *qg = bg + 2, *qu = bu + 2;
        const int8_t *xk = x[k].qs;
        __m256i accg = _mm256_setzero_si256(), accu = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xk + 32 * c));
            const uint32_t eg = iq_ld32(qg, 8 * c), ogw = iq_ld32(qg, 8 * c + 4);
            const uint32_t eu = iq_ld32(qu, 8 * c), ouw = iq_ld32(qu, 8 * c + 4);
            const __m256i gg = iq_gather4x8(iq2xxs_grid, _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)eg)));
            const __m256i gu = iq_gather4x8(iq2xxs_grid, _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)eu)));
            const uint32_t sbg = (uint32_t)ksigns_iq2xs[(ogw >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(ogw >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(ogw >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(ogw >> 21) & 0x7F] << 24);
            const uint32_t sbu = (uint32_t)ksigns_iq2xs[(ouw >> 0) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(ouw >> 7) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(ouw >> 14) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(ouw >> 21) & 0x7F] << 24);
            const __m256i pg = _mm256_maddubs_epi16(gg, _mm256_sign_epi8(xv, iq_sign_vec4(sbg)));
            const __m256i pu = _mm256_maddubs_epi16(gu, _mm256_sign_epi8(xv, iq_sign_vec4(sbu)));
            const int sclg = (int)((ogw >> 28) & 0xF), sclu = (int)((ouw >> 28) & 0xF);
            accg = _mm256_add_epi32(accg, _mm256_madd_epi16(pg, _mm256_set1_epi16((short)(1 + 2 * sclg))));
            accu = _mm256_add_epi32(accu, _mm256_madd_epi16(pu, _mm256_set1_epi16((short)(1 + 2 * sclu))));
        }
        ag += dg * x[k].d * (float)iq_hsum(accg);
        au += du * x[k].d * (float)iq_hsum(accu);
    }
    *og = ag;
    *ou = au;
}

static inline void dot2_iq2_xs(const void *Wg, const void *Wu, const block_q8_K *x, int nb,
                               float *og, float *ou) {
    const uint8_t *wg = (const uint8_t *)Wg, *wu = (const uint8_t *)Wu;
    float ag = 0.0f, au = 0.0f;
    for (int k = 0; k < nb; k++) {
        const uint8_t *bg = wg + (size_t)k * 74, *bu = wu + (size_t)k * 74;
        const float dg = fp16_to_f32(iq_ld16(bg, 0)) * 0.125f;
        const float du = fp16_to_f32(iq_ld16(bu, 0)) * 0.125f;
        const uint8_t *qg = bg + 2, *cg = bg + 66;
        const uint8_t *qu = bu + 2, *cu = bu + 66;
        const int8_t *xk = x[k].qs;
        __m256i accg = _mm256_setzero_si256(), accu = _mm256_setzero_si256();
        for (int c = 0; c < 8; c++) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xk + 32 * c));
            const __m128i ig = _mm_and_si128(
                _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(qg + 8 * c))),
                _mm_set1_epi32(511));
            const __m128i iu = _mm_and_si128(
                _mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i *)(qu + 8 * c))),
                _mm_set1_epi32(511));
            const __m256i gg = iq_gather4x8(iq2xs_grid, ig);
            const __m256i gu = iq_gather4x8(iq2xs_grid, iu);
            uint16_t g0 = iq_ld16(qg, 8 * c + 0), g1 = iq_ld16(qg, 8 * c + 2),
                     g2 = iq_ld16(qg, 8 * c + 4), g3 = iq_ld16(qg, 8 * c + 6);
            uint16_t u0 = iq_ld16(qu, 8 * c + 0), u1 = iq_ld16(qu, 8 * c + 2),
                     u2 = iq_ld16(qu, 8 * c + 4), u3 = iq_ld16(qu, 8 * c + 6);
            const uint32_t sbg = (uint32_t)ksigns_iq2xs[(g0 >> 9) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(g1 >> 9) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(g2 >> 9) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(g3 >> 9) & 0x7F] << 24);
            const uint32_t sbu = (uint32_t)ksigns_iq2xs[(u0 >> 9) & 0x7F]
                               | ((uint32_t)ksigns_iq2xs[(u1 >> 9) & 0x7F] << 8)
                               | ((uint32_t)ksigns_iq2xs[(u2 >> 9) & 0x7F] << 16)
                               | ((uint32_t)ksigns_iq2xs[(u3 >> 9) & 0x7F] << 24);
            const __m256i pg = _mm256_maddubs_epi16(gg, _mm256_sign_epi8(xv, iq_sign_vec4(sbg)));
            const __m256i pu = _mm256_maddubs_epi16(gu, _mm256_sign_epi8(xv, iq_sign_vec4(sbu)));
            const short log = (short)(1 + 2 * (cg[c] & 0xF)), hig = (short)(1 + 2 * (cg[c] >> 4));
            const short lou = (short)(1 + 2 * (cu[c] & 0xF)), hiu = (short)(1 + 2 * (cu[c] >> 4));
            accg = _mm256_add_epi32(accg, _mm256_madd_epi16(pg, _mm256_setr_epi16(
                log, log, log, log, log, log, log, log, hig, hig, hig, hig, hig, hig, hig, hig)));
            accu = _mm256_add_epi32(accu, _mm256_madd_epi16(pu, _mm256_setr_epi16(
                lou, lou, lou, lou, lou, lou, lou, lou, hiu, hiu, hiu, hiu, hiu, hiu, hiu, hiu)));
        }
        ag += dg * x[k].d * (float)iq_hsum(accg);
        au += du * x[k].d * (float)iq_hsum(accu);
    }
    *og = ag;
    *ou = au;
}

/* ---------------------------------------------------------------- dispatch */

static inline float avx2_moe_dot_iq(int type, const void *w, const block_q8_K *x, int nb) {
    switch (type) {
        case 21: return dot1_iq3_s(w, x, nb);
        case 22: return dot1_iq2_s(w, x, nb);
        case 18: return dot1_iq3_xxs(w, x, nb);
        case 17: return dot1_iq2_xs(w, x, nb);
        case 16: return dot1_iq2_xxs(w, x, nb);
        case 29: return dot1_iq1_m(w, x, nb);
        default: return 0.0f;
    }
}

/* Fused gate+up dispatch: one pass over the activation block, two gathers in
 * flight. Types without a fused variant (IQ1_M, or a mixed pair) fall back to
 * two independent dots, which produce the same numbers. */
static inline void avx2_moe_dot_iq2(int gt, int ut, const void *wg, const void *wu,
                                    const block_q8_K *x, int nb, float *g, float *u) {
    if (gt == ut) {
        switch (gt) {
            case 21: dot2_iq3_s(wg, wu, x, nb, g, u); return;
            case 22: dot2_iq2_s(wg, wu, x, nb, g, u); return;
            case 18: dot2_iq3_xxs(wg, wu, x, nb, g, u); return;
            case 17: dot2_iq2_xs(wg, wu, x, nb, g, u); return;
            case 16: dot2_iq2_xxs(wg, wu, x, nb, g, u); return;
            default: break;
        }
    }
    *g = avx2_moe_dot_iq(gt, wg, x, nb);
    *u = avx2_moe_dot_iq(ut, wu, x, nb);
}

static inline int iq_block_bytes(int type) {
    switch (type) {
        case 21: return 110; case 22: return 82; case 18: return 98;
        case 17: return 74;  case 16: return 66; case 29: return 56;
        default: return 0;
    }
}
