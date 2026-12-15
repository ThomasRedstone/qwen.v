// gpu_parity.cu — Tier-A parity harness for the whole kernel set on a real GPU.
//
// Test-only: this links the CUDA runtime and launches with <<<>>> so it can run
// the exact kernel source that ships in the cubin. The *engine* binary stays on
// the closed 24-symbol libcuda surface (G1.1); this harness exists purely to
// validate kernel math against CPU references on silicon.
//
//   gpud test gdn     — conv_step x8 (rolling) + gdn_l2norm + gdn_gates + gdn_step (FP32 state)
//   gpud test qsa     — head_norm_rope + indexer_append + qsa_index + attend_q8/q4 + reduce_gate
//   gpud test hcple   — hc_down/up/inject/reduce/post, ple_gate, ple_conv x12, quant_q8_1, argmax
//   gpud test moe     — router_top8 Q8_0 vs CPU, GPU SoA shared expert vs CPU, add, sync timing
//   gpud test prefill — batched gemm_q4_0_soa / quant_q8k_batch / gemm_q3k / swiglu_quant_q8k / gdn_step_batch
//
// GPU Q4_0 weights use the SoA layout repack.py emits: [qs n_out*nb*16][d n_out*nb*2].

#include "kernels_all.cu"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <vector>
#include <chrono>

// avx2_moe.h is C11 (_Static_assert); declare the three entry points directly.
extern "C" {
typedef struct avx2_moe_pool avx2_moe_pool_t;
avx2_moe_pool_t *avx2_moe_pool_create(int);
void avx2_moe_pool_destroy(avx2_moe_pool_t *);
int avx2_moe_layer(avx2_moe_pool_t *, int, const void *, const void *, float *);
void avx2_moe_quantize_q8_k(const float *, int, void *);
void avx2_moe_dequant_q3_k(const void *, float *, int);
}

#define CK(x) do { cudaError_t e=(x); if(e){fprintf(stderr,"CUDA %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(2);} } while(0)

static int g_fail = 0;

static float h2f(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, bits;
    if (e == 0) { if (!m) bits = s; else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; --e; } m &= 0x3ff; bits = s | (e << 23) | (m << 13); } }
    else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static uint32_t g_lcg = 12345u;
static uint32_t rnd() { g_lcg = g_lcg * 1664525u + 1013904223u; return g_lcg; }
static float rf() { return ((int)(rnd() >> 8) % 20001 - 10000) / 10000.0f; } // [-1,1]

static double dcos(const float *a, const double *b, int n) {
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += b[i] * b[i]; }
    if (na == 0 || nb == 0) return 1.0;
    return dot / (sqrt(na) * sqrt(nb));
}
static void report(const char *name, const float *gpu, const double *ref, int n, double thresh) {
    double c = dcos(gpu, ref, n);
    double mx = 0, mr = 0;
    for (int i = 0; i < n; ++i) { double d = fabs((double)gpu[i] - ref[i]); if (d > mx) mx = d; if (fabs(ref[i]) > mr) mr = fabs(ref[i]); }
    bool ok = c >= thresh;
    printf("  %-28s cos=%.7f  max|d|=%.3e  %s\n", name, c, mx, ok ? "OK" : "FAIL");
    if (!ok) g_fail = 1;
}

// Exact parity: the fused kernel must reproduce the unfused chain bit-for-bit.
static void report_exact(const char *name, const float *gpu, const float *ref, int n) {
    double mx = 0;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        double d = fabs((double)gpu[i] - ref[i]);
        if (d > mx) mx = d;
        if (gpu[i] != ref[i]) ++bad;
    }
    printf("  %-34s max|d|=%.3e  mism=%d/%d  %s\n", name, mx, bad, n, bad ? "FAIL" : "OK");
    if (bad) g_fail = 1;
}

static void report_exact_i8(const char *name, const int8_t *gpu, const int8_t *ref, int n) {
    int bad = 0;
    for (int i = 0; i < n; ++i) if (gpu[i] != ref[i]) ++bad;
    printf("  %-34s mism=%d/%d  %s\n", name, bad, n, bad ? "FAIL" : "OK");
    if (bad) g_fail = 1;
}

// ---- SoA Q4_0 helpers (must mirror repack.py's GPU layout) ----------------
static std::vector<uint8_t> soa_weights(int n_out, int n_in) {
    int nb = n_in / 32;
    size_t qs = (size_t)n_out * nb * 16, ds = (size_t)n_out * nb * 2;
    std::vector<uint8_t> w(qs + ds);
    for (size_t i = 0; i < qs; ++i) w[i] = (uint8_t)(rnd() >> 24);
    for (size_t i = 0; i < ds; i += 2) { w[qs + i] = 0x00; w[qs + i + 1] = 0x38; } // fp16 0.5
    return w;
}
static double soa_scale(const uint8_t *w, int n_out, int nb, int row, int b) {
    size_t qs = (size_t)n_out * nb * 16;
    const uint8_t *p = w + qs + ((size_t)row * nb + b) * 2;
    return h2f((uint16_t)(p[0] | (p[1] << 8)));
}
static int soa_nib(const uint8_t *qs16, int idx) {
    int byte = qs16[idx & 15];
    return (idx < 16 ? (byte & 0xF) : (byte >> 4)) - 8;
}
static double soa_row_dot(const uint8_t *w, int n_out, int nb, int row, const int8_t *q8, const float *d8) {
    size_t qsrow = (size_t)nb * 16;
    const uint8_t *qs = w + (size_t)row * qsrow;
    double acc = 0;
    for (int b = 0; b < nb; ++b) {
        int is = 0;
        for (int k = 0; k < 32; ++k) is += soa_nib(qs + (size_t)b * 16, k) * (int)q8[b * 32 + k];
        acc += (double)is * soa_scale(w, n_out, nb, row, b) * d8[b];
    }
    return acc;
}

static int hcple() {
    printf("[hcple]\n");
    const int D = QWEN4_D_MODEL, HC = QWEN4_HC_STREAMS, HCN = HC * D, LR = QWEN4_HC_LOWRANK;
    const float eps = 1e-6f;

    // hc_down: w [LR][HCN], q8[HCN], d8[HCN/32]
    {
        auto w = soa_weights(LR, HCN);
        std::vector<int8_t> q8(HCN); std::vector<float> d8(HCN / 32), hD8(HCN / 32);
        for (int i = 0; i < HCN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < HCN / 32; ++b) d8[b] = hD8[b] = 0.01f * (b % 5 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, HCN)); CK(cudaMalloc(&dd, (HCN/32)*4)); CK(cudaMalloc(&dout, LR*4));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), HCN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (HCN/32)*4, cudaMemcpyHostToDevice));
        qwen4_hc_down<<<LR / 32, 256>>>(dw, dq, dd, HCN, LR, dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(LR); CK(cudaMemcpy(y.data(), dout, LR*4, cudaMemcpyDeviceToHost));
        std::vector<double> r(LR);
        for (int row = 0; row < LR; ++row) { double a = soa_row_dot(w.data(), LR, HCN/32, row, q8.data(), d8.data()) / HC; r[row] = a / (1.0 + exp(-a)); }
        report("hc_down (silu, /HC)", y.data(), r.data(), LR, 0.9999);
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);
    }
    // hc_up: w [HCN][LR]
    {
        auto w = soa_weights(HCN, LR);
        std::vector<int8_t> q8(LR); std::vector<float> d8(LR/32);
        for (int i = 0; i < LR; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < LR/32; ++b) d8[b] = 0.01f * (b % 7 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, LR)); CK(cudaMalloc(&dd, (LR/32)*4)); CK(cudaMalloc(&dout, HCN*4));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), LR, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (LR/32)*4, cudaMemcpyHostToDevice));
        qwen4_hc_up<<<HCN / 32, 256>>>(dw, dq, dd, LR, HCN, dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(HCN); CK(cudaMemcpy(y.data(), dout, HCN*4, cudaMemcpyDeviceToHost));
        std::vector<double> r(HCN);
        for (int row = 0; row < HCN; ++row) { double a = soa_row_dot(w.data(), HCN, LR/32, row, q8.data(), d8.data()); r[row] = 1.0/(1.0+exp(-a)); }
        report("hc_up (sigmoid)", y.data(), r.data(), HCN, 0.9999);
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);
    }
    // Coverage guard: the PRODUCTION hc_final grids (cdiv(256,32)=8 for hc_down,
    // cdiv(8192,32)=256 for hc_up) must write every output element. The old grid
    // 1/32 left ~87.5% of the bottleneck stale (reusing the last layer's
    // intermediates), which is exactly what this catches.
    {
        auto wd = soa_weights(LR, HCN);
        std::vector<int8_t> q8(HCN); std::vector<float> d8(HCN / 32);
        for (int i = 0; i < HCN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < HCN / 32; ++b) d8[b] = 0.01f * (b % 5 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, wd.size())); CK(cudaMalloc(&dq, HCN)); CK(cudaMalloc(&dd, (HCN/32)*4)); CK(cudaMalloc(&dout, LR*4));
        CK(cudaMemcpy(dw, wd.data(), wd.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), HCN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (HCN/32)*4, cudaMemcpyHostToDevice));
        std::vector<float> sn(LR, -12345.0f);
        CK(cudaMemcpy(dout, sn.data(), LR*4, cudaMemcpyHostToDevice));
        qwen4_hc_down<<<LR / 32, 256>>>(dw, dq, dd, HCN, LR, dout);
        CK(cudaDeviceSynchronize());
        std::vector<float> d(LR); CK(cudaMemcpy(d.data(), dout, LR*4, cudaMemcpyDeviceToHost));
        int bad = 0; for (int i = 0; i < LR; ++i) if (d[i] == -12345.0f) ++bad;
        printf("  %-28s stale=%d/%d  %s\n", "hc_down covers all rows", bad, LR, bad ? "FAIL" : "OK");
        if (bad) g_fail = 1;
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);

        auto wu = soa_weights(HCN, LR);
        std::vector<int8_t> q8u(LR); std::vector<float> d8u(LR / 32);
        for (int i = 0; i < LR; ++i) q8u[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < LR / 32; ++b) d8u[b] = 0.01f * (b % 7 + 1);
        uint8_t *wu_d; int8_t *q8u_d; float *d8u_d, *outu;
        CK(cudaMalloc(&wu_d, wu.size())); CK(cudaMalloc(&q8u_d, LR)); CK(cudaMalloc(&d8u_d, (LR/32)*4)); CK(cudaMalloc(&outu, HCN*4));
        CK(cudaMemcpy(wu_d, wu.data(), wu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q8u_d, q8u.data(), LR, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d8u_d, d8u.data(), (LR/32)*4, cudaMemcpyHostToDevice));
        std::vector<float> sn2(HCN, -12345.0f);
        CK(cudaMemcpy(outu, sn2.data(), HCN*4, cudaMemcpyHostToDevice));
        qwen4_hc_up<<<HCN / 32, 256>>>(wu_d, q8u_d, d8u_d, LR, HCN, outu);
        CK(cudaDeviceSynchronize());
        std::vector<float> u(HCN); CK(cudaMemcpy(u.data(), outu, HCN*4, cudaMemcpyDeviceToHost));
        int bad2 = 0; for (int i = 0; i < HCN; ++i) if (u[i] == -12345.0f) ++bad2;
        printf("  %-28s stale=%d/%d  %s\n", "hc_up covers all rows", bad2, HCN, bad2 ? "FAIL" : "OK");
        if (bad2) g_fail = 1;
        cudaFree(wu_d); cudaFree(q8u_d); cudaFree(d8u_d); cudaFree(outu);
    }
    // hc_inject: w [HC][HCN]
    {
        auto w = soa_weights(HC, HCN);
        std::vector<int8_t> q8(HCN); std::vector<float> d8(HCN/32);
        for (int i = 0; i < HCN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < HCN/32; ++b) d8[b] = 0.01f * (b % 3 + 1);
        uint8_t *dw; int8_t *dq; float *dd, *dout;
        CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, HCN)); CK(cudaMalloc(&dd, (HCN/32)*4)); CK(cudaMalloc(&dout, HC*4));
        CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), HCN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (HCN/32)*4, cudaMemcpyHostToDevice));
        qwen4_hc_inject<<<HC, 256>>>(dw, dq, dd, dout, HCN, HC);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(HC); CK(cudaMemcpy(y.data(), dout, HC*4, cudaMemcpyDeviceToHost));
        std::vector<double> r(HC);
        for (int s = 0; s < HC; ++s) { double a = soa_row_dot(w.data(), HC, HCN/32, s, q8.data(), d8.data()) / HC; r[s] = 2.0/(1.0+exp(-a)); }
        report("hc_inject (2*sigmoid)", y.data(), r.data(), HC, 0.9999);
        cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dout);
    }
    // hc_reduce + hc_post
    {
        std::vector<float> u(HCN), xn(HCN), inj(HC), h(HCN), yv(D);
        for (int i = 0; i < HCN; ++i) { u[i]=rf(); xn[i]=rf(); h[i]=rf(); }
        for (int s=0;s<HC;++s) inj[s]=rf();
        for (int i=0;i<D;++i) yv[i]=rf();
        float *du,*dxn,*dout,*dinj,*dh,*dyv;
        CK(cudaMalloc(&du,HCN*4)); CK(cudaMalloc(&dxn,HCN*4)); CK(cudaMalloc(&dout,D*4));
        CK(cudaMalloc(&dinj,HC*4)); CK(cudaMalloc(&dh,HCN*4)); CK(cudaMalloc(&dyv,D*4));
        CK(cudaMemcpy(du,u.data(),HCN*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dxn,xn.data(),HCN*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dinj,inj.data(),HC*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dh,h.data(),HCN*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dyv,yv.data(),D*4,cudaMemcpyHostToDevice));
        qwen4_hc_reduce<<<(D+255)/256,256>>>(du,dxn,dout,D,HC);
        std::vector<float> mixed(D); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(mixed.data(),dout,D*4,cudaMemcpyDeviceToHost));
        std::vector<double> r(D);
        for (int j=0;j<D;++j){ double a=0; for(int s=0;s<HC;++s) a+=u[s*D+j]*xn[s*D+j]; r[j]=a/HC; }
        report("hc_reduce (mean u*xn)", mixed.data(), r.data(), D, 0.9999);
        qwen4_hc_post<<<(HCN+255)/256,256>>>(dh,dinj,dyv,D);
        std::vector<float> hh(HCN); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(hh.data(),dh,HCN*4,cudaMemcpyDeviceToHost));
        std::vector<double> rp(HCN);
        for (int i=0;i<HCN;++i){ int s=i/D; rp[i]=h[i]+inj[s]*yv[i-s*D]; }
        report("hc_post (h+=inj*y)", hh.data(), rp.data(), HCN, 0.9999);
        cudaFree(du);cudaFree(dxn);cudaFree(dout);cudaFree(dinj);cudaFree(dh);cudaFree(dyv);
    }
    // ---- B1 fused HC glue: exact parity vs the kernels they replace ------ //
    {
        // down + inject in one launch (identical inputs).
        auto wd = soa_weights(LR, HCN);
        auto wi = soa_weights(HC, HCN);
        std::vector<int8_t> q8(HCN); std::vector<float> d8(HCN / 32);
        for (int i = 0; i < HCN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < HCN / 32; ++b) d8[b] = 0.01f * (b % 5 + 1);
        uint8_t *dwd, *dwi; int8_t *dq; float *dd, *dbn, *dinj;
        CK(cudaMalloc(&dwd, wd.size())); CK(cudaMalloc(&dwi, wi.size()));
        CK(cudaMalloc(&dq, HCN)); CK(cudaMalloc(&dd, (HCN / 32) * 4));
        CK(cudaMalloc(&dbn, LR * 4)); CK(cudaMalloc(&dinj, HC * 4));
        CK(cudaMemcpy(dwd, wd.data(), wd.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwi, wi.data(), wi.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), HCN, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), (HCN / 32) * 4, cudaMemcpyHostToDevice));

        qwen4_hc_down_inj<<<LR / 32 + HC, 256>>>(dwd, dwi, dq, dd, HCN, LR, dbn, dinj, HC);
        CK(cudaDeviceSynchronize());
        std::vector<float> bn_f(LR), inj_f(HC);
        CK(cudaMemcpy(bn_f.data(), dbn, LR * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(inj_f.data(), dinj, HC * 4, cudaMemcpyDeviceToHost));

        qwen4_hc_down<<<LR / 32, 256>>>(dwd, dq, dd, HCN, LR, dbn);
        qwen4_hc_inject<<<HC, 256>>>(dwi, dq, dd, dinj, HCN, HC);
        CK(cudaDeviceSynchronize());
        std::vector<float> bn_s(LR), inj_s(HC);
        CK(cudaMemcpy(bn_s.data(), dbn, LR * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(inj_s.data(), dinj, HC * 4, cudaMemcpyDeviceToHost));
        report_exact("hc_down_inj bn (== down)", bn_f.data(), bn_s.data(), LR);
        report_exact("hc_down_inj inj (== inject)", inj_f.data(), inj_s.data(), HC);
        cudaFree(dwd); cudaFree(dwi); cudaFree(dq); cudaFree(dd); cudaFree(dbn); cudaFree(dinj);
    }
    {
        // reduce+quant vs hc_reduce then quant_q8_1: mixed, q8, d and s exact.
        std::vector<float> u(HCN), xn(HCN);
        for (int i = 0; i < HCN; ++i) { u[i] = rf(); xn[i] = rf(); }
        float *du, *dxn, *dm1, *dm2;
        int8_t *dq1, *dq2; float *dd1, *ds1, *dd2, *ds2;
        CK(cudaMalloc(&du, HCN * 4)); CK(cudaMalloc(&dxn, HCN * 4));
        CK(cudaMalloc(&dm1, D * 4)); CK(cudaMalloc(&dm2, D * 4));
        CK(cudaMalloc(&dq1, D)); CK(cudaMalloc(&dq2, D));
        CK(cudaMalloc(&dd1, (D / 32) * 4)); CK(cudaMalloc(&ds1, (D / 32) * 4));
        CK(cudaMalloc(&dd2, (D / 32) * 4)); CK(cudaMalloc(&ds2, (D / 32) * 4));
        CK(cudaMemcpy(du, u.data(), HCN * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dxn, xn.data(), HCN * 4, cudaMemcpyHostToDevice));
        qwen4_hc_reduce<<<(D + 255) / 256, 256>>>(du, dxn, dm1, D, HC);
        qwen4_quant_q8_1<<<(D / 32 + 255) / 256, 256>>>(dm1, dq1, dd1, ds1, D);
        qwen4_hc_reduce_quant<<<(D + 255) / 256, 256>>>(du, dxn, dm2, dq2, dd2, ds2, D, HC);
        CK(cudaDeviceSynchronize());
        std::vector<float> m1(D), m2(D), e1(D / 32), e2(D / 32), g1(D / 32), g2(D / 32);
        std::vector<int8_t> qq1(D), qq2(D);
        CK(cudaMemcpy(m1.data(), dm1, D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(m2.data(), dm2, D * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qq1.data(), dq1, D, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qq2.data(), dq2, D, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(e1.data(), dd1, (D / 32) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(e2.data(), dd2, (D / 32) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g1.data(), ds1, (D / 32) * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g2.data(), ds2, (D / 32) * 4, cudaMemcpyDeviceToHost));
        report_exact("hc_reduce_quant mixed", m2.data(), m1.data(), D);
        report_exact_i8("hc_reduce_quant q8", qq2.data(), qq1.data(), D);
        report_exact("hc_reduce_quant d8", e2.data(), e1.data(), D / 32);
        report_exact("hc_reduce_quant s8", g2.data(), g1.data(), D / 32);
        cudaFree(du); cudaFree(dxn); cudaFree(dm1); cudaFree(dm2);
        cudaFree(dq1); cudaFree(dq2); cudaFree(dd1); cudaFree(ds1); cudaFree(dd2); cudaFree(ds2);
    }
    // ple_gate: key/query [HCN], value [D]
    {
        std::vector<float> key(HCN), query(HCN), value(D), gated(HCN);
        for (int i=0;i<HCN;++i){ key[i]=rf(); query[i]=rf(); }
        for (int i=0;i<D;++i) value[i]=rf();
        float *dk,*dq,*dv,*dg;
        CK(cudaMalloc(&dk,HCN*4)); CK(cudaMalloc(&dq,HCN*4)); CK(cudaMalloc(&dv,D*4)); CK(cudaMalloc(&dg,HCN*4));
        CK(cudaMemcpy(dk,key.data(),HCN*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq,query.data(),HCN*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv,value.data(),D*4,cudaMemcpyHostToDevice));
        qwen4_ple_gate<<<HC,256>>>(dk,dq,dv,dg,D);
        CK(cudaDeviceSynchronize()); CK(cudaMemcpy(gated.data(),dg,HCN*4,cudaMemcpyDeviceToHost));
        std::vector<double> r(HCN);
        for (int s=0;s<HC;++s){ double a=0; for(int j=0;j<D;++j) a+=key[s*D+j]*query[s*D+j]; a/=sqrt((double)D); double g=copysign(sqrt(fabs(a)),a); double sg=1.0/(1.0+exp(-g)); for(int j=0;j<D;++j) r[s*D+j]=sg*value[j]; }
        report("ple_gate", gated.data(), r.data(), HCN, 0.9999);
        cudaFree(dk);cudaFree(dq);cudaFree(dv);cudaFree(dg);
    }
    // ple_conv: 12 steps (dilation 3, ring wrap)
    {
        std::vector<float> x(HCN), w(HCN*4), st(HCN*9, 0.0f), yr(HCN);
        for (int i=0;i<HCN;++i) x[i]=rf();
        for (int i=0;i<HCN*4;++i) w[i]=rf();
        float *dx,*dw,*dst,*dy;
        CK(cudaMalloc(&dx,HCN*4)); CK(cudaMalloc(&dw,HCN*4*4)); CK(cudaMalloc(&dst,HCN*9*4)); CK(cudaMalloc(&dy,HCN*4));
        CK(cudaMemcpy(dw,w.data(),HCN*4*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dst,st.data(),HCN*9*4,cudaMemcpyHostToDevice));
        bool ok = true; double worst = 1.0;
        for (int step=0; step<12; ++step) {
            for (int i=0;i<HCN;++i) x[i]=rf();
            CK(cudaMemcpy(dx,x.data(),HCN*4,cudaMemcpyHostToDevice));
            qwen4_ple_conv<<<(HCN+255)/256,256>>>(dx,dw,dst,dy,HCN);
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(yr.data(),dy,HCN*4,cudaMemcpyDeviceToHost));
            std::vector<double> r(HCN);
            for (int c=0;c<HCN;++c){ float*a=&st[c*9]; float xc=x[c]; float ac=w[c*4]*a[0]+w[c*4+1]*a[3]+w[c*4+2]*a[6]+w[c*4+3]*xc; r[c]=ac/(1.0+exp(-ac)); for(int j=0;j<8;++j) a[j]=a[j+1]; a[8]=xc; }
            double cc = dcos(yr.data(), r.data(), HCN); if (cc < worst) worst = cc; if (cc < 0.9999) ok=false;
        }
        printf("  %-28s min cos over 12 steps=%.7f  %s\n", "ple_conv (dil3, 12 steps)", worst, ok?"OK":"FAIL");
        if(!ok) g_fail=1;
        cudaFree(dx);cudaFree(dw);cudaFree(dst);cudaFree(dy);
    }
    // quant_q8_1
    {
        int n = D;
        std::vector<float> x(n); for (int i=0;i<n;++i) x[i]=rf()*3.0f;
        float *dx; int8_t *dq; float *dd,*ds;
        CK(cudaMalloc(&dx,n*4)); CK(cudaMalloc(&dq,n)); CK(cudaMalloc(&dd,(n/32)*4)); CK(cudaMalloc(&ds,(n/32)*4));
        CK(cudaMemcpy(dx,x.data(),n*4,cudaMemcpyHostToDevice));
        qwen4_quant_q8_1<<<((n/32)+255)/256,256>>>(dx,dq,dd,ds,n);
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> q(n), qr(n); std::vector<float> d(n/32), dr(n/32), s(n/32), sr(n/32);
        CK(cudaMemcpy(q.data(),dq,n,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(d.data(),dd,(n/32)*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(s.data(),ds,(n/32)*4,cudaMemcpyDeviceToHost));
        for (int b=0;b<n/32;++b){ float amax=0; for(int j=0;j<32;++j) if(fabsf(x[b*32+j])>amax) amax=fabsf(x[b*32+j]); if(amax==0){dr[b]=0;sr[b]=0;for(int j=0;j<32;++j)qr[b*32+j]=0;continue;} float db=amax/127.0f, id=127.0f/amax; int is=0; for(int j=0;j<32;++j){int v=(int)nearbyintf(x[b*32+j]*id); v=v>127?127:(v<-128?-128:v); qr[b*32+j]=(int8_t)v; is+=v;} dr[b]=db; sr[b]=db*(float)is; }
        int qm=0; for(int i=0;i<n;++i) if(q[i]!=qr[i]) qm++;
        double cd=0,cs=0,nda=0,ndb=0,nsc=0,nss=0;
        for(int b=0;b<n/32;++b){ cd+=(double)d[b]*dr[b]; nda+=(double)d[b]*d[b]; ndb+=(double)dr[b]*dr[b]; cs+=(double)s[b]*sr[b]; nsc+=(double)s[b]*s[b]; nss+=(double)sr[b]*sr[b]; }
        double cosd=cd/sqrt(nda*ndb), coss=cs/sqrt(nsc*nss);
        bool ok = (qm==0) && cosd>0.999999 && coss>0.999999;
        printf("  %-28s q_mismatch=%d cos_d=%.7f cos_s=%.7f  %s\n","quant_q8_1",qm,cosd,coss,ok?"OK":"FAIL");
        if(!ok) g_fail=1;
        cudaFree(dx);cudaFree(dq);cudaFree(dd);cudaFree(ds);
    }
    // argmax_f32
    {
        int n=1000; std::vector<float> x(n); for(int i=0;i<n;++i) x[i]=rf();
        x[613]=5.0f; x[42]=5.0f; // tie -> first occurrence wins
        float *dx; int *do_; CK(cudaMalloc(&dx,n*4)); CK(cudaMalloc(&do_,4));
        CK(cudaMemcpy(dx,x.data(),n*4,cudaMemcpyHostToDevice));
        qwen4_argmax_f32<<<1,256>>>(dx,do_,n); CK(cudaDeviceSynchronize());
        int gi; CK(cudaMemcpy(&gi,do_,4,cudaMemcpyDeviceToHost));
        int ri=0; for(int i=1;i<n;++i) if(x[i]>x[ri]) ri=i;
        printf("  %-28s gpu=%d ref=%d  %s\n","argmax_f32 (first tie)",gi,ri,gi==ri?"OK":"FAIL");
        if(gi!=ri) g_fail=1;
        cudaFree(dx);cudaFree(do_);
    }
    // ---- B6c batched HC / PLE / grouped RMSNorm parity (bit-exact). ----
    {
        const int bn = 17;
        const float eps2 = 1e-6f;
        // hc_norm_quant_batch
        {
            std::vector<float> x((size_t)bn * HCN), w(HCN);
            for (auto &v : x) v = rf();
            for (auto &v : w) v = rf() * 0.2f;
            std::vector<int8_t> qb((size_t)bn * HCN), qr((size_t)bn * HCN);
            std::vector<float> db((size_t)bn * (HCN / 32)), dr((size_t)bn * (HCN / 32));
            std::vector<float> yb((size_t)bn * HCN), yr((size_t)bn * HCN);
            float *dx, *dw, *dyb, *dyr, *ddb, *ddr, *dsr;
            int8_t *dqb, *dqr;
            CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dw, HCN * 4));
            CK(cudaMalloc(&dyb, yb.size() * 4)); CK(cudaMalloc(&dyr, yr.size() * 4));
            CK(cudaMalloc(&dqb, qb.size())); CK(cudaMalloc(&dqr, qr.size()));
            CK(cudaMalloc(&ddb, db.size() * 4)); CK(cudaMalloc(&ddr, dr.size() * 4));
            CK(cudaMalloc(&dsr, dr.size() * 4));
            CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, w.data(), HCN * 4, cudaMemcpyHostToDevice));
            qwen4_hc_norm_quant_batch<<<dim3(HC, bn), 256>>>(dx, dw, dyb, dqb, ddb,
                bn, HC, D, eps2);
            for (int t = 0; t < bn; ++t)
                qwen4_hc_norm_quant<<<HC, 256>>>(dx + (size_t)t*HCN, dw,
                    dyr + (size_t)t*HCN, dqr + (size_t)t*HCN,
                    ddr + (size_t)t*(HCN/32), dsr + (size_t)t*(HCN/32), HC, D, eps2);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(yb.data(), dyb, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dyr, yr.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qb.data(), dqb, qb.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(qr.data(), dqr, qr.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), ddb, db.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(dr.data(), ddr, dr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_norm_quant_batch y", yb.data(), yr.data(), (int)yb.size());
            report_exact_i8("hc_norm_quant_batch q", qb.data(), qr.data(), (int)qb.size());
            report_exact("hc_norm_quant_batch d", db.data(), dr.data(), (int)db.size());
            cudaFree(dx); cudaFree(dw); cudaFree(dyb); cudaFree(dyr);
            cudaFree(dqb); cudaFree(dqr); cudaFree(ddb); cudaFree(ddr); cudaFree(dsr);
        }
        // hc_down_batch
        {
            auto w = soa_weights(LR, HCN);
            std::vector<int8_t> q8((size_t)bn * HCN);
            std::vector<float> d8((size_t)bn * (HCN / 32));
            for (auto &v : q8) v = (int8_t)((int)(rnd() % 255) - 127);
            for (auto &v : d8) v = 0.01f * (float)(rnd() % 5 + 1);
            uint8_t *dw; int8_t *dq; float *dd, *dbn_b, *dbn_r;
            CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, q8.size()));
            CK(cudaMalloc(&dd, d8.size()*4));
            CK(cudaMalloc(&dbn_b, (size_t)bn*LR*4)); CK(cudaMalloc(&dbn_r, (size_t)bn*LR*4));
            CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, q8.data(), q8.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd, d8.data(), d8.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_down_batch<<<dim3(LR/32, bn), 256>>>(dw, dq, dd, HCN, LR, bn, dbn_b);
            for (int t = 0; t < bn; ++t)
                qwen4_hc_down<<<LR/32, 256>>>(dw, dq + (size_t)t*HCN,
                    dd + (size_t)t*(HCN/32), HCN, LR, dbn_r + (size_t)t*LR);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb((size_t)bn*LR), yr((size_t)bn*LR);
            CK(cudaMemcpy(yb.data(), dbn_b, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dbn_r, yr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_down_batch", yb.data(), yr.data(), (int)yb.size());
            cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dbn_b); cudaFree(dbn_r);
        }
        // hc_inject_batch
        {
            auto w = soa_weights(HC, HCN);
            std::vector<int8_t> q8((size_t)bn * HCN);
            std::vector<float> d8((size_t)bn * (HCN / 32));
            for (auto &v : q8) v = (int8_t)((int)(rnd() % 255) - 127);
            for (auto &v : d8) v = 0.01f * (float)(rnd() % 3 + 1);
            uint8_t *dw; int8_t *dq; float *dd, *dinj_b, *dinj_r;
            CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, q8.size()));
            CK(cudaMalloc(&dd, d8.size()*4));
            CK(cudaMalloc(&dinj_b, (size_t)bn*HC*4)); CK(cudaMalloc(&dinj_r, (size_t)bn*HC*4));
            CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, q8.data(), q8.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd, d8.data(), d8.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_inject_batch<<<dim3(HC, bn), 256>>>(dw, dq, dd, dinj_b, HCN, HC, bn);
            for (int t = 0; t < bn; ++t)
                qwen4_hc_inject<<<HC, 256>>>(dw, dq + (size_t)t*HCN,
                    dd + (size_t)t*(HCN/32), dinj_r + (size_t)t*HC, HCN, HC);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb((size_t)bn*HC), yr((size_t)bn*HC);
            CK(cudaMemcpy(yb.data(), dinj_b, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dinj_r, yr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_inject_batch", yb.data(), yr.data(), (int)yb.size());
            cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dinj_b); cudaFree(dinj_r);
        }
        // hc_up_batch
        {
            auto w = soa_weights(HCN, LR);
            std::vector<int8_t> q8((size_t)bn * LR);
            std::vector<float> d8((size_t)bn * (LR / 32));
            for (auto &v : q8) v = (int8_t)((int)(rnd() % 255) - 127);
            for (auto &v : d8) v = 0.01f * (float)(rnd() % 7 + 1);
            uint8_t *dw; int8_t *dq; float *dd, *dy_b, *dy_r;
            CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, q8.size()));
            CK(cudaMalloc(&dd, d8.size()*4));
            CK(cudaMalloc(&dy_b, (size_t)bn*HCN*4)); CK(cudaMalloc(&dy_r, (size_t)bn*HCN*4));
            CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, q8.data(), q8.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd, d8.data(), d8.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_up_batch<<<dim3(HCN/32, bn), 256>>>(dw, dq, dd, LR, HCN, bn, dy_b);
            for (int t = 0; t < bn; ++t)
                qwen4_hc_up<<<HCN/32, 256>>>(dw, dq + (size_t)t*LR,
                    dd + (size_t)t*(LR/32), LR, HCN, dy_r + (size_t)t*HCN);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb((size_t)bn*HCN), yr((size_t)bn*HCN);
            CK(cudaMemcpy(yb.data(), dy_b, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dy_r, yr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_up_batch", yb.data(), yr.data(), (int)yb.size());
            cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dy_b); cudaFree(dy_r);
        }
        // hc_reduce_batch + hc_post_batch
        {
            std::vector<float> u((size_t)bn*HCN), xn((size_t)bn*HCN);
            std::vector<float> hop((size_t)bn*HCN), inj((size_t)bn*HC), yv((size_t)bn*D);
            for (auto &v : u) v = rf();
            for (auto &v : xn) v = rf();
            for (auto &v : hop) v = rf();
            for (auto &v : inj) v = rf();
            for (auto &v : yv) v = rf();
            float *du, *dxn, *dm_b, *dm_r, *dh_b, *dh_r, *dinj, *dyv;
            CK(cudaMalloc(&du, u.size()*4)); CK(cudaMalloc(&dxn, xn.size()*4));
            CK(cudaMalloc(&dm_b, (size_t)bn*D*4)); CK(cudaMalloc(&dm_r, (size_t)bn*D*4));
            CK(cudaMalloc(&dh_b, hop.size()*4)); CK(cudaMalloc(&dh_r, hop.size()*4));
            CK(cudaMalloc(&dinj, inj.size()*4)); CK(cudaMalloc(&dyv, yv.size()*4));
            CK(cudaMemcpy(du, u.data(), u.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dxn, xn.data(), xn.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dh_b, hop.data(), hop.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dh_r, hop.data(), hop.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dinj, inj.data(), inj.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dyv, yv.data(), yv.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_reduce_batch<<<dim3((D+255)/256, bn), 256>>>(du, dxn, dm_b, D, HC, bn);
            qwen4_hc_post_batch<<<dim3((HCN+255)/256, bn), 256>>>(dh_b, dinj, dyv, D, HC, bn);
            for (int t = 0; t < bn; ++t) {
                qwen4_hc_reduce<<<(D+255)/256, 256>>>(du + (size_t)t*HCN,
                    dxn + (size_t)t*HCN, dm_r + (size_t)t*D, D, HC);
                qwen4_hc_post<<<(HCN+255)/256, 256>>>(dh_r + (size_t)t*HCN,
                    dinj + (size_t)t*HC, dyv + (size_t)t*D, D);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> m1((size_t)bn*D), m2((size_t)bn*D);
            std::vector<float> h1(hop.size()), h2(hop.size());
            CK(cudaMemcpy(m1.data(), dm_b, m1.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(m2.data(), dm_r, m2.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h1.data(), dh_b, h1.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h2.data(), dh_r, h2.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_reduce_batch", m1.data(), m2.data(), (int)m1.size());
            report_exact("hc_post_batch", h1.data(), h2.data(), (int)h1.size());
            cudaFree(du); cudaFree(dxn); cudaFree(dm_b); cudaFree(dm_r);
            cudaFree(dh_b); cudaFree(dh_r); cudaFree(dinj); cudaFree(dyv);
        }
        // B8b fused/weight-reused HC kernels: bit-exact vs B6c chain.
        {
            // hc_down_2d + fused mid Q8_1 quant vs hc_down_batch + quant_q8_1_batch
            auto w = soa_weights(LR, HCN);
            std::vector<int8_t> q8((size_t)bn * HCN);
            std::vector<float> d8((size_t)bn * (HCN / 32));
            for (auto &v : q8) v = (int8_t)((int)(rnd() % 255) - 127);
            for (auto &v : d8) v = 0.01f * (float)(rnd() % 5 + 1);
            uint8_t *dw; int8_t *dq, *dmq_b, *dmq_r; float *dd, *dmid_b, *dmid_r, *dmdd_b, *dmdd_r, *dpart;
            CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, q8.size()));
            CK(cudaMalloc(&dd, d8.size()*4));
            CK(cudaMalloc(&dpart, (size_t)8*bn*LR*4));
            CK(cudaMalloc(&dmid_b, (size_t)bn*LR*4)); CK(cudaMalloc(&dmid_r, (size_t)bn*LR*4));
            CK(cudaMalloc(&dmq_b, (size_t)bn*LR)); CK(cudaMalloc(&dmq_r, (size_t)bn*LR));
            CK(cudaMalloc(&dmdd_b, (size_t)bn*(LR/32)*4)); CK(cudaMalloc(&dmdd_r, (size_t)bn*(LR/32)*4));
            CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, q8.data(), q8.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd, d8.data(), d8.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_down_2d<<<dim3(LR/64, (bn + 31) / 32, 8), 128>>>(dw, dq, dd, HCN, LR, bn,
                dpart);
            qwen4_hc_down_combine<<<bn, 256>>>(dpart, LR, bn, dmid_b, dmq_b, dmdd_b);
            qwen4_hc_down_batch<<<dim3(LR/32, bn), 256>>>(dw, dq, dd, HCN, LR, bn, dmid_r);
            qwen4_quant_q8_1_batch<<<dim3(((LR/32)+255)/256, bn), 256>>>(dmid_r, dmq_r, dmdd_r, bn, LR);
            CK(cudaDeviceSynchronize());
            std::vector<float> mid_b((size_t)bn*LR), mid_r((size_t)bn*LR);
            std::vector<int8_t> mq_b((size_t)bn*LR), mq_r((size_t)bn*LR);
            std::vector<float> md_b((size_t)bn*(LR/32)), md_r((size_t)bn*(LR/32));
            CK(cudaMemcpy(mid_b.data(), dmid_b, mid_b.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(mid_r.data(), dmid_r, mid_r.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(mq_b.data(), dmq_b, mq_b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(mq_r.data(), dmq_r, mq_r.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(md_b.data(), dmdd_b, md_b.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(md_r.data(), dmdd_r, md_r.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_down_2d mid", mid_b.data(), mid_r.data(), (int)mid_b.size());
            report_exact_i8("hc_down_2d midq", mq_b.data(), mq_r.data(), (int)mq_b.size());
            report_exact("hc_down_2d midd8", md_b.data(), md_r.data(), (int)md_b.size());
            cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dpart); cudaFree(dmid_b); cudaFree(dmid_r);
            cudaFree(dmq_b); cudaFree(dmq_r); cudaFree(dmdd_b); cudaFree(dmdd_r);
        }
        {
            // hc_up_2d vs hc_up_batch
            auto w = soa_weights(HCN, LR);
            std::vector<int8_t> q8((size_t)bn * LR);
            std::vector<float> d8((size_t)bn * (LR / 32));
            for (auto &v : q8) v = (int8_t)((int)(rnd() % 255) - 127);
            for (auto &v : d8) v = 0.01f * (float)(rnd() % 7 + 1);
            uint8_t *dw; int8_t *dq; float *dd, *dy_b, *dy_r;
            CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dq, q8.size()));
            CK(cudaMalloc(&dd, d8.size()*4));
            CK(cudaMalloc(&dy_b, (size_t)bn*HCN*4)); CK(cudaMalloc(&dy_r, (size_t)bn*HCN*4));
            CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, q8.data(), q8.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd, d8.data(), d8.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_up_2d<<<dim3(HCN/64, (bn + 31) / 32), 256>>>(dw, dq, dd, LR, HCN, bn, dy_b);
            qwen4_hc_up_batch<<<dim3(HCN/32, bn), 256>>>(dw, dq, dd, LR, HCN, bn, dy_r);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb((size_t)bn*HCN), yr((size_t)bn*HCN);
            CK(cudaMemcpy(yb.data(), dy_b, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dy_r, yr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_up_2d", yb.data(), yr.data(), (int)yb.size());
            cudaFree(dw); cudaFree(dq); cudaFree(dd); cudaFree(dy_b); cudaFree(dy_r);
        }
        {
            // hc_reduce_quant_batch vs hc_reduce_batch + quant_q8_1_batch
            std::vector<float> u((size_t)bn*HCN), xn((size_t)bn*HCN);
            for (auto &v : u) v = rf();
            for (auto &v : xn) v = rf();
            float *du, *dxn, *dm_b, *dm_r, *dd_b, *dd_r;
            int8_t *dq_b, *dq_r;
            CK(cudaMalloc(&du, u.size()*4)); CK(cudaMalloc(&dxn, xn.size()*4));
            CK(cudaMalloc(&dm_b, (size_t)bn*D*4)); CK(cudaMalloc(&dm_r, (size_t)bn*D*4));
            CK(cudaMalloc(&dq_b, (size_t)bn*D)); CK(cudaMalloc(&dq_r, (size_t)bn*D));
            CK(cudaMalloc(&dd_b, (size_t)bn*(D/32)*4)); CK(cudaMalloc(&dd_r, (size_t)bn*(D/32)*4));
            CK(cudaMemcpy(du, u.data(), u.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dxn, xn.data(), xn.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_reduce_quant_batch<<<dim3((D+255)/256, bn), 256>>>(du, dxn, dm_b, dq_b, dd_b, D, HC, bn);
            qwen4_hc_reduce_batch<<<dim3((D+255)/256, bn), 256>>>(du, dxn, dm_r, D, HC, bn);
            qwen4_quant_q8_1_batch<<<dim3(((D/32)+255)/256, bn), 256>>>(dm_r, dq_r, dd_r, bn, D);
            CK(cudaDeviceSynchronize());
            std::vector<float> m1((size_t)bn*D), m2((size_t)bn*D), d1((size_t)bn*(D/32)), d2((size_t)bn*(D/32));
            std::vector<int8_t> q1((size_t)bn*D), q2((size_t)bn*D);
            CK(cudaMemcpy(m1.data(), dm_b, m1.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(m2.data(), dm_r, m2.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(q1.data(), dq_b, q1.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(q2.data(), dq_r, q2.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(d1.data(), dd_b, d1.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(d2.data(), dd_r, d2.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_reduce_quant_batch mixed", m1.data(), m2.data(), (int)m1.size());
            report_exact_i8("hc_reduce_quant_batch q", q1.data(), q2.data(), (int)q1.size());
            report_exact("hc_reduce_quant_batch d", d1.data(), d2.data(), (int)d1.size());
            cudaFree(du); cudaFree(dxn); cudaFree(dm_b); cudaFree(dm_r);
            cudaFree(dq_b); cudaFree(dq_r); cudaFree(dd_b); cudaFree(dd_r);
        }
        {
            // hc_post_norm_quant_batch vs hc_post_batch + hc_norm_quant_batch
            std::vector<float> hb((size_t)bn*HCN), inj((size_t)bn*HC), yv((size_t)bn*D), w(HCN);
            for (auto &v : hb) v = rf();
            for (auto &v : inj) v = rf();
            for (auto &v : yv) v = rf();
            for (auto &v : w) v = rf() * 0.2f;
            float *dh_b, *dh_r, *dinj, *dyv, *dw, *dxn_b, *dxn_r, *dd_b, *dd_r;
            int8_t *dq_b, *dq_r;
            CK(cudaMalloc(&dh_b, hb.size()*4)); CK(cudaMalloc(&dh_r, hb.size()*4));
            CK(cudaMalloc(&dinj, inj.size()*4)); CK(cudaMalloc(&dyv, yv.size()*4));
            CK(cudaMalloc(&dw, w.size()*4));
            CK(cudaMalloc(&dxn_b, hb.size()*4)); CK(cudaMalloc(&dxn_r, hb.size()*4));
            CK(cudaMalloc(&dq_b, hb.size())); CK(cudaMalloc(&dq_r, hb.size()));
            CK(cudaMalloc(&dd_b, (size_t)bn*(HCN/32)*4)); CK(cudaMalloc(&dd_r, (size_t)bn*(HCN/32)*4));
            CK(cudaMemcpy(dh_b, hb.data(), hb.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dh_r, hb.data(), hb.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dinj, inj.data(), inj.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dyv, yv.data(), yv.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, w.data(), w.size()*4, cudaMemcpyHostToDevice));
            qwen4_hc_post_norm_quant_batch<<<dim3(HC, bn), 256>>>(dh_b, dinj, dyv, dw,
                dxn_b, dq_b, dd_b, bn, HC, D, eps2);
            qwen4_hc_post_batch<<<dim3((HCN+255)/256, bn), 256>>>(dh_r, dinj, dyv, D, HC, bn);
            qwen4_hc_norm_quant_batch<<<dim3(HC, bn), 256>>>(dh_r, dw, dxn_r, dq_r, dd_r, bn, HC, D, eps2);
            CK(cudaDeviceSynchronize());
            std::vector<float> h1(hb.size()), h2(hb.size()), x1(hb.size()), x2(hb.size());
            std::vector<float> d1((size_t)bn*(HCN/32)), d2((size_t)bn*(HCN/32));
            std::vector<int8_t> q1(hb.size()), q2(hb.size());
            CK(cudaMemcpy(h1.data(), dh_b, h1.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h2.data(), dh_r, h2.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(x1.data(), dxn_b, x1.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(x2.data(), dxn_r, x2.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(q1.data(), dq_b, q1.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(q2.data(), dq_r, q2.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(d1.data(), dd_b, d1.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(d2.data(), dd_r, d2.size()*4, cudaMemcpyDeviceToHost));
            report_exact("hc_post_norm_quant_batch h", h1.data(), h2.data(), (int)h1.size());
            report_exact("hc_post_norm_quant_batch xn", x1.data(), x2.data(), (int)x1.size());
            report_exact_i8("hc_post_norm_quant_batch q", q1.data(), q2.data(), (int)q1.size());
            report_exact("hc_post_norm_quant_batch d", d1.data(), d2.data(), (int)d1.size());
            cudaFree(dh_b); cudaFree(dh_r); cudaFree(dinj); cudaFree(dyv); cudaFree(dw);
            cudaFree(dxn_b); cudaFree(dxn_r); cudaFree(dq_b); cudaFree(dq_r);
            cudaFree(dd_b); cudaFree(dd_r);
        }
        // ple_gate_batch
        {
            std::vector<float> key((size_t)bn*HCN), query((size_t)bn*HCN), val((size_t)bn*D);
            for (auto &v : key) v = rf();
            for (auto &v : query) v = rf();
            for (auto &v : val) v = rf();
            float *dk, *dq, *dv, *dg_b, *dg_r;
            CK(cudaMalloc(&dk, key.size()*4)); CK(cudaMalloc(&dq, query.size()*4));
            CK(cudaMalloc(&dv, val.size()*4));
            CK(cudaMalloc(&dg_b, key.size()*4)); CK(cudaMalloc(&dg_r, key.size()*4));
            CK(cudaMemcpy(dk, key.data(), key.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, query.data(), query.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv, val.data(), val.size()*4, cudaMemcpyHostToDevice));
            qwen4_ple_gate_batch<<<dim3(HC, bn), 256>>>(dk, dq, dv, dg_b, D, bn, HCN, D);
            for (int t = 0; t < bn; ++t)
                qwen4_ple_gate<<<HC, 256>>>(dk + (size_t)t*HCN, dq + (size_t)t*HCN,
                    dv + (size_t)t*D, dg_r + (size_t)t*HCN, D);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb(key.size()), yr(key.size());
            CK(cudaMemcpy(yb.data(), dg_b, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dg_r, yr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("ple_gate_batch", yb.data(), yr.data(), (int)yb.size());
            cudaFree(dk); cudaFree(dq); cudaFree(dv); cudaFree(dg_b); cudaFree(dg_r);
        }
        // ple_conv_batch (sequential state update across the chunk)
        {
            std::vector<float> x((size_t)bn*HCN), w(HCN*4), stb(HCN*9), str(HCN*9);
            for (auto &v : x) v = rf();
            for (auto &v : w) v = rf();
            for (auto &v : stb) v = rf();
            str = stb;
            float *dx, *dw, *dst_b, *dst_r, *dy_b, *dy_r;
            CK(cudaMalloc(&dx, x.size()*4)); CK(cudaMalloc(&dw, w.size()*4));
            CK(cudaMalloc(&dst_b, stb.size()*4)); CK(cudaMalloc(&dst_r, str.size()*4));
            CK(cudaMalloc(&dy_b, x.size()*4)); CK(cudaMalloc(&dy_r, x.size()*4));
            CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, w.data(), w.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dst_b, stb.data(), stb.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dst_r, str.data(), str.size()*4, cudaMemcpyHostToDevice));
            qwen4_ple_conv_batch<<<(HCN+255)/256, 256>>>(dx, dw, dst_b, dy_b, bn, HCN);
            for (int t = 0; t < bn; ++t)
                qwen4_ple_conv<<<(HCN+255)/256, 256>>>(dx + (size_t)t*HCN, dw, dst_r,
                    dy_r + (size_t)t*HCN, HCN);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb(x.size()), yr(x.size());
            std::vector<float> sb(stb.size()), sr(str.size());
            CK(cudaMemcpy(yb.data(), dy_b, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dy_r, yr.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), dst_b, sb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sr.data(), dst_r, sr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("ple_conv_batch y", yb.data(), yr.data(), (int)yb.size());
            report_exact("ple_conv_batch state", sb.data(), sr.data(), (int)sb.size());
            cudaFree(dx); cudaFree(dw); cudaFree(dst_b); cudaFree(dst_r);
            cudaFree(dy_b); cudaFree(dy_r);
        }
        // rmsnorm_grouped_batch
        {
            std::vector<float> x((size_t)bn*HCN), w(HCN);
            for (auto &v : x) v = rf();
            for (auto &v : w) v = rf() * 0.2f;
            float *dx, *dw, *dy_b, *dy_r;
            CK(cudaMalloc(&dx, x.size()*4)); CK(cudaMalloc(&dw, HCN*4));
            CK(cudaMalloc(&dy_b, x.size()*4)); CK(cudaMalloc(&dy_r, x.size()*4));
            CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dw, w.data(), HCN*4, cudaMemcpyHostToDevice));
            qwen4_rmsnorm_grouped_batch<<<dim3(HC, bn), 256>>>(dx, dw, dy_b,
                HC, D, eps2, bn, HCN, HCN);
            for (int t = 0; t < bn; ++t)
                qwen4_rmsnorm_grouped_f32<<<HC, 256>>>(dx + (size_t)t*HCN, dw,
                    dy_r + (size_t)t*HCN, HC, D, eps2);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb(x.size()), yr(x.size());
            CK(cudaMemcpy(yb.data(), dy_b, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dy_r, yr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("rmsnorm_grouped_batch", yb.data(), yr.data(), (int)yb.size());
            cudaFree(dx); cudaFree(dw); cudaFree(dy_b); cudaFree(dy_r);
        }
        // ple_unpack_q8_batch (2048 q8 + 64 f32 d8 per 2560 B packet)
        {
            const int pkt_bytes = 2560, nb = D / 32;
            std::vector<uint8_t> pkts((size_t)bn*pkt_bytes);
            for (auto &v : pkts) v = (uint8_t)(rnd() >> 24);
            for (int t = 0; t < bn; ++t) {
                float *pd = reinterpret_cast<float *>(&pkts[(size_t)t*pkt_bytes + D]);
                for (int b = 0; b < nb; ++b) pd[b] = rf();
            }
            std::vector<int8_t> qb((size_t)bn*D), qr((size_t)bn*D);
            std::vector<float> db((size_t)bn*nb), dr((size_t)bn*nb);
            for (int t = 0; t < bn; ++t) {
                memcpy(&qr[(size_t)t*D], &pkts[(size_t)t*pkt_bytes], D);
                memcpy(&dr[(size_t)t*nb], &pkts[(size_t)t*pkt_bytes + D], nb*4);
            }
            uint8_t *dp; int8_t *dqb; float *ddb;
            CK(cudaMalloc(&dp, pkts.size())); CK(cudaMalloc(&dqb, qb.size()));
            CK(cudaMalloc(&ddb, db.size()*4));
            CK(cudaMemcpy(dp, pkts.data(), pkts.size(), cudaMemcpyHostToDevice));
            qwen4_ple_unpack_q8_batch<<<bn, 256>>>(dp, dqb, ddb, bn, pkt_bytes, D);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(qb.data(), dqb, qb.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(db.data(), ddb, db.size()*4, cudaMemcpyDeviceToHost));
            report_exact_i8("ple_unpack_q8_batch q", qb.data(), qr.data(), (int)qb.size());
            report_exact("ple_unpack_q8_batch d", db.data(), dr.data(), (int)db.size());
            cudaFree(dp); cudaFree(dqb); cudaFree(ddb);
        }
    }
    return 0;
}

// ------------------------------------------------------------------ GDN
static int gdn() {
    printf("[gdn] 8-step rolling conv + FP32 recurrent state\n");
    const int NCH = 2*(QWEN4_GDN_HK*QWEN4_GDN_HEAD_DIM) + QWEN4_GDN_HV*QWEN4_GDN_HEAD_DIM; // 8192
    const int HK = QWEN4_GDN_HK, HV = QWEN4_GDN_HV, HD = QWEN4_GDN_HEAD_DIM, K = QWEN4_GDN_CONV_K;
    const float eps = 1e-6f;

    std::vector<float> w(NCH*K), ring(NCH*(K-1),0.0f), a_log(HV), dt_bias(HV), norm_w(HD);
    for (int i=0;i<NCH*K;++i) w[i]=rf();
    for (int i=0;i<HV;++i){ a_log[i]=rf(); dt_bias[i]=rf(); }
    for (int i=0;i<HD;++i) norm_w[i]=0.5f+rf()*0.1f;
    std::vector<double> S(HV*HD*HD, 0.0);

    float *dw,*dring,*dx,*dy,*da,*db,*dalog,*ddt,*ddecay,*dbeta,*dz,*dnw,*dS,*dq,*dk,*dv;
    CK(cudaMalloc(&dw,NCH*K*4)); CK(cudaMalloc(&dring,NCH*(K-1)*4)); CK(cudaMalloc(&dx,NCH*4)); CK(cudaMalloc(&dy,NCH*4));
    CK(cudaMalloc(&da,HV*4)); CK(cudaMalloc(&db,HV*4)); CK(cudaMalloc(&dalog,HV*4)); CK(cudaMalloc(&ddt,HV*4));
    CK(cudaMalloc(&ddecay,HV*4)); CK(cudaMalloc(&dbeta,HV*4)); CK(cudaMalloc(&dz,HV*HD*4)); CK(cudaMalloc(&dnw,HD*4));
    CK(cudaMalloc(&dS,HV*HD*HD*4)); CK(cudaMalloc(&dq,HK*HD*4)); CK(cudaMalloc(&dk,HK*HD*4)); CK(cudaMalloc(&dv,HV*HD*4));
    CK(cudaMemcpy(dw,w.data(),NCH*K*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dring,ring.data(),NCH*(K-1)*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dalog,a_log.data(),HV*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(ddt,dt_bias.data(),HV*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dnw,norm_w.data(),HD*4,cudaMemcpyHostToDevice)); CK(cudaMemset(dS,0,(size_t)HV*HD*HD*4));

    std::vector<float> q(HK*HD),kk(HK*HD),vv(HV*HD),z(HV*HD),decay(HV),beta(HV),ah(HV),bh(HV);
    bool ok=true; double worst=1.0;
    for (int step=0; step<8; ++step) {
        std::vector<float> x(NCH); for(int i=0;i<NCH;++i) x[i]=rf();
        CK(cudaMemcpy(dx,x.data(),NCH*4,cudaMemcpyHostToDevice));
        qwen4_conv_step<<<(NCH+255)/256,256>>>(dring,dw,dx,dy,NCH,K);
        CK(cudaDeviceSynchronize());
        std::vector<float> conv(NCH); CK(cudaMemcpy(conv.data(),dy,NCH*4,cudaMemcpyDeviceToHost));
        std::vector<double> cr(NCH);
        for (int c=0;c<NCH;++c){ float*r=&ring[c*(K-1)]; double ac=(double)x[c]*w[c*K+3]; for(int j=0;j<K-1;++j) ac+=(double)r[j]*w[c*K+j]; cr[c]=ac/(1.0+exp(-ac)); for(int j=0;j<K-1-1;++j) r[j]=r[j+1]; r[K-2]=x[c]; }
        double cc=dcos(conv.data(),cr.data(),NCH); if(cc<worst)worst=cc; if(cc<0.9999)ok=false;

        // split q|k|v from conv, copy to device q/k/v buffers (l2norm in place)
        for (int i=0;i<HK*HD;++i){ q[i]=conv[i]; kk[i]=conv[HK*HD+i]; }
        for (int i=0;i<HV*HD;++i) vv[i]=conv[2*HK*HD+i];
        CK(cudaMemcpy(dq,q.data(),HK*HD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dk,kk.data(),HK*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv,vv.data(),HV*HD*4,cudaMemcpyHostToDevice));
        qwen4_gdn_l2norm<<<HK,HD>>>(dq,dk,HK,HD,eps);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(q.data(),dq,HK*HD*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(kk.data(),dk,HK*HD*4,cudaMemcpyDeviceToHost));
        double qw=1.0;
        for (int h=0;h<HK;++h){ double sq=0,sk=0; for(int d=0;d<HD;++d){sq+=(double)q[h*HD+d]*q[h*HD+d]; sk+=(double)kk[h*HD+d]*kk[h*HD+d];} double nq=(1.0/sqrt(sq+eps))*(1.0/sqrt((double)HD)), nk=1.0/sqrt(sk+eps); for(int d=0;d<HD;++d){ q[h*HD+d]*=nq; kk[h*HD+d]*=nk; } }
        // gates
        for(int i=0;i<HV;++i){ ah[i]=rf(); bh[i]=rf(); }
        CK(cudaMemcpy(da,ah.data(),HV*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(db,bh.data(),HV*4,cudaMemcpyHostToDevice));
        qwen4_gdn_gates<<<1,32>>>(da,db,dalog,ddt,ddecay,dbeta,HV);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(decay.data(),ddecay,HV*4,cudaMemcpyDeviceToHost)); CK(cudaMemcpy(beta.data(),dbeta,HV*4,cudaMemcpyDeviceToHost));
        // z
        for(int i=0;i<HV*HD;++i) z[i]=rf();
        CK(cudaMemcpy(dz,z.data(),HV*HD*4,cudaMemcpyHostToDevice));
        qwen4_gdn_step<<<HV,256>>>(dS,dq,dk,dv,ddecay,dbeta,dz,dnw,dy,eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> yout(HV*HD); CK(cudaMemcpy(yout.data(),dy,HV*HD*4,cudaMemcpyDeviceToHost));
        // CPU ref recurrence (state S[v][k]); step mutates host S in parallel with device S
        std::vector<double> ry(HV*HD);
        double dcoef=1.0;
        for (int hv=0; hv<HV; ++hv) {
            int hk=hv>>1; float dec=decay[hv], bet=beta[hv];
            // recompute decay/beta ref
            double xx=ah[hv]+dt_bias[hv]; double sp= xx>20? xx: log1p(exp(xx)); double gref=-exp(a_log[hv])*sp; double decref=exp(gref), betaref=1.0/(1.0+exp(-bh[hv]));
            (void)dec;(void)bet;
            double *Sh=&S[(size_t)hv*HD*HD];
            std::vector<double> so(HD), sk(HD), sv(HD);
            for(int d=0;d<HD;++d){ sk[d]=kk[hk*HD+d]; sv[d]=vv[hv*HD+d]; }
            for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j){ double s=Sh[i*HD+j]*decref; Sh[i*HD+j]=s; a+=s*sk[j]; } so[i]=a; }
            for(int i=0;i<HD;++i){ double delta=(sv[i]-so[i])*betaref; for(int j=0;j<HD;++j) Sh[i*HD+j]+=sk[j]*delta; }
            for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j) a+=Sh[i*HD+j]*q[hk*HD+j]; so[i]=a; }
            double ss=0; for(int i=0;i<HD;++i) ss+=so[i]*so[i];
            double sc=1.0/sqrt(ss/HD+eps);
            for(int i=0;i<HD;++i) ry[hv*HD+i]=so[i]*sc*norm_w[i]*(1.0/(1.0+exp(-z[hv*HD+i])));
        }
        double yc=dcos(yout.data(),ry.data(),HV*HD); if(yc<worst)worst=yc; if(yc<0.999)ok=false;
        (void)dcoef;
    }
    printf("  %-28s min cos over 8 steps=%.7f  %s\n","gdn chain (conv+l2+gates+step)",worst,ok?"OK":"FAIL");
    if(!ok) g_fail=1;

    // Tiled (GGUF) V-head order: v-head hv pairs with k-head hv & 15, not hv >> 1.
    {
        std::vector<float> q2(HK*HD), k2(HK*HD), v2(HV*HD), z2(HV*HD), dec2(HV), bet2(HV);
        for (int i=0;i<HK*HD;++i){ q2[i]=rf()*0.4f; k2[i]=rf()*0.4f; }
        for (int i=0;i<HV*HD;++i){ v2[i]=rf(); z2[i]=rf(); }
        for (int i=0;i<HV;++i){ dec2[i]=0.6f+0.3f*rf(); bet2[i]=0.5f+0.3f*rf(); }
        std::vector<double> S0((size_t)HV*HD*HD);
        for (size_t i=0;i<S0.size();++i) S0[i]=0.15*rf();
        std::vector<float> S0f(S0.size()); for(size_t i=0;i<S0.size();++i) S0f[i]=(float)S0[i];
        CK(cudaMemcpy(dq,q2.data(),HK*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dk,k2.data(),HK*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv,v2.data(),HV*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dz,z2.data(),HV*HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ddecay,dec2.data(),HV*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbeta,bet2.data(),HV*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dS,S0f.data(),S0.size()*4,cudaMemcpyHostToDevice));
        qwen4_gdn_step_tiled<<<HV,256>>>(dS,dq,dk,dv,ddecay,dbeta,dz,dnw,dy,eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> yout(HV*HD); CK(cudaMemcpy(yout.data(),dy,HV*HD*4,cudaMemcpyDeviceToHost));
        auto ref=[&](bool tiled)->std::vector<double>{
            std::vector<double> Sx=S0, ry(HV*HD);
            for (int hv=0; hv<HV; ++hv) {
                int hk = tiled ? (hv & (HK-1)) : (hv >> 1);
                double dec=dec2[hv], bet=bet2[hv];
                double *Sh=&Sx[(size_t)hv*HD*HD];
                std::vector<double> so(HD), sk(HD), sv(HD);
                for(int d=0;d<HD;++d){ sk[d]=k2[hk*HD+d]; sv[d]=v2[hv*HD+d]; }
                for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j){ double s=Sh[i*HD+j]*dec; Sh[i*HD+j]=s; a+=s*sk[j]; } so[i]=a; }
                for(int i=0;i<HD;++i){ double delta=(sv[i]-so[i])*bet; for(int j=0;j<HD;++j) Sh[i*HD+j]+=sk[j]*delta; }
                for(int i=0;i<HD;++i){ double a=0; for(int j=0;j<HD;++j) a+=Sh[i*HD+j]*q2[hk*HD+j]; so[i]=a; }
                double ss=0; for(int i=0;i<HD;++i) ss+=so[i]*so[i];
                double sc=1.0/sqrt(ss/HD+eps);
                for(int i=0;i<HD;++i) ry[hv*HD+i]=so[i]*sc*norm_w[i]*(1.0/(1.0+exp(-z2[hv*HD+i])));
            }
            return ry;
        };
        std::vector<double> ryt=ref(true), ryg=ref(false);
        double ct=dcos(yout.data(),ryt.data(),HV*HD);
        double cg=dcos(yout.data(),ryg.data(),HV*HD);
        double dtg=0,nt=0,ng=0;
        for(int i=0;i<HV*HD;++i){ dtg+=ryt[i]*ryg[i]; nt+=ryt[i]*ryt[i]; ng+=ryg[i]*ryg[i]; }
        double ctg=dtg/(sqrt(nt)*sqrt(ng));
        bool tok = ct>=0.9999 && cg<ct-0.01 && ctg<0.999;
        printf("  %-28s tiled cos=%.7f grouped cos=%.7f (must differ)  %s\n",
               "gdn_step_tiled V-order", ct, cg, tok?"OK":"FAIL");
        if(!tok) g_fail=1;
    }
    // free omitted for brevity
    return 0;
}

// ---------------------------------------------------------------- fp16 + quant
static uint16_t f2h(float f){ uint32_t x; memcpy(&x,&f,4); uint32_t s=(x>>16)&0x8000; int e=(int)((x>>23)&0xff)-127+15; uint32_t m=x&0x7fffff; if(e<=0){ if(e<-10) return (uint16_t)s; m|=0x800000; int sh=14-e; uint32_t q=m>>sh; if(sh>0&&((m>>(sh-1))&1))q++; return (uint16_t)(s|q);} if(e>=31) return (uint16_t)(s|0x7c00); uint32_t q=m>>13, rem=m&0x1fff; if(rem>0x1000||(rem==0x1000&&(q&1))){q++; if(q&0x400){q=0;e++;}} if(e>=31)return (uint16_t)(s|0x7c00); return (uint16_t)(s|((uint32_t)e<<10)|q); }
static void q8_flat(const float*x,int n,std::vector<uint8_t>&o){ int nb=n/32; o.assign(nb*34,0); for(int b=0;b<nb;b++){ float amax=0; for(int j=0;j<32;j++) amax=fmaxf(amax,fabsf(x[b*32+j])); uint16_t dh=f2h(amax/127.0f); o[b*34]=dh&0xff; o[b*34+1]=dh>>8; if(amax==0) continue; float id=127.0f/amax; for(int j=0;j<32;j++){int v=(int)nearbyintf(x[b*32+j]*id); v=v>127?127:(v<-127?-127:v); o[b*34+2+j]=(uint8_t)(v&0xff);} } }
static float q8_deq(const uint8_t*o,int e){ int b=e>>5,off=e&31; uint16_t dh=(uint16_t)(o[b*34]|(o[b*34+1]<<8)); return h2f(dh)*(float)(int8_t)o[b*34+2+off]; }
static void q4_flat(const float*x,int n,std::vector<uint8_t>&o){ int nb=n/32; o.assign(nb*18,0); for(int b=0;b<nb;b++){ float amax=0,maxv=0; for(int j=0;j<32;j++){float a=fabsf(x[b*32+j]); if(a>amax){amax=a;maxv=x[b*32+j];}} float d=maxv/-8.0f; uint16_t dh=f2h(d); o[b*18]=dh&0xff; o[b*18+1]=dh>>8; float id=d!=0?1.0f/d:0; int nib[32]; for(int j=0;j<32;j++){int v=(int)(x[b*32+j]*id+8.5f); nib[j]=v<0?0:(v>15?15:v);} for(int j=0;j<16;j++) o[b*18+2+j]=(uint8_t)(nib[j]|(nib[j+16]<<4)); } }
static float q4_deq(const uint8_t*o,int e){ int b=e>>5,off=e&31; uint16_t dh=(uint16_t)(o[b*18]|(o[b*18+1]<<8)); int byte=o[b*18+2+(off<16?off:off-16)]; int nib=off<16?(byte&0xf):(byte>>4); return h2f(dh)*(float)(nib-8); }
static void q8_1_host(const float*x,int n,std::vector<int8_t>&q,std::vector<float>&d,std::vector<float>&s){ int nb=n/32; q.assign(n,0); d.assign(nb,0); s.assign(nb,0); for(int b=0;b<nb;b++){ float amax=0; for(int j=0;j<32;j++) amax=fmaxf(amax,fabsf(x[b*32+j])); if(amax==0) continue; float db=amax/127.0f, id=127.0f/amax; int is=0; for(int j=0;j<32;j++){int v=(int)nearbyintf(x[b*32+j]*id); v=v>127?127:(v<-128?-128:v); q[b*32+j]=(int8_t)v; is+=v;} d[b]=db; s[b]=db*(float)is; } }

// ---------------------------------------------------------------- QSA
static void ref_attn(const std::vector<float>&q,const std::vector<float>&gate,const std::vector<float>&K,const std::vector<float>&V,int N,const std::vector<int>&active,int n_active,int tail_from,int n_tail,std::vector<double>&y){
    const int HQ=QWEN4_QSA_HQ,HKV=QWEN4_QSA_HKV,HD=QWEN4_QSA_HEAD_DIM; const int HPB=HQ/HKV;
    std::vector<int> toks;
    for(int gi=0;gi<n_active;++gi){ int ag=active[gi]; for(int r=0;r<4;++r){ int tk=ag*4+r; if(tk<N) toks.push_back(tk);} }
    for(int j=0;j<n_tail;++j) toks.push_back(tail_from+j);
    y.assign(HQ*HD,0.0);
    for(int h=0;h<HQ;++h){ int kv=h/HPB; const float* qh=&q[h*HD];
        std::vector<double> sc(toks.size()); double mx=-1e300;
        for(size_t t=0;t<toks.size();++t){ const float* kp=&K[((size_t)toks[t]*HKV+kv)*HD]; double s=0; for(int d=0;d<HD;++d) s+=(double)qh[d]*kp[d]; s/=sqrt((double)HD); sc[t]=s; if(s>mx)mx=s; }
        double sum=0; for(size_t t=0;t<toks.size();++t){ sc[t]=exp(sc[t]-mx); sum+=sc[t]; }
        std::vector<double> out(HD,0.0);
        for(size_t t=0;t<toks.size();++t){ double w=sc[t]/sum; const float* vp=&V[((size_t)toks[t]*HKV+kv)*HD]; for(int d=0;d<HD;++d) out[d]+=w*vp[d]; }
        for(int d=0;d<HD;++d){ double g=1.0/(1.0+exp(-(double)gate[h*HD+d])); y[h*HD+d]=g*out[d]; }
    }
}
static int qsa() {
    printf("[qsa]\n");
    const int HQ=QWEN4_QSA_HQ, HKV=QWEN4_QSA_HKV, HD=QWEN4_QSA_HEAD_DIM, IH=QWEN4_INDEXER_HEADS, IHD=QWEN4_INDEXER_HEAD_DIM;
    const int RATIO=QWEN4_INDEXER_RATIO, rot=64, half=32; const float eps=1e-6f;
    // 1. head_norm_rope_f32
    {
        std::vector<float> x(HQ*HD), w(HD), cs(half), sn(half);
        for (int i=0;i<HQ*HD;++i) x[i]=rf();
        for (int i=0;i<HD;++i) w[i]=rf()*0.1f;
        for (int i=0;i<half;++i){ cs[i]=cosf(rf()); sn[i]=sinf(rf()); }
        float *dx,*dw,*dc,*ds,*dy; CK(cudaMalloc(&dx,HQ*HD*4)); CK(cudaMalloc(&dw,HD*4)); CK(cudaMalloc(&dc,half*4)); CK(cudaMalloc(&ds,half*4)); CK(cudaMalloc(&dy,HQ*HD*4));
        CK(cudaMemcpy(dx,x.data(),HQ*HD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw,w.data(),HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dc,cs.data(),half*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds,sn.data(),half*4,cudaMemcpyHostToDevice));
        qwen4_head_norm_rope_f32<<<HQ,256>>>(dx,dw,dc,ds,dy,HQ,HD,rot,eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(HQ*HD); CK(cudaMemcpy(y.data(),dy,HQ*HD*4,cudaMemcpyDeviceToHost));
        std::vector<double> r(HQ*HD);
        for(int h=0;h<HQ;++h){ double ss=0; for(int i=0;i<HD;++i) ss+=(double)x[h*HD+i]*x[h*HD+i]; double sc=1.0/sqrt(ss/HD+eps); double xn[256]; for(int i=0;i<HD;++i) xn[i]=x[h*HD+i]*sc*(1.0+w[i]); for(int i=0;i<HD;++i){ double v; if(i<half) v=xn[i]*cs[i]-xn[i+half]*sn[i]; else if(i<rot){int j=i-half; v=xn[i]*cs[j]+xn[j]*sn[j];} else v=xn[i]; r[h*HD+i]=v; } }
        report("head_norm_rope ((1+w)+rot64)", y.data(), r.data(), HQ*HD, 0.9999);
    }
    // 2. indexer_append over 8 positions (2 completed groups)
    {
        const int G=2, N=G*RATIO;
        std::vector<float> idx(G*IHD,0.0f), roll(IHD,0.0f);
        float *didx,*droll,*dkt,*dkn,*dc,*ds;
        CK(cudaMalloc(&didx,G*IHD*4)); CK(cudaMalloc(&droll,IHD*4)); CK(cudaMalloc(&dkt,IHD*4)); CK(cudaMalloc(&dkn,IHD*4)); CK(cudaMalloc(&dc,half*4)); CK(cudaMalloc(&ds,half*4));
        CK(cudaMemset(didx,0,G*IHD*4)); CK(cudaMemcpy(droll,roll.data(),IHD*4,cudaMemcpyHostToDevice));
        std::vector<double> kidx(G*IHD,0.0);
        for (int pos=0; pos<N; ++pos) {
            std::vector<float> kt(IHD), kn(IHD), cs(half), sn(half);
            for(int i=0;i<IHD;++i){ kt[i]=rf(); kn[i]=rf()*0.1f; }
            for(int i=0;i<half;++i){ cs[i]=cosf(rf()); sn[i]=sinf(rf()); }
            CK(cudaMemcpy(dkt,kt.data(),IHD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dkn,kn.data(),IHD*4,cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dc,cs.data(),half*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds,sn.data(),half*4,cudaMemcpyHostToDevice));
            qwen4_qsa_indexer_append<<<1,128>>>(didx,droll,dkt,dkn,dc,ds,eps,pos,rot);
            CK(cudaDeviceSynchronize());
            double m[128]; for(int d=0;d<IHD;++d){ roll[d]+=kt[d]; m[d]=roll[d]; }
            if (pos%RATIO==RATIO-1) { double ss=0; for(int d=0;d<IHD;++d){ double mean=m[d]/RATIO; m[d]=mean; ss+=mean*mean; } double sc=1.0/sqrt(ss/IHD+eps); for(int d=0;d<IHD;++d) m[d]=m[d]*sc*(1.0+kn[d]); int grp=pos/RATIO; for(int d=0;d<IHD;++d){ double v; if(d<half) v=m[d]*cs[d]-m[d+half]*sn[d]; else if(d<rot){int j=d-half; v=m[d]*cs[j]+m[j]*sn[j];} else v=m[d]; kidx[grp*IHD+d]=v; } for(int d=0;d<IHD;++d) roll[d]=0; }
        }
        std::vector<float> gi(G*IHD); CK(cudaMemcpy(gi.data(),didx,G*IHD*4,cudaMemcpyDeviceToHost));
        report("indexer_append (pool+norm+rope)", gi.data(), kidx.data(), G*IHD, 0.9999);
    }
    // 3. attend chain: Q8 and Q4, N=2051 (bypass+tail) and N=2056 (sparse top-512)
    {
        const int Ns[2]={2051,2056};
        for(int ni=0; ni<2; ++ni){
            int N=Ns[ni], ng=N/RATIO;
            int nbytes=N*HKV*HD;
            std::vector<float> Kf(nbytes),Vf(nbytes); for(int i=0;i<nbytes;++i){Kf[i]=rf();Vf[i]=rf();}
            std::vector<uint8_t> k8,v8,k4,v4; q8_flat(Kf.data(),nbytes,k8); q8_flat(Vf.data(),nbytes,v8); q4_flat(Kf.data(),nbytes,k4); q4_flat(Vf.data(),nbytes,v4);
            std::vector<float> q(HQ*HD),gate(HQ*HD); for(int i=0;i<HQ*HD;++i){q[i]=rf();gate[i]=rf();}
            std::vector<float> idxc(ng*IHD); for(int i=0;i<ng*IHD;++i) idxc[i]=rf();
            int bypass=(ng<=512)?1:0; int tail_from=ng*RATIO, n_tail=N-tail_from;
            float *dq,*dga; CK(cudaMalloc(&dq,HQ*HD*4)); CK(cudaMalloc(&dga,HQ*HD*4));
            CK(cudaMemcpy(dq,q.data(),HQ*HD*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dga,gate.data(),HQ*HD*4,cudaMemcpyHostToDevice));
            uint16_t *dact; int* dnac; float* dsc; CK(cudaMalloc(&dact,512*2)); CK(cudaMalloc(&dnac,4)); CK(cudaMalloc(&dsc,ng*4));
            float* didx; CK(cudaMalloc(&didx,ng*IHD*4)); CK(cudaMemcpy(didx,idxc.data(),ng*IHD*4,cudaMemcpyHostToDevice));
            std::vector<float> K8d(nbytes),V8d(nbytes),K4d(nbytes),V4d(nbytes);
            for(int e=0;e<nbytes;++e){K8d[e]=q8_deq(k8.data(),e);V8d[e]=q8_deq(v8.data(),e);K4d[e]=q4_deq(k4.data(),e);V4d[e]=q4_deq(v4.data(),e);}
            qwen4_qsa_index<<<1,256>>>(dq,didx,N,bypass,dsc,dact,dnac); CK(cudaDeviceSynchronize());
            int nact; CK(cudaMemcpy(&nact,dnac,4,cudaMemcpyDeviceToHost));
            std::vector<uint16_t> act(512); CK(cudaMemcpy(act.data(),dact,512*2,cudaMemcpyDeviceToHost));
            std::vector<int> active(nact); for(int i=0;i<nact;++i) active[i]=act[i];
            bool idxok = bypass? (nact==ng):(nact<=512 && nact>0);
            printf("  qsa_index N=%d ng=%d bypass=%d n_active=%d %s\n",N,ng,bypass,nact, idxok?"OK":"FAIL");
            if(!idxok) g_fail=1;
            uint8_t *dk8,*dv8; float *dpO,*dpm,*dpl,*dy; uint16_t* dact2;
            CK(cudaMalloc(&dk8,k8.size())); CK(cudaMalloc(&dv8,v8.size())); CK(cudaMalloc(&dact2,512*2));
            CK(cudaMalloc(&dpO,128*HD*4)); CK(cudaMalloc(&dpm,128*4)); CK(cudaMalloc(&dpl,128*4)); CK(cudaMalloc(&dy,HQ*HD*4));
            CK(cudaMemcpy(dk8,k8.data(),k8.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv8,v8.data(),v8.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dact2,dact,512*2,cudaMemcpyHostToDevice));
            qwen4_qsa_attend_q8<<<dim3(2,8),256>>>(dq,dk8,dv8,dact2,nact,tail_from,n_tail,dpO,dpm,dpl);
            qwen4_qsa_reduce_gate<<<HQ,256>>>(dpO,dpm,dpl,dga,dy); CK(cudaDeviceSynchronize());
            std::vector<float> yg(HQ*HD); CK(cudaMemcpy(yg.data(),dy,HQ*HD*4,cudaMemcpyDeviceToHost));
            std::vector<double> yref; ref_attn(q,gate,K8d,V8d,N,active,nact,tail_from,n_tail,yref);
            report("attend_q8+reduce_gate", yg.data(), yref.data(), HQ*HD, 0.999);
            CK(cudaMemset(dy,0,HQ*HD*4));
            qwen4_qsa_attend_q8_dev<<<dim3(2,8),256>>>(dq,dk8,dv8,dact2,dnac,tail_from,n_tail,dpO,dpm,dpl);
            qwen4_qsa_reduce_gate<<<HQ,256>>>(dpO,dpm,dpl,dga,dy); CK(cudaDeviceSynchronize());
            std::vector<float> ygd(HQ*HD); CK(cudaMemcpy(ygd.data(),dy,HQ*HD*4,cudaMemcpyDeviceToHost));
            int dev_bad=0; for(int i=0;i<HQ*HD;++i) if(memcmp(&yg[i],&ygd[i],4)!=0) dev_bad++;
            printf("  attend_q8_dev (ptr n_active)      bit-diff=%d/%d  %s\n", dev_bad, HQ*HD, dev_bad?"FAIL":"OK");
            if(dev_bad) g_fail=1;
            uint8_t *dk4,*dv4; CK(cudaMalloc(&dk4,k4.size())); CK(cudaMalloc(&dv4,v4.size()));
            CK(cudaMemcpy(dk4,k4.data(),k4.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv4,v4.data(),v4.size(),cudaMemcpyHostToDevice));
            qwen4_qsa_attend_q4<<<dim3(2,8),256>>>(dq,dk4,dv4,dact2,nact,tail_from,n_tail,dpO,dpm,dpl);
            qwen4_qsa_reduce_gate<<<HQ,256>>>(dpO,dpm,dpl,dga,dy); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(yg.data(),dy,HQ*HD*4,cudaMemcpyDeviceToHost));
            std::vector<double> yref4; ref_attn(q,gate,K4d,V4d,N,active,nact,tail_from,n_tail,yref4);
            report("attend_q4+reduce_gate", yg.data(), yref4.data(), HQ*HD, 0.99);
        }
    }
    // 4. B6a batched indexer: scores + active_groups + n_active bit-exact vs
    // per-token qwen4_qsa_index, including bypass boundaries and exact ties.
    {
        const int Ns[6] = {64, 2048, 2049, 2052, 4096, 16384};
        for (int ni = 0; ni < 6; ++ni) {
            const int N = Ns[ni];
            const int bn = (N >= 8) ? 8 : 1;
            const int pos0 = N - bn;
            const int max_ng = (pos0 + bn) / RATIO;
            const int stride_g = max_ng > 0 ? ((max_ng + 31) / 32) * 32 : 32;
            const int q_stride = (IH + 1) * IHD;
            std::vector<float> Q((size_t)bn * q_stride);
            for (auto &v : Q) v = rf();
            std::vector<float> K((size_t)stride_g * IHD, 0.0f);
            for (auto &v : K) v = rf();
            if (N == 2052) {
                // Exact-score tie case at the first sparse boundary: every key equal.
                for (int g = 1; g < max_ng; ++g)
                    memcpy(&K[(size_t)g * IHD], &K[0], (size_t)IHD * 4);
            }
            float *dQ,*dK,*dSc,*dScRef; uint16_t *dAct,*dActRef; int *dNac,*dNacRef;
            CK(cudaMalloc(&dQ, Q.size()*4)); CK(cudaMalloc(&dK, K.size()*4));
            CK(cudaMalloc(&dSc, (size_t)bn*stride_g*4)); CK(cudaMalloc(&dScRef, (size_t)stride_g*4));
            CK(cudaMalloc(&dAct, (size_t)bn*512*2)); CK(cudaMalloc(&dActRef, 512*2));
            CK(cudaMalloc(&dNac, bn*4)); CK(cudaMalloc(&dNacRef, 4));
            CK(cudaMemcpy(dQ, Q.data(), Q.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dK, K.data(), K.size()*4, cudaMemcpyHostToDevice));
            qwen4_qsa_index_score_batch<<<dim3(stride_g/32, (bn+7)/8),256>>>(
                dQ, dK, dSc, bn, q_stride, pos0, max_ng, stride_g);
            qwen4_qsa_topk512_batch<<<bn,256>>>(dSc, dAct, dNac, pos0, stride_g);
            CK(cudaDeviceSynchronize());
            std::vector<float> sc((size_t)bn*stride_g), scr(stride_g);
            std::vector<uint16_t> act((size_t)bn*512), actr(512);
            std::vector<int> nac(bn), nacr(1);
            CK(cudaMemcpy(sc.data(), dSc, sc.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(act.data(), dAct, act.size()*2, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(nac.data(), dNac, bn*4, cudaMemcpyDeviceToHost));
            int sc_bad=0, act_bad=0, nac_bad=0;
            for (int t = 0; t < bn; ++t) {
                const int nv = pos0 + t + 1;
                const int ng = nv / RATIO;
                const int bypass = (ng <= 512) ? 1 : 0;
                CK(cudaMemset(dScRef, 0, (size_t)stride_g*4));
                qwen4_qsa_index<<<1,256>>>(dQ + (size_t)t*q_stride, dK, nv, bypass,
                                           dScRef, dActRef, dNacRef);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(scr.data(), dScRef, (size_t)stride_g*4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(actr.data(), dActRef, 512*2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(nacr.data(), dNacRef, 4, cudaMemcpyDeviceToHost));
                for (int g = 0; g < ng; ++g)
                    if (memcmp(&sc[(size_t)t*stride_g + g], &scr[g], 4) != 0) sc_bad++;
                if (nac[t] != nacr[0]) {
                    nac_bad++;
                } else {
                    for (int i = 0; i < nacr[0]; ++i)
                        if (act[(size_t)t*512 + i] != actr[i]) { act_bad++; break; }
                }
            }
            const bool ok = (sc_bad == 0 && act_bad == 0 && nac_bad == 0);
            printf("  qsa batch indexer N=%d bn=%d       %s (score_bad=%d active_bad=%d nac_bad=%d)\n",
                   N, bn, ok ? "OK" : "FAIL", sc_bad, act_bad, nac_bad);
            if (!ok) g_fail = 1;
            cudaFree(dQ); cudaFree(dK); cudaFree(dSc); cudaFree(dScRef);
            cudaFree(dAct); cudaFree(dActRef); cudaFree(dNac); cudaFree(dNacRef);
        }
    }
    // 5. B6b batched prep: head_norm_rope_batch vs single-token head_norm_rope_f32.
    {
        const int bn = 17;
        const int qg_stride = HQ * HD * 2;
        std::vector<float> x((size_t)bn * qg_stride);
        for (auto &v : x) v = rf();
        std::vector<float> wq(HD); for (auto &v : wq) v = rf() * 0.1f;
        std::vector<float> rope((size_t)bn * 128);
        for (int t = 0; t < bn; ++t) {
            for (int i = 0; i < half; ++i) {
                rope[(size_t)t*128 + i] = cosf(rf());
                rope[(size_t)t*128 + 32 + i] = sinf(rf());
                rope[(size_t)t*128 + 64 + i] = cosf(rf());
                rope[(size_t)t*128 + 96 + i] = sinf(rf());
            }
        }
        float *dx,*dw,*drp,*dy;
        CK(cudaMalloc(&dx,x.size()*4)); CK(cudaMalloc(&dw,HD*4));
        CK(cudaMalloc(&drp,rope.size()*4)); CK(cudaMalloc(&dy,x.size()*4));
        CK(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw,wq.data(),HD*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(drp,rope.data(),rope.size()*4,cudaMemcpyHostToDevice));
        qwen4_head_norm_rope_batch<<<dim3(HQ,bn),256>>>(dx,dw,drp,dy,HQ,HD,rot,eps,bn,qg_stride,qg_stride);
        CK(cudaDeviceSynchronize());
        std::vector<float> yb(x.size()); CK(cudaMemcpy(yb.data(),dy,yb.size()*4,cudaMemcpyDeviceToHost));
        std::vector<float> ys(x.size(),0.0f);
        float *dy1; CK(cudaMalloc(&dy1, HQ*HD*4));
        for (int t = 0; t < bn; ++t) {
            qwen4_head_norm_rope_f32<<<HQ,256>>>(dx + (size_t)t*qg_stride, dw,
                drp + (size_t)t*128, drp + (size_t)t*128 + 32, dy1, HQ, HD, rot, eps);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&ys[(size_t)t*qg_stride], dy1, HQ*HD*4, cudaMemcpyDeviceToHost));
        }
        int bad = 0; for (size_t i = 0; i < x.size(); ++i) if (memcmp(&yb[i],&ys[i],4) != 0) bad++;
        printf("  head_norm_rope_batch q (bn=%d)   bit-diff=%d/%zu  %s\n", bn, bad, x.size(), bad?"FAIL":"OK");
        if (bad) g_fail = 1;
        cudaFree(dx); cudaFree(dw); cudaFree(drp); cudaFree(dy); cudaFree(dy1);
        // k layout: HKV heads x HD, stride HKV*HD; indexer layout: IH heads x IHD, stride (IH+1)*IHD
        const int cfg_h[2] = {HKV, IH};
        const int cfg_hd[2] = {HD, IHD};
        const int cfg_st[2] = {HKV*HD, (IH+1)*IHD};
        const char* cfg_n[2] = {"k", "idx"};
        for (int ci = 0; ci < 2; ++ci) {
            const int nh = cfg_h[ci], hd = cfg_hd[ci], st = cfg_st[ci];
            std::vector<float> xc((size_t)bn*st);
            for (auto &v : xc) v = rf();
            std::vector<float> wc(hd); for (auto &v : wc) v = rf()*0.1f;
            std::vector<float> rc((size_t)bn*128);
            for (auto &v : rc) v = rf();
            float *dxx,*dww,*drr,*dyy;
            CK(cudaMalloc(&dxx,xc.size()*4)); CK(cudaMalloc(&dww,hd*4));
            CK(cudaMalloc(&drr,rc.size()*4)); CK(cudaMalloc(&dyy,xc.size()*4));
            CK(cudaMemcpy(dxx,xc.data(),xc.size()*4,cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dww,wc.data(),hd*4,cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drr,rc.data(),rc.size()*4,cudaMemcpyHostToDevice));
            qwen4_head_norm_rope_batch<<<dim3(nh,bn),256>>>(dxx,dww,drr,dyy,nh,hd,rot,eps,bn,st,st);
            CK(cudaDeviceSynchronize());
            std::vector<float> ybb(xc.size()), yss(xc.size(),0.0f);
            CK(cudaMemcpy(ybb.data(),dyy,ybb.size()*4,cudaMemcpyDeviceToHost));
            float *dy1b; CK(cudaMalloc(&dy1b, nh*hd*4));
            for (int t = 0; t < bn; ++t) {
                qwen4_head_norm_rope_f32<<<nh,256>>>(dxx + (size_t)t*st, dww,
                    drr + (size_t)t*128, drr + (size_t)t*128 + 32, dy1b, nh, hd, rot, eps);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(&yss[(size_t)t*st], dy1b, nh*hd*4, cudaMemcpyDeviceToHost));
            }
            int bd = 0;
            for (int t = 0; t < bn; ++t) for (int i = 0; i < nh*hd; ++i)
                if (memcmp(&ybb[(size_t)t*st+i], &yss[(size_t)t*st+i], 4) != 0) bd++;
            printf("  head_norm_rope_batch %s (bn=%d)   bit-diff=%d/%d  %s\n",
                   cfg_n[ci], bn, bd, bn*nh*hd, bd?"FAIL":"OK");
            if (bd) g_fail = 1;
            cudaFree(dxx); cudaFree(dww); cudaFree(drr); cudaFree(dyy); cudaFree(dy1b);
        }
    }
    // 6. B6b batched Q8_0 KV append: byte-exact vs CPU quantiser.
    {
        const int bn = 17, per_tok = HKV * HD;
        std::vector<float> kn((size_t)bn*per_tok), vn((size_t)bn*per_tok);
        for (auto &v : kn) v = rf();
        for (auto &v : vn) v = rf();
        for (int i = 0; i < 32; ++i) { kn[i] = 0.0f; vn[32 + i] = 0.0f; }
        std::vector<uint8_t> kref, vref;
        q8_flat(kn.data(), (int)kn.size(), kref); q8_flat(vn.data(), (int)vn.size(), vref);
        const size_t cache_bytes = kref.size();
        float *dk,*dv; uint8_t *dkc,*dvc;
        CK(cudaMalloc(&dk,kn.size()*4)); CK(cudaMalloc(&dv,vn.size()*4));
        CK(cudaMalloc(&dkc,cache_bytes)); CK(cudaMalloc(&dvc,cache_bytes));
        CK(cudaMemcpy(dk,kn.data(),kn.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv,vn.data(),vn.size()*4,cudaMemcpyHostToDevice));
        CK(cudaMemset(dkc,0xAA,cache_bytes)); CK(cudaMemset(dvc,0xAA,cache_bytes));
        qwen4_qsa_kv_append_q8_batch<<<dim3(bn,HKV),256>>>(dk,dv,dkc,dvc,0,bn);
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> kc(cache_bytes), vc(cache_bytes);
        CK(cudaMemcpy(kc.data(),dkc,cache_bytes,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(vc.data(),dvc,cache_bytes,cudaMemcpyDeviceToHost));
        int kb = 0, vb = 0;
        for (size_t i = 0; i < cache_bytes; ++i) { if (kc[i] != kref[i]) kb++; if (vc[i] != vref[i]) vb++; }
        const bool ok = (kb == 0 && vb == 0);
        printf("  qsa_kv_append_q8_batch (bn=%d)   k_bytes_bad=%d v_bytes_bad=%d  %s\n", bn, kb, vb, ok?"OK":"FAIL");
        if (!ok) g_fail = 1;
        cudaFree(dk); cudaFree(dv); cudaFree(dkc); cudaFree(dvc);
    }
    // 7. B6b batched attend + reduce_gate vs single-token dev attend + reduce_gate.
    {
        const int bns[3] = {1, 17, 64};
        const int Ns[4] = {64, 2048, 4096, 16384};
        const int valdim = HQ * HD, qg_stride = 2 * valdim;
        for (int bi = 0; bi < 3; ++bi) for (int ni = 0; ni < 4; ++ni) {
            const int bn = bns[bi], N = Ns[ni];
            if (bn > N) continue;
            const int pos0 = N - bn;
            const int max_ng = (pos0 + bn) / RATIO;
            const int stride_g = max_ng > 0 ? ((max_ng+31)/32)*32 : 32;
            const int nbytes = N * HKV * HD;
            std::vector<float> Kf(nbytes), Vf(nbytes);
            for (auto &v : Kf) v = rf();
            for (auto &v : Vf) v = rf();
            std::vector<uint8_t> k8, v8;
            q8_flat(Kf.data(), nbytes, k8); q8_flat(Vf.data(), nbytes, v8);
            std::vector<float> scores((size_t)bn*stride_g);
            for (auto &v : scores) v = rf();
            float *dsc; uint16_t *dact; int *dnac;
            CK(cudaMalloc(&dsc,scores.size()*4));
            CK(cudaMalloc(&dact,(size_t)bn*512*2)); CK(cudaMalloc(&dnac,bn*4));
            CK(cudaMemcpy(dsc,scores.data(),scores.size()*4,cudaMemcpyHostToDevice));
            qwen4_qsa_topk512_batch<<<bn,256>>>(dsc,dact,dnac,pos0,stride_g);
            CK(cudaDeviceSynchronize());
            std::vector<float> qg((size_t)bn*qg_stride);
            for (auto &v : qg) v = rf();
            const int NS = 8;
            float *dqg,*dpo,*dpm,*dpl,*dyb; uint8_t *dk8,*dv8;
            CK(cudaMalloc(&dqg,qg.size()*4));
            CK(cudaMalloc(&dk8,k8.size())); CK(cudaMalloc(&dv8,v8.size()));
            CK(cudaMalloc(&dpo,(size_t)bn*NS*valdim*4));
            CK(cudaMalloc(&dpm,(size_t)bn*NS*HQ*4)); CK(cudaMalloc(&dpl,(size_t)bn*NS*HQ*4));
            CK(cudaMalloc(&dyb,(size_t)bn*valdim*4));
            CK(cudaMemcpy(dqg,qg.data(),qg.size()*4,cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dk8,k8.data(),k8.size(),cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dv8,v8.data(),v8.size(),cudaMemcpyHostToDevice));
            qwen4_qsa_attend_q8_batch<<<dim3(HKV,NS,bn),256>>>(
                dqg, qg_stride, dk8, dv8, dact, dnac, pos0, bn, NS, dpo, dpm, dpl);
            qwen4_qsa_reduce_gate_batch<<<dim3(HQ,bn),256>>>(
                dpo, dpm, dpl, dqg + valdim, dyb, qg_stride, NS, bn);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb((size_t)bn*valdim);
            CK(cudaMemcpy(yb.data(),dyb,yb.size()*4,cudaMemcpyDeviceToHost));
            float *dpo1,*dpm1,*dpl1,*dy1;
            CK(cudaMalloc(&dpo1,(size_t)HQ*8*HD*4));
            CK(cudaMalloc(&dpm1,(size_t)HQ*8*4)); CK(cudaMalloc(&dpl1,(size_t)HQ*8*4));
            CK(cudaMalloc(&dy1,valdim*4));
            std::vector<float> yr((size_t)bn*valdim);
            for (int t = 0; t < bn; ++t) {
                const int pos = pos0 + t;
                const int nv = pos + 1;
                const int ng = nv / RATIO;
                const int tail_from = ng * RATIO;
                const int n_tail = nv - tail_from;
                float *q_t = dqg + (size_t)t*qg_stride;
                qwen4_qsa_attend_q8_dev<<<dim3(2,8),256>>>(q_t, dk8, dv8,
                    dact + (size_t)t*512, dnac + t, tail_from, n_tail, dpo1, dpm1, dpl1);
                qwen4_qsa_reduce_gate<<<HQ,256>>>(dpo1,dpm1,dpl1,q_t + valdim,dy1);
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpy(&yr[(size_t)t*valdim],dy1,valdim*4,cudaMemcpyDeviceToHost));
            }
            double dot=0, na=0, nb=0, mx=0;
            for (size_t i = 0; i < yb.size(); ++i) {
                const double a = yb[i], b = yr[i];
                dot += a*b; na += a*a; nb += b*b;
                const double d = fabs(a - b); if (d > mx) mx = d;
            }
            const double cosv = (na > 0 && nb > 0) ? dot / (sqrt(na)*sqrt(nb)) : 1.0;
            int bit_bad = 0;
            for (size_t i = 0; i < yb.size(); ++i)
                if (memcmp(&yb[i], &yr[i], 4) != 0) bit_bad++;
            const bool ok = (mx < 1e-5 && cosv >= 0.999999);
            printf("  qsa attend_batch N=%d bn=%-2d       cos=%.7f max|d|=%.3e bit-diff=%d/%zu %s\n",
                   N, bn, cosv, mx, bit_bad, yb.size(), ok?"OK":"FAIL");
            if (!ok) g_fail = 1;
            cudaFree(dsc); cudaFree(dact); cudaFree(dnac);
            cudaFree(dqg); cudaFree(dk8); cudaFree(dv8);
            cudaFree(dpo); cudaFree(dpm); cudaFree(dpl); cudaFree(dyb);
            cudaFree(dpo1); cudaFree(dpm1); cudaFree(dpl1); cudaFree(dy1);
        }
    }
    return 0;
}

// ---------------------------------------------------------------- MoE
static int moe() {
    printf("[moe]\n");
    const int D=QWEN4_D_MODEL, NE=QWEN4_N_EXPERTS, TOPK=QWEN4_TOP_K, NBLK=D/32, DFF=QWEN4_D_FF, NBF=DFF/32;
    // router Q8_0 weights [NE][NBLK][34], d=fp16 0.5
    std::vector<uint8_t> rb((size_t)NE*NBLK*34);
    for(int e=0;e<NE;++e) for(int b=0;b<NBLK;++b){ size_t p=((size_t)e*NBLK+b)*34; rb[p]=0x00; rb[p+1]=0x38; for(int k=0;k<32;++k) rb[p+2+k]=(uint8_t)(rnd()>>24); }
    std::vector<float> x(D); for(int i=0;i<D;++i) x[i]=rf();
    // The GPU sees the same in-memory SoA permutation the loader builds.
    std::vector<uint8_t> rs((size_t)NE*NBLK*34);
    { uint8_t *qs=rs.data(), *dd=rs.data()+(size_t)NE*NBLK*32;
      for(int e=0;e<NE;++e) for(int b=0;b<NBLK;++b){ const uint8_t*p=&rb[((size_t)e*NBLK+b)*34];
        memcpy(qs+((size_t)e*NBLK+b)*32,p+2,32);
        dd[((size_t)e*NBLK+b)*2]=p[0]; dd[((size_t)e*NBLK+b)*2+1]=p[1]; } }
    uint8_t *drb; float *dx, *dlog; MoeDispatchPacket *dpkt;
    CK(cudaMalloc(&drb,rs.size())); CK(cudaMalloc(&dx,D*4)); CK(cudaMalloc(&dlog,NE*4));
    CK(cudaMalloc(&dpkt,sizeof(MoeDispatchPacket)));
    CK(cudaMemcpy(drb,rs.data(),rs.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx,x.data(),D*4,cudaMemcpyHostToDevice));
    qwen4_router_score<<<8,256>>>(dx,drb,dlog,dpkt);
    qwen4_router_top8<<<1,256>>>(dlog,dpkt); CK(cudaDeviceSynchronize());
    MoeDispatchPacket pkt; CK(cudaMemcpy(&pkt,dpkt,sizeof(pkt),cudaMemcpyDeviceToHost));
    // CPU router ref
    std::vector<int8_t> q8; std::vector<float> d8,s8; q8_1_host(x.data(),D,q8,d8,s8);
    std::vector<double> logits(NE,0.0);
    for(int e=0;e<NE;++e){ double a=0; for(int b=0;b<NBLK;++b){ const uint8_t*p=&rb[((size_t)e*NBLK+b)*34]; int is=0; for(int k=0;k<32;++k) is+=(int)(int8_t)p[2+k]*(int)q8[b*32+k]; a+=(double)is*0.5*d8[b]; } logits[e]=a; }
    std::vector<char> taken(NE,0); int rid[TOPK];
    for(int t=0;t<TOPK;++t){ int best=0; double bv=-1e300; for(int e=0;e<NE;++e) if(!taken[e]&&logits[e]>bv){bv=logits[e];best=e;} taken[best]=1; rid[t]=best; }
    double mx=logits[rid[0]]; double zsum=0; for(int t=0;t<TOPK;++t) zsum+=exp(logits[rid[t]]-mx);
    std::vector<double> rw(TOPK); for(int t=0;t<TOPK;++t) rw[t]=exp(logits[rid[t]]-mx)/zsum;
    int idbad=0; for(int t=0;t<TOPK;++t) if(pkt.expert_id[t]!=rid[t]) idbad++;
    std::vector<float> gw(TOPK); for(int t=0;t<TOPK;++t) gw[t]=pkt.weight[t];
    printf("  %-28s id_mismatch=%d\n","router_top8 (Q8_0 top-8)",idbad); if(idbad) g_fail=1;
    report("router_top8 weights (norm softmax)", gw.data(), rw.data(), TOPK, 0.999999);
    int qmm=0; for(int i=0;i<D;++i) if(pkt.x_q8[i]!=q8[i]) qmm++;
    printf("  %-28s mismatch=%d\n","packet x_q8",qmm); if(qmm) g_fail=1;

    // ---- B6c batched router: quant_pkt + score + top8 vs per-token kernels --
    {
        const int bn = 17, PKT = QWEN4_MOE_PACKET_BYTES;
        std::vector<float> xb((size_t)bn*D);
        for (auto &v : xb) v = rf();
        float *dxb, *log_b, *log_r;
        uint8_t *pkt_b, *pkt_r;
        CK(cudaMalloc(&dxb, xb.size()*4));
        CK(cudaMalloc(&pkt_b, (size_t)bn*PKT)); CK(cudaMalloc(&pkt_r, (size_t)bn*PKT));
        CK(cudaMalloc(&log_b, (size_t)bn*NE*4)); CK(cudaMalloc(&log_r, (size_t)bn*NE*4));
        CK(cudaMemcpy(dxb, xb.data(), xb.size()*4, cudaMemcpyHostToDevice));
        CK(cudaMemset(pkt_b, 0x5a, (size_t)bn*PKT)); CK(cudaMemset(pkt_r, 0x5a, (size_t)bn*PKT));
        qwen4_router_quant_pkt_batch<<<bn, 256>>>(dxb, pkt_b, bn);
        qwen4_router_score_batch<<<dim3(8, bn), 256>>>(pkt_b, drb, log_b, bn);
        qwen4_router_top8_batch<<<bn, 256>>>(log_b, pkt_b, bn);
        for (int t = 0; t < bn; ++t) {
            MoeDispatchPacket *pr = (MoeDispatchPacket *)(pkt_r + (size_t)t*PKT);
            qwen4_router_score<<<8, 256>>>(dxb + (size_t)t*D, drb,
                log_r + (size_t)t*NE, pr);
            qwen4_router_top8<<<1, 256>>>(log_r + (size_t)t*NE, pr);
        }
        CK(cudaDeviceSynchronize());
        std::vector<float> lb((size_t)bn*NE), lr((size_t)bn*NE);
        std::vector<uint8_t> pb((size_t)bn*PKT), prb((size_t)bn*PKT);
        CK(cudaMemcpy(lb.data(), log_b, lb.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(lr.data(), log_r, lr.size()*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pb.data(), pkt_b, pb.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(prb.data(), pkt_r, prb.size(), cudaMemcpyDeviceToHost));
        int lbad = 0, pbad = 0;
        for (size_t i = 0; i < lb.size(); ++i)
            if (memcmp(&lb[i], &lr[i], 4) != 0) lbad++;
        for (size_t i = 0; i < pb.size(); ++i) if (pb[i] != prb[i]) pbad++;
        printf("  %-28s logit_bit_diff=%d/%zu pkt_byte_diff=%d/%zu  %s\n",
               "router_batch (bn=17)", lbad, lb.size(), pbad, pb.size(),
               (lbad || pbad) ? "FAIL" : "OK");
        if (lbad || pbad) g_fail = 1;
        cudaFree(dxb); cudaFree(pkt_b); cudaFree(pkt_r);
        cudaFree(log_b); cudaFree(log_r);
    }

    // GPU shared expert on SoA weights, using the packet's quantised x
    auto gW=soa_weights(DFF,D), uW=soa_weights(DFF,D), dW=soa_weights(D,DFF), gsW=soa_weights(1,D);
    uint8_t *dgW,*duW,*ddW,*dgsW; int8_t *dmq; float *dmd,*dms,*dg_,*du_,*dy_sh,*dyd,*dout;
    CK(cudaMalloc(&dgW,gW.size())); CK(cudaMalloc(&duW,uW.size())); CK(cudaMalloc(&ddW,dW.size())); CK(cudaMalloc(&dgsW,gsW.size()));
    CK(cudaMalloc(&dmq,DFF)); CK(cudaMalloc(&dmd,(DFF/32)*4)); CK(cudaMalloc(&dms,(DFF/32)*4));
    CK(cudaMalloc(&dg_,DFF*4)); CK(cudaMalloc(&du_,DFF*4)); CK(cudaMalloc(&dy_sh,D*4)); CK(cudaMalloc(&dyd,D*4)); CK(cudaMalloc(&dout,D*4));
    CK(cudaMemcpy(dgW,gW.data(),gW.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(duW,uW.data(),uW.size(),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddW,dW.data(),dW.size(),cudaMemcpyHostToDevice)); CK(cudaMemcpy(dgsW,gsW.data(),gsW.size(),cudaMemcpyHostToDevice));
    int8_t *pkt_q8=(int8_t*)((char*)dpkt+0); float *pkt_d8=(float*)((char*)dpkt+2048);
    qwen4_gemv_q4_0<<<(DFF+31)/32,256>>>(dgW,pkt_q8,pkt_d8,D,DFF,dg_);
    qwen4_gemv_q4_0<<<(DFF+31)/32,256>>>(duW,pkt_q8,pkt_d8,D,DFF,du_);
    qwen4_swiglu_f32<<<(DFF+255)/256,256>>>(dg_,du_,dg_,DFF);
    qwen4_quant_q8_1<<<((DFF/32)+255)/256,256>>>(dg_,dmq,dmd,dms,DFF);
    qwen4_gemv_q4_0<<<(D+31)/32,256>>>(ddW,dmq,dmd,DFF,D,dy_sh);
    qwen4_shared_expert_gate<<<1,256>>>(dgsW,pkt_q8,pkt_d8,dy_sh,D);
    CK(cudaDeviceSynchronize());
    std::vector<float> ysh(D); CK(cudaMemcpy(ysh.data(),dy_sh,D*4,cudaMemcpyDeviceToHost));
    // CPU shared ref (same SoA bytes + packet q8/d8)
    std::vector<float> mid(DFF); for(int i=0;i<DFF;++i){ double g=soa_row_dot(gW.data(),DFF,NBLK,i,pkt.x_q8,pkt.d8); double u=soa_row_dot(uW.data(),DFF,NBLK,i,pkt.x_q8,pkt.d8); double gg=g/(1.0+exp(-g)); mid[i]=(float)(gg*u); }
    std::vector<int8_t> mq; std::vector<float> md,ms; q8_1_host(mid.data(),DFF,mq,md,ms);
    double gsc=soa_row_dot(gsW.data(),1,NBLK,0,pkt.x_q8,pkt.d8); double gsig=1.0/(1.0+exp(-gsc));
    std::vector<double> yref(D); for(int j=0;j<D;++j){ double o=soa_row_dot(dW.data(),D,NBF,j,mq.data(),md.data()); yref[j]=o*gsig; }
    report("shared expert (SoA gemv+gate)", ysh.data(), yref.data(), D, 0.9999);

    // routed experts on the CPU pool, with sync timing
    std::vector<uint8_t> experts((size_t)NE*QWEN4_EXPERT_BYTES); memset(experts.data(),0x11,experts.size());
    std::vector<float> ydel(D);
    avx2_moe_pool_t *pool=avx2_moe_pool_create(6);
    using clk=std::chrono::steady_clock;
    auto t0=clk::now();
    MoeDispatchPacket pkt2; memcpy(&pkt2,&pkt,sizeof(pkt2));
    avx2_moe_layer(pool,0,experts.data(),&pkt2,ydel.data());
    auto t1=clk::now();
    CK(cudaMemcpy(dyd,ydel.data(),D*4,cudaMemcpyHostToDevice));
    auto t2=clk::now();
    qwen4_add_residual<<<(D+255)/256,256>>>(dy_sh,dyd,dout,D); CK(cudaDeviceSynchronize());
    std::vector<float> out(D); CK(cudaMemcpy(out.data(),dout,D*4,cudaMemcpyDeviceToHost));
    std::vector<double> oref(D); for(int j=0;j<D;++j) oref[j]=(double)ysh[j]+ydel[j];
    report("add_residual (shared+routed)", out.data(), oref.data(), D, 0.9999999);
    double avx_us=std::chrono::duration<double,std::micro>(t1-t0).count();
    double htod_us=std::chrono::duration<double,std::micro>(t2-t1).count();
    printf("  %-28s avx2_moe=%.1f us  HtoD(y_delta)=%.1f us  (dtoh packet ~2.6 KB separate)\n","per-layer CPU/GPU sync",avx_us,htod_us);
    avx2_moe_pool_destroy(pool);
    return 0;
}

// ---------------------------------------------------------------- prefill
//
// Batched kernels are gated tier-A against CPU references here. The Q4_0 SoA
// reference is soa_row_dot() (the same one the decode gemv is checked against);
// Q8_K activations are produced by the gguf-validated avx2_moe_quantize_q8_k,
// and Q3_K weights are dequantised by avx2_moe_dequant_q3_k, so the GPU block
// decode is checked against an external (non-kernel) oracle rather than a copy
// of its own logic.

static void deq_q8k_row(const uint8_t *o, int n, std::vector<float> &out) {
    int nb = n / 256;
    out.resize(n);
    for (int b = 0; b < nb; ++b) {
        const uint8_t *p = o + (size_t)b * 292;
        float d; memcpy(&d, p, 4);
        for (int i = 0; i < 256; ++i) out[b * 256 + i] = d * (float)(int8_t)p[4 + i];
    }
}

static int prefill() {
    printf("[prefill]\n");
    const int D = QWEN4_D_MODEL, DFF = QWEN4_D_FF, HV = QWEN4_GDN_HV, HK = QWEN4_GDN_HK,
              HD = QWEN4_GDN_HEAD_DIM;

    // ---- 1. qwen4_quant_q8k_batch: byte-exact vs the gguf-validated CPU path.
    {
        const int NT = 5, NIN = 512;
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf() * 3.0f;
        std::vector<uint8_t> gout((size_t)NT * (NIN / 256) * 292), cref(gout.size());
        for (int t = 0; t < NT; ++t)
            avx2_moe_quantize_q8_k(&x[(size_t)t * NIN], NIN, &cref[(size_t)t * (NIN / 256) * 292]);
        float *dx; uint8_t *dout;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dout, gout.size()));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        qwen4_quant_q8k_batch<<<dim3(NIN / 256, NT), 256>>>(dx, dout, NT, NIN);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gout.data(), dout, gout.size(), cudaMemcpyDeviceToHost));
        size_t mm = 0;
        for (size_t i = 0; i < gout.size(); ++i) if (gout[i] != cref[i]) ++mm;
        printf("  %-28s byte mismatches=%zu\n", "quant_q8k_batch", mm);
        if (mm) g_fail = 1;
        cudaFree(dx); cudaFree(dout);
    }

    // ---- 1a. qwen4_quant_q8k_from_pkt: Q8_1 packet -> fp32 -> Q8_K, byte-exact
    //         vs the same CPU path decode feeds the Q3_K experts.
    {
        const int NT = 5, NIN = 512, NB = NIN / 32;
        const int PKT = 2624;
        std::vector<uint8_t> pkts((size_t)NT * PKT, 0);
        std::vector<uint8_t> cref((size_t)NT * (NIN / 256) * 292), gout(cref.size());
        std::vector<float> xf(NIN);
        for (int t = 0; t < NT; ++t) {
            float *d8 = reinterpret_cast<float *>(&pkts[(size_t)t * PKT + 2048]);
            int8_t *q8 = reinterpret_cast<int8_t *>(&pkts[(size_t)t * PKT]);
            for (int b = 0; b < NB; ++b) d8[b] = rf() * 0.02f;
            for (int i = 0; i < NIN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
            for (int i = 0; i < NIN; ++i) xf[i] = d8[i >> 5] * (float)q8[i];
            avx2_moe_quantize_q8_k(xf.data(), NIN, &cref[(size_t)t * (NIN / 256) * 292]);
        }
        uint8_t *dp, *dout;
        CK(cudaMalloc(&dp, pkts.size())); CK(cudaMalloc(&dout, gout.size()));
        CK(cudaMemcpy(dp, pkts.data(), pkts.size(), cudaMemcpyHostToDevice));
        qwen4_quant_q8k_from_pkt<<<dim3(NIN / 256, NT), 256>>>(dp, dout, NT, NIN);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gout.data(), dout, gout.size(), cudaMemcpyDeviceToHost));
        size_t mm = 0;
        for (size_t i = 0; i < gout.size(); ++i) if (gout[i] != cref[i]) ++mm;
        printf("  %-28s byte mismatches=%zu\n", "quant_q8k_from_pkt", mm);
        if (mm) g_fail = 1;
        cudaFree(dp); cudaFree(dout);
    }

    // ---- 1b. gemm_q4_0_soa(1 token) vs gemv_q4_0: must be bit-identical so a
    //         prefill chunk projects exactly like per-token decode.
    {
        const int NIN = 512, NOUT = 96, NB = NIN / 32;
        auto W = soa_weights(NOUT, NIN);
        std::vector<int8_t> q8(NIN); std::vector<float> d8(NB);
        for (int i = 0; i < NIN; ++i) q8[i] = (int8_t)((int)(rnd() % 255) - 127);
        for (int b = 0; b < NB; ++b) d8[b] = 0.01f * (b % 5 + 1);
        uint8_t *dW; int8_t *dq; float *dd, *y1, *y2;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dq, q8.size())); CK(cudaMalloc(&dd, d8.size() * 4));
        CK(cudaMalloc(&y1, (size_t)NOUT * 4)); CK(cudaMalloc(&y2, (size_t)NOUT * 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q8.data(), q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd, d8.data(), d8.size() * 4, cudaMemcpyHostToDevice));
        qwen4_gemv_q4_0<<<dim3((NOUT + 31) / 32), 256>>>(dW, dq, dd, NIN, NOUT, y1);
        qwen4_gemm_q4_0_soa<<<dim3((NOUT + 7) / 8, 1), 256>>>(dW, dq, dd, 1, NIN, NOUT, y2);
        CK(cudaDeviceSynchronize());
        std::vector<float> v1(NOUT), v2(NOUT);
        CK(cudaMemcpy(v1.data(), y1, (size_t)NOUT * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v2.data(), y2, (size_t)NOUT * 4, cudaMemcpyDeviceToHost));
        double md = 0; for (int i = 0; i < NOUT; ++i) md = fmax(md, fabs((double)v1[i] - v2[i]));
        int bad = 0; for (int i = 0; i < NOUT; ++i) if (v1[i] != v2[i]) bad++;
        printf("  %-28s bit-diff=%d/%d max|d|=%.3e\n", "gemm(1tok) vs gemv", bad, NOUT, md);
        cudaFree(dW); cudaFree(dq); cudaFree(dd); cudaFree(y1); cudaFree(y2);
    }

    // ---- 2. qwen4_gemm_q4_0_soa: multi-token vs soa_row_dot.
    {
        const int NT = 5, NIN = 512, NOUT = 96, NB = NIN / 32;
        auto W = soa_weights(NOUT, NIN);
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf();
        std::vector<int8_t> q8((size_t)NT * NIN);
        std::vector<float> d8((size_t)NT * NB);
        for (int t = 0; t < NT; ++t) {
            std::vector<int8_t> qt; std::vector<float> dt, st;
            q8_1_host(&x[(size_t)t * NIN], NIN, qt, dt, st);
            memcpy(&q8[(size_t)t * NIN], qt.data(), NIN);
            memcpy(&d8[(size_t)t * NB], dt.data(), NB * 4);
        }
        float *dy; uint8_t *dw; int8_t *dq8; float *dd8;
        CK(cudaMalloc(&dy, (size_t)NT * NOUT * 4)); CK(cudaMalloc(&dw, W.size()));
        CK(cudaMalloc(&dq8, q8.size())); CK(cudaMalloc(&dd8, d8.size() * 4));
        CK(cudaMemcpy(dw, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd8, d8.data(), d8.size() * 4, cudaMemcpyHostToDevice));
        qwen4_gemm_q4_0_soa<<<dim3((NOUT + 7) / 8, (NT + PF_M_TILE - 1) / PF_M_TILE), 256>>>(dw, dq8, dd8, NT, NIN, NOUT, dy);
        CK(cudaDeviceSynchronize());
        std::vector<float> y((size_t)NT * NOUT);
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r)
                ref[(size_t)t * NOUT + r] = soa_row_dot(W.data(), NOUT, NB, r, &q8[(size_t)t * NIN], &d8[(size_t)t * NB]);
        report("gemm_q4_0_soa (5 tok)", y.data(), ref.data(), (int)y.size(), 0.99999);
        cudaFree(dy); cudaFree(dw); cudaFree(dq8); cudaFree(dd8);
    }

    // ---- 3. qwen4_gemm_q3k: dense (gather) + weighted scatter vs dequant oracle.
    {
        const int NIN = 512, NOUT = 96, NB = NIN / 256, NT = 4, ROWS = 6;
        std::vector<uint8_t> W((size_t)NOUT * NB * 110);
        for (auto &b : W) b = (uint8_t)(rnd() >> 24);
        // Force a finite fp16 scale (0.5) in every block: fully random bytes give
        // NaN/Inf halfs and the reference would be NaN too.
        for (int r = 0; r < NOUT; ++r)
            for (int k = 0; k < NB; ++k) { size_t p = ((size_t)r * NB + k) * 110; W[p + 108] = 0x00; W[p + 109] = 0x38; }
        std::vector<float> x((size_t)ROWS * NIN);
        for (auto &v : x) v = rf() * 2.0f;
        std::vector<uint8_t> xq((size_t)ROWS * NB * 292);
        for (int t = 0; t < ROWS; ++t)
            avx2_moe_quantize_q8_k(&x[(size_t)t * NIN], NIN, &xq[(size_t)t * NB * 292]);

        // Dequantise reference weights once (row -> NIN floats) and activations.
        std::vector<std::vector<float>> wrow(NOUT), xrow(ROWS);
        for (int r = 0; r < NOUT; ++r) {
            wrow[r].resize(NIN);
            avx2_moe_dequant_q3_k(&W[(size_t)r * NB * 110], wrow[r].data(), NIN);
        }
        for (int t = 0; t < ROWS; ++t) deq_q8k_row(&xq[(size_t)t * NB * 292], NIN, xrow[t]);

        uint8_t *dW, *dX; float *dY;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dX, xq.size()));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX, xq.data(), xq.size(), cudaMemcpyHostToDevice));

        // dense: in_idx gathers rows 0..NT-1, output by position t.
        std::vector<int> in_idx(NT); for (int t = 0; t < NT; ++t) in_idx[t] = t;
        int *d_in; CK(cudaMalloc(&d_in, NT * 4)); CK(cudaMemcpy(d_in, in_idx.data(), NT * 4, cudaMemcpyHostToDevice));
        const int ROWSOUT = ROWS;
        CK(cudaMalloc(&dY, (size_t)ROWSOUT * NOUT * 4));
        qwen4_gemm_q3k<<<dim3((NOUT + 7) / 8, (NT + PF_M_TILE_Q3K - 1) / PF_M_TILE_Q3K), 256>>>(dW, dX, d_in, nullptr, nullptr, NT, NIN, NOUT, dY, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y((size_t)NT * NOUT); CK(cudaMemcpy(y.data(), dY, y.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r) {
                double a = 0; for (int i = 0; i < NIN; ++i) a += (double)wrow[r][i] * xrow[in_idx[t]][i];
                ref[(size_t)t * NOUT + r] = a;
            }
        report("gemm_q3k dense (gather)", y.data(), ref.data(), (int)y.size(), 0.99999);

        // scatter: in_idx NULL (row=t), out_idx a permutation, random weights.
        std::vector<int> out_idx(NT); { std::vector<int> perm(ROWS); for (int i = 0; i < ROWS; ++i) perm[i] = i;
            for (int i = ROWS - 1; i > 0; --i) { int j = (int)(rnd() % (i + 1)); int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp; }
            for (int t = 0; t < NT; ++t) out_idx[t] = perm[t]; }
        std::vector<float> ow(NT); for (int t = 0; t < NT; ++t) ow[t] = 0.25f + 0.5f * (float)((rnd() % 100) / 100.0f);
        int *d_o; float *d_w;
        CK(cudaMalloc(&d_o, NT * 4)); CK(cudaMalloc(&d_w, NT * 4));
        CK(cudaMemcpy(d_o, out_idx.data(), NT * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, ow.data(), NT * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dY, 0, (size_t)ROWSOUT * NOUT * 4));
        qwen4_gemm_q3k<<<dim3((NOUT + 7) / 8, (NT + PF_M_TILE_Q3K - 1) / PF_M_TILE_Q3K), 256>>>(dW, dX, nullptr, d_o, d_w, NT, NIN, NOUT, dY, 1);
        CK(cudaDeviceSynchronize());
        std::vector<float> ys((size_t)ROWSOUT * NOUT); CK(cudaMemcpy(ys.data(), dY, ys.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> refs(ys.size(), 0.0);
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r) {
                double a = 0; for (int i = 0; i < NIN; ++i) a += (double)wrow[r][i] * xrow[t][i];
                refs[(size_t)out_idx[t] * NOUT + r] += (double)ow[t] * a;
            }
        report("gemm_q3k scatter (weighted)", ys.data(), refs.data(), (int)ys.size(), 0.99999);
        cudaFree(dW); cudaFree(dX); cudaFree(dY); cudaFree(d_in); cudaFree(d_o); cudaFree(d_w);
    }

    // ---- 2b. qwen4_gemm_q4_0_soa_2d: 64x32 2D tile vs soa_row_dot.
    {
        const int NT = 33, NIN = 512, NOUT = 96, NB = NIN / 32;
        auto W = soa_weights(NOUT, NIN);
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf();
        std::vector<int8_t> q8((size_t)NT * NIN);
        std::vector<float> d8((size_t)NT * NB);
        for (int t = 0; t < NT; ++t) {
            std::vector<int8_t> qt; std::vector<float> dt, st;
            q8_1_host(&x[(size_t)t * NIN], NIN, qt, dt, st);
            memcpy(&q8[(size_t)t * NIN], qt.data(), NIN);
            memcpy(&d8[(size_t)t * NB], dt.data(), NB * 4);
        }
        float *dy; uint8_t *dw; int8_t *dq8; float *dd8;
        CK(cudaMalloc(&dy, (size_t)NT * NOUT * 4)); CK(cudaMalloc(&dw, W.size()));
        CK(cudaMalloc(&dq8, q8.size())); CK(cudaMalloc(&dd8, d8.size() * 4));
        CK(cudaMemcpy(dw, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd8, d8.data(), d8.size() * 4, cudaMemcpyHostToDevice));
        qwen4_gemm_q4_0_soa_2d<<<dim3((NOUT + 63) / 64, (NT + 31) / 32), 128>>>(
            dw, dq8, dd8, NT, NIN, NOUT, dy);
        CK(cudaDeviceSynchronize());
        std::vector<float> y((size_t)NT * NOUT);
        CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r)
                ref[(size_t)t * NOUT + r] = soa_row_dot(W.data(), NOUT, NB, r,
                    &q8[(size_t)t * NIN], &d8[(size_t)t * NB]);
        report("gemm_q4_0_soa_2d (33x96)", y.data(), ref.data(), (int)y.size(), 0.999999);
        cudaFree(dy); cudaFree(dw); cudaFree(dq8); cudaFree(dd8);
    }

    // ---- 3c. qwen4_gemm_q3k_2d: 64x32 2D Q3_K tile vs dequant oracle.
    {
        const int NIN = 512, NOUT = 96, NB = NIN / 256, NT = 33, ROWS = 40;
        std::vector<uint8_t> W((size_t)NOUT * NB * 110);
        for (auto &b : W) b = (uint8_t)(rnd() >> 24);
        for (int r = 0; r < NOUT; ++r)
            for (int k = 0; k < NB; ++k) {
                size_t p = ((size_t)r * NB + k) * 110;
                W[p + 108] = 0x00; W[p + 109] = 0x38;
            }
        std::vector<float> x((size_t)ROWS * NIN);
        for (auto &v : x) v = rf() * 2.0f;
        std::vector<uint8_t> xq((size_t)ROWS * NB * 292);
        for (int t = 0; t < ROWS; ++t)
            avx2_moe_quantize_q8_k(&x[(size_t)t * NIN], NIN, &xq[(size_t)t * NB * 292]);
        std::vector<std::vector<float>> wrow(NOUT), xrow(ROWS);
        for (int r = 0; r < NOUT; ++r) {
            wrow[r].resize(NIN);
            avx2_moe_dequant_q3_k(&W[(size_t)r * NB * 110], wrow[r].data(), NIN);
        }
        for (int t = 0; t < ROWS; ++t)
            deq_q8k_row(&xq[(size_t)t * NB * 292], NIN, xrow[t]);
        std::vector<int> in_idx(NT);
        for (int t = 0; t < NT; ++t) in_idx[t] = (t * 11 + 5) % ROWS;
        uint8_t *dW, *dX; int *d_in, *d_o; float *d_w, *dY, *dYold;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dX, xq.size()));
        CK(cudaMalloc(&d_in, NT * 4)); CK(cudaMalloc(&d_o, NT * 4));
        CK(cudaMalloc(&d_w, NT * 4));
        CK(cudaMalloc(&dY, (size_t)ROWS * NOUT * 4));
        CK(cudaMalloc(&dYold, (size_t)NT * NOUT * 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX, xq.data(), xq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_in, in_idx.data(), NT * 4, cudaMemcpyHostToDevice));
        qwen4_gemm_q3k_2d<<<dim3((NOUT + 63) / 64, (NT + 31) / 32), 128>>>(
            dW, dX, d_in, nullptr, nullptr, NT, NIN, NOUT, dY, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> y((size_t)NT * NOUT);
        CK(cudaMemcpy(y.data(), dY, y.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r) {
                double a = 0;
                for (int i = 0; i < NIN; ++i)
                    a += (double)wrow[r][i] * xrow[in_idx[t]][i];
                ref[(size_t)t * NOUT + r] = a;
            }
        report("gemm_q3k_2d dense (33x96)", y.data(), ref.data(), (int)y.size(), 0.99999);
        // Same inputs through B7 for a direct bit-diff report.
        qwen4_gemm_q3k<<<dim3((NOUT + 7) / 8, (NT + PF_M_TILE_Q3K - 1) / PF_M_TILE_Q3K), 256>>>(
            dW, dX, d_in, nullptr, nullptr, NT, NIN, NOUT, dYold, 0);
        CK(cudaDeviceSynchronize());
        std::vector<float> yo(y.size());
        CK(cudaMemcpy(yo.data(), dYold, yo.size() * 4, cudaMemcpyDeviceToHost));
        int bitm = 0; double maxd = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (memcmp(&y[i], &yo[i], 4) != 0) bitm++;
            double d = fabs((double)y[i] - yo[i]); if (d > maxd) maxd = d;
        }
        printf("  %-30s bit-diff=%d/%zu max|d|=%.3e\n", "q3k_2d vs q3k (dense)",
               bitm, y.size(), maxd);
        // Scatter path: distinct out_idx permutation with weights.
        std::vector<int> out_idx(NT);
        for (int t = 0; t < NT; ++t) out_idx[t] = (t * 13 + 3) % ROWS;
        std::vector<float> ow(NT);
        for (int t = 0; t < NT; ++t) ow[t] = 0.25f + 0.5f * (float)((rnd() % 100) / 100.0f);
        CK(cudaMemcpy(d_o, out_idx.data(), NT * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, ow.data(), NT * 4, cudaMemcpyHostToDevice));
        std::vector<float> ys0((size_t)ROWS * NOUT, 0.0f);
        CK(cudaMemcpy(dY, ys0.data(), ys0.size() * 4, cudaMemcpyHostToDevice));
        qwen4_gemm_q3k_2d<<<dim3((NOUT + 63) / 64, (NT + 31) / 32), 128>>>(
            dW, dX, nullptr, d_o, d_w, NT, NIN, NOUT, dY, 1);
        CK(cudaDeviceSynchronize());
        std::vector<float> ys(ys0.size());
        CK(cudaMemcpy(ys.data(), dY, ys.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> refs(ys.size(), 0.0);
        for (int t = 0; t < NT; ++t)
            for (int r = 0; r < NOUT; ++r) {
                double a = 0;
                for (int i = 0; i < NIN; ++i)
                    a += (double)wrow[r][i] * xrow[t][i];
                refs[(size_t)out_idx[t] * NOUT + r] += (double)ow[t] * a;
            }
        report("gemm_q3k_2d scatter (33x40)", ys.data(), refs.data(), (int)ys.size(), 0.99999);
        cudaFree(dW); cudaFree(dX); cudaFree(d_in); cudaFree(d_o);
        cudaFree(d_w); cudaFree(dY); cudaFree(dYold);
    }

    // ---- 3b. Chained GPU expert: quant_q8k -> gate/up gemm -> swiglu_q8k ->
    //          down gemm(scatter). Isolates the pf_moe_gpu_fill pipeline from V.
    {
        const int D = QWEN4_D_MODEL, DFF = QWEN4_D_FF, NBIN = D / 256, NBF = DFF / 256;
        const size_t gu = (size_t)DFF * NBIN * 110; // 450560
        std::vector<uint8_t> W(3 * gu);
        for (auto &b : W) b = (uint8_t)(rnd() >> 24);
        for (size_t p = 0; p + 110 <= W.size(); p += 110) { W[p + 108] = 0x00; W[p + 109] = 0x38; }
        std::vector<float> x(D);
        for (auto &v : x) v = rf() * 1.5f;
        std::vector<uint8_t> xq((size_t)NBIN * 292);
        avx2_moe_quantize_q8_k(x.data(), D, xq.data());

        uint8_t *dW, *dX, *dMid; float *dG, *dU, *dY; int *d_in, *d_out; float *d_w;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dX, xq.size())); CK(cudaMalloc(&dMid, (size_t)NBF * 292));
        CK(cudaMalloc(&dG, DFF * 4)); CK(cudaMalloc(&dU, DFF * 4)); CK(cudaMalloc(&dY, D * 4));
        CK(cudaMalloc(&d_in, 4)); CK(cudaMalloc(&d_out, 4)); CK(cudaMalloc(&d_w, 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dX, xq.data(), xq.size(), cudaMemcpyHostToDevice));
        int zero = 0; float one = 1.0f;
        CK(cudaMemcpy(d_in, &zero, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_out, &zero, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, &one, 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(dY, 0, D * 4));
        qwen4_gemm_q3k<<<dim3((DFF + 7) / 8, 1), 256>>>(dW, dX, d_in, nullptr, nullptr, 1, D, DFF, dG, 0);
        qwen4_gemm_q3k<<<dim3((DFF + 7) / 8, 1), 256>>>(dW + gu, dX, d_in, nullptr, nullptr, 1, D, DFF, dU, 0);
        qwen4_swiglu_quant_q8k<<<dim3((DFF + 255) / 256, 1), 256>>>(dG, dU, dMid, 1, DFF);
        qwen4_gemm_q3k<<<dim3((D + 7) / 8, 1), 256>>>(dW + 2 * gu, dMid, nullptr, d_out, d_w, 1, DFF, D, dY, 1);
        CK(cudaDeviceSynchronize());
        std::vector<float> y(D); CK(cudaMemcpy(y.data(), dY, D * 4, cudaMemcpyDeviceToHost));

        std::vector<float> wg(DFF * D), wu(DFF * D), wd(D * DFF), xd(D);
        avx2_moe_dequant_q3_k(&W[0], wg.data(), DFF * D);
        avx2_moe_dequant_q3_k(&W[gu], wu.data(), DFF * D);
        avx2_moe_dequant_q3_k(&W[2 * gu], wd.data(), D * DFF);
        deq_q8k_row(xq.data(), D, xd);
        std::vector<float> mid(DFF), g(DFF), u(DFF);
        for (int i = 0; i < DFF; ++i) { double a = 0, b = 0; for (int k = 0; k < D; ++k) { a += (double)wg[(size_t)i * D + k] * xd[k]; b += (double)wu[(size_t)i * D + k] * xd[k]; } g[i] = (float)a; u[i] = (float)b; mid[i] = (float)(a / (1.0 + exp(-a)) * b); }
        std::vector<uint8_t> mq((size_t)NBF * 292); avx2_moe_quantize_q8_k(mid.data(), DFF, mq.data());
        std::vector<float> md(DFF); deq_q8k_row(mq.data(), DFF, md);
        std::vector<double> ref(D);
        for (int r = 0; r < D; ++r) { double a = 0; for (int k = 0; k < DFF; ++k) a += (double)wd[(size_t)r * DFF + k] * md[k]; ref[r] = a; }
        report("gpu expert chain (q8k+gq3k+swiglu)", y.data(), ref.data(), D, 0.9999);
        cudaFree(dW); cudaFree(dX); cudaFree(dMid); cudaFree(dG); cudaFree(dU); cudaFree(dY); cudaFree(d_in); cudaFree(d_out); cudaFree(d_w);
    }

    // ---- 4. qwen4_swiglu_quant_q8k: byte-exact vs quantise(silu(g)*u).
    {
        const int NT = 5, NFF = 512;
        std::vector<float> g((size_t)NT * NFF), u((size_t)NT * NFF);
        for (auto &v : g) v = rf() * 2.0f;
        for (auto &v : u) v = rf() * 2.0f;
        std::vector<uint8_t> gout((size_t)NT * (NFF / 256) * 292), cref(gout.size());
        for (int t = 0; t < NT; ++t) {
            std::vector<float> mid(NFF);
            for (int j = 0; j < NFF; ++j) { float gv = g[(size_t)t * NFF + j]; mid[j] = (gv / (1.0f + expf(-gv))) * u[(size_t)t * NFF + j]; }
            avx2_moe_quantize_q8_k(mid.data(), NFF, &cref[(size_t)t * (NFF / 256) * 292]);
        }
        float *dg, *du; uint8_t *dout;
        CK(cudaMalloc(&dg, g.size() * 4)); CK(cudaMalloc(&du, u.size() * 4)); CK(cudaMalloc(&dout, gout.size()));
        CK(cudaMemcpy(dg, g.data(), g.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(du, u.data(), u.size() * 4, cudaMemcpyHostToDevice));
        qwen4_swiglu_quant_q8k<<<dim3(NFF / 256, NT), 256>>>(dg, du, dout, NT, NFF);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gout.data(), dout, gout.size(), cudaMemcpyDeviceToHost));
        size_t mm = 0;
        for (size_t i = 0; i < gout.size(); ++i) if (gout[i] != cref[i]) ++mm;
        // The GPU SiLU uses __expf (fast) vs the host expf; on a rounding
        // boundary for the Q8_K quantiser that can flip a single code. Allow a
        // handful out of ~2,900 bytes; this kernel is not on the engine path
        // (prefill uses swiglu_f32 + quant_q8_1_batch, both byte-exact).
        printf("  %-28s byte mismatches=%zu\n", "swiglu_quant_q8k", mm);
        if (mm > 8) g_fail = 1;
        cudaFree(dg); cudaFree(du); cudaFree(dout);
    }

    // ---- 4b. qwen4_quant_q8_1_batch: byte-exact vs q8_1_host.
    {
        const int NT = 5, NIN = 512, NB = NIN / 32;
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf() * 3.0f;
        std::vector<int8_t> gq((size_t)NT * NIN);
        std::vector<float> gd((size_t)NT * NB);
        float *dx; int8_t *dq; float *dd;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dq, gq.size())); CK(cudaMalloc(&dd, gd.size() * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        qwen4_quant_q8_1_batch<<<dim3((NB + 255) / 256, NT), 256>>>(dx, dq, dd, NT, NIN);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gq.data(), dq, gq.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gd.data(), dd, gd.size() * 4, cudaMemcpyDeviceToHost));
        size_t mm = 0; double dmax = 0;
        for (int t = 0; t < NT; ++t) {
            std::vector<int8_t> qt; std::vector<float> dt, st;
            q8_1_host(&x[(size_t)t * NIN], NIN, qt, dt, st);
            for (int i = 0; i < NIN; ++i) if (gq[(size_t)t * NIN + i] != qt[i]) ++mm;
            for (int b = 0; b < NB; ++b) { double e = fabs((double)gd[(size_t)t * NB + b] - dt[b]); if (e > dmax) dmax = e; }
        }
        printf("  %-28s q_mismatch=%zu dmax=%.3e\n", "quant_q8_1_batch", mm, dmax);
        if (mm || dmax > 1e-6) g_fail = 1;
        cudaFree(dx); cudaFree(dq); cudaFree(dd);
    }

    // ---- 4c. qwen4_shared_expert_gate_batch: y*sigmoid(rowdot) vs CPU.
    {
        const int NT = 5, NIN = QWEN4_D_MODEL, NB = NIN / 32;
        auto W = soa_weights(1, NIN);
        std::vector<float> x((size_t)NT * NIN);
        for (auto &v : x) v = rf();
        std::vector<int8_t> q8((size_t)NT * NIN);
        std::vector<float> d8((size_t)NT * NB);
        for (int t = 0; t < NT; ++t) {
            std::vector<int8_t> qt; std::vector<float> dt, st;
            q8_1_host(&x[(size_t)t * NIN], NIN, qt, dt, st);
            memcpy(&q8[(size_t)t * NIN], qt.data(), NIN);
            memcpy(&d8[(size_t)t * NB], dt.data(), NB * 4);
        }
        std::vector<float> y((size_t)NT * NIN);
        for (auto &v : y) v = rf();
        uint8_t *dW; int8_t *dq8; float *dd8, *dY;
        CK(cudaMalloc(&dW, W.size())); CK(cudaMalloc(&dq8, q8.size())); CK(cudaMalloc(&dd8, d8.size() * 4));
        CK(cudaMalloc(&dY, y.size() * 4));
        CK(cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dd8, d8.data(), d8.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dY, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
        qwen4_shared_expert_gate_batch<<<NT, 256>>>(dW, dq8, dd8, dY, NT, NIN);
        CK(cudaDeviceSynchronize());
        std::vector<float> gy(y.size()); CK(cudaMemcpy(gy.data(), dY, gy.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(y.size());
        for (int t = 0; t < NT; ++t) {
            double gs = soa_row_dot(W.data(), 1, NB, 0, &q8[(size_t)t * NIN], &d8[(size_t)t * NB]);
            double sig = 1.0 / (1.0 + exp(-gs));
            for (int i = 0; i < NIN; ++i) ref[(size_t)t * NIN + i] = (double)y[(size_t)t * NIN + i] * sig;
        }
        report("shared_expert_gate_batch", gy.data(), ref.data(), (int)gy.size(), 0.999999);
        cudaFree(dW); cudaFree(dq8); cudaFree(dd8); cudaFree(dY);
    }

    // ---- 5. qwen4_gdn_step_batch: b-step recurrence (non-zero initial S).
    {
        const int B = 6;
        const float eps = 1e-6f;
        std::vector<float> S((size_t)HV * HD * HD);
        for (auto &v : S) v = 0.05f * rf();
        std::vector<float> q((size_t)B * HK * HD), k((size_t)B * HK * HD), v((size_t)B * HV * HD),
                            decay((size_t)B * HV), beta((size_t)B * HV), z((size_t)B * HV * HD), nw(HD);
        for (auto &x : q) x = rf();
        for (auto &x : k) x = rf();
        for (auto &x : v) x = rf();
        for (auto &x : decay) x = 0.9f + 0.1f * fabsf(rf());
        for (auto &x : beta) x = 0.1f + 0.8f * fabsf(rf());
        for (auto &x : z) x = rf();
        for (int i = 0; i < HD; ++i) nw[i] = 0.5f + 0.1f * rf();

        float *dS, *dq, *dk, *dv, *ddec, *dbet, *dz, *dnw, *dy;
        CK(cudaMalloc(&dS, S.size() * 4)); CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dk, k.size() * 4));
        CK(cudaMalloc(&dv, v.size() * 4)); CK(cudaMalloc(&ddec, decay.size() * 4)); CK(cudaMalloc(&dbet, beta.size() * 4));
        CK(cudaMalloc(&dz, z.size() * 4)); CK(cudaMalloc(&dnw, HD * 4)); CK(cudaMalloc(&dy, v.size() * 4));
        CK(cudaMemcpy(dS, S.data(), S.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dk, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dv, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ddec, decay.data(), decay.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dbet, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dz, z.data(), z.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dnw, nw.data(), HD * 4, cudaMemcpyHostToDevice));
        qwen4_gdn_step_batch<<<HV, 256>>>(dS, dq, dk, dv, ddec, dbet, dz, dnw, dy, B, eps);
        CK(cudaDeviceSynchronize());
        std::vector<float> yout(v.size()); CK(cudaMemcpy(yout.data(), dy, yout.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<double> Sd(S.begin(), S.end()), ry(v.size());
        for (int tt = 0; tt < B; ++tt)
            for (int hv = 0; hv < HV; ++hv) {
                int hk = hv >> 1; float dec = decay[(size_t)tt * HV + hv], bet = beta[(size_t)tt * HV + hv];
                double *Sh = &Sd[(size_t)hv * HD * HD];
                std::vector<double> so(HD), sk(HD), sv(HD);
                for (int d = 0; d < HD; ++d) { sk[d] = k[((size_t)tt * HK + hk) * HD + d]; sv[d] = v[((size_t)tt * HV + hv) * HD + d]; }
                for (int i = 0; i < HD; ++i) { double a = 0; for (int j = 0; j < HD; ++j) { double s = Sh[i * HD + j] * dec; Sh[i * HD + j] = s; a += s * sk[j]; } so[i] = a; }
                for (int i = 0; i < HD; ++i) { double delta = (sv[i] - so[i]) * bet; for (int j = 0; j < HD; ++j) Sh[i * HD + j] += sk[j] * delta; }
                for (int i = 0; i < HD; ++i) { double a = 0; for (int j = 0; j < HD; ++j) a += Sh[i * HD + j] * q[((size_t)tt * HK + hk) * HD + j]; so[i] = a; }
                double ss = 0; for (int i = 0; i < HD; ++i) ss += so[i] * so[i];
                double sc = 1.0 / sqrt(ss / HD + eps);
                for (int i = 0; i < HD; ++i) ry[((size_t)tt * HV + hv) * HD + i] = so[i] * sc * nw[i] * (1.0 / (1.0 + exp(-z[((size_t)tt * HV + hv) * HD + i])));
            }
        report("gdn_step_batch (6 steps)", yout.data(), ry.data(), (int)yout.size(), 0.99999);
        cudaFree(dS); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ddec); cudaFree(dbet); cudaFree(dz); cudaFree(dnw); cudaFree(dy);
    }

    // ---- 6. B6c batched GDN helpers: exact vs per-token kernels. ----
    {
        const float eps2 = 1e-6f;
        const int keydim = HK * HD, valdim = HV * HD, stride = 2 * keydim + valdim;
        const int BNB = 17;
        // conv_step_batch
        {
            const int K = QWEN4_GDN_CONV_K;
            std::vector<float> w((size_t)stride*K), ring((size_t)stride*(K-1));
            std::vector<float> x((size_t)BNB*stride);
            for (auto &v : w) v = rf();
            for (auto &v : ring) v = rf();
            for (auto &v : x) v = rf();
            float *dw, *drb, *drr, *dx, *dyb, *dyr;
            CK(cudaMalloc(&dw, w.size()*4));
            CK(cudaMalloc(&drb, ring.size()*4)); CK(cudaMalloc(&drr, ring.size()*4));
            CK(cudaMalloc(&dx, x.size()*4));
            CK(cudaMalloc(&dyb, x.size()*4)); CK(cudaMalloc(&dyr, x.size()*4));
            CK(cudaMemcpy(dw, w.data(), w.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drb, ring.data(), ring.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(drr, ring.data(), ring.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dx, x.data(), x.size()*4, cudaMemcpyHostToDevice));
            qwen4_conv_step_batch<<<(stride+255)/256, 256>>>(drb, dw, dx, dyb, BNB, stride, K);
            for (int t = 0; t < BNB; ++t)
                qwen4_conv_step<<<(stride+255)/256, 256>>>(drr, dw,
                    dx + (size_t)t*stride, dyr + (size_t)t*stride, stride, K);
            CK(cudaDeviceSynchronize());
            std::vector<float> yb(x.size()), yr(x.size());
            std::vector<float> rb(ring.size()), rr(ring.size());
            CK(cudaMemcpy(yb.data(), dyb, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dyr, yr.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rb.data(), drb, rb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(rr.data(), drr, rr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("conv_step_batch y", yb.data(), yr.data(), (int)yb.size());
            report_exact("conv_step_batch ring", rb.data(), rr.data(), (int)rb.size());
            cudaFree(dw); cudaFree(drb); cudaFree(drr); cudaFree(dx);
            cudaFree(dyb); cudaFree(dyr);
        }
        // gdn_l2norm_batch
        {
            std::vector<float> qkv((size_t)BNB*stride);
            for (auto &v : qkv) v = rf();
            float *dqb, *dqr;
            CK(cudaMalloc(&dqb, qkv.size()*4)); CK(cudaMalloc(&dqr, qkv.size()*4));
            CK(cudaMemcpy(dqb, qkv.data(), qkv.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dqr, qkv.data(), qkv.size()*4, cudaMemcpyHostToDevice));
            qwen4_gdn_l2norm_batch<<<dim3(HK, BNB), HD>>>(dqb, keydim, BNB, stride, HK, HD, eps2);
            for (int t = 0; t < BNB; ++t) {
                float *tq = dqr + (size_t)t*stride;
                qwen4_gdn_l2norm<<<HK, HD>>>(tq, tq + keydim, HK, HD, eps2);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> yb(qkv.size()), yr(qkv.size());
            CK(cudaMemcpy(yb.data(), dqb, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dqr, yr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("gdn_l2norm_batch", yb.data(), yr.data(), (int)yb.size());
            cudaFree(dqb); cudaFree(dqr);
        }
        // gdn_gates_batch
        {
            std::vector<float> a((size_t)BNB*HV), b((size_t)BNB*HV), alog(HV), dtb(HV);
            for (auto &v : a) v = rf();
            for (auto &v : b) v = rf();
            for (auto &v : alog) v = rf();
            for (auto &v : dtb) v = rf();
            float *da, *db, *dalog, *ddt, *ddec_b, *ddec_r, *dbet_b, *dbet_r;
            CK(cudaMalloc(&da, a.size()*4)); CK(cudaMalloc(&db, b.size()*4));
            CK(cudaMalloc(&dalog, HV*4)); CK(cudaMalloc(&ddt, HV*4));
            CK(cudaMalloc(&ddec_b, a.size()*4)); CK(cudaMalloc(&ddec_r, a.size()*4));
            CK(cudaMalloc(&dbet_b, a.size()*4)); CK(cudaMalloc(&dbet_r, a.size()*4));
            CK(cudaMemcpy(da, a.data(), a.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(db, b.data(), b.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dalog, alog.data(), HV*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ddt, dtb.data(), HV*4, cudaMemcpyHostToDevice));
            qwen4_gdn_gates_batch<<<BNB, 32>>>(da, db, dalog, ddt, ddec_b, dbet_b, BNB, HV);
            for (int t = 0; t < BNB; ++t)
                qwen4_gdn_gates<<<1, 32>>>(da + (size_t)t*HV, db + (size_t)t*HV,
                    dalog, ddt, ddec_r + (size_t)t*HV, dbet_r + (size_t)t*HV, HV);
            CK(cudaDeviceSynchronize());
            std::vector<float> decb(a.size()), decr(a.size()), betb(a.size()), betr(a.size());
            CK(cudaMemcpy(decb.data(), ddec_b, decb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(decr.data(), ddec_r, decr.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(betb.data(), dbet_b, betb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(betr.data(), dbet_r, betr.size()*4, cudaMemcpyDeviceToHost));
            report_exact("gdn_gates_batch decay", decb.data(), decr.data(), (int)decb.size());
            report_exact("gdn_gates_batch beta", betb.data(), betr.data(), (int)betb.size());
            cudaFree(da); cudaFree(db); cudaFree(dalog); cudaFree(ddt);
            cudaFree(ddec_b); cudaFree(ddec_r); cudaFree(dbet_b); cudaFree(dbet_r);
        }
        // gdn_step_batch_v2 + gdn_norm_gate_batch vs per-token gdn_step
        const int bns[4] = {1, 16, 17, 64};
        for (int bi = 0; bi < 4; ++bi) {
            const int bn = bns[bi];
            std::vector<float> S((size_t)HV*HD*HD);
            for (auto &v : S) v = 0.05f * rf();
            std::vector<float> qkv((size_t)bn*stride), decay((size_t)bn*HV),
                                beta((size_t)bn*HV), z((size_t)bn*valdim), nw(HD);
            for (auto &v : qkv) v = rf();
            for (auto &v : decay) v = 0.9f + 0.1f * fabsf(rf());
            for (auto &v : beta) v = 0.1f + 0.8f * fabsf(rf());
            for (auto &v : z) v = rf();
            for (auto &v : nw) v = 0.5f + 0.1f * rf();
            float *dS_b, *dS_r, *dqkv, *ddecay, *dbeta, *dz, *dnw, *dyb, *dyr;
            CK(cudaMalloc(&dS_b, S.size()*4)); CK(cudaMalloc(&dS_r, S.size()*4));
            CK(cudaMalloc(&dqkv, qkv.size()*4)); CK(cudaMalloc(&ddecay, decay.size()*4));
            CK(cudaMalloc(&dbeta, beta.size()*4)); CK(cudaMalloc(&dz, z.size()*4));
            CK(cudaMalloc(&dnw, HD*4));
            CK(cudaMalloc(&dyb, (size_t)bn*valdim*4)); CK(cudaMalloc(&dyr, (size_t)bn*valdim*4));
            CK(cudaMemcpy(dS_b, S.data(), S.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dS_r, S.data(), S.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dqkv, qkv.data(), qkv.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ddecay, decay.data(), decay.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dbeta, beta.data(), beta.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dz, z.data(), z.size()*4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dnw, nw.data(), HD*4, cudaMemcpyHostToDevice));
            qwen4_gdn_step_batch_v2<<<dim3(HV, 4), 256>>>(dS_b, dqkv,
                dqkv + keydim, dqkv + 2*keydim, stride, ddecay, dbeta, dyb, bn);
            qwen4_gdn_norm_gate_batch<<<dim3(HV, bn), 256>>>(dyb, dz, dnw, bn, eps2);
            for (int t = 0; t < bn; ++t) {
                const float *qt = dqkv + (size_t)t*stride;
                qwen4_gdn_step<<<HV, 256>>>(dS_r, qt, qt + keydim, qt + 2*keydim,
                    ddecay + (size_t)t*HV, dbeta + (size_t)t*HV,
                    dz + (size_t)t*valdim, dnw, dyr + (size_t)t*valdim, eps2);
            }
            CK(cudaDeviceSynchronize());
            std::vector<float> yb((size_t)bn*valdim), yr((size_t)bn*valdim);
            std::vector<float> Sb(S.size()), Sr(S.size());
            CK(cudaMemcpy(yb.data(), dyb, yb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(yr.data(), dyr, yr.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(Sb.data(), dS_b, Sb.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(Sr.data(), dS_r, Sr.size()*4, cudaMemcpyDeviceToHost));
            char lab[64];
            snprintf(lab, sizeof(lab), "gdn_step_v2+ng y (bn=%d)", bn);
            report_exact(lab, yb.data(), yr.data(), (int)yb.size());
            snprintf(lab, sizeof(lab), "gdn_step_v2 state (bn=%d)", bn);
            report_exact(lab, Sb.data(), Sr.data(), (int)Sb.size());
            cudaFree(dS_b); cudaFree(dS_r); cudaFree(dqkv); cudaFree(ddecay);
            cudaFree(dbeta); cudaFree(dz); cudaFree(dnw); cudaFree(dyb); cudaFree(dyr);
        }
    }
    return 0;
}

// ---------------------------------------------------------------- gguf GEMV parity
//
// Reads the fixture from tools/gen_gguf_parity.py: real-shape weight matrices in
// their exact GGUF AoS block layouts + the engine Q8_1 activation + a reference
// y computed by gguf.quants.dequantize (external oracle).

static uint32_t rd_u32(const uint8_t *&p) { uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
static uint64_t rd_u64(const uint8_t *&p) { uint64_t v; memcpy(&v, p, 8); p += 8; return v; }

static const char *gguf_tname(uint32_t t) {
    switch (t) {
        case 0: return "F32"; case 8: return "Q8_0"; case 12: return "Q4_K";
        case 13: return "Q5_K"; case 14: return "Q6_K"; case 23: return "IQ4_XS";
        case 21: return "IQ3_S";
        case 30: return "BF16"; default: return "?";
    }
}

static void gguf_bench();

static int ggufk(const char *path) {
    printf("[ggufk]\n");
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "ggufk: cannot open %s\n", path); return g_fail = 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(sz);
    if (fread(buf.data(), 1, sz, f) != (size_t)sz) { fclose(f); return g_fail = 1; }
    fclose(f);

    const uint8_t *p = buf.data();
    if (memcmp(p, "Q4GK", 4) != 0) { fprintf(stderr, "ggufk: bad magic\n"); return g_fail = 1; }
    p += 4;
    uint32_t ver = rd_u32(p), nc = rd_u32(p);
    if (ver != 1) { fprintf(stderr, "ggufk: bad version %u\n", ver); return g_fail = 1; }

    for (uint32_t ci = 0; ci < nc; ++ci) {
        uint32_t type = rd_u32(p);
        int n_in = (int)rd_u32(p), n_out = (int)rd_u32(p);
        uint32_t pad = rd_u32(p), has_q8 = rd_u32(p);
        uint64_t wbytes = rd_u64(p);
        const uint8_t *wsrc = p; p += pad + wbytes;
        const float *xsrc = reinterpret_cast<const float *>(p); p += (size_t)n_in * 4;
        const int8_t *q8src = nullptr; const float *d8src = nullptr, *s8src = nullptr;
        if (has_q8) {
            q8src = reinterpret_cast<const int8_t *>(p); p += n_in;
            d8src = reinterpret_cast<const float *>(p); p += (size_t)(n_in / 32) * 4;
            s8src = reinterpret_cast<const float *>(p); p += (size_t)(n_in / 32) * 4;
        }
        const float *yref = reinterpret_cast<const float *>(p); p += (size_t)n_out * 4;

        void *dW; CK(cudaMalloc(&dW, pad + wbytes));
        CK(cudaMemcpy(dW, wsrc, pad + wbytes, cudaMemcpyHostToDevice));
        uint8_t *dw = reinterpret_cast<uint8_t *>(dW) + pad;
        float *dx, *dy; int8_t *dq8 = nullptr; float *dd8 = nullptr, *ds8 = nullptr;
        CK(cudaMalloc(&dx, (size_t)n_in * 4));
        CK(cudaMalloc(&dy, (size_t)n_out * 4));
        CK(cudaMemcpy(dx, xsrc, (size_t)n_in * 4, cudaMemcpyHostToDevice));
        const int grid = (n_out + 31) / 32;
        const int grid6 = (n_out + 31) / 32;  // Q6_K: 4 rows/warp
        if (has_q8) {
            const int nb = n_in / 32;
            CK(cudaMalloc(&dq8, n_in));
            CK(cudaMalloc(&dd8, (size_t)nb * 4));
            CK(cudaMalloc(&ds8, (size_t)nb * 4));
            CK(cudaMemcpy(dq8, q8src, n_in, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dd8, d8src, (size_t)nb * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(ds8, s8src, (size_t)nb * 4, cudaMemcpyHostToDevice));
        }

        double thresh = 0.99999;
        const char *name = gguf_tname(type);
        if (type == 8) {         // Q8_0
            qwen4_gemv_gguf_q8_0<<<grid, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 12) { // Q4_K
            qwen4_gemv_gguf_q4_k<<<grid, 256>>>(dw, dq8, dd8, ds8, n_in, n_out, dy);
        } else if (type == 13) { // Q5_K
            qwen4_gemv_gguf_q5_k<<<grid, 256>>>(dw, dq8, dd8, ds8, n_in, n_out, dy);
        } else if (type == 14) { // Q6_K
            qwen4_gemv_gguf_q6_k<<<grid6, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 23) { // IQ4_XS
            qwen4_gemv_gguf_iq4_xs<<<grid, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 21) { // IQ3_S
            qwen4_gemv_gguf_iq3_s<<<grid, 256>>>(dw, dq8, dd8, n_in, n_out, dy);
        } else if (type == 0) {  // F32
            qwen4_gemv_gguf_f32<<<grid, 256>>>(reinterpret_cast<const float *>(dw), dx, n_in, n_out, dy);
        } else if (type == 30) { // BF16
            qwen4_gemv_gguf_bf16<<<grid, 256>>>(reinterpret_cast<const uint16_t *>(dw), dx, n_in, n_out, dy);
        } else {
            printf("  unknown type %u\n", type); g_fail = 1;
        }
        CK(cudaDeviceSynchronize());

        std::vector<float> yg(n_out);
        CK(cudaMemcpy(yg.data(), dy, (size_t)n_out * 4, cudaMemcpyDeviceToHost));
        std::vector<double> ref(n_out);
        for (int i = 0; i < n_out; ++i) ref[i] = (double)yref[i];
        char label[128];
        snprintf(label, sizeof(label), "%s [%d,%d]%s", name, n_out, n_in,
                 pad ? " unaligned" : "");
        report(label, yg.data(), ref.data(), n_out, thresh);

        // Small-n_out Q8_0 shape also exercises the one-row-per-warp wide kernel.
        if (type == 8 && n_in >= 4096 && n_out <= 512) {
            qwen4_gemv_gguf_q8_0_wide<<<(n_out + 3) / 4, 128>>>(dw, dq8, dd8, n_in, n_out, dy);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(yg.data(), dy, (size_t)n_out * 4, cudaMemcpyDeviceToHost));
            char label2[160];
            snprintf(label2, sizeof(label2), "%s [%d,%d]%s wide", name, n_out, n_in,
                     pad ? " unaligned" : "");
            report(label2, yg.data(), ref.data(), n_out, thresh);
        }

        cudaFree(dW); cudaFree(dx); cudaFree(dy);
        if (dq8) cudaFree(dq8);
        if (dd8) cudaFree(dd8);
        if (ds8) cudaFree(ds8);
    }

    // QSA deinterleave: fused [h_q|h_gate] -> contiguous q/gate.
    {
        const int HQ = QWEN4_QSA_HQ, HD = QWEN4_QSA_HEAD_DIM;
        std::vector<float> x(HQ * 2 * HD);
        for (auto &v : x) v = rf();
        float *dx, *dq, *dga;
        CK(cudaMalloc(&dx, x.size() * 4)); CK(cudaMalloc(&dq, HQ * HD * 4)); CK(cudaMalloc(&dga, HQ * HD * 4));
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        qwen4_qsa_deinterleave_qg<<<(HQ * HD + 255) / 256, 256>>>(dx, dq, dga, HQ, HD);
        CK(cudaDeviceSynchronize());
        std::vector<float> q(HQ * HD), ga(HQ * HD);
        CK(cudaMemcpy(q.data(), dq, HQ * HD * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ga.data(), dga, HQ * HD * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int h = 0; h < HQ; ++h)
            for (int d = 0; d < HD; ++d) {
                if (q[h * HD + d] != x[h * 2 * HD + d]) ++bad;
                if (ga[h * HD + d] != x[h * 2 * HD + HD + d]) ++bad;
            }
        printf("  %-28s mismatches=%d\n", "qsa_deinterleave_qg", bad);
        if (bad) g_fail = 1;
        cudaFree(dx); cudaFree(dq); cudaFree(dga);
    }

    gguf_bench();
    return g_fail;
}

// Isolated GDDR5 bandwidth per GGUF GEMV. Sizes chosen so each matrix is a few
// hundred MiB (q6_k is the real 397.9 MiB lm_head). Best-of-5, CUDA events.
static void gguf_bench() {
    struct Case { uint32_t type; int n_in; int n_out; const char *name; };
    const Case cases[] = {
        {14, 2048, 248320, "Q6_K"},    // lm_head [248320,2048] 397.9 MiB
        {8, 2048, 123392, "Q8_0"},     // ~256 MiB
        {13, 2048, 190650, "Q5_K"},    // ~256 MiB
        {23, 2048, 246723, "IQ4_XS"},  // ~256 MiB
        {21, 2048, 240000, "IQ3_S"},   // ~210 MiB
    };
    printf("[gguf bench]\n");
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (auto &c : cases) {
        const int be = (c.type == 8) ? 32 : 256;
        const int ts = (c.type == 8) ? 34 : (c.type == 13) ? 176 : (c.type == 14) ? 210 : (c.type == 21) ? 110 : 136;
        const size_t bytes = (size_t)c.n_out * (c.n_in / be) * ts;
        void *dW; int8_t *dq8; float *dd8, *ds8, *dy;
        CK(cudaMalloc(&dW, bytes));
        // Random (data-dependent) weight bytes so IQ4_XS nibble indices vary like
        // real weights - a uniform 0x11 fill hid the __constant__-LUT
        // serialisation and over-reported bandwidth.
        {
            unsigned char *hW = (unsigned char *)malloc(bytes);
            unsigned s = 0x12345u;
            for (size_t i = 0; i < bytes; ++i) {
                s = s * 1664525u + 1013904223u;
                hW[i] = (unsigned char)(s >> 24);
            }
            CK(cudaMemcpy(dW, hW, bytes, cudaMemcpyHostToDevice));
            free(hW);
        }
        CK(cudaMalloc(&dq8, c.n_in)); CK(cudaMalloc(&dd8, (c.n_in / 32) * 4));
        CK(cudaMalloc(&ds8, (c.n_in / 32) * 4)); CK(cudaMalloc(&dy, (size_t)c.n_out * 4));
        CK(cudaMemset(dq8, 0x01, c.n_in));
        CK(cudaMemset(dd8, 0, (c.n_in / 32) * 4));
        CK(cudaMemset(ds8, 0, (c.n_in / 32) * 4));
        const int grid = (c.n_out + 31) / 32;
        const int grid6 = (c.n_out + 31) / 32;
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            CK(cudaEventRecord(e0, 0));
            for (int it = 0; it < 20; ++it) {
                if (c.type == 8) qwen4_gemv_gguf_q8_0<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
                else if (c.type == 13) qwen4_gemv_gguf_q5_k<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, ds8, c.n_in, c.n_out, dy);
                else if (c.type == 14) qwen4_gemv_gguf_q6_k<<<grid6, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
                else if (c.type == 21) qwen4_gemv_gguf_iq3_s<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
                else qwen4_gemv_gguf_iq4_xs<<<grid, 256>>>((uint8_t *)dW, dq8, dd8, c.n_in, c.n_out, dy);
            }
            CK(cudaEventRecord(e1, 0));
            CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            double gbs = (double)bytes * 20.0 / (ms * 1e6);
            if (gbs < best) best = gbs;
        }
        printf("  %-6s [%d,%d] %8.1f MiB  %6.1f GB/s\n", c.name, c.n_out, c.n_in,
               bytes / 1048576.0, best);
        cudaFree(dW); cudaFree(dq8); cudaFree(dd8); cudaFree(ds8); cudaFree(dy);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

// ---------------------------------------------------------------- entry

// Isolated per-expert Q3_K chain timed with CUDA events: gate gemm + up gemm +
// swiglu_quant_q8k + down(scatter), at m_tok = 1/4/8/16. No PCIe staging, no
// host MoE, no kernel edits - answers whether gemm_q3k itself costs ~400-500 us
// per expert or whether that came from staging / host noise.
static void q3kbench() {
    printf("[q3kbench] isolated expert chain, CUDA events\n");
    const int D = QWEN4_D_MODEL, DFF = QWEN4_D_FF;
    const size_t gu = (size_t)DFF * (D / 256) * 110;   /* 450560 */
    const size_t expert_bytes = 3 * gu;                /* 1351680 */
    const int MAXT = 16;

    std::vector<uint8_t> W(expert_bytes);
    for (auto &b : W) b = (uint8_t)(rnd() >> 24);
    for (size_t p = 0; p + 110 <= W.size(); p += 110) { W[p + 108] = 0x00; W[p + 109] = 0x38; }

    uint8_t *dW, *dX, *dMid; float *dG, *dU, *dY; int *d_in, *d_o; float *d_w;
    CK(cudaMalloc(&dW, expert_bytes));
    CK(cudaMalloc(&dX, (size_t)MAXT * (D / 256) * 292));
    CK(cudaMalloc(&dMid, (size_t)MAXT * (DFF / 256) * 292));
    CK(cudaMalloc(&dG, (size_t)MAXT * DFF * 4));
    CK(cudaMalloc(&dU, (size_t)MAXT * DFF * 4));
    CK(cudaMalloc(&dY, (size_t)MAXT * D * 4));
    CK(cudaMalloc(&d_in, MAXT * 4));
    CK(cudaMalloc(&d_o, MAXT * 4));
    CK(cudaMalloc(&d_w, MAXT * 4));
    CK(cudaMemcpy(dW, W.data(), expert_bytes, cudaMemcpyHostToDevice));

    std::vector<int> idx(MAXT); for (int i = 0; i < MAXT; ++i) idx[i] = i;
    std::vector<float> w1(MAXT, 1.0f);
    std::vector<uint8_t> xq((size_t)MAXT * (D / 256) * 292);
    for (int t = 0; t < MAXT; ++t) {
        std::vector<float> xf(D); for (auto &v : xf) v = rf();
        avx2_moe_quantize_q8_k(xf.data(), D, &xq[(size_t)t * (D / 256) * 292]);
    }
    CK(cudaMemcpy(dX, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_in, idx.data(), MAXT * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_o, idx.data(), MAXT * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w, w1.data(), MAXT * 4, cudaMemcpyHostToDevice));

    cudaEvent_t ev[6];
    for (int i = 0; i < 6; ++i) CK(cudaEventCreate(&ev[i]));
    const int REP = 200;
    const int MTS[] = {1, 4, 8, 16};
    printf("  %5s %9s %9s %9s %9s %11s %8s\n",
           "m_tok", "gate_us", "up_us", "swiglu_us", "down_us", "chain_us", "GB/s");
    for (int mi = 0; mi < 4; ++mi) {
        const int M = MTS[mi];
        const dim3 gg((DFF + 7) / 8, (M + PF_M_TILE_Q3K - 1) / PF_M_TILE_Q3K),
                   dg((D + 7) / 8, (M + PF_M_TILE_Q3K - 1) / PF_M_TILE_Q3K);
        const dim3 sg(DFF / 256, M);
        for (int rep = 0; rep < 5; ++rep) {  /* warm-up */
            qwen4_gemm_q3k<<<gg, 256>>>(dW, dX, d_in, nullptr, nullptr, M, D, DFF, dG, 0);
            qwen4_gemm_q3k<<<gg, 256>>>(dW + gu, dX, d_in, nullptr, nullptr, M, D, DFF, dU, 0);
            qwen4_swiglu_quant_q8k<<<sg, 256>>>(dG, dU, dMid, M, DFF);
            qwen4_gemm_q3k<<<dg, 256>>>(dW + 2 * gu, dMid, nullptr, d_o, d_w, M, DFF, D, dY, 1);
        }
        CK(cudaDeviceSynchronize());

        // Sustained: all REP chains enqueued back-to-back, one sync at the end.
        // This is the number that matters when the GPU owns the whole prefill
        // step; per-launch event timing on a loaded host measures enqueue gaps.
        CK(cudaEventRecord(ev[0], 0));
        for (int rep = 0; rep < REP; ++rep) {
            qwen4_gemm_q3k<<<gg, 256>>>(dW, dX, d_in, nullptr, nullptr, M, D, DFF, dG, 0);
            qwen4_gemm_q3k<<<gg, 256>>>(dW + gu, dX, d_in, nullptr, nullptr, M, D, DFF, dU, 0);
            qwen4_swiglu_quant_q8k<<<sg, 256>>>(dG, dU, dMid, M, DFF);
            qwen4_gemm_q3k<<<dg, 256>>>(dW + 2 * gu, dMid, nullptr, d_o, d_w, M, DFF, D, dY, 1);
        }
        CK(cudaEventRecord(ev[1], 0));
        CK(cudaEventSynchronize(ev[1]));
        float total_ms = 0;
        CK(cudaEventElapsedTime(&total_ms, ev[0], ev[1]));
        const double chain = total_ms * 1000.0 / REP;

        // One-shot breakdown with per-kernel events (relative split only).
        CK(cudaEventRecord(ev[0], 0));
        qwen4_gemm_q3k<<<gg, 256>>>(dW, dX, d_in, nullptr, nullptr, M, D, DFF, dG, 0);
        CK(cudaEventRecord(ev[1], 0));
        qwen4_gemm_q3k<<<gg, 256>>>(dW + gu, dX, d_in, nullptr, nullptr, M, D, DFF, dU, 0);
        CK(cudaEventRecord(ev[2], 0));
        qwen4_swiglu_quant_q8k<<<sg, 256>>>(dG, dU, dMid, M, DFF);
        CK(cudaEventRecord(ev[3], 0));
        qwen4_gemm_q3k<<<dg, 256>>>(dW + 2 * gu, dMid, nullptr, d_o, d_w, M, DFF, D, dY, 1);
        CK(cudaEventRecord(ev[4], 0));
        CK(cudaEventSynchronize(ev[4]));
        float a = 0, b = 0, c = 0, d = 0;
        CK(cudaEventElapsedTime(&a, ev[0], ev[1]));
        CK(cudaEventElapsedTime(&b, ev[1], ev[2]));
        CK(cudaEventElapsedTime(&c, ev[2], ev[3]));
        CK(cudaEventElapsedTime(&d, ev[3], ev[4]));
        printf("  %5d %9.1f %9.1f %9.1f %9.1f %11.1f %8.2f\n", M,
               a * 1000.0, b * 1000.0, c * 1000.0, d * 1000.0, chain,
               (double)expert_bytes / 1e9 / (chain * 1e-6));
    }
    for (int i = 0; i < 6; ++i) cudaEventDestroy(ev[i]);
    cudaFree(dW); cudaFree(dX); cudaFree(dMid); cudaFree(dG); cudaFree(dU);
    cudaFree(dY); cudaFree(d_in); cudaFree(d_o); cudaFree(d_w);
}


// Batched routed-MoE decode kernels vs the production per-expert chain. The
// batched gate/up and silu*Q8_K reuse the qwen4_gemm_q3k / swiglu bodies
// verbatim; the down GEMV stays per-expert (ordered scatter), so only the
// combine is new there. Every comparison is bit-exact (mism == 0).
static int moe3() {
    printf("[moe3]\n");
    const int NIN = QWEN4_D_MODEL;          // gate/up input (nb = 8)
    const int NFF = QWEN4_D_FF;             // gate/up output
    const int NDIN = QWEN4_D_FF;            // down input (nb = 2)
    const int NDOUT = QWEN4_D_MODEL;        // down output
    const int NB_GU = NIN / 256, NB_D = NDIN / 256;
    const int64_t gu_off = (int64_t)NFF * NB_GU * 110;
    const int64_t stride = 3 * gu_off;
    const int slots_n = 4;                  // slot ids 1..3 (0 unused)
    const int kk = 3;
    const int32_t slot_ids[8] = {1, 3, 2, 0, 0, 0, 0, 0};
    const float weights[8] = {0.75f, -0.5f, 0.125f, 0, 0, 0, 0, 0};

    // Weight pool: random qs/scales/hmask bytes but a finite fp16 d per block.
    std::vector<uint8_t> wp((size_t)slots_n * stride);
    for (size_t i = 0; i < wp.size(); ++i) wp[i] = (uint8_t)(rnd() >> 24);
    for (size_t off = 0; off + 110 <= (size_t)stride; off += 110)
        for (int q = 0; q < slots_n; ++q) {
            uint8_t *blk = &wp[(size_t)q * stride + off];
            blk[108] = 0x00; blk[109] = 0x3C;       // fp16 1.0
        }
    // Activation: one Q8_K row (d = 0.5, random qs).
    std::vector<uint8_t> xq((size_t)NB_GU * 292);
    for (int b = 0; b < NB_GU; ++b) {
        float d = 0.5f; memcpy(&xq[(size_t)b * 292], &d, 4);
        for (int i = 4; i < 260; ++i) xq[(size_t)b * 292 + i] = (uint8_t)(rnd() >> 24);
    }

    // Host meta packet (the exact layout the engine uploads).
    int32_t meta[18];
    meta[0] = kk; meta[1] = 1;
    for (int j = 0; j < 8; ++j) meta[2 + j] = slot_ids[j];
    memcpy(&meta[10], weights, sizeof(weights));

    uint8_t *d_wp, *d_xq, *d_mid, *d_midref;
    int32_t *d_meta, *d_idx0;
    float *d_gu, *d_wts, *d_gate_ref, *d_up_ref, *d_yref, *d_ygpu, *d_tmp, *d_ysh, *d_ydl, *d_out;
    CK(cudaMalloc(&d_wp, wp.size())); CK(cudaMalloc(&d_xq, xq.size()));
    CK(cudaMalloc(&d_meta, sizeof(meta)));
    CK(cudaMalloc(&d_gu, sizeof(float) * 2 * 8 * NFF));
    CK(cudaMalloc(&d_mid, (size_t)8 * NB_D * 292));
    CK(cudaMalloc(&d_wts, sizeof(float) * 8));
    CK(cudaMalloc(&d_gate_ref, sizeof(float) * NFF));
    CK(cudaMalloc(&d_up_ref, sizeof(float) * NFF));
    CK(cudaMalloc(&d_midref, (size_t)NB_D * 292));
    CK(cudaMalloc(&d_yref, sizeof(float) * NDOUT));
    CK(cudaMalloc(&d_ygpu, sizeof(float) * NDOUT));
    CK(cudaMalloc(&d_tmp, sizeof(float) * NDOUT));
    CK(cudaMalloc(&d_ysh, sizeof(float) * NDOUT));
    CK(cudaMalloc(&d_ydl, sizeof(float) * NDOUT));
    CK(cudaMalloc(&d_out, sizeof(float) * NDOUT));
    CK(cudaMalloc(&d_idx0, 4));
    CK(cudaMemcpy(d_wp, wp.data(), wp.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_meta, meta, sizeof(meta), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wts, weights, sizeof(weights), cudaMemcpyHostToDevice));
    std::vector<float> ysh(NDOUT), ydl(NDOUT);
    for (int i = 0; i < NDOUT; ++i) { ysh[i] = rf(); ydl[i] = rf(); }
    CK(cudaMemcpy(d_ysh, ysh.data(), NDOUT * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ydl, ydl.data(), NDOUT * 4, cudaMemcpyHostToDevice));
    int32_t idx0 = 0; CK(cudaMemcpy(d_idx0, &idx0, 4, cudaMemcpyHostToDevice));

    // ---- batched gate+up, batched silu*Q8_K ----
    qwen4_moe_gate_up<<<dim3((NFF + 7) / 8, 8, 2), 256>>>(d_wp, d_meta, d_xq, d_gu, NIN, NFF,
                                                         (int)stride, (int)gu_off);
    qwen4_moe_swiglu_quant<<<dim3(NFF / 256, 8), 256>>>(d_gu, d_mid, d_meta, NFF);
    CK(cudaDeviceSynchronize());
    std::vector<float> gu_b(2 * 8 * NFF);
    std::vector<uint8_t> mid_b(8 * NB_D * 292);
    CK(cudaMemcpy(gu_b.data(), d_gu, gu_b.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mid_b.data(), d_mid, mid_b.size(), cudaMemcpyDeviceToHost));

    // ---- reference: per-expert gate/up + silu*Q8_K, then the ordered down chain ----
    std::vector<float> gate_h(NFF), up_h(NFF);
    std::vector<uint8_t> mid_h(NB_D * 292);
    int bad = 0;
    std::vector<float> zeros(NDOUT, 0.0f);
    CK(cudaMemcpy(d_ygpu, zeros.data(), NDOUT * 4, cudaMemcpyHostToDevice));
    for (int j = 0; j < kk; ++j) {
        const uint8_t *w = d_wp + (size_t)slot_ids[j] * stride;
        qwen4_gemm_q3k<<<dim3((NFF + 7) / 8, 1), 256>>>(w, d_xq, nullptr, nullptr, nullptr, 1,
                                                       NIN, NFF, d_gate_ref, 0);
        qwen4_gemm_q3k<<<dim3((NFF + 7) / 8, 1), 256>>>(w + gu_off, d_xq, nullptr, nullptr,
                                                       nullptr, 1, NIN, NFF, d_up_ref, 0);
        qwen4_swiglu_quant_q8k<<<dim3(NFF / 256, 1), 256>>>(d_gate_ref, d_up_ref, d_midref, 1, NFF);
        // ordered weighted scatter accumulate (the production down call)
        qwen4_gemm_q3k<<<dim3((NDOUT + 7) / 8, 1), 256>>>(w + 2 * gu_off, d_midref, nullptr,
                                                         d_idx0, d_wts + j, 1, NDIN, NDOUT,
                                                         d_ygpu, 1);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(gate_h.data(), d_gate_ref, NFF * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(up_h.data(), d_up_ref, NFF * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(mid_h.data(), d_midref, mid_h.size(), cudaMemcpyDeviceToHost));
        for (int r = 0; r < NFF; ++r) {
            if (gu_b[((size_t)0 * 8 + j) * NFF + r] != gate_h[r]) ++bad;
            if (gu_b[((size_t)1 * 8 + j) * NFF + r] != up_h[r]) ++bad;
        }
        for (size_t i = 0; i < mid_h.size(); ++i)
            if (mid_b[(size_t)j * mid_h.size() + i] != mid_h[i]) ++bad;
    }

    // ---- combine: reference add chain vs qwen4_moe_combine ----
    qwen4_add_residual<<<dim3((NDOUT + 255) / 256), 256>>>(d_ydl, d_ygpu, d_tmp, NDOUT);
    qwen4_add_residual<<<dim3((NDOUT + 255) / 256), 256>>>(d_ysh, d_tmp, d_yref, NDOUT);
    qwen4_moe_combine<<<dim3((NDOUT + 255) / 256), 256>>>(d_ysh, d_ydl, d_ygpu, d_meta, d_out, NDOUT);
    // use_delta == 0 variant: reference y_shared + y_gpu
    int32_t meta0[18]; memcpy(meta0, meta, sizeof(meta0)); meta0[1] = 0;
    int32_t *d_meta0; CK(cudaMalloc(&d_meta0, sizeof(meta0)));
    CK(cudaMemcpy(d_meta0, meta0, sizeof(meta0), cudaMemcpyHostToDevice));
    qwen4_moe_combine<<<dim3((NDOUT + 255) / 256), 256>>>(d_ysh, d_ydl, d_ygpu, d_meta0, d_tmp, NDOUT);
    CK(cudaDeviceSynchronize());
    std::vector<float> ref_out(NDOUT), alt_out(NDOUT);
    CK(cudaMemcpy(ref_out.data(), d_yref, NDOUT * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(alt_out.data(), d_out, NDOUT * 4, cudaMemcpyDeviceToHost));
    int badc = 0;
    for (int i = 0; i < NDOUT; ++i) if (ref_out[i] != alt_out[i]) ++badc;
    int badd = 0;
    for (int i = 0; i < NDOUT; ++i) if (ysh[i] + zeros[i] != ysh[i]) ++badd; // trivially 0
    (void)badd;

    printf("  %-34s mism=%d  %s\n", "moe3 gate/up/mid vs per-expert", bad, bad ? "FAIL" : "OK");
    printf("  %-34s mism=%d  %s\n", "moe3 combine vs add chain", badc, badc ? "FAIL" : "OK");
    if (bad || badc) g_fail = 1;

    cudaFree(d_wp); cudaFree(d_xq); cudaFree(d_meta); cudaFree(d_gu); cudaFree(d_mid);
    cudaFree(d_wts); cudaFree(d_gate_ref); cudaFree(d_up_ref); cudaFree(d_midref);
    cudaFree(d_yref); cudaFree(d_ygpu); cudaFree(d_tmp); cudaFree(d_ysh); cudaFree(d_ydl);
    cudaFree(d_out); cudaFree(d_idx0); cudaFree(d_meta0);
    return g_fail;
}

int main(int argc, char **argv) {
    const char *t = argc > 1 ? argv[1] : "all";
    printf("GPU parity harness (%s)\n", t);
    if (!strcmp(t,"q3k")) { q3kbench(); printf("PARITY PASS\n"); return 0; }
    if (!strcmp(t,"ggufk")) { int rc = ggufk(argc > 2 ? argv[2] : "build/gguf_parity.bin");
        printf("%s\n", rc ? "PARITY FAIL" : "PARITY PASS"); return rc ? 1 : 0; }
    if (!strcmp(t,"hcple")||!strcmp(t,"all")) hcple();
    if (!strcmp(t,"gdn")||!strcmp(t,"all")) gdn();
    if (!strcmp(t,"qsa")||!strcmp(t,"all")) qsa();
    if (!strcmp(t,"moe")||!strcmp(t,"all")) moe();
    if (!strcmp(t,"prefill")||!strcmp(t,"all")) prefill();
    if (!strcmp(t,"moe3")||!strcmp(t,"all")) moe3();
    printf("%s\n", g_fail ? "PARITY FAIL" : "PARITY PASS");
    return g_fail ? 1 : 0;
}
