/* CPU stand-in for the CUDA driver calls in src/cuda_drv.v.
 *
 * "Device" pointers are ordinary host addresses, streams and events are inert,
 * and cuLaunchKernel runs the matching function from kernels_cpu.c before it
 * returns. That ordering is a legal schedule of the asynchronous program, so
 * the V runtime needs no changes to its launch code.
 *
 * Environment:
 *   QWEN4_CPU_THREADS  worker count for the dense kernels (default: half the
 *                      online CPUs, at most 32)
 *   QWEN4_CPU_MEM_MB   memory reported as free "VRAM" (default 8192)
 *   QWEN4_CPU_PROF=1   per-kernel time on stderr at exit
 */
#define _GNU_SOURCE
#include "cuda.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "kernels_cpu.h"

enum { OK = 0, E_INVALID = 1, E_NOMEM = 2, E_NOT_FOUND = 500, E_NOT_SUPPORTED = 801 };

/* -------------------------------------------------------- kernel dispatch */

typedef struct {
    const char *name;
    void (*call)(void **a); /* NULL: prototype exists, no CPU version */
} kernel_entry;

#include "dispatch.inc" /* generated from csrc/api.h: k_table[], K_COUNT */

static uint64_t g_ns[K_COUNT], g_calls[K_COUNT];
static int g_prof;

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void prof_dump(void) {
    for (int i = 0; i < K_COUNT; i++)
        if (g_calls[i])
            fprintf(stderr, "cpu-prof %-32s calls %8llu  total %9.2f ms  avg %8.2f us\n",
                    k_table[i].name, (unsigned long long)g_calls[i], g_ns[i] / 1e6,
                    g_ns[i] / 1e3 / g_calls[i]);
}

/* ----------------------------------------------------------------- device */

int cuInit(unsigned flags) {
    (void)flags;
    const char *p = getenv("QWEN4_CPU_PROF");
    if (p && *p && *p != '0' && !g_prof) {
        g_prof = 1;
        atexit(prof_dump);
    }
    return OK;
}
int cuDeviceGet(int *dev, int ordinal) { *dev = 0; return ordinal == 0 ? OK : 101; }
int cuDeviceGetAttribute(int *value, int attrib, int dev) {
    (void)attrib; (void)dev;
    *value = 0;
    return OK;
}
int cuDevicePrimaryCtxRetain(void **ctx, int dev) {
    static int token;
    (void)dev;
    *ctx = &token;
    return cpu_pool_start() == 0 ? OK : 304;
}
int cuCtxSetCurrent(void *ctx) { (void)ctx; return OK; }

/* ----------------------------------------------------------------- memory */

/* cuMemFree_v2 gets no size, so remember it. Allocations are few and long
 * lived (arenas and scratch), never per token. */
#define MAX_ALLOCS 4096
static struct { uint64_t p, n; } g_alloc[MAX_ALLOCS];
static uint64_t g_used;
static pthread_mutex_t g_alloc_mu = PTHREAD_MUTEX_INITIALIZER;

static uint64_t mem_total(void) {
    const char *e = getenv("QWEN4_CPU_MEM_MB");
    const long mb = e ? atol(e) : 0;
    return (uint64_t)(mb > 0 ? mb : 8192) << 20;
}

int cuMemGetInfo_v2(uint64_t *free_bytes, uint64_t *total_bytes) {
    const uint64_t total = mem_total();
    pthread_mutex_lock(&g_alloc_mu);
    *free_bytes = total > g_used ? total - g_used : 0;
    pthread_mutex_unlock(&g_alloc_mu);
    *total_bytes = total;
    return OK;
}

int cuMemAlloc_v2(uint64_t *dptr, uint64_t bytes) {
    if (!bytes) return E_INVALID;
    const uint64_t huge = 2u << 20;
    const uint64_t align = bytes >= huge ? huge : 4096;
    const uint64_t n = (bytes + align - 1) & ~(align - 1);
    int rc = E_NOMEM;
    pthread_mutex_lock(&g_alloc_mu);
    if (g_used + n <= mem_total()) {
        for (int i = 0; i < MAX_ALLOCS; i++) {
            if (g_alloc[i].p) continue;
            void *p = NULL;
            if (posix_memalign(&p, align, n)) break;
            if (align == huge) madvise(p, n, MADV_HUGEPAGE);
            g_alloc[i].p = (uint64_t)(uintptr_t)p;
            g_alloc[i].n = n;
            g_used += n;
            *dptr = g_alloc[i].p;
            rc = OK;
            break;
        }
    }
    pthread_mutex_unlock(&g_alloc_mu);
    return rc;
}

int cuMemFree_v2(uint64_t dptr) {
    int rc = E_INVALID;
    pthread_mutex_lock(&g_alloc_mu);
    for (int i = 0; dptr && i < MAX_ALLOCS; i++) {
        if (g_alloc[i].p != dptr) continue;
        free((void *)(uintptr_t)dptr);
        g_used -= g_alloc[i].n;
        g_alloc[i].p = g_alloc[i].n = 0;
        rc = OK;
        break;
    }
    pthread_mutex_unlock(&g_alloc_mu);
    return rc;
}

int cuMemcpyHtoD_v2(uint64_t dst, const void *src, uint64_t n) {
    memmove((void *)(uintptr_t)dst, src, n);
    return OK;
}
int cuMemcpyDtoH_v2(void *dst, uint64_t src, uint64_t n) {
    memmove(dst, (const void *)(uintptr_t)src, n);
    return OK;
}
int cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, uint64_t n, void *stream) {
    (void)stream;
    return cuMemcpyHtoD_v2(dst, src, n);
}
int cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, uint64_t n, void *stream) {
    (void)stream;
    return cuMemcpyDtoH_v2(dst, src, n);
}
int cuMemHostAlloc(void **p, uint64_t bytes, unsigned flags) {
    (void)flags;
    return bytes && !posix_memalign(p, 4096, (bytes + 4095) & ~4095ull) ? OK : E_NOMEM;
}
int cuMemFreeHost(void *p) { free(p); return OK; }
int cuMemHostGetDevicePointer_v2(uint64_t *dptr, void *p, unsigned flags) {
    (void)flags;
    *dptr = (uint64_t)(uintptr_t)p;
    return OK;
}

/* ---------------------------------------------------------------- modules */

int cuModuleLoadData(void **mod, const void *image) {
    (void)image;
    *mod = (void *)k_table;
    return OK;
}

int cuModuleGetFunction(void **fn, void *mod, const char *name) {
    (void)mod;
    for (int i = 0; i < K_COUNT; i++)
        if (!strcmp(k_table[i].name, name)) {
            *fn = (void *)&k_table[i];
            return OK;
        }
    return E_NOT_FOUND;
}

int cuLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                   unsigned by, unsigned bz, unsigned smem, void *stream,
                   void **args, void **extra) {
    (void)gx; (void)gy; (void)gz; (void)bx; (void)by; (void)bz;
    (void)smem; (void)stream; (void)extra;
    const kernel_entry *k = (const kernel_entry *)fn;
    if (!k) return E_INVALID;
    if (!k->call) {
        fprintf(stderr, "cpu backend: kernel %s has no CPU version (only the GGUF path is ported)\n",
                k->name);
        return E_NOT_SUPPORTED;
    }
    if (!g_prof) {
        k->call(args);
        return OK;
    }
    const uint64_t t0 = now_ns();
    k->call(args);
    const size_t i = (size_t)(k - k_table);
    g_ns[i] += now_ns() - t0;
    g_calls[i]++;
    return OK;
}

/* Launches complete before they return, so there is never anything to wait on. */
static int g_token;
int cuStreamCreate(void **stream, unsigned flags) { (void)flags; *stream = &g_token; return OK; }
int cuStreamSynchronize(void *stream) { (void)stream; return OK; }
int cuStreamWaitEvent(void *stream, void *ev, unsigned flags) {
    (void)stream; (void)ev; (void)flags;
    return OK;
}
int cuEventCreate(void **ev, unsigned flags) { (void)flags; *ev = &g_token; return OK; }
int cuEventRecord(void *ev, void *stream) { (void)ev; (void)stream; return OK; }
int cuEventSynchronize(void *ev) { (void)ev; return OK; }
