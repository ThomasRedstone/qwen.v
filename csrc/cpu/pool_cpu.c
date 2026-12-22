/* Fork-join pool for the dense CPU kernels.
 *
 * One launcher thread at a time publishes a job and takes part in it. Work is
 * claimed in chunks from a shared counter, so one descheduled core does not
 * hold up a whole static slice. Idle workers spin briefly (a token is ~1,500
 * back-to-back launches), then sleep on a futex so an idle server costs nothing.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "kernels_cpu.h"

#define MAX_T 128
#define SPIN_NS 2000000ull /* covers the routed-expert phase between launches */

static int g_nt = 1; /* workers + the launching thread */
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_launch = PTHREAD_MUTEX_INITIALIZER;

/* seq << 8 | participants. Packed so a worker that is not needed for a job can
 * tell from one load, without touching job fields the launcher may be rewriting. */
static _Alignas(64) atomic_uint g_word;
static _Alignas(64) atomic_int g_next;
static _Alignas(64) atomic_int g_done;
static _Alignas(64) atomic_int g_sleepers;
static struct { cpu_range_fn fn; void *ctx; int n, chunk; } g_job;

static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

static void run_chunks(void) {
    for (;;) {
        const int a = atomic_fetch_add_explicit(&g_next, g_job.chunk, memory_order_relaxed);
        if (a >= g_job.n) return;
        const int b = a + g_job.chunk;
        g_job.fn(g_job.ctx, a, b < g_job.n ? b : g_job.n);
    }
}

static unsigned wait_change(unsigned seen) {
    unsigned w;
    uint64_t t0 = 0;
    for (unsigned i = 1;; i++) {
        w = atomic_load_explicit(&g_word, memory_order_acquire);
        if (w != seen) return w;
        _mm_pause();
        if (i & 255) continue;
        const uint64_t t = now_ns();
        if (!t0) t0 = t;
        else if (t - t0 > SPIN_NS) break;
    }
    /* seq_cst on both sides: either the launcher sees the sleeper, or the
     * futex call sees the new word and returns at once. */
    atomic_fetch_add(&g_sleepers, 1);
    while ((w = atomic_load(&g_word)) == seen)
        syscall(SYS_futex, &g_word, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
    atomic_fetch_sub(&g_sleepers, 1);
    return w;
}

static void *worker(void *arg) {
    const unsigned tid = (unsigned)(uintptr_t)arg; /* 1.. */
    unsigned seen = 0;
    for (;;) {
        seen = wait_change(seen);
        if (tid >= (seen & 255)) continue;
        run_chunks();
        atomic_fetch_add_explicit(&g_done, 1, memory_order_release);
    }
    return NULL;
}

static void start(void) {
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    const char *e = getenv("QWEN4_CPU_THREADS");
    long n = e ? atol(e) : 0;
    if (n <= 0) n = cpus / 2 < 32 ? cpus / 2 : 32;
    if (n < 1) n = 1;
    if (n > MAX_T) n = MAX_T;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    int made = 1;
    for (; made < n; made++) {
        pthread_t t;
        if (pthread_create(&t, &at, worker, (void *)(uintptr_t)made)) break;
    }
    pthread_attr_destroy(&at);
    g_nt = made; /* fewer threads than asked for is slower, not wrong */
}

int cpu_pool_start(void) { return pthread_once(&g_once, start); }
int cpu_pool_threads(void) { return g_nt; }

void cpu_parallel(int n, int max_threads, cpu_range_fn fn, void *ctx) {
    if (n <= 0) return;
    int nt = g_nt < max_threads ? g_nt : max_threads;
    if (nt > n) nt = n;
    if (nt <= 1) {
        fn(ctx, 0, n);
        return;
    }
    pthread_mutex_lock(&g_launch);
    g_job.fn = fn;
    g_job.ctx = ctx;
    g_job.n = n;
    g_job.chunk = n / (nt * 4) > 0 ? n / (nt * 4) : 1;
    atomic_store_explicit(&g_next, 0, memory_order_relaxed);
    atomic_store_explicit(&g_done, 0, memory_order_relaxed);
    const unsigned seq = (atomic_load_explicit(&g_word, memory_order_relaxed) >> 8) + 1;
    atomic_store(&g_word, seq << 8 | (unsigned)nt);
    if (atomic_load(&g_sleepers) > 0)
        syscall(SYS_futex, &g_word, FUTEX_WAKE_PRIVATE, MAX_T, NULL, NULL, 0);
    run_chunks();
    for (unsigned i = 1; atomic_load_explicit(&g_done, memory_order_acquire) < nt - 1; i++) {
        _mm_pause();
        if (!(i & 8191)) sched_yield();
    }
    pthread_mutex_unlock(&g_launch);
}
