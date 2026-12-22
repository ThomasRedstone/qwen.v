#ifndef QWEN4_KERNELS_CPU_H
#define QWEN4_KERNELS_CPU_H

#include <stdint.h>

#include "../moe_packet.cuh"
#include "../qwen4_dims.cuh"

/* Runs fn over [0, n) in chunks on at most max_threads threads. */
typedef void (*cpu_range_fn)(void *ctx, int begin, int end);
int cpu_pool_start(void);
int cpu_pool_threads(void);
void cpu_parallel(int n, int max_threads, cpu_range_fn fn, void *ctx);

#include "protos.inc" /* generated from csrc/api.h */

#endif
