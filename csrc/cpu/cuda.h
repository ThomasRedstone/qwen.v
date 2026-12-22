/* Stand-in for NVIDIA's <cuda.h>, used only by the CPU build (`v -d cpu`).
 *
 * Declares exactly the driver entry points src/cuda_drv.v binds. They are
 * implemented in cuda_cpu.c, where "device memory" is host memory and a kernel
 * launch is a synchronous C call. Nothing here talks to a GPU.
 */
#ifndef QWEN4_CPU_CUDA_H
#define QWEN4_CPU_CUDA_H

#include <stddef.h>
#include <stdint.h>

#define QW4_CPU_BACKEND 1

int cuInit(unsigned flags);
int cuDeviceGet(int *dev, int ordinal);
int cuDeviceGetAttribute(int *value, int attrib, int dev);
int cuDevicePrimaryCtxRetain(void **ctx, int dev);
int cuCtxSetCurrent(void *ctx);

int cuMemGetInfo_v2(uint64_t *free_bytes, uint64_t *total_bytes);
int cuMemAlloc_v2(uint64_t *dptr, uint64_t bytes);
int cuMemFree_v2(uint64_t dptr);
int cuMemcpyHtoD_v2(uint64_t dst, const void *src, uint64_t n);
int cuMemcpyDtoH_v2(void *dst, uint64_t src, uint64_t n);
int cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, uint64_t n, void *stream);
int cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, uint64_t n, void *stream);
int cuMemHostAlloc(void **p, uint64_t bytes, unsigned flags);
int cuMemFreeHost(void *p);
int cuMemHostGetDevicePointer_v2(uint64_t *dptr, void *p, unsigned flags);

int cuModuleLoadData(void **mod, const void *image);
int cuModuleGetFunction(void **fn, void *mod, const char *name);
int cuLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                   unsigned by, unsigned bz, unsigned smem, void *stream,
                   void **args, void **extra);

int cuStreamCreate(void **stream, unsigned flags);
int cuStreamSynchronize(void *stream);
int cuStreamWaitEvent(void *stream, void *ev, unsigned flags);
int cuEventCreate(void **ev, unsigned flags);
int cuEventRecord(void *ev, void *stream);
int cuEventSynchronize(void *ev);

#endif
