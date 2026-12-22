// cuda_bind_d_cpu.v — the CPU backend, selected with `v -d cpu`.
//
// csrc/cpu/ implements the same driver symbols over host memory, with AVX2
// versions of the kernels the GGUF runtime launches. No NVIDIA software is
// needed to build or run it. The .q4e path's kernels are not ported: they
// resolve, but launching one fails with CUDA_ERROR_NOT_SUPPORTED (801).

module main

#flag -I@VMODROOT/../csrc/cpu
#include <cuda.h>

#flag @VMODROOT/cuda_cpu.o
#flag @VMODROOT/pool_cpu.o
#flag @VMODROOT/kernels_cpu.o
#flag -lm

const backend_name = 'cpu'
const default_expert_threads = 32
const default_pin_mb = 0 // "VRAM" is host memory here, so pinning only copies

fn kernel_image() voidptr {
	return voidptr(0)
}

// Launch one ported kernel end to end, so a bad dispatch table fails here.
fn selftest_kernel_image() bool {
	run_cpu_smoke() or {
		println('FAIL: cpu backend: ${err}')
		return false
	}
	println('cpu kernels: ok')
	return true
}

fn run_cpu_smoke() ! {
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	n := 40
	a := drv.mem_alloc(u64(n) * 4)!
	b := drv.mem_alloc(u64(n) * 4)!
	unsafe {
		for i in 0 .. n {
			(&f32(voidptr(a)))[i] = f32(i)
			(&f32(voidptr(b)))[i] = 0.5
		}
	}
	kt.qwen4_add_residual(&drv, 1, 1, 1, 256, 1, 1, 0, voidptr(0), a, b, a, i32(n))!
	for i in 0 .. n {
		got := unsafe { (&f32(voidptr(a)))[i] }
		if got != f32(i) + 0.5 {
			return error('add_residual[${i}] = ${got}')
		}
	}
	drv.mem_free(a)
	drv.mem_free(b)
}
