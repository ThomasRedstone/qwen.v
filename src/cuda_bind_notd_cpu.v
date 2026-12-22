// cuda_bind_notd_cpu.v — the NVIDIA backend: real libcuda, embedded kernels.
// Its CPU twin is cuda_bind_d_cpu.v; `v -d cpu` selects that one instead.

module main

#include <cuda.h>

#flag -lcuda

const backend_name = 'cubin'
const default_expert_threads = 6
const default_pin_mb = -1 // auto-size from free VRAM (0 disables for A/B)

const cubin_blob = $embed_file('qwen4_sm61.cubin')
const ptx_blob = $embed_file('qwen4_sm61.ptx')

fn kernel_image() voidptr {
	return unsafe { voidptr(cubin_blob.data()) }
}

fn selftest_kernel_image() bool {
	mut ok := true
	cb := cubin_blob.to_bytes()
	pt := ptx_blob.to_bytes().bytestr()
	println('embedded cubin: ${cb.len} bytes')
	println('embedded ptx:   ${pt.len} bytes')

	if cb.len < 1024 {
		println('FAIL: cubin too small')
		ok = false
	} else if cb[0] != 0x7f || cb[1] != 0x45 || cb[2] != 0x4c || cb[3] != 0x46 {
		println('FAIL: cubin is not an ELF image')
		ok = false
	}
	if pt.len < 1024 || !pt.contains('.version') {
		println('FAIL: ptx blob does not look like PTX')
		ok = false
	}
	if !pt.contains('dp4a') {
		println('FAIL: ptx does not use dp4a')
		ok = false
	}
	return ok
}
