// gguf_model.v — GgufModel: the (d_ptr, n_in, n_out, gtype) dispatch table and
// the Arena-v2 streaming loader for the zero-copy IQ3_XXS path.
//
// This is additive: it never touches the `.q4e` arena.v/model.v hot paths or the
// 24-symbol libcuda surface. GPU tensors are streamed into one slab with
// POSIX_FADV_DONTNEED per chunk; host tensors (token_embd BF16, the routed
// `_exps.`) are mmap'd read-only; `blk.40.*` (MTP) is skipped.
module main

import math
import os
import prefix

pub enum GgmlType {
	f32
	f16
	bf16
	q4_0
	q8_0
	q4_k
	q5_k
	q6_k
	iq1_m
	iq2_xxs
	iq2_xs
	iq2_s
	iq3_xxs
	iq3_s
	iq4_xs
	unknown
}

pub fn ggml_type_of(id u32) GgmlType {
	return match id {
		0 { .f32 }
		1 { .f16 }
		2 { .q4_0 }
		8 { .q8_0 }
		12 { .q4_k }
		13 { .q5_k }
		14 { .q6_k }
		16 { .iq2_xxs }
		17 { .iq2_xs }
		18 { .iq3_xxs }
		21 { .iq3_s }
		22 { .iq2_s }
		23 { .iq4_xs }
		29 { .iq1_m }
		30 { .bf16 }
		else { .unknown }
	}
}

pub fn (t GgmlType) id() u32 {
	return match t {
		.f32 { 0 } .f16 { 1 } .q4_0 { 2 } .q8_0 { 8 } .q4_k { 12 } .q5_k { 13 }
		.q6_k { 14 } .iq2_xxs { 16 } .iq2_xs { 17 } .iq3_xxs { 18 } .iq3_s { 21 }
		.iq2_s { 22 } .iq4_xs { 23 } .iq1_m { 29 } .bf16 { 30 } .unknown { 0xffffffff }
	}
}

// The 7 GPU core types (see Phase 0). Routed-expert IQ types are CPU-only in v1.
pub fn (t GgmlType) is_gpu() bool {
	return match t {
		.f32, .bf16, .q8_0, .q4_k, .q5_k, .q6_k, .iq4_xs, .iq3_s { true }
		else { false }
	}
}

pub fn (t GgmlType) blk_elems() int {
	return match t {
		.f32, .f16, .bf16 { 1 }
		.q4_0, .q8_0 { 32 }
		else { 256 }
	}
}

pub fn (t GgmlType) blk_bytes() int {
	return match t {
		.f32 { 4 } .f16 { 2 } .bf16 { 2 } .q4_0 { 18 } .q8_0 { 34 }
		.q4_k { 144 } .q5_k { 176 } .q6_k { 210 } .iq4_xs { 136 }
		.iq1_m { 56 } .iq2_xxs { 66 } .iq2_xs { 74 } .iq3_xxs { 98 }
		.iq3_s { 110 } .iq2_s { 82 } .unknown { 0 }
	}
}

pub struct GpuTensor {
pub mut:
	name   string
	d_ptr  u64
	n_in   int
	n_out  int
	gtype  GgmlType
	nbytes u64
}

pub struct ArenaPlan {
pub mut:
	weight_bytes u64
	state_bytes  u64
	kv_bytes     u64
	idx_bytes    u64
	total_bytes  u64
	ctx          int
	kv_q4        bool
}

pub struct GgufModel {
pub mut:
	path        string
	slab        u64
	slab_bytes  u64
	plan        ArenaPlan
	tensors     []GpuTensor
	by_name     map[string]int
	embed       GgufTensorMap
	routed      []GgufTensorMap
	routed_names []string
	routed_types []GgmlType
	routed_by_name map[string]int
	skipped_mtp int
	type_counts map[u32]int
	gpu_bytes   u64
	embed_dim   int
}

fn align256(x u64) u64 {
	return (x + 255) & ~u64(255)
}

// Arena-v2 budget: weights (from the parsed header) + KV/indexer ladder + fixed
// recurrent state + 32 MiB scratch, degrading the context down the ladder on
// smaller cards. 64 MiB of slab headroom is always kept.
pub fn gguf_plan_arena(weight_bytes u64, free_bytes u64) !ArenaPlan {
	state_fixed := u64(gdn_state_bytes) + u64(conv_state_bytes) + u64(ple_conv_bytes) +
		u64(scratch_bytes)
	headroom := u64(64) * 1024 * 1024
	for ctx in [32768, 16384, 8192, 4096] {
		q4 := ctx == 4096
		kv := u64(kv_size(ctx, q4))
		idx := u64(idx_k_size(ctx))
		total := weight_bytes + kv + idx + state_fixed
		if total + headroom <= free_bytes {
			return ArenaPlan{
				weight_bytes: weight_bytes
				state_bytes:  state_fixed + kv + idx
				kv_bytes:     kv
				idx_bytes:    idx
				total_bytes:  total
				ctx:          ctx
				kv_q4:        q4
			}
		}
	}
	need := f64(weight_bytes + u64(kv_size(4096, true)) + u64(idx_k_size(4096)) + state_fixed + headroom) / 1048576.0
	return error('gguf: insufficient VRAM (need ${need:.1f} MiB, have ${f64(free_bytes) / 1048576.0:.1f} MiB)')
}

// Open + stream. `mut drv` because cuMemAlloc/cuMemHostAlloc are mut-receiver.
pub fn gguf_model_open(path string, drv &CudaDriver, kt &KernelTable) !GgufModel {
	g := gguf_open(path)!
	_ = kt
	mut weight_bytes := u64(0)
	mut order := []int{}
	mut counts := map[u32]int{}
	mut skipped_mtp := 0
	mut host_embed_idx := -1
	mut routed_idx := []int{}
	for i, t in g.tensors {
		if t.name.starts_with('blk.40.') {
			skipped_mtp++
			continue
		}
		if t.name == 'token_embd.weight' {
			host_embed_idx = i
			continue
		}
		if t.name.contains('_exps.') {
			routed_idx << i
			continue
		}
		gt := ggml_type_of(t.gtype)
		if !gt.is_gpu() {
			return error('gguf: tensor ${t.name} type ${ggml_type_name(t.gtype)} not in the GPU core set')
		}
		weight_bytes += align256(t.nbytes)
		order << i
		counts[t.gtype]++
	}

	mi := drv.mem_get_info()!
	plan := gguf_plan_arena(weight_bytes, mi.free)!

	// The plan is the VRAM budget: weights + KV/indexer at `plan.ctx` + fixed
	// recurrent state + scratch. Only the weights live in this slab; the runtime
	// allocates KV/indexer/state separately in gguf_runtime_open(), so reserving
	// the whole plan here would allocate the KV/indexer (and state) twice.
	slab_bytes := align256(weight_bytes)
	slab := drv.mem_alloc(slab_bytes)!
	stg := drv.host_alloc(u64(4) * 1024 * 1024, 0)!

	mut tensors := []GpuTensor{cap: order.len}
	mut by_name := map[string]int{}
	mut off := u64(0)
	for i in order {
		t := g.tensors[i]
		d := slab + off
		if gguf_needs_unfold(t.name) {
			gguf_stream_transform(drv, path, &t, d, stg, true)!
		} else if gguf_is_ssm_a(t.name) {
			gguf_stream_transform(drv, path, &t, d, stg, false)!
		} else {
			gguf_stream_to_device(drv, path, &t, d, stg, u64(4) * 1024 * 1024)!
		}
		by_name[t.name] = tensors.len
		tensors << GpuTensor{
			name:   t.name
			d_ptr:  d
			n_in:   int(t.dims[0])
			n_out:  int(t.dims[1])
			gtype:  ggml_type_of(t.gtype)
			nbytes: t.nbytes
		}
		off += align256(t.nbytes)
	}
	drv.host_free(stg)

	embed := if host_embed_idx >= 0 {
		tt := g.tensors[host_embed_idx]
		gguf_mmap_tensor(path, &tt)!
	} else {
		GgufTensorMap{}
	}
	mut routed := []GgufTensorMap{}
	mut routed_names := []string{}
	mut routed_types := []GgmlType{}
	mut routed_by_name := map[string]int{}
	for i in routed_idx {
		tt := g.tensors[i]
		routed_by_name[tt.name] = routed.len
		routed_names << tt.name
		routed_types << ggml_type_of(tt.gtype)
		routed << gguf_mmap_tensor(path, &tt)!
	}

	return GgufModel{
		path:        path
		slab:        slab
		slab_bytes:  slab_bytes
		plan:        plan
		tensors:     tensors
		by_name:     by_name
		embed:       embed
		routed:      routed
		routed_names: routed_names
		routed_types: routed_types
		routed_by_name: routed_by_name
		skipped_mtp: skipped_mtp
		type_counts: counts
		gpu_bytes:   weight_bytes
	}
}

// Every GGUF norm except `ssm_norm` is stored already folded as `w = 1 + w_hf`
// and applied with no runtime `+1` (see docs/GGUF_PHASE4.md). The reusable
// `.q4e` norm kernels apply `1 + w`, so we unfold once at load: store `w_folded
// - 1` on the device and the existing kernels reconstruct `w_folded`. `ssm_a`
// is stored as `-exp(A_log)`; we store `log(-ssm_a) = A_log` so the existing
// `gdn_norm_gates` reproducer works verbatim.
fn gguf_needs_unfold(name string) bool {
	if !name.ends_with('.weight') || name.starts_with('blk.40.') {
		return false
	}
	return name.ends_with('hc_attn_norm.weight') || name.ends_with('hc_ffn_norm.weight') ||
		name == 'output_hc_norm.weight' || name.ends_with('attn_q_norm.weight') ||
		name.ends_with('attn_k_norm.weight') || name.ends_with('indexer.q_norm.weight') ||
		name.ends_with('indexer.k_norm.weight') || name.ends_with('ple_norm_key.weight') ||
		name.ends_with('ple_norm_query.weight') || name.ends_with('ple_norm_conv.weight')
}

fn gguf_is_ssm_a(name string) bool {
	return name.ends_with('.ssm_a')
}

// Read one small F32 tensor into pinned staging, transform it in place, upload.
fn gguf_stream_transform(drv &CudaDriver, path string, t &GgufTensor, dst u64, stg voidptr,
	unfold bool) ! {
	if t.nbytes > u64(64) * 1024 {
		return error('gguf: transform tensor ${t.name} too large (${t.nbytes} B)')
	}
	fd := C.qw4_open_rdonly(path.str)
	if fd < 0 {
		return error('gguf: open(${path}) failed for transform')
	}
	defer {
		C.close(fd)
	}
	got := C.qw4_pread(fd, stg, t.nbytes, i64(t.abs_offset))
	if u64(got) != t.nbytes {
		return error('gguf: pread ${t.name}: ${got}/${t.nbytes}')
	}
	n := int(t.nbytes / 4)
	arr := unsafe { &f32(stg) }
	if unfold {
		for i in 0 .. n {
			unsafe {
				arr[i] = arr[i] - 1.0
			}
		}
	} else {
		// ssm_a: store A_log = log(-ssm_a). The real file is strictly < 0.
		for i in 0 .. n {
			v := unsafe { arr[i] }
			unsafe {
				arr[i] = if v < 0 { f32(math.log(-f64(v))) } else { f32(0) }
			}
		}
	}
	drv.memcpy_htod(dst, stg, t.nbytes)!
}

// Dispatch one GGUF GEMV: y[n_out] = W[n_out, n_in] . act. Quantized inputs use
// Q8_1 (x_q8 int8, d8 scale, s8 = d8*sum) ; F32/BF16 use x_f32 directly.
pub fn gguf_gemv(drv &CudaDriver, kt &KernelTable, t &GpuTensor, x_f32 u64,
	x_q8 u64, d8 u64, s8 u64, y u64, stream voidptr) ! {
	rows := 32
	gx := u32((t.n_out + rows - 1) / rows)
	b := u32(256)
	nin := i32(t.n_in)
	nout := i32(t.n_out)
	match t.gtype {
		.f32 {
			kt.qwen4_gemv_gguf_f32(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_f32,
				nin, nout, y)!
		}
		.bf16 {
			kt.qwen4_gemv_gguf_bf16(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_f32,
				nin, nout, y)!
		}
		.q8_0 {
			// Small n_out with a long K (hc_*_down_inject [8192,260]): 4 rows per
			// 128-thread CTA, one row per warp -> 65 CTAs instead of 9.
			if t.n_out <= 512 && t.n_in >= 4096 {
				gxw := u32((t.n_out + 3) / 4)
				kt.qwen4_gemv_gguf_q8_0_wide(drv, gxw, 1, 1, 128, 1, 1, 0, stream, t.d_ptr,
					x_q8, d8, nin, nout, y)!
			} else {
				kt.qwen4_gemv_gguf_q8_0(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
					d8, nin, nout, y)!
			}
		}
		.q4_k {
			kt.qwen4_gemv_gguf_q4_k(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, s8, nin, nout, y)!
		}
		.q5_k {
			kt.qwen4_gemv_gguf_q5_k(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, s8, nin, nout, y)!
		}
		.q6_k {
			kt.qwen4_gemv_gguf_q6_k(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, nin, nout, y)!
		}
		.iq4_xs {
			kt.qwen4_gemv_gguf_iq4_xs(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, nin, nout, y)!
		}
		.iq3_s {
			kt.qwen4_gemv_gguf_iq3_s(drv, gx, 1, 1, b, 1, 1, 0, stream, t.d_ptr, x_q8,
				d8, nin, nout, y)!
		}
		else {
			return error('gguf_gemv: unsupported type ${t.gtype}')
		}
	}
}

// BF16 token_embd row -> fp32 (bf16 is the top 16 bits of fp32).
pub fn (m &GgufModel) embed_row(row int, dst &f32) {
	n := m.embed_dim
	base := unsafe { &u16(ptr_off(m.embed.ptr, i64(row) * i64(n) * 2)) }
	for i in 0 .. n {
		h := unsafe { base[i] }
		unsafe {
			dst[i] = C.qw4_bits_to_f32(u32(h) << 16)
		}
	}
}

pub fn (m &GgufModel) embed_row_dim() int {
	return m.embed_dim
}

// BF16 row broadcast to `streams` copies of the same [2048] vector: the reference
// does `hidden_states.repeat(1, 1, hc_count)` so every HC stream starts equal.
pub fn (m &GgufModel) embed_row_broadcast(row int, dst &f32, streams int) {
	n := m.embed_dim
	base := unsafe { &u16(ptr_off(m.embed.ptr, i64(row) * i64(n) * 2)) }
	for j in 0 .. n {
		h := unsafe { base[j] }
		v := C.qw4_bits_to_f32(u32(h) << 16)
		for s in 0 .. streams {
			unsafe {
				dst[s * n + j] = v
			}
		}
	}
}

// ----------------------------------------------------- HC / head forward pieces
//
// This mirrors the `.q4e` HC wiring (`src/model.v` `hc_pre`/`hc_post`/`hc_final`)
// but drives the GGUF tensors through `gguf_gemv`. The only difference is the
// elementwise post-ops: `hc_*_down_inject` is one fused [8192, 260] projection
// (256 down rows + 4 inject rows), so `silu(down/4)` and `2*sigmoid(inject/4)`
// run as separate one-shot kernels instead of being folded into the GEMV.

pub struct GgufScratch {
pub mut:
	h      u64  // hc_streams * d_model f32  (residual streams)
	xn     u64  // hc_streams * d_model f32  (normed streams)
	q8     u64  // hc_streams * d_model i8
	d8     u64  // (n/32) f32
	s8     u64  // (n/32) f32
	down   u64  // (hc_lowrank + hc_streams) f32  fused down|inject
	up     u64  // hc_streams * d_model f32
	inj    u64  // hc_streams f32
	mixed  u64  // d_model f32
	fout   u64  // d_model f32
	logits u64  // vocab f32
	argmax u64  // 1 i32
	h_emb  voidptr // pinned hc_streams * d_model f32
}

fn gguf_scratch_alloc(drv &CudaDriver, vocab_n int) !GgufScratch {
	hcsz := u64(hc_streams * d_model)
	nb := u64(cdiv(int(hcsz), 32))
	return GgufScratch{
		h:      drv.mem_alloc(hcsz * 4)!
		xn:     drv.mem_alloc(hcsz * 4)!
		q8:     drv.mem_alloc(hcsz)!
		d8:     drv.mem_alloc(nb * 4)!
		s8:     drv.mem_alloc(nb * 4)!
		down:   drv.mem_alloc(u64(hc_lowrank + hc_streams) * 4)!
		up:     drv.mem_alloc(hcsz * 4)!
		inj:    drv.mem_alloc(u64(hc_streams) * 4)!
		mixed:  drv.mem_alloc(u64(d_model) * 4)!
		fout:   drv.mem_alloc(u64(d_model) * 4)!
		logits: drv.mem_alloc(u64(vocab_n) * 4)!
		argmax: drv.mem_alloc(4)!
		h_emb:  drv.host_alloc(hcsz * 4, 0)!
	}
}

fn gguf_scratch_free(drv &CudaDriver, sc &GgufScratch) {
	drv.host_free(sc.h_emb)
	for p in [sc.h, sc.xn, sc.q8, sc.d8, sc.s8, sc.down, sc.up, sc.inj, sc.mixed, sc.fout,
		sc.logits, sc.argmax] {
		drv.mem_free(p)
	}
}

pub fn (m &GgufModel) gt(name string) !GpuTensor {
	if name !in m.by_name {
		return error('gguf: missing tensor ${name}')
	}
	return m.tensors[m.by_name[name]]
}

// Host mmap of a routed `_exps.` tensor, plus its ggml_type id.
fn (m &GgufModel) routed_ptr(name string) !voidptr {
	if name !in m.routed_by_name {
		return error('gguf: missing routed tensor ${name}')
	}
	return m.routed[m.routed_by_name[name]].ptr
}

fn (m &GgufModel) routed_gtype(name string) GgmlType {
	return m.routed_types[m.routed_by_name[name]]
}

fn gguf_quant(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, x u64, n int,
	stream voidptr) ! {
	kt.qwen4_quant_q8_1(drv, u32(cdiv(n / 32, 256)), 1, 1, 256, 1, 1, 0, stream, x, sc.q8,
		sc.d8, sc.s8, i32(n))!
}

// hc_pre: xn = grouped RMSNorm(h); mixed = mean_s sigmoid(up(silu(down/4)))*xn;
// inj = 2*sigmoid(inject_logits/4). Writes sc.xn, sc.mixed, sc.inj.
fn gguf_hc_pre(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, norm &GpuTensor,
	down_inject &GpuTensor, up &GpuTensor, h_ptr u64, stream voidptr) ! {
	// grouped RMSNorm + Q8_1 of the normed activation, one launch
	kt.qwen4_hc_norm_quant(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		norm.d_ptr, sc.xn, sc.q8, sc.d8, sc.s8, i32(hc_streams), i32(d_model), f32(1e-6))!
	// fused [256 down | 4 inject] projection
	gguf_gemv(drv, kt, down_inject, 0, sc.q8, sc.d8, sc.s8, sc.down, stream)!
	inv := f32(1.0) / f32(hc_streams)
	// inject logits live in rows [hc_lowrank .. hc_lowrank+hc_streams); silu of the
	// 256-wide mid vector and its Q8_1 form, all in one launch
	kt.qwen4_hc_down_split(drv, 1, 1, 1, 256, 1, 1, 0, stream, sc.down, sc.inj, sc.q8, sc.d8,
		sc.s8, i32(hc_lowrank), i32(hc_streams), inv)!
	gguf_gemv(drv, kt, up, 0, sc.q8, sc.d8, sc.s8, sc.up, stream)!
	// sigmoid + stream mean/mix
	kt.qwen4_hc_sig_reduce(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, sc.up,
		sc.xn, sc.mixed, i32(d_model), i32(hc_streams))!
}

// h += inj * y, per stream.
fn gguf_hc_post(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, h_ptr u64, y_ptr u64,
	stream voidptr) ! {
	kt.qwen4_hc_post(drv, u32(cdiv(d_model * hc_streams, 256)), 1, 1, 256, 1, 1, 0, stream,
		h_ptr, sc.inj, y_ptr, d_model)!
}

// Final mixer (use_combine=False): out = mean_s sigmoid(up(silu(down/4))) * xn.
// Writes sc.fout.
fn gguf_hc_final(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, norm &GpuTensor,
	down &GpuTensor, up &GpuTensor, h_ptr u64, stream voidptr) ! {
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		norm.d_ptr, sc.xn, hc_streams, d_model, f32(1e-6))!
	// BF16 projections consume the raw fp32 normed activation.
	gguf_gemv(drv, kt, down, sc.xn, 0, 0, 0, sc.down, stream)!
	kt.qwen4_silu_scale(drv, 1, 1, 1, 256, 1, 1, 0, stream, sc.down, sc.down, i32(hc_lowrank),
		f32(1.0) / f32(hc_streams))!
	gguf_gemv(drv, kt, up, sc.down, 0, 0, 0, sc.up, stream)!
	// sigmoid + stream mean/mix, one launch (was sigmoid_scale + hc_reduce)
	kt.qwen4_hc_sig_reduce(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, sc.up,
		sc.xn, sc.fout, i32(d_model), i32(hc_streams))!
}

// logits = output.weight @ quant(fout). Writes sc.logits.
fn gguf_head(drv &CudaDriver, kt &KernelTable, sc &GgufScratch, out_w &GpuTensor,
	stream voidptr) ! {
	gguf_quant(drv, kt, sc, sc.fout, d_model, stream)!
	gguf_gemv(drv, kt, out_w, 0, sc.q8, sc.d8, sc.s8, sc.logits, stream)!
}

// ------------------------------------------------------ GDN (linear attention)
//
// Mirrors `.q4e` `run_gdn`, but against the GGUF tensors and with the tiled
// `(2, 16)` V-head order of `_LinearAttentionVReorderBase`. The fused
// `ssm_beta_alpha.weight [2048, 64]` is `[beta(32) | alpha(32)]` (verified
// against llama.cpp `build_layer_attn_linear`, which views beta at row 0 and
// alpha at row `num_v_heads`). `ssm_a` is boot-unfolded to `A_log`, so
// `qwen4_gdn_gates`'s `-exp(A_log)` reproduces the stored `-exp(A_log)`.

pub struct GgufGdn {
pub mut:
	x_in  u64 // d_model f32
	qkvz  u64 // (2*key + value + value) f32  [Q|K|V|Z]
	conv  u64 // (2*key + value) f32
	ba    u64 // 2*hv f32  [beta | alpha]
	decay u64 // hv f32
	beta  u64 // hv f32
	o     u64 // value_dim f32
	out   u64 // d_model f32
	ring  u64 // conv_dim * (k-1) f32
	state u64 // hv * hd * hd f32
	q8    u64 // value_dim i8 (>= d_model)
	d8    u64 // value_dim/32 f32
	s8    u64 // value_dim/32 f32
}

fn gguf_gdn_alloc(drv &CudaDriver) !GgufGdn {
	key := gdn_hk * gdn_head_dim
	val := gdn_hv * gdn_head_dim
	conv := 2 * key + val
	qkvz := conv + val // [Q|K|V|Z]
	nb := u64(cdiv(val, 32))
	return GgufGdn{
		x_in:  drv.mem_alloc(u64(d_model) * 4)!
		qkvz:  drv.mem_alloc(u64(qkvz) * 4)!
		conv:  drv.mem_alloc(u64(conv) * 4)!
		ba:    drv.mem_alloc(u64(2 * gdn_hv) * 4)!
		decay: drv.mem_alloc(u64(gdn_hv) * 4)!
		beta:  drv.mem_alloc(u64(gdn_hv) * 4)!
		o:     drv.mem_alloc(u64(val) * 4)!
		out:   drv.mem_alloc(u64(d_model) * 4)!
		ring:  drv.mem_alloc(u64(conv * (gdn_conv_k - 1)) * 4)!
		state: drv.mem_alloc(u64(gdn_hv * gdn_head_dim * gdn_head_dim) * 4)!
		q8:    drv.mem_alloc(u64(val))!
		d8:    drv.mem_alloc(nb * 4)!
		s8:    drv.mem_alloc(nb * 4)!
	}
}

fn gguf_gdn_free(drv &CudaDriver, g &GgufGdn) {
	for p in [g.x_in, g.qkvz, g.conv, g.ba, g.decay, g.beta, g.o, g.out, g.ring, g.state,
		g.q8, g.d8, g.s8] {
		drv.mem_free(p)
	}
}

// Zero the recurrent state and the conv ring so a fresh process starts clean.
fn gguf_gdn_reset(drv &CudaDriver, kt &KernelTable, g &GgufGdn, stream voidptr) ! {
	kt.qwen4_zero_f32(drv, u32(cdiv(gdn_hv * gdn_head_dim * gdn_head_dim, 256)), 1, 1, 256, 1,
		1, 0, stream, g.state, i32(gdn_hv * gdn_head_dim * gdn_head_dim))!
	kt.qwen4_zero_f32(drv, u32(cdiv(8192 * 3, 256)), 1, 1, 256, 1, 1, 0, stream, g.ring,
		i32(8192 * 3))!
}

// One GDN token: x_ptr[d_model] f32 -> out_ptr[d_model] f32.
fn gguf_gdn_step(drv &CudaDriver, kt &KernelTable, g &GgufGdn, qkv_gate &GpuTensor,
	beta_alpha &GpuTensor, ssm_a &GpuTensor, ssm_dt &GpuTensor, ssm_conv &GpuTensor,
	ssm_norm &GpuTensor, ssm_out &GpuTensor, x_ptr u64, out_ptr u64, state u64, ring u64,
	stream voidptr) ! {
	key := gdn_hk * gdn_head_dim
	val := gdn_hv * gdn_head_dim
	qkv := 2 * key + val
	z_off := u64(qkv) * 4

	kt.qwen4_quant_q8_1(drv, u32(cdiv(d_model / 32, 256)), 1, 1, 256, 1, 1, 0, stream,
		x_ptr, g.q8, g.d8, g.s8, i32(d_model))!
	gguf_gemv(drv, kt, qkv_gate, 0, g.q8, g.d8, g.s8, g.qkvz, stream)!
	gguf_gemv(drv, kt, beta_alpha, x_ptr, 0, 0, 0, g.ba, stream)!

	// depthwise conv + SiLU on [Q|K|V]; the trailing Z is left untouched
	kt.qwen4_conv_step(drv, 32, 1, 1, 256, 1, 1, 0, stream, ring, ssm_conv.d_ptr, g.qkvz,
		g.conv, qkv, gdn_conv_k)!

	kt.qwen4_gdn_l2norm(drv, u32(gdn_hk), 1, 1, u32(gdn_head_dim), 1, 1, 0, stream, g.conv,
		g.conv + u64(key) * 4, gdn_hk, gdn_head_dim, f32(1e-6))!
	// alpha = ba[hv .. 2*hv), beta = ba[0 .. hv)
	kt.qwen4_gdn_gates(drv, 1, 1, 1, 32, 1, 1, 0, stream, g.ba + u64(gdn_hv) * 4, g.ba,
		ssm_a.d_ptr, ssm_dt.d_ptr, g.decay, g.beta, gdn_hv)!
	kt.qwen4_gdn_step_tiled(drv, u32(gdn_hv), 1, 1, 256, 1, 1, 0, stream, state, g.conv,
		g.conv + u64(key) * 4, g.conv + u64(2 * key) * 4, g.decay, g.beta, g.qkvz + z_off,
		ssm_norm.d_ptr, g.o, f32(1e-6))!

	kt.qwen4_quant_q8_1(drv, u32(cdiv(val / 32, 256)), 1, 1, 256, 1, 1, 0, stream, g.o, g.q8,
		g.d8, g.s8, i32(val))!
	gguf_gemv(drv, kt, ssm_out, 0, g.q8, g.d8, g.s8, out_ptr, stream)!
}

// ------------------------------------------------------------ QSA (full attention)
//
// Mirrors `.q4e` `run_qsa`, but the GGUF `attn_q` [2048,8192] is per-head
// interleaved `[h0_q(256), h0_gate(256), …]`, so it is deinterleaved into
// contiguous q[4096] + gate[4096] first. The indexer projections are split
// tensors (`indexer.q_proj` / `indexer.k_proj`); there is no `indexer.w` — the
// head weights are the constant 1/sqrt(128) folded into `qwen4_qsa_index`. RoPE
// is HF rotate_half over the first 64 dims of every head (including the 128-dim
// indexer heads), matching `qsa_sm61.cu`; norms are boot-unfolded.

const qsa_kv_token_bytes = (qsa_hkv * qsa_head_dim / 32) * 34 // 544 B, Q8_0

pub struct GgufQsa {
pub mut:
	x_rows  voidptr // pinned len * d_model f32 (one row per token)
	out_rows voidptr // pinned len * d_model f32
	idx_h   voidptr // pinned maxg * indexer_head_dim f32
	score_h voidptr // pinned maxg f32
	h_rope  voidptr // pinned 128 f32 (pos cos/sin, group cos/sin)
	h_kv    voidptr // pinned 4096 B: k f32 | v f32 | k q8 | v q8
	idx_na  voidptr // pinned 1 i32

	qg     u64 // qsa_hq * 2 * head_dim f32 (interleaved)
	qbuf   u64 // qsa_hq * head_dim f32
	gate   u64 // qsa_hq * head_dim f32
	kt     u64 // qsa_hkv * head_dim f32
	vt     u64 // qsa_hkv * head_dim f32
	idx_q  u64 // indexer_heads * indexer_head_dim f32
	idx_kt u64 // indexer_head_dim f32
	idx_rl u64 // indexer_head_dim f32 (rolling pool sum)
	idx_c  u64 // maxg * indexer_head_dim f32
	scores u64 // maxg f32
	active u64 // maxg u16
	nact   u64 // 1 i32
	kv_k   u64 // len * 544 B
	kv_v   u64 // len * 544 B
	o      u64 // qsa_hq * head_dim f32
	rope   u64 // 128 f32
	po     u64 // qsa_hq * 8 * head_dim f32
	pm     u64 // qsa_hq * 8 f32
	pl     u64 // qsa_hq * 8 f32
	xdev   u64 // d_model f32
	outdev u64 // d_model f32
	q8     u64 // qsa_hq * head_dim i8
	d8     u64
	s8     u64
}

fn gguf_qsa_maxg(len int) int {
	return len / indexer_ratio + 1
}

fn gguf_qsa_alloc(drv &CudaDriver, len int) !GgufQsa {
	qdim := qsa_hq * qsa_head_dim
	kv_dim := qsa_hkv * qsa_head_dim
	maxg := gguf_qsa_maxg(len)
	nb := u64(cdiv(qdim, 32))
	return GgufQsa{
		x_rows:  drv.host_alloc(u64(len * d_model) * 4, 0)!
		out_rows: drv.host_alloc(u64(len * d_model) * 4, 0)!
		idx_h:   drv.host_alloc(u64(maxg * indexer_head_dim) * 4, 0)!
		score_h: drv.host_alloc(u64(maxg) * 4, 0)!
		h_rope:  drv.host_alloc(512, 0)!
		h_kv:    drv.host_alloc(4096, 0)!
		idx_na:  drv.host_alloc(4, 0)!
		qg:      drv.mem_alloc(u64(qdim) * 2 * 4)!
		qbuf:    drv.mem_alloc(u64(qdim) * 4)!
		gate:    drv.mem_alloc(u64(qdim) * 4)!
		kt:      drv.mem_alloc(u64(kv_dim) * 4)!
		vt:      drv.mem_alloc(u64(kv_dim) * 4)!
		idx_q:   drv.mem_alloc(u64(indexer_heads * indexer_head_dim) * 4)!
		idx_kt:  drv.mem_alloc(u64(indexer_head_dim) * 4)!
		idx_rl:  drv.mem_alloc(u64(indexer_head_dim) * 4)!
		idx_c:   drv.mem_alloc(u64(maxg * indexer_head_dim) * 4)!
		scores:  drv.mem_alloc(u64(maxg) * 4)!
		active:  drv.mem_alloc(u64(maxg) * 2)!
		nact:    drv.mem_alloc(4)!
		kv_k:    drv.mem_alloc(u64(len) * u64(qsa_kv_token_bytes))!
		kv_v:    drv.mem_alloc(u64(len) * u64(qsa_kv_token_bytes))!
		o:       drv.mem_alloc(u64(qdim) * 4)!
		rope:    drv.mem_alloc(128 * 4)!
		po:      drv.mem_alloc(u64(qdim * 8) * 4)!
		pm:      drv.mem_alloc(u64(qsa_hq * 8) * 4)!
		pl:      drv.mem_alloc(u64(qsa_hq * 8) * 4)!
		xdev:    drv.mem_alloc(u64(d_model) * 4)!
		outdev:  drv.mem_alloc(u64(d_model) * 4)!
		q8:      drv.mem_alloc(u64(qdim))!
		d8:      drv.mem_alloc(nb * 4)!
		s8:      drv.mem_alloc(nb * 4)!
	}
}

fn gguf_qsa_free(drv &CudaDriver, g &GgufQsa) {
	for p in [g.x_rows, g.out_rows, g.idx_h, g.score_h, g.h_rope, g.h_kv, g.idx_na] {
		drv.host_free(p)
	}
	for p in [g.qg, g.qbuf, g.gate, g.kt, g.vt, g.idx_q, g.idx_kt, g.idx_rl, g.idx_c,
		g.scores, g.active, g.nact, g.kv_k, g.kv_v, g.o, g.rope, g.po, g.pm, g.pl, g.xdev,
		g.outdev, g.q8, g.d8, g.s8] {
		drv.mem_free(p)
	}
}

fn gguf_qsa_reset(drv &CudaDriver, kt &KernelTable, g &GgufQsa, len int, stream voidptr) ! {
	maxg := gguf_qsa_maxg(len)
	tot := len * qsa_kv_token_bytes
	kt.qwen4_zero_f32(drv, u32(cdiv(tot / 4, 256)), 1, 1, 256, 1, 1, 0, stream, g.kv_k,
		i32(tot / 4))!
	kt.qwen4_zero_f32(drv, u32(cdiv(tot / 4, 256)), 1, 1, 256, 1, 1, 0, stream, g.kv_v,
		i32(tot / 4))!
	kt.qwen4_zero_f32(drv, u32(cdiv(maxg * indexer_head_dim, 256)), 1, 1, 256, 1, 1, 0, stream,
		g.idx_c, i32(maxg * indexer_head_dim))!
	kt.qwen4_zero_f32(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.idx_rl, i32(indexer_head_dim))!
}

// One QSA token at position `pos`: x_ptr[d_model] -> out_ptr[d_model].
fn gguf_qsa_step(drv &CudaDriver, kt &KernelTable, g &GgufQsa, attn_q &GpuTensor,
	attn_k &GpuTensor, attn_v &GpuTensor, attn_output &GpuTensor, q_norm &GpuTensor,
	k_norm &GpuTensor, idx_q_proj &GpuTensor, idx_k_proj &GpuTensor, idx_q_norm &GpuTensor,
	idx_k_norm &GpuTensor, x_ptr u64, out_ptr u64, pos int, theta f64, kv_k u64, kv_v u64,
	idx_c u64, idx_rl u64, stream voidptr) ! {
	qdim := qsa_hq * qsa_head_dim
	kv_dim := qsa_hkv * qsa_head_dim

	kt.qwen4_quant_q8_1(drv, u32(cdiv(d_model / 32, 256)), 1, 1, 256, 1, 1, 0, stream,
		x_ptr, g.q8, g.d8, g.s8, i32(d_model))!
	gguf_gemv(drv, kt, attn_q, 0, g.q8, g.d8, g.s8, g.qg, stream)!
	kt.qwen4_qsa_deinterleave_qg(drv, u32(cdiv(qdim, 256)), 1, 1, 256, 1, 1, 0, stream, g.qg,
		g.qbuf, g.gate, qsa_hq, qsa_head_dim)!
	gguf_gemv(drv, kt, attn_k, x_ptr, 0, 0, 0, g.kt, stream)!
	gguf_gemv(drv, kt, attn_v, x_ptr, 0, 0, 0, g.vt, stream)!
	gguf_gemv(drv, kt, idx_q_proj, x_ptr, 0, 0, 0, g.idx_q, stream)!
	gguf_gemv(drv, kt, idx_k_proj, x_ptr, 0, 0, 0, g.idx_kt, stream)!

	// pos and group-start cos/sin, then upload once
	gstart := pos - (pos % indexer_ratio)
	rope_cs(pos, theta, unsafe { &f32(g.h_rope) }, fp_at(g.h_rope, 32 * 4))
	rope_cs(gstart, theta, fp_at(g.h_rope, 64 * 4), fp_at(g.h_rope, 96 * 4))
	drv.memcpy_htod_async(g.rope, g.h_rope, 512, stream)!

	kt.qwen4_head_norm_rope_f32(drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, stream, g.qbuf,
		q_norm.d_ptr, g.rope, g.rope + 32 * 4, g.qbuf, qsa_hq, qsa_head_dim, qsa_rot, f32(1e-6))!
	kt.qwen4_head_norm_rope_f32(drv, u32(qsa_hkv), 1, 1, 256, 1, 1, 0, stream, g.kt, k_norm.d_ptr,
		g.rope, g.rope + 32 * 4, g.kt, qsa_hkv, qsa_head_dim, qsa_rot, f32(1e-6))!
	kt.qwen4_head_norm_rope_f32(drv, u32(indexer_heads), 1, 1, 256, 1, 1, 0, stream, g.idx_q,
		idx_q_norm.d_ptr, g.rope, g.rope + 32 * 4, g.idx_q, indexer_heads, indexer_head_dim,
		qsa_rot, f32(1e-6))!

	// Q8_0 KV append: DtoH k/v, quantise on the host, HtoD into the cache.
	drv.memcpy_dtoh_async(g.h_kv, g.kt, u64(kv_dim) * 4, stream)!
	drv.memcpy_dtoh_async(unsafe { voidptr(u64(g.h_kv) + 2048) }, g.vt, u64(kv_dim) * 4,
		stream)!
	drv.stream_sync(stream)!
	quant_kv_q8(unsafe { &f32(g.h_kv) }, kv_dim, unsafe { &u8(g.h_kv) })
	quant_kv_q8(unsafe { &f32(u64(g.h_kv) + 2048) }, kv_dim, unsafe { &u8(u64(g.h_kv) + 1024) })
	kv_off := u64(pos * qsa_kv_token_bytes)
	drv.memcpy_htod_async(kv_k + kv_off, g.h_kv, u64(qsa_kv_token_bytes), stream)!
	drv.memcpy_htod_async(kv_v + kv_off, unsafe { voidptr(u64(g.h_kv) + 1024) },
		u64(qsa_kv_token_bytes), stream)!

	kt.qwen4_qsa_indexer_append(drv, 1, 1, 1, 128, 1, 1, 0, stream, idx_c, idx_rl,
		g.idx_kt, idx_k_norm.d_ptr, g.rope + 64 * 4, g.rope + 96 * 4, f32(1e-6), pos, qsa_rot)!

	n_valid := pos + 1
	ngroups := n_valid / indexer_ratio
	bypass := if ngroups <= indexer_budget / indexer_ratio { 1 } else { 0 }
	kt.qwen4_qsa_index(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.idx_q, idx_c, n_valid, bypass,
		g.scores, g.active, g.nact)!
	mut n_active := ngroups
	if bypass == 0 {
		drv.memcpy_dtoh_async(g.idx_na, g.nact, 4, stream)!
		drv.stream_sync(stream)!
		n_active = int(unsafe { *&i32(g.idx_na) })
	}
	tail_from := ngroups * indexer_ratio
	n_tail := n_valid - tail_from

	kt.qwen4_qsa_attend_q8(drv, 2, 8, 1, 256, 1, 1, 0, stream, g.qbuf, kv_k, kv_v,
		g.active, n_active, tail_from, n_tail, g.po, g.pm, g.pl)!
	kt.qwen4_qsa_reduce_gate(drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, stream, g.po, g.pm, g.pl,
		g.gate, g.o)!

	kt.qwen4_quant_q8_1(drv, u32(cdiv(qdim / 32, 256)), 1, 1, 256, 1, 1, 0, stream, g.o, g.q8,
		g.d8, g.s8, i32(qdim))!
	gguf_gemv(drv, kt, attn_output, 0, g.q8, g.d8, g.s8, out_ptr, stream)!
}

fn C.avx2_moe_layer_gguf(pool voidptr, pkt voidptr, gate voidptr, gate_t i32, up voidptr,
	up_t i32, down voidptr, down_t i32, y voidptr) i32

fn C.avx2_moe_layer_gguf_n(pool voidptr, pkt voidptr, n_active i32, gate voidptr, gate_t i32,
	up voidptr, up_t i32, down voidptr, down_t i32, y voidptr) i32

fn C.avx2_moe_chunk_gguf(pool voidptr, pkts voidptr, n_tok i32, gate voidptr, gate_t i32,
	up voidptr, up_t i32, down voidptr, down_t i32, y voidptr) i32

pub fn (m &GgufModel) free_host() {
	m.embed.munmap()
	for r in m.routed {
		r.munmap()
	}
}

// ------------------------------------------------------------------ CLI

pub fn cmd_gguf_load(rest []string) {
	if rest.len < 1 {
		println('usage: --gguf-load <file.gguf> [--dump-dir <dir>]')
		exit(2)
	}
	path := rest[0]
	mut dump_dir := ''
	if rest.len > 2 && rest[1] == '--dump-dir' {
		dump_dir = rest[2]
	}
	run_gguf_load(path, dump_dir) or {
		eprintln('GGUF LOAD FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_load(path string, dump_dir string) ! {
	println('GGUF LOAD')
	g := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!

	mut m := gguf_model_open(path, &drv, &kt)!
	idx := g.find('token_embd.weight')
	if idx >= 0 {
		m.embed_dim = int(g.tensors[idx].dims[0])
	}
	mi := drv.mem_get_info()!
	println('  header: tensors=${g.n_tensors} gpu=${m.tensors.len} routed=${m.routed.len} mtp_skipped=${m.skipped_mtp}')
	println('  gpu weights: ${f64(m.gpu_bytes) / 1048576.0:.1f} MiB  slab=${f64(m.slab_bytes) / 1048576.0:.1f} MiB  free=${f64(mi.free) / 1048576.0:.1f} MiB')
	println('  arena: ctx=${m.plan.ctx} kv=${kv_name(m.plan.kv_q4)} kv_bytes=${m.plan.kv_bytes} idx_bytes=${m.plan.idx_bytes} total=${f64(m.plan.total_bytes) / 1048576.0:.1f} MiB')
	mut tk := m.type_counts.keys()
	tk.sort()
	mut parts := []string{}
	for t in tk {
		parts << '${ggml_type_name(t)}:${m.type_counts[t]}'
	}
	println('  types ' + parts.join(' '))

	if dump_dir != '' {
		dump_tensors(&drv, &kt, &m, dump_dir)!
	}
	m.free_host()
	println('GGUF LOAD PASS')
}

fn dump_tensors(drv &CudaDriver, kt &KernelTable, m &GgufModel, dir string) ! {
	os.mkdir_all(dir) or { return error('mkdir ${dir}: ${err}') }
	mut max_in := 0
	mut max_out := 0
	for t in m.tensors {
		if t.n_in > max_in {
			max_in = t.n_in
		}
		if t.n_out > max_out {
			max_out = t.n_out
		}
	}
	stream := drv.stream_create()!
	dx := drv.mem_alloc(u64(max_in) * 4)!
	dq8 := drv.mem_alloc(u64(max_in))!
	dd8 := drv.mem_alloc(u64(max_in / 32) * 4)!
	ds8 := drv.mem_alloc(u64(max_in / 32) * 4)!
	dy := drv.mem_alloc(u64(max_out) * 4)!

	mut xf := []f32{len: max_in}
	for t in m.tensors {
		// deterministic activation (no wrapping ops; i64 LCG then scale)
		for i in 0 .. t.n_in {
			s := (i64(i) * 1103515245 + 12345) & i64(0x7fffffff)
			xf[i] = f32(s) / 1.0e9 - 1.0
		}
		drv.memcpy_htod_async(dx, unsafe { voidptr(&xf[0]) }, u64(t.n_in) * 4, stream)!
		if t.gtype != .f32 && t.gtype != .bf16 {
			qg := u32((t.n_in / 32 + 255) / 256)
			kt.qwen4_quant_q8_1(drv, qg, 1, 1, 256, 1, 1, 0, stream, dx, dq8, dd8, ds8,
				i32(t.n_in))!
		}
		gguf_gemv(drv, kt, t, dx, dq8, dd8, ds8, dy, stream)!
		drv.stream_sync(stream)!

		mut y := []f32{len: t.n_out}
		drv.memcpy_dtoh(unsafe { voidptr(&y[0]) }, dy, u64(t.n_out) * 4)!
		_ = C.qw4_write_file('${dir}/${t.name}.x.f32'.str, unsafe { voidptr(&xf[0]) },
			u64(t.n_in) * 4)
		_ = C.qw4_write_file('${dir}/${t.name}.y.f32'.str, unsafe { voidptr(&y[0]) },
			u64(t.n_out) * 4)
	}
	println('  dumped ${m.tensors.len} tensors -> ${dir}')
}

// ------------------------------------------------------------------ HC + head
//
// Diagnostic for Phase 4a-2: run the full HC machinery (two mixer blocks +
// final mixer) and the Q6_K head on a real embed row, with no attention / MoE
// in between. The synthetic NumPy gate in tools/tests/test_gguf.py replays the
// exact same chain independently.

pub fn cmd_gguf_hc(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-hc <file.gguf> <token> <out_dir>')
		exit(2)
	}
	tok := rest[1].int()
	run_gguf_hc(rest[0], tok, rest[2]) or {
		eprintln('GGUF HC FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_hc(path string, token int, out_dir string) ! {
	println('GGUF HC')
	g := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!

	mut m := gguf_model_open(path, &drv, &kt)!
	ei := g.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-hc: no token_embd.weight')
	}
	m.embed_dim = int(g.tensors[ei].dims[0])
	tok_rows := int(g.tensors[ei].dims[1])
	if token < 0 || token >= tok_rows {
		return error('gguf-hc: token ${token} out of range [0, ${tok_rows})')
	}
	out_w := m.gt('output.weight')!

	sc := gguf_scratch_alloc(&drv, out_w.n_out)!
	stream := drv.stream_create()!

	m.embed_row_broadcast(token, unsafe { &f32(sc.h_emb) }, hc_streams)
	hcsz := u64(hc_streams * d_model)
	drv.memcpy_htod_async(sc.h, sc.h_emb, hcsz * 4, stream)!

	an := m.gt('blk.0.hc_attn_norm.weight')!
	adi := m.gt('blk.0.hc_attn_down_inject.weight')!
	au := m.gt('blk.0.hc_attn_up.weight')!
	fnorm := m.gt('blk.0.hc_ffn_norm.weight')!
	fdi := m.gt('blk.0.hc_ffn_down_inject.weight')!
	fu := m.gt('blk.0.hc_ffn_up.weight')!
	on := m.gt('output_hc_norm.weight')!
	od := m.gt('output_hc_down.weight')!
	ou := m.gt('output_hc_up.weight')!

	gguf_hc_pre(&drv, &kt, &sc, &an, &adi, &au, sc.h, stream)!
	gguf_hc_post(&drv, &kt, &sc, sc.h, sc.mixed, stream)!
	gguf_hc_pre(&drv, &kt, &sc, &fnorm, &fdi, &fu, sc.h, stream)!
	gguf_hc_post(&drv, &kt, &sc, sc.h, sc.mixed, stream)!
	gguf_hc_final(&drv, &kt, &sc, &on, &od, &ou, sc.h, stream)!
	gguf_head(&drv, &kt, &sc, &out_w, stream)!
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	hc_h := drv.host_alloc(u64(d_model) * 4, 0)!
	log_h := drv.host_alloc(u64(out_w.n_out) * 4, 0)!
	drv.memcpy_dtoh(hc_h, sc.fout, u64(d_model) * 4)!
	drv.memcpy_dtoh(log_h, sc.logits, u64(out_w.n_out) * 4)!
	_ = C.qw4_write_file('${out_dir}/hc_out.f32'.str, hc_h, u64(d_model) * 4)
	_ = C.qw4_write_file('${out_dir}/logits.f32'.str, log_h, u64(out_w.n_out) * 4)
	drv.host_free(hc_h)
	drv.host_free(log_h)
	gguf_scratch_free(&drv, &sc)
	m.free_host()
	println('GGUF HC PASS token=${token} vocab=${out_w.n_out}')
}

// ------------------------------------------------------------ PLE (Engram)
//
// Layer-1 per-layer embedding. The GGUF tensors are `blk.1.ple_key [2048,8192]`
// and `ple_value [2048,2048]` (BF16), folded `ple_norm_{key,query,conv}` [8192],
// and `ple_conv1d [4,8192]` (BF16 depthwise k=4, dilation 3, no bias). The 16
// gathered n-gram rows (8 bigram + 8 trigram) concatenate to a 2048-dim vector;
// the engine reuses `engram_io.gather_q8_1` for both the Q4_0 `.bin` and Q8_0
// `.gguf` stores, then dequantises the packet to f32 for the BF16 projections.
// Hashing uses the GGUF PLE metadata (constants are the fallback) and restarts
// a segment at the EOS/pad token.

pub struct GgufPle {
pub mut:
	has_engram bool
	io         EngramIo
	tok_hist   [8]u32
	slots      [16]int
	rows       [16]i64
	mult       [3]u64
	offs       [16]i64
	sizes      [16]i64
	pad        u32
	h_pkt      voidptr // engram_q8_1_bytes (2560)
	h_x        voidptr // d_model f32
	h_h        voidptr // len * hc_streams * d_model f32
	h_out      voidptr // len * hc_streams * d_model f32
	hdev       u64
	ple_x      u64
	key        u64
	valv       u64
	kn         u64
	qn         u64
	gated      u64
	normed     u64
	conv       u64
	conv_w     u64
	conv_state u64
}

fn (g &GgufPle) rows_for(pos int) [16]i64 {
	t0 := u64(unsafe { g.tok_hist[pos & 7] })
	mut t1 := u64(g.pad)
	mut t2 := u64(g.pad)
	if pos >= 1 {
		t1 = u64(unsafe { g.tok_hist[(pos - 1) & 7] })
	}
	if pos >= 2 {
		t2 = u64(unsafe { g.tok_hist[(pos - 2) & 7] })
	}
	if t1 == u64(g.pad) {
		t2 = u64(g.pad)
	}
	mut rows := [16]i64{}
	for h in 0 .. ngram_heads {
		ng := if h < 8 { 2 } else { 3 }
		rows[h] = i64(C.qw4_ple_row(t0, t1, t2, ng, g.mult[0], g.mult[1], g.mult[2],
			u64(g.sizes[h]), u64(g.offs[h])))
	}
	return rows
}

fn gguf_ple_alloc(drv &CudaDriver, len int) !GgufPle {
	hcsz := u64(hc_streams * d_model)
	nconv := hc_streams * d_model
	return GgufPle{
		h_pkt:      drv.host_alloc(u64(engram_q8_1_bytes), 0)!
		h_x:        drv.host_alloc(u64(d_model) * 4, 0)!
		h_h:        drv.host_alloc(u64(len) * hcsz * 4, 0)!
		h_out:      drv.host_alloc(u64(len) * hcsz * 4, 0)!
		hdev:       drv.mem_alloc(hcsz * 4)!
		ple_x:      drv.mem_alloc(u64(d_model) * 4)!
		key:        drv.mem_alloc(hcsz * 4)!
		valv:       drv.mem_alloc(u64(d_model) * 4)!
		kn:         drv.mem_alloc(hcsz * 4)!
		qn:         drv.mem_alloc(hcsz * 4)!
		gated:      drv.mem_alloc(hcsz * 4)!
		normed:     drv.mem_alloc(hcsz * 4)!
		conv:       drv.mem_alloc(hcsz * 4)!
		conv_w:     drv.mem_alloc(u64(nconv * 4) * 4)!
		conv_state: drv.mem_alloc(u64(nconv * 9) * 4)!
	}
}

fn gguf_ple_free(drv &CudaDriver, g &GgufPle) {
	for p in [g.h_pkt, g.h_x, g.h_h, g.h_out] {
		drv.host_free(p)
	}
	for p in [g.hdev, g.ple_x, g.key, g.valv, g.kn, g.qn, g.gated, g.normed, g.conv, g.conv_w,
		g.conv_state] {
		drv.mem_free(p)
	}
}

// BF16 `ple_conv1d` -> fp32 for `qwen4_ple_conv` (one-time 64 KiB round trip).
fn gguf_ple_conv_w(drv &CudaDriver, t &GpuTensor, g &GgufPle) ! {
	n := hc_streams * d_model * 4
	mut bf := []u16{len: n}
	drv.memcpy_dtoh(unsafe { voidptr(&bf[0]) }, t.d_ptr, u64(n) * 2)!
	mut fw := []f32{len: n}
	for i in 0 .. n {
		fw[i] = C.qw4_bits_to_f32(u32(bf[i]) << 16)
	}
	drv.memcpy_htod(g.conv_w, unsafe { voidptr(&fw[0]) }, u64(n) * 4)!
}

fn (mut g GgufPle) reset(drv &CudaDriver, kt &KernelTable, stream voidptr) ! {
	for i in 0 .. 8 {
		g.tok_hist[i] = 0
	}
	n := hc_streams * d_model * 9
	kt.qwen4_zero_f32(drv, u32(cdiv(n, 256)), 1, 1, 256, 1, 1, 0, stream, g.conv_state,
		i32(n))!
}

// Pre-Layer-0: advance the token ring and submit the 16 row reads.
fn (mut g GgufPle) submit(tok u32, pos int) ! {
	g.tok_hist[pos & 7] = tok
	if !g.has_engram {
		return
	}
	g.rows = g.rows_for(pos)
	g.io.begin_rows(unsafe { &g.rows[0] }, ngram_heads, unsafe { &g.slots[0] })!
}

// At Layer 1: reap rows -> gather Q8_1 -> dequant -> key/value -> gate -> conv
// -> add into all HC streams `h_ptr` (in place).
fn (mut g GgufPle) inject(drv &CudaDriver, kt &KernelTable, key_t &GpuTensor, val_t &GpuTensor,
	nk &GpuTensor, nq &GpuTensor, nc &GpuTensor, h_ptr u64, stream voidptr) ! {
	if !g.has_engram {
		return
	}
	g.io.wait_rows(unsafe { &g.slots[0] }, ngram_heads)!
	g.io.gather_q8_1(unsafe { &g.slots[0] }, g.h_pkt)

	// `h_x` is a single pinned staging row; the previous token's async HtoD may
	// still be reading it, so drain before overwriting it on the host.
	drv.stream_sync(stream)!

	q8 := unsafe { &i8(g.h_pkt) }
	d8 := unsafe { &f32(u64(g.h_pkt) + u64(d_model)) }
	fx := unsafe { &f32(g.h_x) }
	for b in 0 .. d_model / 32 {
		db := unsafe { d8[b] }
		for j in 0 .. 32 {
			unsafe {
				fx[b * 32 + j] = db * f32(q8[b * 32 + j])
			}
		}
	}
	drv.memcpy_htod_async(g.ple_x, g.h_x, u64(d_model) * 4, stream)!

	gguf_gemv(drv, kt, key_t, g.ple_x, 0, 0, 0, g.key, stream)!
	gguf_gemv(drv, kt, val_t, g.ple_x, 0, 0, 0, g.valv, stream)!

	hcsz := hc_streams * d_model
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, g.key,
		nk.d_ptr, g.kn, hc_streams, d_model, f32(1e-6))!
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		nq.d_ptr, g.qn, hc_streams, d_model, f32(1e-6))!
	kt.qwen4_ple_gate(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, g.kn, g.qn, g.valv,
		g.gated, d_model)!
	kt.qwen4_rmsnorm_grouped_f32(drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, stream, g.gated,
		nc.d_ptr, g.normed, hc_streams, d_model, f32(1e-6))!
	kt.qwen4_ple_conv(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, g.normed,
		g.conv_w, g.conv_state, g.conv, hcsz)!
	kt.qwen4_add_residual(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, g.gated,
		g.conv, g.gated, hcsz)!
	kt.qwen4_add_residual(drv, u32(cdiv(hcsz, 256)), 1, 1, 256, 1, 1, 0, stream, h_ptr,
		g.gated, h_ptr, hcsz)!
}

// ------------------------------------------------------------------ MoE
//
// F32 router (`ffn_gate_inp`) -> Q8_1 activation in the dispatch packet ->
// `qwen4_router_top8`, then the shared expert on the GPU runs concurrently with
// the 6-thread AVX2 routed path. Routed tensors are the split
// `ffn_{gate,up,down}_exps` mmaps, each with its own ggml_type.

const gguf_moe_packet_bytes = 2624
const gguf_moe_weight_off = 2560 // MoeDispatchPacket.weight[8]
const gguf_moe_expert_off = 2592 // MoeDispatchPacket.expert_id[8]
// A full-IQ3_S routed expert is gate|up|down, each d_ff*(d_model/256)*110 B =
// 450,560 B, so 1,351,680 B per expert slot in the pin slab.
const gguf_pin_proj_bytes = 450560
const gguf_pin_expert_bytes = 1351680

pub struct GgufMoe {
pub mut:
	h_pkt voidptr // dispatch packet (2624)
	h_y   voidptr // d_model f32 (routed)
	pool  voidptr
	ev0   voidptr
	ev1   voidptr
	d_pkt  u64
	logits u64 // 256 f32
	x_in   u64 // d_model f32
	sg     u64 // d_ff
	su     u64 // d_ff
	smid   u64 // d_ff
	sdown  u64 // d_model (shared expert output)
	d_y    u64 // d_model (routed output)
	out    u64 // d_model
	q8     u64 // d_ff i8
	d8     u64 // d_ff/32 f32
	s8     u64 // d_ff/32 f32

	// Phase 5b: GPU-pinned IQ3_S experts (pin_slab == 0 -> disabled, CPU-only).
	pin_slab      u64
	pin_count     int
	pin_per_layer int
	pin_slot      [10240]i32 // flat [layer*256+expert]: -1 = CPU, >=0 = device slot
	h_pkt_cpu     voidptr // compacted CPU-miss packet
	g_gate        u64 // d_ff f32
	g_up          u64 // d_ff f32
	g_mid         u64 // d_ff f32
	g_q8          u64 // d_ff i8
	g_d8          u64 // d_ff/32 f32
	g_s8          u64 // d_ff/32 f32
	g_dn          u64 // d_model f32
	y_gpu         u64 // d_model f32 (pinned-expert sum)
	trace_on      bool
	h_trace       voidptr // [10240] i64 router-selection counts (layer*256+expert)
}

fn gguf_moe_alloc(drv &CudaDriver, threads int) !GgufMoe {
	pool := C.avx2_moe_pool_create(threads)
	if pool == voidptr(0) {
		return error('avx2_moe_pool_create(${threads}) failed')
	}
	return GgufMoe{
		h_pkt:      drv.host_alloc(u64(gguf_moe_packet_bytes), 0)!
		h_pkt_cpu:  drv.host_alloc(u64(gguf_moe_packet_bytes), 0)!
		h_y:        drv.host_alloc(u64(d_model) * 4, 0)!
		pool:       pool
		ev0:        drv.event_create()!
		ev1:        drv.event_create()!
		d_pkt:      drv.mem_alloc(u64(gguf_moe_packet_bytes))!
		logits:     drv.mem_alloc(256 * 4)!
		x_in:       drv.mem_alloc(u64(d_model) * 4)!
		sg:         drv.mem_alloc(u64(d_ff) * 4)!
		su:         drv.mem_alloc(u64(d_ff) * 4)!
		smid:       drv.mem_alloc(u64(d_ff) * 4)!
		sdown:      drv.mem_alloc(u64(d_model) * 4)!
		d_y:        drv.mem_alloc(u64(d_model) * 4)!
		out:        drv.mem_alloc(u64(d_model) * 4)!
		q8:         drv.mem_alloc(u64(d_ff))!
		d8:         drv.mem_alloc(u64(cdiv(d_ff, 32)) * 4)!
		s8:         drv.mem_alloc(u64(cdiv(d_ff, 32)) * 4)!
		pin_slot:   [10240]i32{init: -1}
		g_gate:     drv.mem_alloc(u64(d_ff) * 4)!
		g_up:       drv.mem_alloc(u64(d_ff) * 4)!
		g_mid:      drv.mem_alloc(u64(d_ff) * 4)!
		g_q8:       drv.mem_alloc(u64(d_ff))!
		g_d8:       drv.mem_alloc(u64(cdiv(d_ff, 32)) * 4)!
		g_s8:       drv.mem_alloc(u64(cdiv(d_ff, 32)) * 4)!
		g_dn:       drv.mem_alloc(u64(d_model) * 4)!
		y_gpu:      drv.mem_alloc(u64(d_model) * 4)!
		h_trace:    drv.host_alloc(10240 * 8, 0)!
	}
}

fn gguf_moe_free(drv &CudaDriver, g &GgufMoe) {
	drv.host_free(g.h_pkt)
	drv.host_free(g.h_pkt_cpu)
	drv.host_free(g.h_y)
	drv.host_free(g.h_trace)
	if g.pool != voidptr(0) {
		C.avx2_moe_pool_destroy(g.pool)
	}
	if g.pin_slab != 0 {
		drv.mem_free(g.pin_slab)
	}
	for p in [g.d_pkt, g.logits, g.x_in, g.sg, g.su, g.smid, g.sdown, g.d_y, g.out, g.q8, g.d8,
		g.s8, g.g_gate, g.g_up, g.g_mid, g.g_q8, g.g_d8, g.g_s8, g.g_dn, g.y_gpu] {
		drv.mem_free(p)
	}
}

fn gguf_moe_step(drv &CudaDriver, kt &KernelTable, g &GgufMoe, layer int, gate_inp &GpuTensor,
	gate_inp_shexp &GpuTensor, gate_sh &GpuTensor, up_sh &GpuTensor, down_sh &GpuTensor,
	gp voidptr, gt GgmlType, up voidptr, ut GgmlType, dp voidptr, dt GgmlType, x_ptr u64,
	out_ptr u64, stream voidptr, dma voidptr, prof &GgufProf) ! {
	q8 := g.d_pkt
	d8 := g.d_pkt + u64(d_model)
	s8 := g.d_pkt + u64(d_model + 256)
	t_g0 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }

	// Router: Q8_1 -> packet, F32 logits, top-8 + normalise.
	kt.qwen4_quant_q8_1(drv, u32(cdiv(d_model / 32, 256)), 1, 1, 256, 1, 1, 0, stream, x_ptr,
		q8, d8, s8, i32(d_model))!
	gguf_gemv(drv, kt, gate_inp, x_ptr, 0, 0, 0, g.logits, stream)!
	kt.qwen4_router_top8(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.logits, g.d_pkt)!

	// Packet DtoH on dma, then the shared expert on compute overlaps the CPU.
	drv.event_record(g.ev0, stream)!
	drv.stream_wait_event(dma, g.ev0)!
	drv.memcpy_dtoh_async(g.h_pkt, g.d_pkt, u64(gguf_moe_packet_bytes), dma)!

	gguf_gemv(drv, kt, gate_sh, 0, q8, d8, s8, g.sg, stream)!
	gguf_gemv(drv, kt, up_sh, 0, q8, d8, s8, g.su, stream)!
	kt.qwen4_swiglu_f32(drv, u32(cdiv(d_ff, 256)), 1, 1, 256, 1, 1, 0, stream, g.sg, g.su,
		g.smid, d_ff)!
	kt.qwen4_quant_q8_1(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.smid, g.q8, g.d8, g.s8,
		i32(d_ff))!
	gguf_gemv(drv, kt, down_sh, 0, g.q8, g.d8, g.s8, g.sdown, stream)!
	kt.qwen4_shared_expert_gate_f32(drv, 1, 1, 1, 256, 1, 1, 0, stream, gate_inp_shexp.d_ptr,
		x_ptr, g.sdown, i32(d_model))!

	// Wait for the packet, then split the 8 routed experts into GPU-pinned hits
	// and CPU misses. The misses are compacted into h_pkt_cpu (same activation).
	drv.stream_sync(dma)!
	t_c0 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }
	mut n_cpu := 0
	mut n_gpu := 0
	mut gpu_slot := [top_k]i32{init: 0}
	mut gpu_w := [top_k]f32{init: 0.0}
	unsafe {
		C.memcpy(g.h_pkt_cpu, g.h_pkt, gguf_moe_packet_bytes)
		hp := u64(g.h_pkt)
		cp := u64(g.h_pkt_cpu)
		for e in 0 .. top_k {
			id := *(&u16(hp + u64(gguf_moe_expert_off) + u64(e * 2)))
			wv := *(&f32(hp + u64(gguf_moe_weight_off) + u64(e * 4)))
			if g.trace_on {
				tr := &i64(u64(g.h_trace))
				idx := layer * 256 + int(id)
				tr[idx] = tr[idx] + 1
			}
			sl := if g.pin_slab != 0 { g.pin_slot[layer * 256 + int(id)] } else { i32(-1) }
			if sl >= 0 {
				gpu_slot[n_gpu] = sl
				gpu_w[n_gpu] = wv
				n_gpu++
			} else {
				*(&u16(cp + u64(gguf_moe_expert_off) + u64(n_cpu * 2))) = id
				*(&f32(cp + u64(gguf_moe_weight_off) + u64(n_cpu * 4))) = wv
				n_cpu++
			}
		}
	}
	if prof.track_on {
		pinnable := gt == .iq3_s && ut == .iq3_s && dt == .iq3_s
		unsafe {
			prof.moe_total += u64(top_k)
			if pinnable {
				prof.moe_pinnable += u64(top_k)
			}
			prof.moe_hits += u64(n_gpu)
			prof.ncpu_hist[n_cpu] += 1
		}
	}

	// GPU-pinned experts (all IQ3_S): gate/up -> SiLU -> down -> weighted sum.
	// Enqueued on compute before the CPU pool call so the two run concurrently.
	if n_gpu > 0 {
		kt.qwen4_zero_f32(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, g.y_gpu,
			i32(d_model))!
		for k in 0 .. n_gpu {
			base := g.pin_slab + u64(gpu_slot[k]) * u64(gguf_pin_expert_bytes)
			gt0 := GpuTensor{
				d_ptr:  base
				n_in:   d_model
				n_out:  d_ff
				gtype:  .iq3_s
				nbytes: gguf_pin_proj_bytes
			}
			ut0 := GpuTensor{
				d_ptr:  base + gguf_pin_proj_bytes
				n_in:   d_model
				n_out:  d_ff
				gtype:  .iq3_s
				nbytes: gguf_pin_proj_bytes
			}
			dt0 := GpuTensor{
				d_ptr:  base + 2 * gguf_pin_proj_bytes
				n_in:   d_ff
				n_out:  d_model
				gtype:  .iq3_s
				nbytes: gguf_pin_proj_bytes
			}
			gguf_gemv(drv, kt, &gt0, 0, q8, d8, s8, g.g_gate, stream)!
			gguf_gemv(drv, kt, &ut0, 0, q8, d8, s8, g.g_up, stream)!
			kt.qwen4_swiglu_f32(drv, u32(cdiv(d_ff, 256)), 1, 1, 256, 1, 1, 0, stream, g.g_gate,
				g.g_up, g.g_mid, d_ff)!
			kt.qwen4_quant_q8_1(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.g_mid, g.g_q8, g.g_d8,
				g.g_s8, i32(d_ff))!
			gguf_gemv(drv, kt, &dt0, 0, g.g_q8, g.g_d8, g.g_s8, g.g_dn, stream)!
			kt.qwen4_axpy_f32(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, g.y_gpu,
				g.g_dn, gpu_w[k], i32(d_model))!
		}
	}

	// Routed CPU misses on the 6-thread pool (runs while the GPU works above).
	rc := C.avx2_moe_layer_gguf_n(g.pool, g.h_pkt_cpu, n_cpu, gp, i32(gt.id()), up, i32(ut.id()),
		dp, i32(dt.id()), g.h_y)
	t_c1 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }
	if rc != 0 {
		return error('avx2_moe_layer_gguf_n rc=${rc}')
	}
	drv.memcpy_htod_async(g.d_y, g.h_y, u64(d_model) * 4, dma)!
	drv.event_record(g.ev1, dma)!
	drv.stream_wait_event(stream, g.ev1)!
	kt.qwen4_add_residual(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, g.sdown,
		g.d_y, out_ptr, d_model)!
	if n_gpu > 0 {
		kt.qwen4_add_residual(drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, stream, out_ptr,
			g.y_gpu, out_ptr, d_model)!
	}
	t_g1 := if prof.prof_on { C.qw4_now_us() } else { u64(0) }
	if prof.prof_on {
		unsafe {
			prof.moe_gpu += (t_c0 - t_g0) + (t_g1 - t_c1)
			prof.moe_cpu += t_c1 - t_c0
		}
	}
}

// ------------------------------------------------------------------ GDN CLI

pub fn cmd_gguf_gdn(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-gdn <file.gguf> <t0,t1,...> <out_dir>')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[1].split(',') {
		toks << s.int()
	}
	run_gguf_gdn_cli(rest[0], toks, rest[2]) or {
		eprintln('GGUF GDN FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_gdn_cli(path string, toks []int, out_dir string) ! {
	if toks.len == 0 {
		return error('gguf-gdn: empty token list')
	}
	println('GGUF GDN')
	g := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := g.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-gdn: no token_embd.weight')
	}
	m.embed_dim = int(g.tensors[ei].dims[0])
	tok_rows := int(g.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-gdn: token ${t} out of range [0, ${tok_rows})')
		}
	}

	qkv_gate := m.gt('blk.0.attn_qkv_gate.weight')!
	beta_alpha := m.gt('blk.0.ssm_beta_alpha.weight')!
	ssm_a := m.gt('blk.0.ssm_a')!
	ssm_dt := m.gt('blk.0.ssm_dt.bias')!
	ssm_conv := m.gt('blk.0.ssm_conv1d.weight')!
	ssm_norm := m.gt('blk.0.ssm_norm.weight')!
	ssm_out := m.gt('blk.0.ssm_out.weight')!

	gdn := gguf_gdn_alloc(&drv)!
	stream := drv.stream_create()!
	gguf_gdn_reset(&drv, &kt, &gdn, stream)!
	drv.stream_sync(stream)!

	hos := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	// One pinned row per token: overwriting a single staging row on the host while
	// its async HtoD is still in flight would race the upload.
	h_xs := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	for step, tok in toks {
		m.embed_row(tok, unsafe { &f32(u64(h_xs) + u64(step * d_model) * 4) })
	}
	for step, _ in toks {
		drv.memcpy_htod_async(gdn.x_in, unsafe { voidptr(u64(h_xs) + u64(step * d_model) * 4) },
			u64(d_model) * 4, stream)!
		gguf_gdn_step(&drv, &kt, &gdn, &qkv_gate, &beta_alpha, &ssm_a, &ssm_dt, &ssm_conv,
			&ssm_norm, &ssm_out, gdn.x_in, gdn.out, gdn.state, gdn.ring, stream)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(hos) + u64(step * d_model) * 4) }, gdn.out,
			u64(d_model) * 4, stream)!
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/gdn_${step}.f32'.str,
			unsafe { voidptr(u64(hos) + u64(step * d_model) * 4) }, u64(d_model) * 4)
	}
	drv.host_free(h_xs)
	drv.host_free(hos)
	gguf_gdn_free(&drv, &gdn)
	m.free_host()
	println('GGUF GDN PASS steps=${toks.len}')
}

// ------------------------------------------------------------------ QSA CLI

pub fn cmd_gguf_qsa(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-qsa <file.gguf> <t0,t1,...> <out_dir>')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[1].split(',') {
		toks << s.int()
	}
	run_gguf_qsa_cli(rest[0], toks, rest[2]) or {
		eprintln('GGUF QSA FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_qsa_cli(path string, toks []int, out_dir string) ! {
	if toks.len == 0 {
		return error('gguf-qsa: empty token list')
	}
	println('GGUF QSA')
	gf := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-qsa: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])
	tok_rows := int(gf.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-qsa: token ${t} out of range [0, ${tok_rows})')
		}
	}
	theta := if gf.rope_freq_base != 0 { gf.rope_freq_base } else { 10000000.0 }

	attn_q := m.gt('blk.3.attn_q.weight')!
	attn_k := m.gt('blk.3.attn_k.weight')!
	attn_v := m.gt('blk.3.attn_v.weight')!
	attn_output := m.gt('blk.3.attn_output.weight')!
	q_norm := m.gt('blk.3.attn_q_norm.weight')!
	k_norm := m.gt('blk.3.attn_k_norm.weight')!
	idx_q_proj := m.gt('blk.3.indexer.q_proj.weight')!
	idx_k_proj := m.gt('blk.3.indexer.k_proj.weight')!
	idx_q_norm := m.gt('blk.3.indexer.q_norm.weight')!
	idx_k_norm := m.gt('blk.3.indexer.k_norm.weight')!

	qsa := gguf_qsa_alloc(&drv, toks.len)!
	stream := drv.stream_create()!
	gguf_qsa_reset(&drv, &kt, &qsa, toks.len, stream)!
	drv.stream_sync(stream)!

	for step, tok in toks {
		m.embed_row(tok, unsafe { &f32(u64(qsa.x_rows) + u64(step * d_model) * 4) })
	}
	for step, _ in toks {
		drv.memcpy_htod_async(qsa.xdev, unsafe { voidptr(u64(qsa.x_rows) + u64(step * d_model) * 4) },
			u64(d_model) * 4, stream)!
		gguf_qsa_step(&drv, &kt, &qsa, &attn_q, &attn_k, &attn_v, &attn_output, &q_norm,
			&k_norm, &idx_q_proj, &idx_k_proj, &idx_q_norm, &idx_k_norm, qsa.xdev, qsa.outdev,
			step, theta, qsa.kv_k, qsa.kv_v, qsa.idx_c, qsa.idx_rl, stream)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(qsa.out_rows) + u64(step * d_model) * 4) },
			qsa.outdev, u64(d_model) * 4, stream)!
	}
	ng := toks.len / indexer_ratio
	if ng > 0 {
		drv.memcpy_dtoh_async(qsa.idx_h, qsa.idx_c, u64(ng * indexer_head_dim) * 4, stream)!
		drv.memcpy_dtoh_async(qsa.score_h, qsa.scores, u64(ng) * 4, stream)!
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/out_${step}.f32'.str,
			unsafe { voidptr(u64(qsa.out_rows) + u64(step * d_model) * 4) }, u64(d_model) * 4)
	}
	if ng > 0 {
		_ = C.qw4_write_file('${out_dir}/idx.f32'.str, qsa.idx_h,
			u64(ng * indexer_head_dim) * 4)
		_ = C.qw4_write_file('${out_dir}/scores.f32'.str, qsa.score_h, u64(ng) * 4)
	}
	gguf_qsa_free(&drv, &qsa)
	m.free_host()
	println('GGUF QSA PASS steps=${toks.len} groups=${ng}')
}

// ------------------------------------------------------------------ PLE CLI

pub fn cmd_gguf_ple(rest []string) {
	if rest.len < 4 {
		println('usage: --gguf-ple <file.gguf> <engram|-> <t0,t1,...> <out_dir>')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[2].split(',') {
		toks << s.int()
	}
	run_gguf_ple_cli(rest[0], rest[1], toks, rest[3]) or {
		eprintln('GGUF PLE FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_ple_cli(path string, engram_path string, toks []int, out_dir string) ! {
	if toks.len == 0 {
		return error('gguf-ple: empty token list')
	}
	println('GGUF PLE')
	gf := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-ple: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])
	tok_rows := int(gf.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-ple: token ${t} out of range [0, ${tok_rows})')
		}
	}

	key_t := m.gt('blk.1.ple_key.weight')!
	val_t := m.gt('blk.1.ple_value.weight')!
	nk := m.gt('blk.1.ple_norm_key.weight')!
	nq := m.gt('blk.1.ple_norm_query.weight')!
	nc := m.gt('blk.1.ple_norm_conv.weight')!
	cw := m.gt('blk.1.ple_conv1d.weight')!

	mut ple := gguf_ple_alloc(&drv, toks.len)!
	stream := drv.stream_create()!
	gguf_ple_conv_w(&drv, &cw, &ple)!

	ple.mult[0] = u64(ple_layer_multipliers[0])
	ple.mult[1] = u64(ple_layer_multipliers[1])
	ple.mult[2] = u64(ple_layer_multipliers[2])
	if gf.ple_layer_multipliers.len >= 3 {
		ple.mult[0] = u64(gf.ple_layer_multipliers[0])
		ple.mult[1] = u64(gf.ple_layer_multipliers[1])
		ple.mult[2] = u64(gf.ple_layer_multipliers[2])
	}
	for h in 0 .. ngram_heads {
		ple.offs[h] = ngram_head_offsets[h]
		ple.sizes[h] = ngram_head_vocab_sizes[h]
		if gf.ple_head_offsets.len >= ngram_heads {
			ple.offs[h] = gf.ple_head_offsets[h]
		}
		if gf.ple_head_vocab_sizes.len >= ngram_heads {
			ple.sizes[h] = gf.ple_head_vocab_sizes[h]
		}
	}
	ple.pad = if gf.eos_token_id > 0 { u32(gf.eos_token_id) } else { engram_pad_token }

	if engram_path != '-' && engram_path != '' && engram_path != 'none' {
		ple.io = engram_io_open(engram_path, voidptr(0))!
		ple.has_engram = true
	}
	ple.reset(&drv, &kt, stream)!
	drv.stream_sync(stream)!

	hcsz := u64(hc_streams * d_model)
	for step, tok in toks {
		m.embed_row_broadcast(tok, unsafe { &f32(u64(ple.h_h) + u64(step) * hcsz * 4) },
			hc_streams)
	}
	for step, tok in toks {
		drv.memcpy_htod_async(ple.hdev, unsafe { voidptr(u64(ple.h_h) + u64(step) * hcsz * 4) },
			hcsz * 4, stream)!
		ple.submit(u32(tok), step)!
		ple.inject(&drv, &kt, &key_t, &val_t, &nk, &nq, &nc, ple.hdev, stream)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(ple.h_out) + u64(step) * hcsz * 4) }, ple.hdev,
			hcsz * 4, stream)!
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/H_${step}.f32'.str,
			unsafe { voidptr(u64(ple.h_out) + u64(step) * hcsz * 4) }, hcsz * 4)
	}
	if ple.has_engram {
		ple.io.close()
	}
	gguf_ple_free(&drv, &ple)
	m.free_host()
	println('GGUF PLE PASS steps=${toks.len} engram=${ple.has_engram}')
}

// ------------------------------------------------------------------ MoE CLI

pub fn cmd_gguf_moe(rest []string) {
	if rest.len < 3 {
		println('usage: --gguf-moe <file.gguf> <t0,t1,...> <out_dir> [threads]')
		exit(2)
	}
	mut toks := []int{}
	for s in rest[1].split(',') {
		toks << s.int()
	}
	mut threads := expert_threads()
	if rest.len >= 4 {
		threads = rest[3].int()
	}
	run_gguf_moe_cli(rest[0], toks, rest[2], threads) or {
		eprintln('GGUF MOE FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_moe_cli(path string, toks []int, out_dir string, threads int) ! {
	if toks.len == 0 {
		return error('gguf-moe: empty token list')
	}
	println('GGUF MOE')
	gf := gguf_open(path)!
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf-moe: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])
	tok_rows := int(gf.tensors[ei].dims[1])
	for t in toks {
		if t < 0 || t >= tok_rows {
			return error('gguf-moe: token ${t} out of range [0, ${tok_rows})')
		}
	}

	gate_inp := m.gt('blk.0.ffn_gate_inp.weight')!
	gate_inp_shexp := m.gt('blk.0.ffn_gate_inp_shexp.weight')!
	gate_sh := m.gt('blk.0.ffn_gate_shexp.weight')!
	up_sh := m.gt('blk.0.ffn_up_shexp.weight')!
	down_sh := m.gt('blk.0.ffn_down_shexp.weight')!
	gp := m.routed_ptr('blk.0.ffn_gate_exps.weight')!
	gt := m.routed_gtype('blk.0.ffn_gate_exps.weight')
	up := m.routed_ptr('blk.0.ffn_up_exps.weight')!
	ut := m.routed_gtype('blk.0.ffn_up_exps.weight')
	dp := m.routed_ptr('blk.0.ffn_down_exps.weight')!
	dt := m.routed_gtype('blk.0.ffn_down_exps.weight')

	moe := gguf_moe_alloc(&drv, threads)!
	moe_prof := GgufProf{}
	stream := drv.stream_create()!
	dma := drv.stream_create()!

	h_xs := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	h_outs := drv.host_alloc(u64(toks.len * d_model) * 4, 0)!
	h_pkts := drv.host_alloc(u64(toks.len * gguf_moe_packet_bytes), 0)!
	for step, tok in toks {
		m.embed_row(tok, unsafe { &f32(u64(h_xs) + u64(step * d_model) * 4) })
	}
	for step, _ in toks {
		drv.memcpy_htod_async(moe.x_in, unsafe { voidptr(u64(h_xs) + u64(step * d_model) * 4) },
			u64(d_model) * 4, stream)!
		gguf_moe_step(&drv, &kt, &moe, 0, &gate_inp, &gate_inp_shexp, &gate_sh, &up_sh,
			&down_sh, gp, gt, up, ut, dp, dt, moe.x_in, moe.out, stream, dma, &moe_prof)!
		drv.memcpy_dtoh_async(unsafe { voidptr(u64(h_outs) + u64(step * d_model) * 4) },
			moe.out, u64(d_model) * 4, stream)!
		// the step drained the packet DtoH; copy it into this step's slot
		sp := unsafe { &u8(moe.h_pkt) }
		dstp := unsafe { &u8(u64(h_pkts) + u64(step * gguf_moe_packet_bytes)) }
		for i in 0 .. gguf_moe_packet_bytes {
			unsafe {
				dstp[i] = sp[i]
			}
		}
	}
	drv.stream_sync(stream)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for step in 0 .. toks.len {
		_ = C.qw4_write_file('${out_dir}/out_${step}.f32'.str,
			unsafe { voidptr(u64(h_outs) + u64(step * d_model) * 4) }, u64(d_model) * 4)
		_ = C.qw4_write_file('${out_dir}/pkt_${step}.bin'.str,
			unsafe { voidptr(u64(h_pkts) + u64(step * gguf_moe_packet_bytes)) },
			u64(gguf_moe_packet_bytes))
	}
	gguf_moe_free(&drv, &moe)
	drv.host_free(h_xs)
	drv.host_free(h_outs)
	drv.host_free(h_pkts)
	m.free_host()
	println('GGUF MOE PASS steps=${toks.len} threads=${threads}')
}


// ============================================================ full runtime

pub struct GgufProf {
pub mut:
	prof_on bool
	ple     u64
	hc      u64
	gdn     u64
	qsa     u64
	moe_gpu u64
	moe_cpu u64
	head    u64
	// argmax + logits D2H + stream sync (outside the `head` gemv bucket)
	head_sync u64
	// Pinned-expert hit accounting (--gguf-profile), decode steps only.
	track_on     bool
	moe_hits     u64
	moe_pinnable u64 // routed calls on full-IQ3_S (pinnable) layers
	moe_total    u64 // routed calls on all 40 layers
	ncpu_hist    [9]u64
}

fn (mut p GgufProf) reset() {
	p.ple = 0
	p.hc = 0
	p.gdn = 0
	p.qsa = 0
	p.moe_gpu = 0
	p.moe_cpu = 0
	p.head = 0
	p.head_sync = 0
}

struct GgufLayer {
mut:
	is_gdn   bool
	kind_idx int
	an   GpuTensor
	adi  GpuTensor
	au   GpuTensor
	hn   GpuTensor
	hdi  GpuTensor
	hu   GpuTensor
	ginp GpuTensor
	gins GpuTensor
	gsh  GpuTensor
	ush  GpuTensor
	dsh  GpuTensor
	gp voidptr
	gt GgmlType
	up voidptr
	ut GgmlType
	dp voidptr
	dt GgmlType
	qkv   GpuTensor
	ba    GpuTensor
	sa    GpuTensor
	sdt   GpuTensor
	sconv GpuTensor
	snrm  GpuTensor
	sout  GpuTensor
	aq  GpuTensor
	ak  GpuTensor
	av  GpuTensor
	ao  GpuTensor
	qn  GpuTensor
	kn  GpuTensor
	iq  GpuTensor
	ik  GpuTensor
	iqn GpuTensor
	ikn GpuTensor
	pk  GpuTensor
	pv  GpuTensor
	pnk GpuTensor
	pnq GpuTensor
	pnc GpuTensor
}

pub struct GgufRuntime {
pub mut:
	m        GgufModel
	drv      CudaDriver
	kt       KernelTable
	layers   []GgufLayer
	n_gdn    int
	n_qsa    int
	vsize    int
	ctx_cap  int
	theta    f64
	pos      int
	stream   voidptr
	dma      voidptr
	hc       GgufScratch
	gdn      GgufGdn
	qsa      GgufQsa
	ple      GgufPle
	moe      GgufMoe
	y_attn   u64
	gdn_state u64
	gdn_ring  u64
	qsa_kvk   u64
	qsa_kvv   u64
	qsa_idx   u64
	qsa_roll  u64
	ohc_norm GpuTensor
	ohc_down GpuTensor
	ohc_up   GpuTensor
	out_w    GpuTensor
	argmax   u64
	h_argmax voidptr
	h_logits voidptr
	rng      [4]u64
	prof     GgufProf
	prefix   PrefixCache
	// Chunked (layer-major) prefill scratch. Lazy; B scoped to the current chunk.
	chunk_cap    int
	chunk_h      u64 // [B][hc_streams*d_model] f32
	chunk_pkts   voidptr // [B] MoeDispatchPacket
	chunk_shared voidptr // [B][d_model] f32 (host)
	chunk_routed voidptr // [B][d_model] f32 (host)
}

fn gguf_layer_is_gdn(m &GgufModel, l int) bool {
	return 'blk.${l}.attn_qkv_gate.weight' in m.by_name
}

struct GgufPin {
mut:
	layer  int
	expert int
	count  int
}

// Locate a router-frequency table when the user did not pass --gguf-pin-order:
// a sibling of the model file first, then the repo's committed tools/data copy.
fn gguf_pin_discover(model_path string) string {
	mut cands := []string{}
	if model_path != '' {
		cands << os.join_path(os.dir(model_path), 'iq3_router_freq.txt')
	}
	cands << 'tools/data/iq3_router_freq.txt'
	exe := os.executable()
	if exe != '' {
		cands << os.join_path(os.dir(os.dir(exe)), 'tools/data/iq3_router_freq.txt')
	}
	for c in cands {
		if os.exists(c) {
			return c
		}
	}
	return ''
}

// Pin full-IQ3_S routed experts into spare VRAM so `gguf_moe_step` can run them
// on the GPU alongside the shared expert, concurrently with the CPU misses.
// `pin_mb < 0` auto-sizes from free VRAM minus a 384 MiB driver/desktop reserve;
// `pin_mb == 0` disables pinning. When `order_path` is empty we auto-discover a
// `layer expert [count]` frequency table (sibling of the model, or
// `tools/data/iq3_router_freq.txt`), and fall back to the first K experts of
// every full-IQ3_S layer only when an explicit `--gguf-pin-mb N>0` was given.
fn gguf_moe_pin(mut g GgufMoe, m &GgufModel, layers []GgufLayer, drv &CudaDriver,
	pin_mb int, order_path string) ! {
	if pin_mb == 0 {
		return
	}
	mut op := order_path
	if op == '' {
		op = gguf_pin_discover(m.path)
	}
	// Default auto with no frequency table: do not spend VRAM on a ~0%-hit-rate
	// uniform fallback. An explicit --gguf-pin-mb N>0 still opts into uniform.
	if op == '' && pin_mb < 0 {
		println('  pin: no router-frequency table and no explicit --gguf-pin-mb; pinning off')
		return
	}
	mut full := []int{}
	for l, ly in layers {
		if ly.gt == .iq3_s && ly.ut == .iq3_s && ly.dt == .iq3_s {
			full << l
		}
	}
	if full.len == 0 {
		println('  pin: no full-IQ3_S layers; skipping')
		return
	}
	mi := drv.mem_get_info()!
	reserve := u64(384) * 1024 * 1024
	mut budget := if pin_mb > 0 { u64(pin_mb) * 1024 * 1024 } else { u64(0) }
	if pin_mb <= 0 || budget + reserve > mi.free {
		budget = if mi.free > reserve { mi.free - reserve } else { u64(0) }
	}
	n_slots := int(budget / u64(gguf_pin_expert_bytes))
	if n_slots <= 0 {
		println('  pin: budget too small (free=${f64(mi.free) / 1048576.0:.0f} MiB); skipping')
		return
	}
	mut pins := []GgufPin{}
	if op != '' && os.exists(op) {
		mut seen := map[string]bool{}
		for line in os.read_lines(op)! {
			t := line.trim_space()
			if t == '' || t.starts_with('#') {
				continue
			}
			parts := t.split_by_space()
			if parts.len < 2 {
				continue
			}
			l := parts[0].int()
			e := parts[1].int()
			c := if parts.len >= 3 { parts[2].int() } else { 1 }
			if l < 0 || l >= layers.len || e < 0 || e >= n_experts {
				continue
			}
			ly := layers[l]
			if !(ly.gt == .iq3_s && ly.ut == .iq3_s && ly.dt == .iq3_s) {
				continue
			}
			key := '${l}:${e}'
			if key in seen {
				continue
			}
			seen[key] = true
			pins << GgufPin{
				layer:  l
				expert: e
				count:  c
			}
		}
		// Selection sort by descending frequency (avoid a std sort dependency).
		for i in 0 .. pins.len {
			mut bi := i
			for j in i + 1 .. pins.len {
				if pins[j].count > pins[bi].count {
					bi = j
				}
			}
			if bi != i {
				tmp := pins[i]
				pins[i] = pins[bi]
				pins[bi] = tmp
			}
		}
	}
	if pins.len == 0 {
		mut per := n_slots / full.len
		if per > n_experts {
			per = n_experts
		}
		rem := n_slots - per * full.len
		for idx, l in full {
			k := per + if idx < rem { 1 } else { 0 }
			for e in 0 .. k {
				pins << GgufPin{
					layer:  l
					expert: e
				}
			}
		}
	}
	if pins.len > n_slots {
		pins = pins[..n_slots]
	}
	if pins.len == 0 {
		println('  pin: 0 experts selected; skipping')
		return
	}

	g.pin_slab = drv.mem_alloc(u64(pins.len) * u64(gguf_pin_expert_bytes))!
	g_stride := u64(d_ff) * u64(d_model / 256) * 110
	u_stride := g_stride
	d_stride := u64(d_model) * u64(d_ff / 256) * 110
	for slot, ps in pins {
		gp := m.routed_ptr('blk.${ps.layer}.ffn_gate_exps.weight')!
		up := m.routed_ptr('blk.${ps.layer}.ffn_up_exps.weight')!
		dp := m.routed_ptr('blk.${ps.layer}.ffn_down_exps.weight')!
		dst := g.pin_slab + u64(slot) * u64(gguf_pin_expert_bytes)
		drv.memcpy_htod(dst, unsafe { voidptr(u64(gp) + u64(ps.expert) * g_stride) },
			g_stride)!
		drv.memcpy_htod(dst + g_stride, unsafe { voidptr(u64(up) + u64(ps.expert) * u_stride) },
			u_stride)!
		drv.memcpy_htod(dst + g_stride + u_stride, unsafe {
			voidptr(u64(dp) + u64(ps.expert) * d_stride)
		}, d_stride)!
		g.pin_slot[ps.layer * 256 + ps.expert] = i32(slot)
	}
	g.pin_count = pins.len
	g.pin_per_layer = pins.len / full.len
	println('  pin: experts=${pins.len} layers=${full.len} (~${g.pin_per_layer}/layer) slab=${f64(u64(pins.len) * u64(gguf_pin_expert_bytes)) / 1048576.0:.1f} MiB order=${op}')
}

fn gguf_strip_chunk(rest []string) ([]string, int) {
	mut out := []string{}
	mut b := 1
	mut i := 0
	for i < rest.len {
		if rest[i] == '--gguf-prefill-chunk' && i + 1 < rest.len {
			b = rest[i + 1].int()
			i += 2
		} else {
			out << rest[i]
			i++
		}
	}
	return out, b
}

// Prefill a prompt either per token (chunk_b <= 1) or in layer-major chunks that
// use the grouped CPU MoE. Returns the sampled token after the final prompt token.
fn gguf_prefill_range(mut rt GgufRuntime, ids []int, chunk_b int) !u32 {
	mut uids := []u32{cap: ids.len}
	for id in ids {
		uids << u32(id)
	}
	if chunk_b <= 1 || uids.len <= 1 {
		mut last := u32(0)
		for i, id in uids {
			last = rt.forward_token(id, f32(0), i == uids.len - 1)!
		}
		return last
	}
	mut last := u32(0)
	mut i := 0
	for i < uids.len {
		rem := uids.len - i
		b := if rem < chunk_b { rem } else { chunk_b }
		mut chunk := []u32{cap: b}
		for j in i .. i + b {
			chunk << uids[j]
		}
		last = rt.forward_prefill_chunk(chunk, i + b >= uids.len)!
		i += b
	}
	return last
}

// Routed-expert pool size for the CLI verbs that take no thread argument.
fn expert_threads() int {
	n := os.getenv('QWEN4_EXPERT_THREADS').int()
	return if n > 0 { n } else { default_expert_threads }
}

fn gguf_extract_pin(rest []string) ([]string, int, string) {
	mut out := []string{}
	mut pm := default_pin_mb
	mut po := ''
	mut i := 0
	for i < rest.len {
		if rest[i] == '--gguf-pin-mb' && i + 1 < rest.len {
			pm = rest[i + 1].int()
			i += 2
		} else if rest[i] == '--gguf-pin-order' && i + 1 < rest.len {
			po = rest[i + 1]
			i += 2
		} else {
			out << rest[i]
			i++
		}
	}
	return out, pm, po
}

fn gguf_runtime_open(mut drv CudaDriver, kt KernelTable, path string, engram_path string,
	threads int, ctx_cap int, pin_mb int, pin_order string) !GgufRuntime {
	gf := gguf_open(path)!
	mut m := gguf_model_open(path, &drv, &kt)!
	ei := gf.find('token_embd.weight')
	if ei < 0 {
		return error('gguf runtime: no token_embd.weight')
	}
	m.embed_dim = int(gf.tensors[ei].dims[0])

	mut nl := int(gf.block_count) - 1
	if nl <= 0 || nl > 40 {
		nl = 0
		for l in 0 .. 40 {
			if gguf_layer_is_gdn(&m, l) || 'blk.${l}.attn_q.weight' in m.by_name {
				nl = l + 1
			}
		}
	}
	if nl <= 0 {
		return error('gguf runtime: no layers found')
	}
	theta := if gf.rope_freq_base != 0 { gf.rope_freq_base } else { 10000000.0 }

	mut layers := []GgufLayer{cap: nl}
	mut n_gdn := 0
	mut n_qsa := 0
	for l in 0 .. nl {
		mut ly := GgufLayer{}
		ly.an = m.gt('blk.${l}.hc_attn_norm.weight')!
		ly.adi = m.gt('blk.${l}.hc_attn_down_inject.weight')!
		ly.au = m.gt('blk.${l}.hc_attn_up.weight')!
		ly.hn = m.gt('blk.${l}.hc_ffn_norm.weight')!
		ly.hdi = m.gt('blk.${l}.hc_ffn_down_inject.weight')!
		ly.hu = m.gt('blk.${l}.hc_ffn_up.weight')!
		ly.ginp = m.gt('blk.${l}.ffn_gate_inp.weight')!
		ly.gins = m.gt('blk.${l}.ffn_gate_inp_shexp.weight')!
		ly.gsh = m.gt('blk.${l}.ffn_gate_shexp.weight')!
		ly.ush = m.gt('blk.${l}.ffn_up_shexp.weight')!
		ly.dsh = m.gt('blk.${l}.ffn_down_shexp.weight')!
		ly.gp = m.routed_ptr('blk.${l}.ffn_gate_exps.weight')!
		ly.gt = m.routed_gtype('blk.${l}.ffn_gate_exps.weight')
		ly.up = m.routed_ptr('blk.${l}.ffn_up_exps.weight')!
		ly.ut = m.routed_gtype('blk.${l}.ffn_up_exps.weight')
		ly.dp = m.routed_ptr('blk.${l}.ffn_down_exps.weight')!
		ly.dt = m.routed_gtype('blk.${l}.ffn_down_exps.weight')
		if l == 1 && 'blk.1.ple_key.weight' in m.by_name {
			ly.pk = m.gt('blk.1.ple_key.weight')!
			ly.pv = m.gt('blk.1.ple_value.weight')!
			ly.pnk = m.gt('blk.1.ple_norm_key.weight')!
			ly.pnq = m.gt('blk.1.ple_norm_query.weight')!
			ly.pnc = m.gt('blk.1.ple_norm_conv.weight')!
		}
		if gguf_layer_is_gdn(&m, l) {
			ly.is_gdn = true
			ly.kind_idx = n_gdn
			n_gdn++
			ly.qkv = m.gt('blk.${l}.attn_qkv_gate.weight')!
			ly.ba = m.gt('blk.${l}.ssm_beta_alpha.weight')!
			ly.sa = m.gt('blk.${l}.ssm_a')!
			ly.sdt = m.gt('blk.${l}.ssm_dt.bias')!
			ly.sconv = m.gt('blk.${l}.ssm_conv1d.weight')!
			ly.snrm = m.gt('blk.${l}.ssm_norm.weight')!
			ly.sout = m.gt('blk.${l}.ssm_out.weight')!
		} else {
			ly.kind_idx = n_qsa
			n_qsa++
			ly.aq = m.gt('blk.${l}.attn_q.weight')!
			ly.ak = m.gt('blk.${l}.attn_k.weight')!
			ly.av = m.gt('blk.${l}.attn_v.weight')!
			ly.ao = m.gt('blk.${l}.attn_output.weight')!
			ly.qn = m.gt('blk.${l}.attn_q_norm.weight')!
			ly.kn = m.gt('blk.${l}.attn_k_norm.weight')!
			ly.iq = m.gt('blk.${l}.indexer.q_proj.weight')!
			ly.ik = m.gt('blk.${l}.indexer.k_proj.weight')!
			ly.iqn = m.gt('blk.${l}.indexer.q_norm.weight')!
			ly.ikn = m.gt('blk.${l}.indexer.k_norm.weight')!
		}
		layers << ly
	}

	vsize := m.gt('output.weight')!.n_out
	ohc_norm := m.gt('output_hc_norm.weight')!
	ohc_down := m.gt('output_hc_down.weight')!
	ohc_up := m.gt('output_hc_up.weight')!
	out_w := m.gt('output.weight')!

	hc := gguf_scratch_alloc(&drv, vsize)!
	gdn := gguf_gdn_alloc(&drv)!
	qsa := gguf_qsa_alloc(&drv, 1)!
	mut moe := gguf_moe_alloc(&drv, threads)!
	mut ple := gguf_ple_alloc(&drv, 1)!

	ple.mult[0] = u64(ple_layer_multipliers[0])
	ple.mult[1] = u64(ple_layer_multipliers[1])
	ple.mult[2] = u64(ple_layer_multipliers[2])
	if gf.ple_layer_multipliers.len >= 3 {
		ple.mult[0] = u64(gf.ple_layer_multipliers[0])
		ple.mult[1] = u64(gf.ple_layer_multipliers[1])
		ple.mult[2] = u64(gf.ple_layer_multipliers[2])
	}
	for h in 0 .. ngram_heads {
		ple.offs[h] = ngram_head_offsets[h]
		ple.sizes[h] = ngram_head_vocab_sizes[h]
		if gf.ple_head_offsets.len >= ngram_heads {
			ple.offs[h] = gf.ple_head_offsets[h]
		}
		if gf.ple_head_vocab_sizes.len >= ngram_heads {
			ple.sizes[h] = gf.ple_head_vocab_sizes[h]
		}
	}
	ple.pad = if gf.eos_token_id > 0 { u32(gf.eos_token_id) } else { engram_pad_token }
	if 'blk.1.ple_conv1d.weight' in m.by_name {
		cw := m.gt('blk.1.ple_conv1d.weight')!
		gguf_ple_conv_w(&drv, &cw, &ple)!
	}
	if engram_path != '' && engram_path != '-' && engram_path != 'none' {
		ple.io = engram_io_open(engram_path, voidptr(0))!
		ple.has_engram = true
	}

	cap := if ctx_cap > 0 { ctx_cap } else { m.plan.ctx }
	if cap < 1 {
		return error('gguf runtime: invalid context capacity ${cap}')
	}
	maxg := cap / indexer_ratio + 1
	state_stride := u64(gdn_hv * gdn_head_dim * gdn_head_dim)
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	ring_stride := u64(conv_dim0 * (gdn_conv_k - 1))
	qsa_kv_per := u64(cap) * u64(qsa_kv_token_bytes)
	ngd := u64(if n_gdn > 0 { n_gdn } else { 1 })
	nqs := u64(if n_qsa > 0 { n_qsa } else { 1 })

	gdn_state := drv.mem_alloc(ngd * state_stride * 4)!
	gdn_ring := drv.mem_alloc(ngd * ring_stride * 4)!
	qsa_kvk := drv.mem_alloc(nqs * qsa_kv_per)!
	qsa_kvv := drv.mem_alloc(nqs * qsa_kv_per)!
	qsa_idx := drv.mem_alloc(nqs * u64(maxg * indexer_head_dim) * 4)!
	qsa_roll := drv.mem_alloc(nqs * u64(indexer_head_dim) * 4)!
	y_attn := drv.mem_alloc(u64(d_model) * 4)!
	argmax := drv.mem_alloc(4)!
	h_argmax := drv.host_alloc(4, 0)!
	h_logits := drv.host_alloc(u64(vsize) * 4, 0)!
	stream := drv.stream_create()!
	dma := drv.stream_create()!

	gguf_moe_pin(mut moe, &m, layers, &drv, pin_mb, pin_order)!

	mut rt := GgufRuntime{
		m:          m
		drv:        drv
		kt:         kt
		layers:     layers
		n_gdn:      n_gdn
		n_qsa:      n_qsa
		vsize:      vsize
		ctx_cap:    cap
		theta:      theta
		pos:        0
		stream:     stream
		dma:        dma
		hc:         hc
		gdn:        gdn
		qsa:        qsa
		ple:        ple
		moe:        moe
		y_attn:     y_attn
		gdn_state:  gdn_state
		gdn_ring:   gdn_ring
		qsa_kvk:    qsa_kvk
		qsa_kvv:    qsa_kvv
		qsa_idx:    qsa_idx
		qsa_roll:   qsa_roll
		ohc_norm:   ohc_norm
		ohc_down:   ohc_down
		ohc_up:     ohc_up
		out_w:      out_w
		argmax:     argmax
		h_argmax:   h_argmax
		h_logits:   h_logits
	}
	for i in 0 .. 4 {
		rt.rng[i] = C.qw4_seed_word(session_seed, i)
	}
	rt.reset()!
	return rt
}

fn (mut rt GgufRuntime) reset() ! {
	drv := rt.drv
	kt := rt.kt
	rt.pos = 0
	ngd := if rt.n_gdn > 0 { rt.n_gdn } else { 1 }
	nqs := if rt.n_qsa > 0 { rt.n_qsa } else { 1 }
	state_n := ngd * gdn_hv * gdn_head_dim * gdn_head_dim
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	ring_n := ngd * conv_dim0 * (gdn_conv_k - 1)
	kt.qwen4_zero_f32(&drv, u32(cdiv(state_n, 256)), 1, 1, 256, 1, 1, 0, rt.stream,
		rt.gdn_state, i32(state_n))!
	kt.qwen4_zero_f32(&drv, u32(cdiv(ring_n, 256)), 1, 1, 256, 1, 1, 0, rt.stream,
		rt.gdn_ring, i32(ring_n))!
	kv_f := nqs * rt.ctx_cap * qsa_kv_token_bytes / 4
	kt.qwen4_zero_f32(&drv, u32(cdiv(kv_f, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_kvk,
		i32(kv_f))!
	kt.qwen4_zero_f32(&drv, u32(cdiv(kv_f, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_kvv,
		i32(kv_f))!
	maxg := rt.ctx_cap / indexer_ratio + 1
	idxf := nqs * maxg * indexer_head_dim
	kt.qwen4_zero_f32(&drv, u32(cdiv(idxf, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_idx,
		i32(idxf))!
	rollf := nqs * indexer_head_dim
	kt.qwen4_zero_f32(&drv, u32(cdiv(rollf, 256)), 1, 1, 256, 1, 1, 0, rt.stream, rt.qsa_roll,
		i32(rollf))!
	rt.ple.reset(&drv, &kt, rt.stream)!
	drv.stream_sync(rt.stream)!
}

fn (mut rt GgufRuntime) reseed(seed u64) {
	for i in 0 .. 4 {
		rt.rng[i] = C.qw4_seed_word(seed, i)
	}
}

// ------------------------------------------------------------ prefix cache
//
// Mirrors the `.q4e` prefix cache (src/prefix_cache.v): the four recurrent
// regions that cannot be reconstructed are snapshotted, while the positional QSA
// KV/indexer-K stay in place and are overwritten from the resume point.

fn gguf_prefix_sizes(rt &GgufRuntime) PrefixSizes {
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	return PrefixSizes{
		gdn:      u64(rt.n_gdn) * u64(gdn_hv) * u64(gdn_head_dim) * u64(gdn_head_dim) * 4
		conv:     u64(rt.n_gdn) * u64(conv_dim0) * u64(gdn_conv_k - 1) * 4
		ple_conv: u64(hc_streams) * u64(d_model) * 9 * 4
		idx_roll: u64(rt.n_qsa) * u64(indexer_head_dim) * 4
		qsa_kv:   u64(rt.n_qsa) * u64(rt.ctx_cap) * u64(qsa_kv_token_bytes) * 2
		qsa_idx:  u64(rt.n_qsa) * u64(rt.ctx_cap / indexer_ratio + 1) * u64(indexer_head_dim) * 4
	}
}

fn (mut rt GgufRuntime) clear_prefix_cache() {
	rt.prefix.index.clear()
	rt.prefix.cached.clear()
	for i in 0 .. prefix.max_snapshots {
		mut s := &rt.prefix.snaps[i]
		s.valid = false
		s.tokens.clear()
	}
}

fn (mut rt GgufRuntime) remember_prompt(ids []u32) {
	if !rt.prefix.enabled {
		return
	}
	rt.prefix.cached.clear()
	rt.prefix.cached << ids
}

fn (mut rt GgufRuntime) remember_forwarded(id u32) {
	if !rt.prefix.enabled {
		return
	}
	rt.prefix.cached << id
}

fn (mut rt GgufRuntime) take_prefix_snapshot(pos int, system bool, tokens []u32) ! {
	rt.take_prefix_snapshot_internal(pos, system, tokens, false)!
}

fn (mut rt GgufRuntime) take_prefix_snapshot_manual(pos int, system bool, tokens []u32) ! {
	rt.take_prefix_snapshot_internal(pos, system, tokens, true)!
}

fn (mut rt GgufRuntime) take_prefix_snapshot_internal(pos int, system bool, tokens []u32,
	force bool) ! {
	if !rt.prefix.enabled || pos <= 0 || pos > rt.ctx_cap {
		return
	}
	if !force && !system && rt.prefix.other_shape {
		return
	}
	if !force && rt.prefix.min_snap_tokens > 0 && pos < rt.prefix.min_snap_tokens {
		return
	}
	if tokens.len < pos {
		return
	}
	slot := rt.prefix.index.add(pos, system, rt.prefix.req_shape)
	if slot < 0 {
		// Keeping a longer turn snapshot saves more future prefill.
		return
	}
	rt.prefix.ensure_slot(slot)!
	if !rt.prefix.snaps[slot].alloc {
		return error('prefix snapshot buffers are not allocated')
	}
	gdn := rt.gdn_state
	conv := rt.gdn_ring
	ple := rt.ple.conv_state
	idx := rt.qsa_roll
	drv := rt.drv
	stream := rt.stream
	rt.prefix.save_regions(slot, &drv, gdn, conv, ple, idx, rt.qsa_kvk, rt.qsa_kvv, rt.qsa_idx,
		stream)!
	mut snap := &rt.prefix.snaps[slot]
	snap.pos = pos
	snap.tok_hist = rt.ple.tok_hist
	snap.rng = rt.rng
	snap.tokens = tokens[0..pos].clone()
	snap.valid = true
	rt.prefix.disk_write(slot) or { println('prefix: disk snapshot skipped: ${err}') }
}

fn (mut rt GgufRuntime) restore_prefix_snapshot(slot int) ! {
	if !rt.prefix.snaps[slot].valid {
		return error('invalid prefix snapshot slot ${slot}')
	}
	gdn := rt.gdn_state
	conv := rt.gdn_ring
	ple := rt.ple.conv_state
	idx := rt.qsa_roll
	drv := rt.drv
	stream := rt.stream
	rt.prefix.load_regions(slot, &drv, gdn, conv, ple, idx, rt.qsa_kvk, rt.qsa_kvv, rt.qsa_idx,
		stream)!
	snap := &rt.prefix.snaps[slot]
	rt.ple.tok_hist = snap.tok_hist
	rt.rng = snap.rng
	rt.pos = snap.pos
}

/// Capture the current live token sequence (idle only). Manual capture bypasses
/// the tiny-request threshold so an explicit SAVE always produces a snapshot.
fn (mut rt GgufRuntime) cache_snapshot_current() ! {
	if rt.prefix.cached.len == 0 || rt.pos != rt.prefix.cached.len {
		return error('no live prefix to snapshot (pos=${rt.pos}, cached=${rt.prefix.cached.len})')
	}
	if prefix_snapshot_has(&rt.prefix, rt.pos, false, rt.prefix.cached) {
		return
	}
	rt.take_prefix_snapshot_manual(rt.pos, false, rt.prefix.cached)!
}

/// Restore a snapshot into live state and make its token prefix the live cache.
fn (mut rt GgufRuntime) cache_load(slot int) ! {
	if slot < 0 || slot >= prefix.max_snapshots || !rt.prefix.snaps[slot].valid {
		return error('invalid snapshot slot ${slot}')
	}
	rt.restore_prefix_snapshot(slot)!
	snap := &rt.prefix.snaps[slot]
	rt.prefix.cached.clear()
	rt.prefix.cached << snap.tokens[0..snap.pos]
}

fn (mut rt GgufRuntime) cache_pin(slot int, pinned bool) ! {
	if !rt.prefix.index.pin(slot, pinned) {
		return error('invalid snapshot slot ${slot}')
	}
}

fn (mut rt GgufRuntime) cache_drop(slot int) ! {
	if slot < 0 || slot >= prefix.max_snapshots || !rt.prefix.index.slots[slot].valid {
		return error('invalid snapshot slot ${slot}')
	}
	rt.prefix.release_slot(slot)
	rt.prefix.index.drop(slot)
}

fn (mut rt GgufRuntime) cache_clear_snapshots() {
	for i in 0 .. prefix.max_snapshots {
		rt.prefix.release_slot(i)
	}
	rt.prefix.index.clear()
}

fn (mut rt GgufRuntime) prepare_prefix(new_ids []u32) !PrefixPlan {
	mut plan := PrefixPlan{}
	if !rt.prefix.enabled {
		return plan
	}
	if new_ids.len == 0 {
		return error('prepare_prefix: empty prompt')
	}
	lcp := prefix.common_prefix(new_ids, rt.prefix.cached)
	plan.lcp = lcp
	cache_current := rt.prefix.cached.len > 0 && rt.pos == rt.prefix.cached.len
	if cache_current && lcp == rt.prefix.cached.len && new_ids.len > rt.prefix.cached.len {
		plan.start = rt.prefix.cached.len
		plan.hit = plan.start
		plan.source = 'exact'
		return plan
	}
	mut limit := new_ids.len - 1
	if limit < 0 {
		limit = 0
	}
	// Match by stored token prefix. Unrelated requests (e.g. title generation)
	// leave the conversation's snapshots intact, and a later turn restores the
	// best one even though the live `cached` sequence was replaced.
	if slot := best_matching_snapshot(&rt.prefix, new_ids, limit) {
		rt.restore_prefix_snapshot(slot)!
		plan.start = rt.prefix.snaps[slot].pos
		plan.hit = plan.start
		plan.restored = true
		plan.source = 'ram'
		return plan
	}
	// Warm-tier fallback: restore a matching disk snapshot after a restart.
	if idx := rt.prefix.disk_find_match(new_ids, limit) {
		pos := rt.restore_disk_entry(idx) or {
			println('prefix: disk restore failed: ${err}')
			0
		}
		if pos > 0 {
			plan.start = pos
			plan.hit = pos
			plan.lcp = pos
			plan.restored = true
			plan.source = 'disk'
			return plan
		}
	}
	if rt.prefix.disk_enabled && rt.prefix.disk_entries.len > 0 {
		println('prefix: disk no match (${rt.prefix.disk_diagnose(new_ids)})')
	}
	rt.reset()!
	plan.reset = true
	plan.source = 'cold'
	return plan
}

// Forward a range of prompt tokens; only the last samples when `sample_last`.
fn (mut rt GgufRuntime) prefill_ids(ids []u32, sample_last bool) !u32 {
	mut last := u32(0)
	for i, id in ids {
		last = rt.forward_token(id, f32(0), sample_last && i == ids.len - 1)!
	}
	return last
}

// ---------------------------------------------------- prefix parity self-check

struct PrefixResult {
mut:
	toks []u32
	sum  u64
}

// FNV-style checksum over the f32 logits bit patterns (device -> host, synced).
fn (mut rt GgufRuntime) logits_sum() !u64 {
	rt.drv.memcpy_dtoh_async(rt.h_logits, rt.hc.logits, u64(rt.vsize) * 4, rt.stream)!
	rt.drv.stream_sync(rt.stream)!
	p := unsafe { &u32(rt.h_logits) }
	mut s := u64(0)
	for i in 0 .. rt.vsize {
		s = s ^ u64(unsafe { p[i] })
		s = (s << 13) | (s >> 51)
	}
	return s
}

// Mirrors the UDS prefill split: state-only forward up to the system/tools
// boundary (snapshot there), then the rest with the final token sampled.
fn (mut rt GgufRuntime) prefix_prefill_check(prompt []u32, snapshot_at int) !u32 {
	plan := rt.prepare_prefix(prompt)!
	plen := prompt.len
	mut next := u32(0)
	mut system_taken := false
	if snapshot_at > plan.start && snapshot_at < plen {
		for _, id in prompt[plan.start..snapshot_at] {
			_ = rt.forward_token(id, f32(0), false)!
		}
		if !prefix_snapshot_has(&rt.prefix, snapshot_at, true, prompt) {
			rt.take_prefix_snapshot(snapshot_at, true, prompt)!
		}
		system_taken = true
		s := prompt[snapshot_at..]
		for i, id in s {
			next = rt.forward_token(id, f32(0), i == s.len - 1)!
		}
	} else {
		s := prompt[plan.start..]
		for i, id in s {
			next = rt.forward_token(id, f32(0), i == s.len - 1)!
		}
	}
	if snapshot_at > 0 && snapshot_at == plen && !system_taken {
		if !prefix_snapshot_has(&rt.prefix, snapshot_at, true, prompt) {
			rt.take_prefix_snapshot(snapshot_at, true, prompt)!
		}
	}
	rt.remember_prompt(prompt)
	return next
}

fn (mut rt GgufRuntime) cold_run(prompt []u32, n int) !PrefixResult {
	rt.reset()!
	rt.clear_prefix_cache()
	mut res := PrefixResult{}
	mut cur := u32(0)
	for i, id in prompt {
		cur = rt.forward_token(id, f32(0), i == prompt.len - 1)!
	}
	res.sum = rt.logits_sum()!
	for _ in 0 .. n {
		res.toks << cur
		prev := cur
		cur = rt.forward_token(prev, f32(0), true)!
		res.sum = res.sum ^ rt.logits_sum()!
		res.sum = (res.sum << 7) | (res.sum >> 57)
	}
	return res
}

fn (mut rt GgufRuntime) warm_run(prompt []u32, n int, snapshot_at int) !PrefixResult {
	mut res := PrefixResult{}
	mut cur := rt.prefix_prefill_check(prompt, snapshot_at)!
	res.sum = rt.logits_sum()!
	for _ in 0 .. n {
		res.toks << cur
		prev := cur
		cur = rt.forward_token(prev, f32(0), true)!
		rt.remember_forwarded(prev)
		res.sum = res.sum ^ rt.logits_sum()!
		res.sum = (res.sum << 7) | (res.sum >> 57)
	}
	if rt.pos > 0 {
		if !prefix_snapshot_has(&rt.prefix, rt.pos, false, rt.prefix.cached)
			&& !prefix_snapshot_has(&rt.prefix, rt.pos, true, rt.prefix.cached) {
			rt.take_prefix_snapshot(rt.pos, false, rt.prefix.cached)!
		}
	}
	return res
}

fn seq_ids(vc int, n int, mult int, add int) []u32 {
	mut a := []u32{}
	for i in 0 .. n {
		a << u32(1 + (i * mult + add) % (vc - 1))
	}
	return a
}

pub fn cmd_gguf_prefix_check(rest []string) {
	if rest.len < 1 {
		println('usage: --gguf-prefix-check <model.gguf> [engram| -] [ctx]')
		exit(2)
	}
	engram := if rest.len > 1 { rest[1] } else { '-' }
	ctx := if rest.len > 2 { rest[2].int() } else { 64 }
	run_gguf_prefix_check(rest[0], engram, ctx) or {
		eprintln('GGUF PREFIX CHECK FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_prefix_check(path string, engram string, ctx int) ! {
	println('GGUF PREFIX CHECK')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, expert_threads(), ctx, 0, '')!
	rt.prefix.init(rt.ctx_cap, gguf_prefix_sizes(rt))!
	vc := rt.vsize
	a := seq_ids(vc, 12, 3, 1)
	b := seq_ids(vc, 8, 5, 2)
	c := seq_ids(vc, 8, 7, 9)
	sys := 6
	n := 4

	mut pab := a.clone()
	pab << b
	cold1 := rt.cold_run(pab, n)!
	if cold1.sum == 0 {
		return error('logits checksum is zero (empty logits copy?)')
	}
	rt.clear_prefix_cache()
	_ = rt.warm_run(a, 0, sys)!
	// Advance the live position past the cached prefix WITHOUT remembering it, so
	// the next request takes the snapshot-restore path (KV up to the snapshot is
	// left intact, exactly as in production).
	_ = rt.forward_token(u32(1), f32(0), true)!
	warm1 := rt.warm_run(pab, n, sys)!
	if warm1.toks != cold1.toks || warm1.sum != cold1.sum {
		return error('warm-turn mismatch toks=${warm1.toks} cold=${cold1.toks} sum=${warm1.sum}/${cold1.sum}')
	}
	println('  warm-turn: ${warm1.toks.len} tokens + logits IDENTICAL')

	mut p3 := a[0..sys].clone()
	p3 << c
	cold2 := rt.cold_run(p3, n)!
	rt.clear_prefix_cache()
	_ = rt.warm_run(a, 0, sys)!
	warm2 := rt.warm_run(p3, n, sys)!
	if warm2.toks != cold2.toks || warm2.sum != cold2.sum {
		return error('divergent mismatch toks=${warm2.toks} cold=${cold2.toks}')
	}
	println('  divergent:  ${warm2.toks.len} tokens + logits IDENTICAL')

	p4 := a[0..8].clone()
	cold3 := rt.cold_run(p4, n)!
	rt.clear_prefix_cache()
	_ = rt.warm_run(a, 0, sys)!
	warm3 := rt.warm_run(p4, n, sys)!
	if warm3.toks != cold3.toks || warm3.sum != cold3.sum {
		return error('rewind mismatch toks=${warm3.toks} cold=${cold3.toks}')
	}
	println('  rewind:     ${warm3.toks.len} tokens + logits IDENTICAL')
	println('GGUF PREFIX CHECK PASS')
	rt.prefix.free()
}

fn (mut rt GgufRuntime) sample(temp f32) u32 {
	lg := unsafe { &f32(rt.h_logits) }
	mut mx := f32(-1.0e30)
	for i in 0 .. rt.vsize {
		v := unsafe { lg[i] }
		if v > mx {
			mx = v
		}
	}
	inv := f32(1.0) / temp
	mut sum := f64(0)
	for i in 0 .. rt.vsize {
		sum += f64(math.exp(f64((unsafe { lg[i] } - mx) * inv)))
	}
	u := f64(C.qw4_xoshiro_next(&rt.rng[0]) >> 11) * (1.0 / 9007199254740992.0) * sum
	mut acc := f64(0)
	for i in 0 .. rt.vsize {
		acc += f64(math.exp(f64((unsafe { lg[i] } - mx) * inv)))
		if acc >= u {
			return u32(i)
		}
	}
	return u32(rt.vsize - 1)
}

// Zero-alloc per-token forward. Returns the sampled token id.
// `need_logits=false` skips the final HC mixer + output head (used for prompt
// tokens that only need to advance the KV/GDN/PLE state); it returns 0.
fn (mut rt GgufRuntime) forward_token(tok u32, temp f32, need_logits bool) !u32 {
	if rt.pos >= rt.ctx_cap {
		return error('context limit reached (${rt.ctx_cap})')
	}
	drv := rt.drv
	kt := rt.kt
	stream := rt.stream
	dma := rt.dma
	hcsz := u64(hc_streams * d_model)

	rt.ple.submit(tok, rt.pos)!
	rt.m.embed_row_broadcast(int(tok), unsafe { &f32(rt.hc.h_emb) }, hc_streams)
	drv.memcpy_htod_async(rt.hc.h, rt.hc.h_emb, hcsz * 4, stream)!

	state_stride := u64(gdn_hv * gdn_head_dim * gdn_head_dim) * 4
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	ring_stride := u64(conv_dim0 * (gdn_conv_k - 1)) * 4
	kvper := u64(rt.ctx_cap) * u64(qsa_kv_token_bytes)
	maxg := rt.ctx_cap / indexer_ratio + 1

	for l in 0 .. rt.layers.len {
		ly := rt.layers[l]
		if l == 1 && rt.ple.has_engram {
			tp := C.qw4_now_us()
			rt.ple.inject(&drv, &kt, &ly.pk, &ly.pv, &ly.pnk, &ly.pnq, &ly.pnc, rt.hc.h,
				stream)!
			if rt.prof.prof_on {
				drv.stream_sync(stream)!
				rt.prof.ple += C.qw4_now_us() - tp
			}
		}
		// attention block
		th := C.qw4_now_us()
		gguf_hc_pre(&drv, &kt, &rt.hc, &ly.an, &ly.adi, &ly.au, rt.hc.h, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th
		}
		ta := C.qw4_now_us()
		if ly.is_gdn {
			state := rt.gdn_state + u64(ly.kind_idx) * state_stride
			ring := rt.gdn_ring + u64(ly.kind_idx) * ring_stride
			gguf_gdn_step(&drv, &kt, &rt.gdn, &ly.qkv, &ly.ba, &ly.sa, &ly.sdt, &ly.sconv,
				&ly.snrm, &ly.sout, rt.hc.mixed, rt.y_attn, state, ring, stream)!
		} else {
			kvk := rt.qsa_kvk + u64(ly.kind_idx) * kvper
			kvv := rt.qsa_kvv + u64(ly.kind_idx) * kvper
			idxc := rt.qsa_idx + u64(ly.kind_idx) * u64(maxg * indexer_head_dim) * 4
			idxrl := rt.qsa_roll + u64(ly.kind_idx) * u64(indexer_head_dim) * 4
			gguf_qsa_step(&drv, &kt, &rt.qsa, &ly.aq, &ly.ak, &ly.av, &ly.ao, &ly.qn, &ly.kn,
				&ly.iq, &ly.ik, &ly.iqn, &ly.ikn, rt.hc.mixed, rt.y_attn, rt.pos, rt.theta, kvk,
				kvv, idxc, idxrl, stream)!
		}
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			if ly.is_gdn {
				rt.prof.gdn += C.qw4_now_us() - ta
			} else {
				rt.prof.qsa += C.qw4_now_us() - ta
			}
		}
		th2 := C.qw4_now_us()
		gguf_hc_post(&drv, &kt, &rt.hc, rt.hc.h, rt.y_attn, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th2
		}
		// mlp block
		th3 := C.qw4_now_us()
		gguf_hc_pre(&drv, &kt, &rt.hc, &ly.hn, &ly.hdi, &ly.hu, rt.hc.h, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th3
		}
		gguf_moe_step(&drv, &kt, &rt.moe, l, &ly.ginp, &ly.gins, &ly.gsh, &ly.ush, &ly.dsh, ly.gp,
			ly.gt, ly.up, ly.ut, ly.dp, ly.dt, rt.hc.mixed, rt.moe.out, stream, dma, &rt.prof)!
		th4 := C.qw4_now_us()
		gguf_hc_post(&drv, &kt, &rt.hc, rt.hc.h, rt.moe.out, stream)!
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th4
		}
	}

	rt.pos++
	if !need_logits {
		return u32(0)
	}
	thead := C.qw4_now_us()
	gguf_hc_final(&drv, &kt, &rt.hc, &rt.ohc_norm, &rt.ohc_down, &rt.ohc_up, rt.hc.h,
		stream)!
	gguf_head(&drv, &kt, &rt.hc, &rt.out_w, stream)!
	if rt.prof.prof_on {
		drv.stream_sync(stream)!
		rt.prof.head += C.qw4_now_us() - thead
	}

	if temp <= f32(0) {
		ts := C.qw4_now_us()
		kt.qwen4_argmax_f32(&drv, 1, 1, 1, 256, 1, 1, 0, stream, rt.hc.logits, rt.argmax,
			rt.vsize)!
		drv.memcpy_dtoh_async(rt.h_argmax, rt.argmax, 4, stream)!
		drv.stream_sync(stream)!
		if rt.prof.prof_on {
			rt.prof.head_sync += C.qw4_now_us() - ts
		}
		return u32(unsafe { *&i32(rt.h_argmax) })
	}
	ts := C.qw4_now_us()
	drv.memcpy_dtoh_async(rt.h_logits, rt.hc.logits, u64(rt.vsize) * 4, stream)!
	drv.stream_sync(stream)!
	if rt.prof.prof_on {
		rt.prof.head_sync += C.qw4_now_us() - ts
	}
	return rt.sample(temp)
}

// ------------------------------------------------ chunked (layer-major) prefill
//
// Processes B prompt tokens layer-major: the dense/GDN/QSA/HC/shared kernels stay
// per-token (existing single-token scratch), while the routed experts for the whole
// chunk are handled by avx2_moe_chunk_gguf, which decodes each expert once across
// its token bucket. PLE stays strictly sequential (submit+inject per token at
// layer 1). State (GDN/conv, QSA KV at pos, tok_hist) evolves exactly as the
// per-token path, so logits/tokens match.

fn (mut rt GgufRuntime) ensure_chunk(b int) ! {
	if rt.chunk_cap >= b {
		return
	}
	hcb := u64(hc_streams * d_model) * 4
	if rt.chunk_h != 0 {
		rt.drv.mem_free(rt.chunk_h)
	}
	if rt.chunk_pkts != voidptr(0) {
		rt.drv.host_free(rt.chunk_pkts)
	}
	if rt.chunk_shared != voidptr(0) {
		rt.drv.host_free(rt.chunk_shared)
	}
	if rt.chunk_routed != voidptr(0) {
		rt.drv.host_free(rt.chunk_routed)
	}
	rt.chunk_h = rt.drv.mem_alloc(u64(b) * hcb)!
	rt.chunk_pkts = rt.drv.host_alloc(u64(b) * u64(gguf_moe_packet_bytes), 0)!
	rt.chunk_shared = rt.drv.host_alloc(u64(b) * u64(d_model) * 4, 0)!
	rt.chunk_routed = rt.drv.host_alloc(u64(b) * u64(d_model) * 4, 0)!
	rt.chunk_cap = b
}

// Router + shared expert for one token; packet -> g.h_pkt (dma), shared -> g.sdown.
fn gguf_moe_router_shared(drv &CudaDriver, kt &KernelTable, g &GgufMoe,
	gate_inp &GpuTensor, gate_inp_shexp &GpuTensor, gate_sh &GpuTensor, up_sh &GpuTensor,
	down_sh &GpuTensor, x_ptr u64, stream voidptr, dma voidptr) ! {
	q8 := g.d_pkt
	d8 := g.d_pkt + u64(d_model)
	s8 := g.d_pkt + u64(d_model + 256)
	kt.qwen4_quant_q8_1(drv, u32(cdiv(d_model / 32, 256)), 1, 1, 256, 1, 1, 0, stream, x_ptr,
		q8, d8, s8, i32(d_model))!
	gguf_gemv(drv, kt, gate_inp, x_ptr, 0, 0, 0, g.logits, stream)!
	kt.qwen4_router_top8(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.logits, g.d_pkt)!
	drv.event_record(g.ev0, stream)!
	drv.stream_wait_event(dma, g.ev0)!
	drv.memcpy_dtoh_async(g.h_pkt, g.d_pkt, u64(gguf_moe_packet_bytes), dma)!
	gguf_gemv(drv, kt, gate_sh, 0, q8, d8, s8, g.sg, stream)!
	gguf_gemv(drv, kt, up_sh, 0, q8, d8, s8, g.su, stream)!
	kt.qwen4_swiglu_f32(drv, u32(cdiv(d_ff, 256)), 1, 1, 256, 1, 1, 0, stream, g.sg, g.su,
		g.smid, d_ff)!
	kt.qwen4_quant_q8_1(drv, 1, 1, 1, 256, 1, 1, 0, stream, g.smid, g.q8, g.d8, g.s8,
		i32(d_ff))!
	gguf_gemv(drv, kt, down_sh, 0, g.q8, g.d8, g.s8, g.sdown, stream)!
	kt.qwen4_shared_expert_gate_f32(drv, 1, 1, 1, 256, 1, 1, 0, stream, gate_inp_shexp.d_ptr,
		x_ptr, g.sdown, i32(d_model))!
}

fn (mut rt GgufRuntime) forward_prefill_chunk(toks []u32, need_last_logits bool) !u32 {
	b := toks.len
	if b == 0 {
		return u32(0)
	}
	if rt.pos + b > rt.ctx_cap {
		return error('context limit reached (${rt.ctx_cap})')
	}
	rt.ensure_chunk(b)!
	drv := rt.drv
	kt := rt.kt
	stream := rt.stream
	dma := rt.dma
	hcsz := u64(hc_streams * d_model)
	pos0 := rt.pos

	for t in 0 .. b {
		rt.m.embed_row_broadcast(int(toks[t]), unsafe { &f32(rt.hc.h_emb) }, hc_streams)
		drv.memcpy_htod(rt.chunk_h + u64(t) * hcsz * 4, rt.hc.h_emb, hcsz * 4)!
	}

	state_stride := u64(gdn_hv * gdn_head_dim * gdn_head_dim) * 4
	conv_dim0 := 2 * gdn_hk * gdn_head_dim + gdn_hv * gdn_head_dim
	ring_stride := u64(conv_dim0 * (gdn_conv_k - 1)) * 4
	kvper := u64(rt.ctx_cap) * u64(qsa_kv_token_bytes)
	maxg := rt.ctx_cap / indexer_ratio + 1

	for l in 0 .. rt.layers.len {
		ly := rt.layers[l]
		for t in 0 .. b {
			rt.pos = pos0 + t
			hptr := rt.chunk_h + u64(t) * hcsz * 4
			tp := C.qw4_now_us()
			if l == 1 {
				rt.ple.submit(toks[t], rt.pos)!
				if rt.ple.has_engram {
					rt.ple.inject(&drv, &kt, &ly.pk, &ly.pv, &ly.pnk, &ly.pnq, &ly.pnc, hptr,
						stream)!
				}
			}
			if rt.prof.prof_on {
				drv.stream_sync(stream)!
				rt.prof.ple += C.qw4_now_us() - tp
			}
			th := C.qw4_now_us()
			gguf_hc_pre(&drv, &kt, &rt.hc, &ly.an, &ly.adi, &ly.au, hptr, stream)!
			if rt.prof.prof_on {
				drv.stream_sync(stream)!
				rt.prof.hc += C.qw4_now_us() - th
			}
			ta := C.qw4_now_us()
			if ly.is_gdn {
				state := rt.gdn_state + u64(ly.kind_idx) * state_stride
				ring := rt.gdn_ring + u64(ly.kind_idx) * ring_stride
				gguf_gdn_step(&drv, &kt, &rt.gdn, &ly.qkv, &ly.ba, &ly.sa, &ly.sdt, &ly.sconv,
					&ly.snrm, &ly.sout, rt.hc.mixed, rt.y_attn, state, ring, stream)!
			} else {
				kvk := rt.qsa_kvk + u64(ly.kind_idx) * kvper
				kvv := rt.qsa_kvv + u64(ly.kind_idx) * kvper
				idxc := rt.qsa_idx + u64(ly.kind_idx) * u64(maxg * indexer_head_dim) * 4
				idxrl := rt.qsa_roll + u64(ly.kind_idx) * u64(indexer_head_dim) * 4
				gguf_qsa_step(&drv, &kt, &rt.qsa, &ly.aq, &ly.ak, &ly.av, &ly.ao, &ly.qn, &ly.kn,
					&ly.iq, &ly.ik, &ly.iqn, &ly.ikn, rt.hc.mixed, rt.y_attn, rt.pos, rt.theta,
					kvk, kvv, idxc, idxrl, stream)!
			}
			if rt.prof.prof_on {
				drv.stream_sync(stream)!
				if ly.is_gdn {
					rt.prof.gdn += C.qw4_now_us() - ta
				} else {
					rt.prof.qsa += C.qw4_now_us() - ta
				}
			}
			th2 := C.qw4_now_us()
			gguf_hc_post(&drv, &kt, &rt.hc, hptr, rt.y_attn, stream)!
			if rt.prof.prof_on {
				drv.stream_sync(stream)!
				rt.prof.hc += C.qw4_now_us() - th2
			}
			th3 := C.qw4_now_us()
			gguf_hc_pre(&drv, &kt, &rt.hc, &ly.hn, &ly.hdi, &ly.hu, hptr, stream)!
			if rt.prof.prof_on {
				drv.stream_sync(stream)!
				rt.prof.hc += C.qw4_now_us() - th3
			}
			mixed := rt.hc.mixed
			mev := &rt.moe
			tm := C.qw4_now_us()
			gguf_moe_router_shared(&drv, &kt, mev, &ly.ginp, &ly.gins, &ly.gsh, &ly.ush, &ly.dsh,
				mixed, stream, dma)!
			drv.stream_sync(stream)!
			drv.stream_sync(dma)!
			unsafe {
				C.memcpy(voidptr(u64(rt.chunk_pkts) + u64(t) * u64(gguf_moe_packet_bytes)),
					mev.h_pkt, gguf_moe_packet_bytes)
			}
			drv.memcpy_dtoh(voidptr(u64(rt.chunk_shared) + u64(t) * u64(d_model) * 4), mev.sdown,
				u64(d_model) * 4)!
			if rt.prof.prof_on {
				rt.prof.moe_gpu += C.qw4_now_us() - tm
			}
		}
		tc := C.qw4_now_us()
		rc := C.avx2_moe_chunk_gguf(rt.moe.pool, rt.chunk_pkts, i32(b), ly.gp, i32(ly.gt.id()),
			ly.up, i32(ly.ut.id()), ly.dp, i32(ly.dt.id()), rt.chunk_routed)
		if rt.prof.prof_on {
			rt.prof.moe_cpu += C.qw4_now_us() - tc
		}
		if rc != 0 {
			return error('avx2_moe_chunk_gguf rc=${rc}')
		}
		th4 := C.qw4_now_us()
		for t in 0 .. b {
			rt.pos = pos0 + t
			hptr := rt.chunk_h + u64(t) * hcsz * 4
			hp := unsafe { &f32(rt.moe.h_y) }
			sp := unsafe { &f32(u64(rt.chunk_shared) + u64(t) * u64(d_model) * 4) }
			rp := unsafe { &f32(u64(rt.chunk_routed) + u64(t) * u64(d_model) * 4) }
			for i in 0 .. d_model {
				unsafe {
					hp[i] = sp[i] + rp[i]
				}
			}
			drv.memcpy_htod(rt.moe.d_y, rt.moe.h_y, u64(d_model) * 4)!
			gguf_hc_post(&drv, &kt, &rt.hc, hptr, rt.moe.d_y, stream)!
		}
		if rt.prof.prof_on {
			drv.stream_sync(stream)!
			rt.prof.hc += C.qw4_now_us() - th4
		}
	}
	rt.pos = pos0 + b
	if !need_last_logits {
		return u32(0)
	}
	last_h := rt.chunk_h + u64(b - 1) * hcsz * 4
	thead := C.qw4_now_us()
	gguf_hc_final(&drv, &kt, &rt.hc, &rt.ohc_norm, &rt.ohc_down, &rt.ohc_up, last_h, stream)!
	gguf_head(&drv, &kt, &rt.hc, &rt.out_w, stream)!
	drv.stream_sync(stream)!
	if rt.prof.prof_on {
		rt.prof.head += C.qw4_now_us() - thead
	}
	ts := C.qw4_now_us()
	kt.qwen4_argmax_f32(&drv, 1, 1, 1, 256, 1, 1, 0, stream, rt.hc.logits, rt.argmax,
		rt.vsize)!
	drv.memcpy_dtoh_async(rt.h_argmax, rt.argmax, 4, stream)!
	drv.stream_sync(stream)!
	if rt.prof.prof_on {
		rt.prof.head_sync += C.qw4_now_us() - ts
	}
	return u32(unsafe { *&i32(rt.h_argmax) })
}

fn (mut rt GgufRuntime) profile_report(n int) {
	nf := if n > 0 { f64(n) } else { 1.0 }
	println('  hc=${f64(rt.prof.hc) / 1e3 / nf:.2f} gdn=${f64(rt.prof.gdn) / 1e3 / nf:.2f} qsa=${f64(rt.prof.qsa) / 1e3 / nf:.2f} ple=${f64(rt.prof.ple) / 1e3 / nf:.2f} moe_cpu=${f64(rt.prof.moe_cpu) / 1e3 / nf:.2f} moe_gpu=${f64(rt.prof.moe_gpu) / 1e3 / nf:.2f} head=${f64(rt.prof.head) / 1e3 / nf:.2f} sync=${f64(rt.prof.head_sync) / 1e3 / nf:.2f} ms/token')
	if rt.prof.moe_total > 0 {
		hitp := if rt.prof.moe_pinnable > 0 {
			f64(rt.prof.moe_hits) / f64(rt.prof.moe_pinnable) * 100.0
		} else {
			f64(0)
		}
		cov := f64(rt.prof.moe_hits) / f64(rt.prof.moe_total) * 100.0
		mut hist := ''
		for b in 0 .. rt.prof.ncpu_hist.len {
			if rt.prof.ncpu_hist[b] > 0 {
				hist += ' ${b}:${rt.prof.ncpu_hist[b]}'
			}
		}
		println('  pin hits=${rt.prof.moe_hits}/${rt.prof.moe_pinnable} pinnable_calls (${hitp:.1f}%) coverage=${cov:.1f}% of ${rt.prof.moe_total} n_pinned=${rt.moe.pin_count} n_cpu hist:${hist}')
	}
}

fn gguf_vmswap_kb() int {
	txt := os.read_file('/proc/self/status') or { return -1 }
	for line in txt.split_into_lines() {
		if line.starts_with('VmSwap:') {
			parts := line.fields()
			if parts.len >= 2 {
				return parts[1].int()
			}
		}
	}
	return -1
}

fn gguf_parse_ids(s string) []int {
	mut ids := []int{}
	for p in s.split(',') {
		if p != '' {
			ids << p.int()
		}
	}
	return ids
}

// ------------------------------------------------------------------ logits CLI

pub fn cmd_gguf_logits(rest []string) {
	pos, pin_mb, pin_order := gguf_extract_pin(rest)
	if pos.len < 3 {
		println('usage: --gguf-logits <model.gguf> <id,id,...> <out_dir> [engram| -] [ctx] [--gguf-pin-mb N]')
		exit(2)
	}
	engram := if pos.len > 3 { pos[3] } else { '-' }
	ctx := if pos.len > 4 { pos[4].int() } else { 64 }
	run_gguf_logits(pos[0], gguf_parse_ids(pos[1]), pos[2], engram, ctx, pin_mb, pin_order) or {
		eprintln('GGUF LOGITS FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_logits(path string, ids []int, out_dir string, engram string, ctx int, pin_mb int,
	pin_order string) ! {
	if ids.len == 0 {
		return error('gguf-logits: empty ids')
	}
	println('GGUF LOGITS')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, expert_threads(), ctx, pin_mb, pin_order)!
	stream := rt.stream
	vsize := rt.vsize
	h := drv.host_alloc(u64(vsize) * 4, 0)!

	os.mkdir_all(out_dir) or { return error('mkdir ${out_dir}: ${err}') }
	for pass in 0 .. 2 {
		if pass == 1 {
			rt.reset()!
		}
		for step, tok in ids {
			tk := u32(tok)
			rt.forward_token(tk, f32(0), true)!
			drv.memcpy_dtoh_async(h, rt.hc.logits, u64(vsize) * 4, stream)!
			drv.stream_sync(stream)!
			tag := if pass == 0 { 'logits' } else { 'logits2' }
			_ = C.qw4_write_file('${out_dir}/${tag}_${step}.f32'.str, h, u64(vsize) * 4)
		}
	}
	drv.host_free(h)
	println('GGUF LOGITS PASS steps=${ids.len} vsize=${vsize}')
}

// ------------------------------------------------------------------ gen CLI

pub fn cmd_gguf_gen(rest []string) {
	rest2, chunk_b := gguf_strip_chunk(rest)
	pos, pin_mb, pin_order := gguf_extract_pin(rest2)
	if pos.len < 3 {
		println('usage: --gguf-gen <model.gguf> <id,id,...> <n> [engram| -] [ctx] [--gguf-prefill-chunk B] [--gguf-pin-mb N | --gguf-pin-order file]')
		exit(2)
	}
	engram := if pos.len > 3 { pos[3] } else { '-' }
	ctx := if pos.len > 4 { pos[4].int() } else { 64 }
	run_gguf_gen(pos[0], gguf_parse_ids(pos[1]), pos[2].int(), engram, ctx, pin_mb, pin_order,
		chunk_b) or {
		eprintln('GGUF GEN FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_gen(path string, ids []int, n int, engram string, ctx int, pin_mb int,
	pin_order string, chunk_b int) ! {
	println('GGUF GEN')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, expert_threads(), ctx, pin_mb, pin_order)!
	mut last := u32(0)
	tp0 := C.qw4_now_us()
	last = gguf_prefill_range(mut rt, ids, chunk_b)!
	if ids.len > 0 {
		dtp := f64(C.qw4_now_us() - tp0) / 1e6
		println('PREFILL tokens=${ids.len} dt=${dtp:.3f} tok_per_s=${f64(ids.len) / if dtp > 0 { dtp } else { 1.0 }:.2f}')
	}
	mut t0 := C.qw4_now_us()
	mut emitted := 0
	// `last` is already the first predicted token; emit before advancing so the
	// first generated token is not dropped (same fix as --gguf-serve).
	for _ in 0 .. n {
		println('TOK ${last}')
		C.qw4_flush_stdout()
		emitted++
		last = rt.forward_token(last, f32(0), true)!
	}
	dt := f64(C.qw4_now_us() - t0) / 1e6
	tps := f64(emitted) / if dt > 0 { dt } else { 1.0 }
	println('STAT tokens=${emitted} dt=${dt:.3f} tok_per_s=${tps:.2f}')
	println('DONE emitted=${emitted} pos=${rt.pos} stop=0 wall_s=${dt:.3f} vmswap_kb=${gguf_vmswap_kb()}')
}

pub fn cmd_gguf_profile(rest []string) {
	rest2, chunk_b := gguf_strip_chunk(rest)
	pos, pin_mb, pin_order := gguf_extract_pin(rest2)
	if pos.len < 3 {
		println('usage: --gguf-profile <model.gguf> <id,id,...> <n> [engram| -] [ctx] [--gguf-prefill-chunk B] [--gguf-pin-mb N]')
		exit(2)
	}
	engram := if pos.len > 3 { pos[3] } else { '-' }
	ctx := if pos.len > 4 { pos[4].int() } else { 64 }
	run_gguf_profile(pos[0], gguf_parse_ids(pos[1]), pos[2].int(), engram, ctx, pin_mb,
		pin_order, chunk_b) or {
		eprintln('GGUF PROFILE FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_profile(path string, ids []int, n int, engram string, ctx int, pin_mb int,
	pin_order string, chunk_b int) ! {
	println('GGUF PROFILE')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, expert_threads(), ctx, pin_mb, pin_order)!
	mut last := u32(0)
	rt.prof.prof_on = true
	tp0 := C.qw4_now_us()
	last = gguf_prefill_range(mut rt, ids, chunk_b)!
	if ids.len > 0 {
		dtp := f64(C.qw4_now_us() - tp0) / 1e6
		tps := f64(ids.len) / if dtp > 0 { dtp } else { 1.0 }
		println('PREFILL tokens=${ids.len} chunk=${chunk_b} dt=${dtp:.3f} tok_per_s=${tps:.2f}')
		println('PREFILL STAGES ms/token:')
		rt.profile_report(ids.len)
		rt.prof.reset()
	}
	rt.prof.track_on = true
	mut t0 := C.qw4_now_us()
	for _ in 0 .. n {
		println('TOK ${last}')
		last = rt.forward_token(last, f32(0), true)!
	}
	dt := f64(C.qw4_now_us() - t0) / 1e6
	println('STAT tokens=${n} dt=${dt:.3f} tok_per_s=${f64(n) / if dt > 0 { dt } else { 1.0 }:.2f}')
	rt.profile_report(n)
	println('DONE pos=${rt.pos}')
}

// ------------------------------------------------------------------ trace CLI
//
// Run tokens through the real model with pinning disabled, count how often each
// routed expert is selected on each full-IQ3_S layer, and write a
// "layer expert count" table for `--gguf-pin-order` (highest first when sorted).

pub fn cmd_gguf_trace_router(rest []string) {
	if rest.len < 4 {
		println('usage: --gguf-trace-router <model.gguf> <id,id,...> <n> <out> [engram| -] [ctx]')
		exit(2)
	}
	engram := if rest.len > 4 { rest[4] } else { '-' }
	ctx := if rest.len > 5 { rest[5].int() } else { 4096 }
	ids := if rest[1].starts_with('@') {
		txt := os.read_file(rest[1][1..]) or {
			eprintln('trace: cannot read ${rest[1][1..]}: ${err}')
			exit(1)
		}
		gguf_parse_ids(txt.trim_space())
	} else {
		gguf_parse_ids(rest[1])
	}
	run_gguf_trace_router(rest[0], ids, rest[2].int(), rest[3], engram, ctx) or {
		eprintln('GGUF TRACE FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_trace_router(path string, ids []int, n int, out string, engram string, ctx int) ! {
	println('GGUF TRACE ROUTER')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, expert_threads(), ctx, 0, '')!
	rt.moe.trace_on = true
	mut last := u32(0)
	for id in ids {
		last = rt.forward_token(u32(id), f32(0), true)!
	}
	for _ in 0 .. n {
		last = rt.forward_token(last, f32(0), true)!
	}
	mut txt := ''
	mut entries := 0
	mut total := i64(0)
	for l, ly in rt.layers {
		if ly.gt == .iq3_s && ly.ut == .iq3_s && ly.dt == .iq3_s {
			for e in 0 .. n_experts {
				c := unsafe { (&i64(u64(rt.moe.h_trace)))[l * 256 + e] }
				if c > 0 {
					txt += '${l} ${e} ${c}\n'
					entries++
					total += c
				}
			}
		}
	}
	os.write_file(out, txt)!
	println('TRACE entries=${entries} selections=${total} tokens=${ids.len + n} out=${out}')
}

// ------------------------------------------------------------------ NLL eval
//
// Teacher-forced negative log-likelihood. Callers pass the *full* token stream
// (raw text, no chat template), so position i predicts token i from tokens < i.
// This is shared by the `.q4e` and GGUF engines.

// Returns (nll, top1) for `tgt` given a host f32 logits vector of length `n`.
fn nll_of_logits(lg &f32, n int, tgt int) (f64, int) {
	mut mx := f32(-3.4028235e38)
	mut top := 0
	mut bo := f32(-3.4028235e38)
	for j in 0 .. n {
		v := unsafe { lg[j] }
		if v > mx {
			mx = v
		}
		if v > bo {
			bo = v
			top = j
		}
	}
	mut se := f64(0)
	for j in 0 .. n {
		se += math.exp(f64(unsafe { lg[j] } - mx))
	}
	lse := f64(mx) + math.log(se)
	lp := f64(unsafe { lg[tgt] }) - lse
	return -lp, top
}

fn nll_ids_arg(s string) ![]int {
	if s.starts_with('@') {
		txt := os.read_file(s[1..])!
		return gguf_parse_ids(txt.trim_space())
	}
	return gguf_parse_ids(s)
}

pub fn cmd_gguf_eval_nll(rest []string) {
	pos, pin_mb, pin_order := gguf_extract_pin(rest)
	if pos.len < 2 {
		println('usage: --gguf-eval-nll <model.gguf> <id,id,...|@file> [engram| -] [ctx]')
		exit(2)
	}
	ids := nll_ids_arg(pos[1]) or {
		eprintln('ids: ${err}')
		exit(1)
	}
	engram := if pos.len > 2 { pos[2] } else { '-' }
	ctx := if pos.len > 3 { pos[3].int() } else { 4096 }
	run_gguf_eval_nll(pos[0], ids, engram, ctx, pin_mb, pin_order) or {
		eprintln('GGUF EVAL-NLL FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_eval_nll(path string, ids []int, engram string, ctx int, pin_mb int,
	pin_order string) ! {
	println('GGUF EVAL-NLL')
	if ids.len < 2 {
		return error('need >= 2 tokens')
	}
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut rt := gguf_runtime_open(mut drv, kt, path, engram, expert_threads(), ctx, pin_mb, pin_order)!
	lg := unsafe { &f32(rt.h_logits) }
	vs := rt.vsize
	_ = rt.forward_token(u32(ids[0]), f32(1.0), true)!
	mut nsum := f64(0)
	mut agree := 0
	for i in 1 .. ids.len {
		tgt := ids[i]
		nll, top := nll_of_logits(lg, vs, tgt)
		println('NLL ${i} ${tgt} ${top} ${nll:.6f}')
		nsum += nll
		if top == tgt {
			agree++
		}
		if i < ids.len - 1 {
			_ = rt.forward_token(u32(tgt), f32(1.0), true)!
		}
	}
	cnt := ids.len - 1
	mean := nsum / f64(cnt)
	println('NLLSUM n=${cnt} mean=${mean:.6f} ppl=${math.exp(mean):.6f} top1=${agree} top1_pct=${f64(agree) / f64(cnt) * 100:.2f}')
	rt.m.free_host()
}

// ------------------------------------------------------------------ bench CLI
//
// Isolated per-(type,n_in,n_out) GEMV bandwidth on the real GGUF weights: one
// representative tensor per signature, `iters` back-to-back launches on one
// stream, one sync. `ms/token` weights each signature by how many tensors share
// it, so the sum is the per-token GPU weight-read budget.

pub fn cmd_gguf_bench(rest []string) {
	if rest.len < 1 {
		println('usage: --gguf-bench <model.gguf> [iters]')
		exit(2)
	}
	iters := if rest.len > 1 { rest[1].int() } else { 40 }
	run_gguf_bench(rest[0], iters) or {
		eprintln('GGUF BENCH FAIL: ${err}')
		exit(1)
	}
}

fn run_gguf_bench(path string, iters int) ! {
	println('GGUF BENCH iters=${iters}')
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut kt := KernelTable{}
	kt.resolve(&drv)!
	mut m := gguf_model_open(path, &drv, &kt)!

	mut maxin := 32
	mut maxout := 1
	for t in m.tensors {
		if t.n_in > maxin {
			maxin = t.n_in
		}
		if t.n_out > maxout {
			maxout = t.n_out
		}
	}
	x := drv.mem_alloc(u64(maxin) * 4)!
	y := drv.mem_alloc(u64(maxout) * 4)!
	q8 := drv.mem_alloc(u64(maxin))!
	nb := u64(cdiv(maxin, 32))
	d8 := drv.mem_alloc(nb * 4)!
	s8 := drv.mem_alloc(nb * 4)!
	stream := drv.stream_create()!
	kt.qwen4_zero_f32(&drv, u32(cdiv(maxin, 256)), 1, 1, 256, 1, 1, 0, stream, x, i32(maxin))!
	kt.qwen4_quant_q8_1(&drv, u32(cdiv(maxin / 32, 256)), 1, 1, 256, 1, 1, 0, stream, x, q8,
		d8, s8, i32(maxin))!
	drv.stream_sync(stream)!

	mut group_of := map[string]int{}
	mut reps := []int{}
	mut counts := []int{}
	mut byts := []u64{}
	for i, t in m.tensors {
		if !t.gtype.is_gpu() {
			continue
		}
		key := '${t.gtype.id()}:${t.n_in}:${t.n_out}'
		if key in group_of {
			gi := group_of[key]
			counts[gi]++
			byts[gi] += t.nbytes
		} else {
			group_of[key] = reps.len
			reps << i
			counts << 1
			byts << t.nbytes
		}
	}

	println('  type      n_in    n_out   cnt     MiB    GB/s  ms/tok')
	mut tot_ms := f64(0)
	mut tot_mb := f64(0)
	for gi in 0 .. reps.len {
		t := m.tensors[reps[gi]]
		label := ggml_type_name(u32(t.gtype.id()))
		mut warm_ok := true
		for _ in 0 .. 2 {
			gguf_gemv(&drv, &kt, &t, x, q8, d8, s8, y, stream) or {
				println('  ${label} ${t.n_in}x${t.n_out} FAIL: ${err}')
				warm_ok = false
				break
			}
		}
		if !warm_ok {
			continue
		}
		drv.stream_sync(stream)!
		t0 := C.qw4_now_us()
		for _ in 0 .. iters {
			gguf_gemv(&drv, &kt, &t, x, q8, d8, s8, y, stream) or { break }
		}
		drv.stream_sync(stream)!
		dt_us := C.qw4_now_us() - t0
		mb := f64(byts[gi]) / 1048576.0
		gbs := if dt_us > 0 { f64(t.nbytes) * f64(iters) / (f64(dt_us) * 1e3) } else { f64(0) }
		gms := if gbs > 0 { f64(byts[gi]) / (gbs * 1e9) * 1e3 } else { f64(0) }
		tot_ms += gms
		tot_mb += mb
		println('  ${label:-8} ${t.n_in:>6} ${t.n_out:>7} ${counts[gi]:>5} ${mb:>7.1f} ${gbs:>6.1f} ${gms:>7.2f}')
	}
	tot_gbs := if tot_ms > 0 { tot_mb * 1048576.0 / (tot_ms * 1e6) } else { f64(0) }
	println('  TOTAL ${tot_mb:>7.1f} MiB  ${tot_ms:>7.2f} ms/token  (${tot_gbs:.1f} GB/s aggregate)')

	drv.mem_free(x)
	drv.mem_free(y)
	drv.mem_free(q8)
	drv.mem_free(d8)
	drv.mem_free(s8)
	m.free_host()
}

// ------------------------------------------------------------------ serve CLI

pub fn cmd_gguf_serve(rest []string) {
	pos, pin_mb, pin_order := gguf_extract_pin(rest)
	model := if pos.len > 0 && pos[0] != '' { pos[0] } else { 'qwen4.gguf' }
	engram := if pos.len > 1 { pos[1] } else { '-' }
	threads := if pos.len > 2 { pos[2].int() } else { expert_threads() }
	ctx := if pos.len > 3 { pos[3].int() } else { 0 } // 0 = auto (VRAM plan)
	mut drv := cuda_driver_open() or {
		println('CUDA init failed: ${err}')
		exit(1)
	}
	drv.load_module() or {
		println('module load failed: ${err}')
		exit(1)
	}
	mut kt := KernelTable{}
	kt.resolve(&drv) or {
		println('kernel resolve failed: ${err}')
		exit(1)
	}
	mut rt := gguf_runtime_open(mut drv, kt, model, engram, threads, ctx, pin_mb, pin_order) or {
		println('runtime init failed: ${err}')
		exit(1)
	}
	println('READY ctx=${rt.ctx_cap} engram=${rt.ple.has_engram} layers=${rt.layers.len} gdn=${rt.n_gdn} qsa=${rt.n_qsa} pin=${rt.moe.pin_count}')
	C.qw4_flush_stdout()
	for {
		line := os.get_line()
		if line == '' {
			break
		}
		mut f := []string{}
		for p in line.trim_space().split(' ') {
			if p != '' {
				f << p
			}
		}
		if f.len == 0 {
			continue
		}
		match f[0].to_upper() {
			'QUIT', 'EXIT' {
				break
			}
			'RESET' {
				rt.reset() or {
					println('ERR reset: ${err}')
					continue
				}
				println('OK RESET pos=0')
			}
			'GEN' {
				if f.len < 5 {
					println('ERR GEN needs: GEN <n> <temp> <seed> <stop> <id...>')
					continue
				}
				mut ids := []u32{}
				for i in 5 .. f.len {
					for part in f[i].split(',') {
						if part != '' {
							ids << u32(part.int())
						}
					}
				}
				n := f[1].int()
				temp := f[2].f32()
				if f[3].u64() != 0 {
					rt.reseed(f[3].u64())
				}
				stop := f[4].int() != 0
				mut last := u32(0)
				for i, id in ids {
					last = rt.forward_token(id, f32(0), i == ids.len - 1) or {
						println('ERR gen: ${err}')
						break
					}
				}
				mut emitted := 0
				mut stopped := false
				// `last` is the first predicted token; emit before advancing so the
				// first generated token is not dropped (matches the .q4e --serve fix).
				for _ in 0 .. n {
					if stop && (last == gen_eos_token || last == gen_im_end_token) {
						println('DONE emitted=${emitted} pos=${rt.pos} stop=${last} wall_s=0')
						stopped = true
						break
					}
					println('TOK ${last}')
					C.qw4_flush_stdout()
					emitted++
					last = rt.forward_token(last, temp, true) or {
						println('ERR gen: ${err}')
						break
					}
				}
				if !stopped {
					println('DONE emitted=${emitted} pos=${rt.pos} stop=0 wall_s=0')
				}
			}
			else {
				println('ERR unknown command: ${f[0]}')
			}
		}
		C.qw4_flush_stdout()
	}
}
