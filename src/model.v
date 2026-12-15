// model.v — artifact loader + single-token forward pass for Qwen4-35B-A3B.
//
// Hardware: GP107 (sm_61) for the dense spine, shared experts, LM head and
// recurrent state; the 6-thread AVX2 pool runs all TOP_K routed experts of each
// layer in pageable host RAM, overlapped with the GPU's shared expert. VRAM has
// no expert cache (option b).
//
// Invariants:
//   * ZERO heap allocation inside forward_token(): every buffer is an
//     Arena.scratch view, every kernelParams array is a fixed [N]voidptr on the
//     stack (generated in kernels.v), and the token history is a [8]u32 ring.
//   * Only the 24-symbol libcuda surface in cuda_drv.v is used (G1.1).
//   * Per-layer dense/shared offsets come from generated layout.v (no hand
//     strides); the loader bounds-checks every resolved pointer.
//
// Two kernel-ABI wiring notes, both verified against the modeling source and
// the frozen cubin:
//   * q_proj is [head][q|gate]; the repacker de-interleaves it into
//     [q(4096) | gate(4096)], so head_norm_rope sees contiguous heads and the
//     reduce/gate kernel gets `gate` at +4096 floats.
//   * The KV cache is Q8_0/Q4_0 (its region is sized that way and
//     qwen4_qsa_attend_* reads quantised blocks), so K/V are quantised on the
//     CPU after their GPU norm+RoPE and copied in as blocks. The frozen
//     qwen4_qsa_append_kv stores FP32 and cannot target the quantised cache.

module main

import math
import os
import strings

#include "cuda_sys.h"
#include "engram_sys.h"
#include "avx2_moe_ext.h"

// The routed-expert path is a separate C object built next to src/ (avx2_moe.o).
#flag @VMODROOT/avx2_moe.o
fn C.avx2_moe_pool_create(n_threads int) voidptr
fn C.avx2_moe_pool_destroy(pool voidptr)
fn C.avx2_moe_layer(pool voidptr, quant int, layer_experts voidptr, pkt voidptr, y_delta &f32) int
fn C.avx2_moe_layer_n(pool voidptr, quant int, layer_experts voidptr, pkt voidptr, y_delta &f32, n_active int) int
fn C.avx2_moe_copy(pool voidptr, dst voidptr, src voidptr, n u64, use_nt_stores int, max_threads int) int
fn C.avx2_moe_chunk(pool voidptr, quant int, layer_experts voidptr, pkts voidptr, n_tok int, y_out &f32) int

// Loader helpers declared in cuda_sys.h.
fn C.qw4_open_rdonly(path &char) int
fn C.qw4_fadvise_dontneed(fd int, off u64, len u64) int
fn C.qw4_memset0(p voidptr, n u64)
fn C.qw4_f32_to_f16(x f32) u16
fn C.qw4_bits_to_f32(bits u32) f32
fn C.qw4_ple_row(t0 u64, t1 u64, t2 u64, n int, m0 u64, m1 u64, m2 u64, size u64, off u64) u64
fn C.qw4_seed_word(seed u64, i int) u64
fn C.qw4_xoshiro_next(s &u64) u64
fn C.qw4_now_us() u64
fn C.qw4_flush_stdout()
fn C.qw4_write_file(path &char, p voidptr, n u64) int
fn C.qw4_packet_experts(pkt voidptr, ids8 &i32, w8 &f32)
fn C.qw4_packet_set_first(pkt voidptr, ids &i32, w &f32, n int)
fn C.qw4_q8_soa_permute(src voidptr, dst voidptr, rows int, nb int)

const moe_packet_bytes = 2624
const rope_half = 32 // rot = 64 -> 32 frequencies (qsa_head_dim 256, partial 0.25)
const qsa_rot = 64

// Default RoPE base. Qwen3-Next-family configs use 1e7; the real Qwen4
// config.json is authoritative, so this is overridable at the CLI (--gen
// -theta) and stored in Model.rope_theta.
const default_rope_theta = 10000000.0

// Default sampler seed (and the state `RESET` restores): a session that reseeds
// from the same value reproduces a cold boot bit for bit.
const session_seed = u64(0x51ed270b9a1f0c33)

// config.json `eos_token_id`. Positions before the start of the sequence are
// padded with this token in the PLE n-gram hash (verified from
// modeling_qwen4_moe.py — it is NOT 0).
const engram_pad_token = u32(248044)

// Chat stop tokens (tokenizer_config.json added_tokens): `<|endoftext|>` is the
// config eos token and `<|im_end|>` closes an assistant turn. `--gen ... stop`
// ends the stream on either one.
const gen_eos_token = u32(248044)
const gen_im_end_token = u32(248046)

@[inline]
fn cdiv(a int, b int) int {
	return (a + b - 1) / b
}

@[inline]
fn soff(base u64, off int) u64 {
	return base + u64(off)
}

@[inline]
fn vp(p voidptr, off u64) voidptr {
	return unsafe { voidptr(u64(p) + off) }
}

@[inline]
fn fp_at(p voidptr, off u64) &f32 {
	return unsafe { &f32(u64(p) + off) }
}

@[inline]
fn bp_at(p voidptr, off u64) &u8 {
	return unsafe { &u8(u64(p) + off) }
}

@[inline]
fn u8_at(p voidptr, off i64) u8 {
	return unsafe { *&u8(voidptr(u64(p) + u64(off))) }
}

// ------------------------------------------------------------------ header

struct CoreHeader {
	n_layers        u32
	d_model         u32
	vocab           u32
	n_experts       u32
	expert_bytes    u32
	expert_stride   u32
	rope_theta_bits u32
	sec_dense_off   u64
	sec_dense_len   u64
	sec_shared_off  u64
	sec_shared_len  u64
	sec_lmhead_off  u64
	sec_lmhead_len  u64
	sec_embed_off   u64
	sec_embed_len   u64
	sec_experts_off u64
	sec_experts_len u64
	total_bytes     u64
}

@[inline]
fn rd_u32(b &u8, off int) u32 {
	return unsafe { u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24) }
}

@[inline]
fn rd_u64(b &u8, off int) u64 {
	return u64(rd_u32(b, off)) | (u64(rd_u32(b, off + 4)) << 32)
}

fn read_core_header(path string) !CoreHeader {
	fd := C.qw4_open_rdonly(path.str)
	if fd < 0 {
		return error('open(${path}) failed')
	}
	mut raw := [256]u8{}
	n := C.qw4_pread(fd, unsafe { voidptr(&raw[0]) }, 256, 0)
	C.close(fd)
	if n != 256 {
		return error('short read on ${path} header (${n} bytes)')
	}
	if raw[0] != `Q` || raw[1] != `W` || raw[2] != `E` || raw[3] != `N` || raw[4] != `4`
		|| raw[5] != `C` || raw[6] != `O` || raw[7] != `R` {
		return error('bad magic in ${path} (not QWEN4COR)')
	}
	b := unsafe { &raw[0] }
	return CoreHeader{
		n_layers:        rd_u32(b, 20)
		d_model:         rd_u32(b, 24)
		vocab:           rd_u32(b, 28)
		n_experts:       rd_u32(b, 32)
		expert_bytes:    rd_u32(b, 44)
		expert_stride:   rd_u32(b, 48)
		rope_theta_bits: rd_u32(b, 52)
		sec_dense_off:   rd_u64(b, 72)
		sec_dense_len:   rd_u64(b, 80)
		sec_shared_off:  rd_u64(b, 88)
		sec_shared_len:  rd_u64(b, 96)
		sec_lmhead_off:  rd_u64(b, 104)
		sec_lmhead_len:  rd_u64(b, 112)
		sec_embed_off:   rd_u64(b, 120)
		sec_embed_len:   rd_u64(b, 128)
		sec_experts_off: rd_u64(b, 136)
		sec_experts_len: rd_u64(b, 144)
		total_bytes:     rd_u64(b, 152)
	}
}

// --------------------------------------------------------------- model

type PrefillProgressFn = fn (voidptr, int, int)

pub struct Model {
pub mut:
	drv        &CudaDriver
	arena      &Arena
	engram     &EngramIo
	has_engram bool

	kt       KernelTable
	compute  voidptr
	dma      voidptr
	ev_pkt   voidptr
	ev_delta voidptr
	cpu_pool voidptr

	// prefill GPU-MoE ping-pong events (2 staging slots)
	pf_ev_h2d  [2]voidptr
	pf_ev_comp [2]voidptr
	// prefill chunk/alias state set by prefill_prepare()
	pf_b_cur   int
	pf_clamp   int
	pf_alias   bool
	pf_ready   bool

	eps        f32
	rope_theta f64
	kv_q4      bool

	kv_layer_stride  u64
	kv_half_bytes    u64
	idx_layer_stride u64

	pos         int
	tok_hist    [8]u32
	ple_slots   [16]int
	ple_pending bool
	ple_submit_us u64
	// Optional prefill progress hook (serve_uds uses this to emit HUD progress
	// at layer granularity without shrinking the pf_b chunk).
	pf_prog_active bool
	pf_prog_cb     PrefillProgressFn = unsafe { nil }
	pf_prog_ctx    voidptr
	pf_prog_base   int
	pf_prog_total  int
	// B8a async prefill PLE prefetch: one worker fills the next chunk's pinned
	// host buffer while the GPU runs the current chunk.
	ple_pf_th      thread int
	ple_pf_running bool
	ple_pf_ready   bool
	ple_pf_pos     int
	ple_pf_n       int
	ple_pf_slot    int
	ple_pf_tag     u64
	rng         [4]u64
	prefix      PrefixCache

	// steady-state accounting (reset before the timed loop in cmd_gen)
	stat_cpu_moe_us    u64
	stat_sync_us       u64
	stat_engram_us     u64 // waiting for the 16 PLE rows (stall hidden by layer 0)
	stat_engram_sub_us u64 // io_uring_enter submission cost
	stat_engram_lat_us u64 // submit -> completion latency (stall + hidding time)
	stat_gpu_us        u64

	// --profile: pinned-expert hit accounting (reset in clear_profile).
	pin_hits   u64
	pin_total  u64
	ncpu_hist  [9]u64

	// prefill stage totals (wall clock, incl. any blocking syncs in the group)
	pf_stat_hc_us   u64
	pf_stat_attn_us u64
	pf_stat_moe_us  u64
	pf_stat_ple_us  u64
	pf_stat_head_us u64

	// --profile-stages: every stage group is drained with a stream sync so the
	// table is serialised cost, not overlapped cost.
	profile      bool
	prof_embed_us u64 // embedding dequant + HtoD
	prof_hc_pre_us u64
	prof_gdn_us   u64
	prof_qsa_us   u64
	prof_hc_post_us u64
	prof_router_us u64
	prof_pkt_us   u64 // wait for the 2,624 B MoeDispatchPacket
	prof_shared_us u64
	prof_cpu_us   u64
	prof_add_us   u64 // y_delta HtoD + add_residual
	prof_ple_us   u64
	prof_head_us  u64 // final HC mixer + LM head
	// GDN sub-stages (only meaningful while profile is on)
	prof_gdn_qkvz_us u64 // quant + in_proj_qkv + in_proj_z
	prof_gdn_ab_us   u64 // in_proj_a + in_proj_b
	prof_gdn_conv_us u64
	prof_gdn_ng_us   u64 // q/k L2 norm + alpha/beta gates
	prof_gdn_step_us u64
	prof_gdn_out_us  u64 // quant + out_proj
	last_tok      u32

	// Router-skew telemetry (fixed size; enabled only under --serve so the
	// plain --gen/--prefill paths stay untouched). No heap traffic: every
	// field is a fixed array and route_record only does integer arithmetic.
	route_enabled bool
	route_hist    [n_layers][n_experts]u64
	route_trace   bool // QWEN4_ROUTE_TRACE=1: print one RTRACE line per (token, layer)
	// per-layer ring of the last 4 tokens' top-8 expert ids
	route_win     [n_layers][4][top_k]i32
	route_win_pos [n_layers]u8
	route_win_n   [n_layers]u8
	route_tokens  u64 // (token, layer) records == tokens * n_layers
	// sums/counts of distinct-expert unions over M consecutive-token windows
	route_e2 [n_layers]u64
	route_e3 [n_layers]u64
	route_e4 [n_layers]u64
	route_m2 [n_layers]u64
	route_m3 [n_layers]u64
	route_m4 [n_layers]u64

	// Static hot-expert VRAM pinning (Step B). The pool and its 64 KiB scratch
	// tail are allocated post-Arena in setup_pinning(); 0 means disabled.
	n_pinned  int
	d_pin_pool u64
	// pin_slot[l][e] = pinned slot index, or -1 when the expert stays in host RAM.
	pin_slot  [n_layers][n_experts]i32
	// ---- C2 dynamic async cache (default on; QWEN4_PIN_DYNAMIC=0 opts out) ----
	dyn_on      bool
	dyn_stg     voidptr // pinned staging, 2 rings x dyn_batch x expert_stride
	dyn_stg2    voidptr // second ring (alternates per token, avoids copy/h2d races)
	dyn_par     int    // current staging ring
	dyn_dsw     voidptr // dedicated swap stream (keeps packet DtoH off this traffic)
	dyn_ev_ring [2]voidptr // staging-ring completion events (recorded on dsw)
	dyn_ev_moe  voidptr // recorded on compute at the end of a token
	dyn_ev_swap voidptr // recorded on dsw after the token's swaps are queued
	dyn_pending bool
	dyn_tick    u32
	dyn_swaps   u64
	dyn_freq    [n_layers][n_experts]u32 // hits inside the last dyn_w tokens
	dyn_last    [n_layers][n_experts]u32 // last dyn_tick that routed this expert
	dyn_win     [dyn_w][n_layers][top_k]i16 // ring of recent routings (-1 = empty)
	dyn_owner     [dyn_max_slots]i16 // slot -> owning layer (-1 = unused)
	dyn_slot_exp  [dyn_max_slots]i16 // slot -> resident expert
	dyn_init_exp  [dyn_max_slots]i16 // boot slot -> expert, for RESET
	dyn_nslots  [n_layers]i32
	dyn_pl      [dyn_k]i32 // pending swap: layer / candidate expert / victim slot
	dyn_pe      [dyn_k]i32
	dyn_ps      [dyn_k]i32
	dyn_pn      int
	dyn_kcap    int // swaps/token cap (QWEN4_DYN_K, default 2)
	dyn_batch   int // staging ring depth = max(1, dyn_kcap)
	dyn_prop_l  [n_layers]i32 // per-token proposal (-1 = none)
	dyn_prop_e  [n_layers]i32
	dyn_prop_s  [n_layers]i32
	dyn_prop_pr [n_layers]u32 // priority = last-seen tick
	dyn_prop_f  [n_layers]u32 // window hits
	dyn_warmc   [n_layers][n_experts]u32 // prefill routing counts for the warm burst
	dyn_warm_tok int
	// 64 KiB tail views for single-token decode GPU MoE: batched gate/up writes
	// per-slot gu + q8_K, the down GEMV stays per-expert (interleaving the slots
	// in one grid costs 15% of its bandwidth) and the combine folds the sums.
	d_dec_x_q8k    u64 // [nb] block_q8_K of the token activation
	d_dec_meta     u64 // [i32 kk, i32 use_delta, i32 slot[8], f32 w[8]]
	d_dec_gu       u64 // [2][8][d_ff] f32 (gate, up)
	d_dec_mid_q8k  u64 // [8][d_ff/256] block_q8_K
	d_dec_y_gpu    u64 // [d_model] f32, ordered per-expert accumulate
	d_dec_idx0     u64 // i32 0: down-scatter token index
}

pub fn model_init(drv &CudaDriver, arena &Arena, engram &EngramIo, has_engram bool, rope_theta f64, threads int) !Model {
	pool := C.avx2_moe_pool_create(threads)
	if pool == voidptr(0) {
		return error('avx2_moe_pool_create(${threads}) failed')
	}
	mut m := unsafe { Model{
		drv:        drv
		arena:      arena
		engram:     engram
		has_engram: has_engram
		cpu_pool:   pool
		eps:        f32(1e-6)
		rope_theta: rope_theta
	} }
	m.kt.resolve(drv)!
	m.compute = drv.stream_create()!
	m.dma = drv.stream_create()!
	m.ev_pkt = drv.event_create()!
	m.ev_delta = drv.event_create()!
	for i in 0 .. 2 {
		m.pf_ev_h2d[i] = drv.event_create()!
		m.pf_ev_comp[i] = drv.event_create()!
	}

	nqsa := u64(n_blocks * qsa_per_block)
	m.kv_layer_stride = arena.plan.kv_bytes / nqsa
	m.kv_half_bytes = m.kv_layer_stride / 2
	m.idx_layer_stride = arena.plan.idx_k_bytes / nqsa
	m.kv_q4 = arena.plan.kv_q4

	// Deterministic xoshiro256++ seed (splitmix64 expansion) in C, where u64
	// overflow is defined to wrap.
	for i in 0 .. 4 {
		m.rng[i] = C.qw4_seed_word(session_seed, i)
	}
	return m
}

pub fn (mut m Model) destroy() {
	if m.ple_pf_running {
		m.ple_pf_th.wait()
		m.ple_pf_running = false
		m.ple_pf_ready = false
	}
	m.prefix.free()
	if m.cpu_pool != voidptr(0) {
		C.avx2_moe_pool_destroy(m.cpu_pool)
		m.cpu_pool = voidptr(0)
	}
	if m.d_pin_pool != 0 {
		m.drv.mem_free(m.d_pin_pool)
		m.d_pin_pool = 0
		m.n_pinned = 0
	}
}

// ------------------------------------------------ static hot-expert pinning
//
// Step B: pin the hottest (layer, expert) Q3_K blobs in spare VRAM, then let the
// GPU evaluate those experts (on compute_stream) while the 6-thread AVX2 pool
// evaluates only the misses. The pool + a 64 KiB scratch tail are allocated
// post-Arena from whatever free VRAM remains, so this is strictly additive to
// the frozen slab in arena.v.

const pin_headroom_bytes = u64(384) * 1024 * 1024
const pin_tail_bytes = u64(65536)
const pin_default_max = 1440

// C2 dynamic cache (default on; QWEN4_PIN_DYNAMIC=0 opts out): K swaps/token,
// W-token window, 2-hit
// promotion, 160-expert warm burst after a long cold prefill.
const dyn_k = 8
const dyn_w = 32
const dyn_warm = 160
const dyn_max_slots = 1440 // pin_default_max: slot indices are global, not per layer

fn (m &Model) pin_enabled() bool {
	return m.n_pinned > 0
}

// Parse the 40x256 `"hist"` matrix out of route_cal.json with a plain integer
// scan (no external JSON dependency).
fn pin_parse_hist(txt string) ![]u64 {
	mut hist := []u64{len: n_layers * n_experts}
	if txt.len == 0 {
		return error('empty route_cal.json')
	}
	key := txt.index('"hist"') or { return error('route_cal.json: missing "hist"') }
	mut i := key + 6
	for i < txt.len && txt[i] != u8(0x5B) { // outer '['
		i++
	}
	if i >= txt.len {
		return error('route_cal.json: malformed hist')
	}
	i++
	for l in 0 .. n_layers {
		for i < txt.len && txt[i] != u8(0x5B) { // row '['
			i++
		}
		if i >= txt.len {
			return error('route_cal.json: hist row ${l} missing')
		}
		i++
		for e in 0 .. n_experts {
			for i < txt.len {
				c := txt[i]
				if c == u8(0x20) || c == u8(0x2C) || c == u8(0x0A) || c == u8(0x0D) || c == u8(0x09) {
					i++
				} else {
					break
				}
			}
			mut v := u64(0)
			mut any := false
			for i < txt.len && txt[i] >= u8(0x30) && txt[i] <= u8(0x39) {
				v = v * 10 + u64(txt[i] - u8(0x30))
				i++
				any = true
			}
			if !any {
				return error('route_cal.json: bad number at hist[${l}][${e}]')
			}
			hist[l * n_experts + e] = v
		}
	}
	return hist
}

// Global ordering of all (layer, expert) pairs: hit count descending, ties by
// (layer, expert) ascending. Counting sort keeps that tie order exact.
fn pin_assign(hist []u64) []int {
	mut maxc := 0
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			c := int(hist[l * n_experts + e])
			if c > maxc {
				maxc = c
			}
		}
	}
	mut nper := []int{len: maxc + 1}
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			nper[int(hist[l * n_experts + e])]++
		}
	}
	mut start := []int{len: maxc + 1}
	mut acc := 0
	for c := maxc; c >= 0; c-- {
		start[c] = acc
		acc += nper[c]
	}
	mut cur := start.clone()
	mut order := []int{len: n_layers * n_experts}
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			c := int(hist[l * n_experts + e])
			order[cur[c]] = l * n_experts + e
			cur[c]++
		}
	}
	return order
}

// Post-Arena dynamic sizing + boot upload. Safe to call on any artifact: it
// cleanly disables itself (n_pinned == 0) when there is no pin source, the
// experts are not Q3_K, the env disables it, or spare VRAM is insufficient.
// ------------------------------------------------- C2 dynamic expert cache
//
// Default on (QWEN4_PIN_DYNAMIC=0 opts out). Deterministic sliding-window promotion: an
// expert becomes a candidate after >= 2 hits inside the last dyn_w tokens; at
// the end of each token at most dyn_kcap proposals (one per layer) are staged into
// pinned host memory and copied asynchronously into the victim VRAM slots on
// dma_stream. The swap schedule depends only on routing ids and the token index
// — never on wall-clock event status — so two runs are bit-identical.

fn (mut m Model) dyn_init_cache() ! {
	for s in 0 .. dyn_max_slots {
		m.dyn_owner[s] = -1
		m.dyn_slot_exp[s] = -1
		m.dyn_init_exp[s] = -1
	}
	for l in 0 .. n_layers {
		mut n := 0
		for e in 0 .. n_experts {
			s := int(m.pin_slot[l][e])
			if s >= 0 && s < dyn_max_slots {
				m.dyn_owner[s] = i16(l)
				m.dyn_slot_exp[s] = i16(e)
				m.dyn_init_exp[s] = i16(e)
				n++
			}
		}
		m.dyn_nslots[l] = i32(n)
	}
	for w in 0 .. dyn_w {
		for l in 0 .. n_layers {
			for j in 0 .. top_k {
				m.dyn_win[w][l][j] = -1
			}
		}
	}
	// Staging is sized by the effective swaps/token cap (default 2), not the
	// compile-time maximum: 2 rings x K -> 5.2 MiB at K=2 instead of 20.6 MiB.
	// A cap of 0 still needs one slot per ring for RESET / restore batches.
	m.dyn_batch = if m.dyn_kcap > 0 { m.dyn_kcap } else { 1 }
	m.dyn_stg = m.drv.host_alloc(u64(2 * m.dyn_batch) * u64(m.arena.expert_stride), 0)!
	m.dyn_stg2 = unsafe {
		voidptr(u64(m.dyn_stg) + u64(m.dyn_batch) * u64(m.arena.expert_stride))
	}
	m.dyn_par = 0
	m.dyn_dsw = m.drv.stream_create()!
	m.dyn_ev_moe = m.drv.event_create()!
	m.dyn_ev_swap = m.drv.event_create()!
	m.dyn_ev_ring[0] = m.drv.event_create()!
	m.dyn_ev_ring[1] = m.drv.event_create()!
	// Seed both ring events on the (empty) swap stream so the reuse syncs below
	// are always valid and return immediately on the first two tokens.
	m.drv.event_record(m.dyn_ev_ring[0], m.dyn_dsw)!
	m.drv.event_record(m.dyn_ev_ring[1], m.dyn_dsw)!
	m.dyn_on = true
}

// Commit the previous token's swaps (stream-ordered, no polling).
fn (mut m Model) dyn_commit() ! {
	if !m.dyn_pending {
		return
	}
	m.drv.stream_wait_event(m.compute, m.dyn_ev_swap)!
	for j in 0 .. m.dyn_pn {
		l := int(m.dyn_pl[j])
		e := int(m.dyn_pe[j])
		s := int(m.dyn_ps[j])
		old := int(m.dyn_slot_exp[s])
		if old >= 0 {
			m.pin_slot[l][old] = -1
		}
		m.pin_slot[l][e] = i32(s)
		m.dyn_slot_exp[s] = i16(e)
	}
	m.dyn_swaps += u64(m.dyn_pn)
	m.dyn_pn = 0
	m.dyn_pending = false
}

fn (mut m Model) dyn_token_begin() ! {
	if !m.dyn_on {
		return
	}
	m.dyn_commit()!
	m.dyn_tick++
	ws := int(m.dyn_tick % u32(dyn_w))
	for l in 0 .. n_layers {
		for j in 0 .. top_k {
			e := int(m.dyn_win[ws][l][j])
			if e >= 0 && m.dyn_freq[l][e] > 0 {
				m.dyn_freq[l][e]--
			}
			m.dyn_win[ws][l][j] = -1
		}
		m.dyn_prop_l[l] = -1
	}
}

// Observe one layer's routing and compute that layer's single best proposal.
fn (mut m Model) dyn_observe(l int, ids &i32) {
	if !m.dyn_on {
		return
	}
	ws := int(m.dyn_tick % u32(dyn_w))
	for j in 0 .. top_k {
		e := int(unsafe { ids[j] })
		m.dyn_win[ws][l][j] = i16(e)
		m.dyn_freq[l][e]++
		m.dyn_last[l][e] = m.dyn_tick
	}
	if m.dyn_nslots[l] == 0 {
		return
	}
	mut cand := -1
	mut cl := u32(0)
	mut cf := u32(0)
	for e in 0 .. n_experts {
		if m.pin_slot[l][e] >= 0 {
			continue
		}
		f := m.dyn_freq[l][e]
		if f < 2 {
			continue
		}
		ls := m.dyn_last[l][e]
		if cand < 0 || ls > cl || (ls == cl && (f > cf || (f == cf && e < cand))) {
			cand = e
			cl = ls
			cf = f
		}
	}
	if cand < 0 {
		return
	}
	mut vic := -1
	mut vslot := -1
	mut vl := u32(0xFFFFFFFF)
	mut vf := u32(0xFFFFFFFF)
	for s in 0 .. dyn_max_slots {
		if int(m.dyn_owner[s]) != l {
			continue
		}
		e := int(m.dyn_slot_exp[s])
		if e < 0 {
			continue
		}
		ls := m.dyn_last[l][e]
		f := m.dyn_freq[l][e]
		if vic < 0 || ls < vl || (ls == vl && (f < vf || (f == vf && e < vic))) {
			vic = e
			vslot = s
			vl = ls
			vf = f
		}
	}
	if vic < 0 || cf <= vf {
		return
	}
	m.dyn_prop_l[l] = i32(l)
	m.dyn_prop_e[l] = i32(cand)
	m.dyn_prop_s[l] = i32(vslot)
	m.dyn_prop_pr[l] = cl
	m.dyn_prop_f[l] = cf
}

// Select this token's swap batch and mark the MoE completion point. The upload
// (host memcpy + H2D) is deferred to dyn_upload() so it overlaps the head stage
// instead of stalling the GPU while the CPU copies 8 expert blobs.
fn (mut m Model) dyn_select() ! {
	if !m.dyn_on || m.dyn_kcap <= 0 {
		return
	}
	mut idx := []int{cap: n_layers}
	for l in 0 .. n_layers {
		if m.dyn_prop_l[l] >= 0 {
			idx << l
		}
	}
	if idx.len == 0 {
		return
	}
	mut chosen := []int{cap: dyn_k}
	for chosen.len < m.dyn_kcap && chosen.len < idx.len {
		mut best := -1
		for l in idx {
			if l in chosen {
				continue
			}
			if best < 0 {
				best = l
				continue
			}
			if m.dyn_prop_pr[l] > m.dyn_prop_pr[best]
				|| (m.dyn_prop_pr[l] == m.dyn_prop_pr[best]
				&& (m.dyn_prop_f[l] > m.dyn_prop_f[best]
				|| (m.dyn_prop_f[l] == m.dyn_prop_f[best] && l < best))) {
				best = l
			}
		}
		chosen << best
	}
	m.drv.event_record(m.dyn_ev_moe, m.compute)!
	m.dyn_pn = 0
	for j, l in chosen {
		m.dyn_pl[j] = i32(l)
		m.dyn_pe[j] = i32(int(m.dyn_prop_e[l]))
		m.dyn_ps[j] = i32(int(m.dyn_prop_s[l]))
		m.dyn_pn++
	}
}

// Copy the selected experts into pinned staging and queue the H2D swaps. Called
// after the head kernels are enqueued: the copy runs on the CPU while the GPU
// executes the head, and dma only has to wait for the MoE kernels (ev_moe).
fn (mut m Model) dyn_upload() ! {
	if !m.dyn_on || m.dyn_pn == 0 {
		return
	}
	stride := u64(m.arena.expert_stride)
	lstride := i64(n_experts) * i64(stride)
	// Reuse-safe staging: the ring we are about to overwrite was last read by the
	// batch two tokens ago; sync that ring's event (normally already complete).
	p := m.dyn_par
	m.drv.event_sync(m.dyn_ev_ring[p])!
	ring := if p == 0 { m.dyn_stg } else { m.dyn_stg2 }
	// The swap stream only needs to wait for this token's MoE kernels, nothing
	// else (the packet DtoH stays on `dma` and is unaffected).
	m.drv.stream_wait_event(m.dyn_dsw, m.dyn_ev_moe)!
	for j in 0 .. m.dyn_pn {
		l := int(m.dyn_pl[j])
		e := int(m.dyn_pe[j])
		s := int(m.dyn_ps[j])
		src := unsafe {
			voidptr(u64(m.arena.h_experts) + u64(i64(l) * lstride) + u64(e) * stride)
		}
		dst := unsafe { voidptr(u64(ring) + u64(j) * stride) }
		// 4-thread AVX2 copy: a single-threaded memcpy sustains only ~2.5 GB/s
		// from the 13 GiB pool, which would land this 8-expert stage on the CPU
		// critical path (~4 ms/token).
		if C.avx2_moe_copy(m.cpu_pool, dst, src, stride, 1, 4) != 0 {
			return error('dyn_upload copy failed')
		}
		m.drv.memcpy_htod_async(m.d_pin_pool + u64(s) * stride, dst, stride, m.dyn_dsw)!
	}
	m.drv.event_record(m.dyn_ev_ring[p], m.dyn_dsw)!
	m.drv.event_record(m.dyn_ev_swap, m.dyn_dsw)!
	m.dyn_par = 1 - p
	m.dyn_pending = true
}

// Blocking batch upload used by the warm burst and RESET.
fn (mut m Model) dyn_upload_batch(mut ls []int, mut es []int, mut ss []int) ! {
	if ls.len == 0 {
		return
	}
	stride := u64(m.arena.expert_stride)
	lstride := i64(n_experts) * i64(stride)
	// Ring 0 may be mid-flight from the last decode token; wait before reusing it
	// (and make sure this token's pending swap maps are folded in first).
	m.dyn_commit()!
	m.drv.event_sync(m.dyn_ev_ring[0])!
	for j in 0 .. ls.len {
		src := unsafe {
			voidptr(u64(m.arena.h_experts) + u64(i64(ls[j]) * lstride) + u64(es[j]) * stride)
		}
		dst := unsafe { voidptr(u64(m.dyn_stg) + u64(j) * stride) }
		if C.avx2_moe_copy(m.cpu_pool, dst, src, stride, 1, 4) != 0 {
			return error('dyn_upload_batch copy failed')
		}
		m.drv.memcpy_htod_async(m.d_pin_pool + u64(ss[j]) * stride, dst, stride, m.dyn_dsw)!
	}
	m.drv.event_record(m.dyn_ev_ring[0], m.dyn_dsw)!
	m.drv.stream_sync(m.dyn_dsw)!
	for j in 0 .. ls.len {
		s := ss[j]
		// Drop the evicted expert's pin_slot entry: the slot now holds a
		// different expert, so leaving the old id mapped to it would make the
		// engine run the wrong weights for every later routing of that expert.
		ol := int(m.dyn_owner[s])
		old := int(m.dyn_slot_exp[s])
		if ol >= 0 && old >= 0 && old != es[j] {
			m.pin_slot[ol][old] = -1
		}
		m.pin_slot[ls[j]][es[j]] = i32(s)
		m.dyn_slot_exp[s] = i16(es[j])
	}
	ls.clear()
	es.clear()
	ss.clear()
}

// Promote up to dyn_warm experts seen in the prefill routing, evicting the
// residents with the lowest prefill count. Runs once after a cold prefill.
fn (mut m Model) dyn_apply_warm() ! {
	if !m.dyn_on || m.dyn_warm_tok == 0 {
		return
	}
	mut keys := []u64{cap: 4096}
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			c := m.dyn_warmc[l][e]
			if c >= 2 && m.pin_slot[l][e] < 0 {
				keys << (u64(c) << 16) | (u64(255 - l) << 8) | u64(255 - e)
			}
		}
	}
	keys.sort()
	mut ls := []int{}
	mut es := []int{}
	mut ss := []int{}
	// Slots already chosen as a victim in this pass. Batches flush every dyn_k
	// promotions, so without this a second candidate in the same batch could pick
	// the same slot and overwrite the first upload.
	mut used := []int{cap: dyn_warm}
	mut promoted := 0
	for i := keys.len - 1; i >= 0 && promoted < dyn_warm; i-- {
		l := 255 - int((keys[i] >> 8) & 0xFF)
		e := 255 - int(keys[i] & 0xFF)
		if m.pin_slot[l][e] >= 0 || m.dyn_nslots[l] == 0 {
			continue
		}
		mut vic := -1
		mut vslot := -1
		mut vc := u32(0xFFFFFFFF)
		for s in 0 .. dyn_max_slots {
			if int(m.dyn_owner[s]) != l {
				continue
			}
			if used.contains(s) {
				continue
			}
			x := int(m.dyn_slot_exp[s])
			if x < 0 {
				continue
			}
			xc := m.dyn_warmc[l][x]
			if vic < 0 || xc < vc || (xc == vc && x < vic) {
				vic = x
				vslot = s
				vc = xc
			}
		}
		if vic < 0 || m.dyn_warmc[l][e] <= vc {
			continue
		}
		used << vslot
		ls << l
		es << e
		ss << vslot
		promoted++
		if ls.len == m.dyn_batch {
			m.dyn_upload_batch(mut ls, mut es, mut ss)!
		}
	}
	m.dyn_upload_batch(mut ls, mut es, mut ss)!
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			m.dyn_warmc[l][e] = 0
		}
	}
	m.dyn_warm_tok = 0
}

// Restore the calibration layout, re-uploading only slots whose resident expert
// changed (so RESET stays fast and bit-exact).
fn (mut m Model) dyn_reset() ! {
	if !m.dyn_on {
		return
	}
	// Commit (don't discard) any in-flight swap so the reset diff sees the true
	// residency; a dropped-but-uploaded slot would leave stale weights resident.
	m.dyn_commit()!
	m.drv.stream_sync(m.dyn_dsw)!
	m.dyn_pn = 0
	m.drv.stream_wait_event(m.compute, m.dyn_ev_swap)!
	mut ls := []int{}
	mut es := []int{}
	mut ss := []int{}
	for s in 0 .. dyn_max_slots {
		l := int(m.dyn_owner[s])
		if l < 0 {
			continue
		}
		cur := int(m.dyn_slot_exp[s])
		ini := int(m.dyn_init_exp[s])
		if cur != ini && ini >= 0 {
			ls << l
			es << ini
			ss << s
			if ls.len == m.dyn_batch {
				m.dyn_upload_batch(mut ls, mut es, mut ss)!
			}
		}
	}
	m.dyn_upload_batch(mut ls, mut es, mut ss)!
	// Rebuild pin_slot from the boot layout.
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			m.pin_slot[l][e] = -1
		}
	}
	for s in 0 .. dyn_max_slots {
		l := int(m.dyn_owner[s])
		if l < 0 {
			continue
		}
		ini := int(m.dyn_init_exp[s])
		m.dyn_slot_exp[s] = i16(ini)
		if ini >= 0 {
			m.pin_slot[l][ini] = i32(s)
		}
	}
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			m.dyn_freq[l][e] = 0
			m.dyn_last[l][e] = 0
			m.dyn_warmc[l][e] = 0
			m.dyn_prop_l[l] = -1
		}
	}
	for w in 0 .. dyn_w {
		for l in 0 .. n_layers {
			for j in 0 .. top_k {
				m.dyn_win[w][l][j] = -1
			}
		}
	}
	m.dyn_tick = 0
	m.dyn_warm_tok = 0
}

// Restore the dynamic state captured in a prefix snapshot. VRAM slots are
// re-uploaded only where the resident expert differs, so restoring is still a
// one-shot DMA burst rather than a full slab reload.
fn (mut m Model) dyn_restore_from(snap &PrefixSnapshot) ! {
	// Fold any in-flight swap into the host-side maps before comparing against
	// the snapshot; otherwise the pending H2D would land in VRAM while the map
	// still claims the evicted expert (VRAM and slot_map must never diverge).
	m.dyn_commit()!
	m.drv.stream_sync(m.dyn_dsw)!
	m.dyn_pn = 0
	mut ls := []int{}
	mut es := []int{}
	mut ss := []int{}
	for s in 0 .. dyn_max_slots {
		l := int(m.dyn_owner[s])
		if l < 0 {
			continue
		}
		want := int(snap.dyn_slot_exp[s])
		have := int(m.dyn_slot_exp[s])
		if want != have && want >= 0 {
			ls << l
			es << want
			ss << s
			if ls.len == m.dyn_batch {
				m.dyn_upload_batch(mut ls, mut es, mut ss)!
			}
		}
	}
	m.dyn_upload_batch(mut ls, mut es, mut ss)!
	m.dyn_tick = snap.dyn_tick
	m.dyn_freq = snap.dyn_freq
	m.dyn_last = snap.dyn_last
	m.dyn_win = snap.dyn_win
	m.dyn_slot_exp = snap.dyn_slot_exp
	m.dyn_warmc = snap.dyn_warmc
	m.dyn_warm_tok = snap.dyn_warm_tok
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			m.pin_slot[l][e] = -1
		}
	}
	for s in 0 .. dyn_max_slots {
		l := int(m.dyn_owner[s])
		e := int(m.dyn_slot_exp[s])
		if l >= 0 && e >= 0 {
			m.pin_slot[l][e] = i32(s)
		}
	}
}

pub fn (mut m Model) setup_pinning(core string) ! {
	a := m.arena
	// C2 dynamic cache is the default; QWEN4_PIN_DYNAMIC=0 opts out. It is only
	// armed by dyn_init_cache() once the pin slab exists, so disabling pinning
	// (QWEN4_PIN_EXPERTS=0 / no free VRAM) leaves every dyn_* hook inert.
	dyn_req := os.getenv('QWEN4_PIN_DYNAMIC') != '0'
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			m.pin_slot[l][e] = -1
		}
	}
	if a.expert_quant != 1 { // Q3_K only
		return
	}
	if os.getenv('QWEN4_PIN_EXPERTS') == '0' {
		return
	}
	mut pin_max := pin_default_max
	max_env := os.getenv('QWEN4_PIN_MAX')
	if max_env != '' {
		pin_max = max_env.int()
	}
	if pin_max <= 0 {
		return
	}
	// Locate the calibration histogram: explicit file, else sibling of core,
	// else the repo build directory.
	mut path := os.getenv('QWEN4_PIN_FILE')
	if path == '' {
		sib := os.dir(core) + '/route_cal.json'
		if os.exists(sib) {
			path = sib
		} else if os.exists('build/route_cal.json') {
			path = 'build/route_cal.json'
		}
	}
	if path == '' || !os.exists(path) {
		return
	}
	txt := os.read_file(path) or { return }
	hist := pin_parse_hist(txt) or {
		println('pin: ${err} (pinning off)')
		return
	}
	// Dynamic sizing after the Arena slab already exists.
	info := m.drv.mem_get_info()!
	free_b := info.free
	stride := u64(expert_q3k_bytes)
	if free_b <= pin_headroom_bytes + pin_tail_bytes + stride {
		return
	}
	avail := free_b - pin_headroom_bytes - pin_tail_bytes
	mut n_pin := int(avail / stride)
	if n_pin > pin_max {
		n_pin = pin_max
	}
	if n_pin > n_layers * n_experts {
		n_pin = n_layers * n_experts
	}
	if n_pin <= 0 {
		return
	}
	pool_bytes := u64(n_pin) * stride + pin_tail_bytes
	dpool := m.drv.mem_alloc(pool_bytes) or {
		println('pin: cuMemAlloc(${pool_bytes} B) failed (pinning off)')
		return
	}
	m.d_pin_pool = dpool
	// Carve the tail into 256-byte-aligned single-token decode views.
	mut tail := (dpool + u64(n_pin) * stride + u64(255)) & ~u64(255)
	m.d_dec_x_q8k = tail
	tail = (tail + 2560 + 255) & ~u64(255)
	m.d_dec_meta = tail
	tail = (tail + 128 + 255) & ~u64(255)
	m.d_dec_gu = tail
	tail = (tail + u64(2 * top_k * d_ff) * 4 + 255) & ~u64(255)
	m.d_dec_mid_q8k = tail
	tail = (tail + u64(top_k * 2 * 292) + 255) & ~u64(255)
	m.d_dec_y_gpu = tail
	tail = (tail + u64(d_model) * 4 + 255) & ~u64(255)
	m.d_dec_idx0 = tail
	tail = (tail + 256 + 255) & ~u64(255)
	// d_dec_idx0 = 0 once at boot (the down-scatter token index).
	zero := i32(0)
	m.drv.memcpy_htod(m.d_dec_idx0, unsafe { voidptr(&zero) }, 4)!
	// Assign slots and upload each pinned expert once.
	order := pin_assign(hist)
	t0 := C.qw4_now_us()
	stg := a.h_prefill_stg
	for s in 0 .. n_pin {
		idx := order[s]
		l := idx / n_experts
		e := idx % n_experts
		src := unsafe { voidptr(u64(a.h_experts) + u64(idx) * stride) }
		if C.avx2_moe_copy(m.cpu_pool, stg, src, stride, 1, 4) != 0 {
			return error('pin upload copy failed (pool poisoned)')
		}
		m.drv.memcpy_htod(dpool + u64(s) * stride, stg, stride)!
		m.pin_slot[l][e] = i32(s)
	}
	m.n_pinned = n_pin
	if dyn_req {
		// QWEN4_DYN_K caps swaps/token (0 disables swapping but keeps the
		// machinery warm for A/B; default 2 balances CPU/GPU on a quiet host).
		mut kc := 2
		kv := os.getenv('QWEN4_DYN_K')
		if kv != '' {
			n := kv.int()
			if n >= 0 && n <= dyn_k {
				kc = n
			}
		}
		m.dyn_kcap = kc
		m.dyn_init_cache()!
	}
	up_s := f64(C.qw4_now_us() - t0) / 1e6
	free_rem := (free_b - pool_bytes) / (1024 * 1024)
	println('pin: n=${n_pin}/${n_layers * n_experts} (${f64(n_pin) * f64(stride) / (1024.0 * 1024.0):.1f} MiB, free_rem=${free_rem} MiB, upload=${up_s:.2f}s)')
}

// ------------------------------------------------------------- launch helpers

fn (mut m Model) gemv(w u64, q8 u64, d8 u64, n_in int, n_out int, y u64) ! {
	m.kt.qwen4_gemv_q4_0(m.drv, u32(cdiv(n_out, 32)), 1, 1, 256, 1, 1, 0, m.compute, w, q8,
		d8, n_in, n_out, y)!
}

fn (mut m Model) quant(x u64, n int) ! {
	sc := m.arena.scratch
	m.kt.qwen4_quant_q8_1(m.drv, u32(cdiv(n / 32, 256)), 1, 1, 256, 1, 1, 0, m.compute, x,
		sc.q8_buf, sc.d8_buf, sc.s8_buf, n)!
}

fn (mut m Model) rmsnorm_g(x u64, w u64, y u64, n_groups int, group int) ! {
	m.kt.qwen4_rmsnorm_grouped_f32(m.drv, u32(n_groups), 1, 1, 256, 1, 1, 0, m.compute, x, w,
		y, n_groups, group, m.eps)!
}

fn (mut m Model) add_res(a u64, b u64, y u64, n int) ! {
	m.kt.qwen4_add_residual(m.drv, u32(cdiv(n, 256)), 1, 1, 256, 1, 1, 0, m.compute, a, b, y,
		n)!
}

// ------------------------------------------------------------- RoPE (CPU)

// cos/sin[i] = cos/sin(pos * theta^(-i/32)), i in 0..31 (rot = 64).
fn rope_cs(pos int, theta f64, cos &f32, sin &f32) {
	for i in 0 .. rope_half {
		f := 1.0 / math.pow(theta, f64(i) / f64(rope_half))
		a := f64(pos) * f
		unsafe {
			cos[i] = f32(math.cos(a))
			sin[i] = f32(math.sin(a))
		}
	}
}

// Write the four cos/sin slices (pos and group-start) into pinned staging and
// upload once to the rope scratch view.
fn (mut m Model) upload_rope(pos int) ! {
	trusted := m.arena.h_rope
	gstart := pos - (pos % indexer_ratio)
	rope_cs(pos, m.rope_theta, fp_at(trusted, 0), fp_at(trusted, 32 * 4))
	rope_cs(gstart, m.rope_theta, fp_at(trusted, 64 * 4), fp_at(trusted, 96 * 4))
	m.drv.memcpy_htod_async(m.arena.scratch.rope, trusted, 512, m.compute)!
}

@[inline]
fn rope_cos_pos(m &Model) u64 {
	return m.arena.scratch.rope
}

@[inline]
fn rope_sin_pos(m &Model) u64 {
	return m.arena.scratch.rope + 32 * 4
}

@[inline]
fn rope_cos_grp(m &Model) u64 {
	return m.arena.scratch.rope + 64 * 4
}

@[inline]
fn rope_sin_grp(m &Model) u64 {
	return m.arena.scratch.rope + 96 * 4
}

// ------------------------------------------------------- KV quantiser (CPU)

// Symmetric Q8_0 blocks: [f16 d][32 i8], d = amax/127. Matches kv_at<false>.
fn quant_kv_q8(src &f32, n int, dst &u8) {
	nb := n / 32
	for b in 0 .. nb {
		// Stage this block before writing dst: callers quantise K in place
		// (src == dst), and writing block 0's fp16 scale at dst[0..1] would
		// otherwise clobber the low 16 bits of src[0] before it is read.
		mut blk := [32]f32{}
		for j in 0 .. 32 {
			blk[j] = unsafe { src[b * 32 + j] }
		}
		mut amax := f32(0)
		for j in 0 .. 32 {
			a := blk[j]
			aa := if a < 0 { -a } else { a }
			if aa > amax {
				amax = aa
			}
		}
		h := u16(C.qw4_f32_to_f16(amax / 127.0))
		unsafe {
			dst[b * 34] = u8(h & 0xff)
			dst[b * 34 + 1] = u8(h >> 8)
		}
		if amax == 0 {
			for j in 0 .. 32 {
				unsafe {
					dst[b * 34 + 2 + j] = u8(0)
				}
			}
			continue
		}
		idv := f32(127.0) / amax
		for j in 0 .. 32 {
			v := int(C.nearbyintf(blk[j] * idv))
			q := if v > 127 { 127 } else if v < -127 { -127 } else { v }
			unsafe {
				dst[b * 34 + 2 + j] = u8(q & 0xff)
			}
		}
	}
}

// Q4_0 blocks: [f16 d][16 nibbles], value = (nib-8)*d. Matches kv_at<true>.
fn quant_kv_q4(src &f32, n int, dst &u8) {
	nb := n / 32
	for b in 0 .. nb {
		mut amax := f32(0)
		mut maxv := f32(0)
		for j in 0 .. 32 {
			a := unsafe { src[b * 32 + j] }
			aa := if a < 0 { -a } else { a }
			if aa > amax {
				amax = aa
				maxv = a
			}
		}
		d := maxv / -8.0
		h := u16(C.qw4_f32_to_f16(d))
		unsafe {
			dst[b * 18] = u8(h & 0xff)
			dst[b * 18 + 1] = u8(h >> 8)
		}
		idv := if d != 0 { f32(1.0) / d } else { f32(0) }
		mut nib := [32]int{}
		for j in 0 .. 32 {
			v := int(unsafe { src[b * 32 + j] } * idv + 8.5)
			nib[j] = if v < 0 { 0 } else if v > 15 { 15 } else { v }
		}
		for j in 0 .. 16 {
			unsafe {
				dst[b * 18 + 2 + j] = u8(nib[j] | (nib[j + 16] << 4))
			}
		}
	}
}

// ------------------------------------------------------------ HC blocks

// Pre-block GatedResidual mix: xn -> 256 bottleneck -> mixed 2048, plus inj[4].
// Five dependent launches (norm+quant, down+inject, quant, up, reduce+quant),
// down from seven; the fp32 arithmetic is identical to the old chain.
fn (mut m Model) hc_pre(norm_w u64, down_w u64, up_w u64, inj_w u64, x_dst u64) ! {
	sc := m.arena.scratch
	m.kt.qwen4_hc_norm_quant(m.drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, m.compute,
		sc.h_streams, norm_w, sc.hc_xn, sc.q8_buf, sc.d8_buf, sc.s8_buf, hc_streams, d_model,
		m.eps)!
	m.kt.qwen4_hc_down_inj(m.drv, u32(cdiv(hc_lowrank, 32) + hc_streams), 1, 1, 256, 1, 1, 0,
		m.compute, down_w, inj_w, sc.q8_buf, sc.d8_buf, hc_streams * d_model, hc_lowrank,
		sc.hc_mid, sc.hc_inj, hc_streams)!
	m.quant(sc.hc_mid, hc_lowrank)!
	m.kt.qwen4_hc_up(m.drv, u32(cdiv(hc_streams * d_model, 32)), 1, 1, 256, 1, 1, 0,
		m.compute, up_w, sc.q8_buf, sc.d8_buf, hc_lowrank, hc_streams * d_model, sc.hc_u)!
	// Also quantises the block input, so GDN/QSA skip their own quant kernel.
	m.kt.qwen4_hc_reduce_quant(m.drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		sc.hc_u, sc.hc_xn, x_dst, sc.q8_buf, sc.d8_buf, sc.s8_buf, d_model, hc_streams)!
}

fn (mut m Model) hc_post(y_src u64) ! {
	sc := m.arena.scratch
	m.kt.qwen4_hc_post(m.drv, u32(cdiv(d_model * hc_streams, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, sc.h_streams, sc.hc_inj, y_src, d_model)!
}

// --------------------------------------------------------------- GDN layer

fn (mut m Model) run_gdn(l int, x_in u64) ! {
	sc := m.arena.scratch
	a := m.arena
	gdn_idx := l - (l >> 2)
	state := a.d_gdn_state + u64(gdn_idx) * (u64(gdn_state_bytes) / 30)
	conv_ring := a.d_gdn_conv + u64(gdn_idx) * (u64(conv_state_bytes) / 30)
	layer := a.d_dense

	key_dim := gdn_hk * gdn_head_dim
	value_dim := gdn_hv * gdn_head_dim
	qkv_dim := 2 * key_dim + value_dim

	t_qkvz := C.qw4_now_us()
	// x_in is already Q8_1 (fused into hc_reduce_quant), so no quant here.
	m.gemv(soff(layer, dense_gdn_qkv[l]), sc.q8_buf, sc.d8_buf, d_model, qkv_dim, sc.gdn_qkv)!
	m.gemv(soff(layer, dense_gdn_z[l]), sc.q8_buf, sc.d8_buf, d_model, value_dim, sc.gdn_z)!
	m.prof_gdn_qkvz_us += m.mark(t_qkvz)!

	t_ab := C.qw4_now_us()
	m.gemv(soff(layer, dense_gdn_b[l]), sc.q8_buf, sc.d8_buf, d_model, gdn_hv, sc.gdn_b)!
	m.gemv(soff(layer, dense_gdn_a[l]), sc.q8_buf, sc.d8_buf, d_model, gdn_hv, sc.gdn_a)!
	m.prof_gdn_ab_us += m.mark(t_ab)!

	// depthwise causal conv (k=4, dilation 1) + silu, then split q|k|v
	t_conv := C.qw4_now_us()
	m.kt.qwen4_conv_step(m.drv, 32, 1, 1, 256, 1, 1, 0, m.compute, conv_ring,
		soff(layer, dense_gdn_conv[l]), sc.gdn_qkv, sc.q_gate, qkv_dim, gdn_conv_k)!
	m.prof_gdn_conv_us += m.mark(t_conv)!

	q_ptr := sc.q_gate
	k_ptr := sc.q_gate + u64(key_dim) * 4
	v_ptr := sc.q_gate + u64(2 * key_dim) * 4
	t_ng := C.qw4_now_us()
	m.kt.qwen4_gdn_l2norm(m.drv, u32(gdn_hk), 1, 1, u32(gdn_head_dim), 1, 1, 0, m.compute,
		q_ptr, k_ptr, gdn_hk, gdn_head_dim, m.eps)!
	m.kt.qwen4_gdn_gates(m.drv, 1, 1, 1, 32, 1, 1, 0, m.compute, sc.gdn_a, sc.gdn_b,
		soff(layer, dense_gdn_alog[l]), soff(layer, dense_gdn_dt[l]), sc.gdn_decay, sc.gdn_beta,
		gdn_hv)!
	m.prof_gdn_ng_us += m.mark(t_ng)!

	t_step := C.qw4_now_us()
	m.kt.qwen4_gdn_step(m.drv, u32(gdn_hv), 1, 1, 256, 1, 1, 0, m.compute, state, q_ptr, k_ptr,
		v_ptr, sc.gdn_decay, sc.gdn_beta, sc.gdn_z, soff(layer, dense_gdn_norm[l]), sc.gdn_o,
		m.eps)!
	m.prof_gdn_step_us += m.mark(t_step)!

	t_out := C.qw4_now_us()
	m.quant(sc.gdn_o, value_dim)!
	m.gemv(soff(layer, dense_gdn_out[l]), sc.q8_buf, sc.d8_buf, value_dim, d_model, sc.x_out)!
	m.prof_gdn_out_us += m.mark(t_out)!
}

// --------------------------------------------------------------- QSA layer

fn (mut m Model) append_kv(kv_layer u64, k_dev u64, v_dev u64, pos int) ! {
	h := m.arena.h_kv_tmp
	m.drv.memcpy_dtoh_async(h, k_dev, 2048, m.compute)!
	m.drv.memcpy_dtoh_async(voidptr(u64(h) + 2048), v_dev, 2048, m.compute)!
	m.drv.stream_sync(m.compute)!

	if m.kv_q4 {
		quant_kv_q4(unsafe { &f32(h) }, qsa_hkv * qsa_head_dim, unsafe { &u8(h) })
		quant_kv_q4(unsafe { &f32(u64(h) + 2048) }, qsa_hkv * qsa_head_dim, unsafe {
			&u8(u64(h) + 1024)
		})
		blk := u64(qsa_hkv * qsa_head_dim / 32) * 18
		off := u64(pos) * blk
		m.drv.memcpy_htod_async(kv_layer + off, h, blk, m.compute)!
		m.drv.memcpy_htod_async(kv_layer + m.kv_half_bytes + off, voidptr(u64(h) + 1024),
			blk, m.compute)!
	} else {
		quant_kv_q8(unsafe { &f32(h) }, qsa_hkv * qsa_head_dim, unsafe { &u8(h) })
		quant_kv_q8(unsafe { &f32(u64(h) + 2048) }, qsa_hkv * qsa_head_dim, unsafe {
			&u8(u64(h) + 1024)
		})
		blk := u64(qsa_hkv * qsa_head_dim / 32) * 34
		off := u64(pos) * blk
		m.drv.memcpy_htod_async(kv_layer + off, h, blk, m.compute)!
		m.drv.memcpy_htod_async(kv_layer + m.kv_half_bytes + off, voidptr(u64(h) + 1024),
			blk, m.compute)!
	}
}

fn (mut m Model) run_qsa(l int, x_in u64) ! {
	sc := m.arena.scratch
	a := m.arena
	qsa_idx := l >> 2
	layer := a.d_dense
	kv_layer := a.d_qsa_kv + u64(qsa_idx) * m.kv_layer_stride
	idx_layer := a.d_qsa_idx_k + u64(qsa_idx) * m.idx_layer_stride
	roll_sum := sc.idx_roll_sum + u64(qsa_idx) * u64(indexer_head_dim) * 4

	// x_in is already Q8_1 (fused into hc_reduce_quant).
	m.gemv(soff(layer, dense_qsa_q[l]), sc.q8_buf, sc.d8_buf, d_model, qsa_hq * qsa_head_dim * 2,
		sc.q_gate)!
	m.gemv(soff(layer, dense_qsa_k[l]), sc.q8_buf, sc.d8_buf, d_model, qsa_hkv * qsa_head_dim,
		sc.k_tmp)!
	m.gemv(soff(layer, dense_qsa_v[l]), sc.q8_buf, sc.d8_buf, d_model, qsa_hkv * qsa_head_dim,
		sc.v_tmp)!
	m.gemv(soff(layer, dense_qsa_idx_qk[l]), sc.q8_buf, sc.d8_buf, d_model,
		(indexer_heads + 1) * indexer_head_dim, sc.idx_qk_tmp)!

	m.upload_rope(m.pos)!

	// q (first 4096 of q_gate), k, and indexer q: (1+w) norm then RoPE
	m.kt.qwen4_head_norm_rope_f32(m.drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, m.compute,
		sc.q_gate, soff(layer, dense_qsa_q_norm[l]), rope_cos_pos(m), rope_sin_pos(m), sc.q_gate,
		qsa_hq, qsa_head_dim, qsa_rot, m.eps)!
	m.kt.qwen4_head_norm_rope_f32(m.drv, u32(qsa_hkv), 1, 1, 256, 1, 1, 0, m.compute, sc.k_tmp,
		soff(layer, dense_qsa_k_norm[l]), rope_cos_pos(m), rope_sin_pos(m), sc.k_tmp, qsa_hkv,
		qsa_head_dim, qsa_rot, m.eps)!
	m.kt.qwen4_head_norm_rope_f32(m.drv, u32(indexer_heads), 1, 1, 256, 1, 1, 0, m.compute,
		sc.idx_qk_tmp, soff(layer, dense_qsa_idx_qn[l]), rope_cos_pos(m), rope_sin_pos(m),
		sc.idx_qk_tmp, indexer_heads, indexer_head_dim, qsa_rot, m.eps)!

	m.append_kv(kv_layer, sc.k_tmp, sc.v_tmp, m.pos)!

	// indexer k token (last 128 of idx_qk_tmp) -> rolling mean-pool cache
	idx_k_tok := sc.idx_qk_tmp + u64(indexer_heads * indexer_head_dim) * 4
	m.kt.qwen4_qsa_indexer_append(m.drv, 1, 1, 1, 128, 1, 1, 0, m.compute, idx_layer,
		roll_sum, idx_k_tok, soff(layer, dense_qsa_idx_kn[l]), rope_cos_grp(m),
		rope_sin_grp(m), m.eps, m.pos, qsa_rot)!

	// sparse indexer: dense below the group budget, else top-512 groups
	n_valid := m.pos + 1
	ngroups := n_valid / indexer_ratio
	bypass := if ngroups <= indexer_budget / indexer_ratio { 1 } else { 0 }
	m.kt.qwen4_qsa_index(m.drv, 1, 1, 1, 256, 1, 1, 0, m.compute, sc.idx_qk_tmp, idx_layer,
		n_valid, bypass, sc.idx_scores, sc.active_groups, sc.idx_n_active)!

	mut n_active := ngroups
	if bypass == 0 {
		m.drv.memcpy_dtoh_async(a.h_argmax, sc.idx_n_active, 4, m.compute)!
		m.drv.stream_sync(m.compute)!
		n_active = unsafe { *&i32(a.h_argmax) }
	}
	tail_from := ngroups * indexer_ratio
	n_tail := n_valid - tail_from

	p_out := sc.split_kv_out
	pm := sc.split_kv_out + u64(qsa_hq * 8 * qsa_head_dim) * 4
	pl := pm + u64(qsa_hq * 8) * 4
	if m.kv_q4 {
		m.kt.qwen4_qsa_attend_q4(m.drv, 2, 8, 1, 256, 1, 1, 0, m.compute, sc.q_gate, kv_layer,
			kv_layer + m.kv_half_bytes, sc.active_groups, n_active, tail_from, n_tail, p_out, pm,
			pl)!
	} else {
		m.kt.qwen4_qsa_attend_q8(m.drv, 2, 8, 1, 256, 1, 1, 0, m.compute, sc.q_gate, kv_layer,
			kv_layer + m.kv_half_bytes, sc.active_groups, n_active, tail_from, n_tail, p_out, pm,
			pl)!
	}

	gate := sc.q_gate + u64(qsa_hq * qsa_head_dim) * 4
	m.kt.qwen4_qsa_reduce_gate(m.drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, m.compute, p_out, pm,
		pl, gate, sc.k_tmp)!

	m.quant(sc.k_tmp, qsa_hq * qsa_head_dim)!
	m.gemv(soff(layer, dense_qsa_o[l]), sc.q8_buf, sc.d8_buf, qsa_hq * qsa_head_dim, d_model,
		sc.x_out)!
}

// --------------------------------------------------------------- MoE block

// ------------------------------------------------- router-skew telemetry
//
// Zero-allocation, fixed-size recording of the top-8 expert ids per layer.
// `ids` points at 8 int32 ids that are already on the host (in the dispatch
// packet), so recording adds no PCIe traffic and no heap traffic. Enabled only
// under --serve, so --gen/--prefill and the zero-alloc decode gate are
// unaffected.

fn (mut m Model) route_record(l int, ids &i32) {
	for e in 0 .. top_k {
		m.route_hist[l][int(unsafe { ids[e] })]++
	}
	rp := int(m.route_win_pos[l])
	for e in 0 .. top_k {
		m.route_win[l][rp][e] = unsafe { ids[e] }
	}
	if l == 0 {
		m.route_tokens++ // one token = one pass through all 40 layers
	}
	// Measurement hook (Stage-0 trace dumps): one line per (token, layer) with the
	// exact top-k expert ids. Off unless QWEN4_ROUTE_TRACE=1, so it never runs on a
	// measured path.
	if m.route_trace {
		mut sb := strings.new_builder(64)
		for e in 0 .. top_k {
			if e > 0 {
				sb.write_string(',')
			}
			sb.write_string('${unsafe { ids[e] }}')
		}
		println('RTRACE ${m.route_tokens} ${l} ${sb.str()}')
	}
	filled := int(m.route_win_n[l])
	// Distinct experts across the M most recent tokens, for M = 2,3,4.
	mut uniq := [4 * top_k]i32{}
	for mm in 2 .. 5 {
		if filled + 1 < mm {
			continue
		}
		mut nu := 0
		for k in 0 .. mm {
			slot := (rp - k + 4) % 4
			for e in 0 .. top_k {
				v := m.route_win[l][slot][e]
				mut seen := false
				for j in 0 .. nu {
					if uniq[j] == v {
						seen = true
						break
					}
				}
				if !seen {
					uniq[nu] = v
					nu++
				}
			}
		}
		match mm {
			2 {
				m.route_e2[l] += u64(nu)
				m.route_m2[l]++
			}
			3 {
				m.route_e3[l] += u64(nu)
				m.route_m3[l]++
			}
			else {
				m.route_e4[l] += u64(nu)
				m.route_m4[l]++
			}
		}
	}
	m.route_win_pos[l] = u8((rp + 1) % 4)
	if filled < 4 {
		m.route_win_n[l] = u8(filled + 1)
	}
}

fn (mut m Model) route_win_reset() {
	// Clear only the 4-token sliding window: a conversation boundary must not
	// blend the M=2/3/4 windows of unrelated prompts, but the histogram keeps
	// accumulating across the whole calibration set.
	for l in 0 .. n_layers {
		for k in 0 .. 4 {
			for e in 0 .. top_k {
				m.route_win[l][k][e] = 0
			}
		}
		m.route_win_pos[l] = 0
		m.route_win_n[l] = 0
	}
}

fn (mut m Model) reset_route() {
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			m.route_hist[l][e] = 0
		}
		for k in 0 .. 4 {
			for e in 0 .. top_k {
				m.route_win[l][k][e] = 0
			}
		}
		m.route_win_pos[l] = 0
		m.route_win_n[l] = 0
		m.route_e2[l] = 0
		m.route_e3[l] = 0
		m.route_e4[l] = 0
		m.route_m2[l] = 0
		m.route_m3[l] = 0
		m.route_m4[l] = 0
	}
	m.route_tokens = 0
	m.route_trace = os.getenv('QWEN4_ROUTE_TRACE') == '1'
}

// Write the 40x256 hit histogram and the per-layer mean distinct-expert counts
// as compact JSON. Command path only (allocates), never the token loop.
fn (mut m Model) route_dump(path string) ! {
	mut b := strings.new_builder(1 << 20)
	b.write_string('{"tokens":${m.route_tokens},"n_layers":${n_layers},"n_experts":${n_experts},"top_k":${top_k},"hist":[')
	for l in 0 .. n_layers {
		if l > 0 {
			b.write_string(',')
		}
		b.write_string('[')
		for e in 0 .. n_experts {
			if e > 0 {
				b.write_string(',')
			}
			b.write_string('${m.route_hist[l][e]}')
		}
		b.write_string(']')
	}
	b.write_string('],"e2":[')
	for l in 0 .. n_layers {
		if l > 0 {
			b.write_string(',')
		}
		b.write_string('${route_mean(m.route_e2[l], m.route_m2[l])}')
	}
	b.write_string('],"e3":[')
	for l in 0 .. n_layers {
		if l > 0 {
			b.write_string(',')
		}
		b.write_string('${route_mean(m.route_e3[l], m.route_m3[l])}')
	}
	b.write_string('],"e4":[')
	for l in 0 .. n_layers {
		if l > 0 {
			b.write_string(',')
		}
		b.write_string('${route_mean(m.route_e4[l], m.route_m4[l])}')
	}
	b.write_string('],"m2":[')
	for l in 0 .. n_layers {
		if l > 0 {
			b.write_string(',')
		}
		b.write_string('${m.route_m2[l]}')
	}
	b.write_string(']}')
	os.write_file(path, b.str())!
}

fn route_mean(sum u64, n u64) f64 {
	if n == 0 {
		return 0.0
	}
	return f64(sum) / f64(n)
}

fn (mut m Model) run_moe(l int, x_in u64) ! {
	sc := m.arena.scratch
	a := m.arena
	layer := a.d_dense
	shared := a.d_shared + u64(l) * u64(shared_layer_bytes)

	// Router -> packet (Q8_1 of x_in) on compute, DtoH on dma.
	// Two kernels: the 8-block scorer fills a 256-float logit row, then a
	// 1-block pass does the top-8 + softmax and writes the packet.
	t_router := C.qw4_now_us()
	m.kt.qwen4_router_score(m.drv, 8, 1, 1, 256, 1, 1, 0, m.compute, x_in,
		soff(layer, dense_router[l]), sc.router_logits, sc.moe_pkt)!
	m.kt.qwen4_router_top8(m.drv, 1, 1, 1, 256, 1, 1, 0, m.compute, sc.router_logits,
		sc.moe_pkt)!
	m.drv.event_record(m.ev_pkt, m.compute)!
	m.drv.stream_wait_event(m.dma, m.ev_pkt)!
	m.drv.memcpy_dtoh_async(a.h_moe_pkt, sc.moe_pkt, moe_packet_bytes, m.dma)!
	m.prof_router_us += m.mark(t_router)!

	// Shared expert (reads the packet's quantised x) while the CPU works.
	t_shared := C.qw4_now_us()
	pkt_q8 := sc.moe_pkt
	pkt_d8 := sc.moe_pkt + u64(d_model)
	m.gemv(shared + u64(shared_gate_off), pkt_q8, pkt_d8, d_model, d_ff, sc.ffn_gate)!
	m.gemv(shared + u64(shared_up_off), pkt_q8, pkt_d8, d_model, d_ff, sc.ffn_up)!
	// silu*up + its Q8_1 in one launch (the down GEMV consumes q8/d8 directly).
	m.kt.qwen4_swiglu_quant_q8_1(m.drv, 1, 1, 1, 256, 1, 1, 0, m.compute, sc.ffn_gate,
		sc.ffn_up, sc.ffn_gate, sc.q8_buf, sc.d8_buf, sc.s8_buf, d_ff)!
	m.gemv(shared + u64(shared_down_off), sc.q8_buf, sc.d8_buf, d_ff, d_model, sc.y_shared)!
	m.kt.qwen4_shared_expert_gate(m.drv, 1, 1, 1, 256, 1, 1, 0, m.compute,
		shared + u64(shared_gate_scale_off), pkt_q8, pkt_d8, sc.y_shared, d_model)!
	m.prof_shared_us += m.mark(t_shared)!

	// Routed experts on the 6-thread AVX2 pool (Q4_0 or Q3_K per the header).
	t_sync0 := C.qw4_now_us()
	m.drv.stream_sync(m.dma)!
	m.stat_sync_us += C.qw4_now_us() - t_sync0
	if m.profile {
		m.prof_pkt_us += C.qw4_now_us() - t_sync0
	}
	// The packet is already on the host (the DtoH above is drained); these are
	// stack arrays, so reading/recording allocates nothing. The split needs these
	// ids/weights too, so read them unconditionally.
	mut rids := [top_k]i32{}
	mut rws := [top_k]f32{}
	C.qw4_packet_experts(a.h_moe_pkt, unsafe { &rids[0] }, unsafe { &rws[0] })
	if m.route_enabled {
		m.route_record(l, unsafe { &rids[0] })
	}
	if m.dyn_on {
		m.dyn_observe(l, unsafe { &rids[0] })
	}
	layer_stride := i64(n_experts) * i64(a.expert_stride)
	layer_exp := unsafe { voidptr(u64(a.h_experts) + u64(i64(l) * layer_stride)) }

	if m.n_pinned == 0 {
		// ---- untouched CPU-only path (n_pinned == 0) ----
		if m.profile {
			m.pin_total += u64(top_k)
			m.ncpu_hist[top_k] += 1
		}
		t_cpu0 := C.qw4_now_us()
		rc := C.avx2_moe_layer(m.cpu_pool, a.expert_quant, layer_exp, a.h_moe_pkt,
			unsafe { &f32(a.h_y_delta) })
		dt_cpu := C.qw4_now_us() - t_cpu0
		m.stat_cpu_moe_us += dt_cpu
		if m.profile {
			m.prof_cpu_us += dt_cpu
		}
		if rc != 0 {
			return error('avx2_moe_layer failed on layer ${l} (rc=${rc})')
		}
		t_add := C.qw4_now_us()
		m.drv.memcpy_htod_async(sc.y_delta, a.h_y_delta, u64(d_model) * 4, m.dma)!
		m.drv.event_record(m.ev_delta, m.dma)!
		m.drv.stream_wait_event(m.compute, m.ev_delta)!
		m.add_res(sc.y_shared, sc.y_delta, sc.x_out, d_model)!
		m.prof_add_us += m.mark(t_add)!
		return
	}

	// ---- split GPU || CPU ----
	mut gpu_slot := [top_k]int{}
	mut gpu_w := [top_k]f32{}
	mut miss_ids := [top_k]i32{}
	mut miss_w := [top_k]f32{}
	mut kk := 0
	mut mm := 0
	for e in 0 .. top_k {
		id := int(rids[e])
		s := int(m.pin_slot[l][id])
		if s >= 0 {
			gpu_slot[kk] = s
			gpu_w[kk] = rws[e]
			kk++
		} else {
			miss_ids[mm] = i32(id)
			miss_w[mm] = rws[e]
			mm++
		}
	}
	if m.profile {
		m.pin_total += u64(top_k)
		m.pin_hits += u64(kk)
		m.ncpu_hist[mm] += 1
	}
	t_add := C.qw4_now_us()
	if kk == 0 {
		// All misses: identical to the CPU-only path.
		t_cpu0 := C.qw4_now_us()
		rc := C.avx2_moe_layer(m.cpu_pool, a.expert_quant, layer_exp, a.h_moe_pkt,
			unsafe { &f32(a.h_y_delta) })
		dt_cpu := C.qw4_now_us() - t_cpu0
		m.stat_cpu_moe_us += dt_cpu
		if m.profile {
			m.prof_cpu_us += dt_cpu
		}
		if rc != 0 {
			return error('avx2_moe_layer failed on layer ${l} (rc=${rc})')
		}
		m.drv.memcpy_htod_async(sc.y_delta, a.h_y_delta, u64(d_model) * 4, m.dma)!
		m.drv.event_record(m.ev_delta, m.dma)!
		m.drv.stream_wait_event(m.compute, m.ev_delta)!
		m.add_res(sc.y_shared, sc.y_delta, sc.x_out, d_model)!
		m.prof_add_us += m.mark(t_add)!
		return
	}

	// 1) Queue the GPU hits on compute_stream FIRST (behind shared_expert), so
	//    they execute strictly in parallel with the CPU misses below. One meta
	//    packet (kk / use_delta / slot ids / weights) drives four fixed-8-slot
	//    launches, so the shape never depends on the routing.
	mut meta := [18]i32{}
	meta[0] = i32(kk)
	meta[1] = if mm > 0 { 1 } else { 0 }
	for e in 0 .. kk {
		meta[2 + e] = i32(gpu_slot[e])
	}
	unsafe {
		C.memcpy(voidptr(u64(&meta[0]) + 40), voidptr(&gpu_w[0]), u64(kk) * 4)
	}
	m.drv.memcpy_htod_async(m.d_dec_meta, unsafe { voidptr(&meta[0]) }, 72, m.compute)!
	m.kt.qwen4_quant_q8k_from_pkt(m.drv, u32(d_model / 256), 1, 1, 256, 1, 1, 0, m.compute,
		sc.moe_pkt, m.d_dec_x_q8k, 1, d_model)!
	gu := u64(d_ff) * u64(d_model / 256) * 110
	exp := u64(a.expert_stride)
	m.kt.qwen4_zero_f32(m.drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		m.d_dec_y_gpu, d_model)!
	// gate+up for every active slot in one launch (27% more bandwidth than the
	// per-expert stream), then silu*up -> Q8_K for those slots in one launch.
	m.kt.qwen4_moe_gate_up(m.drv, u32(cdiv(d_ff, 8)), top_k, 2, 256, 1, 1, 0, m.compute,
		m.d_pin_pool, m.d_dec_meta, m.d_dec_x_q8k, m.d_dec_gu, d_model, d_ff,
		int(a.expert_stride), int(gu))!
	m.kt.qwen4_moe_swiglu_quant(m.drv, u32(cdiv(d_ff, 256)), top_k, 1, 256, 1, 1, 0,
		m.compute, m.d_dec_gu, m.d_dec_mid_q8k, m.d_dec_meta, d_ff)!
	// down stays one launch per expert: interleaving 8 expert streams in a single
	// grid loses 15% of the DRAM bandwidth, and this keeps the slot-order fp32
	// accumulate identical to the pre-batching code.
	for j in 0 .. kk {
		wb := m.d_pin_pool + u64(gpu_slot[j]) * exp
		mid_j := m.d_dec_mid_q8k + u64(j) * u64(d_ff / 256) * 292
		m.kt.qwen4_gemm_q3k(m.drv, u32(cdiv(d_model, 8)), 1, 1, 256, 1, 1, 0, m.compute, wb +
			2 * gu, mid_j, u64(0), m.d_dec_idx0, m.d_dec_meta + 40 + u64(j) * 4, 1, d_ff,
			d_model, m.d_dec_y_gpu, 1)!
	}

	// 2) CPU misses run concurrently (the GPU kernels above are still executing).
	if mm > 0 {
		mut pk := [moe_packet_bytes]u8{}
		unsafe { C.memcpy(voidptr(&pk[0]), a.h_moe_pkt, moe_packet_bytes) }
		C.qw4_packet_set_first(unsafe { voidptr(&pk[0]) }, unsafe { &miss_ids[0] },
			unsafe { &miss_w[0] }, mm)
		t_cpu0 := C.qw4_now_us()
		rc := C.avx2_moe_layer_n(m.cpu_pool, a.expert_quant, layer_exp,
			unsafe { voidptr(&pk[0]) }, unsafe { &f32(a.h_y_delta) }, mm)
		dt_cpu := C.qw4_now_us() - t_cpu0
		m.stat_cpu_moe_us += dt_cpu
		if m.profile {
			m.prof_cpu_us += dt_cpu
		}
		if rc != 0 {
			return error('avx2_moe_layer_n failed on layer ${l} (rc=${rc})')
		}
		m.drv.memcpy_htod_async(sc.y_delta, a.h_y_delta, u64(d_model) * 4, m.dma)!
		m.drv.event_record(m.ev_delta, m.dma)!
		m.drv.stream_wait_event(m.compute, m.ev_delta)!
	}
	// x_out = y_shared + (y_delta + y_gpu), in that exact fp32 order.
	m.kt.qwen4_moe_combine(m.drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		sc.y_shared, sc.y_delta, m.d_dec_y_gpu, m.d_dec_meta, sc.x_out, d_model)!
	m.prof_add_us += m.mark(t_add)!
}

// --------------------------------------------------------------- PLE

// 16 n-gram row ids (8 bigram + 8 trigram heads) from the recent token ring.
// `Qwen4MoeTextNGramEmbedding` hashes `XOR_s(tok[pos - s] * multiplier[s])`
// (newest token uses multiplier 0) and reduces modulo the head's prime vocab
// size before adding its offset.  Positions before the sequence start are
// `engram_pad_token` (config eos_token_id), and `_shift_right_ignore_eos`
// restarts a segment after every eos: if the previous token is eos, the token
// two back belongs to the old segment and is padded too.
fn ple_rows_for(hist &u32, pos int) [16]i64 {
	t0 := u64(unsafe { hist[pos & 7] })
	mut t1 := u64(engram_pad_token)
	mut t2 := u64(engram_pad_token)
	if pos >= 1 {
		t1 = u64(unsafe { hist[(pos - 1) & 7] })
	}
	if pos >= 2 {
		t2 = u64(unsafe { hist[(pos - 2) & 7] })
	}
	if t1 == u64(engram_pad_token) {
		t2 = u64(engram_pad_token)
	}

	m0 := u64(ple_layer_multipliers[0])
	m1 := u64(ple_layer_multipliers[1])
	m2 := u64(ple_layer_multipliers[2])

	mut rows := [16]i64{}
	for h in 0 .. ngram_heads {
		ng := if h < 8 { 2 } else { 3 }
		rows[h] = i64(C.qw4_ple_row(t0, t1, t2, ng, m0, m1, m2, u64(ngram_head_vocab_sizes[h]),
			u64(ngram_head_offsets[h])))
	}
	return rows
}

// B8a: prefetch identity covers the chunk's tokens plus the two preceding
// tokens (PLE n-gram rows hash the previous 1-2 tokens), so a ready buffer is
// reused only for the exact same chunk in the same sequence context.
fn prefill_chunk_tag(ids []u32, off int, n int, pos0 int, hist &u32) u64 {
	mut h := u64(0xcbf29ce484222325) ^ u64(pos0) ^ (u64(n) << 32)
	for t in 0 .. n {
		h = (h ^ u64(ids[off + t])) * u64(0x100000001b3)
	}
	if pos0 >= 1 {
		h = (h ^ u64(unsafe { hist[(pos0 - 1) & 7] })) * u64(0x100000001b3)
	}
	if pos0 >= 2 {
		h = (h ^ u64(unsafe { hist[(pos0 - 2) & 7] })) * u64(0x100000001b3)
	}
	return h
}

fn fill_prefill_ple_rows(rows voidptr, hist &u32, ids []u32, off int, n int, pos0 int) {
	mut h := [8]u32{}
	for i in 0 .. 8 {
		h[i] = unsafe { hist[i] }
	}
	p := unsafe { &i64(rows) }
	for t in 0 .. n {
		h[(pos0 + t) & 7] = ids[off + t]
		r := ple_rows_for(&h[0], pos0 + t)
		for k in 0 .. ngram_heads {
			unsafe {
				p[t * ngram_heads + k] = r[k]
			}
		}
	}
}

fn ple_prefetch_worker(io_p voidptr, rows voidptr, n_tokens int, dst voidptr) int {
	mut io := unsafe { &EngramIo(io_p) }
	io.gather_ple_batch(unsafe { &i64(rows) }, n_tokens, dst) or {
		eprintln('prefill PLE prefetch failed: ${err}')
		return 1
	}
	return 0
}

fn (mut m Model) ple_prefetch_drain() ! {
	if m.ple_pf_running {
		rc := m.ple_pf_th.wait()
		m.ple_pf_running = false
		if rc != 0 {
			m.ple_pf_ready = false
			return error('prefill PLE prefetch worker failed')
		}
		m.ple_pf_ready = true
	}
}

fn (mut m Model) ple_inject() ! {
	sc := m.arena.scratch
	a := m.arena
	layer := a.d_dense

	// gathered PLE_embedding is already in sc.ple_q8 (q8 | d8 | s8)
	ple_q := sc.ple_q8
	ple_d := sc.ple_q8 + u64(d_model)

	m.gemv(soff(layer, dense_ple_key[engram_layer]),
		ple_q, ple_d, d_model, hc_streams * d_model, sc.q_gate)!
	m.gemv(soff(layer, dense_ple_value[engram_layer]),
		ple_q, ple_d, d_model, d_model, sc.k_tmp)!

	m.rmsnorm_g(sc.q_gate, soff(layer, dense_ple_norm_key[engram_layer]), sc.q_gate,
		hc_streams, d_model)!
	m.rmsnorm_g(sc.h_streams, soff(layer, dense_ple_norm_query[engram_layer]), sc.hc_xn,
		hc_streams, d_model)!

	m.kt.qwen4_ple_gate(m.drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, m.compute, sc.q_gate,
		sc.hc_xn, sc.k_tmp, sc.ple_gated, d_model)!
	m.rmsnorm_g(sc.ple_gated, soff(layer, dense_ple_norm_conv[engram_layer]), sc.ple_normed,
		hc_streams, d_model)!
	m.kt.qwen4_ple_conv(m.drv, u32(cdiv(hc_streams * d_model, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, sc.ple_normed, soff(layer, dense_ple_conv[engram_layer]), a.d_ple_conv,
		sc.ple_conv, hc_streams * d_model)!
	m.add_res(sc.ple_gated, sc.ple_conv, sc.ple_gated, hc_streams * d_model)!
	m.add_res(sc.h_streams, sc.ple_gated, sc.h_streams, hc_streams * d_model)!
}

fn (mut m Model) ple_start() ! {
	// Compute the 16 rows and submit the batch at token start; it hides behind
	// layer 0. `begin_rows` is synchronous on the pread fallback.
	rows := ple_rows_for(unsafe { &m.tok_hist[0] }, m.pos)
	t0 := C.qw4_now_us()
	m.engram.begin_rows(unsafe { &rows[0] }, ngram_heads, unsafe { &m.ple_slots[0] })!
	t1 := C.qw4_now_us()
	m.stat_engram_sub_us += t1 - t0
	m.ple_submit_us = t1
	m.ple_pending = true
}

fn (mut m Model) ple_finish() ! {
	t0 := C.qw4_now_us()
	m.engram.wait_rows(unsafe { &m.ple_slots[0] }, ngram_heads)!
	t1 := C.qw4_now_us()
	m.stat_engram_us += t1 - t0
	m.stat_engram_lat_us += t1 - m.ple_submit_us
	m.engram.gather_q8_1(unsafe { &m.ple_slots[0] }, m.arena.h_ple_q8)
	m.drv.memcpy_htod_async(m.arena.scratch.ple_q8, m.arena.h_ple_q8,
		u64(engram_q8_1_bytes), m.compute)!
	m.ple_pending = false
	m.ple_inject()!
}

// --------------------------------------------------------------- embedding

// Dequantise one Q4_0 embedding row (72*16=1152 B) and broadcast it to all four
// HC streams (32 KiB) in pinned staging.
fn (mut m Model) load_token_embedding(token_id u32) {
	row_bytes := i64(1152)
	src := unsafe { voidptr(u64(m.arena.h_embed) + i64(token_id) * row_bytes) }
	dst := unsafe { &f32(m.arena.h_emb_row) }
	for b in 0 .. 64 {
		blk := unsafe { voidptr(u64(src) + i64(b * 18)) }
		scale := C.qw4_f16_to_f32(u16(u8_at(blk, 0)) | (u16(u8_at(blk, 1)) << 8))
		base := b * 32
		for j in 0 .. 16 {
			q := u8_at(blk, i64(2 + j))
			lo := scale * f32(int(q & 0x0f) - 8)
			hi := scale * f32(int(q >> 4) - 8)
			for s in 0 .. hc_streams {
				unsafe {
					dst[s * d_model + base + j] = lo
					dst[s * d_model + base + j + 16] = hi
				}
			}
		}
	}
}

// --------------------------------------------------------------- forward

// Drain `compute` and charge the elapsed time to one stage. Only active under
// `--profile-stages`; it deliberately serialises the pipeline, so the table is
// per-stage cost without the overlap that the normal decode path gets.
@[inline]
fn (mut m Model) mark(t0 u64) !u64 {
	if !m.profile {
		return u64(0)
	}
	m.drv.stream_sync(m.compute)!
	return C.qw4_now_us() - t0
}

fn (mut m Model) hc_final() ! {
	sc := m.arena.scratch
	layer := m.arena.d_dense
	m.kt.qwen4_hc_norm_quant(m.drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, m.compute,
		sc.h_streams, soff(layer, final_hc_norm), sc.hc_xn, sc.q8_buf, sc.d8_buf, sc.s8_buf,
		hc_streams, d_model, m.eps)!
	m.kt.qwen4_hc_down(m.drv, u32(cdiv(hc_lowrank, 32)), 1, 1, 256, 1, 1, 0, m.compute,
		soff(layer, final_hc_down), sc.q8_buf, sc.d8_buf, hc_streams * d_model, hc_lowrank,
		sc.hc_mid)!
	m.quant(sc.hc_mid, hc_lowrank)!
	m.kt.qwen4_hc_up(m.drv, u32(cdiv(hc_streams * d_model, 32)), 1, 1, 256, 1, 1, 0,
		m.compute, soff(layer, final_hc_up), sc.q8_buf, sc.d8_buf, hc_lowrank, hc_streams * d_model,
		sc.hc_u)!
	// mixed + its Q8_1 (the LM head consumes q8/d8 directly).
	m.kt.qwen4_hc_reduce_quant(m.drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		sc.hc_u, sc.hc_xn, sc.x_out, sc.q8_buf, sc.d8_buf, sc.s8_buf, d_model, hc_streams)!
}

// Single-token decode. ZERO heap allocations.
pub fn (mut m Model) forward_token(token_id u32, temperature f32) !u32 {
	if m.pos >= m.arena.plan.ctx {
		return error('context limit reached (${m.arena.plan.ctx})')
	}
	m.dyn_token_begin()!
	sc := m.arena.scratch
	a := m.arena
	layer := a.d_dense

	m.tok_hist[m.pos & 7] = token_id
	m.last_tok = token_id
	if m.has_engram {
		m.ple_start()!
	}

	t_embed := C.qw4_now_us()
	m.load_token_embedding(token_id)
	m.drv.memcpy_htod_async(sc.h_streams, a.h_emb_row, u64(hc_streams * d_model) * 4,
		m.compute)!
	m.prof_embed_us += m.mark(t_embed)!

	for l in 0 .. n_layers {
		if l == engram_layer && m.has_engram && m.ple_pending {
			t_ple := C.qw4_now_us()
			m.ple_finish()!
			m.prof_ple_us += m.mark(t_ple)!
		}

		// attention block
		t_hc := C.qw4_now_us()
		m.hc_pre(soff(layer, dense_hc_attn_norm[l]), soff(layer, dense_hc_attn_down[l]),
			soff(layer, dense_hc_attn_up[l]), soff(layer, dense_hc_attn_inject[l]), sc.x_in)!
		m.prof_hc_pre_us += m.mark(t_hc)!
		is_qsa := (l & 3) == 3
		t_attn := C.qw4_now_us()
		if !is_qsa {
			m.run_gdn(l, sc.x_in)!
		} else {
			m.run_qsa(l, sc.x_in)!
		}
		if m.profile {
			m.drv.stream_sync(m.compute)!
			if is_qsa {
				m.prof_qsa_us += C.qw4_now_us() - t_attn
			} else {
				m.prof_gdn_us += C.qw4_now_us() - t_attn
			}
		}
		t_post := C.qw4_now_us()
		m.hc_post(sc.x_out)!
		m.prof_hc_post_us += m.mark(t_post)!

		// mlp block
		t_hc2 := C.qw4_now_us()
		m.hc_pre(soff(layer, dense_hc_mlp_norm[l]), soff(layer, dense_hc_mlp_down[l]),
			soff(layer, dense_hc_mlp_up[l]), soff(layer, dense_hc_mlp_inject[l]), sc.x_in)!
		m.prof_hc_pre_us += m.mark(t_hc2)!
		m.run_moe(l, sc.x_in)!
		t_post2 := C.qw4_now_us()
		m.hc_post(sc.x_out)!
		m.prof_hc_post_us += m.mark(t_post2)!
	}

	// final HC mixer collapse -> 2048 vector, then untied LM head (hc_final
	// already publishes the Q8_1 of the collapsed vector).
	m.dyn_select()!
	t_head := C.qw4_now_us()
	m.hc_final()!
	m.gemv(a.d_lm_head, sc.q8_buf, sc.d8_buf, d_model, vocab, sc.logits)!
	m.prof_head_us += m.mark(t_head)!
	// Overlap the swap copies with the head: the GPU is busy with the 248k-row
	// LM head while the CPU stages the 8 expert blobs and dma stream drains them.
	m.dyn_upload()!

	m.pos++

	if temperature <= 0.0 {
		m.kt.qwen4_argmax_f32(m.drv, 1, 1, 1, 256, 1, 1, 0, m.compute, sc.logits, sc.argmax,
			vocab)!
		m.drv.memcpy_dtoh_async(a.h_argmax, sc.argmax, 4, m.compute)!
		t_gpu0 := C.qw4_now_us()
		m.drv.stream_sync(m.compute)!
		m.stat_gpu_us += C.qw4_now_us() - t_gpu0
		return u32(unsafe { *&i32(a.h_argmax) })
	}

	m.drv.memcpy_dtoh_async(a.h_logits, sc.logits, u64(vocab) * 4, m.compute)!
	t_gpu0 := C.qw4_now_us()
	m.drv.stream_sync(m.compute)!
	m.stat_gpu_us += C.qw4_now_us() - t_gpu0
	return m.sample(temperature)
}

// --------------------------------------------------------------- prefill
//
// Layer-major batched prefill. The chunk's hidden state H[t] (4 HC streams)
// stays resident; per layer the dense projections, shared expert and routed
// experts are batched over the chunk, while the stateful kernels (QSA core,
// GDN step, HC mix) run per token. See PrefillScratchViews for the live set.

const pf_hcsz = u64(hc_streams * d_model * 4) // bytes per token's 4-stream H
const pf_dbytes = u64(d_model * 4)

@[inline]
fn (m &Model) pf_gemm(w u64, q8 u64, d8 u64, ntok int, n_in int, n_out int, y u64) ! {
	if n_out >= 64 {
		m.kt.qwen4_gemm_q4_0_soa_2d(m.drv, u32(cdiv(n_out, 64)), u32(cdiv(ntok, 32)), 1, 128, 1, 1,
			0, m.compute, w, q8, d8, ntok, n_in, n_out, y)!
	} else {
		m.kt.qwen4_gemm_q4_0_soa(m.drv, u32(cdiv(n_out, 8)), u32(cdiv(ntok, 8)), 1, 256, 1, 1, 0,
			m.compute, w, q8, d8, ntok, n_in, n_out, y)!
	}
}

@[inline]
fn (m &Model) pf_quant_b(x u64, q u64, d u64, ntok int, n int) ! {
	m.kt.qwen4_quant_q8_1_batch(m.drv, u32(cdiv(n / 32, 256)), u32(ntok), 1, 256, 1, 1, 0,
		m.compute, x, q, d, ntok, n)!
}

fn (m &Model) pf_upload_rope(dst u64, pos int) ! {
	trusted := m.arena.h_rope
	gstart := pos - (pos % indexer_ratio)
	rope_cs(pos, m.rope_theta, fp_at(trusted, 0), fp_at(trusted, 32 * 4))
	rope_cs(gstart, m.rope_theta, fp_at(trusted, 64 * 4), fp_at(trusted, 96 * 4))
	m.drv.memcpy_htod_async(dst, trusted, 512, m.compute)!
}

// B6b: build the 128-f32 RoPE table for every token of a micro-chunk into a
// per-micro-chunk pinned slot and upload it with one HtoD copy.
fn (m &Model) pf_upload_rope_batch(dst u64, host voidptr, pos0 int, bn int) ! {
	for t in 0 .. bn {
		pos := pos0 + t
		gstart := pos - (pos % indexer_ratio)
		rope_cs(pos, m.rope_theta, fp_at(host, u64(t) * 512), fp_at(host, u64(t) * 512 + 32 * 4))
		rope_cs(gstart, m.rope_theta, fp_at(host, u64(t) * 512 + 64 * 4), fp_at(host,
			u64(t) * 512 + 96 * 4))
	}
	m.drv.memcpy_htod_async(dst, host, u64(bn) * 512, m.compute)!
}

// xn -> bottleneck -> mixed, plus inj[4], into x_dst. Mirrors decode hc_pre.
fn (m &Model) pf_hc_pre(norm_w u64, down_w u64, up_w u64, inj_w u64, h_ptr u64, inj_ptr u64, x_dst u64) ! {
	pv := m.arena.prefill
	n := hc_streams * d_model
	m.kt.qwen4_rmsnorm_grouped_f32(m.drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, m.compute, h_ptr,
		norm_w, pv.hc_xn, hc_streams, d_model, m.eps)!
	m.kt.qwen4_quant_q8_1(m.drv, u32(cdiv(n / 32, 256)), 1, 1, 256, 1, 1, 0, m.compute, pv.hc_xn,
		pv.q8_hc, pv.d8_hc, pv.s8_hc, n)!
	m.kt.qwen4_hc_down(m.drv, u32(cdiv(hc_lowrank, 32)), 1, 1, 256, 1, 1, 0, m.compute, down_w,
		pv.q8_hc, pv.d8_hc, n, hc_lowrank, pv.hc_mid)!
	m.kt.qwen4_hc_inject(m.drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, m.compute, inj_w, pv.q8_hc,
		pv.d8_hc, inj_ptr, n, hc_streams)!
	m.kt.qwen4_quant_q8_1(m.drv, u32(cdiv(hc_lowrank / 32, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		pv.hc_mid, pv.q8_hc, pv.d8_hc, pv.s8_hc, hc_lowrank)!
	m.kt.qwen4_hc_up(m.drv, u32(cdiv(n, 32)), 1, 1, 256, 1, 1, 0, m.compute, up_w, pv.q8_hc,
		pv.d8_hc, hc_lowrank, n, pv.hc_u)!
	m.kt.qwen4_hc_reduce(m.drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute, pv.hc_u,
		pv.hc_xn, x_dst, d_model, hc_streams)!
}

fn (m &Model) pf_hc_post(h_ptr u64, inj_ptr u64, y_ptr u64) ! {
	m.kt.qwen4_hc_post(m.drv, u32(cdiv(d_model * hc_streams, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, h_ptr, inj_ptr, y_ptr, d_model)!
}

// B8b: fused/weight-reused HyperConnection prefill chain over a micro-chunk.
// Scratch aliases dead pv.ydelta_dev; zero new VRAM. All arithmetic keeps the
// exact per-token fp32 expression and reduction order of the B6c kernels.
const pf_hc_bn = 64
const pf_hc_bm = 32

struct PfHcBufs {
	xn u64
	q8 u64
	d8 u64
	mid u64
	midq8 u64
	midd8 u64
	u u64
	part u64
}

fn pf_hc_bufs(base u64, bn int) PfHcBufs {
	n := hc_streams * d_model
	tok_n := u64(bn)
	mut off := base
	xn := off
	off = align_u64(xn + tok_n * u64(n) * 4, 256)
	q8 := off
	off = align_u64(q8 + tok_n * u64(n), 256)
	d8 := off
	off = align_u64(d8 + tok_n * u64(n / 32) * 4, 256)
	mid := off
	off = align_u64(mid + tok_n * u64(hc_lowrank) * 4, 256)
	midq8 := off
	off = align_u64(midq8 + tok_n * u64(hc_lowrank), 256)
	midd8 := off
	off = align_u64(midd8 + tok_n * u64(hc_lowrank / 32) * 4, 256)
	u := off
	off = align_u64(u + tok_n * u64(n) * 4, 256)
	part := off
	return PfHcBufs{
		xn: xn
		q8: q8
		d8: d8
		mid: mid
		midq8: midq8
		midd8: midd8
		u: u
		part: part
	}
}

fn (m &Model) pf_hc_norm_quant(norm_w u64, h_base u64, hb PfHcBufs, bn int) ! {
	m.kt.qwen4_hc_norm_quant_batch(m.drv, u32(hc_streams), u32(bn), 1, 256, 1, 1, 0,
		m.compute, h_base, norm_w, hb.xn, hb.q8, hb.d8, bn, hc_streams, d_model, m.eps)!
}

// Fuse sub-layer k's hc_post with sub-layer k+1's 4-stream RMSNorm + Q8_1 quant.
fn (m &Model) pf_hc_post_norm_quant(inj_base u64, y_base u64, norm_w u64, h_base u64,
	hb PfHcBufs, bn int) ! {
	m.kt.qwen4_hc_post_norm_quant_batch(m.drv, u32(hc_streams), u32(bn), 1, 256, 1, 1,
		0, m.compute, h_base, inj_base, y_base, norm_w, hb.xn, hb.q8, hb.d8, bn, hc_streams,
		d_model, m.eps)!
}

// After norm+quant: weight-reused down (+mid quant), inject, weight-reused up,
// and fused reduce_quant into x_dst + q_out/d_out.
fn (m &Model) pf_hc_pre_core(down_w u64, up_w u64, inj_w u64, inj_base u64, x_dst u64,
	q_out u64, d_out u64, hb PfHcBufs, bn int) ! {
	n := hc_streams * d_model
	m.kt.qwen4_hc_down_2d(m.drv, u32(cdiv(hc_lowrank, pf_hc_bn)), u32(cdiv(bn, pf_hc_bm)), 8,
		128, 1, 1, 0, m.compute, down_w, hb.q8, hb.d8, n, hc_lowrank, bn, hb.part)!
	m.kt.qwen4_hc_down_combine(m.drv, u32(bn), 1, 1, 256, 1, 1, 0, m.compute, hb.part,
		hc_lowrank, bn, hb.mid, hb.midq8, hb.midd8)!
	m.kt.qwen4_hc_inject_batch(m.drv, u32(hc_streams), u32(bn), 1, 256, 1, 1, 0, m.compute,
		inj_w, hb.q8, hb.d8, inj_base, n, hc_streams, bn)!
	m.kt.qwen4_hc_up_2d(m.drv, u32(cdiv(n, pf_hc_bn)), u32(cdiv(bn, pf_hc_bm)), 1, 256, 1, 1,
		0, m.compute, up_w, hb.midq8, hb.midd8, hc_lowrank, n, bn, hb.u)!
	m.kt.qwen4_hc_reduce_quant_batch(m.drv, u32(cdiv(d_model, 256)), u32(bn), 1, 256, 1, 1,
		0, m.compute, hb.u, hb.xn, x_dst, q_out, d_out, d_model, hc_streams, bn)!
}

fn (m &Model) pf_hc_post_batch(h_base u64, inj_base u64, y_base u64, bn int) ! {
	m.kt.qwen4_hc_post_batch(m.drv, u32(cdiv(d_model * hc_streams, 256)), u32(bn), 1,
		256, 1, 1, 0, m.compute, h_base, inj_base, y_base, d_model, hc_streams, bn)!
}

// Final collapse (mirrors decode hc_final's grid choice exactly so prefill and
// per-token decode agree bit for bit) -> x_out[0] = 2048-wide collapsed vector.
fn (m &Model) pf_hc_final(h_ptr u64) ! {
	pv := m.arena.prefill
	layer := m.arena.d_dense
	n := hc_streams * d_model
	m.kt.qwen4_rmsnorm_grouped_f32(m.drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, m.compute, h_ptr,
		soff(layer, final_hc_norm), pv.hc_xn, hc_streams, d_model, m.eps)!
	m.kt.qwen4_quant_q8_1(m.drv, u32(cdiv(n / 32, 256)), 1, 1, 256, 1, 1, 0, m.compute, pv.hc_xn,
		pv.q8_hc, pv.d8_hc, pv.s8_hc, n)!
	m.kt.qwen4_hc_down(m.drv, u32(cdiv(hc_lowrank, 32)), 1, 1, 256, 1, 1, 0, m.compute,
		soff(layer, final_hc_down), pv.q8_hc, pv.d8_hc, n, hc_lowrank, pv.hc_mid)!
	m.kt.qwen4_quant_q8_1(m.drv, u32(cdiv(hc_lowrank / 32, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		pv.hc_mid, pv.q8_hc, pv.d8_hc, pv.s8_hc, hc_lowrank)!
	m.kt.qwen4_hc_up(m.drv, u32(cdiv(n, 32)), 1, 1, 256, 1, 1, 0, m.compute,
		soff(layer, final_hc_up), pv.q8_hc, pv.d8_hc, hc_lowrank, n, pv.hc_u)!
	m.kt.qwen4_hc_reduce(m.drv, u32(cdiv(d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute, pv.hc_u,
		pv.hc_xn, pv.x_out, d_model, hc_streams)!
}

// PLE injection for one token: gathered Q8_1 (ple_q8) -> key/value -> gate ->
// causal conv -> add into H. Mirrors decode ple_inject but reads an explicit
// gathered row and H pointer. Element buffers reuse decode scratch (transient).
fn (mut m Model) pf_ple_inject_batch(base int, bn int) ! {
	pv := m.arena.prefill
	a := m.arena
	layer := a.d_dense
	n := d_model
	h_elems := hc_streams * d_model
	tok_n := u64(bn)
	mut off := pv.ydelta_dev
	q8 := off
	off = align_u64(q8 + tok_n * u64(n), 256)
	d8 := off
	off = align_u64(d8 + tok_n * u64(n / 32) * 4, 256)
	val := off
	off = align_u64(val + tok_n * u64(n) * 4, 256)
	key_out := off
	off = align_u64(key_out + tok_n * u64(h_elems) * 4, 256)
	qnorm := off
	off = align_u64(qnorm + tok_n * u64(h_elems) * 4, 256)
	gated := off
	off = align_u64(gated + tok_n * u64(h_elems) * 4, 256)
	packets := pv.ple_gather + u64(base) * u64(engram_q8_1_bytes)
	h_base := pv.h_streams + u64(base) * pf_hcsz
	m.kt.qwen4_ple_unpack_q8_batch(m.drv, u32(bn), 1, 1, 256, 1, 1, 0, m.compute,
		packets, q8, d8, bn, engram_q8_1_bytes, n)!
	m.pf_gemm(soff(layer, dense_ple_key[engram_layer]), q8, d8, bn, n, h_elems, key_out)!
	m.pf_gemm(soff(layer, dense_ple_value[engram_layer]), q8, d8, bn, n, n, val)!
	m.kt.qwen4_rmsnorm_grouped_batch(m.drv, u32(hc_streams), u32(bn), 1, 256, 1, 1, 0,
		m.compute, key_out, soff(layer, dense_ple_norm_key[engram_layer]), key_out,
		hc_streams, n, m.eps, bn, h_elems, h_elems)!
	m.kt.qwen4_rmsnorm_grouped_batch(m.drv, u32(hc_streams), u32(bn), 1, 256, 1, 1, 0,
		m.compute, h_base, soff(layer, dense_ple_norm_query[engram_layer]), qnorm,
		hc_streams, n, m.eps, bn, h_elems, h_elems)!
	m.kt.qwen4_ple_gate_batch(m.drv, u32(hc_streams), u32(bn), 1, 256, 1, 1, 0, m.compute,
		key_out, qnorm, val, gated, n, bn, h_elems, n)!
	m.kt.qwen4_rmsnorm_grouped_batch(m.drv, u32(hc_streams), u32(bn), 1, 256, 1, 1, 0,
		m.compute, gated, soff(layer, dense_ple_norm_conv[engram_layer]), key_out,
		hc_streams, n, m.eps, bn, h_elems, h_elems)!
	m.kt.qwen4_ple_conv_batch(m.drv, u32(cdiv(h_elems, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, key_out, soff(layer, dense_ple_conv[engram_layer]), a.d_ple_conv, qnorm,
		bn, h_elems)!
	m.kt.qwen4_add_residual(m.drv, u32(cdiv(bn * h_elems, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, gated, qnorm, gated, bn * h_elems)!
	m.kt.qwen4_add_residual(m.drv, u32(cdiv(bn * h_elems, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, h_base, gated, h_base, bn * h_elems)!
}

fn (m &Model) pf_ple_inject(h_ptr u64, ple_q8 u64) ! {
	sc := m.arena.scratch
	a := m.arena
	layer := a.d_dense
	ple_q := ple_q8
	ple_d := ple_q8 + u64(d_model) // d8 follows the 2048 int8 q8 bytes
	m.pf_gemm(soff(layer, dense_ple_key[engram_layer]), ple_q, ple_d, 1, d_model,
		hc_streams * d_model, sc.q_gate)!
	m.pf_gemm(soff(layer, dense_ple_value[engram_layer]), ple_q, ple_d, 1, d_model, d_model,
		sc.k_tmp)!
	m.rmsnorm_g(sc.q_gate, soff(layer, dense_ple_norm_key[engram_layer]), sc.q_gate, hc_streams,
		d_model)!
	m.rmsnorm_g(h_ptr, soff(layer, dense_ple_norm_query[engram_layer]), sc.hc_xn, hc_streams,
		d_model)!
	m.kt.qwen4_ple_gate(m.drv, u32(hc_streams), 1, 1, 256, 1, 1, 0, m.compute, sc.q_gate, sc.hc_xn,
		sc.k_tmp, sc.ple_gated, d_model)!
	m.rmsnorm_g(sc.ple_gated, soff(layer, dense_ple_norm_conv[engram_layer]), sc.ple_normed,
		hc_streams, d_model)!
	m.kt.qwen4_ple_conv(m.drv, u32(cdiv(hc_streams * d_model, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, sc.ple_normed, soff(layer, dense_ple_conv[engram_layer]), a.d_ple_conv,
		sc.ple_conv, hc_streams * d_model)!
	m.add_res(sc.ple_gated, sc.ple_conv, sc.ple_gated, hc_streams * d_model)!
	m.add_res(h_ptr, sc.ple_gated, h_ptr, hc_streams * d_model)!
}

// KV append for one QSA token: K is normed+roped FP32, V raw. The cache is
// quantised, so DtoH -> CPU quantise -> HtoD (same as decode append_kv).
fn (m &Model) pf_append_kv(kv_layer u64, k_dev u64, v_dev u64, pos int) ! {
	h := m.arena.h_kv_tmp
	m.drv.memcpy_dtoh_async(h, k_dev, 2048, m.compute)!
	m.drv.memcpy_dtoh_async(voidptr(u64(h) + 2048), v_dev, 2048, m.compute)!
	m.drv.stream_sync(m.compute)!
	if m.kv_q4 {
		quant_kv_q4(unsafe { &f32(h) }, qsa_hkv * qsa_head_dim, unsafe { &u8(h) })
		quant_kv_q4(unsafe { &f32(u64(h) + 2048) }, qsa_hkv * qsa_head_dim, unsafe {
			&u8(u64(h) + 1024)
		})
		blk := u64(qsa_hkv * qsa_head_dim / 32) * 18
		off := u64(pos) * blk
		m.drv.memcpy_htod_async(kv_layer + off, h, blk, m.compute)!
		m.drv.memcpy_htod_async(kv_layer + m.kv_half_bytes + off, voidptr(u64(h) + 1024), blk,
			m.compute)!
	} else {
		quant_kv_q8(unsafe { &f32(h) }, qsa_hkv * qsa_head_dim, unsafe { &u8(h) })
		quant_kv_q8(unsafe { &f32(u64(h) + 2048) }, qsa_hkv * qsa_head_dim, unsafe {
			&u8(u64(h) + 1024)
		})
		blk := u64(qsa_hkv * qsa_head_dim / 32) * 34
		off := u64(pos) * blk
		m.drv.memcpy_htod_async(kv_layer + off, h, blk, m.compute)!
		m.drv.memcpy_htod_async(kv_layer + m.kv_half_bytes + off, voidptr(u64(h) + 1024), blk,
			m.compute)!
	}
}

// GDN for a micro-chunk: batched in/z/a/b projections, per-token recurrent
// core, batched out projection. base = token index within the chunk.
fn (mut m Model) pf_gdn(l int, base int, bn int) ! {
	pv := m.arena.prefill
	a := m.arena
	layer := a.d_dense
	gdn_idx := l - (l >> 2)
	state := a.d_gdn_state + u64(gdn_idx) * (u64(gdn_state_bytes) / 30)
	conv_ring := a.d_gdn_conv + u64(gdn_idx) * (u64(conv_state_bytes) / 30)
	keydim := gdn_hk * gdn_head_dim
	valdim := gdn_hv * gdn_head_dim
	qkv_dim := 2 * keydim + valdim
	// x_in is already Q8_1 in pv.q8_a/d8_a (fused into hc_pre_core).
	m.pf_gemm(soff(layer, dense_gdn_qkv[l]), pv.q8_a, pv.d8_a, bn, d_model, qkv_dim, pv.qkv)!
	m.pf_gemm(soff(layer, dense_gdn_z[l]), pv.q8_a, pv.d8_a, bn, d_model, valdim, pv.z)!
	m.pf_gemm(soff(layer, dense_gdn_b[l]), pv.q8_a, pv.d8_a, bn, d_model, gdn_hv, pv.gdn_b)!
	m.pf_gemm(soff(layer, dense_gdn_a[l]), pv.q8_a, pv.d8_a, bn, d_model, gdn_hv, pv.gdn_a)!
	m.kt.qwen4_conv_step_batch(m.drv, u32(cdiv(qkv_dim, 256)), 1, 1, 256, 1, 1, 0,
		m.compute, conv_ring, soff(layer, dense_gdn_conv[l]), pv.qkv, pv.qkv, bn, qkv_dim,
		gdn_conv_k)!
	m.kt.qwen4_gdn_l2norm_batch(m.drv, u32(gdn_hk), u32(bn), 1, u32(gdn_head_dim), 1, 1,
		0, m.compute, pv.qkv, keydim, bn, qkv_dim, gdn_hk, gdn_head_dim, m.eps)!
	m.kt.qwen4_gdn_gates_batch(m.drv, u32(bn), 1, 1, 32, 1, 1, 0, m.compute, pv.gdn_a,
		pv.gdn_b, soff(layer, dense_gdn_alog[l]), soff(layer, dense_gdn_dt[l]), pv.gdn_decay,
		pv.gdn_beta, bn, gdn_hv)!
	m.kt.qwen4_gdn_step_batch_v2(m.drv, u32(gdn_hv), 4, 1, 256, 1, 1, 0, m.compute, state,
		pv.qkv, pv.qkv + u64(keydim) * 4, pv.qkv + u64(2 * keydim) * 4, qkv_dim, pv.gdn_decay,
		pv.gdn_beta, pv.o, bn)!
	m.kt.qwen4_gdn_norm_gate_batch(m.drv, u32(gdn_hv), u32(bn), 1, 256, 1, 1, 0,
		m.compute, pv.o, pv.z, soff(layer, dense_gdn_norm[l]), bn, m.eps)!
	m.pf_quant_b(pv.o, pv.q8_o, pv.d8_o, bn, valdim)!
	m.pf_gemm(soff(layer, dense_gdn_out[l]), pv.q8_o, pv.d8_o, bn, valdim, d_model,
		pv.x_out + u64(base) * pf_dbytes)!
}

// Per-token QSA prep: RoPE upload, q/k/indexer-q norm+RoPE, KV append, indexer
// append. Shared by the batched B6a path and the per-token fallback.
fn (mut m Model) pf_qsa_prep_tok(l int, t int, pos int, layer u64, kv_layer u64,
	idx_layer u64, roll_sum u64) ! {
	pv := m.arena.prefill
	qgate_t := pv.qkv + u64(t) * u64(qsa_hq * qsa_head_dim * 2) * 4
	k_t := pv.qsa_k + u64(t) * u64(qsa_hkv * qsa_head_dim) * 4
	v_t := pv.qsa_v + u64(t) * u64(qsa_hkv * qsa_head_dim) * 4
	idx_t := pv.idx_qk + u64(t) * u64((indexer_heads + 1) * indexer_head_dim) * 4
	cos_pos := pv.rope
	sin_pos := pv.rope + 32 * 4
	cos_grp := pv.rope + 64 * 4
	sin_grp := pv.rope + 96 * 4
	m.pf_upload_rope(pv.rope, pos)!
	m.kt.qwen4_head_norm_rope_f32(m.drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, m.compute, qgate_t,
		soff(layer, dense_qsa_q_norm[l]), cos_pos, sin_pos, qgate_t, qsa_hq, qsa_head_dim,
		qsa_rot, m.eps)!
	m.kt.qwen4_head_norm_rope_f32(m.drv, u32(qsa_hkv), 1, 1, 256, 1, 1, 0, m.compute, k_t,
		soff(layer, dense_qsa_k_norm[l]), cos_pos, sin_pos, k_t, qsa_hkv, qsa_head_dim, qsa_rot,
		m.eps)!
	m.kt.qwen4_head_norm_rope_f32(m.drv, u32(indexer_heads), 1, 1, 256, 1, 1, 0, m.compute,
		idx_t, soff(layer, dense_qsa_idx_qn[l]), cos_pos, sin_pos, idx_t, indexer_heads,
		indexer_head_dim, qsa_rot, m.eps)!
	m.pf_append_kv(kv_layer, k_t, v_t, pos)!
	idx_k_tok := idx_t + u64(indexer_heads * indexer_head_dim) * 4
	m.kt.qwen4_qsa_indexer_append(m.drv, 1, 1, 1, 128, 1, 1, 0, m.compute, idx_layer, roll_sum,
		idx_k_tok, soff(layer, dense_qsa_idx_kn[l]), cos_grp, sin_grp, m.eps, pos, qsa_rot)!
}

// QSA for a micro-chunk: batched dense projections, then the batched B6a
// indexer (score/selection/device-n_active) with per-token attention, or the
// per-token fallback when the MoE alias is too small, then batched out proj.
fn (mut m Model) pf_qsa(l int, base int, bn int, pos0 int) ! {
	pv := m.arena.prefill
	a := m.arena
	layer := a.d_dense
	qsa_idx := l >> 2
	kv_layer := a.d_qsa_kv + u64(qsa_idx) * m.kv_layer_stride
	idx_layer := a.d_qsa_idx_k + u64(qsa_idx) * m.idx_layer_stride
	roll_sum := a.scratch.idx_roll_sum + u64(qsa_idx) * u64(indexer_head_dim) * 4
	valdim := qsa_hq * qsa_head_dim
	// x_in is already Q8_1 in pv.q8_a/d8_a (fused into hc_pre_core).
	m.pf_gemm(soff(layer, dense_qsa_q[l]), pv.q8_a, pv.d8_a, bn, d_model, qsa_hq * qsa_head_dim * 2,
		pv.qkv)!
	m.pf_gemm(soff(layer, dense_qsa_k[l]), pv.q8_a, pv.d8_a, bn, d_model,
		qsa_hkv * qsa_head_dim, pv.qsa_k)!
	m.pf_gemm(soff(layer, dense_qsa_v[l]), pv.q8_a, pv.d8_a, bn, d_model,
		qsa_hkv * qsa_head_dim, pv.qsa_v)!
	m.pf_gemm(soff(layer, dense_qsa_idx_qk[l]), pv.q8_a, pv.d8_a, bn, d_model,
		(indexer_heads + 1) * indexer_head_dim, pv.idx_qk)!

	max_ngroups := (pos0 + bn) / indexer_ratio
	stride_g := if max_ngroups == 0 { 32 } else { ((max_ngroups + 31) / 32) * 32 }
	scores_bytes := u64(bn) * u64(stride_g) * 4
	active_off := align_u64(scores_bytes, 256)
	active_bytes := u64(bn) * u64(indexer_budget / indexer_ratio) * 2
	nact_off := align_u64(active_off + active_bytes, 256)
	b6_total := nact_off + u64(bn) * 4
	b6_ok := bn <= 64 && u64(m.pf_b_cur) * 2624 >= b6_total

	// B6b scratch aliases dead pv.ydelta_dev (not touched until pf_moe): partial
	// O [bn][8][HQ][HD] + m/l + a 32 KiB batched RoPE table. Zero extra VRAM,
	// pin == 1440 preserved. Eight splits keep the per-split partials bit-exact
	// with the per-token attend_body arithmetic.
	b6b_splits := 8
	b6b_po_bytes := u64(bn) * u64(b6b_splits) * u64(qsa_hq * qsa_head_dim) * 4
	b6b_ml_bytes := u64(bn) * u64(b6b_splits) * u64(qsa_hq) * 4
	b6b_pm_off := align_u64(b6b_po_bytes, 256)
	b6b_pl_off := align_u64(b6b_pm_off + b6b_ml_bytes, 256)
	b6b_rope_off := align_u64(b6b_pl_off + b6b_ml_bytes, 256)
	b6b_rope_bytes := u64(bn) * 128 * 4
	b6b_total := b6b_rope_off + b6b_rope_bytes
	b6b_ok := bn <= 64 && b6b_total <= u64(m.pf_b_cur) * u64(d_model) * 4

	if b6_ok {
		scores_p := pv.moe_pkt_dev
		active_p := pv.moe_pkt_dev + active_off
		nact_p := pv.moe_pkt_dev + nact_off
		if !m.kv_q4 && b6b_ok {
			qg_stride := qsa_hq * qsa_head_dim * 2
			kv_stride := qsa_hkv * qsa_head_dim
			idx_stride := (indexer_heads + 1) * indexer_head_dim
			b6b_base := pv.ydelta_dev
			rope_dev := b6b_base + b6b_rope_off
			slot := (base / pf_mc) & 31
			rope_host := unsafe {
				voidptr(u64(a.h_rope_batch) + u64(slot) * arena_rope_micro_bytes)
			}
			m.pf_upload_rope_batch(rope_dev, rope_host, pos0, bn)!
			m.kt.qwen4_head_norm_rope_batch(m.drv, u32(qsa_hq), u32(bn), 1, 256, 1, 1, 0,
				m.compute, pv.qkv, soff(layer, dense_qsa_q_norm[l]), rope_dev, pv.qkv,
				qsa_hq, qsa_head_dim, qsa_rot, m.eps, bn, qg_stride, qg_stride)!
			m.kt.qwen4_head_norm_rope_batch(m.drv, u32(qsa_hkv), u32(bn), 1, 256, 1, 1, 0,
				m.compute, pv.qsa_k, soff(layer, dense_qsa_k_norm[l]), rope_dev, pv.qsa_k,
				qsa_hkv, qsa_head_dim, qsa_rot, m.eps, bn, kv_stride, kv_stride)!
			m.kt.qwen4_head_norm_rope_batch(m.drv, u32(indexer_heads), u32(bn), 1, 256, 1,
				1, 0, m.compute, pv.idx_qk, soff(layer, dense_qsa_idx_qn[l]), rope_dev,
				pv.idx_qk, indexer_heads, indexer_head_dim, qsa_rot, m.eps, bn, idx_stride,
				idx_stride)!
			m.kt.qwen4_qsa_kv_append_q8_batch(m.drv, u32(bn), u32(qsa_hkv), 1, 256, 1, 1,
				0, m.compute, pv.qsa_k, pv.qsa_v, kv_layer, kv_layer + m.kv_half_bytes, pos0, bn)!
			for t in 0 .. bn {
				pos := pos0 + t
				idx_t := pv.idx_qk + u64(t * idx_stride) * 4
				idx_k_tok := idx_t + u64(indexer_heads * indexer_head_dim) * 4
				cos_grp := rope_dev + u64(t) * 512 + 64 * 4
				sin_grp := rope_dev + u64(t) * 512 + 96 * 4
				m.kt.qwen4_qsa_indexer_append(m.drv, 1, 1, 1, 128, 1, 1, 0, m.compute,
					idx_layer, roll_sum, idx_k_tok, soff(layer, dense_qsa_idx_kn[l]),
					cos_grp, sin_grp, m.eps, pos, qsa_rot)!
			}
			m.kt.qwen4_qsa_index_score_batch(m.drv, u32(stride_g / 32), u32(cdiv(bn, 8)), 1,
				256, 1, 1, 0, m.compute, pv.idx_qk, idx_layer, scores_p, bn, idx_stride, pos0,
				max_ngroups, stride_g)!
			m.kt.qwen4_qsa_topk512_batch(m.drv, u32(bn), 1, 1, 256, 1, 1, 0, m.compute,
				scores_p, active_p, nact_p, pos0, stride_g)!

			part_o_p := b6b_base
			part_m_p := b6b_base + b6b_pm_off
			part_l_p := b6b_base + b6b_pl_off
			m.kt.qwen4_qsa_attend_q8_batch(m.drv, u32(qsa_hkv), u32(b6b_splits), u32(bn),
				256, 1, 1, 0, m.compute, pv.qkv, qg_stride, kv_layer, kv_layer +
				m.kv_half_bytes, active_p, nact_p, pos0, bn, b6b_splits, part_o_p,
				part_m_p, part_l_p)!
			gate_p := pv.qkv + u64(qsa_hq * qsa_head_dim) * 4
			m.kt.qwen4_qsa_reduce_gate_batch(m.drv, u32(qsa_hq), u32(bn), 1, 256, 1, 1,
				0, m.compute, part_o_p, part_m_p, part_l_p, gate_p, pv.o, qg_stride,
				b6b_splits, bn)!
		} else {
			for t in 0 .. bn {
				m.pf_qsa_prep_tok(l, t, pos0 + t, layer, kv_layer, idx_layer, roll_sum)!
			}
			m.kt.qwen4_qsa_index_score_batch(m.drv, u32(stride_g / 32), u32(cdiv(bn, 8)), 1,
				256, 1, 1, 0, m.compute, pv.idx_qk, idx_layer, scores_p, bn,
				(indexer_heads + 1) * indexer_head_dim, pos0, max_ngroups, stride_g)!
			m.kt.qwen4_qsa_topk512_batch(m.drv, u32(bn), 1, 1, 256, 1, 1, 0, m.compute,
				scores_p, active_p, nact_p, pos0, stride_g)!
			for t in 0 .. bn {
				pos := pos0 + t
				n_valid := pos + 1
				ngroups := n_valid / indexer_ratio
				tail_from := ngroups * indexer_ratio
				n_tail := n_valid - tail_from
				qgate_t := pv.qkv + u64(t) * u64(qsa_hq * qsa_head_dim * 2) * 4
				p_out := pv.split_kv_out
				pm := pv.split_kv_out + u64(qsa_hq * 8 * qsa_head_dim) * 4
				pl := pm + u64(qsa_hq * 8) * 4
				act_t := active_p + u64(t) * u64(indexer_budget / indexer_ratio) * 2
				nact_t := nact_p + u64(t) * 4
				if m.kv_q4 {
					m.kt.qwen4_qsa_attend_q4_dev(m.drv, 2, 8, 1, 256, 1, 1, 0, m.compute, qgate_t,
						kv_layer, kv_layer + m.kv_half_bytes, act_t, nact_t, tail_from, n_tail,
						p_out, pm, pl)!
				} else {
					m.kt.qwen4_qsa_attend_q8_dev(m.drv, 2, 8, 1, 256, 1, 1, 0, m.compute, qgate_t,
						kv_layer, kv_layer + m.kv_half_bytes, act_t, nact_t, tail_from, n_tail,
						p_out, pm, pl)!
				}
				gate := qgate_t + u64(qsa_hq * qsa_head_dim) * 4
				m.kt.qwen4_qsa_reduce_gate(m.drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, m.compute, p_out,
					pm, pl, gate, pv.o + u64(t) * u64(valdim) * 4)!
			}
		}
	} else {
		for t in 0 .. bn {
			pos := pos0 + t
			m.pf_qsa_prep_tok(l, t, pos, layer, kv_layer, idx_layer, roll_sum)!
			idx_t := pv.idx_qk + u64(t) * u64((indexer_heads + 1) * indexer_head_dim) * 4
			n_valid := pos + 1
			ngroups := n_valid / indexer_ratio
			bypass := if ngroups <= indexer_budget / indexer_ratio { 1 } else { 0 }
			m.kt.qwen4_qsa_index(m.drv, 1, 1, 1, 256, 1, 1, 0, m.compute, idx_t, idx_layer,
				n_valid, bypass, pv.idx_scores, pv.active_groups, pv.idx_n_active)!
			mut n_active := ngroups
			if bypass == 0 {
				m.drv.memcpy_dtoh_async(a.h_argmax, pv.idx_n_active, 4, m.compute)!
				m.drv.stream_sync(m.compute)!
				n_active = unsafe { *&i32(a.h_argmax) }
			}
			tail_from := ngroups * indexer_ratio
			n_tail := n_valid - tail_from
			qgate_t := pv.qkv + u64(t) * u64(qsa_hq * qsa_head_dim * 2) * 4
			p_out := pv.split_kv_out
			pm := pv.split_kv_out + u64(qsa_hq * 8 * qsa_head_dim) * 4
			pl := pm + u64(qsa_hq * 8) * 4
			if m.kv_q4 {
				m.kt.qwen4_qsa_attend_q4(m.drv, 2, 8, 1, 256, 1, 1, 0, m.compute, qgate_t, kv_layer,
					kv_layer + m.kv_half_bytes, pv.active_groups, n_active, tail_from, n_tail, p_out,
					pm, pl)!
			} else {
				m.kt.qwen4_qsa_attend_q8(m.drv, 2, 8, 1, 256, 1, 1, 0, m.compute, qgate_t, kv_layer,
					kv_layer + m.kv_half_bytes, pv.active_groups, n_active, tail_from, n_tail, p_out,
					pm, pl)!
			}
			gate := qgate_t + u64(qsa_hq * qsa_head_dim) * 4
			m.kt.qwen4_qsa_reduce_gate(m.drv, u32(qsa_hq), 1, 1, 256, 1, 1, 0, m.compute, p_out, pm,
				pl, gate, pv.o + u64(t) * u64(valdim) * 4)!
		}
	}

	m.pf_quant_b(pv.o, pv.q8_o, pv.d8_o, bn, valdim)!
	m.pf_gemm(soff(layer, dense_qsa_o[l]), pv.q8_o, pv.d8_o, bn, valdim, d_model,
		pv.x_out + u64(base) * pf_dbytes)!
}

// MoE over the whole chunk: per-token router, batched shared expert, chunked
// CPU routed experts (CSR), residual add into x_out.
fn (mut m Model) pf_moe(l int, n int) ! {
	pv := m.arena.prefill
	a := m.arena
	layer := a.d_dense
	shared := a.d_shared + u64(l) * u64(shared_layer_bytes)
	// Router logits live in shared_gate so pv.moe_q8/moe_d8 can be written by
	// the fused hc_pre_core quantiser during the micro-chunk loop.
	router_logits := pv.shared_gate
	m.kt.qwen4_router_quant_pkt_batch(m.drv, u32(n), 1, 1, 256, 1, 1, 0, m.compute, pv.x_in,
		pv.moe_pkt_dev, n)!
	m.kt.qwen4_router_score_batch(m.drv, 8, u32(n), 1, 256, 1, 1, 0, m.compute, pv.moe_pkt_dev,
		soff(layer, dense_router[l]), router_logits, n)!
	m.kt.qwen4_router_top8_batch(m.drv, u32(n), 1, 1, 256, 1, 1, 0, m.compute, router_logits,
		pv.moe_pkt_dev, n)!
	// shared expert (batched); q8/d8 already published by hc_pre_core.
	m.pf_gemm(shared + u64(shared_gate_off), pv.moe_q8, pv.moe_d8, n, d_model, d_ff, pv.shared_gate)!
	m.pf_gemm(shared + u64(shared_up_off), pv.moe_q8, pv.moe_d8, n, d_model, d_ff, pv.shared_up)!
	m.kt.qwen4_swiglu_f32(m.drv, u32(cdiv(n * d_ff, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		pv.shared_gate, pv.shared_up, pv.shared_gate, n * d_ff)!
	m.pf_quant_b(pv.shared_gate, pv.shared_mid_q8, pv.shared_mid_d8, n, d_ff)!
	m.pf_gemm(shared + u64(shared_down_off), pv.shared_mid_q8, pv.shared_mid_d8, n, d_ff, d_model,
		pv.shared_out)!
	m.kt.qwen4_shared_expert_gate_batch(m.drv, u32(n), 1, 1, 256, 1, 1, 0, m.compute,
		shared + u64(shared_gate_scale_off), pv.moe_q8, pv.moe_d8, pv.shared_out, n, d_model)!

	// Routed experts
	layer_stride := i64(n_experts) * i64(a.expert_stride)
	layer_exp := u64(a.h_experts) + u64(i64(l) * layer_stride)
	packets_host := a.h_prefill_stg
	m.drv.memcpy_dtoh_async(packets_host, pv.moe_pkt_dev, u64(n) * 2624, m.compute)!
	m.drv.stream_sync(m.compute)!
	if m.dyn_on {
		// Warm-start counts (prompt routing), consumed once after the prefill.
		mut dids := [top_k]i32{}
		mut dws := [top_k]f32{}
		for t in 0 .. n {
			C.qw4_packet_experts(unsafe { voidptr(u64(packets_host) + u64(t) * 2624) },
				unsafe { &dids[0] }, unsafe { &dws[0] })
			for j in 0 .. top_k {
				m.dyn_warmc[l][int(dids[j])]++
			}
		}
		m.dyn_warm_tok += n
	}
	// Router telemetry is decode-only on purpose: `route_cal.json` calibrates the
	// pin set for generated tokens, so prompt tokens are deliberately excluded
	// here (they are recorded by `forward_token` when a caller decodes them
	// one by one). This also makes a `ROUTE_DUMP` taken after a batched prefill
	// impossible to mistake for a decode trace.
	exp_stride := u64(a.expert_stride)
	// GPU gemm_q3k streaming (Q3_K only); CPU chunk is the bit-exact fallback.
	// Small buckets (< 32 tokens) go through the CPU chunk: the per-expert PCIe
	// round-trip does not amortise, and the CPU chunk is bit-identical to decode.
	gpu_moe := a.expert_quant == 1 && n >= 32 && os.getenv('QWEN4_PREFILL_CPU_MOE') == ''
		&& 2 * exp_stride + u64(m.pf_b_cur) * 2624 <= u64(arena_pinned_prefill)
	if gpu_moe {
		m.pf_moe_gpu_fill(l, n, layer_exp, packets_host)!
	} else {
		ydelta_host := unsafe { voidptr(u64(a.h_prefill_stg) + u64(m.pf_b_cur) * 2624) }
		rc := C.avx2_moe_chunk(m.cpu_pool, a.expert_quant, unsafe { voidptr(layer_exp) }, packets_host,
			n, unsafe { &f32(ydelta_host) })
		if rc != 0 {
			return error('avx2_moe_chunk failed on layer ${l} (rc=${rc})')
		}
		m.drv.memcpy_htod_async(pv.ydelta_dev, ydelta_host, u64(n) * pf_dbytes, m.compute)!
	}
	m.kt.qwen4_add_residual(m.drv, u32(cdiv(n * d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		pv.shared_out, pv.ydelta_dev, pv.x_out, n * d_model)!
}

// GPU routed experts: build Q8_K activations from the dispatch packet, bucket the
// tokens per expert (CSR), then stream each active expert's Q3_K blob to VRAM
// through a pinned half (avx2_moe_copy, 4-slice NT) and a dma HtoD, double-buffered
// so staging overlaps the previous expert's gemm_q3k. gate/up -> swiglu ->
// down(scatter) fills ydelta_dev. Only used for chunks with >= 32 tokens.
fn (mut m Model) pf_moe_gpu_fill(l int, n int, layer_exp u64, packets_host voidptr) ! {
	a := m.arena
	pv := a.prefill
	// Q8_K from the packet's Q8_1 activation: identical quantisation to the
	// per-token decode path, so the routed-expert math differs only by
	// accumulation order. (`qwen4_quant_q8k_batch` on raw x_in would be more
	// precise, but would then differ from decode by the Q8_1 round-trip.)
	m.kt.qwen4_quant_q8k_from_pkt(m.drv, u32(d_model / 256), u32(n), 1, 256, 1, 1, 0, m.compute,
		pv.moe_pkt_dev, pv.x_q8k, n, d_model)!

	// CSR from packets (consumed before the staging loop reuses the buffer).
	// NOTE: `ids` must be i32 (C `int`), and `stok` must be i32 because it is
	// copied verbatim to the device as int32. V's `int` is 64-bit in 0.5.3, so a
	// `[N]int` here would both corrupt the C helper's writes and halve the copy.
	mut counts := [256]int{}
	mut ids := [8]i32{}
	mut ws := [8]f32{}
	for t in 0 .. n {
		C.qw4_packet_experts(unsafe { voidptr(u64(packets_host) + u64(t) * 2624) }, unsafe { &ids[0] },
			unsafe { &ws[0] })
		for e in 0 .. 8 {
			counts[int(ids[e])]++
		}
	}
	mut offsets := [257]int{}
	mut acc := 0
	for e in 0 .. 256 {
		offsets[e] = acc
		acc += counts[e]
	}
	offsets[256] = acc
	mut cur := [256]int{}
	for e in 0 .. 256 {
		cur[e] = offsets[e]
	}
	mut stok := [pf_b * 8]i32{}
	mut swt := [pf_b * 8]f32{}
	for t in 0 .. n {
		C.qw4_packet_experts(unsafe { voidptr(u64(packets_host) + u64(t) * 2624) }, unsafe { &ids[0] },
			unsafe { &ws[0] })
		for e in 0 .. 8 {
			id := int(ids[e])
			pos := cur[id]
			cur[id] = pos + 1
			stok[pos] = i32(t)
			swt[pos] = ws[e]
		}
	}
	m.drv.memcpy_htod_async(pv.sorted_tok, unsafe { voidptr(&stok[0]) }, u64(n * 8) * 4, m.compute)!
	m.drv.memcpy_htod_async(pv.sorted_w, unsafe { voidptr(&swt[0]) }, u64(n * 8) * 4, m.compute)!
	m.kt.qwen4_zero_f32(m.drv, u32(cdiv(n * d_model, 256)), 1, 1, 256, 1, 1, 0, m.compute,
		pv.ydelta_dev, n * d_model)!

	exp_stride := u64(a.expert_stride)
	gu := u64(d_ff) * u64(d_model / 256) * 110

	// Dynamic pinning rewrites the pin set between runs (warm bursts fire at chunk
	// boundaries), so the expert issue order must not depend on residency: issue
	// every active expert in ascending id order whether it is resident or streamed.
	// The gemm reads the same bytes either way, making prefill bit-identical across
	// pin layouts (required by the prefix-cache selftest with QWEN4_PIN_DYNAMIC=1).
	if m.dyn_on {
		mut j := 0
		for e in 0 .. 256 {
			cnt := counts[e]
			if cnt == 0 {
				continue
			}
			off := offsets[e]
			tokp := pv.sorted_tok + u64(off) * 4
			wp := pv.sorted_w + u64(off) * 4
			mut slot := if m.n_pinned > 0 { m.pin_slot[l][e] } else { i32(-1) }
			if int(slot) >= m.pf_clamp {
				slot = -1
			}
			if slot >= 0 {
				wb := m.d_pin_pool + u64(int(slot)) * exp_stride
				m.pf_expert_gemms(wb, gu, cnt, tokp, wp)!
				continue
			}
			s := j & 1
			hstg := if s == 0 { a.h_prefill_stg } else { unsafe { voidptr(u64(a.h_prefill_stg) + exp_stride) } }
			dstg := if s == 0 { a.scratch.prefill_exp0 } else { a.scratch.prefill_exp1 }
			if j >= 2 {
				m.drv.event_sync(m.pf_ev_h2d[s])! // dma finished reading h_stg[s] (j-2)
			}
			blob := unsafe { voidptr(layer_exp + u64(e) * exp_stride) }
			rcc := C.avx2_moe_copy(m.cpu_pool, hstg, blob, exp_stride, 1, 4)
			if rcc != 0 {
				return error('avx2_moe_copy failed on pf_moe (rc=${rcc})')
			}
			if j >= 2 {
				m.drv.stream_wait_event(m.dma, m.pf_ev_comp[s])! // slot free once compute(j-2) done
			}
			m.drv.memcpy_htod_async(dstg, hstg, exp_stride, m.dma)!
			m.drv.event_record(m.pf_ev_h2d[s], m.dma)!
			m.drv.stream_wait_event(m.compute, m.pf_ev_h2d[s])!
			m.pf_expert_gemms(dstg, gu, cnt, tokp, wp)!
			m.drv.event_record(m.pf_ev_comp[s], m.compute)!
			j++
		}
		m.drv.stream_sync(m.compute)!
		return
	}

	// Pass 1: pinned experts run straight from d_pin_pool on compute_stream, with
	// zero PCIe traffic and zero staging. The CPU then stages the first unpinned
	// expert while these kernels execute.
	if m.n_pinned > 0 {
		for e in 0 .. 256 {
			cnt := counts[e]
			if cnt == 0 {
				continue
			}
			slot := m.pin_slot[l][e]
			if slot < 0 || int(slot) >= m.pf_clamp {
				continue
			}
			off := offsets[e]
			wb := m.d_pin_pool + u64(int(slot)) * exp_stride
			tokp := pv.sorted_tok + u64(off) * 4
			wp := pv.sorted_w + u64(off) * 4
			m.pf_expert_gemms(wb, gu, cnt, tokp, wp)!
		}
	}

	// Pass 2: the 2-slot PCIe ping-pong, now only over unpinned active experts.
	mut j := 0
	for e in 0 .. 256 {
		cnt := counts[e]
		if cnt == 0 {
			continue
		}
		if m.n_pinned > 0 && m.pin_slot[l][e] >= 0 && int(m.pin_slot[l][e]) < m.pf_clamp {
			continue
		}
		off := offsets[e]
		s := j & 1
		hstg := if s == 0 { a.h_prefill_stg } else { unsafe { voidptr(u64(a.h_prefill_stg) + exp_stride) } }
		dstg := if s == 0 { a.scratch.prefill_exp0 } else { a.scratch.prefill_exp1 }
		if j >= 2 {
			m.drv.event_sync(m.pf_ev_h2d[s])! // dma finished reading h_stg[s] (j-2)
		}
		blob := unsafe { voidptr(layer_exp + u64(e) * exp_stride) }
		rcc := C.avx2_moe_copy(m.cpu_pool, hstg, blob, exp_stride, 1, 4)
		if rcc != 0 {
			return error('avx2_moe_copy failed on pf_moe (rc=${rcc})')
		}
		if j >= 2 {
			m.drv.stream_wait_event(m.dma, m.pf_ev_comp[s])! // slot free once compute(j-2) done
		}
		m.drv.memcpy_htod_async(dstg, hstg, exp_stride, m.dma)!
		m.drv.event_record(m.pf_ev_h2d[s], m.dma)!
		m.drv.stream_wait_event(m.compute, m.pf_ev_h2d[s])!
		tokp := pv.sorted_tok + u64(off) * 4
		wp := pv.sorted_w + u64(off) * 4
		m.pf_expert_gemms(dstg, gu, cnt, tokp, wp)!
		m.drv.event_record(m.pf_ev_comp[s], m.compute)!
		j++
	}
	m.drv.stream_sync(m.compute)!
}

// One active expert's gate/up/SiLU/down gemms on compute_stream. Ordering and
// launch shape must match the decode path so prefill stays bit-comparable.
fn (mut m Model) pf_expert_gemms(wb u64, gu u64, cnt int, tokp u64, wp u64) ! {
	pv := m.arena.prefill
	if cnt > 8 {
		gy := u32(cdiv(cnt, 32))
		m.kt.qwen4_gemm_q3k_2d(m.drv, u32(cdiv(d_ff, 64)), gy, 1, 128, 1, 1, 0, m.compute, wb,
			pv.x_q8k, tokp, u64(0), u64(0), cnt, d_model, d_ff, pv.gate_out, 0)!
		m.kt.qwen4_gemm_q3k_2d(m.drv, u32(cdiv(d_ff, 64)), gy, 1, 128, 1, 1, 0, m.compute,
			wb + gu, pv.x_q8k, tokp, u64(0), u64(0), cnt, d_model, d_ff, pv.up_out, 0)!
		m.kt.qwen4_swiglu_quant_q8k(m.drv, u32(cdiv(d_ff, 256)), u32(cnt), 1, 256, 1, 1,
			0, m.compute, pv.gate_out, pv.up_out, pv.mid_q8k, cnt, d_ff)!
		m.kt.qwen4_gemm_q3k_2d(m.drv, u32(cdiv(d_model, 64)), gy, 1, 128, 1, 1, 0, m.compute,
			wb + 2 * gu, pv.mid_q8k, u64(0), tokp, wp, cnt, d_ff, d_model, pv.ydelta_dev, 1)!
	} else {
		gy := u32(cdiv(cnt, 16))
		m.kt.qwen4_gemm_q3k(m.drv, u32(cdiv(d_ff, 8)), gy, 1, 256, 1, 1, 0, m.compute, wb,
			pv.x_q8k, tokp, u64(0), u64(0), cnt, d_model, d_ff, pv.gate_out, 0)!
		m.kt.qwen4_gemm_q3k(m.drv, u32(cdiv(d_ff, 8)), gy, 1, 256, 1, 1, 0, m.compute, wb + gu,
			pv.x_q8k, tokp, u64(0), u64(0), cnt, d_model, d_ff, pv.up_out, 0)!
		m.kt.qwen4_swiglu_quant_q8k(m.drv, u32(cdiv(d_ff, 256)), u32(cnt), 1, 256, 1, 1,
			0, m.compute, pv.gate_out, pv.up_out, pv.mid_q8k, cnt, d_ff)!
		m.kt.qwen4_gemm_q3k(m.drv, u32(cdiv(d_model, 8)), gy, 1, 256, 1, 1, 0, m.compute, wb +
			2 * gu, pv.mid_q8k, u64(0), tokp, wp, cnt, d_ff, d_model, pv.ydelta_dev, 1)!
	}
}

// One chunk of <= pf_b tokens, laid out layer-major.
fn (mut m Model) prefill_sub(ids []u32, off int, n int, pos0 int, is_final bool, temp f32) !u32 {
	pv := m.arena.prefill
	a := m.arena
	layer := a.d_dense
	hcsz := pf_hcsz
	db := pf_dbytes
	inj_step := u64(hc_streams * 4)
	l0_rows := m.has_engram

	// B8a: reuse the previous chunk's prefetched buffer if it matches, otherwise
	// start gathering this chunk's PLE rows on a worker before embedding/layer 0.
	m.ple_prefetch_drain()!
	if l0_rows {
		cur_tag := prefill_chunk_tag(ids, off, n, pos0, &m.tok_hist[0])
		if !(m.ple_pf_ready && m.ple_pf_pos == pos0 && m.ple_pf_n == n
			&& m.ple_pf_tag == cur_tag) {
			m.ple_pf_ready = false
			fill_prefill_ple_rows(a.h_ple_rows, &m.tok_hist[0], ids, off, n, pos0)
			m.ple_pf_th = spawn ple_prefetch_worker(voidptr(m.engram), a.h_ple_rows, n,
				a.h_ple_batch)
			m.ple_pf_running = true
			m.ple_pf_ready = false
			m.ple_pf_pos = pos0
			m.ple_pf_n = n
			m.ple_pf_slot = 0
			m.ple_pf_tag = cur_tag
		}
	} else {
		m.ple_pf_ready = false
	}

	for t in 0 .. n {
		id := ids[off + t]
		m.tok_hist[(pos0 + t) & 7] = id
		m.last_tok = id
		m.load_token_embedding(id)
		m.drv.memcpy_htod_async(pv.h_streams + u64(t) * hcsz, a.h_emb_row, u64(hc_streams * d_model) * 4,
			m.compute)!
		m.drv.stream_sync(m.compute)! // a.h_emb_row is reused next iteration
	}

	for l in 0 .. n_layers {
		is_qsa := (l & 3) == 3
		if l == engram_layer && m.has_engram {
			t_ple := C.qw4_now_us()
			m.ple_prefetch_drain()!
			if !m.ple_pf_ready {
				return error('prefill PLE prefetch missing')
			}
			slot := m.ple_pf_slot
			m.ple_pf_ready = false
			chunk_stride := u64(pf_b) * u64(engram_q8_1_bytes)
			hbuf := unsafe { voidptr(u64(a.h_ple_batch) + u64(slot) * chunk_stride) }
			m.drv.memcpy_htod_async(pv.ple_gather, hbuf, u64(n) * u64(engram_q8_1_bytes),
				m.compute)!
			// Start the next chunk's gather now so it overlaps the remaining layers
			// of this chunk (and the next chunk's embedding/layer 0).
			next_off := off + n
			if next_off < ids.len {
				cap := if m.pf_b_cur > 0 { m.pf_b_cur } else { pf_b }
				next_n := if ids.len - next_off < cap { ids.len - next_off } else { cap }
				next_pos := pos0 + n
				fill_prefill_ple_rows(a.h_ple_rows, &m.tok_hist[0], ids, next_off, next_n,
					next_pos)
				next_slot := if slot == 0 { 1 } else { 0 }
				ndst := unsafe { voidptr(u64(a.h_ple_batch) + u64(next_slot) * chunk_stride) }
				m.ple_pf_th = spawn ple_prefetch_worker(voidptr(m.engram), a.h_ple_rows,
					next_n, ndst)
				m.ple_pf_running = true
				m.ple_pf_ready = false
				m.ple_pf_pos = next_pos
				m.ple_pf_n = next_n
				m.ple_pf_slot = next_slot
				m.ple_pf_tag = prefill_chunk_tag(ids, next_off, next_n, next_pos,
					&m.tok_hist[0])
			}
			mut pmc := 0
			for pmc < n {
				pbn := if n - pmc < pf_mc { n - pmc } else { pf_mc }
				m.pf_ple_inject_batch(pmc, pbn)!
				pmc += pbn
			}
			m.pf_stat_ple_us += C.qw4_now_us() - t_ple
		}

		mut mc := 0
		for mc < n {
			bn := if n - mc < pf_mc { n - mc } else { pf_mc }
			hb := pf_hc_bufs(pv.ydelta_dev, bn)
			h_mc := pv.h_streams + u64(mc) * hcsz
			inj_mc := pv.inj + u64(mc) * inj_step
			inj2_mc := pv.inj2 + u64(mc) * inj_step
			xin_mc := pv.x_in + u64(mc) * db
			xout_mc := pv.x_out + u64(mc) * db
			t_hc := C.qw4_now_us()
			if l == 0 || (l == engram_layer && m.has_engram) {
				m.pf_hc_norm_quant(soff(layer, dense_hc_attn_norm[l]), h_mc, hb, bn)!
			} else {
				// Fused previous-layer MoE post + this layer's attn norm/quant.
				m.pf_hc_post_norm_quant(inj2_mc, xout_mc,
					soff(layer, dense_hc_attn_norm[l]), h_mc, hb, bn)!
			}
			m.pf_hc_pre_core(soff(layer, dense_hc_attn_down[l]),
				soff(layer, dense_hc_attn_up[l]), soff(layer, dense_hc_attn_inject[l]),
				inj_mc, xin_mc, pv.q8_a, pv.d8_a, hb, bn)!
			m.pf_stat_hc_us += C.qw4_now_us() - t_hc
			t_attn := C.qw4_now_us()
			if is_qsa {
				m.pf_qsa(l, mc, bn, pos0 + mc)!
			} else {
				m.pf_gdn(l, mc, bn)!
			}
			m.pf_stat_attn_us += C.qw4_now_us() - t_attn
			t_hc2 := C.qw4_now_us()
			// Fused attention post + MLP 4-stream norm/quant; MLP x_in Q8_1
			// lands directly in pv.moe_q8/pv.moe_d8 for pf_moe.
			m.pf_hc_post_norm_quant(inj_mc, xout_mc,
				soff(layer, dense_hc_mlp_norm[l]), h_mc, hb, bn)!
			m.pf_hc_pre_core(soff(layer, dense_hc_mlp_down[l]),
				soff(layer, dense_hc_mlp_up[l]), soff(layer, dense_hc_mlp_inject[l]),
				inj2_mc, xin_mc, pv.moe_q8 + u64(mc) * u64(d_model),
				pv.moe_d8 + u64(mc) * u64(d_model / 32) * 4, hb, bn)!
			m.pf_stat_hc_us += C.qw4_now_us() - t_hc2
			mc += bn
		}

		t_moe := C.qw4_now_us()
		m.pf_moe(l, n)!
		m.pf_stat_moe_us += C.qw4_now_us() - t_moe

		// MoE post is deferred into the next layer's fused post+norm pass. Apply
		// it here only when PLE (which touches H) or the final collapse needs H.
		if l + 1 < n_layers {
			if l + 1 == engram_layer && m.has_engram {
				t_hc3 := C.qw4_now_us()
				m.pf_hc_post_batch(pv.h_streams, pv.inj2, pv.x_out, n)!
				m.pf_stat_hc_us += C.qw4_now_us() - t_hc3
			}
		} else if is_final {
			t_hc3 := C.qw4_now_us()
			m.pf_hc_post_batch(pv.h_streams + u64(n - 1) * hcsz,
				pv.inj2 + u64(n - 1) * inj_step, pv.x_out + u64(n - 1) * db, 1)!
			m.pf_stat_hc_us += C.qw4_now_us() - t_hc3
		}
		if m.pf_prog_active && m.pf_prog_total > 0 {
			done := pos0 + (n * (l + 1)) / n_layers - m.pf_prog_base
			m.pf_prog_cb(m.pf_prog_ctx, done, m.pf_prog_total)
		}
	}

	// Join any next-chunk prefetch so no worker outlives this call's buffers.
	m.ple_prefetch_drain()!

	if !is_final {
		return u32(0)
	}
	// final HC collapse + LM head on the last prompt token
	t_head := C.qw4_now_us()
	m.pf_hc_final(pv.h_streams + u64(n - 1) * hcsz)!
	m.pf_quant_b(pv.x_out, pv.moe_q8, pv.moe_d8, 1, d_model)!
	m.kt.qwen4_gemv_q4_0(m.drv, u32(cdiv(vocab, 32)), 1, 1, 256, 1, 1, 0, m.compute, a.d_lm_head,
		pv.moe_q8, pv.moe_d8, d_model, vocab, a.scratch.logits)!
	m.pf_stat_head_us += C.qw4_now_us() - t_head
	m.maybe_dump_logits()!
	return m.pf_sample(temp)
}

fn (mut m Model) pf_sample(temp f32) !u32 {
	sc := m.arena.scratch
	a := m.arena
	if temp <= 0.0 {
		m.kt.qwen4_argmax_f32(m.drv, 1, 1, 1, 256, 1, 1, 0, m.compute, sc.logits, sc.argmax, vocab)!
		m.drv.memcpy_dtoh_async(a.h_argmax, sc.argmax, 4, m.compute)!
		m.drv.stream_sync(m.compute)!
		return u32(unsafe { *&i32(a.h_argmax) })
	}
	m.drv.memcpy_dtoh_async(a.h_logits, sc.logits, u64(vocab) * 4, m.compute)!
	m.drv.stream_sync(m.compute)!
	return m.sample(temp)
}

// Carve the prefill overlay lazily: alias it into the tail of the C2 pin pool
// (slots >= pf_clamp) so pf_b=2048 needs no extra VRAM; clamp those slots out
// of Pass-1 and invalidate them on prefill exit. Fallback fits the largest
// chunk in the 32 MiB scratch slab when pinning is off.
fn (mut m Model) prefill_prepare() ! {
	if m.pf_ready {
		return
	}
	m.pf_ready = true
	m.pf_clamp = m.n_pinned
	stride := u64(m.arena.expert_stride)
	if m.n_pinned > 0 && stride > 0 {
		_, need := carve_prefill_scratch(0, u64(pf_b), m.arena.plan.ctx)!
		tail_slots := int((need + stride - 1) / stride)
		clamp := m.n_pinned - tail_slots
		if clamp > 0 {
			pv, used := carve_prefill_scratch(m.d_pin_pool + u64(clamp) * stride, u64(pf_b), m.arena.plan.ctx)!
			if used <= u64(tail_slots) * stride {
				m.arena.prefill = pv
				m.pf_b_cur = int(pf_b)
				m.pf_clamp = clamp
				m.pf_alias = true
				return
			}
		}
	}
	pf_base := m.arena.d_scratch + align_u64(m.arena.scratch_used, arena_scratch_align)
	rem := u64(scratch_bytes) - (pf_base - m.arena.d_scratch)
	mut b := 256
	for cand in [int(pf_b), 1024, 512, 256] {
		_, need := carve_prefill_scratch(0, u64(cand), m.arena.plan.ctx)!
		if need <= rem {
			b = cand
			break
		}
	}
	pv, _ := carve_prefill_scratch(pf_base, u64(b), m.arena.plan.ctx)!
	m.arena.prefill = pv
	m.pf_b_cur = b
	m.pf_clamp = m.n_pinned
	m.pf_alias = false
}

// On prefill exit, drop the aliased tail slots from the pin maps so decode
// never reads scratch as an expert; 1307/1440 (90.8%) of C2 stays pinned.
fn (mut m Model) prefill_release() {
	if !m.pf_alias {
		return
	}
	lo := m.pf_clamp
	hi := m.n_pinned
	for l in 0 .. n_layers {
		for e in 0 .. n_experts {
			s := int(m.pin_slot[l][e])
			if s >= lo && s < hi {
				m.pin_slot[l][e] = -1
			}
		}
	}
	if m.dyn_on {
		for s in lo .. hi {
			m.dyn_slot_exp[s] = -1
		}
	}
}

// Public entry: prefills `ids` (>= 1 token) and returns the next token.
pub fn (mut m Model) prefill_chunk(ids []u32, temp f32) !u32 {
	if ids.len == 0 {
		return error('prefill_chunk: empty prompt')
	}
	m.prefill_prepare()!
	start := m.pos
	m.pf_stat_hc_us = 0
	m.pf_stat_attn_us = 0
	m.pf_stat_moe_us = 0
	m.pf_stat_ple_us = 0
	m.pf_stat_head_us = 0
	mut i := 0
	mut last := u32(0)
	for i < ids.len {
		n := if ids.len - i < m.pf_b_cur { ids.len - i } else { m.pf_b_cur }
		last = m.prefill_sub(ids, i, n, start + i, i + n >= ids.len, temp)!
		i += n
	}
	m.pos = start + ids.len
	m.prefill_release()
	if m.dyn_on && ids.len >= 32 {
		m.dyn_apply_warm()!
	}
	return last
}

fn (mut m Model) next_u64() u64 {
	return C.qw4_xoshiro_next(&m.rng[0])
}

fn (mut m Model) sample(temperature f32) u32 {
	logits := unsafe { &f32(m.arena.h_logits) }
	mut mx := f32(-3.4e38)
	for i in 0 .. vocab {
		v := unsafe { logits[i] }
		if v > mx {
			mx = v
		}
	}
	mut sum := f64(0)
	for i in 0 .. vocab {
		sum += math.exp(f64((unsafe { logits[i] } - mx) / temperature))
	}
	r := f64(m.next_u64() >> 11) * (1.0 / 9007199254740992.0) * sum
	mut acc := f64(0)
	for i in 0 .. vocab {
		acc += math.exp(f64((unsafe { logits[i] } - mx) / temperature))
		if acc >= r {
			return u32(i)
		}
	}
	return u32(vocab - 1)
}

fn (mut m Model) maybe_dump_logits() ! {
	path := os.getenv('QWEN4_DUMP_LOGITS')
	if path == '' {
		return
	}
	n := vocab * 4
	mut buf := []u8{len: n}
	m.drv.stream_sync(m.compute)!
	m.drv.memcpy_dtoh(unsafe { voidptr(&buf[0]) }, m.arena.scratch.logits, u64(n))!
	C.qw4_write_file(path.str, unsafe { voidptr(&buf[0]) }, u64(n))
}

// --------------------------------------------------------------- loader

fn zero_device(drv &CudaDriver, dst u64, n u64, stg voidptr) ! {
	C.qw4_memset0(stg, 4194304)
	chunk := u64(4194304)
	mut off := u64(0)
	for off < n {
		c := if n - off < chunk { n - off } else { chunk }
		drv.memcpy_htod(dst + off, stg, c)!
		off += c
	}
}

fn stream_to_vram(drv &CudaDriver, fd int, file_off u64, dst u64, n u64, stg voidptr) ! {
	chunk := u64(4194304)
	mut off := u64(0)
	for off < n {
		c := if n - off < chunk { n - off } else { chunk }
		r := C.qw4_pread(fd, stg, c, i64(file_off + off))
		if u64(r) != c {
			return error('pread VRAM section at ${file_off + off}: got ${r}/${c}')
		}
		drv.memcpy_htod(dst + off, stg, c)!
		off += c
	}
}

fn stream_to_host(fd int, file_off u64, dst voidptr, n u64) ! {
	chunk := u64(67108864)
	mut off := u64(0)
	for off < n {
		c := if n - off < chunk { n - off } else { chunk }
		r := C.qw4_pread(fd, voidptr(u64(dst) + off), c, i64(file_off + off))
		if u64(r) != c {
			return error('pread host pool at ${file_off + off}: got ${r}/${c}')
		}
		C.qw4_fadvise_dontneed(fd, file_off + off, c)
		off += c
	}
}

// Router weights are AoS Q8_0 blocks ([256][64][34] = 557,056 B per layer) in
// the artifact. Permute each layer to the scorer's SoA layout in memory right
// after the dense section lands in VRAM, so the artifact on disk is untouched
// and no repack is needed. ~22 MB of PCIe + ~22 MB of CPU copies, once.
const router_soa_rows = 256
const router_soa_nb = 64 // d_model / 32
const router_soa_bytes = 256 * 64 * 34

fn router_soa_in_place(drv &CudaDriver, arena &Arena) ! {
	src := arena.h_prefill_stg
	dst := unsafe { voidptr(u64(arena.h_prefill_stg) + u64(router_soa_bytes)) }
	for l in 0 .. n_layers {
		off := arena.d_dense + u64(dense_router[l])
		if off % 16 != 0 {
			return error('router layer ${l} at ${off} is not 16-byte aligned')
		}
		drv.memcpy_dtoh(src, off, u64(router_soa_bytes))!
		C.qw4_q8_soa_permute(src, dst, router_soa_rows, router_soa_nb)
		drv.memcpy_htod(off, dst, u64(router_soa_bytes))!
	}
}

// Open the artifact and place every section. The dense/shared/LM-head sections
// stream to VRAM in 4 MiB chunks through the pinned prefill staging; the
// pageable experts and embedding table stream into their host mmaps in 64 MiB
// chunks and are evicted from the page cache after each chunk.
pub fn load_artifact(mut drv CudaDriver, arena &Arena, path string) ! {
	h := read_core_header(path)!
	if h.n_layers != u32(n_layers) || h.d_model != u32(d_model) || h.vocab != u32(vocab) {
		return error('artifact dims do not match generated consts')
	}
	if h.sec_dense_len != u64(dense_bytes) || h.sec_shared_len != u64(shared_bytes)
		|| h.sec_lmhead_len != u64(lmhead_bytes) || h.sec_embed_len != u64(embed_bytes) {
		return error('artifact section lengths do not match generated consts')
	}
	if h.sec_experts_len != u64(arena.h_experts_len) {
		return error('experts section ${h.sec_experts_len} != host pool ${arena.h_experts_len}')
	}
	if h.expert_stride != u32(arena.expert_stride) {
		return error('artifact expert stride ${h.expert_stride} != arena ${arena.expert_stride}')
	}
	fd := C.qw4_open_rdonly(path.str)
	if fd < 0 {
		return error('open(${path}) failed for loading')
	}
	stg := arena.h_prefill_stg
	stream_to_vram(drv, fd, h.sec_dense_off, arena.d_dense, u64(dense_bytes), stg)!
	router_soa_in_place(drv, arena)!
	stream_to_vram(drv, fd, h.sec_shared_off, arena.d_shared, u64(shared_bytes), stg)!
	stream_to_vram(drv, fd, h.sec_lmhead_off, arena.d_lm_head, u64(lmhead_bytes), stg)!
	stream_to_host(fd, h.sec_embed_off, arena.h_embed, u64(embed_bytes))!
	stream_to_host(fd, h.sec_experts_off, arena.h_experts, u64(arena.h_experts_len))!
	C.close(fd)
}

// Reset recurrent / conv / rolling state and scratch to zero before decoding.
pub fn reset_state(drv &CudaDriver, arena &Arena) ! {
	zero_device(drv, arena.d_gdn_state, u64(gdn_state_bytes), arena.h_prefill_stg)!
	zero_device(drv, arena.d_gdn_conv, u64(conv_state_bytes), arena.h_prefill_stg)!
	zero_device(drv, arena.d_ple_conv, u64(ple_conv_bytes), arena.h_prefill_stg)!
	zero_device(drv, arena.d_scratch, u64(scratch_bytes), arena.h_prefill_stg)!
}

// --------------------------------------------------------------- checks

fn check_layout() ! {
	if dense_plan_bytes != dense_bytes {
		return error('dense_plan_bytes ${dense_plan_bytes} != dense_bytes ${dense_bytes}')
	}
	for l in 0 .. n_layers {
		vals := [
			dense_hc_attn_norm[l], dense_hc_attn_down[l], dense_hc_attn_up[l],
			dense_hc_attn_inject[l], dense_gdn_qkv[l], dense_gdn_z[l], dense_gdn_b[l],
			dense_gdn_a[l], dense_gdn_conv[l], dense_gdn_out[l], dense_gdn_norm[l],
			dense_gdn_dt[l], dense_gdn_alog[l], dense_qsa_q[l], dense_qsa_k[l], dense_qsa_v[l],
			dense_qsa_q_norm[l], dense_qsa_k_norm[l], dense_qsa_o[l], dense_qsa_idx_qk[l],
			dense_qsa_idx_qn[l], dense_qsa_idx_kn[l], dense_hc_mlp_norm[l], dense_hc_mlp_down[l],
			dense_hc_mlp_up[l], dense_hc_mlp_inject[l], dense_ple_key[l], dense_ple_value[l],
			dense_ple_conv[l], dense_ple_norm_key[l], dense_ple_norm_query[l],
			dense_ple_norm_conv[l], dense_router[l],
		]
		for off in vals {
			if off < 0 || off >= dense_bytes {
				return error('layer ${l} dense offset ${off} out of [0, ${dense_bytes})')
			}
		}
	}
	for f in [final_hc_norm, final_hc_down, final_hc_up] {
		if f < 0 || f >= dense_bytes {
			return error('final HC offset ${f} out of range')
		}
	}
	// The router scorer reads its SoA qs/d streams with int4/int loads.
	for l in 0 .. n_layers {
		if dense_router[l] % 16 != 0 {
			return error('router layer ${l} offset ${dense_router[l]} is not 16-byte aligned')
		}
	}
	if shared_layer_bytes * n_layers > shared_bytes {
		return error('shared layers ${shared_layer_bytes * n_layers} exceed ${shared_bytes}')
	}
	for off in [shared_gate_off, shared_up_off, shared_down_off, shared_gate_scale_off] {
		if off < 0 || off >= shared_layer_bytes {
			return error('shared offset ${off} out of a ${shared_layer_bytes}-byte layer')
		}
	}
}

pub fn cmd_load_check(rest []string) {
	path := if rest.len > 0 && rest[0] != '' { rest[0] } else { 'build/full/qwen4_core.q4e' }
	check_layout() or {
		println('layout FAIL: ${err}')
		exit(1)
	}
	h := read_core_header(path) or {
		println('header FAIL: ${err}')
		exit(1)
	}
	if h.n_layers != u32(n_layers) || h.d_model != u32(d_model) || h.vocab != u32(vocab) {
		println('header FAIL: dims do not match generated consts')
		exit(1)
	}
	quant := if h.expert_stride == u32(expert_bytes) {
		'Q4_0'
	} else if h.expert_stride == u32(expert_q3k_bytes) {
		'Q3_K'
	} else {
		'UNKNOWN'
	}
	if quant == 'UNKNOWN' {
		println('header FAIL: expert stride ${h.expert_stride} is neither Q4_0 nor Q3_K')
		exit(1)
	}
	if h.sec_experts_len != u64(n_layers) * u64(n_experts) * u64(h.expert_stride) {
		println('header FAIL: experts section ${h.sec_experts_len} != layers*experts*stride')
		exit(1)
	}
	theta := if h.rope_theta_bits != 0 { f64(C.qw4_bits_to_f32(h.rope_theta_bits)) } else { 0.0 }
	println('header ok: ${path}')
	println('  layers=${h.n_layers} d_model=${h.d_model} vocab=${h.vocab} experts=${h.n_experts} quant=${quant}')
	println('  dense ${h.sec_dense_len} B @ ${h.sec_dense_off}')
	println('  shared ${h.sec_shared_len} B @ ${h.sec_shared_off}')
	println('  lm_head ${h.sec_lmhead_len} B @ ${h.sec_lmhead_off}')
	println('  embed ${h.sec_embed_len} B @ ${h.sec_embed_off}')
	println('  experts ${h.sec_experts_len} B @ ${h.sec_experts_off} (stride ${h.expert_stride})')
	println('  total ${h.total_bytes} B  rope_theta=${theta}')
	println('layout ok: every dense/shared offset is in range')
}

// --------------------------------------------------------------- G1.2 bench

fn bench_stream(drv &CudaDriver, kt &KernelTable, stream voidptr, w u64, wb u64, sink u64, iters int) !f64 {
	n4 := i32(wb / 16)
	grid := u32(4096)
	for _ in 0 .. 3 {
		kt.qwen4_stream_bw(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, n4, sink)!
	}
	drv.stream_sync(stream)!
	t0 := C.qw4_now_us()
	for _ in 0 .. iters {
		kt.qwen4_stream_bw(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, n4, sink)!
	}
	drv.stream_sync(stream)!
	t1 := C.qw4_now_us()
	return f64(wb) * f64(iters) / (f64(t1 - t0) / 1e6) / 1e9
}

// Q3_K decode GEMV (the routed-expert kernel) at one production shape.
fn bench_q3k_shape(drv &CudaDriver, kt &KernelTable, stream voidptr, w u64, q8k u64, y u64, n_in int, n_out int, iters int) !f64 {
	grid := u32(cdiv(n_out, 8))
	for _ in 0 .. 3 {
		kt.qwen4_gemm_q3k(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8k, u64(0), u64(0), u64(0),
			1, n_in, n_out, y, 0)!
	}
	drv.stream_sync(stream)!
	t0 := C.qw4_now_us()
	for _ in 0 .. iters {
		kt.qwen4_gemm_q3k(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8k, u64(0), u64(0), u64(0),
			1, n_in, n_out, y, 0)!
	}
	drv.stream_sync(stream)!
	t1 := C.qw4_now_us()
	bytes := f64(u64(n_out) * u64(n_in / 256 * 110))
	return bytes * f64(iters) / (f64(t1 - t0) / 1e6) / 1e9
}

// Routed-MoE micro-bench on an 8-expert pool (10.8 MiB, so it streams rather
// than sitting in L2): per-expert gate+up (before) vs one batched launch.
fn bench_moe_batched(drv &CudaDriver, kt &KernelTable, stream voidptr, wpool u64, meta u64, xqk u64, gu u64, y1 u64, iters int) !(f64, f64) {
	estr := 1351680
	gu_off := 512 * 8 * 110
	gu_bytes := f64(u64(8) * u64(2) * u64(gu_off))

	for _ in 0 .. 2 {
		for j in 0 .. 8 {
			wb := wpool + u64(j) * u64(estr)
			kt.qwen4_gemm_q3k(drv, 64, 1, 1, 256, 1, 1, 0, stream, wb, xqk, u64(0), u64(0),
				u64(0), 1, 2048, 512, gu + u64(j) * 512 * 4, 0)!
			kt.qwen4_gemm_q3k(drv, 64, 1, 1, 256, 1, 1, 0, stream, wb + u64(gu_off), xqk,
				u64(0), u64(0), u64(0), 1, 2048, 512, gu + u64((8 + j) * 512) * 4, 0)!
		}
	}
	drv.stream_sync(stream)!
	t0 := C.qw4_now_us()
	for _ in 0 .. iters {
		for j in 0 .. 8 {
			wb := wpool + u64(j) * u64(estr)
			kt.qwen4_gemm_q3k(drv, 64, 1, 1, 256, 1, 1, 0, stream, wb, xqk, u64(0), u64(0),
				u64(0), 1, 2048, 512, gu + u64(j) * 512 * 4, 0)!
			kt.qwen4_gemm_q3k(drv, 64, 1, 1, 256, 1, 1, 0, stream, wb + u64(gu_off), xqk,
				u64(0), u64(0), u64(0), 1, 2048, 512, gu + u64((8 + j) * 512) * 4, 0)!
		}
	}
	drv.stream_sync(stream)!
	t1 := C.qw4_now_us()
	pe_gu := gu_bytes * f64(iters) / (f64(t1 - t0) / 1e6) / 1e9

	for _ in 0 .. 2 {
		kt.qwen4_moe_gate_up(drv, 64, 8, 2, 256, 1, 1, 0, stream, wpool, meta, xqk, gu, 2048, 512,
			estr, gu_off)!
	}
	drv.stream_sync(stream)!
	t2 := C.qw4_now_us()
	for _ in 0 .. iters {
		kt.qwen4_moe_gate_up(drv, 64, 8, 2, 256, 1, 1, 0, stream, wpool, meta, xqk, gu, 2048, 512,
			estr, gu_off)!
	}
	drv.stream_sync(stream)!
	t3 := C.qw4_now_us()
	b_gu := gu_bytes * f64(iters) / (f64(t3 - t2) / 1e6) / 1e9
	_ = y1
	return pe_gu, b_gu
}

fn bench_gemv_shape(drv &CudaDriver, kt &KernelTable, stream voidptr, w u64, q8 u64, d8 u64, y u64, n_in int, n_out int, iters int) !f64 {
	grid := u32(cdiv(n_out, 32))
	for _ in 0 .. 3 {
		kt.qwen4_gemv_q4_0(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8, d8, n_in, n_out, y)!
	}
	drv.stream_sync(stream)!
	t0 := C.qw4_now_us()
	for _ in 0 .. iters {
		kt.qwen4_gemv_q4_0(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8, d8, n_in, n_out, y)!
	}
	drv.stream_sync(stream)!
	t1 := C.qw4_now_us()
	bytes := f64(u64(n_out) * u64(n_in / 32 * 18))
	return bytes * f64(iters) / (f64(t1 - t0) / 1e6) / 1e9
}

// Dedicated HC kernels (8 lanes/row) on their production shapes.
fn bench_hc_shape(drv &CudaDriver, kt &KernelTable, stream voidptr, w u64, q8 u64, d8 u64, y u64, n_in int, n_out int, up bool, iters int) !f64 {
	grid := u32(cdiv(n_out, 32))
	for _ in 0 .. 3 {
		if up {
			kt.qwen4_hc_up(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8, d8, n_in, n_out, y)!
		} else {
			kt.qwen4_hc_down(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8, d8, n_in, n_out, y)!
		}
	}
	drv.stream_sync(stream)!
	t0 := C.qw4_now_us()
	for _ in 0 .. iters {
		if up {
			kt.qwen4_hc_up(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8, d8, n_in, n_out, y)!
		} else {
			kt.qwen4_hc_down(drv, grid, 1, 1, 256, 1, 1, 0, stream, w, q8, d8, n_in, n_out, y)!
		}
	}
	drv.stream_sync(stream)!
	t1 := C.qw4_now_us()
	bytes := f64(u64(n_out) * u64(n_in / 32 * 18))
	return bytes * f64(iters) / (f64(t1 - t0) / 1e6) / 1e9
}

// G1.2: measure the GDDR5 ceiling, then SoA Q4_0 GEMV bandwidth on three
// production shapes, then verify Tier-A parity on a small matrix.
pub fn cmd_bench_gemv(rest []string) {
	mut iters := 20
	if rest.len > 0 {
		iters = rest[0].int()
	}
	mut drv := cuda_driver_open() or { println('cuInit/attach: ${err}'); exit(1) }
	drv.load_module() or { println('module load: ${err}'); exit(1) }
	mut kt := KernelTable{}
	kt.resolve(&drv) or { println('resolve: ${err}'); exit(1) }
	stream := drv.stream_create() or { println('stream: ${err}'); exit(1) }

	// 512 MiB buffer for both the streaming ceiling and the GEMV shapes.
	n_in_big := 2048
	n_out_big := 466033
	wb := u64(n_out_big) * u64(n_in_big / 32 * 18)
	w := drv.mem_alloc(wb) or { println('alloc w: ${err}'); exit(1) }
	host := C.qw4_aligned_alloc(4096, wb)
	if host == voidptr(0) {
		println('host alloc ${wb} B failed')
		exit(1)
	}
	C.qw4_memset0(host, wb)
	drv.memcpy_htod(w, host, wb) or { println('HtoD w: ${err}'); exit(1) }
	sink := drv.mem_alloc(256) or { println('alloc sink: ${err}'); exit(1) }
	q8 := drv.mem_alloc(8192) or { println('alloc q8: ${err}'); exit(1) }
	d8 := drv.mem_alloc(256 * 4) or { println('alloc d8: ${err}'); exit(1) }
	y := drv.mem_alloc(u64(n_out_big) * 4) or { println('alloc y: ${err}'); exit(1) }
	mut hq := [8192]u8{}
	mut hd := [256]f32{}
	drv.memcpy_htod(q8, unsafe { voidptr(&hq[0]) }, 8192) or { println('q8: ${err}'); exit(1) }
	drv.memcpy_htod(d8, unsafe { voidptr(&hd[0]) }, 1024) or { println('d8: ${err}'); exit(1) }
	// Q3_K decode shapes: a 2048-row x 8-super-block weight matrix is the biggest
	// (n_in=2048), and the 8-super-block Q8_K activation row covers n_in=2048.
	wq3 := drv.mem_alloc(u64(2048 * 8 * 110)) or { println('alloc wq3: ${err}'); exit(1) }
	q8k := drv.mem_alloc(u64(8 * 292)) or { println('alloc q8k: ${err}'); exit(1) }
	hwq3 := C.qw4_aligned_alloc(4096, u64(2048 * 8 * 110))
	if hwq3 == voidptr(0) {
		println('host alloc wq3 failed')
		exit(1)
	}
	hqk := C.qw4_aligned_alloc(4096, u64(8 * 292))
	if hqk == voidptr(0) {
		println('host alloc q8k failed')
		exit(1)
	}
	C.qw4_memset0(hwq3, u64(2048 * 8 * 110))
	C.qw4_memset0(hqk, u64(8 * 292))
	drv.memcpy_htod(wq3, hwq3, u64(2048 * 8 * 110)) or { println('HtoD wq3: ${err}'); exit(1) }
	drv.memcpy_htod(q8k, hqk, u64(8 * 292)) or { println('HtoD q8k: ${err}'); exit(1) }

	ceil := bench_stream(&drv, &kt, stream, w, wb, sink, iters) or {
		println('stream: ${err}')
		exit(1)
	}
	println('stream ceiling: ${ceil:.1f} GB/s on ${wb / 1048576} MiB (uint4, ${iters} iters)')

	shapes := [[2048, 466033], [2048, 512], [512, 2048], [2048, 8], [8192, 256], [256, 8192]]!
	for sh in shapes {
		ni := sh[0]
		no := sh[1]
		gbs := bench_gemv_shape(&drv, &kt, stream, w, q8, d8, y, ni, no, iters) or {
			println('gemv: ${err}')
			exit(1)
		}
		per_ms := f64(u64(no) * u64(ni / 32 * 18)) / (gbs * 1e9) * 1e3
		println('gemv SoA ${ni:5d} -> ${no:6d}: ${gbs:6.1f} GB/s  ${per_ms:6.3f} ms/launch')
	}
	for pair in [[256, 8192], [8192, 256]]! {
		ni := pair[0]
		no := pair[1]
		up := ni == 256
		gbs := bench_hc_shape(&drv, &kt, stream, w, q8, d8, y, ni, no, up, iters) or {
			println('hc gemv: ${err}')
			exit(1)
		}
		per_ms := f64(u64(no) * u64(ni / 32 * 18)) / (gbs * 1e9) * 1e3
		println('hc ${if up { 'up  ' } else { 'down' }} ${ni:5d} -> ${no:6d}: ${gbs:6.1f} GB/s  ${per_ms:6.3f} ms/launch')
	}
	for pair in [[2048, 512], [512, 2048]]! {
		ni := pair[0]
		no := pair[1]
		gbs := bench_q3k_shape(&drv, &kt, stream, wq3, q8k, y, ni, no, iters) or {
			println('q3k gemv: ${err}')
			exit(1)
		}
		per_ms := f64(u64(no) * u64(ni / 256 * 110)) / (gbs * 1e9) * 1e3
		println('q3k ${ni:5d} -> ${no:6d}: ${gbs:6.1f} GB/s  ${per_ms:6.3f} ms/launch')
	}
	// Batched routed MoE (8 slots in one launch per projection).
	wpool := drv.mem_alloc(u64(8) * u64(1351680)) or { println('alloc wpool: ${err}'); exit(1) }
	meta := drv.mem_alloc(128) or { println('alloc meta: ${err}'); exit(1) }
	bgu := drv.mem_alloc(u64(2 * 8 * 512) * 4) or { println('alloc gu: ${err}'); exit(1) }
	mut hm := [18]i32{}
	hm[0] = 8
	for j in 0 .. 8 {
		hm[2 + j] = i32(j)
	}
	mut hw := [8]f32{init: 1.0}
	unsafe { C.memcpy(voidptr(u64(&hm[0]) + 40), voidptr(&hw[0]), 32) }
	drv.memcpy_htod(meta, unsafe { voidptr(&hm[0]) }, 72) or { println('meta: ${err}'); exit(1) }
	pgu, bgu2 := bench_moe_batched(&drv, &kt, stream, wpool, meta, q8k, bgu, y, iters) or {
		println('moe bench: ${err}')
		exit(1)
	}
	println('moe 8 slots gate+up: per-expert ${pgu:5.1f} -> batched ${bgu2:5.1f} GB/s')

	// Parity on a small matrix against a CPU reconstruction of the same bytes.
	ni := 1024
	no := 256
	nb := ni / 32
	soa := no * nb * 18
	mut qsb := []u8{len: soa}
	for i in 0 .. no * nb * 16 {
		qsb[i] = u8((i * 131 + 7) & 0xff)
	}
	dstart := no * nb * 16
	for p in 0 .. no * nb {
		qsb[dstart + 2 * p] = 0x00 // fp16 0x3C00 = 1.0
		qsb[dstart + 2 * p + 1] = 0x3C
	}
	mut hq8 := [1024]i8{}
	mut hd8 := [32]f32{}
	for i in 0 .. ni {
		hq8[i] = i8((i % 31) - 15)
	}
	for b in 0 .. nb {
		hd8[b] = 0.01 * f32(b + 1)
	}
	ws := drv.mem_alloc(u64(soa)) or { exit(1) }
	q8s := drv.mem_alloc(u64(ni)) or { exit(1) }
	d8s := drv.mem_alloc(u64(nb) * 4) or { exit(1) }
	ys := drv.mem_alloc(u64(no) * 4) or { exit(1) }
	drv.memcpy_htod(ws, unsafe { voidptr(&qsb[0]) }, u64(soa)) or { exit(1) }
	drv.memcpy_htod(q8s, unsafe { voidptr(&hq8[0]) }, u64(ni)) or { exit(1) }
	drv.memcpy_htod(d8s, unsafe { voidptr(&hd8[0]) }, u64(nb) * 4) or { exit(1) }
	kt.qwen4_gemv_q4_0(&drv, u32(cdiv(no, 32)), 1, 1, 256, 1, 1, 0, stream, ws, q8s, d8s, ni, no, ys) or {
		println('parity launch: ${err}')
		exit(1)
	}
	drv.stream_sync(stream) or { exit(1) }
	mut hy := [256]f32{}
	drv.memcpy_dtoh(unsafe { voidptr(&hy[0]) }, ys, u64(no) * 4) or { exit(1) }
	mut yref := [256]f32{}
	for r in 0 .. no {
		mut acc := f32(0)
		for b in 0 .. nb {
			base := r * nb * 16 + b * 16
			mut isum := 0
			for k in 0 .. 32 {
				nib := if k < 16 { int(qsb[base + k] & 0x0f) } else { int(qsb[base + k - 16] >> 4) }
				isum += (nib - 8) * int(hq8[b * 32 + k])
			}
			dbase := dstart + r * nb * 2 + b * 2
			dsc := C.qw4_f16_to_f32(u16(qsb[dbase]) | (u16(qsb[dbase + 1]) << 8))
			acc += f32(isum) * dsc * hd8[b]
		}
		yref[r] = acc
	}
	mut dot := f64(0)
	mut na := f64(0)
	mut nbb := f64(0)
	for r in 0 .. no {
		a := f64(hy[r])
		bv := f64(yref[r])
		dot += a * bv
		na += a * a
		nbb += bv * bv
	}
	cos := dot / (math.sqrt(na) * math.sqrt(nbb))
	println('gemv SoA parity cos=${cos:.7f} (${no}x${ni})')

	drv.mem_free(w)
	drv.mem_free(sink)
	drv.mem_free(q8)
	drv.mem_free(d8)
	drv.mem_free(y)
	drv.mem_free(ws)
	drv.mem_free(q8s)
	drv.mem_free(d8s)
	drv.mem_free(ys)
	C.free(host)
	if cos < 0.99999 {
		println('G1.2 FAIL: parity cos=${cos:.7f} < 0.99999')
		exit(1)
	}
}

// --------------------------------------------------------------- GPU smoke

// Load the frozen cubin and run one real kernel end-to-end (alloc -> HtoD ->
// launch -> sync -> DtoH -> free) on the actual device. This proves G1.1 module
// load + launch on sm_61; it needs no weights.
pub fn cmd_gpu_smoke() {
	mut drv := cuda_driver_open() or {
		println('cuInit/attach failed: ${err}')
		exit(1)
	}
	drv.load_module() or {
		println('module load failed: ${err}')
		exit(1)
	}
	println('module kind: ${drv.mod_kind}')
	mut kt := KernelTable{}
	kt.resolve(&drv) or {
		println('resolve failed: ${err}')
		exit(1)
	}

	n := 256
	bytes := u64(n) * 4
	a := drv.mem_alloc(bytes) or { println('alloc a: ${err}'); exit(1) }
	b := drv.mem_alloc(bytes) or { println('alloc b: ${err}'); exit(1) }
	y := drv.mem_alloc(bytes) or { println('alloc y: ${err}'); exit(1) }
	mut ha := [256]f32{}
	mut hb := [256]f32{}
	mut hy := [256]f32{}
	for i in 0 .. n {
		ha[i] = f32(i) * 0.5
		hb[i] = f32(i) * 2.0
	}
	drv.memcpy_htod(a, unsafe { voidptr(&ha[0]) }, bytes) or { println('HtoD a: ${err}'); exit(1) }
	drv.memcpy_htod(b, unsafe { voidptr(&hb[0]) }, bytes) or { println('HtoD b: ${err}'); exit(1) }
	stream := drv.stream_create() or { println('stream: ${err}'); exit(1) }

	kt.qwen4_add_residual(&drv, u32(cdiv(n, 256)), 1, 1, 256, 1, 1, 0, stream, a, b, y, n) or {
		println('launch: ${err}')
		exit(1)
	}
	drv.stream_sync(stream) or { println('sync: ${err}'); exit(1) }
	drv.memcpy_dtoh(unsafe { voidptr(&hy[0]) }, y, bytes) or { println('DtoH: ${err}'); exit(1) }

	mut ok := true
	for i in 0 .. n {
		if hy[i] != ha[i] + hb[i] {
			println('mismatch at ${i}: ${hy[i]} != ${ha[i] + hb[i]}')
			ok = false
			break
		}
	}
	drv.mem_free(a)
	drv.mem_free(b)
	drv.mem_free(y)
	if ok {
		println('GPU SMOKE PASS (add_residual ${n} elems on ${drv.mod_kind})')
	} else {
		println('GPU SMOKE FAIL')
		exit(1)
	}
}

// --------------------------------------------------------------- CLI

fn parse_ids(s string) []u32 {
	mut out := []u32{}
	for part in s.split(',') {
		p := part.trim_space()
		if p.len > 0 {
			out << u32(p.int())
		}
	}
	return out
}

// --------------------------------------------------------------- pcie bench
//
// Measures the two ceilings the batched prefill path is built on, using the
// same 1,351,680-byte Q3_K expert blob and the same 2 x 2 MiB pinned halves
// (h_prefill_stg split in two) that prefill_chunk will use:
//   (a) raw `cuMemcpyHtoDAsync` from pinned memory on one stream, and
//   (b) CPU `memcpy(pageable -> h_stg[s])` overlapped with the HtoD of the
//       other half, gated by one event per half (the 2-deep ping-pong).
// Content is irrelevant to the transfer, so the source is a freshly faulted
// anonymous mapping rather than the 13.84 GB expert pool (same pageable
// residency; no artifact load needed).
pub fn cmd_bench_pcie(rest []string) {
	n := if rest.len > 0 && rest[0].int() > 0 { rest[0].int() } else { 256 }
	bench_pcie(n) or {
		println('pcie bench failed: ${err}')
		exit(1)
	}
}

fn bench_pcie(n int) ! {
	sz := u64(expert_q3k_bytes)
	total := u64(n) * sz

	mut drv := cuda_driver_open()!
	drv.load_module()!

	src := C.qw4_mmap_anon(total)
	if src == unsafe { nil } {
		return error('mmap ${total} failed')
	}
	C.qw4_memset0(src, total) // fault the pages in, like a resident expert pool

	half := u64(2) * 1024 * 1024
	hstg := drv.host_alloc(2 * half, cu_memhostalloc_portable)!
	h0 := hstg
	h1 := unsafe { voidptr(u64(hstg) + half) }
	d0 := drv.mem_alloc(sz)!
	d1 := drv.mem_alloc(sz)!
	st := drv.stream_create()!
	ev0 := drv.event_create()!
	ev1 := drv.event_create()!

	// The MoE pool is idle during a prefill-style stream of copies, so it doubles
	// as a 4-thread staging engine. Same 2-deep ping-pong as arm (b), but the
	// pageable -> pinned hop is split across 4 workers instead of blocking one
	// core at ~5.2 GB/s.
	pool := C.avx2_moe_pool_create(4)
	if pool == voidptr(0) {
		return error('avx2_moe_pool_create(4) failed')
	}

	println('pcie: ${n} x ${sz} B = ${f64(total) / 1048576.0:.1f} MiB per arm')

	// (a) raw pinned HtoD, both slots alternating on one stream.
	t0 := C.qw4_now_us()
	for i in 0 .. n {
		dst := if (i & 1) == 0 { d0 } else { d1 }
		drv.memcpy_htod_async(dst, hstg, sz, st)!
	}
	drv.stream_sync(st)!
	raw_us := C.qw4_now_us() - t0

	// (b) pageable -> pinned half (CPU) || pinned half -> VRAM (DMA).
	t1 := C.qw4_now_us()
	for i in 0 .. n {
		slot := i & 1
		hp := if slot == 0 { h0 } else { h1 }
		dst := if slot == 0 { d0 } else { d1 }
		ev := if slot == 0 { ev0 } else { ev1 }
		if i >= 2 {
			drv.stream_wait_event(st, ev)! // this half finished its previous copy
		}
		sp := unsafe { voidptr(u64(src) + u64(i) * sz) }
		unsafe {
			C.memcpy(hp, sp, sz)
		}
		drv.memcpy_htod_async(dst, hp, sz, st)!
		drv.event_record(ev, st)!
	}
	drv.stream_sync(st)!
	ov_us := C.qw4_now_us() - t1

	// (c) straight HtoD from the pageable pool: the driver stages internally.
	t2 := C.qw4_now_us()
	for i in 0 .. n {
		dst := if (i & 1) == 0 { d0 } else { d1 }
		sp := unsafe { voidptr(u64(src) + u64(i) * sz) }
		drv.memcpy_htod_async(dst, sp, sz, st)!
	}
	drv.stream_sync(st)!
	pg_us := C.qw4_now_us() - t2

	// (d)/(e) 4-thread staging || HtoD. Identical pipeline to (b), but the CPU
	// side of the ping-pong is a parallel pool copy. (e) uses non-temporal
	// stores so the destination lines are not read for ownership before the DMA
	// eats them.
	t3 := C.qw4_now_us()
	for i in 0 .. n {
		slot := i & 1
		hp := if slot == 0 { h0 } else { h1 }
		dst := if slot == 0 { d0 } else { d1 }
		ev := if slot == 0 { ev0 } else { ev1 }
		if i >= 2 {
			drv.stream_wait_event(st, ev)!
		}
		sp := unsafe { voidptr(u64(src) + u64(i) * sz) }
		rc := C.avx2_moe_copy(pool, hp, sp, sz, 0, 0)
		if rc != 0 {
			return error('avx2_moe_copy(4T memcpy) rc=${rc}')
		}
		drv.memcpy_htod_async(dst, hp, sz, st)!
		drv.event_record(ev, st)!
	}
	drv.stream_sync(st)!
	c4_us := C.qw4_now_us() - t3

	t4 := C.qw4_now_us()
	for i in 0 .. n {
		slot := i & 1
		hp := if slot == 0 { h0 } else { h1 }
		dst := if slot == 0 { d0 } else { d1 }
		ev := if slot == 0 { ev0 } else { ev1 }
		if i >= 2 {
			drv.stream_wait_event(st, ev)!
		}
		sp := unsafe { voidptr(u64(src) + u64(i) * sz) }
		rc := C.avx2_moe_copy(pool, hp, sp, sz, 1, 0)
		if rc != 0 {
			return error('avx2_moe_copy(4T NT) rc=${rc}')
		}
		drv.memcpy_htod_async(dst, hp, sz, st)!
		drv.event_record(ev, st)!
	}
	drv.stream_sync(st)!
	nt_us := C.qw4_now_us() - t4

	gb := f64(total) / 1e9
	println('  raw pinned HtoD      ${gb / (f64(raw_us) / 1e6):6.2f} GB/s  (${f64(raw_us) / 1e3:.1f} ms)')
	println('  memcpy||HtoD overlap ${gb / (f64(ov_us) / 1e6):6.2f} GB/s  (${f64(ov_us) / 1e3:.1f} ms)')
	println('  pageable HtoD direct ${gb / (f64(pg_us) / 1e6):6.2f} GB/s  (${f64(pg_us) / 1e3:.1f} ms)')
	println('  4T memcpy||HtoD      ${gb / (f64(c4_us) / 1e6):6.2f} GB/s  (${f64(c4_us) / 1e3:.1f} ms)')
	println('  4T copyNT||HtoD      ${gb / (f64(nt_us) / 1e6):6.2f} GB/s  (${f64(nt_us) / 1e3:.1f} ms)')

	C.avx2_moe_pool_destroy(pool)

	// 6T pool arm: the real prefill path reuses the model's 6-thread pool (the
	// CPU MoE is idle while the GPU owns the prefill GEMMs). Measure both all-6
	// slices and the 4-slice cap the prefill path actually uses.
	pool6 := C.avx2_moe_pool_create(6)
	if pool6 == voidptr(0) {
		return error('avx2_moe_pool_create(6) failed')
	}
	for nt_slices in [0, 4] {
		t5 := C.qw4_now_us()
		for i in 0 .. n {
			slot := i & 1
			hp := if slot == 0 { h0 } else { h1 }
			dst := if slot == 0 { d0 } else { d1 }
			ev := if slot == 0 { ev0 } else { ev1 }
			if i >= 2 {
				drv.stream_wait_event(st, ev)!
			}
			sp := unsafe { voidptr(u64(src) + u64(i) * sz) }
			rc := C.avx2_moe_copy(pool6, hp, sp, sz, 1, nt_slices)
			if rc != 0 {
				return error('avx2_moe_copy(6T NT) rc=${rc}')
			}
			drv.memcpy_htod_async(dst, hp, sz, st)!
			drv.event_record(ev, st)!
		}
		drv.stream_sync(st)!
		nt6_us := C.qw4_now_us() - t5
		label := if nt_slices == 0 { '6T copyNT||HtoD     ' } else { '6T/4-slice copyNT||H' }
		println('  ${label} ${gb / (f64(nt6_us) / 1e6):6.2f} GB/s  (${f64(nt6_us) / 1e3:.1f} ms)')
	}
	C.avx2_moe_pool_destroy(pool6)

	drv.host_free(hstg)
	unsafe {
		C.munmap(src, total)
	}
}

// --------------------------------------------------------------- serve
//
// Persistent session: the 15.4 GiB artifact is mapped and the 13.8 GiB expert
// pool faulted once, then each request is a line on stdin:
//
//   GEN <n> <temp> <seed> <stop> <id...>   generate after appending <id...>
//                                          -> TOK lines, STAT, DONE
//   PROFILE <n> <temp> <id...>             same, plus a per-stage table
//   RESET                                  zero recurrent state, pos=0, reseed
//   QUIT
//
// <seed> 0 keeps the running sampler state. Multi-turn chat appends only the
// new tokens, so the KV cache / GDN recurrence carry over.

fn (mut m Model) reseed(seed u64) {
	for i in 0 .. 4 {
		m.rng[i] = C.qw4_seed_word(seed, i)
	}
}

fn (mut m Model) reset_session() ! {
	m.ple_prefetch_drain()!
	m.ple_pf_ready = false
	reset_state(m.drv, m.arena)!
	m.dyn_reset()!
	m.pos = 0
	m.last_tok = 0
	m.ple_pending = false
	m.tok_hist = [8]u32{}
	m.reseed(session_seed)
	m.route_win_reset()
	m.stat_cpu_moe_us = 0
	m.stat_sync_us = 0
	m.stat_engram_us = 0
	m.stat_engram_sub_us = 0
	m.stat_engram_lat_us = 0
	m.stat_gpu_us = 0
}

fn pad(name string, width int) string {
	mut s := name
	for s.len < width {
		s += ' '
	}
	return s
}

fn (mut m Model) clear_profile() {
	m.prof_embed_us = 0
	m.prof_hc_pre_us = 0
	m.prof_gdn_us = 0
	m.prof_qsa_us = 0
	m.prof_hc_post_us = 0
	m.prof_router_us = 0
	m.prof_pkt_us = 0
	m.prof_shared_us = 0
	m.prof_cpu_us = 0
	m.prof_add_us = 0
	m.prof_ple_us = 0
	m.prof_head_us = 0
	m.prof_gdn_qkvz_us = 0
	m.prof_gdn_ab_us = 0
	m.prof_gdn_conv_us = 0
	m.prof_gdn_ng_us = 0
	m.prof_gdn_step_us = 0
	m.prof_gdn_out_us = 0
	m.pin_hits = 0
	m.pin_total = 0
	m.ncpu_hist = [9]u64{}
}

fn (mut m Model) print_profile(nf f64) {
	names := ['embed', 'hc_pre', 'gdn', 'qsa', 'hc_post', 'router', 'moe_pkt', 'shared',
		'cpu_moe', 'add_res', 'ple', 'head']
	vals := [m.prof_embed_us, m.prof_hc_pre_us, m.prof_gdn_us, m.prof_qsa_us, m.prof_hc_post_us,
		m.prof_router_us, m.prof_pkt_us, m.prof_shared_us, m.prof_cpu_us, m.prof_add_us,
		m.prof_ple_us, m.prof_head_us]
	gdn_names := ['gdn_qkvz', 'gdn_ab', 'gdn_conv', 'gdn_norm_gates', 'gdn_step', 'gdn_out']
	gdn_vals := [m.prof_gdn_qkvz_us, m.prof_gdn_ab_us, m.prof_gdn_conv_us, m.prof_gdn_ng_us,
		m.prof_gdn_step_us, m.prof_gdn_out_us]
	mut sum := u64(0)
	mut gdn_sub := u64(0)
	for g in gdn_vals {
		gdn_sub += g
	}
	println('PROFILE per token over ${nf:.0f} tokens (serialised: each stage is drained)')
	for i in 0 .. names.len {
		// `gdn` is the outer block; its sub-stages are printed underneath it and
		// replace the total in the sum so nothing is counted twice.
		sum += if names[i] == 'gdn' { gdn_sub } else { vals[i] }
		if vals[i] > 0 {
			println('  ${pad(names[i], 15)} ${f64(vals[i]) / 1e3 / nf:8.2f} ms')
		}
		if names[i] == 'gdn' {
			for k in 0 .. gdn_names.len {
				if gdn_vals[k] > 0 {
					println('    ${pad(gdn_names[k], 13)} ${f64(gdn_vals[k]) / 1e3 / nf:8.2f} ms')
				}
			}
		}
	}
	println('  ${pad('sum', 15)} ${f64(sum) / 1e3 / nf:8.2f} ms')
	if m.pin_total > 0 {
		hitp := f64(m.pin_hits) / f64(m.pin_total) * 100.0
		mut hist := ''
		for b in 0 .. m.ncpu_hist.len {
			if m.ncpu_hist[b] > 0 {
				hist += ' ${b}:${m.ncpu_hist[b]}'
			}
		}
		println('  ${pad('pin', 15)} hits=${m.pin_hits}/${m.pin_total} (${hitp:.1f}%) n_pinned=${m.n_pinned} n_cpu hist:${hist}')
	}
}

fn (mut m Model) gen_streamed(n int, temp f32, seed u64, stop bool, ids []u32) !int {
	if seed != 0 {
		m.reseed(seed)
	}
	mut last := m.last_tok
	if ids.len >= 32 {
		last = m.prefill_chunk(ids, f32(0))!
	} else {
		for id in ids {
			last = m.forward_token(id, f32(0))!
		}
	}
	if m.profile {
		m.clear_profile() // the table describes decode steps, not the prompt
	}

	mut c0 := m.stat_cpu_moe_us
	mut s0 := m.stat_sync_us
	mut e0 := m.stat_engram_us
	mut es0 := m.stat_engram_sub_us
	mut el0 := m.stat_engram_lat_us
	mut g0 := m.stat_gpu_us
	mut t0 := C.qw4_now_us()
	mut warm := 0
	mut stop_id := u32(0)
	mut emitted := 0
	mut timed := 0
	// `last` already holds the first predicted token (computed from the last
	// prompt token). Emit it, then advance: emitting before forwarding keeps the
	// emitted stream and the recurrent state aligned (and does not drop g0).
	for _ in 0 .. n {
		if stop && (last == gen_eos_token || last == gen_im_end_token) {
			stop_id = last
			break
		}
		eprinted := last
		println('TOK ${eprinted}')
		C.qw4_flush_stdout()
		emitted++
		if emitted == 4 {
			c0 = m.stat_cpu_moe_us
			s0 = m.stat_sync_us
			e0 = m.stat_engram_us
			es0 = m.stat_engram_sub_us
			el0 = m.stat_engram_lat_us
			g0 = m.stat_gpu_us
			t0 = C.qw4_now_us()
			warm = 4
		}
		last = m.forward_token(last, temp)!
		timed++
	}
	dt := f64(C.qw4_now_us() - t0) / 1e6
	steady := emitted - warm
	if steady > 0 {
		nf := f64(steady)
		println('STAT tokens=${steady} dt=${dt:.3f} tok_per_s=${nf / if dt > 0.0 { dt } else { 1.0 }:.2f} cpu_moe_ms=${f64(m.stat_cpu_moe_us - c0) / 1e3 / nf:.1f} gpu_ms=${f64(m.stat_gpu_us - g0) / 1e3 / nf:.1f} sync_ms=${f64(m.stat_sync_us - s0) / 1e3 / nf:.1f} engram_ms=${f64(m.stat_engram_us - e0) / 1e3 / nf:.1f} engram_sub_ms=${f64(m.stat_engram_sub_us - es0) / 1e3 / nf:.2f} engram_lat_ms=${f64(m.stat_engram_lat_us - el0) / 1e3 / nf:.2f}')
	}
	println('DONE emitted=${emitted} pos=${m.pos} stop=${stop_id} wall_s=${dt:.3f}')
	return timed
}

fn (mut m Model) serve_command(line string) bool {
	mut f := []string{}
	for p in line.trim_space().split(' ') {
		if p != '' {
			f << p
		}
	}
	if f.len == 0 {
		return true
	}
	match f[0].to_upper() {
		'QUIT', 'EXIT' {
			return false
		}
		'RESET' {
			m.reset_session() or {
				println('ERR reset: ${err}')
				return true
			}
			println('OK RESET pos=0')
		}
		'ROUTE_RESET' {
			m.reset_route()
			m.route_enabled = true
			println('OK ROUTE_RESET')
		}
		'ROUTE_DUMP' {
			if f.len < 2 {
				println('ERR ROUTE_DUMP needs: ROUTE_DUMP <path>')
				return true
			}
			m.route_dump(f[1]) or {
				println('ERR ROUTE_DUMP: ${err}')
				return true
			}
			println('OK ROUTE_DUMP ${f[1]}')
		}
		'GEN' {
			if f.len < 5 {
				println('ERR GEN needs: GEN <n> <temp> <seed> <stop> <id...>')
				return true
			}
			mut ids := []u32{}
			for i in 5 .. f.len {
				for part in f[i].split(',') {
					if part != '' {
						ids << u32(part.int())
					}
				}
			}
			m.gen_streamed(f[1].int(), f[2].f32(), u64(f[3].u64()), f[4].int() != 0, ids) or {
				println('ERR gen: ${err}')
				0
			}
		}
		'PROFILE' {
			if f.len < 4 {
				println('ERR PROFILE needs: PROFILE <n> <temp> <id...>')
				return true
			}
			mut ids := []u32{}
			for i in 3 .. f.len {
				for part in f[i].split(',') {
					if part != '' {
						ids << u32(part.int())
					}
				}
			}
			m.clear_profile()
			m.profile = true
			n := f[1].int()
			timed := m.gen_streamed(n, f[2].f32(), 0, false, ids) or {
				println('ERR profile: ${err}')
				0
			}
			m.profile = false
			m.print_profile(f64(if timed > 0 { timed } else { 1 }))
		}
		else {
			println('ERR unknown command: ${f[0]}')
		}
	}
	return true
}

// Shared boot for --serve / --profile-stages: maps the artifact once, then
// reads commands. `initial` runs instead of the first stdin line.
pub fn run_session(core string, threads int, initial string) {
	hdr := read_core_header(core) or {
		println('header: ${err}')
		exit(1)
	}
	theta := if hdr.rope_theta_bits != 0 {
		f64(C.qw4_bits_to_f32(hdr.rope_theta_bits))
	} else {
		default_rope_theta
	}
	quant_name := if hdr.expert_stride == u32(expert_q3k_bytes) { 'Q3_K' } else { 'Q4_0' }
	println('artifact: ${hdr.n_layers} layers, experts ${quant_name}, rope_theta ${theta}, threads=${threads}')

	engram_path := core.replace('qwen4_core.q4e', 'qwen4_engram.bin')
	mut drv := cuda_driver_open() or {
		println('CUDA init failed: ${err}')
		exit(1)
	}
	drv.load_module() or {
		println('module load failed: ${err}')
		exit(1)
	}
	mut arena := arena_init(mut drv, hdr.sec_experts_len, u64(hdr.expert_bytes),
		u64(hdr.expert_stride)) or {
		println('arena init failed: ${err}')
		exit(1)
	}
	load_artifact(mut drv, arena, core) or {
		println('artifact load failed: ${err}')
		exit(1)
	}
	reset_state(&drv, &arena) or {
		println('state reset failed: ${err}')
		exit(1)
	}

	mut eng := engram_io_open(engram_path, arena.h_engram_ring) or { EngramIo{} }
	has_engram := eng.fd >= 0

	mut m := model_init(&drv, &arena, &eng, has_engram, theta, threads) or {
		println('model init failed: ${err}')
		exit(1)
	}
	// Router telemetry is on for persistent sessions (no token-loop allocation;
	// ROUTE_RESET/ROUTE_DUMP are served from here).
	m.route_enabled = true
	m.setup_pinning(core) or { println('pin setup: ${err}') }
	println('READY engram=${has_engram}')
	C.qw4_flush_stdout()

	mut pending := initial
	for {
		line := if pending != '' {
			l := pending
			pending = ''
			l
		} else {
			os.get_line()
		}
		if line == '' {
			break // EOF: the client closed the pipe
		}
		if !m.serve_command(line) {
			break
		}
		C.qw4_flush_stdout()
	}

	m.destroy()
	arena_free(mut arena, &drv)
	eng.close()
}

// --serve [core] [threads]
pub fn cmd_serve(rest []string) {
	core := if rest.len > 0 && rest[0] != '' { rest[0] } else { 'build/full/qwen4_core.q4e' }
	threads := if rest.len > 1 { rest[1].int() } else { 6 }
	run_session(core, threads, '')
}

// --profile-stages <core> <ids> <n> [temp]
pub fn cmd_profile_stages(rest []string) {
	if rest.len < 3 {
		println('usage: --profile-stages <core.q4e> <id,id,...> <n> [temp]')
		exit(2)
	}
	temp := if rest.len > 3 { rest[3] } else { '0' }
	run_session(rest[0], 6, 'PROFILE ${rest[2]} ${temp} ${rest[1]}')
}

// --ple-rows <pos> <slot0> ... <slot7>
// Prints the 16 PLE row ids for the given token-history ring, so the hash and
// the pre-sequence pad token are gated cross-language (test_ple_hash.py).
pub fn cmd_ple_rows(rest []string) {
	if rest.len < 9 {
		println('usage: --ple-rows <pos> <slot0> ... <slot7>')
		exit(2)
	}
	pos := rest[0].int()
	mut hist := [8]u32{}
	for i in 0 .. 8 {
		hist[i] = u32(rest[i + 1].int())
	}
	rows := ple_rows_for(&hist[0], pos)
	mut parts := []string{}
	for r in rows {
		parts << r.str()
	}
	println(parts.join(','))
}

// --rng-check [seed]
// Prints the first 8 xoshiro256++ words and the non-zero count over 4096 draws.
// test_prng.py mirrors the algorithm in Python; a zeroed or drifting PRNG
// would still make `make determinism` pass, so it needs its own gate.
pub fn cmd_rng_check(rest []string) {
	seed := if rest.len > 0 { u64(rest[0].u64()) } else { session_seed }
	mut s := [4]u64{}
	for i in 0 .. 4 {
		s[i] = C.qw4_seed_word(seed, i)
	}
	mut nonzero := 0
	mut first := []string{}
	for k in 0 .. 4096 {
		v := C.qw4_xoshiro_next(&s[0])
		if v != 0 {
			nonzero++
		}
		if k < 8 {
			first << v.str()
		}
	}
	println('rng seed=${seed} nonzero=${nonzero} first=${first.join(',')}')
}

pub fn cmd_gen(rest []string) {
	if rest.len < 3 {
		println('usage: --gen <core.q4e> <id,id,...> <n_tokens> [temperature] [rope_theta]')
		exit(2)
	}
	core := rest[0]
	ids := parse_ids(rest[1])
	n := rest[2].int()
	temp := if rest.len > 3 { rest[3].f32() } else { f32(0) }

	hdr := read_core_header(core) or {
		println('header: ${err}')
		exit(1)
	}
	// `theta <= 0` means "take it from the artifact header", so a caller that
	// only wants the trailing `stop` flag can pass 0 as a placeholder.
	theta := if rest.len > 4 && rest[4].f64() > 0.0 {
		rest[4].f64()
	} else if hdr.rope_theta_bits != 0 {
		f64(C.qw4_bits_to_f32(hdr.rope_theta_bits))
	} else {
		default_rope_theta
	}
	// stop=1 ends the stream at `<|endoftext|>` (config eos) or `<|im_end|>`
	// instead of running all `n` steps; the stop token itself is not emitted.
	stop := rest.len > 5 && rest[5].int() != 0
	quant_name := if hdr.expert_stride == u32(expert_q3k_bytes) { 'Q3_K' } else { 'Q4_0' }
	println('artifact: ${hdr.n_layers} layers, experts ${quant_name}, rope_theta ${theta}')

	engram_path := core.replace('qwen4_core.q4e', 'qwen4_engram.bin')

	mut drv := cuda_driver_open() or {
		println('CUDA init failed: ${err}')
		exit(1)
	}
	drv.load_module() or {
		println('module load failed: ${err}')
		exit(1)
	}
	mut arena := arena_init(mut drv, hdr.sec_experts_len, u64(hdr.expert_bytes),
		u64(hdr.expert_stride)) or {
		println('arena init failed: ${err}')
		exit(1)
	}
	load_artifact(mut drv, arena, core) or {
		println('artifact load failed: ${err}')
		exit(1)
	}
	reset_state(drv, &arena) or {
		println('state reset failed: ${err}')
		exit(1)
	}

	mut eng := engram_io_open(engram_path, arena.h_engram_ring) or { EngramIo{} }
	has_engram := eng.fd >= 0

	mut m := model_init(&drv, &arena, &eng, has_engram, theta, 6) or {
		println('model init failed: ${err}')
		exit(1)
	}
	m.setup_pinning(core) or { println('pin setup: ${err}') }

	mut last := u32(0)
	for id in ids {
		last = m.forward_token(id, f32(0)) or {
			println('forward failed: ${err}')
			exit(1)
		}
	}
	m.maybe_dump_logits() or {}
	// The first four generated tokens warm up caches/streams, so they are left
	// out of the steady-state averages — but they are still emitted: `--gen n`
	// must return exactly the `n` tokens an oracle generates after the prompt.
	mut out := []u32{}
	mut c0 := m.stat_cpu_moe_us
	mut s0 := m.stat_sync_us
	mut e0 := m.stat_engram_us
	mut es0 := m.stat_engram_sub_us
	mut el0 := m.stat_engram_lat_us
	mut g0 := m.stat_gpu_us
	mut t0 := C.qw4_now_us()
	mut warm_n := 0
	for _ in 0 .. n {
		last = m.forward_token(last, temp) or {
			println('forward failed: ${err}')
			exit(1)
		}
		if stop && (last == gen_eos_token || last == gen_im_end_token) {
			break
		}
		out << last
		if out.len == 4 {
			c0 = m.stat_cpu_moe_us
			s0 = m.stat_sync_us
			e0 = m.stat_engram_us
			es0 = m.stat_engram_sub_us
			el0 = m.stat_engram_lat_us
			g0 = m.stat_gpu_us
			t0 = C.qw4_now_us()
			warm_n = 4
		}
	}
	t1 := C.qw4_now_us()
	mut parts := []string{}
	for t in out {
		parts << t.str()
	}
	println(parts.join(','))
	steady_n := out.len - warm_n
	if steady_n > 0 {
		dt := f64(t1 - t0) / 1e6
		nf := f64(steady_n)
		println('steady: ${steady_n} tokens in ${dt:.2f}s = ${nf / dt:.2f} tok/s (${dt * 1000.0 / nf:.1f} ms/token)')
		println('  per token: cpu_moe_ms=${f64(m.stat_cpu_moe_us - c0) / 1e3 / nf:.1f} gpu_ms=${f64(m.stat_gpu_us - g0) / 1e3 / nf:.1f} sync_ms=${f64(m.stat_sync_us - s0) / 1e3 / nf:.1f} engram_ms=${f64(m.stat_engram_us - e0) / 1e3 / nf:.1f} engram_sub_ms=${f64(m.stat_engram_sub_us - es0) / 1e3 / nf:.2f} engram_lat_ms=${f64(m.stat_engram_lat_us - el0) / 1e3 / nf:.2f}')
	}
	println('pos=${m.pos}')

	m.destroy()
	arena_free(mut arena, &drv)
	eng.close()
}

// --eval-nll <core.q4e> <id,id,...|@file> [engram| -]
// Teacher-forced NLL/PPL over a raw token stream (no chat template). Mirrors the
// `--gen` open sequence; per-token `NLL <pos> <target> <top1> <nll>` lines plus a
// final `NLLSUM` line, so two engines can be compared position-by-position.
pub fn cmd_eval_nll(rest []string) {
	if rest.len < 2 {
		println('usage: --eval-nll <core.q4e> <id,id,...|@file> [engram| -]')
		exit(2)
	}
	ids := nll_ids_arg(rest[1]) or {
		eprintln('ids: ${err}')
		exit(1)
	}
	core := rest[0]
	engram := if rest.len > 2 {
		rest[2]
	} else {
		core.replace('qwen4_core.q4e', 'qwen4_engram.bin')
	}
	run_eval_nll_q4e(core, ids, engram) or {
		eprintln('EVAL-NLL FAIL: ${err}')
		exit(1)
	}
}

fn run_eval_nll_q4e(core string, ids []int, engram string) ! {
	println('EVAL-NLL')
	if ids.len < 2 {
		return error('need >= 2 tokens')
	}
	hdr := read_core_header(core)!
	theta := if hdr.rope_theta_bits != 0 {
		f64(C.qw4_bits_to_f32(hdr.rope_theta_bits))
	} else {
		default_rope_theta
	}
	mut drv := cuda_driver_open()!
	drv.load_module()!
	mut arena := arena_init(mut drv, hdr.sec_experts_len, u64(hdr.expert_bytes),
		u64(hdr.expert_stride))!
	load_artifact(mut drv, arena, core)!
	reset_state(drv, &arena)!
	mut eng := engram_io_open(engram, arena.h_engram_ring) or { EngramIo{} }
	has_engram := eng.fd >= 0
	mut m := model_init(&drv, &arena, &eng, has_engram, theta, 6)!
	m.setup_pinning(core) or {}
	lg := unsafe { &f32(m.arena.h_logits) }
	_ = m.forward_token(u32(ids[0]), f32(1.0))!
	mut nsum := f64(0)
	mut agree := 0
	for i in 1 .. ids.len {
		tgt := ids[i]
		nll, top := nll_of_logits(lg, vocab, tgt)
		println('NLL ${i} ${tgt} ${top} ${nll:.6f}')
		nsum += nll
		if top == tgt {
			agree++
		}
		if i < ids.len - 1 {
			_ = m.forward_token(u32(tgt), f32(1.0))!
		}
	}
	cnt := ids.len - 1
	mean := nsum / f64(cnt)
	println('NLLSUM n=${cnt} mean=${mean:.6f} ppl=${math.exp(mean):.6f} top1=${agree} top1_pct=${f64(agree) / f64(cnt) * 100:.2f}')
	m.destroy()
	arena_free(mut arena, &drv)
	eng.close()
}

// --prefill <core> <ids> <n> [temp] [theta] [stop]
// Batched prompt prefill (layer-major) then `n` decode steps, emitting the same
// token list as `--gen` so the two paths can be compared directly.
pub fn cmd_prefill(rest []string) {
	if rest.len < 3 {
		println('usage: --prefill <core.q4e> <id,id,...> <n_tokens> [temperature] [theta] [stop]')
		exit(2)
	}
	core := rest[0]
	ids := parse_ids(rest[1])
	n := rest[2].int()
	temp := if rest.len > 3 { rest[3].f32() } else { f32(0) }
	hdr := read_core_header(core) or {
		println('header: ${err}')
		exit(1)
	}
	theta := if rest.len > 4 && rest[4].f64() > 0.0 {
		rest[4].f64()
	} else if hdr.rope_theta_bits != 0 {
		f64(C.qw4_bits_to_f32(hdr.rope_theta_bits))
	} else {
		default_rope_theta
	}
	stop := rest.len > 5 && rest[5].int() != 0
	quant_name := if hdr.expert_stride == u32(expert_q3k_bytes) { 'Q3_K' } else { 'Q4_0' }
	println('artifact: ${hdr.n_layers} layers, experts ${quant_name}, rope_theta ${theta}')
	engram_path := core.replace('qwen4_core.q4e', 'qwen4_engram.bin')

	mut drv := cuda_driver_open() or {
		println('CUDA init failed: ${err}')
		exit(1)
	}
	drv.load_module() or {
		println('module load failed: ${err}')
		exit(1)
	}
	mut arena := arena_init(mut drv, hdr.sec_experts_len, u64(hdr.expert_bytes),
		u64(hdr.expert_stride)) or {
		println('arena init failed: ${err}')
		exit(1)
	}
	load_artifact(mut drv, arena, core) or {
		println('artifact load failed: ${err}')
		exit(1)
	}
	reset_state(drv, &arena) or {
		println('state reset failed: ${err}')
		exit(1)
	}
	mut eng := engram_io_open(engram_path, arena.h_engram_ring) or { EngramIo{} }
	has_engram := eng.fd >= 0
	mut m := model_init(&drv, &arena, &eng, has_engram, theta, 6) or {
		println('model init failed: ${err}')
		exit(1)
	}
	m.setup_pinning(core) or { println('pin setup: ${err}') }

	t_pf := C.qw4_now_us()
	mut last := m.prefill_chunk(ids, temp) or {
		println('prefill failed: ${err}')
		exit(1)
	}
	drv.stream_sync(m.compute) or {}
	dt_pf := f64(C.qw4_now_us() - t_pf) / 1e6

	mut out := []u32{}
	t0 := C.qw4_now_us()
	for _ in 0 .. n {
		last = m.forward_token(last, temp) or {
			println('forward failed: ${err}')
			exit(1)
		}
		if stop && (last == gen_eos_token || last == gen_im_end_token) {
			break
		}
		out << last
	}
	dt_gen := f64(C.qw4_now_us() - t0) / 1e6

	mut parts := []string{}
	for t in out {
		parts << t.str()
	}
	println(parts.join(','))
	pf_tps := f64(ids.len) / if dt_pf > 0.0 { dt_pf } else { 1.0 }
	println('prefill: ${ids.len} tokens in ${dt_pf:.3f}s = ${pf_tps:.1f} tok/s (chunk ${m.pf_b_cur})')
	nf := f64(ids.len)
	tot := m.pf_stat_hc_us + m.pf_stat_attn_us + m.pf_stat_moe_us + m.pf_stat_ple_us + m.pf_stat_head_us
	println('  stages ms/token: hc=${f64(m.pf_stat_hc_us) / 1e3 / nf:.2f} attn=${f64(m.pf_stat_attn_us) / 1e3 / nf:.2f} moe=${f64(m.pf_stat_moe_us) / 1e3 / nf:.2f} ple=${f64(m.pf_stat_ple_us) / 1e3 / nf:.2f} head=${f64(m.pf_stat_head_us) / 1e3 / nf:.2f} sum=${f64(tot) / 1e3 / nf:.2f}')
	if out.len > 0 {
		println('gen: ${out.len} tokens in ${dt_gen:.3f}s = ${f64(out.len) / if dt_gen > 0.0 { dt_gen } else { 1.0 }:.2f} tok/s')
	}
	println('pos=${m.pos}')

	m.destroy()
	arena_free(mut arena, &drv)
	eng.close()
}
