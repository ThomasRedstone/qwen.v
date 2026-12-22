// --serve-uds: the agentic harness transport.
//
// Unlike `--serve` (stdin token ids), this command listens on a Unix socket and
// speaks the NDJSON control protocol in harness/docs/PROTOCOL.md. The gateway
// sends `prompt_ids` from its exact BPE encoder; this side prefills, decodes,
// and hands ids to the UDS writer thread, which detokenizes and frames them.
//
// Prefix caching note: every request currently resets the recurrent state
// because the gateway sends the full rendered conversation. That is correct
// but forfeits cross-turn prefix reuse; see the TODO in run_uds_request.
module main

import os
import prefix
import uds

fn uds_elapsed_ms(t0 u64) int {
	return int((C.qw4_now_us() - t0) / 1000)
}

// FNV-1a over the request's system/tools span. Requests that share this shape
// can reuse each other's snapshots; a different shape (e.g. a summarization
// call with a shorter system prompt) must not evict the primary's snapshots.
fn request_shape(ids []u32, snap_at int) u32 {
	if snap_at <= 0 || snap_at > ids.len {
		return 0
	}
	return disk_prefix_hash(ids, snap_at)
}

// True when this request's system/tools span differs from the primary (slot 0)
// shape. When the primary shape is unknown (shape 0) nothing is gated.
fn shape_is_other(index prefix.Index, shape u32) bool {
	primary := index.slots[0]
	return primary.valid && primary.shape != 0 && shape != 0 && shape != primary.shape
}

// On a cold reset, log a decoded window around the first diverging token so a
// per-turn prompt change (e.g. Zed's dynamic context) is visible in the log.
fn mismatch_window(mut server uds.Server, cached []u32, fresh []u32, at int) string {
	width := 12
	lo := if at - width > 0 { at - width } else { 0 }
	hi_c := if at + width + 1 < cached.len { at + width + 1 } else { cached.len }
	hi_n := if at + width + 1 < fresh.len { at + width + 1 } else { fresh.len }
	mut c_text := server.decode_ids(cached[lo..hi_c]).replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	mut n_text := server.decode_ids(fresh[lo..hi_n]).replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	if c_text.len > 200 {
		c_text = c_text[..200] + '...'
	}
	if n_text.len > 200 {
		n_text = n_text[..200] + '...'
	}
	return ' mismatch@${at} cached[${lo}..${hi_c}]="${c_text}" new[${lo}..${hi_n}]="${n_text}"'
}

struct PrefillProgCtx {
mut:
	server &uds.Server
	req_id string
}

fn prefill_progress_cb(ctx voidptr, done int, total int) {
	mut c := unsafe { &PrefillProgCtx(ctx) }
	c.server.send_progress(c.req_id, done, total)
}

// Prefill in pf_b batches (only snapshot_at splits a prompt), emitting HUD
// progress at layer granularity from inside prefill_sub. `base` is where the
// cache resumed (tokens before it were skipped); `total` is the number of tokens
// actually being prefilled.
fn (mut m Model) prefill_with_progress(mut server uds.Server, req_id string, ids []u32,
	start_pos int, base int, total int, sample bool, temp f32) !u32 {
	m.prefill_prepare()!
	m.pf_stat_hc_us = 0
	m.pf_stat_attn_us = 0
	m.pf_stat_moe_us = 0
	m.pf_stat_ple_us = 0
	m.pf_stat_head_us = 0
	mut pctx := PrefillProgCtx{
		server: &server
		req_id: req_id
	}
	m.pf_prog_ctx = voidptr(&pctx)
	m.pf_prog_cb = prefill_progress_cb
	m.pf_prog_base = base
	m.pf_prog_total = total
	m.pf_prog_active = true
	cap := if m.pf_b_cur > 0 { m.pf_b_cur } else { pf_b }
	mut i := 0
	mut next := u32(0)
	for i < ids.len {
		if server.cancelled() {
			m.pf_prog_active = false
			m.prefill_release()
			return error('cancelled')
		}
		n := if ids.len - i < cap { ids.len - i } else { cap }
		is_final := sample && (i + n >= ids.len)
		next = m.prefill_sub(ids, i, n, start_pos + i, is_final, temp) or {
			m.pf_prog_active = false
			m.prefill_release()
			return err
		}
		i += n
	}
	m.pf_prog_active = false
	m.pos = start_pos + ids.len
	m.prefill_release()
	return next
}

fn (mut m Model) run_uds_request(mut server uds.Server, req uds.GenerateRequest) ! {
	if req.prompt_ids.len == 0 {
		server.send_error(req.req_id, 'unsupported',
			'prompt_ids required: start the gateway with QWEN4_TOKENIZER')
		return
	}

	// Resume as far into the prompt as the cache safely allows. Partial matches
	// restore the highest snapshot <= lcp; an exact continuation keeps the live
	// state and skips the cached prefix entirely.
	plan := m.prepare_prefix(req.prompt_ids)!
	shape := request_shape(req.prompt_ids, req.snapshot_at)
	m.prefix.req_shape = shape
	m.prefix.other_shape = shape_is_other(m.prefix.index, shape)
	hit_pct := int(f64(plan.hit) * 100.0 / f64(req.prompt_ids.len))
	mut diverge := ''
	mut mismatch := ''
	if plan.lcp < m.prefix.cached.len && plan.lcp < req.prompt_ids.len {
		diverge = ' diverge_at=${plan.lcp} cached_tok=${m.prefix.cached[plan.lcp]} new_tok=${req.prompt_ids[plan.lcp]}'
		if plan.reset {
			mismatch = mismatch_window(mut server, m.prefix.cached, req.prompt_ids, plan.lcp)
		}
	}
	println('prefix: prompt=${req.prompt_ids.len} cached=${m.prefix.cached.len} lcp=${plan.lcp} start=${plan.start} hit=${plan.hit}(${hit_pct}%) restored=${plan.restored} reset=${plan.reset} snap_at=${req.snapshot_at}${diverge}${mismatch}')
	C.qw4_flush_stdout()
	server.send_prefix(req.req_id, prefix_info(&m.prefix, plan, req.prompt_ids.len,
		req.snapshot_at, req.prompt_ids))

	mut next := u32(0)
	mut system_taken := false
	prompt_total := req.prompt_ids.len - plan.start
	if req.snapshot_at > plan.start && req.snapshot_at < req.prompt_ids.len {
		_ = m.prefill_with_progress(mut server, req.req_id,
			req.prompt_ids[plan.start..req.snapshot_at], m.pos, plan.start, prompt_total, false,
			f32(0))!
		if !prefix_snapshot_has(&m.prefix, req.snapshot_at, true, req.prompt_ids) {
			m.take_prefix_snapshot(req.snapshot_at, true, req.prompt_ids) or {
				println('prefix: system snapshot skipped: ${err}')
			}
		}
		system_taken = true
		next = m.prefill_with_progress(mut server, req.req_id, req.prompt_ids[req.snapshot_at..],
			m.pos, plan.start, prompt_total, true, f32(0))!
	} else {
		next = m.prefill_with_progress(mut server, req.req_id, req.prompt_ids[plan.start..], m.pos,
			plan.start, prompt_total, true, f32(0))!
	}
	if req.snapshot_at > 0 && req.snapshot_at == req.prompt_ids.len && !system_taken {
		if !prefix_snapshot_has(&m.prefix, req.snapshot_at, true, req.prompt_ids) {
			m.take_prefix_snapshot(req.snapshot_at, true, req.prompt_ids) or {
				println('prefix: system snapshot skipped: ${err}')
			}
		}
	}
	m.remember_prompt(req.prompt_ids)

	mut emitted := 0
	mut first := true
	mut completed := false
	t0 := C.qw4_now_us()
	for {
		if server.cancelled() {
			server.send_done(req.req_id, 'abort', emitted, req.prompt_ids.len, uds_elapsed_ms(t0))
			return
		}
		if next == gen_eos_token || next == gen_im_end_token {
			completed = true
			server.send_done(req.req_id, 'stop', emitted, req.prompt_ids.len, uds_elapsed_ms(t0))
			break
		}
		// The token was sampled but not forwarded yet; emit it, then forward it
		// only if generation continues. It is appended to cached_ids only after
		// forward_token() has actually consumed it.
		server.send_token(req.req_id, next, true, m.pos, if first { hit_pct } else { -1 })
		first = false
		emitted++
		if emitted >= req.max_tokens {
			completed = true
			server.send_done(req.req_id, 'length', emitted, req.prompt_ids.len, uds_elapsed_ms(t0))
			break
		}
		prev := next
		next = m.forward_token(prev, req.temperature)!
		m.remember_forwarded(prev)
	}

	if completed && m.pos > 0 {
		// Stop tokens and a max_tokens-truncated tail are deliberately not in
		// cached_ids, so the snapshot position matches m.pos exactly.
		if !prefix_snapshot_has(&m.prefix, m.pos, false, m.prefix.cached)
			&& !prefix_snapshot_has(&m.prefix, m.pos, true, m.prefix.cached) {
			m.take_prefix_snapshot(m.pos, false, m.prefix.cached) or {
				println('prefix: turn snapshot skipped: ${err}')
			}
		}
	}
	server.send_cache_state(cache_state(&m.prefix, '', true, '', 'auto', m.pos))
}

fn (mut m Model) handle_cache_command(mut server uds.Server, cmd uds.CacheCommand) {
	mut ok := true
	mut err_msg := ''
	if cmd.id != '' {
		match cmd.action {
			'load' {
				m.load_disk_snapshot(cmd.id) or {
					ok = false
					err_msg = err.str()
				}
			}
			'pin' {
				m.prefix.disk_pin(cmd.id, true) or {
					ok = false
					err_msg = err.str()
				}
			}
			'unpin' {
				m.prefix.disk_pin(cmd.id, false) or {
					ok = false
					err_msg = err.str()
				}
			}
			'drop' {
				m.prefix.disk_delete(cmd.id) or {
					ok = false
					err_msg = err.str()
				}
			}
			else {
				ok = false
				err_msg = 'unknown disk action ${cmd.action}'
			}
		}
		server.send_cache_state(cache_state(&m.prefix, cmd.cmd_id, ok, err_msg, cmd.action, m.pos))
		return
	}
	match cmd.action {
		'state' {}
		'snap' {
			m.cache_snapshot_current() or {
				ok = false
				err_msg = err.str()
			}
		}
		'load' {
			m.cache_load(cmd.slot) or {
				ok = false
				err_msg = err.str()
			}
		}
		'pin' {
			m.cache_pin(cmd.slot, true) or {
				ok = false
				err_msg = err.str()
			}
		}
		'unpin' {
			m.cache_pin(cmd.slot, false) or {
				ok = false
				err_msg = err.str()
			}
		}
		'drop' {
			m.cache_drop(cmd.slot) or {
				ok = false
				err_msg = err.str()
			}
		}
		'clear' {
			m.cache_clear_snapshots()
		}
		'purge' {
			m.prefix.disk_purge_unpinned()
		}
		'prune' {
			m.prefix.disk_enforce_ttl()
			m.prefix.disk_enforce_budget() or {
				ok = false
				err_msg = err.str()
			}
		}
		'policy' {
			m.prefix.apply_policy(cmd.budget_mb, cmd.ttl_h, cmd.high_water_pct) or {
				ok = false
				err_msg = err.str()
			}
		}
		else {
			ok = false
			err_msg = 'unknown cache action ${cmd.action}'
		}
	}
	server.send_cache_state(cache_state(&m.prefix, cmd.cmd_id, ok, err_msg, cmd.action, m.pos))
}

fn run_uds_session(core string, tokenizer_path string, threads int, socket_path string) {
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
	kv_label := if arena.plan.kv_q4 { 'Q4_0' } else { 'Q8_0' }
	println('arena: ctx=${arena.plan.ctx} kv=${kv_label} fixed=${arena.plan.fixed_mib:.1f} MiB')
	if arena.plan.ctx < 16384 {
		println('WARNING: ctx=${arena.plan.ctx} is small; agent prompts (Zed system+tools) often exceed it. Free VRAM and restart for 16k/32k.')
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
	m.route_enabled = true
	m.setup_pinning(core) or { println('pin setup: ${err}') }
	m.prefix.init(m.arena.plan.ctx, PrefixSizes{
		gdn:      u64(gdn_state_bytes)
		conv:     u64(conv_state_bytes)
		ple_conv: u64(ple_conv_bytes)
		idx_roll: idx_roll_bytes
		qsa_kv:   m.arena.plan.kv_bytes
		qsa_idx:  m.arena.plan.idx_k_bytes
	}) or {
		println('prefix cache init failed: ${err}')
		m.destroy()
		arena_free(mut arena, &drv)
		eng.close()
		exit(1)
	}
	init_kv_disk(mut m.prefix, 'qwen4-35b-a3b', 'Q3_K', m.arena.plan.ctx, core, has_engram)
	if os.getenv('QWEN4_PREFIX_SELFTEST') == '1' {
		run_prefix_selftest(mut m) or {
			println('PREFIX SELFTEST FAIL: ${err}')
			m.destroy()
			arena_free(mut arena, &drv)
			eng.close()
			exit(1)
		}
		m.destroy()
		arena_free(mut arena, &drv)
		eng.close()
		exit(0)
	}

	mut server := uds.new_server(uds.Config{
		socket_path:    socket_path
		tokenizer_path: tokenizer_path
		meta:           uds.Meta{
			model_id:       'qwen4-35b-a3b'
			quant:          quant_name
			max_ctx:        arena.plan.ctx
			engine_version: 'uds-0.1.0'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	}) or {
		println('uds init failed: ${err}')
		m.destroy()
		arena_free(mut arena, &drv)
		eng.close()
		exit(1)
	}
	println('READY uds=${socket_path} tokenizer=${tokenizer_path} engram=${has_engram}')
	C.qw4_flush_stdout()
	server.send_cache_state(cache_state(&m.prefix, '', true, '', 'state', m.pos))

	for {
		event := server.next_event() or { break }
		match event.kind {
			.request {
				req := event.req
				m.run_uds_request(mut server, req) or {
					// The live recurrent state is at an unknown position, but token-keyed
					// snapshots are still valid. Drop only cached_ids so a retry can restore
					// the best snapshot instead of cold-prefilling the whole conversation.
					m.prefix.cached.clear()
					if server.cancelled() {
						// Always emit a terminal frame so the gateway can release the
						// single engine slot only after the engine has unwound.
						server.send_done(req.req_id, 'abort', 0, req.prompt_ids.len, 0)
					} else {
						server.send_error(req.req_id, 'internal', err.str())
					}
				}
			}
			.command {
				m.handle_cache_command(mut server, event.cmd)
			}
		}
	}

	server.stop()
	m.destroy()
	arena_free(mut arena, &drv)
	eng.close()
}

// GGUF prefill is one token at a time, so report progress in small batches.
// The .q4e path emits layer-granularity progress from prefill_sub while still
// using full pf_b (2048) chunks.
const gguf_pf_progress = 16

// Forward prompt tokens while emitting `progress` frames for the HUD. `base` is
// the prompt position the request resumed at; `total` is the number of tokens
// this request actually prefills.
fn (mut rt GgufRuntime) prefill_ids_with_progress(mut server uds.Server, req_id string,
	ids []u32, base int, total int, sample_last bool) !u32 {
	mut last := u32(0)
	mut i := 0
	for i < ids.len {
		if server.cancelled() {
			return error('cancelled')
		}
		n := if ids.len - i < gguf_pf_progress { ids.len - i } else { gguf_pf_progress }
		for j in 0 .. n {
			last = rt.forward_token(ids[i + j], f32(0), sample_last && (i + j == ids.len - 1))!
		}
		i += n
		if total > 0 {
			server.send_progress(req_id, rt.pos - base, total)
		}
	}
	return last
}

// GGUF arm of `--serve-uds`: same NDJSON protocol, but the forward path is the
// IQ3_XXS GGUF runtime (`gguf_runtime_open` / `forward_token`). The engine is
// chosen by the artifact extension, so the HUD and `run-local.sh` select it just
// by pointing `QWEN4_CORE` at a `.gguf`. Reuses `PrefixCache` across requests:
// the longest cached prefix is restored instead of re-prefilled.
fn run_uds_gguf_request(mut server uds.Server, mut rt GgufRuntime, req uds.GenerateRequest) {
	if req.prompt_ids.len == 0 {
		server.send_error(req.req_id, 'unsupported',
			'prompt_ids required: start the gateway with QWEN4_TOKENIZER')
		return
	}
	plan := rt.prepare_prefix(req.prompt_ids) or {
		rt.prefix.cached.clear()
		server.send_error(req.req_id, 'internal', err.str())
		return
	}
	t0 := C.qw4_now_us()
	prompt_len := req.prompt_ids.len
	shape := request_shape(req.prompt_ids, req.snapshot_at)
	rt.prefix.req_shape = shape
	rt.prefix.other_shape = shape_is_other(rt.prefix.index, shape)
	hit_pct := if prompt_len > 0 { plan.hit * 100 / prompt_len } else { 0 }
	mut diverge := ''
	mut mismatch := ''
	if plan.lcp < rt.prefix.cached.len && plan.lcp < prompt_len {
		diverge = ' diverge_at=${plan.lcp} cached_tok=${rt.prefix.cached[plan.lcp]} new_tok=${req.prompt_ids[plan.lcp]}'
		if plan.reset {
			mismatch = mismatch_window(mut server, rt.prefix.cached, req.prompt_ids, plan.lcp)
		}
	}
	println('prefix: prompt=${prompt_len} cached=${rt.prefix.cached.len} lcp=${plan.lcp} start=${plan.start} hit=${plan.hit}(${hit_pct}%) restored=${plan.restored} reset=${plan.reset} snap_at=${req.snapshot_at}${diverge}${mismatch}')
	C.qw4_flush_stdout()
	server.send_prefix(req.req_id, prefix_info(&rt.prefix, plan, prompt_len, req.snapshot_at,
		req.prompt_ids))

	mut next := u32(0)
	mut system_taken := false
	prompt_total := prompt_len - plan.start
	if req.snapshot_at > plan.start && req.snapshot_at < prompt_len {
		_ = rt.prefill_ids_with_progress(mut server, req.req_id,
			req.prompt_ids[plan.start..req.snapshot_at], plan.start, prompt_total, false) or {
			// The live state is at an unknown position; keep token snapshots so
			// the next attempt can restore the best one.
			rt.prefix.cached.clear()
			if server.cancelled() {
				server.send_done(req.req_id, 'abort', 0, prompt_len, 0)
			} else {
				server.send_error(req.req_id, 'internal', err.str())
			}
			return
		}
		if !prefix_snapshot_has(&rt.prefix, req.snapshot_at, true, req.prompt_ids) {
			rt.take_prefix_snapshot(req.snapshot_at, true, req.prompt_ids) or {
				println('prefix: system snapshot skipped: ${err}')
			}
		}
		system_taken = true
		next = rt.prefill_ids_with_progress(mut server, req.req_id, req.prompt_ids[req.snapshot_at..],
			plan.start, prompt_total, true) or {
			// The live state is at an unknown position; keep token snapshots so
			// the next attempt can restore the best one.
			rt.prefix.cached.clear()
			if server.cancelled() {
				server.send_done(req.req_id, 'abort', 0, prompt_len, 0)
			} else {
				server.send_error(req.req_id, 'internal', err.str())
			}
			return
		}
	} else {
		next = rt.prefill_ids_with_progress(mut server, req.req_id, req.prompt_ids[plan.start..],
			plan.start, prompt_total, true) or {
			// The live state is at an unknown position; keep token snapshots so
			// the next attempt can restore the best one.
			rt.prefix.cached.clear()
			if server.cancelled() {
				server.send_done(req.req_id, 'abort', 0, prompt_len, 0)
			} else {
				server.send_error(req.req_id, 'internal', err.str())
			}
			return
		}
	}
	if req.snapshot_at > 0 && req.snapshot_at == prompt_len && !system_taken {
		if !prefix_snapshot_has(&rt.prefix, req.snapshot_at, true, req.prompt_ids) {
			rt.take_prefix_snapshot(req.snapshot_at, true, req.prompt_ids) or {
				println('prefix: system snapshot skipped: ${err}')
			}
		}
	}
	rt.remember_prompt(req.prompt_ids)
	server.send_progress(req.req_id, prompt_len, prompt_len)

	mut emitted := 0
	mut completed := false
	mut first := true
	for {
		if server.cancelled() {
			server.send_done(req.req_id, 'abort', emitted, prompt_len, uds_elapsed_ms(t0))
			return
		}
		if next == gen_eos_token || next == gen_im_end_token {
			completed = true
			server.send_done(req.req_id, 'stop', emitted, prompt_len, uds_elapsed_ms(t0))
			break
		}
		server.send_token(req.req_id, next, true, rt.pos, if first { hit_pct } else { -1 })
		first = false
		emitted++
		if emitted >= req.max_tokens {
			completed = true
			server.send_done(req.req_id, 'length', emitted, prompt_len, uds_elapsed_ms(t0))
			break
		}
		prev := next
		next = rt.forward_token(prev, req.temperature, true) or {
			rt.prefix.cached.clear()
			server.send_error(req.req_id, 'internal', err.str())
			break
		}
		rt.remember_forwarded(prev)
	}
	if completed && rt.pos > 0 {
		if !prefix_snapshot_has(&rt.prefix, rt.pos, false, rt.prefix.cached)
			&& !prefix_snapshot_has(&rt.prefix, rt.pos, true, rt.prefix.cached) {
			rt.take_prefix_snapshot(rt.pos, false, rt.prefix.cached) or {}
		}
	}
	server.send_cache_state(cache_state(&rt.prefix, '', true, '', 'auto', rt.pos))
}

fn (mut rt GgufRuntime) handle_cache_command(mut server uds.Server, cmd uds.CacheCommand) {
	mut ok := true
	mut err_msg := ''
	if cmd.id != '' {
		match cmd.action {
			'load' {
				rt.load_disk_snapshot(cmd.id) or {
					ok = false
					err_msg = err.str()
				}
			}
			'pin' {
				rt.prefix.disk_pin(cmd.id, true) or {
					ok = false
					err_msg = err.str()
				}
			}
			'unpin' {
				rt.prefix.disk_pin(cmd.id, false) or {
					ok = false
					err_msg = err.str()
				}
			}
			'drop' {
				rt.prefix.disk_delete(cmd.id) or {
					ok = false
					err_msg = err.str()
				}
			}
			else {
				ok = false
				err_msg = 'unknown disk action ${cmd.action}'
			}
		}
		server.send_cache_state(cache_state(&rt.prefix, cmd.cmd_id, ok, err_msg, cmd.action, rt.pos))
		return
	}
	match cmd.action {
		'state' {}
		'snap' {
			rt.cache_snapshot_current() or {
				ok = false
				err_msg = err.str()
			}
		}
		'load' {
			rt.cache_load(cmd.slot) or {
				ok = false
				err_msg = err.str()
			}
		}
		'pin' {
			rt.cache_pin(cmd.slot, true) or {
				ok = false
				err_msg = err.str()
			}
		}
		'unpin' {
			rt.cache_pin(cmd.slot, false) or {
				ok = false
				err_msg = err.str()
			}
		}
		'drop' {
			rt.cache_drop(cmd.slot) or {
				ok = false
				err_msg = err.str()
			}
		}
		'clear' {
			rt.cache_clear_snapshots()
		}
		'purge' {
			rt.prefix.disk_purge_unpinned()
		}
		'prune' {
			rt.prefix.disk_enforce_ttl()
			rt.prefix.disk_enforce_budget() or {
				ok = false
				err_msg = err.str()
			}
		}
		'policy' {
			rt.prefix.apply_policy(cmd.budget_mb, cmd.ttl_h, cmd.high_water_pct) or {
				ok = false
				err_msg = err.str()
			}
		}
		else {
			ok = false
			err_msg = 'unknown cache action ${cmd.action}'
		}
	}
	server.send_cache_state(cache_state(&rt.prefix, cmd.cmd_id, ok, err_msg, cmd.action, rt.pos))
}

fn run_uds_gguf_session(core string, tokenizer_path string, threads int, socket_path string) {
	println('artifact: GGUF ${core} threads=${threads}')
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
	// Engram: QWEN4_ENGRAM, else a sibling `qwen4_engram.bin`, else none.
	mut engram := os.getenv_opt('QWEN4_ENGRAM') or { '' }
	if engram == '' {
		sib := os.join_path(os.dir(core), 'qwen4_engram.bin')
		if os.exists(sib) {
			engram = sib
		}
	}
	if engram == '' {
		engram = '-'
	}
	// `QWEN4_CTX` is an override; unset means "use the VRAM-aware plan"
	// (`gguf_plan_arena`, the same 4096→32768 ladder as the .q4e arena).
	ctx_env := os.getenv_opt('QWEN4_CTX') or { '' }
	ctx_override := ctx_env.int()
	mut rt := gguf_runtime_open(mut drv, kt, core, engram, threads, ctx_override, default_pin_mb, '') or {
		println('runtime init failed: ${err}')
		exit(1)
	}
	ctx_source := if ctx_override > 0 { 'QWEN4_CTX=${ctx_override}' } else { 'auto' }
	println('arena: ctx=${rt.ctx_cap} kv=Q8_0 source=${ctx_source}')
	println('engine: quant=IQ3_XXS pin=${rt.moe.pin_count} engram=${engram != '-'}')
	if rt.ctx_cap < 16384 {
		println('WARNING: ctx=${rt.ctx_cap} is small; agent prompts (Zed system+tools) often exceed it. Free VRAM for a larger auto context, or set QWEN4_CTX.')
	}
	rt.prefix.init(rt.ctx_cap, gguf_prefix_sizes(rt)) or {
		println('prefix cache init failed: ${err}')
		exit(1)
	}
	init_kv_disk(mut rt.prefix, 'qwen4-35b-a3b-iq3_xxs', 'IQ3_XXS', rt.ctx_cap, core, engram != '-')
	mut server := uds.new_server(uds.Config{
		socket_path:    socket_path
		tokenizer_path: tokenizer_path
		meta:           uds.Meta{
			model_id:       'qwen4-35b-a3b-iq3_xxs'
			quant:          'IQ3_XXS'
			max_ctx:        rt.ctx_cap
			engine_version: 'uds-gguf-0.1.0'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	}) or {
		println('uds init failed: ${err}')
		exit(1)
	}
	println('READY uds=${socket_path} tokenizer=${tokenizer_path} engram=${engram != '-'}')
	C.qw4_flush_stdout()
	server.send_cache_state(cache_state(&rt.prefix, '', true, '', 'state', rt.pos))
	for {
		event := server.next_event() or { break }
		match event.kind {
			.request {
				run_uds_gguf_request(mut server, mut rt, event.req)
			}
			.command {
				rt.handle_cache_command(mut server, event.cmd)
			}
		}
	}
	rt.prefix.free()
	server.stop()
}

// --uds-echo [socket] [tokenizer.bin]
//
// CUDA-free protocol smoke test: answers every generate with the token ids for
// "Hello, world!" so the Bun side can verify framing and detokenization
// end-to-end without loading weights.
pub fn cmd_uds_echo(rest []string) {
	socket_path := if rest.len > 0 && rest[0] != '' { rest[0] } else { '/tmp/qwen4-uds-echo.sock' }
	tokenizer := if rest.len > 1 && rest[1] != '' { rest[1] } else { 'build/tokenizer.bin' }
	mut server := uds.new_server(uds.Config{
		socket_path:    socket_path
		tokenizer_path: tokenizer
		meta:           uds.Meta{
			model_id:       'qwen4-echo'
			quant:          'none'
			max_ctx:        max_ctx
			engine_version: 'echo'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	}) or {
		println('uds echo: ${err}')
		exit(1)
	}
	println('READY echo uds=${socket_path}')
	C.qw4_flush_stdout()
	for {
		req := server.next_request() or { break }
		// [9419, 11, 1814, 0] == "Hello, world!" in this tokenizer.
		server.send_token(req.req_id, 9419, true, req.prompt_ids.len, -1)
		server.send_token(req.req_id, 11, true, req.prompt_ids.len + 1, -1)
		server.send_token(req.req_id, 1814, true, req.prompt_ids.len + 2, -1)
		server.send_token(req.req_id, 0, true, req.prompt_ids.len + 3, -1)
		server.send_done(req.req_id, 'stop', 4, req.prompt_ids.len, 1)
	}
	server.stop()
}

// --serve-uds [core] [tokenizer.bin] [threads] [socket]
pub fn cmd_serve_uds(rest []string) {
	core := if rest.len > 0 && rest[0] != '' { rest[0] } else { 'build/full/qwen4_core.q4e' }
	tokenizer := if rest.len > 1 && rest[1] != '' { rest[1] } else { 'build/tokenizer.bin' }
	threads := if rest.len > 2 { rest[2].int() } else { expert_threads() }
	socket_path := if rest.len > 3 && rest[3] != '' {
		rest[3]
	} else {
		os.getenv_opt('QWEN4_ENGINE_SOCKET') or { '/tmp/engine.sock' }
	}
	if core.to_lower().ends_with('.gguf') {
		run_uds_gguf_session(core, tokenizer, threads, socket_path)
	} else {
		run_uds_session(core, tokenizer, threads, socket_path)
	}
}
