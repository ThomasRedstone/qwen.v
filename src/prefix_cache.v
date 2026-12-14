// Prefix reuse for the agentic harness.
//
// A request re-sends the whole rendered conversation, but the engine can skip
// the stable prefix if it restores the recurrent state that corresponds to it.
// QSA KV/indexer entries before the resume point stay valid and are overwritten
// from the resume point; GDN recurrent/conv, PLE conv and the indexer rolling
// sums cannot be reconstructed, so they are snapshotted.
//
// Snapshot buffers are allocated with libc malloc, deliberately outside V's
// GC-scanned heap. `prefix.Index` reserves slot 0 for the system/tools prefix
// and uses the remaining slots as a ring of completed-turn snapshots.
module main

import math
import os
import prefix
import uds

fn C.malloc(n u64) voidptr
fn C.free(p voidptr)

const idx_roll_bytes = u64(n_blocks * qsa_per_block) * u64(indexer_head_dim) * 4

// Snapshot region sizes. `.q4e` always uses the full 30-GDN/10-QSA dims; the GGUF
// runtime passes sizes derived from its actual layer counts so synthetic 2–3 layer
// test models never copy past their VRAM allocations.
//
// `qsa_kv`/`qsa_idx` are the positional QSA K/V and indexer-K caches. They are
// included so a snapshot is self-contained: a short unrelated request can run in
// between and overwrite the live KV, and restoring the conversation's snapshot
// (matched by its stored token prefix) still reproduces the exact state.
pub struct PrefixSizes {
pub mut:
	gdn      u64 // GDN recurrent S
	conv     u64 // GDN conv ring
	ple_conv u64 // PLE conv state
	idx_roll u64 // QSA indexer rolling sums
	qsa_kv   u64 // positional QSA K/V (both halves, or contiguous K|V)
	qsa_idx  u64 // positional QSA indexer-K groups
}

fn snapshot_region_bytes(s PrefixSizes) u64 {
	return s.gdn + s.conv + s.ple_conv + s.idx_roll + s.qsa_kv + s.qsa_idx
}

struct PrefixSnapshot {
mut:
	gdn      voidptr
	gdn_conv voidptr
	ple_conv voidptr
	idx_roll voidptr
	qsa_kv   voidptr
	qsa_idx  voidptr
	pos      int
	last_tok u32
	tok_hist [8]u32
	rng      [4]u64
	// Token prefix this snapshot's state corresponds to. Restoring it is only
	// valid when the new prompt starts with the same ids; storing the ids lets an
	// unrelated (e.g. title-generation) request coexist with a long conversation.
	tokens   []u32
	valid    bool
	alloc    bool
	// C2 dynamic-cache state at this token position (host-resident; the VRAM
	// slot contents are reconstructed on restore from dyn_slot_exp). Pin slots
	// are global (0..dyn_max_slots), so this is a flat slot -> expert map.
	dyn_ok       bool
	dyn_tick     u32
	dyn_freq     [n_layers][n_experts]u32
	dyn_last     [n_layers][n_experts]u32
	dyn_win      [dyn_w][n_layers][top_k]i16
	dyn_slot_exp [dyn_max_slots]i16
	// Prefill warm-burst counters: a restored session must fire its next burst
	// with exactly the counts an organic run would have accumulated.
	dyn_warmc    [n_layers][n_experts]u32
	dyn_warm_tok int
}

pub struct PrefixCache {
pub mut:
	enabled bool
	sizes   PrefixSizes
	index   prefix.Index
	cached  []u32
	snaps   [prefix.max_snapshots]PrefixSnapshot
	// Skip snapshots below this many tokens so tiny auxiliary requests (e.g.
	// thread titles) don't churn the two RAM slots or write junk .qkv files.
	min_snap_tokens int
	// Per-request system/tools shape and whether it differs from the primary
	// (slot 0) shape. Other-shape requests still prefill but must not snapshot a
	// turn: their KV state belongs to a different prompt, and capturing it would
	// evict the main conversation's turn snapshot and write a junk .qkv.
	req_shape   u32
	other_shape bool
	// Disk warm tier (see kv_disk.v).
	disk_dir             string
	disk_fp              string
	disk_budget          u64
	disk_ttl             i64 // seconds; <= 0 disables TTL reaping
	disk_high_water_pct  int // evict above this fraction of budget (default 90)
	disk_low_water_pct   int // evict down to this fraction (default 80)
	disk_enabled         bool
	disk_entries         []DiskEntry
	disk_bytes           u64
}

struct PrefixPlan {
mut:
	start    int
	hit      int
	// Longest common prefix of the new prompt and the cached token stream.
	// `start` may be lower when only an older snapshot survived; `lcp` is where
	// the token streams actually diverge, which is what a cache miss needs to
	// diagnose.
	lcp      int
	restored bool
	reset    bool
	// Match tier: 'exact' | 'ram' | 'disk' | 'cold'.
	source   string
}

/// Structured version of the `prefix:` log line, sent to the gateway before
/// prefill so the HUD can show hit/reset state and resident snapshots.
fn prefix_info(c &PrefixCache, plan PrefixPlan, prompt_len int, snap_at int,
	new_ids []u32) uds.PrefixInfo {
	mut snaps := [2]uds.SnapInfo{}
	mut count := 0
	for i in 0 .. prefix.max_snapshots {
		if c.index.slots[i].valid && c.snaps[i].valid {
			snaps[count] = uds.SnapInfo{
				slot:   i
				pos:    c.index.slots[i].pos
				system: c.index.slots[i].system
				pinned: c.index.slots[i].pinned
				bytes:  snapshot_region_bytes(c.sizes)
			}
			count++
		}
	}
	diverge := plan.lcp < c.cached.len && plan.lcp < prompt_len
	return uds.PrefixInfo{
		prompt:         prompt_len
		cached:         c.cached.len
		lcp:            plan.lcp
		start:          plan.start
		hit:            plan.hit
		restored:       plan.restored
		reset:          plan.reset
		snap_at:        snap_at
		diverge:        diverge
		diverge_at:     if diverge { plan.lcp } else { 0 }
		cached_tok:     if diverge { c.cached[plan.lcp] } else { u32(0) }
		new_tok:        if diverge { new_ids[plan.lcp] } else { u32(0) }
		snapshot_bytes: snapshot_region_bytes(c.sizes)
		snapshots:      snaps
		snapshot_count: count
		slot_count:     prefix.max_snapshots
		budget_bytes:   snapshot_region_bytes(c.sizes) * u64(prefix.max_snapshots)
		source:         plan.source
	}
}

/// State reported by the HUD cache control plane after a command (or after an
/// automatic turn capture). `live_pos` is the model position, `cached` the
/// token-keyed live prefix length.
pub fn cache_state(c &PrefixCache, cmd_id string, ok bool, err_msg string, action string,
	live_pos int) uds.CacheState {
	mut snaps := [2]uds.SnapInfo{}
	mut count := 0
	for i in 0 .. prefix.max_snapshots {
		if c.index.slots[i].valid && c.snaps[i].valid {
			snaps[count] = uds.SnapInfo{
				slot:   i
				pos:    c.index.slots[i].pos
				system: c.index.slots[i].system
				pinned: c.index.slots[i].pinned
				bytes:  snapshot_region_bytes(c.sizes)
			}
			count++
		}
	}
	mut disk := [64]uds.DiskSnapInfo{}
	mut dcount := 0
	if c.disk_enabled {
		for e in c.disk_entries {
			if dcount >= 64 {
				break
			}
			disk[dcount] = uds.DiskSnapInfo{
				id:      e.id
				pos:     e.pos
				system:  e.system
				pinned:  e.pinned
				bytes:   e.bytes
				created: e.created
				mtime:   e.mtime
				tokens:  e.tokens.len
			}
			dcount++
		}
	}
	return uds.CacheState{
		cmd_id:            cmd_id
		ok:                ok
		error:             err_msg
		action:            action
		snapshots:         snaps
		snapshot_count:    count
		slot_count:        prefix.max_snapshots
		budget_bytes:      snapshot_region_bytes(c.sizes) * u64(prefix.max_snapshots)
		live_pos:          live_pos
		cached:            c.cached.len
		disk_snapshots:      disk
		disk_count:          dcount
		disk_bytes:          c.disk_bytes
		disk_budget_bytes:   c.disk_budget
		disk_ttl_secs:       c.disk_ttl
		disk_high_water_pct: c.disk_high_water_pct
		disk_low_water_pct:  c.disk_low_water_pct
		disk_dir:            c.disk_dir
	}
}

fn (mut c PrefixCache) init(capacity int, sizes PrefixSizes) ! {
	if c.enabled {
		return
	}
	c.sizes = sizes
	c.cached = []u32{cap: capacity}
	c.min_snap_tokens = (os.getenv_opt('QWEN4_KV_MIN_SNAP_TOKENS') or { '2048' }).int()
	if c.min_snap_tokens < 0 {
		c.min_snap_tokens = 0
	}
	c.enabled = true
	total := snapshot_region_bytes(sizes)
	println('prefix cache: lazy ${prefix.max_snapshots} slots, up to ${total * u64(prefix.max_snapshots) / 1048576} MiB')
}

fn (mut c PrefixCache) ensure_slot(slot int) ! {
	if slot < 0 || slot >= prefix.max_snapshots {
		return error('prefix snapshot slot ${slot} out of range')
	}
	mut s := &c.snaps[slot]
	if s.alloc {
		return
	}
	if c.sizes.gdn > 0 {
		s.gdn = C.malloc(c.sizes.gdn)
	}
	if c.sizes.conv > 0 {
		s.gdn_conv = C.malloc(c.sizes.conv)
	}
	if c.sizes.ple_conv > 0 {
		s.ple_conv = C.malloc(c.sizes.ple_conv)
	}
	if c.sizes.idx_roll > 0 {
		s.idx_roll = C.malloc(c.sizes.idx_roll)
	}
	if c.sizes.qsa_kv > 0 {
		s.qsa_kv = C.malloc(c.sizes.qsa_kv)
	}
	if c.sizes.qsa_idx > 0 {
		s.qsa_idx = C.malloc(c.sizes.qsa_idx)
	}
	if (c.sizes.gdn > 0 && s.gdn == voidptr(0)) || (c.sizes.conv > 0 && s.gdn_conv == voidptr(0))
		|| (c.sizes.ple_conv > 0 && s.ple_conv == voidptr(0))
		|| (c.sizes.idx_roll > 0 && s.idx_roll == voidptr(0))
		|| (c.sizes.qsa_kv > 0 && s.qsa_kv == voidptr(0))
		|| (c.sizes.qsa_idx > 0 && s.qsa_idx == voidptr(0)) {
		c.release_slot(slot)
		total := snapshot_region_bytes(c.sizes)
		return error('prefix snapshot slot ${slot} allocation failed (${total} B)')
	}
	s.alloc = true
}

fn (mut c PrefixCache) release_slot(slot int) {
	mut s := &c.snaps[slot]
	if s.gdn != voidptr(0) {
		C.free(s.gdn)
		s.gdn = voidptr(0)
	}
	if s.gdn_conv != voidptr(0) {
		C.free(s.gdn_conv)
		s.gdn_conv = voidptr(0)
	}
	if s.ple_conv != voidptr(0) {
		C.free(s.ple_conv)
		s.ple_conv = voidptr(0)
	}
	if s.idx_roll != voidptr(0) {
		C.free(s.idx_roll)
		s.idx_roll = voidptr(0)
	}
	if s.qsa_kv != voidptr(0) {
		C.free(s.qsa_kv)
		s.qsa_kv = voidptr(0)
	}
	if s.qsa_idx != voidptr(0) {
		C.free(s.qsa_idx)
		s.qsa_idx = voidptr(0)
	}
	s.valid = false
	s.alloc = false
	s.pos = 0
	s.tokens.clear()
}

fn (mut c PrefixCache) free() {
	for i in 0 .. prefix.max_snapshots {
		c.release_slot(i)
	}
	c.index.clear()
	c.cached = []u32{}
	c.enabled = false
}

// Copy the recurrent regions and the positional QSA KV/indexer cache
// device->host (snapshot) or host->device (restore). The caller supplies the
// device base pointers; sizes come from `c.sizes`. `qsa_k`/`qsa_v` are two
// separate buffers for GGUF; `.q4e` passes `qsa_v == 0` and a contiguous
// K|V-per-layer region. Syncs the compute stream so a snapshot sees completed
// kernels and a restore is visible to the next kernel.
fn (mut c PrefixCache) save_regions(slot int, drv &CudaDriver, gdn u64, conv u64, ple u64,
	idx u64, qsa_k u64, qsa_v u64, qsa_idx u64, stream voidptr) ! {
	s := &c.snaps[slot]
	drv.stream_sync(stream)!
	if c.sizes.gdn > 0 {
		drv.memcpy_dtoh(s.gdn, gdn, c.sizes.gdn)!
	}
	if c.sizes.conv > 0 {
		drv.memcpy_dtoh(s.gdn_conv, conv, c.sizes.conv)!
	}
	if c.sizes.ple_conv > 0 {
		drv.memcpy_dtoh(s.ple_conv, ple, c.sizes.ple_conv)!
	}
	if c.sizes.idx_roll > 0 {
		drv.memcpy_dtoh(s.idx_roll, idx, c.sizes.idx_roll)!
	}
	if c.sizes.qsa_kv > 0 {
		if qsa_v != 0 {
			half := c.sizes.qsa_kv / 2
			drv.memcpy_dtoh(s.qsa_kv, qsa_k, half)!
			drv.memcpy_dtoh(voidptr(u64(s.qsa_kv) + half), qsa_v, half)!
		} else {
			drv.memcpy_dtoh(s.qsa_kv, qsa_k, c.sizes.qsa_kv)!
		}
	}
	if c.sizes.qsa_idx > 0 {
		drv.memcpy_dtoh(s.qsa_idx, qsa_idx, c.sizes.qsa_idx)!
	}
}

fn (mut c PrefixCache) load_regions(slot int, drv &CudaDriver, gdn u64, conv u64, ple u64,
	idx u64, qsa_k u64, qsa_v u64, qsa_idx u64, stream voidptr) ! {
	s := &c.snaps[slot]
	if c.sizes.gdn > 0 {
		drv.memcpy_htod_async(gdn, s.gdn, c.sizes.gdn, stream)!
	}
	if c.sizes.conv > 0 {
		drv.memcpy_htod_async(conv, s.gdn_conv, c.sizes.conv, stream)!
	}
	if c.sizes.ple_conv > 0 {
		drv.memcpy_htod_async(ple, s.ple_conv, c.sizes.ple_conv, stream)!
	}
	if c.sizes.idx_roll > 0 {
		drv.memcpy_htod_async(idx, s.idx_roll, c.sizes.idx_roll, stream)!
	}
	if c.sizes.qsa_kv > 0 {
		if qsa_v != 0 {
			half := c.sizes.qsa_kv / 2
			drv.memcpy_htod_async(qsa_k, s.qsa_kv, half, stream)!
			drv.memcpy_htod_async(qsa_v, voidptr(u64(s.qsa_kv) + half), half, stream)!
		} else {
			drv.memcpy_htod_async(qsa_k, s.qsa_kv, c.sizes.qsa_kv, stream)!
		}
	}
	if c.sizes.qsa_idx > 0 {
		drv.memcpy_htod_async(qsa_idx, s.qsa_idx, c.sizes.qsa_idx, stream)!
	}
	drv.stream_sync(stream)!
}

fn (mut m Model) clear_prefix_cache() {
	m.prefix.index.clear()
	m.prefix.cached.clear()
	for i in 0 .. prefix.max_snapshots {
		mut s := &m.prefix.snaps[i]
		s.valid = false
		s.tokens.clear()
	}
}

/// Capture the current live token sequence (idle only). Manual capture bypasses
/// the tiny-request threshold so an explicit SAVE always produces a snapshot.
fn (mut m Model) cache_snapshot_current() ! {
	if m.prefix.cached.len == 0 || m.pos != m.prefix.cached.len {
		return error('no live prefix to snapshot (pos=${m.pos}, cached=${m.prefix.cached.len})')
	}
	if prefix_snapshot_has(&m.prefix, m.pos, false, m.prefix.cached) {
		return
	}
	m.take_prefix_snapshot_manual(m.pos, false, m.prefix.cached)!
}

/// Restore a snapshot into live state and make its token prefix the live cache.
fn (mut m Model) cache_load(slot int) ! {
	if slot < 0 || slot >= prefix.max_snapshots || !m.prefix.snaps[slot].valid {
		return error('invalid snapshot slot ${slot}')
	}
	m.restore_prefix_snapshot(slot)!
	snap := &m.prefix.snaps[slot]
	m.prefix.cached.clear()
	m.prefix.cached << snap.tokens[0..snap.pos]
}

fn (mut m Model) cache_pin(slot int, pinned bool) ! {
	if !m.prefix.index.pin(slot, pinned) {
		return error('invalid snapshot slot ${slot}')
	}
}

fn (mut m Model) cache_drop(slot int) ! {
	if slot < 0 || slot >= prefix.max_snapshots || !m.prefix.index.slots[slot].valid {
		return error('invalid snapshot slot ${slot}')
	}
	m.prefix.release_slot(slot)
	m.prefix.index.drop(slot)
}

fn (mut m Model) cache_clear_snapshots() {
	for i in 0 .. prefix.max_snapshots {
		m.prefix.release_slot(i)
	}
	m.prefix.index.clear()
}

// A snapshot is usable only when the new prompt starts with the exact ids it
// was captured from. Snapshots from unrelated requests stay allocated so a
// later request from that conversation can restore them.
fn prefix_snapshot_matches(c &PrefixCache, i int, new_ids []u32) bool {
	if !c.index.slots[i].valid || !c.snaps[i].valid {
		return false
	}
	pos := c.index.slots[i].pos
	if pos <= 0 || c.snaps[i].tokens.len < pos {
		return false
	}
	return prefix.common_prefix(new_ids, c.snaps[i].tokens) >= pos
}

/// Highest snapshot whose stored token prefix matches `new_ids` and leaves at
/// least one token to prefill (`pos <= limit`).
fn best_matching_snapshot(c &PrefixCache, new_ids []u32, limit int) ?int {
	mut best_pos := -1
	mut best_slot := -1
	for i in 0 .. prefix.max_snapshots {
		if !prefix_snapshot_matches(c, i, new_ids) {
			continue
		}
		pos := c.index.slots[i].pos
		if pos > limit {
			continue
		}
		if pos > best_pos {
			best_pos = pos
			best_slot = i
		}
	}
	if best_slot < 0 {
		return none
	}
	return best_slot
}

/// True when a snapshot at `pos` already holds the same token prefix.
fn prefix_snapshot_has(c &PrefixCache, pos int, system bool, tokens []u32) bool {
	for i in 0 .. prefix.max_snapshots {
		if c.index.slots[i].valid && c.snaps[i].valid && c.index.slots[i].pos == pos
			&& c.index.slots[i].system == system && c.snaps[i].tokens.len >= pos
			&& prefix.common_prefix(tokens, c.snaps[i].tokens) >= pos {
			return true
		}
	}
	return false
}

// Automatic capture: skip tiny requests so auxiliary calls don't churn slots.
fn (mut m Model) take_prefix_snapshot(pos int, system bool, tokens []u32) ! {
	m.take_prefix_snapshot_internal(pos, system, tokens, false)!
}

// Explicit capture (HUD SAVE SNAPSHOT): always honor the request.
fn (mut m Model) take_prefix_snapshot_manual(pos int, system bool, tokens []u32) ! {
	m.take_prefix_snapshot_internal(pos, system, tokens, true)!
}

/// Capture every recurrent byte that cannot be reconstructed by re-prefilling.
fn (mut m Model) take_prefix_snapshot_internal(pos int, system bool, tokens []u32, force bool) ! {
	if !m.prefix.enabled || pos <= 0 || pos > m.arena.plan.ctx {
		return
	}
	if !force && !system && m.prefix.other_shape {
		return
	}
	if !force && m.prefix.min_snap_tokens > 0 && pos < m.prefix.min_snap_tokens {
		return
	}
	if tokens.len < pos {
		return
	}
	if m.ple_pending {
		return error('cannot snapshot with a pending engram prefetch')
	}
	slot := m.prefix.index.add(pos, system, m.prefix.req_shape)
	if slot < 0 {
		// Keeping a longer turn snapshot saves more future prefill.
		return
	}
	m.prefix.ensure_slot(slot)!
	if !m.prefix.snaps[slot].alloc {
		return error('prefix snapshot buffers are not allocated')
	}
	gdn := m.arena.d_gdn_state
	conv := m.arena.d_gdn_conv
	ple := m.arena.d_ple_conv
	idx := m.arena.scratch.idx_roll_sum
	drv := m.drv
	stream := m.compute
	m.prefix.save_regions(slot, drv, gdn, conv, ple, idx, m.arena.d_qsa_kv, u64(0),
		m.arena.d_qsa_idx_k, stream)!
	mut snap := &m.prefix.snaps[slot]
	snap.pos = pos
	snap.last_tok = m.last_tok
	snap.tok_hist = m.tok_hist
	snap.rng = m.rng
	snap.tokens = tokens[0..pos].clone()
	snap.valid = true
	// Dynamic pin state: flush in-flight swaps first so VRAM matches slot map.
	m.dyn_commit()!
	if m.dyn_on {
		snap.dyn_ok = true
		snap.dyn_tick = m.dyn_tick
		snap.dyn_freq = m.dyn_freq
		snap.dyn_last = m.dyn_last
		snap.dyn_win = m.dyn_win
		snap.dyn_slot_exp = m.dyn_slot_exp
		snap.dyn_warmc = m.dyn_warmc
		snap.dyn_warm_tok = m.dyn_warm_tok
	} else {
		snap.dyn_ok = false
	}
	m.prefix.disk_write(slot) or { println('prefix: disk snapshot skipped: ${err}') }
}

fn (mut m Model) restore_prefix_snapshot(slot int) ! {
	if !m.prefix.snaps[slot].valid {
		return error('invalid prefix snapshot slot ${slot}')
	}
	gdn := m.arena.d_gdn_state
	conv := m.arena.d_gdn_conv
	ple := m.arena.d_ple_conv
	idx := m.arena.scratch.idx_roll_sum
	drv := m.drv
	stream := m.compute
	m.prefix.load_regions(slot, drv, gdn, conv, ple, idx, m.arena.d_qsa_kv, u64(0),
		m.arena.d_qsa_idx_k, stream)!
	snap := &m.prefix.snaps[slot]
	m.tok_hist = snap.tok_hist
	m.last_tok = snap.last_tok
	m.rng = snap.rng
	m.pos = snap.pos
	m.ple_pending = false
	// Dynamic pin state must be restored with the recurrent state; otherwise a
	// restored run would pin a different expert set and diverge numerically from
	// the cold prefill it is compared against.
	if m.dyn_on {
		if snap.dyn_ok {
			m.dyn_restore_from(snap)!
		} else {
			m.dyn_reset()!
		}
	}
}

/// Decide where to resume. Returns the resume position and the number of
/// prompt tokens skipped via the cache.
fn (mut m Model) prepare_prefix(new_ids []u32) !PrefixPlan {
	mut plan := PrefixPlan{}
	if !m.prefix.enabled {
		return plan
	}
	if new_ids.len == 0 {
		return error('prepare_prefix: empty prompt')
	}
	lcp := prefix.common_prefix(new_ids, m.prefix.cached)
	plan.lcp = lcp
	cache_current := m.prefix.cached.len > 0 && m.pos == m.prefix.cached.len

	// Exact continuation: the live state already ends at cached_ids.
	if cache_current && lcp == m.prefix.cached.len && new_ids.len > m.prefix.cached.len {
		plan.start = m.prefix.cached.len
		plan.hit = plan.start
		plan.source = 'exact'
		return plan
	}

	mut limit := new_ids.len - 1
	if limit < 0 {
		limit = 0
	}
	// Match snapshots by their stored token prefix instead of invalidating every
	// snapshot after a divergence. A short title request (lcp ~1) must not wipe
	// the conversation's turn snapshot, and a later turn can restore it even
	// though the live `cached` sequence was replaced.
	if slot := best_matching_snapshot(&m.prefix, new_ids, limit) {
		m.restore_prefix_snapshot(slot)!
		plan.start = m.prefix.snaps[slot].pos
		plan.hit = plan.start
		plan.restored = true
		plan.source = 'ram'
		return plan
	}
	// No RAM snapshot matched: try the warm tier. A hit here is the difference
	// between a cold multi-minute prefill and one disk read after a restart.
	if idx := m.prefix.disk_find_match(new_ids, limit) {
		pos := m.restore_disk_entry(idx) or {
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
	if m.prefix.disk_enabled && m.prefix.disk_entries.len > 0 {
		println('prefix: disk no match (${m.prefix.disk_diagnose(new_ids)})')
	}

	m.reset_session()!
	plan.reset = true
	plan.source = 'cold'
	return plan
}

fn (mut m Model) remember_prompt(ids []u32) {
	if !m.prefix.enabled {
		return
	}
	m.prefix.cached.clear()
	m.prefix.cached << ids
}

fn (mut m Model) remember_forwarded(id u32) {
	if !m.prefix.enabled {
		return
	}
	m.prefix.cached << id
}

/// Forward a prefix segment without sampling. Used for the system/tools span so
/// a snapshot can be taken exactly at its end.
fn (mut m Model) prefill_prefix(ids []u32) ! {
	if ids.len == 0 {
		return
	}
	start := m.pos
	mut i := 0
	for i < ids.len {
		n := if ids.len - i < pf_b { ids.len - i } else { pf_b }
		m.prefill_sub(ids, i, n, start + i, false, f32(0))!
		i += n
	}
	m.pos = start + ids.len
}

// ------------------------------------------------------------------ gate

fn copy_logits(m &Model, dst voidptr) ! {
	m.drv.stream_sync(m.compute)!
	m.drv.memcpy_dtoh(dst, m.arena.scratch.logits, u64(vocab) * 4)!
}

fn logits_stats(a &f32, b &f32) (f64, f32, f32) {
	mut dot := f64(0)
	mut na := f64(0)
	mut nb := f64(0)
	mut max_delta := f32(0)
	mut max_abs := f32(0)
	for i in 0 .. vocab {
		av := unsafe { a[i] }
		bv := unsafe { b[i] }
		dot += f64(av) * f64(bv)
		na += f64(av) * f64(av)
		nb += f64(bv) * f64(bv)
		d := if av > bv { av - bv } else { bv - av }
		if d > max_delta {
			max_delta = d
		}
		aa := if av < 0 { -av } else { av }
		if aa > max_abs {
			max_abs = aa
		}
	}
	cos := if na > 0 && nb > 0 { dot / math.sqrt(na * nb) } else { f64(0) }
	return cos, max_delta, max_abs
}

fn check_logits(label string, cold &f32, test &f32) ! {
	cos, max_delta, max_abs := logits_stats(cold, test)
	limit := 2e-3 * f64(max_abs)
	ok := cos >= 0.99999 && f64(max_delta) <= limit
	println('PREFIX ${label} cos=${cos:.9f} max_delta=${max_delta:.6e} limit=${limit:.6e} ${if ok { 'PASS' } else { 'FAIL' }}')
	if !ok {
		return error('prefix ${label} logits differ')
	}
}

/// Cold prefill(A+B) vs cached prefill(A) -> reuse -> prefill(B), for both the
/// exact-continuation and snapshot-restore paths.
fn run_snapshot_roundtrip(mut m Model) ! {
	// Byte-level proof that the snapshot copies/restores every snapshot region,
	// independent of whether the artifact has nonzero weights.
	sizes := m.prefix.sizes
	total := int(snapshot_region_bytes(sizes))
	mut expected := []u8{len: total}
	mut scratch := []u8{len: total}
	for i in 0 .. total {
		expected[i] = u8((i * 31 + 7) & 0xff)
		scratch[i] = u8(0xaa)
	}
	conv_off := sizes.gdn
	ple_off := conv_off + sizes.conv
	idx_off := ple_off + sizes.ple_conv
	qsa_kv_off := idx_off + sizes.idx_roll
	qsa_idx_off := qsa_kv_off + sizes.qsa_kv

	// Put a known nonzero pattern into every device state region.
	m.drv.memcpy_htod(m.arena.d_gdn_state, unsafe { voidptr(expected.data) }, sizes.gdn)!
	m.drv.memcpy_htod(m.arena.d_gdn_conv, unsafe { voidptr(u64(expected.data) + conv_off) }, sizes.conv)!
	m.drv.memcpy_htod(m.arena.d_ple_conv, unsafe { voidptr(u64(expected.data) + ple_off) }, sizes.ple_conv)!
	m.drv.memcpy_htod(m.arena.scratch.idx_roll_sum, unsafe { voidptr(u64(expected.data) + idx_off) }, sizes.idx_roll)!
	m.drv.memcpy_htod(m.arena.d_qsa_kv, unsafe { voidptr(u64(expected.data) + qsa_kv_off) }, sizes.qsa_kv)!
	m.drv.memcpy_htod(m.arena.d_qsa_idx_k, unsafe { voidptr(u64(expected.data) + qsa_idx_off) }, sizes.qsa_idx)!

	m.prefix.index.clear()
	m.prefix.cached.clear()
	m.pos = 123
	m.last_tok = 42
	m.tok_hist = [8]u32{}
	for i in 0 .. 8 {
		m.tok_hist[i] = u32(i + 1)
	}
	m.rng = [4]u64{}
	for i in 0 .. 4 {
		m.rng[i] = u64(i + 1)
	}
	mut rt_tokens := []u32{len: 123}
	for i in 0 .. 123 {
		rt_tokens[i] = u32(i + 1)
	}
	m.take_prefix_snapshot(123, false, rt_tokens)!

	// Overwrite every region, then restore and compare.
	m.drv.memcpy_htod(m.arena.d_gdn_state, unsafe { voidptr(scratch.data) }, sizes.gdn)!
	m.drv.memcpy_htod(m.arena.d_gdn_conv, unsafe { voidptr(u64(scratch.data) + conv_off) }, sizes.conv)!
	m.drv.memcpy_htod(m.arena.d_ple_conv, unsafe { voidptr(u64(scratch.data) + ple_off) }, sizes.ple_conv)!
	m.drv.memcpy_htod(m.arena.scratch.idx_roll_sum, unsafe { voidptr(u64(scratch.data) + idx_off) }, sizes.idx_roll)!
	m.drv.memcpy_htod(m.arena.d_qsa_kv, unsafe { voidptr(u64(scratch.data) + qsa_kv_off) }, sizes.qsa_kv)!
	m.drv.memcpy_htod(m.arena.d_qsa_idx_k, unsafe { voidptr(u64(scratch.data) + qsa_idx_off) }, sizes.qsa_idx)!
	m.pos = 0
	m.last_tok = 0
	m.tok_hist = [8]u32{}
	m.rng = [4]u64{}
	slot := m.prefix.index.best(123) or { return error('snapshot round-trip: snapshot not found') }
	m.restore_prefix_snapshot(slot)!

	m.drv.memcpy_dtoh(unsafe { voidptr(scratch.data) }, m.arena.d_gdn_state, sizes.gdn)!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + conv_off) }, m.arena.d_gdn_conv, sizes.conv)!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + ple_off) }, m.arena.d_ple_conv, sizes.ple_conv)!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + idx_off) }, m.arena.scratch.idx_roll_sum, sizes.idx_roll)!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + qsa_kv_off) }, m.arena.d_qsa_kv, sizes.qsa_kv)!
	m.drv.memcpy_dtoh(unsafe { voidptr(u64(scratch.data) + qsa_idx_off) }, m.arena.d_qsa_idx_k, sizes.qsa_idx)!
	mut diff := 0
	for i in 0 .. total {
		if expected[i] != scratch[i] {
			diff++
		}
	}
	if diff != 0 {
		return error('snapshot round-trip differs in ${diff}/${total} bytes')
	}
	mut meta_ok := m.pos == 123 && m.last_tok == 42
	for i in 0 .. 4 {
		if m.rng[i] != u64(i + 1) {
			meta_ok = false
		}
	}
	for i in 0 .. 8 {
		if m.tok_hist[i] != u32(i + 1) {
			meta_ok = false
		}
	}
	if !meta_ok {
		return error('snapshot round-trip metadata mismatch')
	}
	println('PREFIX snapshot-bytes PASS (${snapshot_region_bytes(m.prefix.sizes)} B; lazy slots)')

	m.reset_session()!
	m.clear_prefix_cache()
}

pub fn run_prefix_selftest(mut m Model) ! {
	run_snapshot_roundtrip(mut m)!

	// Deliberately non-chunk-aligned: pf_b is 256, so 200/300 force the
	// snapshot and continuation paths to cross batch boundaries.
	snap_at := 200
	mut a := []u32{cap: 300}
	for i in 0 .. 300 {
		a << u32((i * 7 + 11) % 2000 + 1)
	}
	mut b := []u32{cap: 100}
	for i in 0 .. 100 {
		b << u32((i * 13 + 97) % 2000 + 1)
	}
	mut c := []u32{cap: 64}
	for i in 0 .. 64 {
		c << u32((i * 17 + 1501) % 2000 + 1)
	}
	mut ab := a.clone()
	ab << b
	println('PREFIX selftest A=${a.len} snapshot_at=${snap_at} B=${b.len} C=${c.len} pf_b=${pf_b}')

	cold_ptr := C.malloc(u64(vocab) * 4)
	exact_ptr := C.malloc(u64(vocab) * 4)
	turn_ptr := C.malloc(u64(vocab) * 4)
	system_ptr := C.malloc(u64(vocab) * 4)
	if cold_ptr == voidptr(0) || exact_ptr == voidptr(0) || turn_ptr == voidptr(0)
		|| system_ptr == voidptr(0) {
		return error('logits buffer allocation failed')
	}
	defer {
		C.free(cold_ptr)
		C.free(exact_ptr)
		C.free(turn_ptr)
		C.free(system_ptr)
	}
	cold := unsafe { &f32(cold_ptr) }
	exact := unsafe { &f32(exact_ptr) }
	turn := unsafe { &f32(turn_ptr) }
	system := unsafe { &f32(system_ptr) }

	// Baseline: one cold prefill of A+B.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_chunk(ab, f32(0))!
	copy_logits(m, cold_ptr)!
	_, _, cold_abs := logits_stats(cold, cold)
	if cold_abs == 0.0 {
		return error('cold logits are all zero: the selected .q4e has zero weights; set PREFIX_CORE to a nonzero core')
	}

	// Exact continuation: live state ends at A.len.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_chunk(a, f32(0))!
	m.remember_prompt(a)
	plan := m.prepare_prefix(ab)!
	if plan.start != a.len || plan.hit != a.len {
		return error('exact plan start=${plan.start} hit=${plan.hit}, want ${a.len}')
	}
	m.prefill_chunk(ab[plan.start..], f32(0))!
	copy_logits(m, exact_ptr)!
	check_logits('exact', cold, exact)!

	// Turn snapshot at a non-aligned boundary: prefill A, snapshot, move
	// along C, then request A+B and restore the snapshot at A.len.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_chunk(a, f32(0))!
	m.remember_prompt(a)
	m.take_prefix_snapshot(a.len, false, a)!
	m.prefill_chunk(c, f32(0))!
	mut ac := a.clone()
	ac << c
	m.remember_prompt(ac)
	plan2 := m.prepare_prefix(ab)!
	if !plan2.restored || plan2.start != a.len {
		return error('turn plan restored=${plan2.restored} start=${plan2.start}, want ${a.len}')
	}
	m.prefill_chunk(ab[plan2.start..], f32(0))!
	copy_logits(m, turn_ptr)!
	check_logits('turn', cold, turn)!

	// System/tools snapshot at snapshot_at (200, non-aligned): prefill the
	// prefix without sampling, snapshot, prefill A's tail, move along C, then
	// restore the system snapshot and prefill from 200.
	m.clear_prefix_cache()
	m.reset_session()!
	m.prefill_prefix(a[0..snap_at])!
	m.take_prefix_snapshot(snap_at, true, a)!
	m.prefill_chunk(a[snap_at..], f32(0))!
	m.remember_prompt(a)
	m.prefill_chunk(c, f32(0))!
	m.remember_prompt(ac)
	plan3 := m.prepare_prefix(ab)!
	if !plan3.restored || plan3.start != snap_at {
		return error('system plan restored=${plan3.restored} start=${plan3.start}, want ${snap_at}')
	}
	m.prefill_chunk(ab[plan3.start..], f32(0))!
	copy_logits(m, system_ptr)!
	check_logits('system', cold, system)!

	println('PREFIX SELFTEST PASS')
}
