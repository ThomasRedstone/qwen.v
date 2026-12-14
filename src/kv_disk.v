// Warm-tier persistence for prefix snapshots.
//
// Every auto/manual snapshot is also written to `$QWEN4_KV_DIR` as a single
// `*.qkv` file: a fixed header, a JSON metadata header, the token prefix, and
// the snapshot's host buffers in a fixed order, protected by a CRC32. Writes
// are temp+rename; a model/artifact/context fingerprint prevents loading a blob
// into an incompatible engine.
//
// Disk snapshots are a *cache*, not the source of truth: dropping a RAM slot or
// restarting the engine leaves the file in place. A request whose prompt matches
// a disk prefix restores it automatically (see `prepare_prefix`).

module main

import json2 as json
import os
import prefix
import time

#include <zlib.h>
#flag -lz

const kv_disk_magic = 'Q4KV0001'
const kv_disk_level = 1
const kv_disk_fixed = 24 // magic[8] | header_len u32 | payload_len u64 | crc u32
const kv_disk_max_header = 1 << 20
const kv_disk_eintr = 4
const kv_disk_max_entries = 64

fn C.open(path &char, flags int, mode int) int
fn C.close(fd int) int
fn C.read(fd int, buf voidptr, n u64) i64
fn C.pread(fd int, buf voidptr, n u64, off i64) i64
fn C.write(fd int, buf voidptr, n u64) i64
fn C.pwrite(fd int, buf voidptr, n u64, off i64) i64
fn C.fsync(fd int) int
fn C.rename(old &char, new &char) int
fn C.unlink(path &char) int
fn C.crc32(crc u64, buf &u8, len u32) u64

struct KvDiskHeader {
	version       int
	fingerprint   string
	pos           int
	system        bool
	last_tok      u32
	tok_hist      [8]u32
	rng           [4]u64
	dyn_ok        bool
	dyn_tick      u32
	dyn_warm_tok  int
	created_at    i64
	sizes         [6]u64
	tokens_count  int
	payload_bytes u64
}

struct DiskMeta {
	header       KvDiskHeader
	header_bytes []u8
	tokens       []u32
	crc          u32
	data_off     i64
}

struct DiskRegion {
	ptr  voidptr
	size u64
}

fn disk_regions(c &PrefixCache, s &PrefixSnapshot) []DiskRegion {
	mut out := []DiskRegion{}
	if c.sizes.gdn > 0 {
		out << DiskRegion{s.gdn, c.sizes.gdn}
	}
	if c.sizes.conv > 0 {
		out << DiskRegion{s.gdn_conv, c.sizes.conv}
	}
	if c.sizes.ple_conv > 0 {
		out << DiskRegion{s.ple_conv, c.sizes.ple_conv}
	}
	if c.sizes.idx_roll > 0 {
		out << DiskRegion{s.idx_roll, c.sizes.idx_roll}
	}
	if c.sizes.qsa_kv > 0 {
		out << DiskRegion{s.qsa_kv, c.sizes.qsa_kv}
	}
	if c.sizes.qsa_idx > 0 {
		out << DiskRegion{s.qsa_idx, c.sizes.qsa_idx}
	}
	return out
}

fn dyn_regions(s &PrefixSnapshot) []DiskRegion {
	return [
		DiskRegion{voidptr(&s.dyn_freq[0][0]), u64(n_layers * n_experts * 4)},
		DiskRegion{voidptr(&s.dyn_last[0][0]), u64(n_layers * n_experts * 4)},
		DiskRegion{voidptr(&s.dyn_win[0][0][0]), u64(dyn_w * n_layers * top_k * 2)},
		DiskRegion{voidptr(&s.dyn_slot_exp[0]), u64(dyn_max_slots * 2)},
		DiskRegion{voidptr(&s.dyn_warmc[0][0]), u64(n_layers * n_experts * 4)},
	]
}

pub struct DiskEntry {
pub mut:
	id      string
	path    string
	pos     int
	system  bool
	pinned  bool
	bytes   u64
	created i64
	mtime   i64
	tokens  []u32
}

fn put_u32(mut b []u8, off int, v u32) {
	b[off] = u8(v & 0xff)
	b[off + 1] = u8((v >> 8) & 0xff)
	b[off + 2] = u8((v >> 16) & 0xff)
	b[off + 3] = u8((v >> 24) & 0xff)
}

fn put_u64(mut b []u8, off int, v u64) {
	for i in 0 .. 8 {
		b[off + i] = u8((v >> (u64(i) * 8)) & 0xff)
	}
}

fn get_u32(b []u8, off int) u32 {
	return u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24)
}

fn get_u64(b []u8, off int) u64 {
	mut v := u64(0)
	for i in 0 .. 8 {
		v |= u64(b[off + i]) << (u64(i) * 8)
	}
	return v
}

fn kv_disk_err(path string) string {
	return '${path}: errno ${c_errno()}'
}

fn disk_open_write(path string) !int {
	fd := C.open(path.str, 1 | 64 | 512, 0o644) // O_WRONLY|O_CREAT|O_TRUNC
	if fd < 0 {
		return error(kv_disk_err(path))
	}
	return fd
}

fn disk_open_read(path string) !int {
	fd := C.open(path.str, 0, 0) // O_RDONLY
	if fd < 0 {
		return error(kv_disk_err(path))
	}
	return fd
}

fn disk_write_all(fd int, buf voidptr, n u64) ! {
	mut off := u64(0)
	for off < n {
		r := C.write(fd, ptr_off(buf, i64(off)), n - off)
		if r < 0 {
			if c_errno() == kv_disk_eintr {
				continue
			}
			return error('kv disk write: errno ${c_errno()}')
		}
		if r == 0 {
			return error('kv disk write: short write')
		}
		off += u64(r)
	}
}

fn disk_pread_all(fd int, buf voidptr, n u64, base i64) ! {
	mut off := u64(0)
	for off < n {
		r := C.pread(fd, ptr_off(buf, i64(off)), n - off, base + i64(off))
		if r < 0 {
			if c_errno() == kv_disk_eintr {
				continue
			}
			return error('kv disk read: errno ${c_errno()}')
		}
		if r == 0 {
			return error('kv disk read: unexpected eof')
		}
		off += u64(r)
	}
}

fn disk_crc(crc u64, ptr voidptr, n u64) u64 {
	mut c := crc
	mut off := u64(0)
	for off < n {
		left := n - off
		chunk := if left > 0x7fff_ffff { u32(0x7fff_ffff) } else { u32(left) }
		c = C.crc32(c, unsafe { &u8(ptr_off(ptr, i64(off))) }, chunk)
		off += u64(chunk)
	}
	return c
}

fn disk_dyn_bytes() u64 {
	return u64(n_layers * n_experts * 4) * 3 + u64(dyn_w * n_layers * top_k * 2) +
		u64(dyn_max_slots * 2)
}

fn disk_prefix_hash(tokens []u32, pos int) u32 {
	mut h := u32(2166136261)
	for i in 0 .. pos {
		h = (h ^ tokens[i]) * u32(16777619)
	}
	return h
}

fn disk_entry_id(system bool, pos int, hash u32) string {
	kind := if system { 'sys' } else { 'turn' }
	return '${kind}-${pos}-${hash:08x}'
}

fn (c &PrefixCache) disk_header(slot int) KvDiskHeader {
	s := &c.snaps[slot]
	idx := &c.index.slots[slot]
	dyn_bytes := if s.dyn_ok { disk_dyn_bytes() } else { u64(0) }
	payload := u64(s.tokens.len) * 4 + snapshot_region_bytes(c.sizes) + dyn_bytes
	return KvDiskHeader{
		version:       kv_disk_level
		fingerprint:   c.disk_fp
		pos:           s.pos
		system:        idx.system
		last_tok:      s.last_tok
		tok_hist:      s.tok_hist
		rng:           s.rng
		dyn_ok:        s.dyn_ok
		dyn_tick:      s.dyn_tick
		dyn_warm_tok:  s.dyn_warm_tok
		created_at:    time.now().unix()
		sizes:         [c.sizes.gdn, c.sizes.conv, c.sizes.ple_conv, c.sizes.idx_roll,
			c.sizes.qsa_kv, c.sizes.qsa_idx]
		tokens_count:  s.tokens.len
		payload_bytes: payload
	}
}

fn (c &PrefixCache) disk_sizes_match(h KvDiskHeader) bool {
	sizes := [c.sizes.gdn, c.sizes.conv, c.sizes.ple_conv, c.sizes.idx_roll, c.sizes.qsa_kv,
		c.sizes.qsa_idx]
	for i in 0 .. 6 {
		if h.sizes[i] != sizes[i] {
			return false
		}
	}
	return true
}

fn (mut c PrefixCache) disk_write(slot int) ! {
	if !c.disk_enabled {
		return
	}
	if slot < 0 || slot >= prefix.max_snapshots || !c.snaps[slot].valid
		|| !c.index.slots[slot].valid {
		return
	}
	header := c.disk_header(slot)
	hbytes := json.encode(header).bytes()
	if hbytes.len == 0 || hbytes.len > kv_disk_max_header {
		return error('kv disk header too large')
	}
	id := disk_entry_id(header.system, header.pos, disk_prefix_hash(c.snaps[slot].tokens, header.pos))
	final := os.join_path(c.disk_dir, '${id}.qkv')
	tmp := '${final}.tmp'
	fd := disk_open_write(tmp)!
	mut fixed := []u8{len: kv_disk_fixed}
	copy(mut fixed[0..8], kv_disk_magic.bytes())
	put_u32(mut fixed, 8, u32(hbytes.len))
	put_u64(mut fixed, 12, header.payload_bytes)
	disk_write_all(fd, fixed.data, u64(fixed.len))!
	disk_write_all(fd, hbytes.data, u64(hbytes.len))!

	mut crc := disk_crc(0, hbytes.data, u64(hbytes.len))
	s := &c.snaps[slot]
	tbytes := u64(header.tokens_count) * 4
	if tbytes > 0 {
		disk_write_all(fd, s.tokens.data, tbytes)!
		crc = disk_crc(crc, s.tokens.data, tbytes)
	}
	regions := disk_regions(c, s)
	for region in regions {
		disk_write_all(fd, region.ptr, region.size)!
		crc = disk_crc(crc, region.ptr, region.size)
	}
	if s.dyn_ok {
		for region in dyn_regions(s) {
			disk_write_all(fd, region.ptr, region.size)!
			crc = disk_crc(crc, region.ptr, region.size)
		}
	}
	crc32 := u32(crc)
	C.pwrite(fd, voidptr(&crc32), 4, 20)
	C.fsync(fd)
	C.close(fd)
	if C.rename(tmp.str, final.str) != 0 {
		C.unlink(tmp.str)
		return error('kv disk rename ${tmp}: errno ${c_errno()}')
	}
	c.disk_refresh_entry(id, final, header, slot)
	c.disk_enforce_ttl()
	c.disk_enforce_budget()!
}

fn (mut c PrefixCache) disk_refresh_entry(id string, path string, header KvDiskHeader, slot int) {
	st := os.stat(path) or { return }
	mut bytes := u64(0)
	mut mtime := i64(0)
	if st.size > 0 {
		bytes = st.size
		mtime = st.mtime
	}
	pinned := os.exists(path + '.pin')
	for i in 0 .. c.disk_entries.len {
		if c.disk_entries[i].id == id {
			c.disk_bytes -= c.disk_entries[i].bytes
			c.disk_entries.delete(i)
			break
		}
	}
	c.disk_entries << DiskEntry{
		id:      id
		path:    path
		pos:     header.pos
		system:  header.system
		pinned:  pinned
		bytes:   bytes
		created: header.created_at
		mtime:   mtime
		tokens:  c.snaps[slot].tokens[0..header.pos].clone()
	}
	c.disk_bytes += bytes
}

fn (mut c PrefixCache) disk_read_meta(path string) !DiskMeta {
	fd := disk_open_read(path)!
	defer {
		C.close(fd)
	}
	mut fixed := []u8{len: kv_disk_fixed}
	disk_pread_all(fd, fixed.data, u64(fixed.len), 0)!
	if fixed[0..8].bytestr() != kv_disk_magic {
		return error('kv disk bad magic')
	}
	hlen := int(get_u32(fixed, 8))
	plen := get_u64(fixed, 12)
	crc_file := get_u32(fixed, 20)
	if hlen <= 0 || hlen > kv_disk_max_header {
		return error('kv disk bad header length ${hlen}')
	}
	mut hbytes := []u8{len: hlen}
	disk_pread_all(fd, hbytes.data, u64(hlen), i64(kv_disk_fixed))!
	header := json.decode[KvDiskHeader](hbytes.bytestr()) or {
		return error('kv disk bad header json: ${err}')
	}
	if header.version != kv_disk_level {
		return error('kv disk version ${header.version} != ${kv_disk_level}')
	}
	if header.fingerprint != c.disk_fp {
		return error('kv disk fingerprint mismatch')
	}
	if !c.disk_sizes_match(header) {
		return error('kv disk region sizes mismatch')
	}
	if header.tokens_count < 0 || header.tokens_count > 1_000_000 {
		return error('kv disk bad token count ${header.tokens_count}')
	}
	if header.pos < 0 || header.pos > header.tokens_count {
		return error('kv disk bad position ${header.pos}')
	}
	st := os.stat(path)!
	data_off := i64(kv_disk_fixed + hlen)
	expect := u64(kv_disk_fixed + hlen) + plen
	if st.size != expect {
		return error('kv disk size ${st.size} != ${expect}')
	}
	mut tokens := []u32{len: header.tokens_count}
	if header.tokens_count > 0 {
		disk_pread_all(fd, tokens.data, u64(header.tokens_count) * 4, data_off)!
	}
	return DiskMeta{
		header:       header
		header_bytes: hbytes
		tokens:       tokens
		crc:          crc_file
		data_off:     data_off
	}
}

fn (mut c PrefixCache) disk_read_into_slot(slot int, entry DiskEntry) ! {
	meta := c.disk_read_meta(entry.path)!
	if meta.tokens.len != meta.header.tokens_count {
		return error('kv disk token count mismatch')
	}
	c.release_slot(slot)
	c.ensure_slot(slot)!
	mut s := &c.snaps[slot]
	fd := disk_open_read(entry.path)!
	defer {
		C.close(fd)
	}
	mut crc := disk_crc(0, meta.header_bytes.data, u64(meta.header_bytes.len))
	tbytes := u64(meta.tokens.len) * 4
	if tbytes > 0 {
		crc = disk_crc(crc, meta.tokens.data, tbytes)
	}
	mut off := meta.data_off + i64(tbytes)
	regions := disk_regions(c, s)
	for region in regions {
		disk_pread_all(fd, region.ptr, region.size, off)!
		crc = disk_crc(crc, region.ptr, region.size)
		off += i64(region.size)
	}
	if meta.header.dyn_ok {
		for region in dyn_regions(s) {
			disk_pread_all(fd, region.ptr, region.size, off)!
			crc = disk_crc(crc, region.ptr, region.size)
			off += i64(region.size)
		}
	}
	if u32(crc) != meta.crc {
		c.release_slot(slot)
		return error('kv disk checksum mismatch')
	}
	s.pos = meta.header.pos
	s.last_tok = meta.header.last_tok
	s.tok_hist = meta.header.tok_hist
	s.rng = meta.header.rng
	s.dyn_ok = meta.header.dyn_ok
	s.dyn_tick = meta.header.dyn_tick
	s.dyn_warm_tok = meta.header.dyn_warm_tok
	s.tokens = meta.tokens[0..meta.header.pos].clone()
	s.valid = true
}

fn (mut c PrefixCache) disk_scan() ! {
	c.disk_entries.clear()
	c.disk_bytes = u64(0)
	if !c.disk_enabled {
		return
	}
	names := os.ls(c.disk_dir) or { return }
	for name in names {
		if !name.ends_with('.qkv') {
			continue
		}
		path := os.join_path(c.disk_dir, name)
		meta := c.disk_read_meta(path) or {
			println('kv disk: skip ${name}: ${err}')
			continue
		}
		st := os.stat(path) or { continue }
		c.disk_entries << DiskEntry{
			id:      name[..name.len - 4]
			path:    path
			pos:     meta.header.pos
			system:  meta.header.system
			pinned:  os.exists(path + '.pin')
			bytes:   st.size
			created: meta.header.created_at
			mtime:   st.mtime
			tokens:  meta.tokens
		}
		c.disk_bytes += st.size
	}
}

fn (mut c PrefixCache) disk_touch(id string) {
	now := time.now().unix()
	for i in 0 .. c.disk_entries.len {
		if c.disk_entries[i].id == id {
			os.utime(c.disk_entries[i].path, now, now) or {}
			mut e := c.disk_entries[i]
			e.mtime = now
			c.disk_entries[i] = e
			return
		}
	}
}

fn (mut c PrefixCache) disk_pin(id string, pinned bool) ! {
	for i in 0 .. c.disk_entries.len {
		if c.disk_entries[i].id != id {
			continue
		}
		marker := c.disk_entries[i].path + '.pin'
		if pinned {
			mut f := os.create(marker) or { return error('kv disk pin: ${err}') }
			f.close()
		} else {
			os.rm(marker) or {}
		}
		mut e := c.disk_entries[i]
		e.pinned = pinned
		c.disk_entries[i] = e
		return
	}
	return error('kv disk snapshot ${id} not found')
}

fn (mut c PrefixCache) disk_delete(id string) ! {
	for i in 0 .. c.disk_entries.len {
		if c.disk_entries[i].id != id {
			continue
		}
		path := c.disk_entries[i].path
		C.unlink(path.str)
		C.unlink((path + '.pin').str)
		c.disk_bytes -= c.disk_entries[i].bytes
		c.disk_entries.delete(i)
		return
	}
	return error('kv disk snapshot ${id} not found')
}

fn (mut c PrefixCache) disk_purge_unpinned() int {
	mut ids := []string{}
	for e in c.disk_entries {
		if !e.pinned {
			ids << e.id
		}
	}
	for id in ids {
		c.disk_delete(id) or {}
	}
	return ids.len
}

fn (mut c PrefixCache) disk_enforce_ttl() int {
	if !c.disk_enabled || c.disk_ttl <= 0 {
		return 0
	}
	now := time.now().unix()
	mut ids := []string{}
	for e in c.disk_entries {
		if e.pinned || e.mtime <= 0 {
			continue
		}
		if now - e.mtime > c.disk_ttl {
			ids << e.id
		}
	}
	for id in ids {
		c.disk_delete(id) or {}
	}
	return ids.len
}

fn (mut c PrefixCache) disk_enforce_budget() ! {
	mut total := u64(0)
	for e in c.disk_entries {
		total += e.bytes
	}
	c.disk_bytes = total
	high_pct := if c.disk_high_water_pct > 0 { c.disk_high_water_pct } else { 100 }
	low_pct := if c.disk_low_water_pct > 0 { c.disk_low_water_pct } else { high_pct }
	high := c.disk_budget * u64(high_pct) / 100
	low := c.disk_budget * u64(low_pct) / 100
	if c.disk_bytes <= high {
		return
	}
	for c.disk_bytes > low {
		mut victim := -1
		mut oldest := i64(1 << 62)
		for i, e in c.disk_entries {
			if e.pinned {
				continue
			}
			if e.mtime < oldest {
				oldest = e.mtime
				victim = i
			}
		}
		if victim < 0 {
			println('kv disk: budget exceeded and all snapshots are pinned')
			break
		}
		c.disk_delete(c.disk_entries[victim].id) or { break }
	}
}

// Runtime retention policy update (`cache` action "policy"). Only positive
// fields are applied; disabling TTL/budget still means editing the env and
// restarting the engine.
fn (mut c PrefixCache) apply_policy(budget_mb int, ttl_h int, high_water_pct int) ! {
	if budget_mb > 0 {
		c.disk_budget = u64(budget_mb) * 1024 * 1024
	}
	if ttl_h > 0 {
		c.disk_ttl = i64(ttl_h) * 3600
	}
	if high_water_pct > 0 {
		mut high := high_water_pct
		if high < 50 {
			high = 50
		}
		if high > 100 {
			high = 100
		}
		c.disk_high_water_pct = high
		c.disk_low_water_pct = if high - 10 < 10 { 10 } else { high - 10 }
	}
	c.disk_enforce_ttl()
	c.disk_enforce_budget()!
}

// Human-readable reason a prompt missed the warm tier (best partial match).
fn (c &PrefixCache) disk_diagnose(ids []u32) string {
	if c.disk_entries.len == 0 {
		return 'no disk snapshots'
	}
	mut best := 0
	mut best_id := ''
	mut best_pos := 0
	for e in c.disk_entries {
		lcp := prefix.common_prefix(ids, e.tokens)
		if lcp > best {
			best = lcp
			best_id = e.id
			best_pos = e.pos
		}
	}
	if best_id == '' {
		return '${c.disk_entries.len} on disk, no token overlap'
	}
	return '${c.disk_entries.len} on disk, best ${best_id} lcp=${best}/${best_pos}'
}

fn (mut c PrefixCache) disk_find_match(ids []u32, limit int) ?int {
	if !c.disk_enabled || c.disk_entries.len == 0 {
		return none
	}
	mut best := -1
	mut best_pos := 0
	for i, e in c.disk_entries {
		if e.pos <= 0 || e.pos > limit || e.pos > e.tokens.len {
			continue
		}
		if prefix.common_prefix(ids, e.tokens) < e.pos {
			continue
		}
		if e.pos > best_pos {
			best_pos = e.pos
			best = i
		}
	}
	if best < 0 {
		return none
	}
	return best
}

fn init_kv_disk(mut c PrefixCache, model_id string, quant string, ctx int, core string,
	engram bool) {
	if os.getenv('QWEN4_KV_DISK') == '0' {
		return
	}
	home := os.getenv('HOME')
	if home == '' {
		return
	}
	dir := os.getenv_opt('QWEN4_KV_DIR') or { os.join_path(home, '.cache', 'qwen4', 'kv') }
	mb := os.getenv_opt('QWEN4_KV_MAX_MB') or { '4096' }
	mut budget_mb := mb.int()
	if budget_mb <= 0 {
		budget_mb = 4096
	}
	mut ttl_h := (os.getenv_opt('QWEN4_KV_TTL_H') or { '72' }).int()
	if ttl_h < 0 {
		ttl_h = 0
	}
	mut high_pct := (os.getenv_opt('QWEN4_KV_HIGH_WATER_PCT') or { '90' }).int()
	if high_pct < 50 {
		high_pct = 50
	}
	if high_pct > 100 {
		high_pct = 100
	}
	mut low_pct := high_pct - 10
	if low_pct < 10 {
		low_pct = 10
	}
	st := os.stat(core) or { os.Stat{} }
	fp := '${model_id}:${quant}:${ctx}:engram=${engram}:core=${os.base(core)}:${st.size}:${st.mtime}:kv${kv_disk_level}'
	os.mkdir_all(dir) or {
		println('kv disk disabled: ${err}')
		return
	}
	c.disk_dir = dir
	c.disk_budget = u64(budget_mb) * 1024 * 1024
	c.disk_ttl = i64(ttl_h) * 3600
	c.disk_high_water_pct = high_pct
	c.disk_low_water_pct = low_pct
	c.disk_fp = fp
	c.disk_enabled = true
	c.disk_scan() or {
		println('kv disk scan failed: ${err}')
	}
	expired := c.disk_enforce_ttl()
	c.disk_enforce_budget() or {}
	println('kv disk: dir=${dir} snapshots=${c.disk_entries.len} used=${c.disk_bytes / 1048576} MiB budget=${budget_mb} MiB ttl=${ttl_h}h high=${high_pct}% low=${low_pct}% expired=${expired}')
}

// ---------------------------------------------------------------- auto restore

fn (mut m Model) restore_disk_entry(idx int) !int {
	entry := m.prefix.disk_entries[idx]
	mut slot := 0
	if !entry.system {
		slot = 1
		if m.prefix.index.slots[1].valid && m.prefix.index.slots[1].pinned {
			return error('turn slot is pinned')
		}
	}
	m.prefix.disk_read_into_slot(slot, entry)!
	m.prefix.index.slots[slot] = prefix.Snapshot{
		pos:    entry.pos
		valid:  true
		system: entry.system
		pinned: false
		shape:  if entry.system { disk_prefix_hash(entry.tokens, entry.pos) } else { u32(0) }
	}
	m.restore_prefix_snapshot(slot)!
	m.prefix.cached.clear()
	m.prefix.cached << entry.tokens[0..entry.pos]
	m.prefix.disk_touch(entry.id)
	return entry.pos
}

fn (mut rt GgufRuntime) restore_disk_entry(idx int) !int {
	entry := rt.prefix.disk_entries[idx]
	mut slot := 0
	if !entry.system {
		slot = 1
		if rt.prefix.index.slots[1].valid && rt.prefix.index.slots[1].pinned {
			return error('turn slot is pinned')
		}
	}
	rt.prefix.disk_read_into_slot(slot, entry)!
	rt.prefix.index.slots[slot] = prefix.Snapshot{
		pos:    entry.pos
		valid:  true
		system: entry.system
		pinned: false
		shape:  if entry.system { disk_prefix_hash(entry.tokens, entry.pos) } else { u32(0) }
	}
	rt.restore_prefix_snapshot(slot)!
	rt.prefix.cached.clear()
	rt.prefix.cached << entry.tokens[0..entry.pos]
	rt.prefix.disk_touch(entry.id)
	return entry.pos
}

fn (mut m Model) load_disk_snapshot(id string) ! {
	for i, e in m.prefix.disk_entries {
		if e.id == id {
			m.restore_disk_entry(i)!
			return
		}
	}
	return error('kv disk snapshot ${id} not found')
}

fn (mut rt GgufRuntime) load_disk_snapshot(id string) ! {
	for i, e in rt.prefix.disk_entries {
		if e.id == id {
			rt.restore_disk_entry(i)!
			return
		}
	}
	return error('kv disk snapshot ${id} not found')
}

// --------------------------------------------------------------------- selftest

fn fill_pattern(ptr voidptr, n u64, seed u64) {
	unsafe {
		p := &u8(ptr)
		for i in 0 .. n {
			p[i] = u8((seed + u64(i) * 131 + 7) & 0xff)
		}
	}
}

fn check_pattern(ptr voidptr, n u64, seed u64) bool {
	unsafe {
		p := &u8(ptr)
		for i in 0 .. n {
			if p[i] != u8((seed + u64(i) * 131 + 7) & 0xff) {
				return false
			}
		}
	}
	return true
}

fn cmd_test_kv_disk(rest []string) {
	dir := if rest.len > 0 && rest[0] != '' { rest[0] } else { '/tmp/qwen4-kv-disk-test' }
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or {
		eprintln('kv disk test: ${err}')
		exit(1)
	}
	sizes := PrefixSizes{
		gdn:      4096
		conv:     2048
		ple_conv: 1024
		idx_roll: 512
		qsa_kv:   8192
		qsa_idx:  2048
	}
	mut c := PrefixCache{}
	c.init(128, sizes) or {
		eprintln('kv disk test: ${err}')
		exit(1)
	}
	c.disk_dir = dir
	c.disk_budget = 64 * 1024 * 1024
	c.disk_fp = 'test:model:ctx:kv1'
	c.disk_enabled = true
	c.ensure_slot(1) or {
		eprintln('kv disk test: ${err}')
		exit(1)
	}
	mut s := &c.snaps[1]
	fill_pattern(s.gdn, sizes.gdn, 1)
	fill_pattern(s.gdn_conv, sizes.conv, 2)
	fill_pattern(s.ple_conv, sizes.ple_conv, 3)
	fill_pattern(s.idx_roll, sizes.idx_roll, 4)
	fill_pattern(s.qsa_kv, sizes.qsa_kv, 5)
	fill_pattern(s.qsa_idx, sizes.qsa_idx, 6)
	s.pos = 64
	s.last_tok = 42
	s.tok_hist = [8]u32{}
	s.rng = [4]u64{}
	s.tokens = []u32{cap: 64}
	for i in 0 .. 64 {
		s.tokens << u32(i + 1)
	}
	s.valid = true
	c.index.slots[1] = prefix.Snapshot{
		pos:    64
		valid:  true
		system: false
	}
	c.disk_write(1) or {
		eprintln('kv disk test write: ${err}')
		exit(1)
	}
	if c.disk_entries.len != 1 {
		eprintln('kv disk test: expected 1 entry, got ${c.disk_entries.len}')
		exit(1)
	}
	entry := c.disk_entries[0]
	// New cache instance, as after an engine restart.
	mut c2 := PrefixCache{}
	c2.init(128, sizes) or {
		exit(1)
	}
	c2.disk_dir = dir
	c2.disk_budget = 64 * 1024 * 1024
	c2.disk_fp = 'test:model:ctx:kv1'
	c2.disk_enabled = true
	c2.disk_scan() or {
		eprintln('kv disk test scan: ${err}')
		exit(1)
	}
	if c2.disk_entries.len != 1 {
		eprintln('kv disk test: scan found ${c2.disk_entries.len}')
		exit(1)
	}
	c2.disk_read_into_slot(1, c2.disk_entries[0]) or {
		eprintln('kv disk test read: ${err}')
		exit(1)
	}
	s2 := &c2.snaps[1]
	if !check_pattern(s2.gdn, sizes.gdn, 1) || !check_pattern(s2.qsa_kv, sizes.qsa_kv, 5)
		|| s2.pos != 64 || s2.tokens.len != 64 || s2.tokens[0] != 1 {
		eprintln('kv disk test: restored bytes differ')
		exit(1)
	}
	// Fingerprint mismatch must hide the entry.
	mut c3 := PrefixCache{}
	c3.init(128, sizes) or {
		exit(1)
	}
	c3.disk_dir = dir
	c3.disk_budget = 64 * 1024 * 1024
	c3.disk_fp = 'other:model:ctx:kv1'
	c3.disk_enabled = true
	c3.disk_scan() or {}
	if c3.disk_entries.len != 0 {
		eprintln('kv disk test: fingerprint mismatch was not filtered')
		exit(1)
	}
	// Corrupt one payload byte; the CRC must reject it.
	mut data := os.read_bytes(entry.path) or { []u8{} }
	if data.len == 0 {
		eprintln('kv disk test: cannot read ${entry.path}')
		exit(1)
	}
	data[data.len - 1] = u8(data[data.len - 1] ^ 0xff)
	os.write_bytes(entry.path, data) or {
		exit(1)
	}
	mut corrupt_rejected := false
	c2.disk_read_into_slot(1, c2.disk_entries[0]) or {
		corrupt_rejected = err.str().contains('checksum')
	}
	if !corrupt_rejected {
		eprintln('kv disk test: corrupt payload passed')
		exit(1)
	}
	c2.disk_delete(entry.id) or {
		eprintln('kv disk test delete: ${err}')
		exit(1)
	}
	// TTL: recreate, backdate the mtime, and confirm unpinned entries are reaped
	// while pinned ones survive. `c.disk_ttl` is 0, so this write is kept.
	c.disk_write(1) or {
		eprintln('kv disk test rewrite: ${err}')
		exit(1)
	}
	old := time.now().unix() - 2 * 3600
	os.utime(entry.path, old, old) or {}
	c2.disk_scan() or {
		eprintln('kv disk test rescan: ${err}')
		exit(1)
	}
	if c2.disk_entries.len != 1 {
		eprintln('kv disk test: ttl rescan found ${c2.disk_entries.len}')
		exit(1)
	}
	c2.disk_ttl = 3600
	c2.disk_pin(entry.id, true) or {
		eprintln('kv disk test pin: ${err}')
		exit(1)
	}
	if c2.disk_enforce_ttl() != 0 || c2.disk_entries.len != 1 {
		eprintln('kv disk test: ttl reaped a pinned entry')
		exit(1)
	}
	c2.disk_pin(entry.id, false) or {
		eprintln('kv disk test unpin: ${err}')
		exit(1)
	}
	if c2.disk_enforce_ttl() != 1 || c2.disk_entries.len != 0 || os.exists(entry.path) {
		eprintln('kv disk test: ttl did not reap the stale entry')
		exit(1)
	}
	println('KV DISK SELFTEST PASS: write/read/CRC/fingerprint/pin/TTL/delete')
}
