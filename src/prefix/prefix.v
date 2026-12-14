// Prefix-cache bookkeeping, independent of CUDA/model state.
//
// Slot 0 is reserved for the system/tools prefix snapshot. Slots 1..N-1 hold
// completed-turn snapshots; when they are full, the shortest prefix is evicted
// (and a shorter new snapshot is skipped) because a longer prefix saves more
// future prefill. The buffers themselves live in `src/prefix_cache.v`; this
// module only tracks positions/validity.
module prefix

pub const max_snapshots = 2

pub struct Snapshot {
pub mut:
	pos    int
	valid  bool
	system bool
	pinned bool
	// Hash of the request's system/tools token span. Slot 0 keeps the primary
	// shape; a different shape may not downgrade or evict it.
	shape u32
}

pub struct Index {
pub mut:
	slots     [max_snapshots]Snapshot
	next_turn int = 1
}

/// Longest common prefix length of two token-id sequences.
pub fn common_prefix(a []u32, b []u32) int {
	n := if a.len < b.len { a.len } else { b.len }
	mut i := 0
	for i < n {
		if a[i] != b[i] {
			break
		}
		i++
	}
	return i
}

pub fn (mut idx Index) clear() {
	idx.slots = [max_snapshots]Snapshot{}
	idx.next_turn = 1
}

pub fn (idx &Index) has(pos int, system bool) bool {
	for slot in idx.slots {
		if slot.valid && slot.pos == pos && slot.system == system {
			return true
		}
	}
	return false
}

/// Returns the storage slot to write, or -1 to skip capture. Reuses an existing
/// snapshot at the same position; otherwise overwrites a free turn slot. When
/// every turn slot is occupied, the *smallest* prefix is evicted, and a smaller
/// new snapshot is skipped: keeping the longest prefix saves the most future
/// prefill (auxiliary short requests must not evict a long conversation).
///
/// `shape` identifies the request's system/tools span. Slot 0 (the system
/// snapshot) only accepts the same shape, or a strictly larger different shape
/// when it is not pinned; a shorter/different shape cannot displace it. This
/// keeps a large main-agent prompt from being replaced by a request that only
/// shares a short opening (e.g. a summarization call with a different system).
pub fn (mut idx Index) add(pos int, system bool, shape u32) int {
	if system {
		s0 := idx.slots[0]
		if s0.valid && s0.shape != shape && (s0.pinned || pos <= s0.pos) {
			return -1
		}
		idx.slots[0] = Snapshot{
			pos:    pos
			valid:  true
			system: true
			pinned: s0.pinned
			shape:  shape
		}
		return 0
	}
	for i in 1 .. max_snapshots {
		if idx.slots[i].valid && idx.slots[i].pos == pos && idx.slots[i].shape == shape {
			return i
		}
	}
	for i in 1 .. max_snapshots {
		if !idx.slots[i].valid {
			idx.slots[i] = Snapshot{
				pos:    pos
				valid:  true
				system: false
				pinned: false
				shape:  shape
			}
			return i
		}
	}
	mut min_pos := 0
	mut min_slot := -1
	for i in 1 .. max_snapshots {
		slot := idx.slots[i]
		if !slot.valid || slot.pinned {
			continue
		}
		if min_slot < 0 || slot.pos < min_pos {
			min_pos = slot.pos
			min_slot = i
		}
	}
	if min_slot < 0 {
		// Every turn slot is pinned: keep them and skip this capture.
		return -1
	}
	if pos <= min_pos {
		return -1
	}
	idx.slots[min_slot] = Snapshot{
		pos:    pos
		valid:  true
		system: false
		pinned: false
		shape:  shape
	}
	return min_slot
}

/// Highest valid snapshot with `pos <= limit`, or none.
pub fn (idx &Index) best(limit int) ?int {
	mut best_pos := -1
	mut best_slot := -1
	for i in 0 .. max_snapshots {
		slot := idx.slots[i]
		if slot.valid && slot.pos <= limit && slot.pos > best_pos {
			best_pos = slot.pos
			best_slot = i
		}
	}
	if best_slot < 0 {
		return none
	}
	return best_slot
}

/// Invalidate snapshots that belong to a history diverging before `limit`.
pub fn (mut idx Index) invalidate_after(limit int) {
	for i in 0 .. max_snapshots {
		if idx.slots[i].valid && idx.slots[i].pos > limit {
			idx.slots[i].valid = false
		}
	}
}

/// Pin keeps a turn snapshot from being evicted by `add`.
pub fn (mut idx Index) pin(slot int, pinned bool) bool {
	if slot < 0 || slot >= max_snapshots || !idx.slots[slot].valid {
		return false
	}
	idx.slots[slot].pinned = pinned
	return true
}

/// Drop frees the bookkeeping for one snapshot; the caller releases buffers.
pub fn (mut idx Index) drop(slot int) bool {
	if slot < 0 || slot >= max_snapshots || !idx.slots[slot].valid {
		return false
	}
	idx.slots[slot] = Snapshot{}
	return true
}
