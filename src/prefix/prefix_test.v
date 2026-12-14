module prefix

fn test_common_prefix() {
	assert common_prefix([u32(1), 2, 3, 4], [u32(1), 2, 9]) == 2
	assert common_prefix([u32(1), 2], [u32(1), 2]) == 2
	assert common_prefix([u32(1)], [u32(2), 2]) == 0
	assert common_prefix([]u32{}, [u32(1)]) == 0
}

fn test_system_slot_is_reserved() {
	mut idx := Index{}
	system := idx.add(64, true, u32(1))
	assert system == 0
	assert idx.slots[0].valid
	assert idx.has(64, true)

	turn1 := idx.add(128, false, u32(1))
	assert turn1 == 1
	// The turn ring has one slot: the latest turn replaces the previous one.
	turn2 := idx.add(192, false, u32(1))
	assert turn2 == 1
	assert idx.slots[1].pos == 192
	// The system snapshot survives turn overwrites.
	assert idx.slots[0].valid
	assert idx.has(64, true)
}

fn test_best_at_or_before_and_invalidations() {
	mut idx := Index{}
	idx.add(64, true, u32(1))
	idx.add(128, false, u32(1))
	idx.add(192, false, u32(1)) // replaces the turn slot

	assert idx.best(200)? == 1
	assert idx.best(192)? == 1
	assert idx.best(127)? == 0
	assert idx.best(63) == none

	idx.invalidate_after(128)
	assert idx.best(200)? == 0
	assert idx.has(64, true)
	assert !idx.has(192, false)
}

fn test_duplicate_positions_are_reused() {
	mut idx := Index{}
	a := idx.add(50, false, u32(1))
	b := idx.add(50, false, u32(1))
	assert a == b
}

fn test_short_turn_does_not_evict_long_snapshot() {
	mut idx := Index{}
	assert idx.add(64, true, u32(1)) == 0
	assert idx.add(1000, false, u32(1)) == 1
	// A short auxiliary request must not replace the long conversation.
	assert idx.add(50, false, u32(1)) == -1
	assert idx.slots[1].pos == 1000
	// A longer turn still replaces it.
	assert idx.add(2000, false, u32(1)) == 1
	assert idx.slots[1].pos == 2000
}

fn test_pinned_turn_survives_eviction() {
	mut idx := Index{}
	assert idx.add(64, true, u32(1)) == 0
	assert idx.add(100, false, u32(1)) == 1
	assert idx.pin(1, true)
	// A longer turn cannot evict a pinned slot.
	assert idx.add(200, false, u32(1)) == -1
	assert idx.slots[1].pos == 100
	assert idx.slots[1].pinned
	assert idx.pin(1, false)
	assert idx.add(200, false, u32(1)) == 1
	assert idx.slots[1].pos == 200
	assert !idx.slots[1].pinned
}

fn test_pin_survives_system_replace_and_drop_frees_slot() {
	mut idx := Index{}
	idx.add(64, true, u32(1))
	assert idx.pin(0, true)
	idx.add(32, true, u32(1))
	assert idx.slots[0].pinned
	assert idx.add(100, false, u32(1)) == 1
	assert idx.drop(1)
	assert !idx.slots[1].valid
	assert idx.add(200, false, u32(1)) == 1
	assert idx.slots[1].pos == 200
	assert !idx.drop(5)
	assert !idx.pin(5, true)
}

fn test_other_shape_cannot_downgrade_system_slot() {
	mut idx := Index{}
	assert idx.add(3814, true, u32(0xaaaa)) == 0
	// A shorter, different shape (e.g. a summarization system prompt) must not
	// take over the primary system snapshot.
	assert idx.add(1313, true, u32(0xbbbb)) == -1
	assert idx.slots[0].pos == 3814
	assert idx.slots[0].shape == u32(0xaaaa)
	// A pinned primary rejects even a larger different shape.
	assert idx.pin(0, true)
	assert idx.add(9000, true, u32(0xcccc)) == -1
	assert idx.slots[0].pos == 3814
	// Unpinned, a strictly larger shape may promote itself.
	assert idx.pin(0, false)
	assert idx.add(9000, true, u32(0xcccc)) == 0
	assert idx.slots[0].pos == 9000
	assert idx.slots[0].shape == u32(0xcccc)
}

fn test_turn_snapshots_are_shape_stamped() {
	mut idx := Index{}
	assert idx.add(3814, true, u32(1)) == 0
	assert idx.add(14982, false, u32(1)) == 1
	assert idx.slots[1].shape == u32(1)
	// Same position but a different shape is not treated as the same snapshot,
	// and the ring refuses to replace an equal-length turn.
	assert idx.add(14982, false, u32(2)) == -1
	assert idx.slots[1].shape == u32(1)
	// A longer turn of the primary shape still rotates the ring.
	assert idx.add(16000, false, u32(1)) == 1
	assert idx.slots[1].pos == 16000
	assert idx.slots[1].shape == u32(1)
}
