module uds

import json2
import net.unix
import os
import time

const test_socket = '/tmp/qwen4-uds-test.sock'
const test_tokenizer = '/tmp/qwen4-uds-test.bin'

fn u32_bytes(value u32) []u8 {
	return [u8(value & 0xff), u8((value >> 8) & 0xff), u8((value >> 16) & 0xff), u8((value >> 24) & 0xff)]
}

fn entry_bytes(id u32, flags u32, payload []u8) []u8 {
	mut out := u32_bytes(id)
	out << u32_bytes(flags)
	out << u32_bytes(u32(payload.len))
	out << payload
	return out
}

fn write_test_tokenizer() ! {
	mut blob := 'QWEN4TK1'.bytes()
	blob << u32_bytes(1) // version
	blob << u32_bytes(5) // entry count
	blob << u32_bytes(0) // reserved
	// Ordinary byte-level token "H" -> 0x48.
	blob << entry_bytes(10, 0, 'H'.bytes())
	// Ordinary byte-level token for space: U+0120 maps back to 0x20.
	blob << entry_bytes(11, 0, [u8(0xc4), 0xa0])
	// Added tokens: split the UTF-8 encoding of U+4E16 (E4 B8 96) across two.
	blob << entry_bytes(100, 1, [u8(0xe4), u8(0xb8)])
	blob << entry_bytes(101, 1, [u8(0x96)])
	blob << entry_bytes(102, 1, 'hi'.bytes())
	os.write_bytes(test_tokenizer, blob)!
}

fn read_line(mut c unix.StreamConn) string {
	mut out := ''
	mut byte := []u8{len: 1}
	for {
		n := c.read(mut byte) or { return out }
		if n <= 0 {
			return out
		}
		out += byte[..n].bytestr()
		if out.contains('\n') {
			return out
		}
	}
	return out
}

fn test_utf8_buffer_joins_split_sequences() {
	mut b := Utf8Buffer{}
	first := b.feed([u8(0xe4), u8(0xb8)])
	assert first.len == 0
	second := b.feed([u8(0x96)])
	assert second.bytestr() == '世'
	third := b.feed('ok'.bytes())
	assert third.bytestr() == 'ok'
}

fn test_detokenizer_reads_binary_vocab() ! {
	write_test_tokenizer()!
	d := Detokenizer.load(test_tokenizer)!
	assert d.decode_id(10).bytestr() == 'H'
	assert d.decode_id(11).bytestr() == ' '
	assert d.decode_id(100) == [u8(0xe4), u8(0xb8)]
	assert d.decode_id(101) == [u8(0x96)]
	assert d.decode_id(102).bytestr() == 'hi'
	os.rm(test_tokenizer) or {}
}

fn test_real_tokenizer_if_present() ! {
	mut path := 'build/tokenizer.bin'
	if !os.exists(path) {
		path = '../build/tokenizer.bin'
		if !os.exists(path) {
			return
		}
	}
	d := Detokenizer.load(path)!
	mut b := Utf8Buffer{}
	mut out := ''
	for id in [9419, 11, 1814, 0] {
		out += b.feed(d.decode_id(u32(id))).bytestr()
	}
	assert out == 'Hello, world!'

	// Unicode, emoji and a special-token triple through the real vocabulary.
	mut b2 := Utf8Buffer{}
	mut out2 := ''
	for id in [71, 17951, 379, 220, 96748, 10838, 248, 222, 220, 248068, 19290, 248069] {
		out2 += b2.feed(d.decode_id(u32(id))).bytestr()
	}
	assert out2 == 'héllo 世界 🚀 <think>reason</think>'
}

fn test_large_generate_frame_decodes() ! {
	mut ids := []u32{len: 30512}
	for i in 0 .. ids.len {
		ids[i] = u32(i * 7 + 1)
	}
	frame := WireFrame{
		op:                'generate'
		req_id:            'req_large'
		prompt:            'x'.repeat(120000)
		prompt_ids:        ids
		snapshot_at:       3814
		temperature:       0.7
		top_p:             0.95
		top_k:             20
		max_tokens:        2048
		stop:              ['<|im_end|>']
		preserve_thinking: true
		protocol:          1
	}
	enc := json2.encode(frame)
	assert enc.len > 300_000
	back := json2.decode[WireFrame](enc)!
	assert back.req_id == 'req_large'
	assert back.prompt_ids.len == 30512
	assert back.prompt.len == 120000
	assert back.max_tokens == 2048
	assert back.prompt_ids[30511] == ids[30511]
}

fn test_large_generate_frame_over_socket() ! {
	write_test_tokenizer()!
	defer {
		os.rm(test_tokenizer) or {}
		os.rm(test_socket) or {}
	}
	mut s := new_server(Config{
		socket_path:    test_socket
		tokenizer_path: test_tokenizer
		meta:           Meta{
			model_id:       'qwen4-test'
			quant:          'Q4_0'
			max_ctx:        32768
			engine_version: 'test'
		}
	})!
	defer {
		s.stop()
	}
	time.sleep(50 * time.millisecond)
	mut c := unix.connect_stream(test_socket)!
	defer {
		c.close() or {}
	}
	_ := read_line(mut c)

	mut ids := []u32{len: 30512}
	for i in 0 .. ids.len {
		ids[i] = u32(i * 3 + 2)
	}
	frame := WireFrame{
		op:                'generate'
		req_id:            'req_big'
		prompt:            'y'.repeat(120000)
		prompt_ids:        ids
		snapshot_at:       3814
		temperature:       0.7
		top_p:             0.95
		top_k:             20
		max_tokens:        2048
		stop:              ['<|im_end|>']
		preserve_thinking: true
		protocol:          1
	}
	enc := json2.encode(frame)
	assert enc.len > 250_000
	c.write_string(enc + '\n')!

	event := s.next_event() or { panic('no request event') }
	assert event.kind == .request
	assert event.req.req_id == 'req_big'
	assert event.req.prompt_ids.len == 30512
	assert event.req.prompt_ids[30511] == ids[30511]
}

fn test_cache_command_roundtrip() ! {
	write_test_tokenizer()!
	defer {
		os.rm(test_tokenizer) or {}
		os.rm(test_socket) or {}
	}
	mut s := new_server(Config{
		socket_path:    test_socket
		tokenizer_path: test_tokenizer
		meta:           Meta{
			model_id:       'qwen4-test'
			quant:          'Q4_0'
			max_ctx:        8192
			engine_version: 'test'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	})!
	defer {
		s.stop()
	}

	time.sleep(50 * time.millisecond)
	mut c := unix.connect_stream(test_socket)!
	defer {
		c.close() or {}
	}
	meta := read_line(mut c)
	assert meta.contains('"op":"meta"')

	c.write_string('{"op":"cache","cmd_id":"c1","action":"pin","slot":1}\n')!
	event := s.next_event() or { panic('no event') }
	assert event.kind == .command
	assert event.cmd.cmd_id == 'c1'
	assert event.cmd.action == 'pin'
	assert event.cmd.slot == 1
	assert event.cmd.id == ''

	// Disk-tier actions target a snapshot id instead of a RAM slot.
	c.write_string('{"op":"cache","cmd_id":"c2","action":"load","id":"turn-64-1a2b3c4d"}\n')!
	event2 := s.next_event() or { panic('no second event') }
	assert event2.kind == .command
	assert event2.cmd.action == 'load'
	assert event2.cmd.id == 'turn-64-1a2b3c4d'

	// Retention policy updates carry numeric overrides.
	c.write_string('{"op":"cache","cmd_id":"c3","action":"policy","budget_mb":4096,"ttl_h":24,"high_water_pct":85}\n')!
	event3 := s.next_event() or { panic('no third event') }
	assert event3.cmd.action == 'policy'
	assert event3.cmd.budget_mb == 4096
	assert event3.cmd.ttl_h == 24
	assert event3.cmd.high_water_pct == 85

	mut disk := [64]DiskSnapInfo{}
	disk[0] = DiskSnapInfo{
		id:      'turn-64-1a2b3c4d'
		pos:     64
		system:  false
		pinned:  true
		bytes:   443
		created: 1700000000
		mtime:   1700000001
		tokens:  64
	}
	s.send_cache_state(CacheState{
		cmd_id:            'c1'
		ok:                true
		action:            'pin'
		slot_count:        2
		budget_bytes:      1024
		live_pos:          100
		cached:            100
		disk_snapshots:    disk
		disk_count:          1
		disk_bytes:          443
		disk_budget_bytes:   2048
		disk_ttl_secs:       86400
		disk_high_water_pct: 90
		disk_low_water_pct:  80
		disk_dir:            '/tmp/qwen4-kv'
	})
	line := read_line(mut c)
	assert line.contains('"op":"cache_state"')
	assert line.contains('"cmd_id":"c1"')
	assert line.contains('"ok":true')
	assert line.contains('"slot_count":2')
	assert line.contains('"live_pos":100')
	assert line.contains('"disk_count":1')
	assert line.contains('"disk_bytes":443')
	assert line.contains('"disk_budget_bytes":2048')
	assert line.contains('"disk_ttl_secs":86400')
	assert line.contains('"disk_high_water_pct":90')
	assert line.contains('"disk_low_water_pct":80')
	assert line.contains('"disk_dir":"/tmp/qwen4-kv"')
	assert line.contains('"id":"turn-64-1a2b3c4d"')
	assert line.contains('"tokens":64')
}

fn test_server_emits_meta_tokens_and_done() ! {
	write_test_tokenizer()!
	defer {
		os.rm(test_tokenizer) or {}
		os.rm(test_socket) or {}
	}
	mut s := new_server(Config{
		socket_path:    test_socket
		tokenizer_path: test_tokenizer
		meta:           Meta{
			model_id:       'qwen4-test'
			quant:          'Q4_0'
			max_ctx:        8192
			engine_version: 'test'
			think_open:     '<think>'
			think_close:    '</think>'
		}
	})!
	defer {
		s.stop()
	}

	time.sleep(50 * time.millisecond)
	mut c := unix.connect_stream(test_socket)!
	defer {
		c.close() or {}
	}

	meta := read_line(mut c)
	assert meta.contains('"op":"meta"')
	assert meta.contains('"model_id":"qwen4-test"')

	c.write_string('{"op":"generate","req_id":"r1","prompt_ids":[1,2,3],"temperature":0.7,"max_tokens":8,"protocol":1}\n')!
	req := s.next_request() or { panic('no request') }
	assert req.req_id == 'r1'
	assert req.prompt_ids == [u32(1), u32(2), u32(3)]
	assert req.max_tokens == 8

	s.send_token(req.req_id, 100, true, 10, 50)
	s.send_token(req.req_id, 101, true, 11, -1)
	s.send_token(req.req_id, 102, true, 12, -1)
	s.send_done(req.req_id, 'stop', 3, 3, 5)

	mut frames := []string{}
	for {
		line := read_line(mut c)
		frames << line
		if line.contains('"op":"done"') {
			break
		}
	}
	joined := frames.join('')
	assert joined.contains('"text":"世"')
	assert joined.contains('"kv_hit_pct":50')
	assert joined.contains('"text":"hi"')
	assert joined.contains('"reason":"stop"')

	// Cancellation targets only the active request id.
	c.write_string('{"op":"generate","req_id":"r2","prompt_ids":[4],"temperature":0.7,"max_tokens":8}\n')!
	req2 := s.next_request() or { panic('no second request') }
	assert req2.req_id == 'r2'
	c.write_string('{"op":"cancel","req_id":"r2"}\n')!
	time.sleep(50 * time.millisecond)
	assert s.cancelled()
}
