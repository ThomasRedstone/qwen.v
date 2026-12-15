/*
 * Research tech tree for Qwen4-35B-A3B on a 4 GB GTX 1050 Ti + i7-8750H.
 *
 * Snapshot: feature/gguf-iq3-xxs @ 115603a, 2026-12-12.
 * Decode deltas use the clean, non-double-counted additive model:
 *   base 75.8 ms + per-node deltas, with C1 worth only -1.5 ms when D1 is
 *   also on the path (linear K-quants replace the IQ3_S gate/up stream).
 * Prefill/TTFT and trap rows are measured or calibrated research figures,
 * not new benchmarks. See techtree/README.md for provenance.
 */
(function (global) {
  const DATA = {
    meta: {
      title: "Qwen4-35B-A3B // GP107 Research Tech Tree",
      subtitle: "4 GB GTX 1050 Ti + i7-8750H · GGUF IQ3_XXS path",
      snapshot: "2026-12-15",
      branch: "main",
      head: "e0e6adc",
      model: "Qwen4-35B-A3B IQ3_XXS (GGUF, GSQ RCO)",
      baseline: {
        decodeMs: 75.8,
        decodeTps: 13.2,
        prefillTps: 13.8,
        ttft2kS: "~148",
        vramMiB: 3650,
        rssGiB: 2.7,
        ppl: 2.276
      },
      canonicalNote:
        "T1 Decode, T2 Prefill, and T3 KV Cache & Long Context are zero-delta root phase baselines in their own left column. Decode uses the clean additive model (75.8 ms base for both engines) + per-node deltas. Prefill uses the same pattern: engine prefillBaseMs (GGUF 78.37 ms/tok = 12.8 t/s; `.q4e` 27.66 ms/tok = 36.2 t/s @2K) plus each taken node's prefillDeltaMs, with 2K TTFT = 2,048 x ms/tok; A2 is a cache-hit warm-TTFT overlay rather than a steady-state per-token delta. T3 is a zero-delta root for KV-cache residency and long-context reach; A8 Sparse QSA KV Ring depends on T3 rather than T1/T2. The engine switch filters nodes/presets and shows each engine's measured baseline separately; `.q4e` decode deltas are not yet re-anchored to its 49.9 ms measured baseline. Prefill/TTFT and trap rows are measured or calibrated research figures, not new benchmarks.",
      engines: {
        gguf: {
          id: "gguf",
          name: "GGUF IQ3_XXS",
          short: "GGUF",
          quantLabel: "IQ3_XXS",
          maxCtx: 32768,
          modelBaseMs: 75.8,
          prefillBaseMs: 78.37,
          warmTtftS: 0.133,
          baselineNodes: ["T1", "T2", "A1", "A2", "B5"],
          note:
            "Zero-copy IQ3_XXS: quality and low-anon-RSS path. Measured 11.73 tok/s, PPL 2.276, 10.26 GB total RSS.",
          measured: { decodeMs: 85.2, decodeTps: 11.73, ppl: 2.276, rssGb: 10.26, rssAnonGb: 2.7, vramMiB: 3646 }
        },
        q4e: {
          id: "q4e",
          name: ".q4e (Q3_K)",
          short: ".q4e",
          quantLabel: "Q3_K",
          maxCtx: 32768,
          modelBaseMs: 75.8,
          prefillBaseMs: 27.66,
          warmTtftS: 2.44,
          baselineNodes: ["T1", "T2", "A2", "A7", "B6a", "B6b", "B6c", "B7.1", "B7.2", "B8", "C2"],
          note:
            "Fast path: scorecard 20.05 tok/s (pre-C2 default); quiet-host default after C2 + B1 is ~27.2 tok/s. Current baseline includes landed A7 + B6a–B6c (407d8e5, 530b8c5, 11de762) + B7.1 (4cbec65) + B7.2 (82e49ea) + quant_kv_q8 fix (763a8a2) + B8a/B8b (2622a68, e0e6adc; B8c remaining): measured prefill on e0e6adc 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s (11.09 / 42.29 / 96.17 s; 5.42 / 5.16 / 5.85 ms/tok; 8K 194.4 w/o n_out ≥ 64 guard; pin=1440, gate0 179/179). B8a cut ple to 0.09 / 0.03 / 0.01 ms/tok with double-buffered pinned host staging + io_uring next-chunk prefetch; B8b fused bit-exact HC prefill cut hc 4.5× (~2.28 → ~0.51 ms/tok). Deltas are still anchored to the 75.8 ms research model.",
          measured: { decodeMs: 49.9, decodeTps: 20.05, prefillTps2k: 184.7, ppl: 2.519, rssGb: 13.94, rssAnonGb: 13.82, vramMiB: 3640 }
        }
      },
      defaultEngine: "gguf"
    },

    branches: [
      {
        id: "A",
        name: "Prefill & UX",
        desc: "TTFT, prefix reuse, chunked prefill, speculative decode"
      },
      {
        id: "B",
        name: "GPU Core",
        desc: "SoA repack, launch overhead, K-quant decode"
      },
      {
        id: "C",
        name: "CPU MoE & Cache",
        desc: "AVX2 expert batching, adaptive LRU, pinning"
      },
      {
        id: "D",
        name: "Quant & Arch",
        desc: "Imatrix linear RCO, 40-layer endgame"
      }
    ],

    progress: {
      updated: "2026-12-15",
      head: "e0e6adc",
      gates: "gate0 179/179 · test_gguf 22/22 · G1.1 libcuda-only · gpu_parity PASS (qsa clean q8_flat parity; prefill PASS) · determinism bit-identical · C2 default-on bit-exact · B1/B6a/B6b/B6c/B7.1/B7.2/B8a/B8b bit-exact · B7.2 cos = 1.0000000 · pin = 1440/10240 preserved · measured prefill baseline e0e6adc: 2K 184.7 (5.42 ms/tok) / 8K 193.7 (5.16) / 16K 170.4 (5.85) tok/s · QWEN4_PIN_DYNAMIC=0 attribution · ~75 s Max-Q clock-throttle diagnostic · B8c next",
      headline:
        "B8a (2622a68) + B8b (e0e6adc) landed bit-exact (B8 partially landed, B8c remaining): B8a double-buffered pinned host PLE staging + io_uring next-chunk prefetch cut ple to 0.09 / 0.03 / 0.01 ms/tok; B8b fused HC prefill cut hc 4.5× (~2.28 → ~0.51 ms/tok). Measured .q4e prefill on e0e6adc: 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s (11.09 / 42.29 / 96.17 s; pin 1440, gate0 179/179). Next B8c (Block-16 FA2 + __dp4a QK^T QSA attend; projects ~230 t/s cool, pushes 16K under ~75 s).",
      summary:
        "A1 (2f54603) measured prefill 12.76→13.80 tok/s, bit-identical. A2 (7ba35b8) warm TTFT 0.133 s vs 45.49 s cold, hit=99%, VRAM unchanged. A2.1 (8a6ed9c) adds token-keyed snapshots, positional QSA KV + indexer K, longest-prefix eviction, EINTR retries, GGUF ctx auto-size, and HUD pipeline. Phase 6a-1 (20760eb) groups GGUF MoE by expert bit-identically (27/27). Phase 6a (ad79bed) wires layer-major chunk prefill but is a measured NO-GO: on real IQ3_XXS (512-token prompt, ctx 4096) pin-ON chunking is reproducibly ~22% slower (10.09→8.00→7.91 tok/s at chunk 1/128/256), while pin-OFF is within noise (8.81 vs 7.94, 5.62 vs 6.96, 9.58 vs 8.94 across load levels). The isolated grouped kernel is only 5.4% faster at B=256, and amortization saturates at M≈8. Greedy tokens are bit-identical; VRAM 3,650–3,658 MiB. Gates at ad79bed: gate0 170/170, test_gguf 22/22, G1.1, parity, determinism. 6b not greenlit; chunking stays opt-in (default 1). Phase 7a (9cf2027) adds qwen4_gemv_gguf_q8_0_wide for [8192,260]: 39.6→70.2 GB/s, −1.99 ms/tok, 38 regs, 0 spills, cos=1.0000000. Phase 7b (2a1c22a) fuses the HC glue into qwen4_hc_norm_quant/down_split/sig_reduce (646→325 launches, −1.47 ms/tok mean A/B, 56/52/28 regs, 0 spills). Combined −3.45 ms/tok (13.2–13.5 → ~13.8–14.2 tok/s quiet); hc 9.40→~6–7 ms. Gates: gate0 170/170, G1.1 clean, gpu_parity all PASS, make determinism bit-identical. Phase 7c (f6dc4b2) is in: 2× c-unroll + fused gate+up, bit-identical, 0 spills. bench-iq 36.2→34.6 ms (−4.4%) only when cache-resident; real IQ3_XXS moe_cpu 38.48/40.07→38.68/40.34 ms (neutral), so CPU streaming is DRAM/TLB-bound at ~38.5–40 ms (~7.3–7.6 GB/s). Prefetch was neutral and dropped. GGUF CPU side is closed, as are GGUF GPU (−3.45 ms; ~0.1 ms left) and GGUF prefill (6a NO-GO; A2/A3 warm cache). Final scorecard (cd42a83): GGUF 11.73 tok/s / cold 41.77 s / warm 6.13 s / 10.26 GB RSS / PPL 2.276 vs .q4e 20.05 tok/s / 13.82 s / 2.44 s / 13.94 GB / 2.519. Static route calibration is closed: balanced (4ef7961) and 27-seed + blend (9ade1bd) all lose to shipped on the held-out mean, so build/route_cal.json stays. C2 (fff7706) replaces static pinning with a deterministic sliding-window LRU: coverage 29.5→62.9% @4k / 28.5→62.7% @32k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s (+7% mean, code +11–21%); bit-exact, 0 extra VRAM, ~5.2 MiB pinned staging at K=2. Default-on in 766de48 (QWEN4_PIN_DYNAMIC=1, QWEN4_DYN_K=2; =0 restores static). B1a (528f202) fuses HC/shared glue and B1b (77dab05) batches routed MoE gate/up/swiglu/combine: launches ~2,140→~1,860→~340, gate+up 33.5→42.3 GB/s, quiet decode 26.02→27.19 tok/s (+4.5%), bit-exact. D1 tooling landed (0f4c7dd plan, d4520be C/OpenMP imatrix Q4_0/Q3_K quantisers, 3a567e9 packer --core-only/--imatrix; gate0 178) with collector + 60 GB pack pending. A7 tail-alias (5b19ac8) measured; B7.1 register-tiled MMQ (4cbec65; B7.2 landed 82e49ea) and B6a batched QSA indexer/topk512 (407d8e5, bit-exact, 0 new VRAM) land prefill 2K 42.9 tok/s [23.28 ms/tok] / 16K 37.8 [26.45 ms/tok, attn 13.36→6.53, −6.83]. B6b batched QSA sparse attention + batched head_norm/RoPE and Q8_0 KV append landed in 530b8c5: qwen4_head_norm_rope_batch (bit-diff 0), qwen4_qsa_kv_append_q8_batch (byte-exact), qwen4_qsa_attend_q8_batch (8-split exact lane arithmetic, 16 KiB smem dequant tile, 45 regs/0 spills/4 CTAs/SM, bit-diff 0), qwen4_qsa_reduce_gate_batch (28 regs); scratch aliases dead pv.ydelta_dev (16 MiB, ~8.49 MiB used, 0 new VRAM, pin 1440). Bit-identical to old prefill; 2K tokens 18,15 at 42.4 tok/s [23.55 ms/tok, hc 7.49, attn 5.21, moe 10.47, ple 0.38] under load ~3; 16K tokens 15,15 at 30.2 tok/s [33.09 ms/tok, hc 11.57, attn 5.40, moe 15.58, ple 0.54] under load ~9.6 (~4.2 ms/tok normalized vs 6.53 before). B6c (batched HC/GDN/router/PLE) landed in 11de762: final tree prefill 2K 52.0 tok/s [19.23 ms/tok, moe 15.54] / 8K 38.7 [moe 22.33] / 16K 33.5 [moe 25.81], golden tokens 18,15 / 7721,26125 / 15,15, pin 1440. quant_kv_q8 in-place K block-0 aliasing fixed in 763a8a2 (CPU stages each 32-element source block; GPU mirror removed; parity checks clean q8_flat); golden tokens unchanged. Gates: gate0 179, test_gguf 22/22, G1.1, gpu_parity all PASS, determinism bit-identical. B7.1 verification: 54/53 regs 0 spills 4 CTAs/SM; gate0 179, parity cos=1.0, determinism bit-identical; 2K 41.4–42.9 tok/s, 16K 35.3–37.8; DMA ring ev_sync 8.16 of 10.48 ms/tok MoE = GPU compute backpressure, not ring/PCIe. Measured prefill baseline at 763a8a2 (bit-exact, pin = 1440, 179/179 gate0): 2K 52.0 tok/s (18,15), 8K 38.7 tok/s (7721,26125), 16K 33.5 tok/s (15,15). Synchronized attribution (QWEN4_PIN_DYNAMIC=0): cool 2K 19.892 ms/tok = routed moe_pass1+pass2 8.833 ms (44.4%, 228 GF/s) + dense Q4_0 (gdn_dense + qsa_dense + moe_shared) 5.373 ms (27.0%, ~550 GF/s) → both GEMMs 71.4%; remaining non-GEMM floor 5.69 ms (hc 2.28, qsa_attend 1.34, ple 1.15, gdn_core 0.34, router 0.15, qsa_index 0.009). At 16K (29.182 ms/tok, 1.47x of 2K) qsa_index is only 0.122 ms/tok (0.4%). Max-Q clock-throttle diagnostic (1 s nvidia-smi trace): 2K sustains 1,628 MHz avg (82°C max); 16K (494 s) holds 1,620–1,657 MHz for ~75 s (84–89°C peak), then drops to ~721–999 MHz (897 MHz post-drop / 1,012 MHz run avg; clocks.mem steady 3,504 MHz). The 1,628/1,012 = 1.61x clock ratio matches the 1.55–1.64x inflation across every context-independent stage (29.18/1.61 ≈ 18.1 ms/tok clock-normalized) → B6a–B6c achieved flat O(1) context scaling; ~90% of the 2K→16K gap is Max-Q throttling (minor qsa_attend 1.81x KV locality = ~0.3–0.4 ms/tok). B6a cut qsa_index to 0.009 ms/tok (2K) / 0.122 ms/tok (16K, 0.4%). B7.1 isolated gains: gemm_q3k +27% at M = 16/64 (196.8 → 251.1 GF/s raw, 229.9 GF/s chain; in-situ 2K ~228 GF/s = 2.3% of GP107's 10.0 TOPS __dp4a peak @ 1,628 MHz); gemm_q4_0_soa +15–20% large (~551–568 GF/s), +62% small-K (228.5 → 370.1 GF/s). B7.2 landed in 82e49ea (2D register-tiled + SMEM-staged __dp4a MMQ; measured 2K 131.9 / 8K 134.7 / 16K 93.5 tok/s). B7.2 landed in 82e49ea (qwen4_gemm_q4_0_soa_2d 72 regs / 3,840 B SMEM / 0 spills / 3.07–3.48 TOPS warm [2.31–2.62 TOPS @ 1.33 GHz]; qwen4_gemm_q3k_2d cnt > 8, 80 regs / 10,880 B SMEM / 0 spills / 1.20–1.30 TOPS; cos = 1.0000000, pin == 1440, gate0 179/179). Measured end-to-end prefill on 82e49ea: 2K 131.9 tok/s (15.53 s, 7.55 ms/tok; 135.2 inst.), 8K 134.7 tok/s (60.82 s, 7.40 ms/tok — 3.61× over 37.3, clears 75 s boost window), 16K 93.5 tok/s (175.18 s, 10.67 ms/tok; 101.0 inst. — 2.8× over 33.5, chunks 1–5 at boost). N = 8 DMA ring skipped: chunks 6–8 event_sync doubling 1.07 → 2.16 ms/tok confirms compute-paced, not PCIe-saturated. B7.2 prefillDeltaMs -11.68 (19.23 → 7.55 ms/tok @2K); A9 rebalanced to -0.56 remainder so Prefill Endgame remains 6.99 ms/tok @2K at 82e49ea. B8a landed in 2622a68: double-buffered pinned host PLE staging (2 × 5 MiB h_ple_batch + 256 KiB h_ple_rows, 0 extra VRAM) with background io_uring chunk c+1 prefetch keyed by prefill_chunk_tag; cut ple to 0.09 / 0.03 / 0.01 ms/tok (2K 139.5 t/s, 8K 142.5 t/s, 16K 101.9 t/s [−14.5 s], bit-exact). B8b landed in e0e6adc: fused bit-exact Hyper-Connections prefill (qwen4_hc_post_norm_quant_batch 46 regs, qwen4_hc_down_2d 72 regs + qwen4_hc_down_combine 27 regs, qwen4_hc_up_2d 64 regs, qwen4_hc_reduce_quant_batch 56 regs; all 0 spills, mism = 0, aliased in pv.ydelta_dev, 0 extra VRAM); cut hc 4.5× (~2.28 → ~0.51 ms/tok). Measured on e0e6adc (pin = 1440, 179/179 gate0, both qwen4_gp107 and qwen4_serve rebuilt): 2K 184.7 tok/s (11.09 s), 8K 193.7 tok/s (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 tok/s (96.17 s, 5.85 ms/tok). B8 prefillDeltaMs -2.14 (7.55 → 5.41 ms/tok @2K), decodeDelta 0, pin = 1440 preserved. B8c remaining (candidate): Block-16 FlashAttention-2 + __dp4a Q(Q8_1) × K(Q8_0) QK^T + n_splits = 2 QSA sparse attention (qsa_attend ~1.34 → ~0.45 ms/tok, KLD-gated cos >= 0.9999), projecting cool ~230 tok/s and pushing 16K under the ~75 s boost cliff (~69–71 s / ~225+ tok/s).",
      milestones: [
        {
          id: "P1",
          title: "Hit-rate instrumentation + held-out report",
          status: "done",
          evidence: "06d9fee · docs/PIN_HITRATE.md",
          detail:
            "Added pin_hits/pin_total/ncpu_hist to .q4e and GgufProf counters to GGUF. Counters reset after prefill, so reported hit rates are decode-only."
        },
        {
          id: "P2",
          title: "Stale-artifact root cause + degenerate-stream guard",
          status: "done",
          evidence: "hitrate.py canonical CORE",
          detail:
            "build/full/qwen4_core.q4e was a stale Dec-9 copy that decoded '!' every step, collapsing every prompt to one route. The harness now resolves QWEN4_HOME (canonical $QWEN4_HOME/qwen4_core.q4e) and aborts on a single-token decode."
        },
        {
          id: "P3",
          title: "Canonical CORE_BIN default + determinism",
          status: "done",
          evidence: "40392ce · main d65abdb",
          detail:
            "CORE_BIN uses $(QWEN4_HOME); make -n determinism expands to $QWEN4_HOME/qwen4_core.q4e. The canonical determinism gate is now bit-identical (G5.2 PASS) on main d65abdb."
        },
        {
          id: "P4",
          title: "Balanced router-frequency trace",
          status: "done",
          evidence: "b3dd507 · tools/data/iq3_router_freq.txt",
          detail:
            "Re-traced on a fresh 1:1:1 prose/code/math corpus (1,500 tokens, 3,899 entries, 204,000 selections). Held-out mean coverage rose 14.2→23.0% at 4k and 11.3→19.2% at 32k. At 4k prose hit 13.7→36.4%, math 28.9→69.7%, code 58.0→56.2%."
        },
        {
          id: "P5",
          title: "Partial-IQ3_S pinning",
          status: "candidate",
          evidence: "Only 17/40 layers are full-IQ3_S",
          detail:
            "Highest-ROI next step on existing disk: single-projection GPU kernels for the 14 partial-IQ3_S layers (mostly down-only). No new quant formats. Earlier <2 ms ROI at 4k; at 32k the pin math changes and coverage grows."
        },
        {
          id: "P6",
          title: "Linear RCO R2/R3 build",
          status: "blocked",
          evidence: "60.16 GB BF16 / 33 shards; 22 GB free; kernels missing",
          detail:
            "Cannot build here: _shards/ is empty, no BF16 source, .q4e supports only Q4_0/Q3_K experts, and GGUF Q6_K is AoS. Not the cheapest next win."
        },
        {
          id: "P7",
          title: "Closing regression tests",
          status: "done",
          evidence: "tools/tests/test_gguf.py",
          detail:
            "test_gguf_eval_nll and test_serve_emits_first_token already exist (91aca46) and were covered by the 160/160 gate0 run."
        },
        {
          id: "P8",
          title: "QWEN4_HOME configuration layer",
          status: "done",
          evidence: "40392ce · .env.example · tools/qwen4_home.py",
          detail:
            "Single artifact-directory variable. Local .env is gitignored; the resolver falls back to ~/qwen4; Makefile, chat.py, bench_router_skew.py, export_tokenizer.py, and docs now use QWEN4_HOME. No tracked absolute home-path literals remain; 12 gitignored build/eval + build/ref harness scripts still carry literals."
        },
        {
          id: "P9",
          title: "Config verification + Engram default",
          status: "done",
          evidence: "40392ce · chat.py --gguf",
          detail:
            ".env and .env.example are unquoted; make -n determinism expands cleanly and qwen4_home.py returns the canonical core. chat.py --gguf without --engram resolves the sibling qwen4_engram.bin; the engine boots READY engram=true layers=40 gdn=30 qsa=10 pin=912 and a real end-to-end run is clean."
        },
        {
          id: "P10",
          title: "Post-merge gates on main",
          status: "done",
          evidence: "main d65abdb",
          detail:
            "make driver SELFTEST PASS / G1.1 libcuda-only; gpu_parity all PARITY PASS; gate0 160/160; determinism G5.2 bit-identical on the canonical core via .env. The conftest src-subdir fix was already in 115603a, an ancestor of 40392ce."
        },
        {
          id: "P11",
          title: "Branch / main merge state",
          status: "done",
          evidence: "f2ee9dd · main d65abdb",
          detail:
            "feature/gguf-iq3-xxs tip is f2ee9dd (techtree) above 40392ce; main included it at d65abdb. A1 then landed on main as 2f54603. To merge without techtree, stop at 40392ce."
        },
        {
          id: "P12",
          title: "A1 skip lm_head on prompt tokens",
          status: "done",
          evidence: "2f54603 · src/gguf_model.v · src/serve_uds.v",
          detail:
            "forward_token(tok, temp, need_logits=false) advances KV/GDN/PLE but skips gguf_hc_final + gguf_head. Wired into --gguf-gen, --gguf-profile, --gguf-serve, and the UDS GGUF arm; logits/NLL/router-trace keep it on. Real 256-token prompt: 24/24 tokens bit-identical, prefill 12.76→13.80 tok/s, head=7.36 ms/token. test_gguf 19/19, gate0 160/160."
        },
        {
          id: "P13",
          title: "A2 prefix cache implementation",
          status: "done",
          evidence: "7ba35b8 · src/gguf_model.v · src/serve_uds.v",
          detail:
            "GGUF PrefixCache uses dynamic PrefixSizes and the .q4e snapshot logic. Measured on a 512-token shared prefix: restore hit=99%, warm TTFT 0.133 s vs 45.49 s cold, emitted text identical, VRAM unchanged at 3,650 MiB. 20/20 test_gguf.py, gate0 161/161 at that commit. State-only snapshot was 63.10 MiB/slot."
        },
        {
          id: "P14",
          title: "A2.1/A3 prefix snapshots + EINTR",
          status: "done",
          evidence: "8a6ed9c · src/prefix_cache.v · src/engram_io.v · src/serve_uds.v",
          detail:
            "Token-keyed snapshots add positional QSA KV + indexer K, longest-prefix eviction, lcp/diverge logging, and a structured prefix UDS frame. EINTR is retried in io_uring_enter/pread; internal errors keep snapshots and clear only the live prefix. GGUF auto-sizes ctx from the VRAM plan and emits prefill progress/cancellation. Residuals: name the interrupting signal, flush prefix/fatal lines, choose trace gating, retest .q4e vs GGUF."
        },
        {
          id: "P15",
          title: "Phase 6a-1 grouped GGUF MoE kernel",
          status: "done",
          evidence: "20760eb · csrc/avx2_moe.c",
          detail:
            "avx2_moe_chunk_gguf buckets (token,rank) by expert and decodes each IQ* block once. Bit-identical to looping the per-token kernel for all six IQ types plus a mixed triple; 1T == 6T. CPU suite 27/27. 6a-2 (ad79bed) wires it into chunked prefill, but 6a is a measured NO-GO (pin-ON ~22% slower; pin-OFF within noise), so the kernel stays an opt-in primitive rather than a shipped driver."
        },
        {
          id: "P16",
          title: "Gate0 audit: stale READY assertion",
          status: "done",
          evidence: "working tree · tools/tests/test_gguf.py",
          detail:
            "Fixed and committed in ad79bed. test_gguf_cli_smoke now checks 'READY' + 'engram=false' instead of the stale exact string. At ad79bed: gate0 170/170, test_gguf 22/22. The earlier 8a6ed9c audit (167 passed / 1 failed) was test staleness, not an engine failure."
        },
        {
          id: "P17",
          title: "Phase 6a chunked prefill (NO-GO)",
          status: "done",
          evidence: "ad79bed · src/gguf_model.v · csrc/avx2_moe.c",
          detail:
            "Layer-major chunk prefill wired behind --gguf-prefill-chunk (default 1). Real IQ3_XXS, 512-token prompt, ctx 4096, greedy tokens bit-identical, VRAM 3,650/3,654/3,658 MiB. pin ON: chunk 1/128/256 = 10.09/8.00/7.91 tok/s, reproducibly worse. pin OFF: 8.81 vs 7.94 (−10%), 5.62 vs 6.96 (+24%), 9.58 vs 8.94 (−7%) across three load levels — the sign flips, so the honest read is 'within noise, no reproducible gain'. The isolated grouped kernel is only 5.4% faster at B=256; amortization saturates at M≈8. 6b not greenlit; default stays 1."
        },
        {
          id: "P18",
          title: "Phase 7a/7b GPU decode (done)",
          status: "done",
          evidence: "9cf2027 · 2a1c22a · csrc/gguf_sm61.cu · csrc/hc_mix_sm61.cu",
          detail:
            "7a: qwen4_gemv_gguf_q8_0_wide (1 row/warp, 4 rows per 128-thread CTA, 65 CTAs single wave) lifts [8192,260] 39.6→70.2 GB/s (−1.99 ms/tok; 38 regs, 0 spills, cos=1.0000000). 7b: qwen4_hc_norm_quant/down_split/sig_reduce fuse the HC glue (646→325 launches, −1.47 ms/tok mean A/B; 56/52/28 regs, 0 spills). Combined −3.45 ms/tok; quiet decode 13.2–13.5 → ~13.8–14.2 tok/s. hc 9.40→~6–7 ms; the ple 7.5→0.55 ms profile drop is queued-work sync attribution. Gates: 170/170, G1.1 clean, gpu_parity all PASS, determinism bit-identical."
        },
        {
          id: "P19",
          title: "Phase 7c CPU IQ* decode (done, neutral)",
          status: "done",
          evidence: "f6dc4b2 · docs/GGUF_PHASE7.md §9",
          detail:
            "Step 1: 2× c-unroll in the five hot dots; Step 2: fused gate+up dots. Bit-identical, 0 added spills. bench-iq 36.2→34.6 ms (−4.4%; IQ3_S +7.4%, IQ1_M control 0). Real IQ3_XXS moe_cpu 38.48/40.07→38.68/40.34 ms (neutral); greedy tokens byte-identical (2539373480582268146). Prefetch probe neutral (82.6 vs 82.3 ms) and dropped. CPU streaming is DRAM/TLB-bound at ~38.5–40 ms (~7.3–7.6 GB/s). Gates: 170/170, G1.1, parity, determinism."
        },
        {
          id: "P20",
          title: "A/B benchmarks + recalibration",
          status: "done",
          evidence: "cd42a83 · 4ef7961 · 9ade1bd · docs/PIN_HITRATE.md",
          detail:
            "Final quiet-host scorecard committed (cd42a83): GGUF 11.73 tok/s, cold TTFT 41.77 s, warm 6.13 s, 10.26 GB RSS, PPL 2.276 vs .q4e 20.05 tok/s, 13.82 s, 2.44 s, 13.94 GB, 2.519. Static route calibration is closed: the balanced (4ef7961) and 27-seed + blend (9ade1bd) tables all lose to shipped on the held-out 3-domain mean (30.8 vs 24.2 / 26.8 / 28.6) and on code hit%; build/route_cal.json stays. No code."
        },
        {
          id: "P21",
          title: "C2 dynamic async expert cache",
          status: "done",
          evidence: "fff7706 · docs/PIN_HITRATE.md §C2",
          detail:
            "Deterministic sliding-window LRU into the 1440-slot slab. Coverage 29.5→62.9% @4k / 28.5→62.7% @32k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s (+7% mean, code +11–21%); sync_ms 13.5–14.0→16.0–18.9 ms; 0 extra VRAM, ~5.2 MiB pinned staging at K=2. Bit-exact: =0 reproduces pre-C2, =1 is deterministic. Gates: 170/170, test_gguf 22/22, G1.1, parity, determinism. Default-on in 766de48 (QWEN4_PIN_DYNAMIC=1, QWEN4_DYN_K=2; =0 restores static)."
        },
        {
          id: "P22",
          title: "B6a batched QSA indexer + topk512 (done)",
          status: "done",
          evidence: "407d8e5 · csrc/qsa_sm61.cu · src/kernels.v · src/model.v",
          detail:
            "Landed in 407d8e5: qwen4_qsa_index_score_batch warp-per-token tiled scoring + 32-group SMEM K tile (32 regs / 16 KiB SMEM / 0 spills), qwen4_qsa_topk512_batch __ballot_sync compact (38 regs / 1.1 KiB / 0 spills), qwen4_qsa_attend_q8_dev / _q4_dev device-resident n_active removing ~143k DtoH syncs @16K; batch scratch aliased into dead pv.moe_pkt_dev (0 new VRAM, pin = 1440 preserved), per-token fallback when bn>64. Bit-exact parity (gpu_parity qsa N={64,2048,2049,2052,4096,16384}; attend_q8_dev bit-diff 0/4096). Measured 2K 42.9 tok/s [23.28 ms/tok]; 16K 37.8 tok/s [26.45 ms/tok, attn 13.36 → 6.53 ms/tok, −6.83 ms/tok]. Synchronized attribution: qsa_index cut to 0.009 ms/tok (2K) / 0.122 ms/tok (16K, 0.4%). B6b landed in 530b8c5 (4 new kernels, shared 16 KiB dequant tile, 8-split bit-exact attend, KV append byte-exact); B6c (batched HC/GDN/router/PLE) landed in 11de762; quant_kv_q8 aliasing fixed in 763a8a2."
        },
        {
          id: "P23",
          title: "B1a/B1b .q4e GPU glue + batched routed MoE",
          status: "done",
          evidence: "528f202 · 77dab05 · docs/Q4E_PHASE_B1.md",
          detail:
            "B1a (528f202): qwen4_hc_norm_quant, hc_down_inj, hc_reduce_quant, swiglu_quant_q8_1 and moe_add3 fuse the decode HC/shared glue; bit-identical (gpu_parity hcple max|d|=0), 0 spills, launches ~2,140→~1,860 (+1.5%). B1b (77dab05): qwen4_moe_gate_up/swiglu_quant/combine batch the active routed slots (fixed 8-slot grids); gate+up 33.5→42.3 GB/s, launches 679→~340, bit-identical, 0 spills, quiet A/B mean 26.02→27.19 tok/s (+4.5%). Pin cap 1800 lifts coverage 43.8→47.6% but stays at 1440 (inside host noise). Remaining B1: temp>0 GPU sampling/top-k, QSA KV CPU round-trip and PLE gather."
        },
        {
          id: "P24",
          title: "D1 imatrix tooling (plan + quantisers + packer)",
          status: "done",
          evidence: "0f4c7dd · d4520be · 3a567e9 · docs/Q4E_D1_IMATRIX.md",
          detail:
            "0f4c7dd: preflight + plan — FP8 source reachable/shape-aligned (60.16 GB, 33 shards), 23 GiB free, core-only streaming budget 16.2 GiB, reuses v1 engram. d4520be: C/OpenMP imatrix-weighted Q4_0/Q3_K quantisers (tools/d1_quant.c + ctypes bridge + NumPy reference/tests; weighted MSE ~0.86x Q4 / ~0.89x Q3 vs RTN; ~38 M params/s, Q3 ~14 min). 3a567e9: repack.py --core-only skips engram shards and --imatrix threads per-tensor importance; synthetic pack tests pass; gate0 178. Remaining: batched-prefill imatrix collector + corpus, then the 60 GB streaming pack and PPL/bench validation; no v2 core yet."
        },
        {
          id: "P25",
          title: "B7.1 register-tiled sm_61 dp4a MMQ (landed)",
          status: "done",
          evidence: "4cbec65 · src/model.v · csrc/prefill_sm61.cu · csrc/gpu_parity.cu",
          detail:
            "B7.1 landed in 4cbec65: PF_M_TILE 4→8 for qwen4_gemm_q4_0_soa with q4_unpack_soa hoisting the block unpack out of the token loop; PF_M_TILE_Q3K 8→16 for qwen4_gemm_q3k with row indices staged in SMEM srow[warp][16] and row_stride/k_off computed on the fly; __launch_bounds__(256,3); gpu_parity updated to the new M tiles. Bit-exact, zero extra VRAM, pin = 1440/10240 preserved. Verified: qwen4_gemm_q3k 54 regs / 0 spills / 7,680 B smem + qwen4_gemm_q4_0_soa 53 regs / 0 spills → 4 CTAs/SM each; gpu_parity prefill cos=1.0000000; driver G1.1; determinism bit-identical; gate0 179. Bench (bit-exact tokens 18,15 / 15,15): 2K 41.4–42.6 tok/s at load 3–4 (quiet 42.9), 16K 35.3 tok/s at load 7.5 (quiet 37.8); isolated q3kbench M=16 531.6 µs/chunk (~186 GFLOP/s). Isolated gains: gemm_q3k +27% at M = 16/64 (196.8 → 251.1 GF/s raw, 229.9 GF/s chain; in-situ 2K ~228 GF/s = 2.3% of GP107's 10.0 TOPS __dp4a peak @ 1,628 MHz); gemm_q4_0_soa +15–20% large (~551–568 GF/s), +62% small-K (228.5 → 370.1 GF/s). Capped by BN_warp = 1 with no shared-memory activation tile — all 8 warps independently read xq8k from global/L2; B7.2 later landed in 82e49ea."
        },
        {
          id: "P26",
          title: "A9 prefill endgame capstone (candidate)",
          status: "candidate",
          evidence: "A7 + B7.2 + B6a–B6c; B8a+B8b landed e0e6adc; baseline 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s",
          detail:
            "Added A9 Batched Prefill Endgame alongside D2 Linear RCO Endgame. It depends on A7 + B6 + B7.2 (B7.1 + B7.2 in baseline) and targets the full batched prefill path (~8.2 ms/tok @16K, ~122 t/s, 135 s cold TTFT vs 579 s; ~143 t/s @2K) by re-tuning pf_b/pf_mc and the DMA ring after B7.2 and overlapping the residual MoE GEMM with attention/HC. B6b (530b8c5), B6c (11de762), B7.2 (82e49ea), and B8a+B8b (2622a68, e0e6adc) are landed; quant_kv_q8 aliasing fixed in 763a8a2. Measured baseline on e0e6adc: 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s (11.09 / 42.29 / 96.17 s; 5.42 / 5.16 / 5.85 ms/tok), pin=1440, gate0 179/179. A9's -0.56 ms/tok remainder gives Prefill Endgame 4.85 ms/tok @2K (~206 t/s). Prefill-only, 0 new VRAM, pin = 1440 preserved. Not built."
        },
        {
          id: "P27",
          title: "B7.1 verification + 2-slot DMA-ring diagnostic",
          status: "done",
          evidence: "techtree report · 4cbec65 · gate0 179",
          detail:
            "Verified B7.1 code and resources (qwen4_gemm_q3k 54 regs / 0 spills / 7,680 B smem; qwen4_gemm_q4_0_soa 53 regs / 0 spills → 4 CTAs/SM). 2K run bit-exact tokens 18,15, 41.4–42.6 tok/s at load ~3–4 (hc 7.43–7.68, attn 5.17–5.39, moe 10.44–10.48, ple 0.35–0.60, sum 23.42–24.10 ms/tok); 16K tokens 15,15, 35.3 tok/s at load ~7.5 (hc 8.97, attn 6.73, moe 12.05, ple 0.56, sum 28.31 ms/tok; quiet earlier 37.8 / 26.45). Temporary 2-slot ring counters (2K): ev_sync 8.16 ms/tok out of 10.48 ms/tok MoE, CPU avx2_moe_copy 0.29 ms/tok, GEMM launch 0.03, end-of-layer stream_sync 0.35; unpinned=5,260, pinned=611 expert-layer events. Wait is GPU compute backpressure through the slot-reuse event, not PCIe/copy; widening the ring is not warranted until MoE compute drops much further."
        },
        {
          id: "P28",
          title: "T1 Decode / T2 Prefill root baselines (T0 dropped)",
          status: "done",
          evidence: "techtree: T1 + T2 dedicated baseline column",
          detail:
            "T1 Decode and T2 Prefill are zero-delta root baselines in a dedicated left column; T0 was dropped. T1 anchors the additive decode model (75.8 ms, 13.2 tok/s) and T2 anchors prefill/TTFT (GGUF 12.8 tok/s / ~160 s @2K; .q4e 36.2 t/s @2K; current .q4e baseline 131.9 @2K / 134.7 @8K / 93.5 @16K with A7 + B6a–B6c + B7.1 + B7.2 landed). T3 KV Cache & Long Context was added as a third zero-delta root (P35): A8 Sparse QSA KV Ring now requires T3 instead of T1/T2. Decode-only nodes require T1; prefill-only nodes require T2; cross-cutting A2/A6/D1 require both; presets include T1,T2,T3 with unchanged delta/effort math."
        },
        {
          id: "P29",
          title: "B6b batched QSA sparse attention + head_norm/KV append (done)",
          status: "done",
          evidence: "530b8c5 · csrc/qsa_sm61.cu · src/kernels.v · src/model.v · src/arena.v · csrc/gpu_parity.cu",
          detail:
            "Four new kernels: qwen4_head_norm_rope_batch (one (head, token) CTA over n_tok tokens, bit-exact vs head_norm_rope_f32 for q/k/indexer), qwen4_qsa_kv_append_q8_batch (grid (bn,2), warp per 32-dim Q8_0 block, byte-exact K/V cache append), qwen4_qsa_attend_q8_batch (8-split exact lane arithmetic, 8 attended tokens dequantised into 16 KiB shared floats per barrier, warp-per-q-head, 45 regs / 0 spills / 4 CTAs/SM, bit-diff 0 vs qwen4_qsa_attend_q8_dev across bn {1,17,64} and N {64,2048,4096,16384}), and qwen4_qsa_reduce_gate_batch (grid (16,bn), 28 regs). pf_qsa B6b path does single-shot 32 KiB RoPE upload per micro-chunk into a 1 MiB pinned 32-slot h_rope_batch ring, batched norm+RoPE, GPU Q8_0 KV append, qwen4_qsa_indexer_append loop, B6a score/topk, then batched attend/reduce; Q4_0 and non-b6b chunks retain fallback. Scratch aliases dead pv.ydelta_dev (16 MiB; partial O [bn][8][HQ][HD] + m/l + RoPE ~8.49 MiB): zero extra VRAM, pin = 1440/10240 preserved. Deliberate parity choices: 8 splits + exact old lane arithmetic (2-split was ~5e-7 off, propagating to MoE router flips and changing 16K tokens 15,15→612,1584); GPU K quantizer originally mirrored the latent CPU quant_kv_q8 in-place K block-0 aliasing bug for parity; 763a8a2 later fixed the CPU quantiser and removed the GPU mirror, with parity now checking clean q8_flat. Full path bit-identical to old prefill: 2K Q8 logits max diff 0.0; tokens 18,15 / 15,15. Results: 2K 42.4 tok/s [23.55 ms/tok; hc 7.49, attn 5.21, moe 10.47, ple 0.38] at load ~3; 16K 30.2 tok/s [33.09 ms/tok; hc 11.57, attn 5.40, moe 15.58, ple 0.54] at load ~9.6 (all stages ~1.29x inflated; normalized attn ~4.2 ms/tok vs 6.53). Gates: gpu_parity qsa/all PASS, make driver SELFTEST PASS/G1.1, make determinism bit-identical, gate0 179 passed. B6c landed separately in 11de762."
        },
        {
          id: "P30",
          title: "B6c batched HC/GDN/router/PLE (landed)",
          status: "done",
          evidence: "11de762 · csrc/aux_sm61.cu · csrc/hc_mix_sm61.cu · csrc/ple_sm61.cu · csrc/prefill_sm61.cu · csrc/router_sm61.cu · src/kernels.v · src/model.v",
          detail:
            "Landed in 11de762 (bit-exact, pin = 1440/10240 preserved): batched HC (1.31M → 7.7k launches/chunk), 4-way V-row tiled qwen4_gdn_step_batch_v2 (127 → ~56 regs, 64× state traffic cut), chunk-batched router, batched PLE. Final-tree prefill: 2K tokens 18,15 at 52.0 tok/s [19.23 ms/tok, moe 15.54]; 8K tokens 7721,26125 at 38.7 tok/s [moe 22.33]; 16K tokens 15,15 at 33.5 tok/s [moe 25.81]. Measured 2K stage delta −4.07 ms/tok vs B6a+B6b; decodeDelta 0. Coarse stage totals do not isolate cuEventSynchronize on the 2-slot DMA ring; per-event instrumentation is needed to confirm short-tail ring pressure. Gates: gpu_parity qsa/prefill PASS, determinism PASS, gate0 179/179."
        },
        {
          id: "P31",
          title: "quant_kv_q8 in-place K block-0 aliasing fix",
          status: "done",
          evidence: "763a8a2 · src/model.v · csrc/qsa_sm61.cu · csrc/gpu_parity.cu",
          detail:
            "Landed in 763a8a2: CPU quant_kv_q8 now stages each 32-element source block into a local buffer before writing dst, so the fp16 scale write no longer overwrites src[0] of K block 0 in place. Removed the mirrored hk==0 && warp==0 && lane==0 scale-overwrite quirk from qwen4_qsa_kv_append_q8_batch; gpu_parity now checks clean Q8_0 output against q8_flat. Validation: gpu_parity qsa PASS, determinism PASS, gate0 179/179. Golden tokens unchanged: 2K 18,15 (52.0 tok/s), 16K 15,15 (33.5 tok/s), pin 1440. FP32 reference weights/oracle were unavailable (HF metadata only); verified against the in-repo clean Q8_0 reference."
        },
        {
          id: "P32",
          title: "Measured .q4e prefill baseline + synchronized attribution (763a8a2)",
          status: "done",
          evidence: "763a8a2 · QWEN4_PIN_DYNAMIC=0 · gate0 179/179",
          detail:
            "End-to-end (763a8a2, bit-exact, pin = 1440, 179/179 gate0): 2K 52.0 tok/s (tokens 18,15), 8K 38.7 tok/s (7721,26125), 16K 33.5 tok/s (15,15). Synchronized attribution (QWEN4_PIN_DYNAMIC=0): cool 2K (19.892 ms/tok): routed moe_pass1+pass2 8.833 ms (44.4%, 228 GF/s), dense Q4_0 (gdn_dense + qsa_dense + moe_shared) 5.373 ms (27.0%, ~550 GF/s) → both GEMMs 71.4%; remaining non-GEMM floor 5.69 ms (hc 2.28, qsa_attend 1.34, ple 1.15, gdn_core 0.34, router 0.15, qsa_index 0.009). 16K (29.182 ms/tok, 1.47x of 2K): qsa_index is only 0.122 ms/tok (0.4%). B6a indexer cut to 0.009 ms/tok (2K) / 0.122 ms/tok (16K)."
        },
        {
          id: "P33",
          title: "Max-Q ~75 s clock-throttle diagnostic (16K)",
          status: "done",
          evidence: "1 s nvidia-smi trace · 2K vs 16K · 494 s 16K run",
          detail:
            "2K sustains 1,628 MHz avg (82°C max). 16K (494 s) holds 1,620–1,657 MHz for ~75 s (84–89°C peak), then drops to ~721–999 MHz (897 MHz post-drop / 1,012 MHz run avg; clocks.mem steady 3,504 MHz). The 1,628/1,012 = 1.61x clock ratio matches the 1.55–1.64x inflation across every context-independent stage (29.18/1.61 ≈ 18.1 ms/tok clock-normalized) → B6a–B6c achieved flat O(1) context scaling; ~90% of the 2K→16K gap is Max-Q throttling (minor qsa_attend 1.81x KV locality = ~0.3–0.4 ms/tok)."
        },
        {
          id: "P34",
          title: "B7.2 2D register-tiled + SMEM-staged __dp4a MMQ (landed)",
          status: "done",
          evidence: "82e49ea · csrc/prefill_sm61.cu · src/model.v · gate0 179/179",
          detail:
            "Landed in 82e49ea (bit-exact, cos = 1.0000000, pin == 1440, gate0 179/179): qwen4_gemm_q4_0_soa_2d 72 regs / 3,840 B SMEM / 0 spills / 3.07–3.48 TOPS warm [2.31–2.62 TOPS @ 1.33 GHz]; qwen4_gemm_q3k_2d (cnt > 8) 80 regs / 10,880 B SMEM / 0 spills / 1.20–1.30 TOPS. Baseline prefillDeltaMs -11.68 (19.23 → 7.55 ms/tok @2K); A9 rebalanced to -0.56 remainder (6.99 ms/tok @2K at 82e49ea; 4.85 ms/tok with B8a+B8b on e0e6adc)."
        },
        {
          id: "P35",
          title: "T3 KV Cache & Long Context baseline root + A8 reparented",
          status: "done",
          evidence: "techtree: T3 root, KV lane, A8 prereq T3",
          detail:
            "Added T3 as a third zero-delta root baseline alongside T1 Decode and T2 Prefill, tracking KV-cache residency and long-context reach in its own lane. Current baseline: QSA KV + indexer K resident in VRAM, arena auto-ladder ctx <= 32,768, QSA attends only the ~2,048-token indexer pick (512 x 4 blocks); prefix_cache/kv_disk persisted snapshots landed (52658fd..62cf666). A8 Sparse QSA KV Ring now requires T3 instead of T1/T2, so long-context work is decoupled from prefill performance; all presets include T1,T2,T3 with unchanged deltas/effort."
        },
        {
          id: "P36",
          title: "B7.2 end-to-end prefill measured (82e49ea)",
          status: "done",
          evidence: "82e49ea · 2K/8K/16K runs · N=8 DMA ring skipped",
          detail:
            "Measured end-to-end prefill on 82e49ea: 2K 131.9 tok/s (15.53 s, 7.55 ms/tok; 135.2 inst.), 8K 134.7 tok/s (60.82 s, 7.40 ms/tok — 3.61× over 37.3, clears 75 s boost window), 16K 93.5 tok/s (175.18 s, 10.67 ms/tok; 101.0 inst. — 2.8× over 33.5, chunks 1–5 at boost). N = 8 DMA ring skipped: chunks 6–8 event_sync doubling 1.07 → 2.16 ms/tok confirms compute-paced, not PCIe-saturated."
        },
        {
          id: "P37",
          title: "B8 Non-GEMM Prefill Floor (B8a + B8b landed; B8c remaining)",
          status: "in-progress",
          evidence: "2622a68 (B8a) · e0e6adc (B8b) · gate0 179/179 · pin 1440",
          detail:
            "B8a landed (2622a68): double-buffered pinned host PLE staging (2 × 5 MiB h_ple_batch + 256 KiB h_ple_rows, 0 extra VRAM) with background io_uring chunk c+1 prefetch keyed by prefill_chunk_tag; cut ple to 0.09 / 0.03 / 0.01 ms/tok (2K 139.5 t/s, 8K 142.5 t/s, 16K 101.9 t/s [−14.5 s], bit-exact). B8b landed (e0e6adc): fused bit-exact Hyper-Connections prefill (qwen4_hc_post_norm_quant_batch 46 regs, qwen4_hc_down_2d 72 regs + qwen4_hc_down_combine 27 regs, qwen4_hc_up_2d 64 regs, qwen4_hc_reduce_quant_batch 56 regs; all 0 spills, mism = 0, aliased in pv.ydelta_dev, 0 extra VRAM); cut hc 4.5× (~2.28 → ~0.51 ms/tok). Measured on e0e6adc (pin = 1440, 179/179 gate0, both qwen4_gp107 and qwen4_serve rebuilt): 2K 184.7 tok/s (11.09 s), 8K 193.7 tok/s (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 tok/s (96.17 s, 5.85 ms/tok). B8 prefillDeltaMs -2.14 (7.55 → 5.41 ms/tok @2K), decodeDelta 0, pin = 1440 preserved. B8c remaining (candidate)."
        },
        {
          id: "P38",
          title: "B8c Block-16 FA2 + __dp4a QK^T QSA attend (candidate)",
          status: "candidate",
          evidence: "e0e6adc measured baseline · qsa_attend ~1.34 → ~0.45 ms/tok",
          detail:
            "B8c remaining (candidate, .q4e prefill-only, decodeDelta 0): Block-16 FlashAttention-2 + __dp4a Q(Q8_1) × K(Q8_0) QK^T + n_splits = 2 QSA sparse attention (qsa_attend ~1.34 → ~0.45 ms/tok, KLD-gated cos >= 0.9999), projecting cool ~230 tok/s and pushing 16K under the ~75 s boost cliff (~69–71 s / ~225+ tok/s). 0 extra VRAM, pin = 1440 preserved. Not built."
        }
      ],
      measurements: {
        q4e: [
          { ctx: "4096", prose: 38.9, code: 22.1, math: 31.3, trace: 41.6 },
          { ctx: "32768", prose: 38.1, code: 21.9, math: 31.5, trace: 41.0 }
        ],
        gguf: [
          { ctx: "4096", order: "old", proseHit: 13.7, proseCov: 5.8, codeHit: 58.0, codeCov: 24.6, mathHit: 28.9, mathCov: 12.3, meanCov: 14.2 },
          { ctx: "4096", order: "balanced", proseHit: 36.4, proseCov: 15.5, codeHit: 56.2, codeCov: 23.9, mathHit: 69.7, mathCov: 29.6, meanCov: 23.0 },
          { ctx: "32768", order: "old", proseHit: 10.3, proseCov: 4.4, codeHit: 48.6, codeCov: 20.6, mathHit: 20.9, mathCov: 8.9, meanCov: 11.3 },
          { ctx: "32768", order: "balanced", proseHit: 29.8, proseCov: 12.7, codeHit: 47.8, codeCov: 20.3, mathHit: 58.0, mathCov: 24.6, meanCov: 19.2 }
        ],
        marginal: [
          { engine: ".q4e", pin: 17.03, nopin: 25.71, saved: 8.68, hit: "38.9%", per10: "2.23 ms / 10% hit" },
          { engine: "GGUF", pin: 52.08, nopin: 101.99, saved: 49.91, hit: "13.7% old (5.8% cov)", per10: "36.4 / 10% pinnable ≈ 86 / 10% old coverage" }
        ]
      },
      conclusions: [
        "Hit-rate decay is real but small and roughly equal (.q4e -26%, GGUF -22%); it is not the Phase 5b-2 gap.",
        "Coverage is the dominant term: .q4e pins all 40 layers (~31% of routed calls); GGUF pins 17 full-IQ3_S layers, and the balanced trace lifts mean coverage 14.2→23.0% at 4k and 11.3→19.2% at 32k.",
        "The balanced trace fixed the code skew: at 4k prose hit 13.7→36.4%, math 28.9→69.7%, code 58.0→56.2%.",
        "Per-byte CPU cost compounds the remaining gap: GGUF IQ3_S AVX2 decode is slower than .q4e Q3_K, so every miss costs more.",
        "The thread-pool barrier is not eating the gain: a hit still saves ~2.2 ms per 10% on .q4e.",
        "Phase 6a is a measured NO-GO: with pinning ON, chunked prefill is reproducibly ~22% slower on real IQ3_XXS (10.09→8.00→7.91 tok/s at chunk 1/128/256); with pinning OFF the sign flips with host load, so there is no reproducible gain.",
        "The grouped kernel itself is correct (bit-identical, 27/27) but only 5.4% faster in isolation at B=256; amortization saturates at M≈8, and the chunk path forfeits GPU-pinned-expert overlap, not the bucketing.",
        "GGUF GPU side is closed: 7a+7b recovered −3.45 ms/tok; only ~0.1 ms remains on ssm_beta_alpha.",
        "CPU side is closed: 7c is bit-identical and −4.4% only on the 11 MB bench-iq; real 12 GB streaming decode is neutral (moe_cpu ~38.5–40 ms), DRAM/TLB-bound.",
        "GGUF prefill is closed: 6a was NO-GO; A2/A3 prefix caching handles warm multi-turn. .q4e prefill landed B7.1 (4cbec65), B6a (407d8e5), B6b (530b8c5), B6c (11de762), quant_kv_q8 fix (763a8a2), B7.2 (82e49ea), and B8a+B8b (2622a68, e0e6adc). Measured baseline on e0e6adc: 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s (11.09 / 42.29 / 96.17 s; 5.42 / 5.16 / 5.85 ms/tok; 8K 194.4 w/o n_out >= 64 guard; pin = 1440; gate0 179/179). Current baseline includes A7 + B6a–B6c + B7.1 + B7.2 + B8a/B8b; A9 endgame and B8c remain candidates.",
        "Prefill baseline attribution (763a8a2, QWEN4_PIN_DYNAMIC=0): cool 2K 19.892 ms/tok = routed moe_pass1+pass2 8.833 ms (44.4%, 228 GF/s) + dense Q4_0 (gdn_dense + qsa_dense + moe_shared) 5.373 ms (27.0%, ~550 GF/s) → both GEMMs 71.4%; remaining non-GEMM floor 5.69 ms (hc 2.28, qsa_attend 1.34, ple 1.15, gdn_core 0.34, router 0.15, qsa_index 0.009). At 16K (29.182 ms/tok, 1.47x of 2K) qsa_index is only 0.122 ms/tok (0.4%).",
        "Max-Q clock-throttle diagnostic (16K, 494 s): 2K sustains 1,628 MHz avg (82°C max); 16K holds 1,620–1,657 MHz for ~75 s (84–89°C peak), then drops to ~721–999 MHz (897 MHz post-drop / 1,012 MHz run avg; clocks.mem steady 3,504 MHz). The 1,628/1,012 = 1.61x clock ratio matches the 1.55–1.64x inflation across every context-independent stage (29.18/1.61 ≈ 18.1 ms/tok clock-normalized) → B6a–B6c achieved flat O(1) context scaling; ~90% of the 2K→16K gap is Max-Q throttling (minor qsa_attend 1.81x KV locality = ~0.3–0.4 ms/tok).",
        "B7.1 (4cbec65) isolated gains: gemm_q3k +27% at M = 16/64 (196.8 → 251.1 GF/s raw, 229.9 GF/s chain; in-situ 2K ~228 GF/s = 2.3% of GP107's 10.0 TOPS __dp4a peak @ 1,628 MHz); gemm_q4_0_soa +15–20% large (~551–568 GF/s), +62% small-K (228.5 → 370.1 GF/s). B7.2 (82e49ea) landed the 2D SMEM-staged tier: qwen4_gemm_q4_0_soa_2d 72 regs / 3,840 B SMEM / 0 spills / 3.07–3.48 TOPS warm [2.31–2.62 @ 1.33 GHz]; qwen4_gemm_q3k_2d (cnt > 8) 80 regs / 10,880 B SMEM / 0 spills / 1.20–1.30 TOPS; cos = 1.0000000. Measured end-to-end: 2K 131.9 / 8K 134.7 / 16K 93.5 tok/s (7.55 / 7.40 / 10.67 ms/tok); 8K 3.61× over 37.3, 16K 2.8× over 33.5; N = 8 DMA ring skipped (chunks 6–8 event_sync 1.07 → 2.16 ms/tok = compute-paced). B8a (2622a68) + B8b (e0e6adc) landed: ple cut to 0.09 / 0.03 / 0.01 ms/tok and hc cut 4.5× (~2.28 → ~0.51 ms/tok); measured e0e6adc 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s. Next B8c (Block-16 FA2 + __dp4a QK^T QSA attend) targets qsa_attend ~1.34 → ~0.45 ms/tok (~230 t/s cool; 16K under ~75 s).",
        "B8a/B8b landings (2622a68, e0e6adc): B8a double-buffered pinned host PLE staging (2 × 5 MiB h_ple_batch + 256 KiB h_ple_rows, 0 extra VRAM) with background io_uring chunk c+1 prefetch keyed by prefill_chunk_tag cut ple to 0.09 / 0.03 / 0.01 ms/tok (2K 139.5 t/s, 8K 142.5 t/s, 16K 101.9 t/s [−14.5 s], bit-exact). B8b fused bit-exact Hyper-Connections prefill (qwen4_hc_post_norm_quant_batch 46 regs, qwen4_hc_down_2d 72 regs + qwen4_hc_down_combine 27 regs, qwen4_hc_up_2d 64 regs, qwen4_hc_reduce_quant_batch 56 regs; all 0 spills, mism = 0, aliased in pv.ydelta_dev, 0 extra VRAM) cut hc 4.5× (~2.28 → ~0.51 ms/tok). Measured on e0e6adc (pin = 1440, 179/179 gate0, both qwen4_gp107 and qwen4_serve rebuilt): 2K 184.7 tok/s (11.09 s), 8K 193.7 tok/s (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 tok/s (96.17 s, 5.85 ms/tok). Model prefillDeltaMs -2.14 (7.55 → 5.41 ms/tok @2K); decodeDelta 0; pin = 1440 preserved. B8c remaining (candidate): Block-16 FlashAttention-2 + __dp4a Q(Q8_1) × K(Q8_0) QK^T + n_splits = 2 QSA sparse attention (qsa_attend ~1.34 → ~0.45 ms/tok, KLD-gated cos >= 0.9999), projecting cool ~230 tok/s and pushing 16K under the ~75 s boost cliff (~69–71 s / ~225+ tok/s).",
        "B1 landings: 528f202 fuses HC/shared glue (+1.5%) and 77dab05 batches routed gate/up/swiglu/combine (679→~340 launches, gate+up +26%, +4.5% decode); quiet .q4e decode 26.02→27.19 tok/s. Pin cap 1800 stays untaken (inside host noise).",
        "D1 tooling is ready (C/OpenMP weighted Q4_0/Q3_K quantisers + --core-only/--imatrix packer, gate0 178); no v2 artifact yet — imatrix collector, 60 GB FP8 stream and PPL/bench validation remain.",
        "Prefill endgame: A9 is the .q4e prefill-only capstone on A7 + B6 + B7.2 (with B7.1 + B8a/B8b in baseline), alongside D2 for the linear-RCO decode endgame; B8a/B8b landed on e0e6adc (measured 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s) and A9 carries the -0.56 ms/tok remainder so Prefill Endgame totals 4.85 ms/tok @2K (~206 t/s) with 0 new VRAM and pin = 1440, and adds the matching Prefill Endgame preset.",
        "Baseline split: T1 Decode, T2 Prefill, and T3 KV Cache & Long Context are zero-delta root baselines in a dedicated column; T0 was dropped. Decode-only nodes depend on T1, prefill-only on T2, A8 long-context work on T3, and cross-cutting A2/A6/D1 on both T1 and T2; presets include T1,T2,T3 with unchanged model math.",
        "Static route calibration is closed: balanced, 27-seed, and blended traces all lose to the shipped route_cal on the held-out 3-domain mean; keep the shipped table.",
        "C2 dynamic cache roughly doubles held-out coverage (29.5→62.9% @4k) and halves cpu_moe (15.7–19.9→7.4–7.8 ms), but quiet decode gains only ~+7% because pinned work moves onto the GPU critical path; K=2 is the quiet optimum, K=8 the under-load choice.",
        "C2 is bit-exact, adds no VRAM, and is `.q4e`-only; default-on since 766de48 (PIN_DYNAMIC=0 restores static). The GGUF path still uses static pinning.",
        "Final scorecard: GGUF 11.73 tok/s / PPL 2.276 / 10.26 GB RSS vs .q4e 20.05 tok/s / 2.519 / 13.94 GB; both fit ~3.6 GB VRAM.",
        "Keep both engines: .q4e is the fast path; GGUF is the quality/RSS path."
      ],
      audit: [
        "Phase 6a (ad79bed) is NO-GO: pin-ON chunking is reproducibly ~22% slower; pin-OFF is within noise. Greedy tokens are bit-identical; VRAM is unchanged (3,650–3,658 MiB).",
        "Chunk table (512-token prompt, ctx 4096): pin ON 10.09 / 8.00 / 7.91 tok/s at chunk 1 / 128 / 256. pin OFF A/B: 8.81 vs 7.94 (−10%), 5.62 vs 6.96 (+24%), 9.58 vs 8.94 (−7%) — sign flips with host load.",
        "Reasons: the isolated grouped kernel is only 5.4% faster at B=256 and amortization saturates at M≈8; the chunk path routes all 8 experts to the CPU pool and bypasses pin_slab, forfeiting concurrent GPU-pinned hits; the layer-major loop keeps GDN/router/shared/PLE per token, adding bookkeeping without removing serialization.",
        "Gates at ad79bed: gate0 170/170, test_gguf 22/22, driver G1.1 libcuda-only, gpu_parity all PASS, determinism bit-identical on the canonical core.",
        "Phase 6a-1's avx2_moe_chunk_gguf is bit-identical (27/27) and worth keeping as an opt-in primitive, but no shipped path should use the 6a driver.",
        "Tech-tree A3 (Batched GPU dp4a GEMM) is still pending. The 8a6ed9c commit label 'A3' is prefix snapshots/HUD, not this GPU dp4a node.",
        "6b is not greenlit. Revisit chunking only if a pinned-expert bucket path or A3 GPU batch GEMM changes the compute/bandwidth balance.",
        "Phase 7c (f6dc4b2): 2× c-unroll + fused gate+up, bit-identical, 0 added spills. bench-iq 36.2→34.6 ms (−4.4%; IQ3_S +7.4%, IQ1_M control 0); real IQ3_XXS moe_cpu 38.48/40.07→38.68/40.34 ms (neutral); prefetch dropped.",
        "CPU ceiling: real streaming is ~291 MB/tok at ~7.3–7.6 GB/s, bound by random DRAM/TLB across the 12 GB mmap, not AVX2 decode or gather latency.",
        "Final scorecard (cd42a83): GGUF 11.73 tok/s, cold 41.77 s, warm 6.13 s, VRAM 3,646 MiB, RSS 10.26 GB, PPL 2.276; .q4e 20.05 tok/s, 13.82 s, 2.44 s, 3,640 MiB, 13.94 GB, 2.519.",
        "Balanced .q4e route_cal A/B (4ef7961): no gain (mean hit 30.8→24.2 at 4k); keep the shipped route_cal. Decode-only telemetry records B=1 steps only.",
        "C2 (fff7706) is `.q4e`-only: coverage 29.5→62.9% @4k / 28.5→62.7% @32k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s; sync_ms 13.5–14.0→16.0–18.9 ms; VRAM 3,292/3,644 MiB, VmSwap 0.",
        "C2 fixed 4 correctness bugs (stale pin_slot on eviction, prefill FP order, restore/RESET pending swap, duplicate victim); =0 reproduces pre-C2, =1 is deterministic. Default-on in 766de48 (QWEN4_PIN_DYNAMIC=1, QWEN4_DYN_K=2; =0 opts out); pinned staging sized to 5.2 MiB at K=2.",
        "Static calibration closed (9ade1bd): 27-seed mean 26.8 and blend 28.6 vs shipped 30.8; code hit 13.4/17.2 vs 22.1; shipped route_cal stays.",
        "B1a (528f202) fuses decode HC/shared glue: launches ~2,140→~1,860, +1.5%, bit-identical, 0 spills. B1b (77dab05) batches routed gate/up/swiglu/combine: launches 679→~340, gate+up 33.5→42.3 GB/s (+26%), quiet A/B 26.02→27.19 tok/s (+4.5%), bit-identical, 0 spills; down GEMV stays per-expert. Pin cap 1800 measured inside host noise; keep 1440.",
        "D1 tooling (0f4c7dd, d4520be, 3a567e9): FP8 source preflight and single-pass core-only plan, C/OpenMP imatrix weighted Q4_0/Q3_K quantisers with NumPy reference, repack.py --core-only/--imatrix; gate0 178. Collector + corpus, 60 GB pack and PPL/bench validation pending; no v2 core built.",
        "Prefill (5b19ac8, 4cbec65 B7.1, 407d8e5 B6a, 530b8c5 B6b, 11de762 B6c, 763a8a2 fix): A7 tail-alias measured; B7.1 verified (PF_M_TILE 4→8 / Q3K 8→16, srow[8][16] SMEM, q3k 54 regs / 0 spills / 7,680 B smem, q4_0_soa 53 regs / 0 spills, ≥3 CTAs/SM; gemm_q3k +27% at M = 16/64 to 251.1 GF/s raw, gemm_q4_0_soa +15–20% large / +62% small-K; capped at BN_warp = 1 with no SMEM activation tile); B6a indexer/topk512 + device n_active (qsa_index 0.009 ms/tok @2K / 0.122 ms/tok @16K); B6b head_norm/RoPE, Q8_0 KV append, 8-split sparse attention (16 KiB smem dequant tile, 45 regs/0 spills/4 CTAs/SM) + reduce_gate, dead pv.ydelta_dev scratch; B6c batched HC/GDN/router/PLE; quant_kv_q8 aliasing fixed. Final tree: 2K 52.0 tok/s [19.23 ms/tok, moe 15.54] / 8K 38.7 [moe 22.33] / 16K 33.5 [moe 25.81], golden tokens 18,15 / 7721,26125 / 15,15, determinism PASS, gate0 179/179, pin 1440. Synchronized attribution (QWEN4_PIN_DYNAMIC=0): cool 2K 19.892 ms/tok = routed MoE pass1+2 8.833 ms (44.4%, 228 GF/s) + dense Q4_0 5.373 ms (27.0%, ~550 GF/s) → GEMMs 71.4%; non-GEMM floor 5.69 ms. 16K 29.182 ms/tok (1.47x) is ~90% Max-Q clock throttle after ~75 s (1,628 → 1,012 MHz run avg; 29.18/1.61 ≈ 18.1 ms/tok normalized); qsa_index is only 0.4% at 16K. B7.2 landed in 82e49ea (qwen4_gemm_q4_0_soa_2d 72 regs / 3,840 B SMEM / 0 spills / 3.07–3.48 TOPS warm [2.31–2.62 @ 1.33 GHz]; qwen4_gemm_q3k_2d cnt > 8, 80 regs / 10,880 B SMEM / 0 spills / 1.20–1.30 TOPS; cos 1.0000000, pin 1440, gate0 179/179). Measured e2e: 2K 131.9 / 8K 134.7 / 16K 93.5 tok/s. N = 8 DMA ring skipped (chunks 6–8 event_sync 1.07 → 2.16 ms/tok = compute-paced, not PCIe-saturated).",
        "quant_kv_q8 aliasing fixed in 763a8a2: CPU quant_kv_q8 stages each 32-element source block into a local buffer before writing dst, so the fp16 scale no longer overwrites src[0] of K block 0; the mirrored GPU quirk in qwen4_qsa_kv_append_q8_batch was removed and gpu_parity now checks clean Q8_0 output against q8_flat. Validation: parity PASS, determinism PASS, gate0 179/179; golden tokens unchanged 2K 18,15 (52.0 tok/s) / 16K 15,15 (33.5 tok/s), pin 1440. No FP32 oracle was available, so verification used the in-repo clean Q8_0 reference.",
        "DMA ring diagnostic (2K, instrumentation reverted): ev_sync 8.16 of 10.48 ms/tok MoE, CPU copy 0.29, GEMM launch 0.03, stream_sync 0.35; unpinned=5,260, pinned=611. The 2-slot ring wait is GPU compute backpressure, not PCIe/copy. N = 8 DMA ring skipped at B7.2 (82e49ea): chunks 6–8 event_sync doubling 1.07 → 2.16 ms/tok confirms compute-paced, not PCIe-saturated.",
        "Measured prefill baseline (763a8a2, bit-exact, pin = 1440, 179/179 gate0): 2K 52.0 tok/s (18,15), 8K 38.7 tok/s (7721,26125), 16K 33.5 tok/s (15,15). Synchronized attribution (QWEN4_PIN_DYNAMIC=0): cool 2K 19.892 ms/tok = routed MoE pass1+2 8.833 ms (44.4%, 228 GF/s) + dense Q4_0 5.373 ms (27.0%, ~550 GF/s); non-GEMM floor 5.69 ms (hc 2.28, qsa_attend 1.34, ple 1.15, gdn_core 0.34, router 0.15, qsa_index 0.009). 16K 29.182 ms/tok (1.47x): qsa_index 0.122 ms/tok (0.4%).",
        "Max-Q clock-throttle diagnostic (1 s nvidia-smi trace): 2K sustains 1,628 MHz avg (82°C max); 16K (494 s) holds 1,620–1,657 MHz for ~75 s (84–89°C peak), then drops to ~721–999 MHz (897 MHz post-drop / 1,012 MHz run avg; clocks.mem steady 3,504 MHz). 1,628/1,012 = 1.61x matches the 1.55–1.64x inflation of every context-independent stage → B6a–B6c achieved flat O(1) context scaling; ~90% of the 2K→16K gap is throttling (minor qsa_attend 1.81x KV locality = ~0.3–0.4 ms/tok).",
        "B7 is split into separate nodes: B7.1 (4cbec65) and B7.2 (82e49ea) are both landed and in the baseline. B7.1 isolated gains: gemm_q3k +27% at M = 16/64 (196.8 → 251.1 GF/s raw, 229.9 GF/s chain; in-situ 2K ~228 GF/s = 2.3% of GP107's 10.0 TOPS __dp4a peak @ 1,628 MHz); gemm_q4_0_soa +15–20% large (~551–568 GF/s), +62% small-K (228.5 → 370.1 GF/s). B7.2 landed 2D register-tiled + SMEM-staged __dp4a MMQ: qwen4_gemm_q4_0_soa_2d 72 regs / 3,840 B SMEM / 0 spills / 3.07–3.48 TOPS warm [2.31–2.62 TOPS @ 1.33 GHz]; qwen4_gemm_q3k_2d (cnt > 8) 80 regs / 10,880 B SMEM / 0 spills / 1.20–1.30 TOPS; cos = 1.0000000, pin == 1440, gate0 179/179; baseline prefillDeltaMs -11.68 (19.23 → 7.55 ms/tok) and A9 rebalanced to -0.56.",
        "B7.2 landed in 82e49ea: qwen4_gemm_q4_0_soa_2d 72 regs / 3,840 B SMEM / 0 spills / 3.07–3.48 TOPS warm [2.31–2.62 TOPS @ 1.33 GHz]; qwen4_gemm_q3k_2d (cnt > 8) 80 regs / 10,880 B SMEM / 0 spills / 1.20–1.30 TOPS; cos = 1.0000000, pin == 1440, gate0 179/179. Measured end-to-end prefill: 2K 131.9 tok/s (15.53 s, 7.55 ms/tok; 135.2 inst.), 8K 134.7 tok/s (60.82 s, 7.40 ms/tok — 3.61× over 37.3, clears 75 s boost window), 16K 93.5 tok/s (175.18 s, 10.67 ms/tok; 101.0 inst. — 2.8× over 33.5, chunks 1–5 at boost). N = 8 DMA ring skipped: chunks 6–8 event_sync doubling 1.07 → 2.16 ms/tok confirms compute-paced, not PCIe-saturated. Baseline prefillDeltaMs -11.68 (19.23 → 7.55); A9 remainder -0.56 kept Prefill Endgame 6.99 ms/tok at 82e49ea (4.85 ms/tok with B8a+B8b landed on e0e6adc).",
        "B8 Non-GEMM Prefill Floor is partially landed (.q4e, prefill-only, decodeDelta 0; in current baseline): B8a (2622a68) + B8b (e0e6adc) landed bit-exact, cutting ple to 0.09 / 0.03 / 0.01 ms/tok and hc 4.5× (~2.28 → ~0.51 ms/tok), measured e0e6adc 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s; prefillDeltaMs -2.14 (7.55 → 5.41 ms/tok @2K); 0 extra VRAM, pin = 1440 preserved. B8c remaining (candidate): Block-16 FlashAttention-2 + __dp4a Q(Q8_1) × K(Q8_0) QK^T + n_splits = 2 QSA sparse attention (qsa_attend ~1.34 → ~0.45 ms/tok, KLD-gated cos >= 0.9999), projecting cool ~230 tok/s and pushing 16K under the ~75 s boost cliff (~69–71 s / ~225+ tok/s). Not built.",
        "B8a landed in 2622a68: double-buffered pinned host PLE staging (2 × 5 MiB h_ple_batch + 256 KiB h_ple_rows, 0 extra VRAM) with background io_uring chunk c+1 prefetch keyed by prefill_chunk_tag; cut ple to 0.09 / 0.03 / 0.01 ms/tok (2K 139.5 t/s, 8K 142.5 t/s, 16K 101.9 t/s [−14.5 s], bit-exact). B8b landed in e0e6adc: fused bit-exact Hyper-Connections prefill (qwen4_hc_post_norm_quant_batch 46 regs, qwen4_hc_down_2d 72 regs + qwen4_hc_down_combine 27 regs, qwen4_hc_up_2d 64 regs, qwen4_hc_reduce_quant_batch 56 regs; all 0 spills, mism = 0, aliased in pv.ydelta_dev, 0 extra VRAM); cut hc 4.5× (~2.28 → ~0.51 ms/tok). Measured on e0e6adc (pin = 1440, 179/179 gate0, both qwen4_gp107 and qwen4_serve rebuilt): 2K 184.7 tok/s (11.09 s), 8K 193.7 tok/s (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 tok/s (96.17 s, 5.85 ms/tok).",
        "Stale docs: tasks.md now reflects the implemented Phase 1; docs/GGUF_PHASE7.md has the final scorecard (§8) and 7c result (§9).",
        "GGUF cold prefill is measured only at 512 tokens (GGUF 12.3 t/s / 41.77 s; .q4e 37.1 t/s / 13.82 s). .q4e has A7, B6a–B6c, B7.1, B7.2, and B8a/B8b 2K/8K/16K measurements; measured baseline at e0e6adc is 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s (11.09 / 42.29 / 96.17 s; 5.42 / 5.16 / 5.85 ms/tok); the external 209 t/s @16K claim remains unverified."
      ],
      next: "B8c (Block-16 FA2 + __dp4a QK^T QSA attend)"
    },

    nodes: [
      {
        id: "T1",
        name: "Decode Baseline",
        short: ["Decode", "Baseline"],
        branch: "ROOT",
        tier: 0,
        kind: "root",
        prereqs: [],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "decode base 75.8 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 0,
        rating: "Baseline",
        verdict: "Phase baseline (measured): decode 75.8 ms/tok · 13.2 tok/s research anchor; GGUF scorecard 11.73 tok/s (85.2 ms), .q4e scorecard 20.05 tok/s (49.9 ms, pre-C2 default), quiet .q4e default after C2+B1 ~27.2 tok/s. Decode-only nodes require T1.",
        mechanism:
          "B=1 decode path: GGUF IQ3_XXS (33.8 ms GPU + 42.0 ms CPU; PPL 2.276; 3,650 MiB VRAM; 2.7 GiB anon RSS) and .q4e Q3_K (49.9 ms/20.05 tok/s, PPL 2.519, 13.94 GB RSS). The additive model still uses the shared 75.8 ms base. T1 owns decode improvements (B1–B5, C1–C4, D1–D2); prefill-only work sits under T2.",
        source: "cd42a83 · 766de48 · 528f202 · 77dab05 · ddbfe96 / 88eb997"
      },
      {
        id: "T2",
        name: "Prefill Baseline",
        short: ["Prefill", "Baseline"],
        branch: "ROOT",
        tier: 0,
        kind: "root",
        prereqs: [],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "prefill base GGUF 12.8 t/s; .q4e base 36.2 / current baseline 52.0 t/s @2K",
        prefill: "GGUF 12.8 t/s · 160 s @ 2K (13.8 with A1); .q4e base 36.2 t/s, current baseline 52.0 t/s · 39 s @ 2K (B6c landed; 8K 38.7, 16K 33.5)",
        ttft: "~160 s @ 2K (GGUF) · ~39 s @ 2K current .q4e baseline · 13.82 s @512 measured",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 0,
        rating: "Baseline",
        verdict: "Phase baseline (measured/calibrated): GGUF token-by-token prefill 12.76 tok/s at 256 tok (A1 measurement baseline; 512-tok cold 41.77 s = 12.26 t/s), and .q4e 37.0 tok/s at 512 tok / 13.82 s (36.15 tok/s at 2K from the A7 pf_b=256 baseline). Current tree .q4e with B8a (2622a68) + B8b (e0e6adc) landed: 2K 184.7 tok/s (11.09 s), 8K 193.7 (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 (96.17 s, 5.85 ms/tok); pin = 1440/10240, gate0 179/179. B8c (Block-16 FA2 + __dp4a QK^T QSA attend) remains. Prefill-only nodes require T2.",
        mechanism:
          "Prefill path baseline: token-by-token GGUF IQ3_XXS prefill with pinned experts, and layer-major chunked .q4e prefill (pf_b=256 baseline, CSR expert buckets, dp4a gemm_q3k). TTFT is extrapolated linearly from 2K tokens: ttft = 2,048 x ms/tok. Each taken node contributes its prefillDeltaMs (GGUF base 78.37 ms/tok; .q4e base 27.66 ms/tok); A2 is a cache-hit warm-TTFT overlay instead of a per-token delta. Current .q4e baseline includes landed A7, B6a-B6c, B7.1, B7.2, and B8a+B8b (measured prefill on e0e6adc 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s; 5.42 / 5.16 / 5.85 ms/tok). T2 owns prefill work (A1, A3–A5, A7, A9, B6a–B6c, B7.1, B7.2, B8); cross-cutting nodes (A2, A6, D1) require both T1 and T2; A8 depends on T3 (KV cache & long context).",
        source: "cd42a83 · 5b19ac8 · 4cbec65 · 407d8e5 · 530b8c5 · 11de762 · 763a8a2 · 82e49ea · 2622a68 · e0e6adc · docs/PIN_HITRATE.md"
      },
      {
        id: "T3",
        name: "KV Cache & Long Context",
        short: ["KV Cache", "Long Context"],
        branch: "ROOT",
        tier: 0,
        kind: "root",
        prereqs: [],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "KV baseline · 32K ctx lens",
        prefill: "no direct @2K delta · tracks 64K–128K ctx",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 0,
        rating: "Baseline",
        verdict: "Phase baseline for KV-cache residency and long-context reach, tracked separately from T1/T2 performance. The arena currently keeps QSA KV + indexer K resident in VRAM and auto-ladders ctx up to 32,768 (plan_kv / QWEN4_KV_CTX); QSA attends only the ~2,048-token indexer pick (512 x 4 blocks). A8 Sparse QSA KV Ring is the candidate for lossless 64K–128K context; the prefix_cache/kv_disk tier has landed (52658fd..62cf666). Zero speed delta at 2K.",
        mechanism: "KV cache and long-context baseline: QSA attends only to the ~2,048-token indexer pick (indexer_budget=2048 = 512 x 4 blocks), so older KV can live in pinned host RAM and only selected blocks are gathered per step. The arena auto-ladders ctx to 32,768 max with the whole qsa_kv + qsa_idx_k resident in VRAM, so 64K–128K does not fit today; qsa_idx_k also scales with ctx. The landed prefix_cache/kv_disk tier persists CRC-checked *.qkv snapshots under $QWEN4_KV_DIR (default 4 GiB budget). A8 depends on T3; no per-token decode/prefill delta.",
        source: "src/arena.v plan_kv / qsa_kv / qsa_idx_k · src/consts.v indexer_budget=2048 · src/kv_disk.v"
      },

      {
        id: "A1",
        name: "Skip lm_head on Prompt Tokens",
        short: ["Skip lm_head", "on Prompt"],
        branch: "A",
        tier: 1,
        kind: "normal",
        prereqs: ["T2"],
        decodeDelta: 0,
        prefillDeltaMs: -5.91,
        impactShort: "done · +8% prefill",
        prefill: "12.76→13.80 tok/s (256 tok)",
        ttft: "~148 s @ 2k (proj.)",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 0.2,
        rating: "S-Tier",
        verdict: "Implemented in 2f54603; measured +8.1% prefill with bit-identical tokens.",
        mechanism:
          "forward_token(tok, temp, need_logits=false) advances KV/GDN/PLE but skips gguf_hc_final + gguf_head. Wired into --gguf-gen, --gguf-profile, --gguf-serve, and the UDS GGUF arm; logits/NLL/router-trace keep it on. 256-token prompt: 12.76→13.80 tok/s; head=7.36 ms/token.",
        source: "2f54603 · src/gguf_model.v · src/serve_uds.v"
      },
      {
        id: "A2",
        name: "Prefix Cache Integration",
        short: ["Prefix Cache", "(prefix_cache.v)"],
        branch: "A",
        tier: 1,
        kind: "normal",
        prereqs: ["T1", "T2"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "warm 0.133 s",
        prefill: "0.133 s warm vs 45.49 s cold",
        ttft: "0.133 s warm",
        vramMiB: 0,
        rssGiB: 0.12,
        pplDelta: 0,
        effort: 1.5,
        rating: "S-Tier",
        verdict: "Implemented in 7ba35b8; warm TTFT 0.133 s vs 45.49 s cold, hit=99%, VRAM unchanged. Landed disk tier (52658fd..62cf666): disk-persistent prefix snapshots (src/kv_disk.v, default 4 GiB), system/tools shape protected from eviction, single-flight FIFO gateway queue + KV snapshot guards, cold-reset divergence logging. A2.2 candidate (boundary checkpoints) still open.",
        mechanism:
          "GGUF PrefixCache uses dynamic PrefixSizes and the .q4e snapshot logic. State-only snapshot was 63.10 MiB/slot (GDN 62.9 MB + conv 2.9 MB + PLE 0.3 MB + indexer rolling 5 KB); two slots = 126.2 MiB host. A2.1/A3 (8a6ed9c) adds token-keyed snapshots with positional QSA KV + indexer K, longest-prefix eviction, EINTR retries, and structured prefix frames. Landed disk tier (52658fd..62cf666): src/kv_disk.v persists each snapshot as a CRC-checked *.qkv under $QWEN4_KV_DIR (default 4 GiB budget), the primary system/tools shape is protected from eviction, and the gateway uses a single-flight FIFO queue with KV snapshot guards. A2.2 (candidate, from vkllm F5): N semantic boundary checkpoints (system prompt + each turn + every 2,048 tok) with pinned host-RAM buffers and a copy-on-write QSA KV buffer — targets multi-prefix switching / rewind TTFT rather than linear continuation; ~63 MiB host RAM per checkpoint, decodeDelta 0.",
        source: "7ba35b8 · 8a6ed9c · 52658fd..62cf666 · src/serve_uds.v · src/kv_disk.v"
      },
      {
        id: "A3",
        name: "Batched GPU dp4a GEMM",
        short: ["Batched GPU", "dp4a GEMM"],
        branch: "A",
        tier: 2,
        kind: "normal",
        prereqs: ["A1"],
        decodeDelta: 0,
        prefillDeltaMs: -22.6,
        impactShort: "prefill GPU (pending)",
        prefill: "GPU 27.6 → 5.0 ms/tok",
        ttft: "solo ~20 tok/s",
        vramMiB: 16,
        rssGiB: 0,
        pplDelta: 0,
        effort: 5,
        rating: "A-Tier",
        verdict: "Still pending. The 8a6ed9c commit label 'A3' is prefix snapshots/HUD, not this GPU dp4a node. Phase 6a's NO-GO does not change this; 6b stays un-greenlit until A3 or a pinned-expert path changes the balance.",
        mechanism:
          "Batched GPU dp4a GEMM with B_tile=4. Reuse the Q8_1 dp4a unpack across four tokens; 16 MiB scratch at B=64. Supports Q8_0/Q6_K/Q5_K/Q4_K/IQ4_XS. Phase 6b scopes this; no batched GPU dense kernel is wired yet, and 6b is not greenlit after the 6a NO-GO.",
        source: "docs/GGUF_PHASE6.md · tech-tree A3 pending"
      },
      {
        id: "A4",
        name: "Expert-Grouped AVX2 Batching",
        short: ["Expert-Grouped", "AVX2 Batching"],
        branch: "A",
        tier: 2,
        kind: "trap",
        prereqs: ["A1"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "NO-GO · pin-ON −22%",
        prefill: "10.09→7.91 tok/s (chunk 256, pin ON)",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0.1,
        pplDelta: 0,
        effort: 4,
        rating: "NO-GO (measured)",
        verdict: "Measured NO-GO at ad79bed: with pinning ON, chunking is reproducibly ~22% slower; with pinning OFF it is within noise. 6b is not greenlit. This NO-GO is the GGUF path only: the .q4e engine already ships a layer-major chunked prefill (csrc/prefill_sm61.cu, pf_b=256, CSR expert buckets, dp4a gemm_q3k).",
        mechanism:
          "avx2_moe_chunk_gguf buckets (token,rank) by expert and is bit-identical (27/27), and it is 5.4% faster in isolation at B=256. But the 6a driver loses: pin ON 10.09 / 8.00 / 7.91 tok/s at chunk 1 / 128 / 256; pin OFF flips sign (8.81 vs 7.94, 5.62 vs 6.96, 9.58 vs 8.94). Causes: amortization saturates at M≈8, the chunk path bypasses pin_slab and forfeits concurrent GPU-pinned experts, and GDN/router/shared/PLE stay per token.",
        source: "ad79bed · csrc/avx2_moe.c · src/gguf_model.v"
      },
      {
        id: "A5",
        name: "Full Chunked Prefill",
        short: ["Chunked Prefill", "(B=64..128)"],
        branch: "A",
        tier: 3,
        kind: "normal",
        prereqs: ["A3", "A4"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "blocked by 6a",
        prefill: "withdrawn (6a NO-GO)",
        ttft: "—",
        vramMiB: 16,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2,
        rating: "Blocked",
        verdict: "Blocked: 6a chunking is a measured NO-GO, so there is no working MoE batch path. Only viable if a pinned-expert bucket or A3 GPU batch GEMM changes the balance.",
        mechanism:
          "The 45-52 tok/s / 39-46 s @ 2k projection is withdrawn. A5 needs both a GPU dense batch (A3) and a CPU MoE batch (A4); A4's 6a driver is reproducibly ~22% slower with pinning ON and within noise with pinning OFF, and it bypasses GPU-pinned experts. 6a-1's avx2_moe_chunk_gguf remains a correct primitive to reuse.",
        source: "ad79bed NO-GO · docs/GGUF_PHASE6.md"
      },
      {
        id: "A6",
        name: "Native MTP Speculative (blk.40 nextn)",
        short: ["Native MTP", "Speculative"],
        branch: "A",
        tier: 3,
        kind: "trap",
        prereqs: ["T1", "A3", "A4"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "dead end",
        prefill: "B=2..3 verify; needs >75% accept",
        ttft: "—",
        vramMiB: 45,
        rssGiB: 0,
        pplDelta: 0,
        effort: 7,
        rating: "TRAP (4 GB)",
        verdict: "A 24 GB-card optimization that becomes a CPU-memory trap on 4 GB.",
        mechanism:
          "Verifying B=2 touches 14.2 experts/layer (1.78x CPU weight bytes); B=3 touches 19.7 (2.46x). Add 9.2 ms per draft step for blk.40 + lm_head. Break-even needs roughly >75% acceptance; prose (~55%) is a net slowdown. Independent corroboration: vkllm reports DFlash2 regressing 5.4 → 5.1 words/s on a 4-core laptop.",
        source: "blk.40.nextn.* parsed but skipped; docs/GGUF_PHASE0.md"
      },

      {
        id: "A7",
        name: "Prefill pf_b Scaling (tail-alias)",
        short: ["Prefill pf_b", "d_pin_pool alias"],
        branch: "A",
        tier: 2,
        kind: "normal",
        prereqs: ["T2"],
        decodeDelta: 0,
        prefillDeltaMs: -1.21,
        impactShort: "prefill 1.05-1.35x (measured)",
        prefill: "1.05x@2K · 1.35x@8K · 1.32x@16K",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 5,
        rating: "Done · measured",
        verdict: "Done · measured. Landed (00d75e1, 5b19ac8) via 170.7 MiB tail-aliasing of d_pin_pool (133 slots [1307..1440), keeping 1,307 pinned experts live and pin = 1440 intact at 32K ctx). decodeDelta: 0. Measured vs pf_b=256 baseline (bit-exact): 2K 36.15→37.8 t/s (1.05x, diag 26.98 ms/tok); 8K 22.2→29.9 t/s (1.35x); 16K 21.5→28.3 t/s (1.32x, diag 35.32 ms/tok). Diagnostic findings: falsifies the earlier 4-6.5x MoE-only projection (~2x ceiling on current kernels); N=8 DMA ring at pf_b=256 was neutral (36.15→36.25 t/s); Pass-1 pinned (3.85 ms/exp) vs Pass-2 unpinned (4.21 ms/exp) proved the 9.46 ms/tok ring wait is GPU GEMM compute backpressure, not PCIe. Cumulative .q4e prefill after B7.1 (4cbec65) + B6a (407d8e5): quiet 2K 42.9 tok/s [23.28 ms/tok] / 16K 37.8 [26.45 ms/tok, attn 13.36→6.53]; busy-host re-verify 2K 41.4–42.6 / 16K 35.3 [28.31 ms/tok]; final tree with B6b+B6c+fix: 2K 52.0 / 8K 38.7 / 16K 33.5 tok/s.",
        mechanism: "PrefillScratchViews is 25.8 MiB at pf_b=256 and scales ~82.8 KiB/token: 87.9 MiB at 1024 and 170.7 MiB at 2048; attention is micro-chunked at pf_mc=64 (fixed part stays 5.1 MiB, no pf_b x ctx materialization). The 170.7 MiB scratch aliases the tail 133 slots [1307..1440) of the 1,440-slot, 1,856 MiB d_pin_pool during prefill only; slots >=1307 are clamped out of Pass-1 and invalidated on prefill exit, preserving 1,307 pinned experts (90.8%) and pin = 1440 at 32K ctx with zero extra VRAM. arena_pinned_prefill stays 32 MiB for packet staging; the 2-slot ping-pong stays (N=8 ring measured neutral: 36.15→36.25 t/s). Measured vs pf_b=256 baseline (bit-exact): 2K 36.15→37.8 t/s (1.05x, diag 26.98 ms/tok); 8K 22.2→29.9 t/s (1.35x); 16K 21.5→28.3 t/s (1.32x, diag 35.32 ms/tok). Falsifies the earlier 4-6.5x MoE-only projection (~2x ceiling on current kernels). Breakdown @16K (35.32 ms/tok): moe_q3k 11.35 ms (~177 GFLOP/s), qsa_index 6.44 ms (+6.26 ms from 2K), dense_q4_0 ~5.8 ms (~505 GFLOP/s), hc 4.87 ms (1.31M launches/chunk), qsa_attend 2.76 ms, gdn_core 1.69 ms, router 0.69 ms, ple 0.67 ms. Pass-1 pinned (3.85 ms/exp) vs Pass-2 unpinned (4.21 ms/exp) proved the 9.46 ms/tok ring wait is GPU GEMM compute backpressure, not PCIe. Cumulative with B7.1+B6a: 2K 42.9 tok/s [23.28 ms/tok], 16K 37.8 tok/s [26.45 ms/tok]; final tree with B6b+B6c+fix: 2K 52.0 / 8K 38.7 / 16K 33.5 tok/s.",
        source: "5b19ac8 · 00d75e1 · 4cbec65 · 407d8e5 · src/arena.v · src/model.v prefill_prepare/prefill_release"
      },
      {
        id: "A8",
        name: "Sparse QSA KV Ring",
        short: ["Sparse QSA KV", "Ring + host gather"],
        branch: "A",
        tier: 3,
        kind: "normal",
        prereqs: ["T3"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "long ctx · 64K–128K (proj.)",
        prefill: "no @2K delta; enables lossless 64K-128K ctx (proj.) — tracked under T3",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 8,
        ctxUnlock: "64K–128K",
        rating: "Candidate",
        verdict: "Candidate (hold cleared): lossless 64K-128K Q8_0 context on 4 GB via a 16K-32K VRAM KV ring plus a pinned-RAM sparse gather for QSA's fixed indexer_budget=2048 (512 x 4 blocks). Tracks under the T3 KV Cache & Long Context baseline, not T1/T2 prefill performance. The prefix_cache/kv_disk tier has landed (52658fd..62cf666), so the coordination hold is cleared; still an unimplemented candidate, deliberately not in progress.next.",
        mechanism: "QSA attends only to the ~2,048-token indexer pick, so older KV can live in pinned host RAM and only the selected blocks are gathered per step (<= ~21.2 MiB, <= ~2.8 ms at ~8 GB/s), keeping the result lossless (same KV values). The arena currently auto-ladders ctx to 32,768 max (plan_kv / QWEN4_KV_CTX) with the whole qsa_kv + qsa_idx_k resident in VRAM, so 64K-128K does not fit today. Needs qsa_idx_k residency planning at long ctx (indexer K also scales with ctx) plus a ring/gather design; the landed prefix_cache/kv_disk tier covers persistent snapshots.",
        source: "src/arena.v plan_kv / qsa_kv / qsa_idx_k; src/consts.v indexer_budget=2048; src/kv_disk.v"
      },
      {
        id: "A9",
        name: "Batched Prefill Endgame",
        short: ["Prefill Endgame", "A7+B7.2+B6c capstone"],
        branch: "A",
        tier: 3,
        kind: "endgame",
        prereqs: ["A7", "B6c", "B7.2"],
        decodeDelta: 0,
        prefillDeltaMs: -0.56,
        impactShort: "prefill endgame · 4.85 ms/tok (proj.)",
        prefill: "4.85 ms/tok @2K (~206 t/s) on e0e6adc baseline + A9 −0.56 (proj.); 16K already 5.85 ms/tok after B8a/B8b",
        ttft: "~9.93 s @2K (proj.)",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2.5,
        rating: "Endgame",
        verdict: "Candidate capstone (.q4e, prefill-only, decodeDelta: 0, pin = 1440 preserved): finishes the batched prefill path on top of A7 (pf_b=2048 tail-alias), B7.2 (2D MMQ landed 82e49ea), B6a–B6c, and the partially landed B8a+B8b (2622a68, e0e6adc). Measured baseline on e0e6adc: 2K 184.7 tok/s (11.09 s), 8K 193.7 (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 (96.17 s, 5.85 ms/tok), pin = 1440, gate0 179/179. A9 carries the remaining -0.56 ms/tok endgame delta so Prefill Endgame totals 4.85 ms/tok @2K (~206 t/s) with 0 new VRAM. B8c (Block-16 FA2 + __dp4a QK^T QSA attend) is the parallel Branch B candidate and projects cool ~230 tok/s with 16K under the ~75 s boost cliff.",
        mechanism: "Full .q4e prefill endgame after A7+B7.2+B6c+B8a/B8b: B6c batches HC/router/GDN/PLE across pf_mc=64 and is landed in 11de762; B6b batched head_norm/RoPE, Q8_0 KV append, sparse attention + reduce_gate is landed in 530b8c5; B7.2 2D register-tiled + SMEM-staged __dp4a MMQ is landed in 82e49ea; B8a double-buffered pinned host PLE staging + io_uring next-chunk prefetch is landed in 2622a68 and B8b fused bit-exact Hyper-Connections prefill is landed in e0e6adc (measured e0e6adc 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s; model delta -2.14 ms/tok; 0 extra VRAM). 763a8a2 removes the CPU quant_kv_q8 in-place K block-0 aliasing and its GPU mirror. A9's own delta is the -0.56 ms/tok remainder so Prefill Endgame totals 4.85 ms/tok @2K. Remaining A9 work is re-tuning pf_b/pf_mc and the 2-slot DMA ring after B7.2/B8, plus overlapping the residual MoE GEMM with attention/HC; B8c (Block-16 FA2 + __dp4a QK^T QSA attend) is the parallel Branch B candidate for the residual qsa_attend floor (qsa_attend ~1.34 → ~0.45 ms/tok, KLD-gated cos >= 0.9999). Scratch stays aliased (pv.moe_pkt_dev / pv.ydelta_dev / d_pin_pool tail; 0 new VRAM, pin = 1440 preserved). Not implemented; decodeDelta 0 (prefill-only).",

        source: "5b19ac8 · 4cbec65 · 407d8e5 · 530b8c5 · 11de762 · 763a8a2 · 82e49ea · 2622a68 · e0e6adc · csrc/prefill_sm61.cu · csrc/qsa_sm61.cu · src/model.v"
      },

      {
        id: "B1",
        name: "GPU-Side Sampling + Op Fusion",
        short: ["GPU Sampling", "+ Op Fusion"],
        branch: "B",
        tier: 1,
        kind: "normal",
        prereqs: ["T1"],
        decodeDelta: -2.2,
        prefillDeltaMs: 0,
        impactShort: "partial · landed (+4.5%)",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 1.5,
        landed: true,
        rating: "A-Tier (partial)",
        verdict: "Partial and landed: greedy GPU argmax already ships in both engines; 528f202 fused the `.q4e` decode HC/shared glue (−~280 launches, +1.5%) and 77dab05 batched routed gate/up/swiglu/combine (679→~340 launches, gate+up 33.5→42.3 GB/s, quiet A/B 26.02→27.19 tok/s, +4.5%), all bit-identical with 0 spills. Remaining: temp>0 GPU sampling/top-k, QSA KV CPU round-trip, PLE gather.",
        mechanism:
          "`src/model.v` runs qwen4_argmax_f32 + 4-byte D2H for temp=0, but temp>0 still copies the 1 MB logits and samples on CPU. Landed fusions (bit-exact, gpu_parity max|d|=0): qwen4_hc_norm_quant (rmsnorm+quant), qwen4_hc_down_inj (down+inject), qwen4_hc_reduce_quant (reduce+quant, publishes block Q8_1 so GDN/QSA/head skip quant_q8_1), qwen4_swiglu_quant_q8_1 (shared expert), qwen4_moe_add3 (two residual adds, same fp32 order). B1b: fixed 8-slot grids driven by a device meta packet — qwen4_moe_gate_up (gate+up in one launch), qwen4_moe_swiglu_quant, qwen4_moe_combine; down GEMV stays per-expert (8-slot grid was slower at 18.5 vs 21.7 GB/s and breaks ordered accumulation). Launch count ~2,140→~1,860→~340. Pin cap 1800 measured inside host noise (coverage 43.8→47.6%), kept at 1440. Remaining launch-bound items: QSA KV DtoH/CPU-quant/HtoD round-trip (~0.2–0.25 ms/tok), PLE gather CPU quantiser, and temp>0 GPU top-k.",
        source: "528f202 · 77dab05 · docs/Q4E_PHASE_B1.md · src/model.v argmax path"
      },
      {
        id: "B2",
        name: "CUDA Graphs for Decode",
        short: ["CUDA Graphs", "for Decode"],
        branch: "B",
        tier: 2,
        kind: "trap",
        prereqs: ["B1"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "NO-GO · neutral",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 3,
        rating: "NO-GO (measured)",
        verdict: "B2a prototyped the 30 GDN decode blocks as CUDA graphs (opt-in QWEN4_CUDA_GRAPHS=1, default off), measured perf-neutral on sm_61 (27.24 off vs 26.96 on tok/s; equal medians), then reverted. B2b is not worth pursuing; do not re-open (docs/Q4E_B2A.md).",
        mechanism:
          "Each GDN layer's fixed, pos-independent [hc_pre, gdn, hc_post, hc_pre] block (21 launches) was captured as one graph, lazily on the first decode token; QSA stayed eager (pos-dependent RoPE/KV/indexer offsets). The routed-MoE down became qwen4_moe_down_slot (static shape, bit-identical, REG:50, 0 spills). Byte-identical on held-out prompts and on determinism for both gate states; libcuda surface 24->31 then reverted to 24. Neutral because .q4e decode is GPU-bound on large GEMVs with the host enqueuing ahead, so Pascal graph-replay overhead (~5-8 us x 30/token) cancels the saved launch overhead.",
        source: "1b9aad4 (reverted) · docs/Q4E_B2A.md"
      },
      {
        id: "B3",
        name: "Boot-Time GPU AoS → SoA Repack",
        short: ["Boot GPU AoS", "to SoA Repack"],
        branch: "B",
        tier: 2,
        kind: "normal",
        prereqs: ["T1"],
        decodeDelta: -5.5,
        prefillDeltaMs: 0,
        impactShort: "-5.5 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 5,
        rating: "A-Tier",
        verdict: "Candidate (unimplemented): zero disk change; lifts K-quant GEMV bandwidth toward 75-85 GB/s.",
        mechanism:
          "Repack Q6_K/Q5_K/Q4_K/Q8_0 AoS → SoA in memory during gguf_model_open. The GGUF file stays untouched.",
        source: "gguf_model_open repack path",
        excludes: ["D1"]
      },
      {
        id: "B4",
        name: "Shared-Mem LUT K-Quant Decode",
        short: ["Shared-Mem LUT", "K-Quant Decode"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["B3"],
        decodeDelta: -3,
        prefillDeltaMs: 0,
        impactShort: "-3.0 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 4,
        rating: "B-Tier",
        verdict: "Candidate (unimplemented): useful, but diminishing returns after the SoA repack.",
        mechanism:
          "Precomputed shared-memory tables for Q5_K/Q6_K dequantization relieve the GP107 decode-ALU stall.",
        source: "GP107 sm_61 decode",
        excludes: ["D1"]
      },
      {
        id: "B5",
        name: "Phase 7a/7b GPU Decode",
        short: ["Phase 7a/7b", "GPU Decode"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["T1"],
        decodeDelta: -3.45,
        prefillDeltaMs: 0,
        impactShort: "−3.45 ms (measured)",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 3,
        rating: "S-Tier",
        verdict: "Landed and gated in 9cf2027 + 2a1c22a: −3.45 ms/tok combined (7a −1.99, 7b −1.47); quiet decode ~13.8–14.2 tok/s.",
        mechanism:
          "7a (9cf2027): qwen4_gemv_gguf_q8_0_wide, 1 row/warp, 4 rows per 128-thread CTA, 65 CTAs single wave; [8192,260] 39.6→70.2 GB/s (−1.99 ms), 38 regs, 0 spills, cos=1.0000000. 7b (2a1c22a): qwen4_hc_norm_quant/down_split/sig_reduce fuse rmsnorm+quant, sigmoid+silu+quant, and sigmoid+hc_reduce; 646→325 non-GEMV launches (−1.47 ms mean A/B), 56/52/28 regs, 0 spills. Combined −3.45 ms/tok (13.2–13.5 → ~13.8–14.2 tok/s quiet); hc 9.40→~6–7 ms. The ple 7.5→0.55 ms profile drop is queued-work sync attribution, not a PLE change.",
        source: "9cf2027 · 2a1c22a · docs/GGUF_PHASE7.md §5–§6"
      },
      {
        id: "B6a",
        name: "Batched QSA Indexer + topk512",
        short: ["B6a Indexer", "topk512 + n_active"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["T2"],
        decodeDelta: 0,
        prefillDeltaMs: -1.65,
        impactShort: "landed · indexer + topk512",
        prefill: "with A7+B7.1: 2K 42.9 t/s [23.28 ms/tok] · 16K 37.8 [26.45 ms/tok; attn 13.36→6.53]",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2,
        rating: "Done · landed",
        verdict: "Done / Landed (407d8e5, bit-exact, pin = 1440). qwen4_qsa_index_score_batch (warp-per-token + 32-group SMEM K tile, 32 regs / 16 KiB SMEM / 0 spills), qwen4_qsa_topk512_batch (__ballot_sync ascending compaction, 38 regs / 1.1 KiB / 0 spills), and qwen4_qsa_attend_q8_dev / _q4_dev (device-resident n_active, removing ~143k DtoH syncs @ 16K). Aliased in dead pv.moe_pkt_dev (5.25 MiB); 0 extra VRAM, pin == 1440. Bit-exact (18,15 / 15,15; 179/179 gate0). Measured (407d8e5): 2K 42.9 t/s (attn 5.81 → 5.12 ms/tok, sum 23.28 ms/tok); 16K 37.8 t/s (attn 13.36 → 6.53 ms/tok, −6.83 ms/tok, sum 26.45 ms/tok). Synchronized attribution cuts qsa_index to 0.009 ms/tok (2K) / 0.122 ms/tok (16K, 0.4%). decodeDelta: 0.",
        mechanism: "Batched QSA indexer stage (B6a): qwen4_qsa_index_score_batch warp-per-token tiled scoring, lane-strided FMA order + warp_sum tree, 32-group SMEM K tile (32 regs / 16 KiB SMEM / 0 spills); qwen4_qsa_topk512_batch radix top-byte cutoff + deterministic ascending-g __ballot_sync compaction writing device n_active (38 regs / 1.1 KiB / 0 spills); qwen4_qsa_attend_q8_dev/_q4_dev read device n_active removing per-token DtoH + cuStreamSynchronize (~143k syncs @16K); batch scratch aliases dead pv.moe_pkt_dev (5.25 MiB), per-token fallback when bn>64; P0 idx_scores sizing in 27690d4. Bit-exact parity (gpu_parity qsa N={64,2048,2049,2052,4096,16384}; attend_q8_dev bit-diff 0/4096); 0 new VRAM, pin = 1440/10240 preserved. Synchronized attribution (763a8a2, QWEN4_PIN_DYNAMIC=0) shows qsa_index at 0.009 ms/tok (2K) / 0.122 ms/tok (16K, 0.4%). decodeDelta 0 (prefill-only).",
        source: "407d8e5 · 27690d4 · csrc/qsa_sm61.cu · src/kernels.v · src/model.v"
      },
      {
        id: "B6b",
        name: "Batched QSA Attention + Prep",
        short: ["B6b Attention", "head_norm/KV/attend"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["B6a"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "landed · 16K attn ~4.2 ms normalized",
        prefill: "2K neutral [42.4 t/s @load~3] · 16K attn 5.40 raw @load~9.6 = ~4.2 normalized vs 6.53 (13.36→~4.2 total, ~−9.2 ms/tok)",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2,
        rating: "Done · landed",
        verdict: "Done / Landed (530b8c5, bit-exact, pin = 1440): qwen4_head_norm_rope_batch, qwen4_qsa_kv_append_q8_batch, qwen4_qsa_attend_q8_batch (8-split bit-exact, cooperative 8-token dequantized float tile in 16 KiB SMEM, 45 regs / 0 spills / 4 CTAs/SM), qwen4_qsa_reduce_gate_batch (28 regs), plus single-shot 32 KiB RoPE upload ring (h_rope_batch). Aliased in dead pv.ydelta_dev (~8.49 of 16 MiB); 0 extra VRAM, pin == 1440. Bit-identical (0.0 max logit diff on 2K Q8; 18,15 / 15,15; 179/179 gate0). Measured: 2K 42.4 t/s (attn 5.21 ms/tok, load ~3); 16K attn 5.40 ms/tok raw under heavy host load (~9.6) = ~4.2 ms/tok load-normalized (total B6a + B6b 16K attn drop: 13.36 → ~4.2 ms/tok, ~−9.2 ms/tok). The latent CPU quant_kv_q8 in-place K block-0 aliasing bug surfaced during B6b, was mirrored for parity, then fixed standalone in 763a8a2 (CPU + GPU mirror removed; parity now checks clean q8_flat). 2K prefill delta 0; decodeDelta: 0.",
        mechanism: "Batched QSA sparse attention + prep stage (B6b, 530b8c5): pf_qsa B6b path does single-shot 32 KiB RoPE upload per micro-chunk into a 1 MiB pinned 32-slot h_rope_batch ring; qwen4_head_norm_rope_batch one (head, token) CTA over n_tok tokens; qwen4_qsa_kv_append_q8_batch grid (bn,2), warp per 32-dim Q8_0 block; indexer append loop over table group-start slices; B6a score/topk; qwen4_qsa_attend_q8_batch grid (2,n_splits,bn) with cooperative 8-token dequantized float tile in 16 KiB SMEM, warp-per-q-head, 8-split exact old lane mapping/reduction order (45 regs / 0 spills / 4 CTAs/SM); qwen4_qsa_reduce_gate_batch grid (16,bn) (28 regs); Q4_0 and non-b6b chunks keep fallback. Scratch aliases dead pv.ydelta_dev (16 MiB; partial O [bn][8][HQ][HD] + m/l + RoPE table ~8.49 MiB); 0 extra VRAM, pin == 1440. Parity: 2-split/contiguous attend was ~5e-7 off and propagated into discrete MoE router flips (2K Q8 logits max ~0.9, 16K tokens 612,1584 vs 15,15); 8-split exact arithmetic matches existing per-token attend bit-for-bit. 763a8a2 subsequently removed the mirrored CPU quant_kv_q8 in-place K block-0 aliasing quirk and updated parity to clean q8_flat. decodeDelta 0 (prefill-only).",
        source: "530b8c5 · 763a8a2 · csrc/qsa_sm61.cu · csrc/gpu_parity.cu · src/model.v · src/arena.v"
      },
      {
        id: "B6c",
        name: "Batched Non-MoE Floor",
        short: ["B6c Non-MoE", "HC + GDN v2 + PLE"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["B6b"],
        decodeDelta: 0,
        prefillDeltaMs: -4.07,
        impactShort: "landed · 2K 52.0 t/s · moe 15.54 ms/tok",
        prefill: "2K 52.0 t/s [19.23 ms/tok, moe 15.54] · 8K 38.7 [moe 22.33] · 16K 33.5 [moe 25.81]; tokens 18,15 / 7721,26125 / 15,15 (pin=1440)",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2,
        rating: "Done · landed",
        verdict: "Done / Landed in 11de762 (bit-exact, pin = 1440/10240 preserved, part of current .q4e baseline): Batched HC (1.31M → 7.7k launches/chunk), 4-way V-row tiled qwen4_gdn_step_batch_v2 (127 → ~56 regs, 64× state traffic cut), chunk-batched router, and batched PLE. Final-tree prefill: 2K tokens 18,15 at 52.0 tok/s [19.23 ms/tok, moe 15.54]; 8K tokens 7721,26125 at 38.7 tok/s [moe 22.33]; 16K tokens 15,15 at 33.5 tok/s [moe 25.81]. Measured scalar delta −4.07 ms/tok vs the B6a+B6b path; decodeDelta 0 (prefill-only).",
        mechanism: "Batched non-MoE floor stage (B6c, 11de762): batch HC across pf_mc=64 to collapse 1.31M launches/chunk → ~7.7k; 4-way V-row tiled qwen4_gdn_step_batch_v2 with 127 → ~56 regs and 64× state traffic cut; chunk-batched router; batched PLE (csrc/aux_sm61.cu, hc_mix_sm61.cu, ple_sm61.cu, prefill_sm61.cu, router_sm61.cu; wired in src/kernels.v and src/model.v). Scratch aliases dead MoE buffers during attention/HC micro-chunks; 0 extra VRAM, pin = 1440 preserved. Bit-exact golden tokens unchanged at 2K 18,15 / 8K 7721,26125 / 16K 15,15; determinism and gate0 179/179 pass. The coarse stage totals do not isolate cuEventSynchronize on the 2-slot DMA ring; per-event instrumentation is needed to confirm short-tail ring pressure.",
        source: "11de762 · csrc/aux_sm61.cu · csrc/hc_mix_sm61.cu · csrc/ple_sm61.cu · csrc/prefill_sm61.cu · csrc/router_sm61.cu · src/kernels.v · src/model.v"
      },
      {
        id: "B7.1",
        name: "Register-Tiled sm_61 __dp4a MMQ",
        short: ["Register-Tiled MMQ", "gemm_q3k + soa"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["T2"],
        decodeDelta: 0,
        prefillDeltaMs: -1.5,
        impactShort: "landed · gemm_q3k +27%",
        prefill: "B7.1 isolated: gemm_q3k +27% (251.1 GF/s raw @ M=16) · q4_0_soa +15–20% large / +62% small-K; final tree 2K 52.0 / 8K 38.7 / 16K 33.5 t/s",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 10,
        rating: "Done · landed",
        verdict: "Done / Landed (B7.1, 4cbec65, bit-exact, pin = 1440; part of current .q4e baseline): PF_M_TILE 4→8 for qwen4_gemm_q4_0_soa with q4_unpack_soa; PF_M_TILE_Q3K 8→16 for qwen4_gemm_q3k with row indices staged in SMEM srow[8][16] and row_stride/k_off computed on the fly; __launch_bounds__(256,3). Resources: qwen4_gemm_q3k 54 regs / 0 spills / 7,680 B smem; qwen4_gemm_q4_0_soa 53 regs / 0 spills → 4 CTAs/SM each. Isolated gains: gemm_q3k +27% at M = 16/64 (196.8 → 251.1 GF/s raw, 229.9 GF/s chain; in-situ 2K ~228 GF/s = 2.3% of GP107's 10.0 TOPS __dp4a peak @ 1,628 MHz); gemm_q4_0_soa +15–20% large (~551–568 GF/s), +62% small-K (228.5 → 370.1 GF/s). Why B7.1 capped out: qwen4_gemm_q3k (and q4_0_soa) kept BN_warp = 1 with no shared-memory activation tile — all 8 warps independently read xq8k from global/L2; the separate B7.2 node landed in 82e49ea for the 2D/SMEM tiling gap. Gates: gpu_parity prefill cos=1.0000000, driver G1.1, determinism bit-identical, gate0 179. Benchmarks (bit-exact 18,15 / 15,15): quiet 2K 42.9 tok/s [23.28 ms/tok], 16K 37.8 [26.45 ms/tok]; busy-host 2K 41.4–42.6 at load 3–4, 16K 35.3 at load 7.5 [28.31 ms/tok]. Isolated q3kbench M=16: 531.6 µs/chunk (~186 GFLOP/s). decodeDelta 0 (prefill-only).",
        mechanism: "Unpack Q3_K (2 int32 words + 1 scale/lane) and Q4_0 (8 int32 words/lane) once per block and reuse across BM = 16 (qwen4_gemm_q3k) and BM = 8 (qwen4_gemm_q4_0_soa). q4_unpack_soa hoists the 8 int32 word unpack out of the token loop; qwen4_gemm_q3k stages row_idx[BM] in shared memory srow[warp][BM] (0 registers) and computes xb = xq8k + srow*row_stride + k_off on the fly to avoid spilling 64-bit row pointers. Grids in src/model.v and gpu_parity.cu match the new M tiles; __launch_bounds__(256,3) targets >=3 CTAs/SM; resources verify 54/53 regs, 0 spills, 4 CTAs/SM. Bit-exact parity (gpu_parity prefill). Isolated gains: gemm_q3k +27% at M = 16/64 (196.8 → 251.1 GF/s raw, 229.9 GF/s chain; in-situ 2K ~228 GF/s = 2.3% of GP107's 10.0 TOPS __dp4a peak @ 1,628 MHz); gemm_q4_0_soa +15–20% large (~551–568 GF/s), +62% small-K (228.5 → 370.1 GF/s). Capped at BN_warp = 1 with no shared-memory activation tile — all 8 warps independently read xq8k from global/L2; B7.2 landed in 82e49ea for 2D/SMEM tiling. 2-slot DMA-ring diagnostic at 2K (temporary counters, reverted): ev_sync 8.16 ms/tok out of 10.48 ms/tok MoE, CPU copy 0.29, GEMM launch 0.03, end-of-layer stream_sync 0.35; unpinned=5,260, pinned=611 expert-layer events. The ev_sync wait is GPU compute backpressure through the slot-reuse event, not PCIe or CPU copy; N = 8 DMA ring was skipped at B7.2 (82e49ea): chunks 6–8 event_sync doubling 1.07 → 2.16 ms/tok confirms compute-paced, not PCIe-saturated. decodeDelta 0 (prefill-only).",
        source: "4cbec65 · verification report · src/model.v · csrc/prefill_sm61.cu · csrc/gpu_parity.cu"
      },
      {
        id: "B7.2",
        name: "2D Register-Tiled + SMEM MMQ",
        short: ["2D MMQ", "BN64 · SMEM staged"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["B7.1"],
        decodeDelta: 0,
        prefillDeltaMs: -11.68,
        impactShort: "landed · 2D MMQ 3.07–3.48 TOPS",
        prefill: "measured 2K 131.9 t/s (7.55 ms/tok) · 8K 134.7 (7.40) · 16K 93.5 (10.67); 8K 3.61× / 16K 2.8×",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 4,
        rating: "Done · landed",
        verdict: "Done / Landed (82e49ea, bit-exact, cos = 1.0000000, pin == 1440, gate0 179/179): qwen4_gemm_q4_0_soa_2d 72 regs / 3,840 B SMEM / 0 spills / 3.07–3.48 TOPS warm [2.31–2.62 TOPS @ 1.33 GHz]; qwen4_gemm_q3k_2d (cnt > 8) 80 regs / 10,880 B SMEM / 0 spills / 1.20–1.30 TOPS. End-to-end measured prefill: 2K 131.9 tok/s (15.53 s, 7.55 ms/tok; 135.2 inst.), 8K 134.7 tok/s (60.82 s, 7.40 ms/tok — 3.61× over 37.3, clears 75 s boost window), 16K 93.5 tok/s (175.18 s, 10.67 ms/tok; 101.0 inst. — 2.8× over 33.5, chunks 1–5 at boost). N = 8 DMA ring skipped: chunks 6–8 event_sync doubling 1.07 → 2.16 ms/tok confirms compute-paced, not PCIe-saturated. Model delta: -11.68 ms/tok @2K (19.23 → 7.55 ms/tok); A9 carries the remaining -0.56 ms/tok (at 82e49ea Prefill Endgame was 6.99 ms/tok @2K; with B8a+B8b landed on e0e6adc it is 4.85 ms/tok @2K). Next: B8 Non-GEMM Prefill Floor (B8a+B8b landed e0e6adc; B8c remaining).",
        mechanism: "B7.2 2D register-tiled + SMEM-staged __dp4a MMQ landed in 82e49ea for qwen4_gemm_q4_0_soa_2d (72 regs / 3,840 B SMEM / 0 spills; 3.07–3.48 TOPS warm, 2.31–2.62 TOPS @ 1.33 GHz) and qwen4_gemm_q3k_2d (cnt > 8; 80 regs / 10,880 B SMEM / 0 spills; 1.20–1.30 TOPS). cos = 1.0000000, pin == 1440, gate0 179/179. End-to-end prefill on 82e49ea: 2K 131.9 tok/s (15.53 s, 7.55 ms/tok; 135.2 inst.), 8K 134.7 tok/s (60.82 s, 7.40 ms/tok; 3.61× over 37.3, clears the 75 s boost window), 16K 93.5 tok/s (175.18 s, 10.67 ms/tok; 101.0 inst.; 2.8× over 33.5, chunks 1–5 at boost). N = 8 DMA ring skipped: chunks 6–8 event_sync doubling 1.07 → 2.16 ms/tok confirms compute-paced, not PCIe-saturated. Model prefillDeltaMs -11.68 (19.23 → 7.55 ms/tok @2K); A9 keeps -0.56 ms/tok remainder (6.99 ms/tok @2K at 82e49ea; 4.85 ms/tok with B8a+B8b landed). decodeDelta 0 (prefill-only).",
        source: "82e49ea · qwen4_gemm_q4_0_soa_2d / qwen4_gemm_q3k_2d · csrc/prefill_sm61.cu · src/model.v"
      },
      {
        id: "B8",
        name: "Non-GEMM Prefill Floor",
        short: ["Non-GEMM Floor", "B8a+B8b · B8c next"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["B7.2"],
        decodeDelta: 0,
        prefillDeltaMs: -2.14,
        impactShort: "partial · B8a+B8b landed",
        prefill: "measured 2K 184.7 t/s (5.42 ms/tok) · 8K 193.7 (5.16) · 16K 170.4 (5.85); B8c → ~230 t/s (proj.)",
        ttft: "11.09 s @2K (measured); B8c pushes 16K under ~75 s cliff (proj.)",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 6,
        rating: "Partially Landed (B8a + B8b)",
        landed: true,
        verdict: "Partially Landed (.q4e, prefill-only, decodeDelta: 0, pin = 1440 preserved; in current baseline): B8a landed in 2622a68 (double-buffered pinned host PLE staging 2 × 5 MiB h_ple_batch + 256 KiB h_ple_rows, 0 extra VRAM, background io_uring chunk c+1 prefetch keyed by prefill_chunk_tag; ple cut to 0.09 / 0.03 / 0.01 ms/tok, 2K 139.5 t/s, 8K 142.5 t/s, 16K 101.9 t/s [−14.5 s], bit-exact). B8b landed in e0e6adc (fused bit-exact Hyper-Connections prefill: qwen4_hc_post_norm_quant_batch 46 regs, qwen4_hc_down_2d 72 regs + qwen4_hc_down_combine 27 regs, qwen4_hc_up_2d 64 regs, qwen4_hc_reduce_quant_batch 56 regs; all 0 spills, mism = 0, aliased in pv.ydelta_dev, 0 extra VRAM; hc cut 4.5× ~2.28 → ~0.51 ms/tok). Measured on e0e6adc (pin = 1440, 179/179 gate0, both qwen4_gp107 and qwen4_serve rebuilt): 2K 184.7 tok/s (11.09 s), 8K 193.7 tok/s (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 tok/s (96.17 s, 5.85 ms/tok). Model prefillDeltaMs -2.14 (7.55 → 5.41 ms/tok @2K). B8c remaining (candidate): Block-16 FlashAttention-2 + __dp4a Q(Q8_1) × K(Q8_0) QK^T + n_splits = 2 QSA sparse attention (qsa_attend ~1.34 → ~0.45 ms/tok, KLD-gated cos >= 0.9999), projecting cool ~230 tok/s and pushing 16K under the ~75 s boost cliff (~69–71 s / ~225+ tok/s).",
        mechanism: "B8a: double-buffered pinned host PLE staging (2 × 5 MiB h_ple_batch + 256 KiB h_ple_rows, 0 extra VRAM) with background io_uring chunk c+1 prefetch keyed by prefill_chunk_tag; cut ple to 0.09 / 0.03 / 0.01 ms/tok (2K 139.5 t/s, 8K 142.5 t/s, 16K 101.9 t/s [−14.5 s], bit-exact). B8b: fused bit-exact Hyper-Connections prefill kernels (qwen4_hc_post_norm_quant_batch 46 regs, qwen4_hc_down_2d 72 regs + qwen4_hc_down_combine 27 regs, qwen4_hc_up_2d 64 regs, qwen4_hc_reduce_quant_batch 56 regs; all 0 spills, mism = 0, aliased in pv.ydelta_dev, 0 extra VRAM); cut hc 4.5× (~2.28 → ~0.51 ms/tok). Measured on e0e6adc: 2K 184.7 tok/s (11.09 s), 8K 193.7 tok/s (42.29 s; 194.4 w/o n_out >= 64 guard), 16K 170.4 tok/s (96.17 s, 5.85 ms/tok); model prefillDeltaMs -2.14 (7.55 → 5.41 ms/tok @2K). B8c remaining (candidate): Block-16 FlashAttention-2 + __dp4a Q(Q8_1) × K(Q8_0) QK^T + n_splits = 2 QSA sparse attention (qsa_attend ~1.34 → ~0.45 ms/tok, KLD-gated cos >= 0.9999), projecting cool ~230 tok/s and pushing 16K under the ~75 s boost cliff (~69–71 s / ~225+ tok/s). decodeDelta 0 (prefill-only).",
        source: "2622a68 (B8a) · e0e6adc (B8b) · csrc/prefill_sm61.cu · src/model.v"
      },

      {
        id: "C1",
        name: "AVX2 Prefetch + Gate/Up Fusion",
        short: ["AVX2 Prefetch", "+ Gate/Up Fuse"],
        branch: "C",
        tier: 1,
        kind: "trap",
        prereqs: ["T1"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "dead end · neutral",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2,
        rating: "Dead end (measured)",
        verdict: "7c implemented the gate/up fusion + 2× unroll: −4.4% only when cache-resident; real 12 GB streaming decode is neutral (moe_cpu 38.48/40.07 → 38.68/40.34 ms). Prefetch was neutral and dropped.",
        mechanism:
          "Microbench (8 experts ≈ 11 MB): 36.2→34.6 ms (−4.4%); real IQ3_XXS streams ~12 GB and is DRAM/TLB-bound, so moe_cpu is unchanged. dot1_* 2× c-unroll + fused dot2_* gate+up are bit-identical with 0 spills; the prefetch probe was 82.6 vs 82.3 ms. See C4 / docs/GGUF_PHASE7.md §9.",
        source: "f6dc4b2 · docs/GGUF_PHASE7.md §9"
      },
      {
        id: "C2",
        name: "Dynamic Async Expert Cache",
        short: ["Dynamic Async", "Expert Cache"],
        branch: "C",
        tier: 2,
        kind: "normal",
        prereqs: ["T1"],
        decodeDelta: -2.8,
        prefillDeltaMs: 0,
        impactShort: "done · +7% (.q4e)",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0.011,
        pplDelta: 0,
        effort: 4,
        rating: "S-Tier (.q4e)",
        verdict: "Landed in fff7706, default-on in 766de48 (QWEN4_PIN_DYNAMIC=1, QWEN4_DYN_K=2; =0 restores static route_cal byte-for-byte): coverage 29.5→62.9% @4k / 28.5→62.7% @32k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s; bit-exact, 0 extra VRAM, ~5.2 MiB pinned staging at K=2.",
        mechanism:
          "Deterministic sliding-window LRU into the existing 1440-slot slab: ≥2 hits in 32 tokens → per-layer proposal → global top-K, LRU victim; H2D on a dedicated dsw stream, 4-thread AVX2 host copy into a double-buffered ring under the LM head; compute waits on the swap event, so runs are bit-identical. QWEN4_DYN_K=2 is the quiet-host optimum (+7.7%), K=8 the under-load choice (+7–27%). Coverage 29.5→62.9% @4k and 28.5→62.7% @32k; sync_ms rises 13.5–14.0→16.0–18.9 ms as pinned work moves to the GPU critical path. Default-on since 766de48 (PIN_DYNAMIC=1, DYN_K=2); cache only arms when dyn_init_cache succeeds (pinning unavailable leaves hooks inert), pinned staging sized by effective cap (2 rings x K = 5.2 MiB at K=2), =0 reproduces pre-C2 byte-for-byte.",
        source: "fff7706 · 766de48 · docs/PIN_HITRATE.md §C2"
      },
      {
        id: "C3",
        name: "Multi-Type Pin (IQ2_S + IQ3_XXS)",
        short: ["Multi-Type Pin", "(IQ2_S+IQ3)"],
        branch: "C",
        tier: 2,
        kind: "trap",
        prereqs: ["T1"],
        decodeDelta: -2.2,
        prefillDeltaMs: 0,
        impactShort: "dead end",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 6,
        rating: "D-Tier (Trap)",
        verdict: "Cannot create pin bytes when VRAM is already 3,650 / 4,096 MiB.",
        mechanism:
          "Adds IQ2_S and IQ3_XXS GPU kernels to redistribute the same 1,176 MiB ceiling across 40 layers instead of 17. Two new kernels for <2.5 ms (~+0.4 tok/s).",
        source: "IQ2_S + IQ3_XXS kernels",
        excludes: ["D1"]
      },
      {
        id: "C4",
        name: "Phase 7c CPU IQ* Decode",
        short: ["Phase 7c", "CPU IQ* Decode"],
        branch: "C",
        tier: 2,
        kind: "normal",
        prereqs: ["T1"],
        decodeDelta: 0,
        prefillDeltaMs: 0,
        impactShort: "done · neutral",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 3,
        rating: "Done · neutral",
        verdict: "Landed in f6dc4b2: 2× c-loop unroll + fused gate+up, bit-identical, 0 spills. Real IQ3_XXS moe_cpu 38.48/40.07 → 38.68/40.34 ms (neutral); bench-iq −4.4% only when cache-resident. CPU side closed: streaming is DRAM/TLB-bound.",
        mechanism:
          "Step 1: 2× c-unroll in dot1_iq3_s/iq2_s/iq3_xxs/iq2_xxs/iq2_xs (both gathers in flight, per-block acc in k order → bit-identical). Step 2: fused dot2_* gate+up via avx2_moe_dot_iq2() when gate_t == up_t (all 40 layers); down keeps Step 1; IQ1_M control unchanged. Prefetch probe neutral and dropped. Bench: 36.2→34.6 ms (−4.4%); real: 38.48/40.07→38.68/40.34 ms. Greedy tokens byte-identical (2539373480582268146); gates 170/170, G1.1, parity, determinism.",
        source: "f6dc4b2 · docs/GGUF_PHASE7.md §9"
      },

      {
        id: "D1",
        name: "Imatrix Linear RCO (.q4e v2)",
        short: ["Imatrix Linear", "RCO (.q4e v2)"],
        branch: "D",
        tier: 2,
        kind: "fork",
        prereqs: ["T1", "T2"],
        decodeDelta: -33.6,
        prefillDeltaMs: 0,
        impactShort: "tooling landed · pack pending",
        prefill: "no direct TTFT gain",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 10.1,
        pplDelta: 0.07,
        effort: 8,
        rating: "In progress (tooling landed)",
        verdict:
          "In progress (tooling landed, no v2 artifact yet): 0f4c7dd preflight + plan, d4520be C/OpenMP imatrix-weighted Q4_0/Q3_K quantisers (+NumPy reference/tests), 3a567e9 repack.py --core-only/--imatrix; gate0 178. Remaining: batched-prefill imatrix collector + corpus, 60 GB FP8 streaming pack, PPL/bench validation. Architectural fork: replaces vpgather IQ* with linear K-quants; mutually exclusive with B3/B4/C3.",
        mechanism:
          "Imatrix linear RCO: 20 Q4_K + 56 Q3_K + 44 Q2_K experts plus a Q6_K SoA head. Eliminates vpgather and enables 40-layer pinning. ~23.7 tok/s quiet, ~2.35 est. PPL, 12.8 GiB RSS. Source Qwen/Qwen4-35B-A3B-FP8 is reachable/shape-aligned (60.16 GB, 33 shards); core-only streaming budget 16.2 GiB; v2 reuses v1 engram. Quantiser searches imatrix-weighted MSE scales with fp16-rounded scales in the exact v1 block layout (Q4 ~0.86x / Q3 ~0.89x weighted MSE vs RTN, ~38 M params/s → Q3 ~14 min). Packer --core-only skips engram tensors/shards and --imatrix threads per-tensor importance (moe_in, routed_down.<layer>.<expert>, attn_in/ssm_out/attn_output, shared_down, lm_head; embed plain-MSE; unmatched tensors RTN). External gate (vkllm requant.py --imatrix bounds): Q3 ≈ +3.2% PPL / 0.095 KL; iq2_mix ≈ +9.2% PPL / 0.208 KL. iq2_mix overlaps C3's measured trap.",
        source: "0f4c7dd · d4520be · 3a567e9 · docs/Q4E_D1_IMATRIX.md · tools/d1_quant.c · tools/repack.py",
        excludes: ["B3", "B4", "C3"]
      },
      {
        id: "D2",
        name: "40-Layer Adaptive Linear Endgame",
        short: ["40L Adaptive", "Linear Endgame"],
        branch: "D",
        tier: 3,
        kind: "endgame",
        prereqs: ["D1", "B1", "C2"],
        decodeDelta: -2.7,
        prefillDeltaMs: 0,
        impactShort: "-2.7 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2.5,
        rating: "Endgame",
        verdict: "Candidate (not built): approaches the GP107 GDDR5 + DDR4 physical floor (~33 ms/tok). Depends on D1 (tooling landed, v2 core pending), B1 (fusions + batched MoE landed, remaining sampling/QSA/PLE work) and C2 (default-on).",
        mechanism:
          "Full 40-layer topic-adaptive LRU plus the fused GPU core. The synergy comes from covering all 40 layers with the adaptive cache instead of only the 17 GGUF IQ3_S layers. Not yet built; waits on a validated D1 v2 core and the remaining B1 items.",
        source: "40-layer endgame"
      }
    ],

    presets: [
      {
        id: "baseline",
        engine: "gguf",
        name: "GGUF Baseline",
        nodes: ["T1", "T2", "T3", "A1", "A2", "B5"],
        expected: { ms: 72.35, tps: 13.82, days: 4.7, prefillMs: 72.46, prefillTps: 13.8, ttft2kS: 148.4 },
        summary: "A1 + A2 + 7a/7b shipped on GGUF: model decode 13.8 tok/s, prefill 13.8 tok/s @2K (12.76→13.80 measured at 256 tok), warm TTFT 0.133 s."
      },
      {
        id: "quick",
        engine: "q4e",
        name: "Quick-Win Polish (.q4e)",
        nodes: ["T1", "T2", "T3", "A2", "A7", "B6a", "B6b", "B6c", "B7.1", "B7.2", "B8", "C2", "B1"],
        expected: { ms: 70.8, tps: 14.12, days: 38.0, prefillMs: 5.41, prefillTps: 184.84, ttft2kS: 11.08 },
        summary:
          "Current .q4e baseline plus B1 landed HC/shared fusions and batched routed MoE; remaining B1 work is temp>0 GPU sampling/top-k, QSA KV round-trip and PLE gather. Baseline prefill includes landed A7+B6a-c+B7.1+B7.2+B8a/B8b (e0e6adc; 2K 184.7 tok/s / 5.41 ms/tok); cached multi-turn TTFT ~0.1 s; RSS and PPL essentially unchanged."
      },
      {
        id: "gguf",
        engine: "gguf",
        name: "Max Zero-Copy GGUF",
        nodes: ["T1", "T2", "T3", "A1", "A2", "B5", "A3", "B3", "B4"],
        expected: { ms: 63.85, tps: 15.66, days: 18.7, prefillMs: 49.86, prefillTps: 20.06, ttft2kS: 102.1 },
        summary:
          "Decode path to 15.7 tok/s; keeps IQ3_XXS and ~3.0 GiB RSS. Includes the shipped 7a/7b GPU decode; C1/7c is retired as neutral. B1/B2 are .q4e GPU-core items and are not in this GGUF path. A4/A5 chunked prefill are withdrawn after the 6a NO-GO; A3 GPU dense batching remains pending, so uncached prefill is not claimed."
      },
      {
        id: "q4e-baseline",
        engine: "q4e",
        name: "Current .q4e Baseline",
        nodes: ["T1", "T2", "T3", "A2", "A7", "B6a", "B6b", "B6c", "B7.1", "B7.2", "B8", "C2"],
        expected: { ms: 73.0, tps: 13.7, days: 36.5, prefillMs: 5.41, prefillTps: 184.84, ttft2kS: 11.08 },
        summary: "Current measured .q4e baseline: A2 prefix cache + C2 dynamic cache + landed A7 + B6a + B6b + B6c + B7.1 + B7.2 + B8a/B8b prefill chain (4cbec65, 407d8e5, 530b8c5, 11de762, 82e49ea, 2622a68, e0e6adc; quant_kv_q8 fix 763a8a2): 2K 131.9 / 8K 134.7 / 16K 93.5 tok/s at 82e49ea → 2K 184.7 / 8K 193.7 / 16K 170.4 tok/s on e0e6adc (11.09 / 42.29 / 96.17 s; 5.42 / 5.16 / 5.85 ms/tok), pin=1440, gate0 179/179. Model base is the shared 75.8 ms research model; the scorecard .q4e decode baseline is 20.05 tok/s (quiet default after C2+B1 ~27.2 tok/s)."
      },
      {
        id: "prefill-endgame",
        engine: "q4e",
        name: "Prefill Endgame (.q4e)",
        nodes: ["T1", "T2", "T3", "A2", "C2", "A7", "B6a", "B6b", "B6c", "B7.1", "B7.2", "B8", "A9"],
        expected: { ms: 73.0, tps: 13.7, days: 39.0, prefillMs: 4.85, prefillTps: 206.19, ttft2kS: 9.93 },
        summary:
          "Batched .q4e prefill capstone on the current baseline (A7 + B6a + B6b + B6c + B7.1 + B7.2 + B8a/B8b landed; B8 measured e0e6adc at 2K 184.7 tok/s / 5.41 ms/tok): A9 adds the -0.56 ms/tok endgame re-tune/overlap for 4.85 ms/tok @2K (~206 t/s). Decode keeps the baseline C2 cache; A2 warm cache trims multi-turn TTFT."
      },
      {
        id: "endgame",
        engine: "q4e",
        name: "Linear RCO Endgame",
        nodes: ["T1", "T2", "T3", "A2", "A7", "B6a", "B6b", "B6c", "B7.1", "B7.2", "B8", "C2", "B1", "D1", "D2"],
        expected: { ms: 34.5, tps: 28.99, days: 48.5, prefillMs: 5.41, prefillTps: 184.84, ttft2kS: 11.08 },
        summary:
          "Current .q4e baseline plus B1, D1 and D2: replaces vpgather IQ* with imatrix linear K-quants. D1 tooling has landed (quantisers + --core-only/--imatrix packer); v2 core, collector and PPL validation are pending. ~12.8-13.0 GiB RSS, ~2.35 PPL projection, not yet re-anchored to the measured 49.9 ms baseline."
      }
    ],

    rescues: {
      intro:
        "A6 remains a dead end. The rescues below are separate experiments, not path nodes. The common question is whether MTP can reduce exposed CPU expert traffic or overlap it with GPU work without breaking acceptance or PPL.",
      model: {
        baselineMs: 75.8,
        baselineEAct: 8.0,
        cpuBaseMs: 38.0,
        cpuMacMs: 7.3,
        gpuBaseMs: 23.0,
        gpuPerTokenMs: 3.8,
        gpuHeadMs: 7.4,
        gpuHeadStepMs: 0.9,
        draftMs: 9.2,
        b2: { b: 2, eAct: 14.2, weightX: 1.78 },
        b3: { b: 3, eAct: 19.7, weightX: 2.46 },
        budgets: [8, 10, 12, 14, 16, 20]
      },
      ideas: [
        {
          id: "R0",
          name: "Router-predictor-only MTP",
          status: "candidate",
          source: "Inference from the 9.2 ms draft split",
          mechanism:
            "Use the MTP layer as a cheap next-token router predictor, not a token drafter. Skip lm_head and the acceptance test; prefetch or coalesce the predicted expert set for the next decode step.",
          targets: "The 9.2 ms draft step: ~7.4 ms is lm_head, ~1.8 ms is the single MTP transformer layer.",
          upside:
            "No acceptance or PPL change. Attacks the draft overhead directly and may overlap expert reads with GPU dense work.",
          risk:
            "The CPU MoE path is already near the DDR4 ceiling (~16.2 of 17.6-19.1 GB/s). Prefetch cannot create bandwidth; it only helps if reads are latency-bound or can overlap without stealing bandwidth.",
          gate:
            "Measure CPU stall time during the draft/GPU phases. If the CPU is already bandwidth-saturated, stop here.",
          verdict:
            "Best first experiment. Treat the MTP head as a prefetch trigger, not a speculative decoder."
        },
        {
          id: "R1",
          name: "Expert budgeting at verification",
          status: "lossy",
          source: "MoE-Spec-style (as supplied)",
          mechanism:
            "Cap the number of distinct experts loaded per layer during B=2..3 verification, dropping the rare long tail that causes the 1.78x / 2.46x weight-read multiplier.",
          targets: "The CPU expert-read term, which is the dominant MTP cost on this host.",
          upside:
            "The break-even table below shows how much the required acceptance falls as the budget tightens.",
          risk:
            "This changes the target distribution. Speculative exactness and the +0.000 PPL claim no longer hold; acceptance can collapse as the cap tightens.",
          gate:
            "Implement a per-layer expert budget, then measure accepted tokens and PPL against the unmodified IQ3_XXS baseline on code/JSON and prose.",
          verdict:
            "Most direct attack on the bandwidth problem, but it is lossy. Keep it as a separate experiment."
        },
        {
          id: "R2",
          name: "Verification prefetch / coalescing",
          status: "conditional",
          source: "SpecMoE / SP-MoE / Specter-style (as supplied)",
          mechanism:
            "Use the draft step to predict routing and coalesce or prefetch expert transfers across verification.",
          targets: "Exposed expert-read latency during verification.",
          upside:
            "The supplied note reports up to 2.17x / 1.42x over on-demand offloading for Mixtral-8x7B and Llama-4-Scout; those are different hardware and batch regimes.",
          risk:
            "On this host the CPU path is bandwidth-bound and the 4 GB card cannot hold the experts. Prefetch only pays if copies overlap with compute without consuming the same bandwidth.",
          gate:
            "Measure whether expert reads can overlap with GPU dense/head work without slowing the CPU MoE phase.",
          verdict:
            "Conditional. Promising only if the reads are latency-bound, not bandwidth-bound."
        },
        {
          id: "R3",
          name: "Cost-aware draft length",
          status: "conditional",
          source: "Predicted-expert-cost draft length (as supplied)",
          mechanism:
            "Choose K from the predicted expert cost instead of a fixed K. Use K=0 when the predicted expert union is expensive.",
          targets: "Wasted draft work for tokens that are rejected or load many experts.",
          upside:
            "Limits the downside and can keep MTP from being slower than baseline.",
          risk:
            "Mostly a guardrail, not an upside. You still pay the first draft step, and the cost predictor itself needs validation.",
          gate:
            "Compare predicted vs actual expert union and accepted tokens before trusting the controller.",
          verdict:
            "Useful only after R0 or R1 demonstrates a real upside to protect."
        },
        {
          id: "R4",
          name: "Larger batch verification",
          status: "out",
          source: "Batch-amortization argument (as supplied)",
          mechanism:
            "Verify several requests together so expert loads are shared across a moderate batch.",
          targets: "Amortizing expert reads across requests.",
          upside:
            "Verification is nearly free when a moderate batch already activates all experts.",
          risk:
            "This is a single-user local rig with no batch to amortize, and a 4 GB card limits concurrency.",
          gate:
            "Would require a multi-request serving workload with enough VRAM for the batch.",
          verdict: "Out of scope for this host."
        },
        {
          id: "R5",
          name: "Prompt Lookup Decoding (PLD)",
          status: "conditional",
          source: "Prompt-lookup / n-gram drafter (external 1050 Ti fork, unverified)",
          mechanism:
            "Zero-VRAM drafter: copy an exact prompt suffix as the draft (B=4-8) and verify on the target. No MTP head and no lm_head in the draft; the draft is a suffix match, not a learned proposal.",
          targets: "The 9.2 ms MTP draft cost (7.4 ms lm_head + 1.8 ms MTP layer), replaced by a suffix match.",
          upside:
            "No draft model or extra VRAM, and acceptance can be very high on copy-heavy prompts (code, long context).",
          risk:
            "Inherits A6's verify amplification: B=4-8 wakes 3.3-7.2x experts (coupon collector), so it is not unblocked. A DtoD DeltaNet rollback is a new primitive: 62.8 MiB state is 1 read + 1 write = 125.6 MiB at 93.8 GB/s ~ 1.4 ms, unbuilt and unmeasured.",
          gate:
            "Measure accepted tokens AND the expert-union multiplier per verify on code/JSON and prose; worthwhile only if C2 hits >=60% on the draft batch.",
          verdict:
            "Conditional rescue, not a path node. Distinct from learned MTP (R0-R3) but the same MoE memory wall applies."
        },
        {
          id: "R6",
          name: "Cross-layer CPU deferral",
          status: "lossy",
          source: "Cross-layer pipelining (external 4 GB fork, unverified)",
          mechanism:
            "Overlap layer L's ranks 5-8 CPU misses with layer L+1's GPU Attention/GDN by injecting L's routed residual one layer late into the HC residual stream. KLD-gated; zero experts dropped.",
          targets:
            "The serialized GPU non-MoE window (~12.5 ms/token across all 40 layers, not per layer) that currently runs only after each layer's CPU misses finish.",
          upside:
            "Hides C2's measured 7.4-7.8 ms/token cpu_moe: ~3.8 ms/token if only ranks 5-8 are deferred (half), up to ~7.4 ms/token if full, whenever KLD stays in budget.",
          risk:
            "Not bit-exact: L+1 attention reads a residual missing L's routed term, so the determinism gates no longer hold and output shifts. Needs a KLD budget plus a per-layer dependency rewrite; the HC residual order is load-bearing.",
          gate:
            "Measure KLD vs the exact path on code/JSON and prose at half/full deferral; proceed only if KLD stays under budget while the overlap actually hides cpu_moe.",
          verdict:
            "Conditional and lossy. A real decode upside if KLD passes, but it trades the repo's bit-identical determinism for overlap."
        }
      ],
      experimentPlan: [
        "Keep A6 logged as attempted; none of these rescues is a path node.",
        "R0 first: measure the CPU idle/stall window during the MTP/GPU phases. If CPU is already at the DDR4 ceiling, prefetch cannot create bandwidth.",
        "R1 second: add a per-layer expert budget and measure accepted tokens plus PPL on code/JSON and prose.",
        "Use the break-even acceptance in the sensitivity table as the go/no-go threshold; do not assume the current acceptance survives capping.",
        "Only then try R2/R3. R4 is out of scope for a single-user 4 GB rig."
      ]
    },

    modelSwap: {
      title: "Swift Qwen4-35B-A3B",
      license: "Apache 2.0",
      headline: "26-54% fewer thinking tokens; +0.1 to +7.1pp on most benchmarks at xhigh",
      intro:
        "Swift is a post-trained checkpoint, not an optimization node on the base IQ3_XXS path. It is not a per-token decode optimization; its deltas cannot be added to the 75.8 ms baseline. Treat it as a parallel artifact.",
      benchmarkNote:
        "Reported BF16, reasoning effort xhigh, 5 seeds. Token columns are fewer-vs-base percentages. Terminal-Bench 2.1 and DeepSWE v1.1 use local token budgets (200k / 262k), not Qwen's 1M context, so those rows are not directly comparable to the base model's published 1M-context numbers.",
      benchmarkFoot:
        "The speed claim is end-to-end task time from fewer thinking tokens, not a higher decode tok/s. At equal decode speed, 26% fewer tokens is about 1.35x task speedup; 54% fewer is about 2.17x. The release's 2.5x headline is a separate task-level claim and should be measured on the target workload.",
      benchmarks: [
        { name: "Terminal-Bench 2.1*", base: 70.11, swift: 77.12, delta: 7.0, meanTok: 48.2, medianTok: 54.2 },
        { name: "DeepSWE v1.1*", base: 52.21, swift: 53.39, delta: 1.2, meanTok: 25.5, medianTok: 28.3 },
        { name: "LiveCodeBench (32k)", base: 65.03, swift: 72.16, delta: 7.1, meanTok: 40.5, medianTok: 35.1 },
        { name: "AIME 2026", base: 94.0, swift: 95.33, delta: 1.3, meanTok: 30.6, medianTok: 21.5 },
        { name: "IFBench (strict)", base: 43.8, swift: 44.6, delta: 0.8, meanTok: 38.5, medianTok: 29.2 },
        { name: "GPQA-Diamond", base: 87.07, swift: 87.17, delta: 0.1, meanTok: 26.0, medianTok: 31.3 },
        { name: "C-Eval", base: 91.77, swift: 92.2, delta: 0.4, meanTok: 27.9, medianTok: 21.4 },
        { name: "MMLU-Pro", base: 84.91, swift: 84.48, delta: -0.4, meanTok: 32.9, medianTok: 21.1 }
      ],
      quantNote:
        "The post benchmarks BF16, Q8_0, and Q4_K_M. Q4_K_M is 33.6 GiB, larger than this host's 30 GB DDR4; BF16 and Q8_0 are far larger. The local target is the GSQ-RCO IQ3_S quant, which the post does not benchmark.",
      quants: [
        { name: "BF16 (vLLM)", size: "105.1 GiB", gpqa: 87.17, meanTok: 5702, medianTok: 980 },
        { name: "GGUF Q8_0", size: "55.9 GiB", gpqa: 85.96, meanTok: 5650, medianTok: 1026 },
        { name: "GGUF Q4_K_M", size: "33.6 GiB", gpqa: 83.94, meanTok: 5903, medianTok: 1043 }
      ],
      ideas: [
        {
          id: "E0",
          name: "Swift IQ3_S model swap",
          status: "candidate",
          source: "UkisAI Swift Qwen4-35B-A3B GSQ-RCO (Apache 2.0)",
          mechanism:
            "Replace the base IQ3_XXS artifact with Swift GSQ-RCO IQ3_S and keep the same engine path, then measure.",
          targets: "Accuracy headroom plus 26-54% fewer thinking tokens at xhigh.",
          upside:
            "At equal decode tok/s, fewer thinking tokens imply about 1.35-2.17x task-time speedup. The release's 2.5x headline is task-level, not decode tok/s.",
          risk:
            "Different checkpoint and quant. Tokenizer, Engram/ngram compatibility, VRAM pin behavior, and local PPL/bench are unmeasured. IQ3_S may be larger or slower per token than IQ3_XXS.",
          gate:
            "Run --gguf-check --validate, then local PPL/bench and decode tok/s on the same host before adopting.",
          verdict:
            "Best first model-swap experiment. Do not add its deltas to the base path."
        },
        {
          id: "E1",
          name: "Spend accuracy on a lower quant",
          status: "conditional",
          source: "Swift quant check (BF16 / Q8_0 / Q4_K_M)",
          mechanism:
            "Use Swift's accuracy headroom to accept a smaller quant for speed or memory.",
          targets: "Quant size and per-token cost.",
          upside:
            "The post shows Q4_K_M at 83.94% GPQA-D vs 87.17% BF16: 3.1pp below the base xhigh 87.07% on that one benchmark.",
          risk:
            "Q4_K_M is 33.6 GiB, too large for 30 GB RAM; Q8_0 and BF16 are larger. The local IQ3_S quant is unmeasured, and the +7pp agentic gains may not survive it.",
          gate:
            "Measure IQ3_S PPL/bench against base IQ3_XXS; do not infer the local result from Q4_K_M.",
          verdict:
            "Conditional. The quant in the post is not the quant this host can run."
        },
        {
          id: "E2",
          name: "Spend accuracy on lower effort",
          status: "trap",
          source: "Swift model card / GPQA-D effort table",
          mechanism:
            "Drop reasoning effort to save tokens and gain speed.",
          targets: "Thinking-token count.",
          upside: "None demonstrated below xhigh.",
          risk:
            "The release explicitly does not recommend other efforts. Swift low is 82.22% vs base low 84.24% on GPQA-D, so it gives up the Swift advantage.",
          gate: "Do not ship unless a local workload A/B contradicts the release.",
          verdict: "Trap on this release. Use xhigh."
        },
        {
          id: "E3",
          name: "End-to-end token reduction",
          status: "candidate",
          source: "Reported 26-54% fewer thinking tokens",
          mechanism:
            "Use the model's shorter reasoning traces; task time falls even if decode tok/s is unchanged.",
          targets: "Task latency, not per-token decode.",
          upside:
            "At equal decode tok/s: 26% fewer tokens is about 1.35x task speedup; 54% fewer is about 2.17x. The 2.5x headline is a separate task-level claim.",
          risk:
            "The dashboard's 13.2 tok/s decode metric does not improve automatically; the win is wall-clock on multi-token reasoning tasks.",
          gate: "Measure wall-clock task time, not only decode tok/s.",
          verdict: "The real speed mechanism. Keep it separate from decode metrics."
        },
        {
          id: "E4",
          name: "Portfolio: Swift + base",
          status: "fork",
          source: "Risk-managed adoption",
          mechanism:
            "Use Swift IQ3_S for agentic/code tasks and keep base IQ3_XXS for prose, low-RSS, or fallback.",
          targets: "Workload-specific accuracy and latency.",
          upside:
            "Captures the +7pp agentic gains without making Swift the only artifact.",
          risk:
            "Two artifacts and two eval tracks; more disk/RAM and operations. The gateway/HUD must expose artifact selection.",
          gate: "Artifact-aware routing and a local A/B harness.",
          verdict: "Pragmatic fork if local Swift IQ3_S passes the quality gate."
        }
      ],
      gates: [
        "Verify tokenizer, Engram, and ngram-table compatibility before loading Swift.",
        "Run --gguf-check --validate on the Swift GGUF; confirm tensor names/shapes and blk.40 handling.",
        "Measure local PPL/bench on the IQ3_S quant, not BF16 or Q4_K_M.",
        "Measure decode tok/s and wall-clock task time on the same 4 GB host.",
        "Re-profile the static expert pin set; do not reuse the base 912-expert trace.",
        "Keep base IQ3_XXS as a fallback; the swap is a fork, not an additive node."
      ]
    },

    traps: [
      {
        id: "A6",
        title: "Native MTP (blk.40 nextn)",
        subtitle: "Speculative verify on a CPU-offloaded MoE",
        verdict: "Break-even needs >~75% acceptance; prose (~55%) is a net slowdown.",
        detail:
          "At B=2 the router touches 14.2 experts/layer (1.78x CPU weight bytes); B=3 touches 19.7 (2.46x). Add 9.2 ms per draft step for blk.40 + lm_head. On this 4 GB rig the head is parsed and skipped today, so the VRAM cost is only the dense layer (~35-50 MiB) — the cost is CPU memory traffic, not VRAM.",
        metrics: [
          { b: 2, k: 1, eAct: 14.2, weightX: 1.78, cpu: 82.2, gpu: 38.9, draft: 9.2, step: 130.3, tps65: 12.7, tps75: 13.4, tps85: 14.2 },
          { b: 3, k: 2, eAct: 19.7, weightX: 2.46, cpu: 115.3, gpu: 43.6, draft: 18.4, step: 177.3, tps65: 11.7, tps75: 13.0, tps85: 14.5 },
          { b: 4, k: 3, eAct: 24.6, weightX: 3.08, cpu: 146.1, gpu: 48.3, draft: 27.6, step: 222.0, tps65: 10.6, tps75: 12.3, tps85: 14.4 }
        ],
        recommendation:
          "Park on 4 GB. Revisit only if the model becomes GPU-resident or acceptance is measured high on the target workload."
      },
      {
        id: "C3",
        title: "Multi-Type Pin (IQ2_S + IQ3_XXS)",
        subtitle: "Reshuffling a saturated VRAM ceiling",
        verdict: "D-Tier: two new kernels for <2.5 ms (~+0.4 tok/s).",
        detail:
          "VRAM is already 3,650 / 4,096 MiB. Adding IQ2_S does not create pin bytes; it redistributes the same 1,176 MiB slab across 40 layers instead of 17. The only win is better layer coverage from an unchanged ceiling.",
        bullets: [
          "3,650 / 4,096 MiB already allocated at baseline.",
          "Same 1,176 MiB pin budget, spread over 40 layers.",
          "Estimated saving: ~2.0-2.5 ms (+0.4 tok/s).",
          "Cost: 6 dev-days plus two new IQ GPU kernels.",
          "No PPL or RSS benefit."
        ],
        recommendation: "Spend the six dev-days on C2 or D1 instead."
      },
      {
        id: "A4",
        title: "Chunked MoE Prefill (Phase 6a)",
        subtitle: "Grouped expert batching on a CPU-offloaded MoE",
        verdict: "Measured NO-GO: pin-ON chunking is reproducibly ~22% slower; pin-OFF is within noise. 6b is not greenlit.",
        detail:
          "Real IQ3_XXS, 512-token prompt, ctx 4096. Greedy tokens are bit-identical and VRAM is 3,650/3,654/3,658 MiB, so the regression is throughput, not correctness.",
        bullets: [
          "pin ON: 10.09 / 8.00 / 7.91 tok/s at chunk 1 / 128 / 256 — reproducibly worse.",
          "pin OFF A/B: 8.81 vs 7.94 (−10%), 5.62 vs 6.96 (+24%), 9.58 vs 8.94 (−7%) — sign flips with host load.",
          "Reason 1: the isolated grouped kernel is only 5.4% faster at B=256; amortization saturates at M≈8.",
          "Reason 2: the chunk path routes all 8 experts to the CPU pool and bypasses pin_slab, forfeiting concurrent GPU-pinned hits.",
          "Reason 3: GDN/router/shared/PLE stay per token, so the layer-major loop adds bookkeeping without removing serialization.",
          "Keep avx2_moe_chunk_gguf (bit-identical, 27/27); do not ship the 6a driver."
        ],
        recommendation: "Revisit only if a pinned-expert bucket path or A3 GPU batch GEMM changes the compute/bandwidth balance."
      },
      {
        id: "C1",
        title: "AVX2 Prefetch + Gate/Up Fusion",
        subtitle: "Cache-resident win that DRAM streaming erases",
        verdict: "Implemented as 7c; −4.4% only on the 11 MB microbenchmark, neutral on real 12 GB decode.",
        detail:
          "7c adds a 2× c-loop unroll and fused gate+up dots (bit-identical, 0 spills). The microbenchmark improves, but real IQ3_XXS moe_cpu is unchanged, so the projected −3 ms does not materialize.",
        bullets: [
          "bench-iq (8 experts ≈ 11 MB): 36.2 → 34.6 ms (−4.4%); IQ3_S +7.4%, IQ1_M unchanged (control).",
          "Real IQ3_XXS (512-token, ctx 4096): moe_cpu 38.48/40.07 → 38.68/40.34 ms (neutral).",
          "Greedy tokens byte-identical; 0 spills; gates 170/170, G1.1, parity, determinism.",
          "Prefetch probe: 82.6 vs 82.3 ms — dropped.",
          "Real streaming is DRAM/TLB-bound across the 12 GB mmap, not gather-port-bound."
        ],
        recommendation: "Keep the bit-identical fusion (it costs nothing) but do not count it as a decode win. Next is C2."
      },
      {
        id: "B2",
        title: "CUDA Graphs for Decode (B2a)",
        subtitle: "Launch-overhead win erased by GPU-bound GEMVs",
        verdict: "Measured NO-GO: 27.24 (off) vs 26.96 (on) tok/s on sm_61, equal medians; prototype reverted.",
        detail:
          "QWEN4_CUDA_GRAPHS=1 captured each of the 30 GDN decode blocks (21 launches) as one graph; QSA stayed eager. The routed-MoE down became qwen4_moe_down_slot (static shape, bit-identical, REG:50, 0 spills). Byte-identical on held-out prompts and determinism for both gate states; the libcuda surface went 24->31 then reverted to 24.",
        bullets: [
          "Best-case: graphs off 27.24 tok/s, on 26.96 tok/s; 160-token medians 19.54 (off) vs 19.70 (on).",
          "Decode is GPU-bound on large GEMVs and the host already enqueues ahead, so Pascal graph-replay overhead (~5-8 us x 30/token) cancels the saved launch overhead.",
          "B2b (d_pos device scalar + capturing the 10 QSA layers) is not worth pursuing.",
          "Driver surface stays closed at 24 libcuda symbols (libcuda-only)."
        ],
        recommendation: "Do not re-open B2. See docs/Q4E_B2A.md."
      }
    ]
  };

  // Engine ownership: GGUF, .q4e, or shared. The switch filters the graph,
  // presets, traps, and HUD; shared nodes appear in both views.
  const ENGINE_OWNERS = {
    gguf: ["A1", "A3", "A4", "A5", "A6", "B3", "B4", "B5", "C1", "C3", "C4"],
    q4e: ["A7", "A8", "A9", "B1", "B2", "B6a", "B6b", "B6c", "B7.1", "B7.2", "B8", "C2", "D1", "D2"],
    shared: ["T1", "T2", "T3", "A2"]
  };
  for (const node of DATA.nodes) {
    const engines = [];
    if (ENGINE_OWNERS.shared.includes(node.id)) engines.push("gguf", "q4e");
    if (ENGINE_OWNERS.gguf.includes(node.id)) engines.push("gguf");
    if (ENGINE_OWNERS.q4e.includes(node.id)) engines.push("q4e");
    node.engines = engines.length ? engines : ["gguf"];
  }

  if (typeof module !== "undefined" && module.exports) module.exports = DATA;
  global.TECHTREE = DATA;
})(typeof globalThis !== "undefined" ? globalThis : this);
