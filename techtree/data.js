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
      snapshot: "2026-12-13",
      branch: "main",
      head: "fff7706",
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
        "Decode uses the clean additive model (75.8 ms base for both engines) + per-node deltas. The engine switch filters nodes/presets and shows each engine's measured baseline separately; `.q4e` deltas are not yet re-anchored to its 49.9 ms measured baseline. Prefill/TTFT and trap rows are measured or calibrated research figures, not new benchmarks.",
      engines: {
        gguf: {
          id: "gguf",
          name: "GGUF IQ3_XXS",
          short: "GGUF",
          modelBaseMs: 75.8,
          baselineNodes: ["T0", "A1", "A2", "B5"],
          note:
            "Zero-copy IQ3_XXS: quality and low-anon-RSS path. Measured 11.73 tok/s, PPL 2.276, 10.26 GB total RSS.",
          measured: { decodeMs: 85.2, decodeTps: 11.73, ppl: 2.276, rssGb: 10.26, rssAnonGb: 2.7, vramMiB: 3646 }
        },
        q4e: {
          id: "q4e",
          name: ".q4e (Q3_K)",
          short: ".q4e",
          modelBaseMs: 75.8,
          baselineNodes: ["T0", "A2", "C2"],
          note:
            "Fast path: measured 20.05 tok/s and 3.0x faster cold prefill. Deltas are still anchored to the 75.8 ms research model.",
          measured: { decodeMs: 49.9, decodeTps: 20.05, ppl: 2.519, rssGb: 13.94, rssAnonGb: 13.82, vramMiB: 3640 }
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
      updated: "2026-12-14",
      head: "407d8e5",
      gates: "gate0 170/170 · test_gguf 22/22 · G1.1 · gpu_parity PASS · determinism bit-identical · C2 bit-exact · B6a bit-exact",
      headline:
        "C2 dynamic cache landed (.q4e opt-in, +7% decode); static route calibration closed; GPU/CPU/prefill closed.",
      summary:
        "A1 (2f54603) measured prefill 12.76→13.80 tok/s, bit-identical. A2 (7ba35b8) warm TTFT 0.133 s vs 45.49 s cold, hit=99%, VRAM unchanged. A2.1 (8a6ed9c) adds token-keyed snapshots, positional QSA KV + indexer K, longest-prefix eviction, EINTR retries, GGUF ctx auto-size, and HUD pipeline. Phase 6a-1 (20760eb) groups GGUF MoE by expert bit-identically (27/27). Phase 6a (ad79bed) wires layer-major chunk prefill but is a measured NO-GO: on real IQ3_XXS (512-token prompt, ctx 4096) pin-ON chunking is reproducibly ~22% slower (10.09→8.00→7.91 tok/s at chunk 1/128/256), while pin-OFF is within noise (8.81 vs 7.94, 5.62 vs 6.96, 9.58 vs 8.94 across load levels). The isolated grouped kernel is only 5.4% faster at B=256, and amortization saturates at M≈8. Greedy tokens are bit-identical; VRAM 3,650–3,658 MiB. Gates at ad79bed: gate0 170/170, test_gguf 22/22, G1.1, parity, determinism. 6b not greenlit; chunking stays opt-in (default 1). Phase 7a (9cf2027) adds qwen4_gemv_gguf_q8_0_wide for [8192,260]: 39.6→70.2 GB/s, −1.99 ms/tok, 38 regs, 0 spills, cos=1.0000000. Phase 7b (2a1c22a) fuses the HC glue into qwen4_hc_norm_quant/down_split/sig_reduce (646→325 launches, −1.47 ms/tok mean A/B, 56/52/28 regs, 0 spills). Combined −3.45 ms/tok (13.2–13.5 → ~13.8–14.2 tok/s quiet); hc 9.40→~6–7 ms. Gates: gate0 170/170, G1.1 clean, gpu_parity all PASS, make determinism bit-identical. Phase 7c (f6dc4b2) is in: 2× c-unroll + fused gate+up, bit-identical, 0 spills. bench-iq 36.2→34.6 ms (−4.4%) only when cache-resident; real IQ3_XXS moe_cpu 38.48/40.07→38.68/40.34 ms (neutral), so CPU streaming is DRAM/TLB-bound at ~38.5–40 ms (~7.3–7.6 GB/s). Prefetch was neutral and dropped. CPU side is closed, as are GPU (−3.45 ms; ~0.1 ms left) and prefill (6a NO-GO; A2/A3 warm cache). Final scorecard (cd42a83): GGUF 11.73 tok/s / cold 41.77 s / warm 6.13 s / 10.26 GB RSS / PPL 2.276 vs .q4e 20.05 tok/s / 13.82 s / 2.44 s / 13.94 GB / 2.519. Static route calibration is closed: balanced (4ef7961) and 27-seed + blend (9ade1bd) all lose to shipped on the held-out mean, so build/route_cal.json stays. C2 (fff7706) replaces static pinning with a deterministic sliding-window LRU: coverage 29.5→62.9% @4k / 28.5→62.7% @32k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s (+7% mean, code +11–21%); bit-exact, 0 extra VRAM, ~11 MiB host. Opt-in in fff7706; the working tree flips default-on (uncommitted). Gates: 170/170, test_gguf 22/22, G1.1, parity, determinism.",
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
            "Deterministic sliding-window LRU into the 1440-slot slab, opt-in (QWEN4_PIN_DYNAMIC=1 in fff7706). Coverage 29.5→62.9% @4k / 28.5→62.7% @32k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s (+7% mean, code +11–21%); sync_ms 13.5–14.0→16.0–18.9 ms; 0 extra VRAM, ~11 MiB host. Bit-exact: =0 reproduces pre-C2, =1 is deterministic. Gates: 170/170, test_gguf 22/22, G1.1, parity, determinism. Working tree flips default-on (uncommitted)."
        },
        {
          id: "P22",
          title: "B6a batched QSA indexer + topk512 (done)",
          status: "done",
          evidence: "407d8e5 · csrc/qsa_sm61.cu · src/kernels.v · src/model.v",
          detail:
            "Landed in 407d8e5: qwen4_qsa_index_score_batch warp-per-token tiled scoring + 32-group SMEM K tile, qwen4_qsa_topk512_batch __ballot_sync compaction, qwen4_qsa_attend_q8_dev device-resident n_active removing ~143k syncs @16K; batch scratch aliased into dead pv.moe_pkt_dev (0 new VRAM, pin = 1440 preserved), per-token fallback when bn>64. Bit-exact parity (gpu_parity qsa N={64,2048,2049,2052,4096,16384}; attend_q8_dev bit-diff 0/4096). Measured 2K 42.9 tok/s [23.28 ms/tok]; 16K 37.8 tok/s [26.45 ms/tok, attn 13.36 → 6.53 ms/tok, −6.83 ms/tok]. Remaining B6 sub-stages: B6c (batched HC/router/GDN/PLE) and B6b (batched QSA attend)."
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
        "GPU side is closed: 7a+7b recovered −3.45 ms/tok; only ~0.1 ms remains on ssm_beta_alpha.",
        "CPU side is closed: 7c is bit-identical and −4.4% only on the 11 MB bench-iq; real 12 GB streaming decode is neutral (moe_cpu ~38.5–40 ms), DRAM/TLB-bound.",
        "Prefill is closed: 6a was NO-GO; A2/A3 prefix caching handles warm multi-turn.",
        "Static route calibration is closed: balanced, 27-seed, and blended traces all lose to the shipped route_cal on the held-out 3-domain mean; keep the shipped table.",
        "C2 dynamic cache roughly doubles held-out coverage (29.5→62.9% @4k) and halves cpu_moe (15.7–19.9→7.4–7.8 ms), but quiet decode gains only ~+7% because pinned work moves onto the GPU critical path; K=2 is the quiet optimum, K=8 the under-load choice.",
        "C2 is bit-exact, adds no VRAM, and is `.q4e`-only; the GGUF path still uses static pinning.",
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
        "C2 (fff7706) is `.q4e`-only and opt-in: coverage 29.5→62.9% @4k / 28.5→62.7% @32k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s; sync_ms 13.5–14.0→16.0–18.9 ms; VRAM 3,292/3,644 MiB, VmSwap 0.",
        "C2 fixed 4 correctness bugs (stale pin_slot on eviction, prefill FP order, restore/RESET pending swap, duplicate victim); =0 reproduces pre-C2, =1 is deterministic.",
        "Static calibration closed (9ade1bd): 27-seed mean 26.8 and blend 28.6 vs shipped 30.8; code hit 13.4/17.2 vs 22.1; shipped route_cal stays.",
        "Working tree: src/model.v flips C2 to default-on (QWEN4_PIN_DYNAMIC=0 opts out) and defaults K=2; uncommitted, not yet measured as default-on.",
        "Stale docs: tasks.md now reflects the implemented Phase 1; docs/GGUF_PHASE7.md has the final scorecard (§8) and 7c result (§9).",
        "Cold prefill is measured only at 512 tokens (GGUF 12.3 t/s / 41.77 s; .q4e 37.1 t/s / 13.82 s). There is no 4K/8K/16K measurement (T0's 155 s @2k is a projection); the external 209 t/s @16K claim is unverified."
      ],
      next: "B7 (gemm_q3k + gemm_q4_0_soa v2) → B6c (batched HC/router/GDN/PLE) → B6b (batched QSA attend)"
    },

    nodes: [
      {
        id: "T0",
        name: "Phase 5b-2 Baseline",
        short: ["Phase 5b-2", "Baseline"],
        branch: "ROOT",
        tier: 0,
        kind: "root",
        prereqs: [],
        decodeDelta: 0,
        impactShort: "baseline",
        prefill: "13.2 tok/s · 155 s @ 2k",
        ttft: "155 s",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 0,
        rating: "UNLOCKED",
        verdict: "Stable measured baseline; 06d9fee instrumentation and 160/160 gate0.",
        mechanism:
          "GGUF IQ3_XXS with 912 pinned IQ3_S experts across 17 layers. Decode is 33.8 ms GPU + 42.0 ms CPU; 3,650 MiB VRAM; 2.7 GiB anon RSS; PPL 2.276. Verified 2026-12-12: 06d9fee instrumentation; balanced trace b3dd507 lifts GGUF mean coverage 14.2→23.0% at 4k and 11.3→19.2% at 32k inside the 17 full-IQ3_S layers.",
        source: "06d9fee · ddbfe96 / 88eb997"
      },

      {
        id: "A1",
        name: "Skip lm_head on Prompt Tokens",
        short: ["Skip lm_head", "on Prompt"],
        branch: "A",
        tier: 1,
        kind: "normal",
        prereqs: ["T0"],
        decodeDelta: 0,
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
        prereqs: ["T0"],
        decodeDelta: 0,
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
        prereqs: ["A3", "A4"],
        decodeDelta: 0,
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
        prereqs: ["T0"],
        decodeDelta: 0,
        impactShort: "prefill 1.05-1.35x (measured)",
        prefill: "1.05x@2K · 1.35x@8K · 1.32x@16K",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 5,
        rating: "Done · measured",
        verdict: "Done · measured. Landed (00d75e1) via 170.7 MiB tail-aliasing of d_pin_pool (133 slots [1307..1440), keeping 1,307 pinned experts live and pin = 1440 intact at 32K ctx). decodeDelta: 0. Measured vs pf_b=256 baseline (bit-exact): 2K 36.15→37.8 t/s (1.05x, diag 26.98 ms/tok); 8K 22.2→29.9 t/s (1.35x); 16K 21.5→28.3 t/s (1.32x, diag 35.32 ms/tok). Diagnostic findings: falsifies the earlier 4-6.5x MoE-only projection (~2x ceiling on current kernels); N=8 DMA ring at pf_b=256 was neutral (36.15→36.25 t/s); Pass-1 pinned (3.85 ms/exp) vs Pass-2 unpinned (4.21 ms/exp) proved the 9.46 ms/tok ring wait is GPU GEMM compute backpressure, not PCIe.",
        mechanism: "PrefillScratchViews is 25.8 MiB at pf_b=256 and scales ~82.8 KiB/token: 87.9 MiB at 1024 and 170.7 MiB at 2048; attention is micro-chunked at pf_mc=64 (fixed part stays 5.1 MiB, no pf_b x ctx materialization). The 170.7 MiB scratch aliases the tail 133 slots [1307..1440) of the 1,440-slot, 1,856 MiB d_pin_pool during prefill only; slots >=1307 are clamped out of Pass-1 and invalidated on prefill exit, preserving 1,307 pinned experts (90.8%) and pin = 1440 at 32K ctx with zero extra VRAM. arena_pinned_prefill stays 32 MiB for packet staging; the 2-slot ping-pong stays (N=8 ring measured neutral: 36.15→36.25 t/s). Measured vs pf_b=256 baseline (bit-exact): 2K 36.15→37.8 t/s (1.05x, diag 26.98 ms/tok); 8K 22.2→29.9 t/s (1.35x); 16K 21.5→28.3 t/s (1.32x, diag 35.32 ms/tok). Falsifies the earlier 4-6.5x MoE-only projection (~2x ceiling on current kernels). Breakdown @16K (35.32 ms/tok): moe_q3k 11.35 ms (~177 GFLOP/s), qsa_index 6.44 ms (+6.26 ms from 2K), dense_q4_0 ~5.8 ms (~505 GFLOP/s), hc 4.87 ms (1.31M launches/chunk), qsa_attend 2.76 ms, gdn_core 1.69 ms, router 0.69 ms, ple 0.67 ms. Pass-1 pinned (3.85 ms/exp) vs Pass-2 unpinned (4.21 ms/exp) proved the 9.46 ms/tok ring wait is GPU GEMM compute backpressure, not PCIe.",
        source: "5b19ac8 · 00d75e1 · src/arena.v · src/model.v prefill_prepare/prefill_release"
      },
      {
        id: "A8",
        name: "Sparse QSA KV Ring",
        short: ["Sparse QSA KV", "Ring + host gather"],
        branch: "A",
        tier: 3,
        kind: "normal",
        prereqs: ["T0"],
        decodeDelta: 0,
        impactShort: "hold · 64K-128K ctx",
        prefill: "lossless 64K-128K ctx (proj.)",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 8,
        rating: "Candidate",
        verdict: "Candidate (hold cleared): lossless 64K-128K Q8_0 context on 4 GB via a 16K-32K VRAM KV ring plus a pinned-RAM sparse gather for QSA's fixed indexer_budget=2048 (512 x 4 blocks). The prefix_cache/kv_disk tier has landed (52658fd..62cf666), so the coordination hold is cleared; still an unimplemented candidate, deliberately not in progress.next.",
        mechanism: "QSA attends only to the ~2,048-token indexer pick, so older KV can live in pinned host RAM and only the selected blocks are gathered per step (<= ~21.2 MiB, <= ~2.8 ms at ~8 GB/s), keeping the result lossless (same KV values). The arena currently auto-ladders ctx to 32,768 max (plan_kv / QWEN4_KV_CTX) with the whole qsa_kv + qsa_idx_k resident in VRAM, so 64K-128K does not fit today. Needs qsa_idx_k residency planning at long ctx (indexer K also scales with ctx) plus a ring/gather design. Coordinate with the in-flight prefix_cache + kv_disk tier.",
        source: "src/arena.v plan_kv / qsa_kv / qsa_idx_k; src/consts.v indexer_budget=2048"
      },

      {
        id: "B1",
        name: "GPU-Side Sampling + Op Fusion",
        short: ["GPU Sampling", "+ Op Fusion"],
        branch: "B",
        tier: 1,
        kind: "normal",
        prereqs: ["T0"],
        decodeDelta: -2.2,
        impactShort: "-2.2 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 1.5,
        rating: "A-Tier (partial)",
        verdict: "Greedy GPU argmax already ships in `.q4e` and GGUF; the open win is op fusion + GPU top-k (~160 launches), not a second argmax.",
        mechanism:
          "`src/model.v` already runs qwen4_argmax_f32 + a 4-byte D2H for temp=0, but temp>0 copies the 1 MB logits and samples on CPU; hc_pre/hc_post and gdn_l2norm/gates/step are still separate launches. This node covers the remaining op fusion + GPU top-k. The -2.2 ms is the unverified fusion projection.",
        source: "src/model.v argmax path; upstream #33707 / #33868 patterns"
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
        prereqs: ["T0"],
        decodeDelta: -5.5,
        impactShort: "-5.5 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 5,
        rating: "A-Tier",
        verdict: "Zero disk change; lifts K-quant GEMV bandwidth toward 75-85 GB/s.",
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
        impactShort: "-3.0 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 4,
        rating: "B-Tier",
        verdict: "Useful, but diminishing returns after the SoA repack.",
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
        prereqs: ["T0"],
        decodeDelta: -3.45,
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
        id: "B6",
        name: "Batched QSA & Non-MoE Prefill",
        short: ["Batched QSA", "Non-MoE Prefill"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["T0"],
        decodeDelta: 0,
        impactShort: "B6a done: 2K 42.9 · 16K 37.8 t/s; B6b/B6c left",
        prefill: "B6a: 42.9 t/s @2K · 37.8 t/s @16K; ~122 t/s @16K with B7+B6 (proj.)",
        ttft: "135 s @16K with B7 (proj.)",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 6,
        rating: "In progress (B6a done)",
        verdict: "B6a landed in 407d8e5 (bit-exact, 0 new VRAM, pin = 1440 preserved): qwen4_qsa_index_score_batch warp-per-token + 32-group SMEM K tile, qwen4_qsa_topk512_batch __ballot_sync compaction, qwen4_qsa_attend_q8_dev device-resident n_active removing ~143k syncs @16K; aliased in pv.moe_pkt_dev. Measured 2K 42.9 tok/s [23.28 ms/tok], 16K 37.8 tok/s [26.45 ms/tok, attn 13.36 → 6.53 ms/tok, −6.83 ms/tok]. Remaining sub-stages: B6c (batched HC/router/GDN/PLE) and B6b (batched QSA attend); full-stack projection ~122 t/s @16K with B7.",
        mechanism: "Parent / Lane: Branch B (.q4e GPU kernels, decodeDelta: 0, pin = 1440 preserved), broken into three stages (B6a / B6c / B6b). B6a (Batched QSA Indexer) DONE (407d8e5): qwen4_qsa_index_score_batch (warp-per-token tiled scoring, lane-strided FMA order + warp_sum tree, 32-group SMEM K tile), qwen4_qsa_topk512_batch (1 CTA/token radix top-byte cutoff + deterministic ascending-g __ballot_sync compaction, writes n_active on device), qwen4_qsa_attend_q8_dev/_q4_dev read n_active from device pointer removing per-token DtoH + cuStreamSynchronize (~143k syncs @16K); batch scratch aliases dead pv.moe_pkt_dev (0 new VRAM), with per-token fallback when bn>64; P0 idx_scores sizing landed in 27690d4. Bit-exact parity (gpu_parity qsa N={64,2048,2049,2052,4096,16384}; attend_q8_dev bit-diff 0/4096). Measured 2K 42.9 tok/s [23.28 ms/tok]; 16K 37.8 tok/s [26.45 vs 31.50 ms/tok, attn 13.36 → 6.53 ms/tok, −6.83 ms/tok]. B6c (Batched Non-MoE Floor) REMAINING: batch HC across pf_mc=64 (1.31M launches/chunk→~2k, 4.87→~1.5 ms/tok), batch router (0.69→~0.15 ms/tok), enable chunked gdn_step_batch (1.69→~0.3 ms/tok, fix 127-reg occupancy), and batch PLE io_uring + GEMMs (0.67→~0.2 ms/tok); saves ~5.9 ms/tok. B6b (Batched QSA Sparse Attention) REMAINING: query-block tiled sparse attention + batched qsa_append/rope (2.76→~1.0 ms/tok, saving ~1.8 ms/tok). Scratch continues to alias dead MoE buffers (moe_pkt_dev / moe_q8) during attention/HC micro-chunks (0 new tail slots, pin = 1440 preserved). B6c and B6b not implemented; decodeDelta 0 (prefill-only).",
        source: "407d8e5 · 27690d4 · Prefill diag profile (A7, 00d75e1); csrc/qsa_sm61.cu · src/kernels.v · src/model.v"
      },
      {
        id: "B7",
        name: "Register-Tiled sm_61 __dp4a MMQ",
        short: ["Register-Tiled MMQ", "gemm_q3k + soa"],
        branch: "B",
        tier: 3,
        kind: "normal",
        prereqs: ["T0"],
        decodeDelta: 0,
        impactShort: "prefill 28.3→~45 t/s @16K (proj.)",
        prefill: "28.3→~45 t/s @16K · 37.8→~73 t/s @2K (proj.)",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 10,
        rating: "Candidate (proj.)",
        verdict: "Candidate (.q4e, Branch B GPU kernels, decodeDelta: 0, pin = 1440 preserved): register-tiled sm_61 __dp4a MMQ. Projected delta: routed Q3_K 11.35→~2.0 ms/tok (@ ~1 TOPS) + dense Q4_0 5.8→~1.9 ms/tok (@ ~1.5 TOPS) = ~−13.2 ms/tok (28.3→~45 t/s @16K, 37.8→~73 t/s @2K). Bit-exact parity; zero extra VRAM.",
        mechanism: "Unpack Q3_K (2 int32 words + 1 scale/lane) and Q4_0 (8 int32 words/lane) once per block into registers and reuse across BM = 16 (gemm_q3k v2) and BM = 8-16 (gemm_q4_0_soa v2), staging row_idx[BM] in SMEM (0 regs) to avoid spills (>= 3 CTAs/SM). Keep row_idx in shared memory and compute xq8k + row_idx[t] * row_stride on the fly instead of hoisting BM 64-bit row pointers into registers. Bit-exact parity; zero extra VRAM. Keep the 2-slot DMA ring (N=8 was neutral); re-check it after B7 lands because short-tail experts (tcount=1..8) can become staging-bound once Q3_K compute drops. Not implemented; decodeDelta 0 (prefill-only).",
        source: "Prefill diag profile (A7, 00d75e1): gemm_q3k ~177 GFLOP/s, gemm_q4_0_soa ~505 GFLOP/s; src/qwen4_sm61.cubin res-usage"
      },

      {
        id: "C1",
        name: "AVX2 Prefetch + Gate/Up Fusion",
        short: ["AVX2 Prefetch", "+ Gate/Up Fuse"],
        branch: "C",
        tier: 1,
        kind: "trap",
        prereqs: ["T0"],
        decodeDelta: 0,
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
        prereqs: ["T0"],
        decodeDelta: -2.8,
        impactShort: "done · +7% (.q4e)",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0.011,
        pplDelta: 0,
        effort: 4,
        rating: "S-Tier (.q4e)",
        verdict: "Landed in fff7706 (opt-in QWEN4_PIN_DYNAMIC=1): coverage 29.5→62.9% @4k; cpu_moe 15.7–19.9→7.4–7.8 ms; decode 24.18→25.79 (K=8)/26.03 (K=2) tok/s; bit-exact, 0 extra VRAM.",
        mechanism:
          "Deterministic sliding-window LRU into the existing 1440-slot slab: ≥2 hits in 32 tokens → per-layer proposal → global top-K, LRU victim; H2D on a dedicated dsw stream, 4-thread AVX2 host copy into a double-buffered ring under the LM head; compute waits on the swap event, so runs are bit-identical. QWEN4_DYN_K=2 is the quiet-host optimum (+7.7%), K=8 the under-load choice (+7–27%). Coverage 29.5→62.9% @4k and 28.5→62.7% @32k; sync_ms rises 13.5–14.0→16.0–18.9 ms as pinned work moves to the GPU critical path. Default off in fff7706; the working tree flips default-on (uncommitted).",
        source: "fff7706 · docs/PIN_HITRATE.md §C2"
      },
      {
        id: "C3",
        name: "Multi-Type Pin (IQ2_S + IQ3_XXS)",
        short: ["Multi-Type Pin", "(IQ2_S+IQ3)"],
        branch: "C",
        tier: 2,
        kind: "trap",
        prereqs: ["T0"],
        decodeDelta: -2.2,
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
        prereqs: ["T0"],
        decodeDelta: 0,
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
        prereqs: ["T0"],
        decodeDelta: -33.6,
        impactShort: "-33.6 ms",
        prefill: "no direct TTFT gain",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 10.1,
        pplDelta: 0.07,
        effort: 8,
        rating: "S-Tier*",
        verdict:
          "Architectural fork: replaces vpgather IQ* with linear K-quants. Mutually exclusive with B3/B4/C3.",
        mechanism:
          "Imatrix linear RCO: 20 Q4_K + 56 Q3_K + 44 Q2_K experts plus a Q6_K SoA head. Eliminates vpgather and enables 40-layer pinning. ~23.7 tok/s quiet, ~2.35 est. PPL, 12.8 GiB RSS. Needs BF16 + imatrix. External gate (vkllm requant.py --imatrix bounds): Q3 ≈ +3.2% PPL / 0.095 KL; iq2_mix ≈ +9.2% PPL / 0.208 KL. iq2_mix overlaps C3's measured trap.",
        source: "imatrix linear RCO .q4e v2",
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
        impactShort: "-2.7 ms",
        prefill: "—",
        ttft: "—",
        vramMiB: 0,
        rssGiB: 0,
        pplDelta: 0,
        effort: 2.5,
        rating: "Endgame",
        verdict: "Approaches the GP107 GDDR5 + DDR4 physical floor (~33 ms/tok).",
        mechanism:
          "Full 40-layer topic-adaptive LRU plus the fused GPU core. The synergy comes from covering all 40 layers with the adaptive cache instead of only the 17 GGUF IQ3_S layers.",
        source: "40-layer endgame"
      }
    ],

    presets: [
      {
        id: "baseline",
        engine: "gguf",
        name: "GGUF Baseline",
        nodes: ["T0", "A1", "A2", "B5"],
        expected: { ms: 72.35, tps: 13.82, days: 4.7 },
        summary: "A1 + A2 + 7a/7b shipped on GGUF: model decode 13.8 tok/s, prefill 13.8 tok/s (256 tok), warm TTFT 0.133 s."
      },
      {
        id: "quick",
        engine: "q4e",
        name: "Quick-Win Polish (.q4e)",
        nodes: ["T0", "A2", "C2", "B1"],
        expected: { ms: 70.8, tps: 14.12, days: 7.0 },
        summary:
          "C2 dynamic cache plus the projected B1 op-fusion/top-k work on .q4e. Cached multi-turn TTFT ~0.1 s; RSS and PPL essentially unchanged."
      },
      {
        id: "gguf",
        engine: "gguf",
        name: "Max Zero-Copy GGUF",
        nodes: ["T0", "A1", "A2", "B5", "A3", "B3", "B4"],
        expected: { ms: 63.85, tps: 15.66, days: 18.7 },
        summary:
          "Decode path to 15.7 tok/s; keeps IQ3_XXS and ~3.0 GiB RSS. Includes the shipped 7a/7b GPU decode; C1/7c is retired as neutral. B1/B2 are .q4e GPU-core items and are not in this GGUF path. A4/A5 chunked prefill are withdrawn after the 6a NO-GO; A3 GPU dense batching remains pending, so uncached prefill is not claimed."
      },
      {
        id: "q4e-baseline",
        engine: "q4e",
        name: "Current .q4e Baseline",
        nodes: ["T0", "A2", "C2"],
        expected: { ms: 73.0, tps: 13.7, days: 5.5 },
        summary: "A2 prefix cache + C2 dynamic cache (opt-in) on .q4e. Model base is the shared 75.8 ms research model; the measured .q4e baseline is 20.05 tok/s."
      },
      {
        id: "endgame",
        engine: "q4e",
        name: "Linear RCO Endgame",
        nodes: ["T0", "A2", "B1", "C2", "D1", "D2"],
        expected: { ms: 34.5, tps: 28.99, days: 17.5 },
        summary:
          "Replaces vpgather IQ* with imatrix linear K-quants. ~12.8-13.0 GiB RSS, ~2.35 PPL, on the .q4e engine. Projection not yet re-anchored to the measured 49.9 ms baseline."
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
    q4e: ["A7", "A8", "B1", "B2", "B6", "B7", "C2", "D1", "D2"],
    shared: ["T0", "A2"]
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
