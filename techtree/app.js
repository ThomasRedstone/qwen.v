(function () {
  "use strict";

  const data = window.TECHTREE;
  if (!data) {
    document.body.innerHTML = "<p style='padding:2rem;font-family:monospace'>Missing techtree data.</p>";
    return;
  }

  const NS = "http://www.w3.org/2000/svg";
  const B = data.meta.baseline;
  const ENGINES = data.meta.engines || {};
  const DEFAULT_ENGINE = data.meta.defaultEngine || "gguf";
  const byId = Object.fromEntries(data.nodes.map((n) => [n.id, n]));
  const ROOT_IDS = data.nodes.filter((n) => n.kind === "root").map((n) => n.id);
  const PRIMARY_ROOT = ROOT_IDS[0] || "";
  const DEFAULT_SELECTED = byId.T2 ? "T2" : PRIMARY_ROOT;
  const $ = (sel, root) => (root || document).querySelector(sel);

  function engineCfg(id) { return ENGINES[id] || ENGINES[DEFAULT_ENGINE]; }
  function nodeEngines(node) { return node.engines || [DEFAULT_ENGINE]; }
  function nodeVisible(node) { return nodeEngines(node).includes(state.engine); }
  function visibleNodes() { return data.nodes.filter(nodeVisible); }
  function isLandedNode(node) {
    return Boolean(node && node.kind !== "trap" && /^Done\b/i.test(node.rating || ""));
  }
  function isPartialLandedNode(node) {
    return Boolean(node && node.kind !== "trap" && /^Partially Landed\b/i.test(node.rating || ""));
  }
  function isResearchedNode(node) {
    return Boolean(
      node && node.kind !== "trap" &&
      (isLandedNode(node) || isPartialLandedNode(node) || node.landed === true)
    );
  }
  function visibleTraps() {
    return data.traps.filter((trap) => {
      const node = byId[trap.id];
      return node && nodeVisible(node);
    });
  }

  // Presentation layout for the lane-based SVG. Kept out of data.js so the
  // research model stays independent of where a node is drawn.
  const LAYOUT = {
    T2: { x: 20, y: 82, w: 204, h: 84 },
    T1: { x: 20, y: 556, w: 204, h: 84 },
    T3: { x: 20, y: 1052, w: 204, h: 84 },
    A1: { x: 264, y: 82, w: 204, h: 68 },
    A2: { x: 264, y: 164, w: 204, h: 68 },
    A3: { x: 512, y: 82, w: 204, h: 68 },
    A4: { x: 512, y: 164, w: 204, h: 68 },
    A5: { x: 760, y: 82, w: 204, h: 68 },
    A6: { x: 760, y: 164, w: 204, h: 68 },
    A7: { x: 512, y: 246, w: 204, h: 68 },
    A9: { x: 1008, y: 246, w: 204, h: 68 },
    B6a: { x: 264, y: 358, w: 204, h: 68 },
    B6b: { x: 512, y: 358, w: 204, h: 68 },
    B6c: { x: 760, y: 358, w: 204, h: 68 },
    "B7.1": { x: 1008, y: 358, w: 204, h: 68 },
    "B7.2": { x: 1008, y: 444, w: 204, h: 68 },
    B8: { x: 760, y: 444, w: 204, h: 68 },
    B1: { x: 264, y: 556, w: 204, h: 68 },
    B2: { x: 512, y: 556, w: 204, h: 68 },
    B3: { x: 760, y: 556, w: 204, h: 68 },
    B4: { x: 512, y: 638, w: 204, h: 68 },
    B5: { x: 760, y: 638, w: 204, h: 68 },
    C1: { x: 264, y: 750, w: 204, h: 68 },
    C2: { x: 512, y: 750, w: 204, h: 68 },
    C3: { x: 512, y: 832, w: 204, h: 68 },
    C4: { x: 264, y: 832, w: 204, h: 68 },
    D1: { x: 760, y: 944, w: 204, h: 68 },
    D2: { x: 1008, y: 944, w: 204, h: 68 },
    A8: { x: 760, y: 1060, w: 204, h: 68 }
  };

  const LANES = [
    { y: 50, h: 274, label: "PREFILL · Branch A · Prefill & UX" },
    { y: 324, h: 198, label: "PREFILL · Branch B · Upgrade Chain (B6a–B6c, B7.1–B7.2)" },
    { y: 522, h: 194, label: "DECODE · Branch B · GPU Core & Launch" },
    { y: 716, h: 194, label: "DECODE · Branch C · CPU MoE & Cache" },
    { y: 910, h: 110, label: "DECODE · Branch D · Quantization & Endgame" },
    { y: 1020, h: 124, label: "KV CACHE · Long Context (T3 baseline)" }
  ];

  const TIERS = [
    { x: 122, label: "01 // BASELINES" },
    { x: 366, label: "02 // TIER 1 · QUICK WINS" },
    { x: 614, label: "03 // TIER 2 · CORE UPGRADES" },
    { x: 862, label: "04 // TIER 3 · CAPSTONES" },
    { x: 1110, label: "05 // ENDGAME" }
  ];

  const LANE_X = 240;
  const LANE_W = 996;
  const SVG_BASE_W = 1320;
  const SVG_VB_W = 1260;
  const SVG_ASPECT = 1152 / 1260;
  let zoom = 1;
  let panX = 0;
  let panY = 0;

  const state = {
    engine: DEFAULT_ENGINE,
    completed: new Set((engineCfg(DEFAULT_ENGINE).baselineNodes || ROOT_IDS)),
    attempted: new Set(),
    selectedId: DEFAULT_SELECTED,
    hoveredId: null,
    mode: "coding",
    infoOpen: false
  };

  let notice = "";

  function esc(value) {
    return String(value).replace(/[&<>"']/g, (ch) => {
      switch (ch) {
        case "&": return "&amp;";
        case "<": return "&lt;";
        case ">": return "&gt;";
        case '"': return "&quot;";
        case "'": return "&#39;";
        default: return ch;
      }
    });
  }

  function sameSet(a, b) {
    if (a.size !== b.size) return false;
    for (const value of a) if (!b.has(value)) return false;
    return true;
  }

  function signed(value, digits) {
    const n = Number(value);
    const places = digits == null ? 1 : digits;
    const text = n.toFixed(places);
    return n >= 0 ? "+" + text : text;
  }

  function prefillFor(taken) {
    const e = engineCfg(state.engine);
    const a2 = taken.has("A2");
    const baseMs = Number.isFinite(e.prefillBaseMs)
      ? e.prefillBaseMs
      : (state.engine === "q4e" ? 27.66 : 78.37);
    let ms = baseMs;
    for (const id of taken) {
      const node = byId[id];
      if (!node || node.kind === "trap" || node.inProgress || !nodeVisible(node)) continue;
      ms += Number(node.prefillDeltaMs) || 0;
    }
    ms = Math.max(2, ms);
    const tpsValue = 1000 / ms;
    const ttftValue = 2.048 * ms;
    const warmS = Number.isFinite(e.warmTtftS) ? e.warmTtftS : (state.engine === "q4e" ? 2.44 : 0.133);
    const warm = warmS.toFixed(warmS < 1 ? 3 : 2) + " s";
    let foot;
    if (state.engine === "q4e") {
      const hasB6ab = taken.has("B6a") && taken.has("B6b");
      if (taken.has("A9")) foot = "A9 projection · ~143 t/s @2K · ~122 t/s @16K";
      else if (taken.has("B8")) foot = "B8 projection · ~4.55–4.70 ms/tok · ~200–220 t/s cool";
      else if (taken.has("B7.2")) foot = "measured 82e49ea · 2K 131.9 / 8K 134.7 / 16K 93.5 t/s";
      else if (taken.has("B6c")) foot = "B6c projection · ~5.9 ms/tok remaining target";
      else if (taken.has("A7") && hasB6ab && taken.has("B7.1")) foot = "measured A7+B7.1+B6a · 2K 42.9 t/s (B6b 16K attn)";
      else if (a2) foot = "cache hit " + warm + " · per-node estimate @2K";
      else foot = "per-node estimate @2K; 13.82 s cold @512";
    } else {
      foot = a2 ? "cache hit " + warm + " · per-node estimate @2K" : "per-node estimate @2K; 41.77 s cold @512";
    }
    return {
      tps: tpsValue >= 100 ? "~" + Math.round(tpsValue) : tpsValue.toFixed(1),
      tpsValue,
      msValue: ms,
      ttft: "~" + Math.round(ttftValue) + " s",
      ttftValue,
      cached: a2,
      warm,
      foot
    };
  }

  function computePathFor(taken) {
    const e = engineCfg(state.engine);
    let ms = e.modelBaseMs;
    let days = 0;
    let vram = 0;
    let rss = 0;
    let ppl = 0;

    for (const id of taken) {
      const node = byId[id];
      if (!node || node.kind === "trap" || node.inProgress || !nodeVisible(node)) continue;
      ms += node.decodeDelta;
      days += node.effort;
      vram += node.vramMiB;
      rss += node.rssGiB;
      ppl += node.pplDelta;
    }

    return {
      ms,
      tps: 1000 / ms,
      speedup: (1000 / ms) / e.measured.decodeTps,
      days,
      vram: e.measured.vramMiB + vram,
      rss: e.measured.rssAnonGb + rss,
      ppl: e.measured.ppl + ppl,
      prefill: prefillFor(taken)
    };
  }

  function computePath() {
    return computePathFor(state.completed);
  }

  function baselineTaken() {
    const taken = new Set(engineCfg(state.engine).baselineNodes || ROOT_IDS);
    for (const id of ROOT_IDS) taken.add(id);
    return taken;
  }

  function hudSnapshot(calc) {
    return {
      decode: calc.tps,
      prefill: calc.prefill.tpsValue,
      memory: calc.vram / 1024 + calc.rss,
      vram: calc.vram,
      rss: calc.rss,
      ppl: calc.ppl,
      effort: calc.days
    };
  }

  function isBaselineNode(id) {
    return baselineTaken().has(id);
  }

  function pathExtras() {
    const baseline = baselineTaken();
    return Array.from(state.completed).filter((id) => {
      const node = byId[id];
      return Boolean(
        node && !baseline.has(id) && node.kind !== "root" && node.kind !== "trap" &&
        !node.inProgress && nodeVisible(node)
      );
    });
  }

  function isExtraNode(id) {
    const node = byId[id];
    return Boolean(
      node && state.completed.has(id) && !baselineTaken().has(id) &&
      node.kind !== "root" && node.kind !== "trap" && !node.inProgress && nodeVisible(node)
    );
  }

  function isProjectedExtraNode(id) {
    return isExtraNode(id) && !isResearchedNode(byId[id]);
  }

  function blockersFor(id) {
    return data.nodes
      .filter((node) => state.completed.has(node.id) && node.excludes && node.excludes.includes(id))
      .map((node) => node.id);
  }

  function getNodeState(id) {
    const node = byId[id];
    if (!node || !nodeVisible(node)) return "locked";
    if (node.kind === "root") return "root";
    if (state.completed.has(id)) return "taken";
    if (node.kind === "trap") return "trap";
    if (blockersFor(id).length) return "excluded";
    if (node.inProgress) return "in-progress";
    return node.prereqs.every((p) => state.completed.has(p)) ? "available" : "locked";
  }

  function nodeDeltaText(node) {
    if (!node || node.kind === "root") return "";
    if (node.kind === "trap") return "not additive";
    const d = Number(node.decodeDelta) || 0;
    const p = Number(node.prefillDeltaMs) || 0;
    const parts = [];
    if (d) parts.push("ΔD " + (d > 0 ? "+" : "") + d.toFixed(1) + " ms");
    if (p) parts.push("ΔP " + (p > 0 ? "+" : "") + p.toFixed(1) + " ms/tok");
    if (parts.length) return parts.join(" · ");
    if (node.id === "A2") return "cache hit only";
    if (node.id === "A8") return "no Δ @2K · long ctx";
    if (node.id === "B6b") return "2K neutral · 16K attn";
    if (node.id === "A5") return "withdrawn (6a NO-GO)";
    if (/neutral/i.test(node.rating || "")) return "neutral";
    return "no speed Δ";
  }

  function badgeFor(node, st) {
    if (node.kind === "root") return "UNLOCKED";
    if (st === "taken") return "TAKEN";
    if (st === "trap") return state.attempted.has(node.id) ? "PROBED" : "DEAD END";
    if (st === "excluded") return "CONFLICT";
    if (st === "in-progress") return "IN PROGRESS";
    if (st === "locked") return "LOCKED";
    if (node.kind === "fork") return "FORK";
    if (node.kind === "endgame") return "ENDGAME";
    return "READY";
  }

  function upstream(id, acc) {
    const seen = acc || new Set();
    const node = byId[id];
    if (!node) return seen;
    for (const p of node.prereqs) {
      if (!seen.has(p)) {
        seen.add(p);
        upstream(p, seen);
      }
    }
    return seen;
  }

  function downstream(id, acc) {
    const seen = acc || new Set();
    for (const node of data.nodes) {
      if (node.prereqs.includes(id) && !seen.has(node.id)) {
        seen.add(node.id);
        downstream(node.id, seen);
      }
    }
    return seen;
  }

  function pruneInvalid() {
    let changed = true;
    while (changed) {
      changed = false;
      for (const id of Array.from(state.completed)) {
        if (ROOT_IDS.includes(id)) continue;
        const node = byId[id];
        if (!node || !node.prereqs.every((p) => state.completed.has(p))) {
          state.completed.delete(id);
          changed = true;
        }
      }
    }
  }

  function activationChain(id) {
    const chain = [];
    const seen = new Set();
    const visit = (nid) => {
      if (seen.has(nid)) return null;
      seen.add(nid);
      const node = byId[nid];
      if (!node) return "unknown node " + nid;
      if (!nodeVisible(node)) return nid + " is not available for " + engineCfg(state.engine).short;
      if (node.kind === "trap") return nid + " is a measured NO-GO";
      if (node.inProgress) return nid + " is still in progress";
      for (const prereq of node.prereqs) {
        const err = visit(prereq);
        if (err) return err;
      }
      chain.push(nid);
      return null;
    };
    const error = visit(id);
    return error ? { error } : { chain };
  }

  function sanitize() {
    for (const id of ROOT_IDS) state.completed.add(id);
    for (const id of baselineTaken()) state.completed.add(id);
    for (const id of Array.from(state.completed)) {
      const node = byId[id];
      if (!node || node.kind === "trap" || node.inProgress || !nodeVisible(node)) state.completed.delete(id);
    }
    if (state.completed.has("D1") && byId.D1.excludes) {
      for (const id of byId.D1.excludes) state.completed.delete(id);
    }
    pruneInvalid();
    for (const id of Array.from(state.attempted)) {
      const node = byId[id];
      if (!node || node.kind !== "trap" || !nodeVisible(node)) state.attempted.delete(id);
    }
  }

  function readHash() {
    const params = new URLSearchParams(location.hash.replace(/^#/, ""));
    const eng = params.get("eng");
    if (eng && ENGINES[eng]) state.engine = eng;
    const path = params.get("path");
    if (path != null) {
      state.completed = new Set(path.split(",").map((id) => id.trim()).filter(Boolean));
    } else {
      state.completed = new Set(engineCfg(state.engine).baselineNodes || ROOT_IDS);
    }
    const probes = params.get("probes");
    if (probes != null) {
      state.attempted = new Set(probes.split(",").map((id) => id.trim()).filter(Boolean));
    }
    const selected = params.get("sel");
    if (selected && byId[selected]) state.selectedId = selected;
    const mode = params.get("mode");
    if (mode === "coding" || mode === "prose") state.mode = mode;
  }

  function writeHash() {
    const ids = Array.from(state.completed).sort();
    const probes = Array.from(state.attempted).sort();
    let hash = "#eng=" + encodeURIComponent(state.engine) + "&path=" + ids.map(encodeURIComponent).join(",");
    if (probes.length) hash += "&probes=" + probes.map(encodeURIComponent).join(",");
    if (state.selectedId !== DEFAULT_SELECTED) hash += "&sel=" + encodeURIComponent(state.selectedId);
    if (state.mode !== "coding") hash += "&mode=" + encodeURIComponent(state.mode);
    try {
      history.replaceState(null, "", hash);
    } catch (_) {
      /* file:// or locked-down context: the hash is only a convenience. */
    }
  }

  function edgePath(fromId, toId) {
    const f = LAYOUT[fromId];
    const t = LAYOUT[toId];
    if (!f || !t) return "";
    const fx = f.x + f.w;
    const fy = f.y + f.h / 2;
    const tx = t.x;
    const ty = t.y + t.h / 2;

    if (fromId === "T1" || fromId === "T2" || fromId === "T3") {
      // Root baselines feed the graph through a bus between their column and the lanes.
      const rail = 232;
      const rowY = t.y - 8;
      const cx = t.x + t.w / 2;
      return `M ${fx} ${fy} L ${rail} ${fy} L ${rail} ${rowY} L ${cx} ${rowY} L ${cx} ${t.y - 6}`;
    }

    if (toId === "A9") {
      if (Math.abs((f.x + f.w / 2) - (t.x + t.w / 2)) < 2 && t.y < f.y) {
        const cx = f.x + f.w / 2;
        return `M ${cx} ${f.y} L ${cx} ${t.y + t.h + 6}`;
      }
      if (Math.abs(fy - ty) < 2) {
        const rowY = t.y - 8;
        const cxF = f.x + f.w / 2;
        const cxT = t.x + t.w / 2;
        return `M ${cxF} ${f.y} L ${cxF} ${rowY} L ${cxT} ${rowY} L ${cxT} ${t.y - 6}`;
      }
      const rail = t.x - 18;
      const sx = f.x < rail ? f.x + f.w : f.x;
      return `M ${sx} ${fy} L ${rail} ${fy} L ${rail} ${ty} L ${t.x - 6} ${ty}`;
    }

    if (Math.abs((f.x + f.w / 2) - (t.x + t.w / 2)) < 2) {
      const cx = f.x + f.w / 2;
      if (t.y < f.y) {
        const rail = f.x - 18;
        return `M ${f.x} ${fy} L ${rail} ${fy} L ${rail} ${ty} L ${t.x - 6} ${ty}`;
      }
      return `M ${cx} ${f.y + f.h + 2} L ${cx} ${t.y - 6}`;
    }

    if (Math.abs(fy - ty) < 2) {
      if (tx < fx) {
        return `M ${f.x - 6} ${fy} L ${t.x + t.w + 6} ${ty}`;
      }
      return `M ${fx + 6} ${fy} L ${tx - 6} ${ty}`;
    }

    if (fromId === "B1" && toId === "D2") {
      const gutter = 738;
      const doglegY = f.y + 66;
      return `M ${fx} ${fy} L ${fx + 6} ${fy} L ${fx + 6} ${doglegY} L ${gutter} ${doglegY} L ${gutter} ${ty} L ${tx - 6} ${ty}`;
    }

    const gaps = [490, 738, 986];
    const between = gaps.filter((g) => (tx > fx ? g > fx + 6 && g < tx - 6 : g < fx + 6 && g > tx - 6));
    const gutter = between.length ? (tx > fx ? between[between.length - 1] : between[0]) : (fx + tx) / 2;
    return `M ${fx + 6} ${fy} L ${gutter} ${fy} L ${gutter} ${ty} L ${tx - 6} ${ty}`;
  }

  function conflictPairs() {
    const seen = new Set();
    const pairs = [];
    for (const node of data.nodes) {
      if (!nodeVisible(node)) continue;
      for (const excluded of node.excludes || []) {
        const other = byId[excluded];
        if (!other || !nodeVisible(other)) continue;
        const key = [node.id, excluded].sort().join("|");
        if (!seen.has(key)) {
          seen.add(key);
          pairs.push([node.id, excluded]);
        }
      }
    }
    return pairs;
  }

  function conflictPath(aId, bId) {
    let lower = LAYOUT[aId];
    let upper = LAYOUT[bId];
    if (!lower || !upper) return "";
    if (lower.y < upper.y) {
      const swap = lower;
      lower = upper;
      upper = swap;
    }
    const startX = lower.x + lower.w;
    const startY = lower.y + lower.h / 2;
    const upperY = upper.y + upper.h / 2;
    const sameCol = Math.abs(lower.x - upper.x) < 2;
    const gutter = sameCol
      ? lower.x + lower.w + 22
      : (upper.x > lower.x ? upper.x - 22 : upper.x + upper.w + 22);
    if (gutter >= startX) {
      return `M ${startX} ${startY} L ${gutter} ${startY} L ${gutter} ${upperY} L ${upper.x + upper.w + 6} ${upperY}`;
    }
    const endX = gutter > upper.x + upper.w / 2 ? upper.x + upper.w + 6 : upper.x - 6;
    return `M ${lower.x} ${startY} L ${gutter} ${startY} L ${gutter} ${upperY} L ${endX} ${upperY}`;
  }

  const ICONS = {
    T1: "M6 5h12v14H6z M10 9l5 3-5 3z",
    T2: "M5 7h14M5 12h14M5 17h9",
    T3: "M5 7h14v10H5z M8 10h8M8 14h5 M8 5h8",
    A: "M5 7h14v10H5z M8 10h8M8 14h5",
    B: "M8 8h8v8H8z M5 10h3M5 14h3M16 10h3M16 14h3M10 5v3M14 5v3M10 16v3M14 16v3",
    "B7.1": "M5 5h6v6H5z M13 5h6v6h-6z M5 13h6v6H5z M13 13h6v6h-6z",
    "B7.2": "M5 5h14v14H5z M5 10h14M5 14h14M10 5v14M15 5v14",
    B8: "M5 6h14v5H5z M5 13h14v5H5z M8 8h8M8 15h8",
    C: "M12 5a7 7 0 1 0 0 14a7 7 0 0 0 0-14z M12 8v4l3 2",
    D: "M5 17l4-5 4 3 6-8 M16 7h3v3",
    trap: "M7 7l10 10 M17 7L7 17"
  };

  function chamferPoints(x, y, w, h, cut) {
    const c = Math.min(cut, w / 3, h / 3);
    return [
      [x + c, y], [x + w - c, y],
      [x + w, y + c], [x + w, y + h - c],
      [x + w - c, y + h], [x + c, y + h],
      [x, y + h - c], [x, y + c]
    ].map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ");
  }

  function iconFor(node) {
    if (node.kind === "trap") return ICONS.trap;
    if (ICONS[node.id]) return ICONS[node.id];
    return ICONS[node.branch] || ICONS.A;
  }

  function nodeStatus(node, st, probed) {
    if (node.kind === "root") {
      if (node.id === "T1") return "VERIFIED CORE";
      if (node.id === "T3") return "KV BASELINE";
      return "ACTIVE BASELINE";
    }
    if (node.kind === "trap") return probed ? "PROBED // DEAD END" : "NO-GO // LOCKED";
    if (/^In progress/i.test(node.rating)) return "IN PROGRESS";
    if (isExtraNode(node.id)) return isResearchedNode(node) ? "RESEARCHED · PATH" : "PROJECTED PATH";
    if (isPartialLandedNode(node)) return "PARTIALLY RESEARCHED";
    if (isBaselineNode(node.id) && st === "taken") return "CURRENT BASELINE";
    if (st === "taken" || isResearchedNode(node)) return "RESEARCHED";
    if (node.kind === "endgame") return st === "taken" ? "ENDGAME" : "ENDGAME LOCK";
    if (st === "excluded") return "CONFLICT // LOCKED";
    if (st === "locked") return "LOCKED";
    return "AVAILABLE";
  }

  function nodeGlyph(node, st, probed) {
    if (node.kind === "root") return "◎";
    if (node.kind === "trap") return probed ? "✕" : "✕";
    if (/^In progress/i.test(node.rating)) return "◷";
    if (isExtraNode(node.id)) return isResearchedNode(node) ? "✓" : "+";
    if (isPartialLandedNode(node)) return "◐";
    if (st === "taken" || isResearchedNode(node)) return "✓";
    if (node.kind === "endgame" && st !== "taken") return "▣";
    if (st === "excluded") return "✕";
    if (st === "locked") return "▣";
    return "○";
  }

  function initSVG() {
    const lanes = $("#svgLanes");
    const headers = $("#svgHeaders");
    const tiers = $("#svgTiers");
    const edges = $("#svgEdges");
    const nodes = $("#svgNodes");
    if (!lanes || !tiers || !edges || !nodes) return;

    lanes.innerHTML = LANES.map((lane) => {
      const prefill = lane.label.startsWith("PREFILL");
      return (
        `<polygon class="lane" points="${chamferPoints(LANE_X, lane.y, LANE_W, lane.h, 14)}"></polygon>` +
        `<rect class="lane-accent${prefill ? " is-prefill" : ""}" x="${LANE_X + 5}" y="${lane.y + 12}" width="2.5" height="${Math.max(8, lane.h - 24)}"></rect>`
      );
    }).join("");
    if (headers) {
      headers.innerHTML = LANES.map((lane) => {
        const w = Math.max(150, lane.label.length * 5.1 + 24);
        return (
          `<polygon class="lane-head" points="${chamferPoints(LANE_X + 12, lane.y + 6, w, 20, 4)}"></polygon>` +
          `<text class="lane-label" x="${LANE_X + 24}" y="${lane.y + 19.5}">${esc(lane.label)}</text>`
        );
      }).join("");
    }

    tiers.innerHTML = TIERS.map((tier) =>
      `<line class="tier-rail" x1="${tier.x}" y1="46" x2="${tier.x}" y2="1136"></line>` +
      `<g class="tier-pill">` +
      `<polygon points="${chamferPoints(tier.x - 90, 14, 180, 22, 5)}"></polygon>` +
      `<text x="${tier.x}" y="29" text-anchor="middle">${esc(tier.label)}</text>` +
      `</g>`
    ).join("");

    const edgeMarkup = [];
    for (const node of visibleNodes()) {
      for (const prereq of node.prereqs) {
        if (!byId[prereq] || !nodeVisible(byId[prereq])) continue;
        const d = edgePath(prereq, node.id);
        if (!d) continue;
        edgeMarkup.push(
          `<path class="edge-prereq" data-from="${esc(prereq)}" data-to="${esc(node.id)}" d="${d}" marker-end="url(#caretIdle)"></path>`
        );
      }
    }
    for (const [a, b] of conflictPairs()) {
      const d = conflictPath(a, b);
      if (!d) continue;
      edgeMarkup.push(
        `<path class="edge-conflict" data-a="${esc(a)}" data-b="${esc(b)}" d="${d}"></path>`
      );
    }
    edges.innerHTML = edgeMarkup.join("");

    nodes.innerHTML = visibleNodes().map((node) => {
      const l = LAYOUT[node.id];
      if (!l) return "";
      const root = node.kind === "root";
      const title = root ? node.name : (node.short && node.short[0]) || node.name;
      const subtitle = root
        ? (node.id === "T1" ? "Verified Core" : node.id === "T3" ? "KV Reference" : "Active Reference")
        : (node.short && node.short[1]) || "";
      const ic = root
        ? { x: 12, y: 22, s: 30 }
        : { x: 10, y: 18, s: 26 };
      const tx = root ? 50 : 44;
      const titleY = root ? 41 : 32;
      const subY = root ? 55 : 44;
      const meterY = root ? 66 : 53;
      const statusY = root ? 75 : 60;
      const iconScale = (ic.s - 8) / 24;
      const pips = Array.from({ length: 4 }, (_, i) =>
        `<rect class="meter-seg" x="${10 + i * 7}" y="${meterY}" width="5" height="4" rx="0.5"></rect>`
      ).join("");
      const hdrY = root ? 20 : 15;
      const botY = root ? 80 : 63;
      const ticks = root || node.kind === "endgame" || node.id === "A9" || node.id === "D2"
        ? `<path class="node-ticks" d="M-4 ${hdrY} V-4 H14 M${l.w - 14} -4 H${l.w + 4} V${hdrY}"></path>`
        : "";
      return (
        `<g class="tech-node${node.kind === "endgame" ? " is-endgame" : ""}${/^In progress/i.test(node.rating) ? " is-wip" : ""}${isPartialLandedNode(node) ? " is-landed is-partial" : isResearchedNode(node) ? " is-landed" : ""}" data-id="${esc(node.id)}" transform="translate(${l.x},${l.y})" tabindex="-1" role="button" aria-label="${esc(node.id + ": " + node.name)}">` +
        `<polygon class="node-box" points="${chamferPoints(0, 0, l.w, l.h, 9)}"></polygon>` +
        `<path class="node-divider" d="M8 ${hdrY} H${l.w - 8} M8 ${botY} H${l.w - 8}"></path>` +
        ticks +
        `<text class="node-id" x="10" y="13">${esc(node.id)}</text>` +
        `<text class="node-state-glyph" x="28" y="13"></text>` +
        `<text class="node-rating" x="${l.w - 10}" y="13" text-anchor="end">${esc(node.rating)}</text>` +
        `<polygon class="node-icon-box" points="${chamferPoints(ic.x, ic.y, ic.s, ic.s, 4)}"></polygon>` +
        `<g class="node-icon-glyph" transform="translate(${ic.x + 4},${ic.y + 4}) scale(${iconScale})">` +
        `<path d="${iconFor(node)}"></path>` +
        `</g>` +
        `<text class="node-title" x="${tx}" y="${titleY}">${esc(title)}</text>` +
        `<text class="node-subtitle" x="${tx}" y="${subY}">${esc(subtitle)}</text>` +
        `<text class="node-delta" x="${tx}" y="${statusY}" text-anchor="start">${esc(nodeDeltaText(node))}</text>` +
        `<text class="node-status" x="${l.w - 10}" y="${statusY}" text-anchor="end"></text>` +
        `<g class="node-meter">${pips}</g>` +
        `</g>`
      );
    }).join("");

    const visible = visibleNodes();
    nodes.querySelectorAll(".tech-node").forEach((group) => {
      const id = group.getAttribute("data-id");
      group.addEventListener("click", (event) => {
        state.infoOpen = true;
        if (event.shiftKey) {
          state.selectedId = id;
          toggleUnlock(id);
          return;
        }
        handleNodeClick(id);
      });
      group.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          state.infoOpen = true;
          if (event.shiftKey) {
            state.selectedId = id;
            toggleUnlock(id);
          } else {
            state.selectedId = id;
            render();
          }
          return;
        }
        const dirs = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
        const dir = dirs[event.key];
        if (dir) {
          event.preventDefault();
          const cur = LAYOUT[id];
          const cands = visible.filter((n) => n.id !== id && LAYOUT[n.id]).map((n) => {
            const l = LAYOUT[n.id];
            const dx = (l.x + l.w / 2) - (cur.x + cur.w / 2);
            const dy = (l.y + l.h / 2) - (cur.y + cur.h / 2);
            const score = dir[0] ? (dx * dir[0] > 12 && Math.abs(dy) < 150 ? Math.abs(dx) + Math.abs(dy) * 2 : 1e9)
              : (dy * dir[1] > 12 && Math.abs(dx) < 260 ? Math.abs(dy) + Math.abs(dx) * 2 : 1e9);
            return { id: n.id, score };
          }).filter((c) => c.score < 1e8).sort((a, b) => a.score - b.score);
          if (cands.length) {
            state.selectedId = cands[0].id;
            render();
            const next = document.querySelector(`.tech-node[data-id="${cands[0].id}"]`);
            if (next) next.focus();
          }
          return;
        }
      });
      group.addEventListener("mouseenter", () => {
        state.hoveredId = id;
        updateGraph();
      });
      group.addEventListener("mouseleave", () => {
        state.hoveredId = null;
        updateGraph();
      });
      group.addEventListener("focus", () => {
        state.hoveredId = id;
        updateGraph();
      });
      group.addEventListener("blur", () => {
        state.hoveredId = null;
        updateGraph();
      });
    });
  }

  function updateGraph() {
    const hovered = state.hoveredId;
    const up = hovered ? upstream(hovered) : null;
    const down = hovered ? downstream(hovered) : null;

    document.querySelectorAll(".tech-node").forEach((group) => {
      const id = group.getAttribute("data-id");
      const node = byId[id];
      if (!node) return;
      const st = getNodeState(id);
      const classes = ["tech-node", "state-" + st];
      if (node.kind === "trap") classes.push("is-trap");
      if (node.kind === "endgame") classes.push("is-endgame");
      if (/^In progress/i.test(node.rating)) classes.push("is-wip");
      if (isProjectedExtraNode(id)) classes.push("is-path-extra");
      else if (isBaselineNode(id)) classes.push("is-baseline-node");
      if (isPartialLandedNode(node)) classes.push("is-landed", "is-partial");
      else if (isResearchedNode(node)) classes.push("is-landed");
      if (state.attempted.has(id)) classes.push("is-probed");
      if (state.selectedId === id) classes.push("is-selected");
      if (hovered && id !== hovered && !up.has(id) && !down.has(id)) classes.push("is-dimmed");
      group.setAttribute("class", classes.join(" "));
      group.setAttribute("aria-pressed", (st === "taken" || st === "root") ? "true" : "false");
      group.setAttribute("tabindex", state.selectedId === id ? "0" : "-1");
      const statusText = nodeStatus(node, st, state.attempted.has(id));
      const status = group.querySelector(".node-status");
      if (status) status.textContent = statusText;
      const glyph = group.querySelector(".node-state-glyph");
      if (glyph) {
        glyph.textContent = nodeGlyph(node, st, state.attempted.has(id));
      }
      const prereqText = node.prereqs.length ? node.prereqs.join(", ") : "none";
      const deltaText = nodeDeltaText(node);
      group.setAttribute("aria-label", `${node.id} ${node.name}, ${statusText}. Prerequisites: ${prereqText}.` +
        (deltaText ? ` Estimate: ${deltaText}.` : ""));
    });

    document.querySelectorAll(".edge-prereq").forEach((path) => {
      const from = path.getAttribute("data-from");
      const to = path.getAttribute("data-to");
      const active = state.completed.has(from) && state.completed.has(to);
      const trap = byId[to] && byId[to].kind === "trap";
      let highlight = false;
      let dimmed = false;
      if (hovered) {
        const inUp = (to === hovered || up.has(to)) && (from === hovered || up.has(from));
        const inDown = (from === hovered || down.has(from)) && (to === hovered || down.has(to));
        highlight = inUp || inDown;
        dimmed = !highlight;
      }
      const classes = ["edge-prereq"];
      if (active) classes.push("is-active");
      if (highlight) classes.push("is-highlight");
      if (dimmed) classes.push("is-dimmed");
      path.setAttribute("class", classes.join(" "));
      path.setAttribute("marker-end", "url(#" +
        (highlight ? "caretHi" : active ? "caretTaken" : trap ? "caretTrap" : "caretIdle") + ")");
    });

    document.querySelectorAll(".edge-conflict").forEach((path) => {
      const a = path.getAttribute("data-a");
      const b = path.getAttribute("data-b");
      const highlight = hovered === a || hovered === b ||
        state.selectedId === a || state.selectedId === b;
      path.classList.toggle("is-highlight", highlight);
    });
  }

  const HUD_DELTA_DEFS = {
    decode: { key: "decode", digits: 1, unit: " tok/s", better: "higher" },
    prefill: { key: "prefill", digits: 1, unit: " tok/s", better: "higher" },
    memory: { key: "memory", digits: 1, unit: " GiB", better: "lower" },
    ppl: { key: "ppl", digits: 3, unit: "", better: "lower" },
    effort: { key: "effort", digits: 1, unit: " d", better: "neutral" }
  };

  function applyHudDeltas(snapshot, baseline) {
    const cards = document.querySelectorAll(".hud-grid .hud-metric");
    cards.forEach((card) => {
      const def = HUD_DELTA_DEFS[card.getAttribute("data-metric")];
      const delta = def ? snapshot[def.key] - baseline[def.key] : 0;
      const prevText = card.getAttribute("data-delta");
      card.classList.remove("is-changed", "is-improved", "is-worse", "is-neutral");
      if (!def || !Number.isFinite(delta) || Math.abs(delta) < 1e-9) {
        card.removeAttribute("data-delta");
        card.classList.remove("is-pulse");
        return;
      }
      const text = "Δ " + signed(delta, def.digits) + def.unit;
      card.setAttribute("data-delta", text);
      card.classList.add("is-changed");
      if (def.better === "neutral") card.classList.add("is-neutral");
      else card.classList.add((def.better === "higher" ? delta > 0 : delta < 0) ? "is-improved" : "is-worse");
      if (prevText !== text) {
        card.classList.remove("is-pulse");
        void card.offsetWidth;
        card.classList.add("is-pulse");
      }
    });
  }

  function renderHUD() {
    const calc = computePath();
    const e = engineCfg(state.engine);
    const extras = pathExtras();
    const projectedExtras = extras.filter((id) => !isResearchedNode(byId[id]));
    const isProjectedPreview = projectedExtras.length > 0;
    const isResearchedPath = extras.length > 0 && !isProjectedPreview;
    const hudSection = $(".hud");
    if (hudSection) {
      hudSection.classList.toggle("is-projected-preview", isProjectedPreview);
      hudSection.classList.toggle("is-researched-addition", isResearchedPath);
    }
    const modeBadge = $("#hudMode");
    if (modeBadge) {
      modeBadge.textContent = !extras.length
        ? "CURRENT BASELINE · MEASURED"
        : isProjectedPreview
          ? "PROJECTED PREVIEW · +" + extras.length + (extras.length === 1 ? " NODE" : " NODES")
          : "RESEARCHED PATH · +" + extras.length + (extras.length === 1 ? " NODE" : " NODES");
      modeBadge.classList.toggle("is-projected", isProjectedPreview);
      modeBadge.classList.toggle("is-researched-add", isResearchedPath);
    }
    $("#hudDecodeTps").textContent = calc.tps.toFixed(1) + " tok/s";
    $("#hudDecodeMs").textContent = calc.ms.toFixed(1) + " ms/tok";

    const measuredBadge = $("#hudMeasuredBadge");
    if (measuredBadge) {
      measuredBadge.hidden = false;
      measuredBadge.className = "hud-badge";
      measuredBadge.textContent = "measured " + e.measured.decodeTps.toFixed(2) + " tok/s · PPL " +
        e.measured.ppl.toFixed(3) + " · " + e.measured.rssGb.toFixed(2) + " GB";
    }

    const mtpBadge = $("#hudMtpBadge");
    if (state.attempted.has("A6")) {
      mtpBadge.hidden = false;
      mtpBadge.textContent = state.mode === "coding"
        ? "A6 probe: +8-15% code"
        : "A6 probe: -4% to +2% prose";
      mtpBadge.className = "hud-badge " + (state.mode === "prose" ? "is-warn" : "is-good");
    } else {
      mtpBadge.hidden = true;
    }

    $("#hudTtft").textContent = calc.prefill.ttft;
    $("#hudPrefillTps").textContent = calc.prefill.tps + " tok/s";
    const cacheBadge = $("#hudCacheBadge");
    cacheBadge.hidden = !calc.prefill.cached;
    cacheBadge.textContent = "Warm: " + calc.prefill.warm;

    const memTotal = calc.vram / 1024 + calc.rss;
    const vramRatio = calc.vram / 4096;
    const rssRatio = calc.rss / 30;
    const a8Taken = state.engine === "q4e" && state.completed.has("A8");
    const baseCtx = Number.isFinite(e.maxCtx) ? e.maxCtx : 32768;
    const ctxLabel = a8Taken ? (byId.A8.ctxUnlock || "64K–128K") : Math.round(baseCtx / 1024) + "K";
    const quantLabel = e.quantLabel || (state.engine === "q4e" ? "Q3_K" : "IQ3_XXS");
    $("#hudMemTotal").textContent = memTotal.toFixed(1) + " GiB";
    $("#hudMemSplit").textContent = (calc.vram / 1024).toFixed(1) + " + " + calc.rss.toFixed(1) + " GiB";
    $("#hudMemDetail").textContent = (vramRatio >= 0.85 ? "HIGH · " : "") +
      "VRAM " + (vramRatio * 100).toFixed(1) + "% · RAM " + (rssRatio * 100).toFixed(1) + "%";
    const ctxEl = $("#hudCtx");
    ctxEl.textContent = ctxLabel;
    ctxEl.classList.toggle("is-compact", ctxLabel.length > 5);
    $("#hudQuant").textContent = quantLabel;
    $("#hudCtxDetail").textContent = a8Taken
      ? "A8 ring · 64K–128K (proj.)"
      : baseCtx.toLocaleString("en-US") + " max · T3 baseline";

    $("#hudPpl").textContent = calc.ppl.toFixed(3);
    $("#hudPplDelta").textContent = signed(calc.ppl - e.measured.ppl, 3);

    $("#hudEffort").textContent = calc.days.toFixed(1) + " d";
    $("#hudUnlockedCount").textContent = state.completed.size + " / " + visibleNodes().length + " nodes";

    const meter = (id, ratio, tone) => {
      const el = $(id);
      if (!el) return;
      const n = Math.max(0, Math.min(14, Math.round(ratio * 14)));
      el.innerHTML = Array.from({ length: 14 }, (_, i) =>
        `<i class="hud-seg${i < n ? " is-on" : ""}${tone && i < n ? " " + tone : ""}"></i>`
      ).join("");
    };
    meter("#hudDecodeMeter", calc.tps / 20, "is-taken");
    meter("#hudPrefillMeter", calc.prefill.tpsValue / 143, "is-taken");
    meter("#hudMemMeter", Math.max(vramRatio, rssRatio), "is-taken");
    meter("#hudCtxMeter", a8Taken ? 0.75 : baseCtx / 131072, "is-taken");
    meter("#hudPplMeter", 1 - Math.abs(calc.ppl - e.measured.ppl) / 3, "is-taken");
    meter("#hudEffortMeter", calc.days / 25, "is-taken");
    const setDetail = (id, text) => { const el = $(id); if (el) el.textContent = text; };
    setDetail("#hudDecodeDetail", "meas " + e.measured.decodeTps.toFixed(2) + " · PPL " + e.measured.ppl.toFixed(3));
    setDetail("#hudPrefillDetail", calc.prefill.foot);
    setDetail("#hudPplDetail", "baseline quality anchor");
    setDetail("#hudEffortDetail", ((state.completed.size / Math.max(1, visibleNodes().length)) * 100).toFixed(1) + "% tree unlocked");
    const live = $("#liveStatus");
    if (live) {
      const modeText = !extras.length
        ? "Current baseline, measured. "
        : isProjectedPreview
          ? `Projected preview, +${extras.length} node${extras.length === 1 ? "" : "s"} vs baseline. `
          : `Researched path addition, +${extras.length} node${extras.length === 1 ? "" : "s"} vs baseline. `;
      live.textContent = (notice ? notice + " " : "") + modeText +
        `Decode ${calc.tps.toFixed(1)} tok/s, 2K Prefill ${calc.prefill.ttft} at ${calc.prefill.tps} tok/s` +
        (calc.prefill.cached ? ` (cache hit ${calc.prefill.warm})` : "") +
        `, Memory ${memTotal.toFixed(1)} GiB (${(calc.vram / 1024).toFixed(1)} VRAM + ${calc.rss.toFixed(1)} RAM), ${ctxLabel} context, ${quantLabel} quant, Total Effort ${calc.days.toFixed(1)} days.`;
    }
    applyHudDeltas(hudSnapshot(calc), hudSnapshot(computePathFor(baselineTaken())));
  }

  function renderEngine() {
    document.querySelectorAll("[data-engine]").forEach((button) => {
      const active = button.getAttribute("data-engine") === state.engine;
      button.classList.toggle("active", active);
      button.setAttribute("aria-selected", active ? "true" : "false");
    });
    const e = engineCfg(state.engine);
    const subtitle = $("#engineNote");
    if (subtitle) subtitle.textContent = e.note;
    const parts = data.meta.subtitle.split(" · ");
    $("#subtitle").textContent = (parts[0] || "") + " · " + e.name + " path";
    const rescue = $("#rescueLab");
    if (rescue) rescue.hidden = state.engine !== "gguf";
  }

  function renderPresets() {
    const presets = data.presets.filter((preset) => preset.engine === state.engine);
    $("#presets").innerHTML = presets.length ? presets.map((preset) => {
      const active = sameSet(new Set(preset.nodes), state.completed);
      return (
        `<button type="button" class="preset${active ? " active" : ""}" data-preset="${esc(preset.id)}" ` +
        `aria-pressed="${active ? "true" : "false"}" ` +
        `title="${preset.expected.ms.toFixed(1)} ms / ${preset.expected.tps.toFixed(1)} tok/s">` +
        `${esc(preset.name)}<span>${preset.expected.days.toFixed(1)}d</span></button>`
      );
    }).join("") : '<span class="muted">No presets for this engine.</span>';
  }

  function renderMode() {
    const hasA6 = state.attempted.has("A6");
    const row = $("#mtpModeRow");
    if (row) row.hidden = state.engine !== "gguf" || !hasA6;
    document.querySelectorAll("[data-mode]").forEach((button) => {
      const active = hasA6 && button.getAttribute("data-mode") === state.mode;
      button.disabled = !hasA6;
      button.classList.toggle("active", active);
      button.setAttribute("aria-selected", active ? "true" : "false");
    });
    const note = $("#modeNote");
    note.textContent = hasA6
      ? "A6 is probed; scenario only, path metrics unchanged."
      : "Log A6 as a probe to model this scenario.";
    note.className = "mode-note" + (hasA6 ? " is-on" : "");
  }

  function renderTreeList() {
    const el = $("#treeList");
    if (!el || el.hidden) return;
    const tierNames = ["Baselines", "Tier 1 · Quick Wins", "Tier 2 · Core Upgrades", "Tier 3 · Capstones", "Endgame"];
    const phaseOf = (n) => {
      const p = n.prereqs;
      const up = upstream(n.id);
      const hasT1 = p.includes("T1") || up.has("T1");
      const hasT2 = p.includes("T2") || up.has("T2");
      const hasT3 = p.includes("T3") || up.has("T3");
      if (n.kind === "root") return "Baselines";
      if (!hasT1 && !hasT2 && !hasT3) return "Baselines";
      if (hasT3 && !hasT1 && !hasT2) return "Long context";
      if (hasT1 && hasT2) return "Cross-cutting";
      return hasT1 ? "Decode" : "Prefill";
    };
    const order = { Baselines: 0, Prefill: 1, Decode: 2, "Long context": 3, "Cross-cutting": 4 };
    const nodes = visibleNodes().slice().sort((a, b) =>
      (order[phaseOf(a)] - order[phaseOf(b)]) || (a.tier - b.tier) || a.id.localeCompare(b.id)
    );
    let lastPhase = "";
    let lastTier = -1;
    const rows = [];
    for (const n of nodes) {
      const phase = phaseOf(n);
      if (phase !== lastPhase || n.tier !== lastTier) {
        rows.push(`<tr class="tl-group"><th colspan="6">${esc(phase)} · ${esc(tierNames[n.tier] || "Tier " + n.tier)}</th></tr>`);
        lastPhase = phase;
        lastTier = n.tier;
      }
      const st = getNodeState(n.id);
      const status = nodeStatus(n, st, state.attempted.has(n.id));
      const glyph = nodeGlyph(n, st, state.attempted.has(n.id));
      rows.push(
        `<tr>` +
        `<td><button type="button" class="tl-node" data-node="${esc(n.id)}">${esc(glyph)} ${esc(n.id)} · ${esc(n.name)}</button></td>` +
        `<td>${esc(status)}</td>` +
        `<td>${esc((n.engines || []).join(" / "))}</td>` +
        `<td>${esc(n.prereqs.join(", ") || "—")}</td>` +
        `<td>${esc(nodeDeltaText(n) || "baseline")} <span class="muted">(ΔD ${n.decodeDelta.toFixed(1)} ms · ΔP ${(Number(n.prefillDeltaMs) || 0).toFixed(1)} ms/tok)</span></td>` +
        `<td>${esc(n.rating)}</td>` +
        `</tr>`
      );
    }
    el.innerHTML =
      `<table class="tree-table" aria-label="Technology tree list">` +
      `<thead><tr><th>Node</th><th>State</th><th>Engine</th><th>Prerequisites</th><th>Delta</th><th>Rating</th></tr></thead>` +
      `<tbody>${rows.join("")}</tbody></table>`;
  }

  function renderPathBar() {
    const order = new Map(data.nodes.map((node, index) => [node.id, index]));
    const taken = pathExtras().sort((a, b) => (order.get(a) || 0) - (order.get(b) || 0));
    const probes = Array.from(state.attempted)
      .sort((a, b) => (order.get(a) || 0) - (order.get(b) || 0));

    const parts = ['<span class="path-label">PATH TAKEN</span>'];
    if (!taken.length) {
      parts.push('<span class="muted" style="font-size:10px">baseline only · no additions</span>');
    }
    for (const id of taken) {
      const node = byId[id];
      const delta = nodeDeltaText(node);
      const researched = isResearchedNode(node);
      parts.push(
        `<button type="button" class="${researched ? "path-chip extra-researched" : "path-chip extra"}" data-node="${esc(id)}" title="${esc(node.name + (delta ? " · " + delta : ""))}">${researched ? "✓" : "+"} ${esc(id)}</button>`
      );
    }
    if (probes.length) {
      parts.push('<span class="path-sep"></span>');
      parts.push('<span class="path-label">DEAD ENDS PROBED</span>');
      for (const id of probes) {
        parts.push(
          `<button type="button" class="path-chip probed" data-node="${esc(id)}" title="${esc(byId[id].name)}">${esc(id)}</button>`
        );
      }
    }
    const doctrineNodes = taken.slice(-2);
    const doctrine = doctrineNodes.length
      ? doctrineNodes.map((id) => {
          const node = byId[id];
          return ((node.short && node.short[0]) || node.name).toUpperCase();
        }).join(" · ")
      : "CURRENT BASELINE";
    parts.push(`<span class="path-doctrine">ACTIVE DOCTRINE: ${esc(doctrine)}</span>`);
    $("#pathBar").innerHTML = parts.join("");
  }

  function engineSummary() {
    const e = engineCfg(state.engine);
    return e.name + " baseline · measured " + e.measured.decodeMs.toFixed(1) + " ms / " +
      e.measured.decodeTps.toFixed(2) + " tok/s · PPL " + e.measured.ppl.toFixed(3) + " · " +
      e.measured.rssGb.toFixed(2) + " GB total RSS.";
  }

  function nodeCardData(node) {
    const st = getNodeState(node.id);
    const isTrap = node.kind === "trap";
    const blockers = blockersFor(node.id);
    const missing = node.prereqs.filter((id) => !state.completed.has(id));
    const children = data.nodes.filter((child) => nodeVisible(child) && child.prereqs.includes(node.id)).map((child) => child.id);
    const requiresText = node.prereqs.length ? "requires " + node.prereqs.join(", ") : "no prerequisites";
    const unlocksText = children.length ? "unlocks " + children.join(", ") : "unlocks nothing";

    const baselineNode = isBaselineNode(node.id);
    const extraNode = isExtraNode(node.id);
    const pathInfo = activationChain(node.id);
    let actionLabel = "TAKE NODE";
    let actionAct = "toggle";
    let actionDisabled = false;
    if (node.kind === "root") {
      actionLabel = "ROOT NODE";
      actionDisabled = true;
    } else if (isTrap) {
      actionLabel = state.attempted.has(node.id) ? "REMOVE PROBE" : "LOG AS ATTEMPTED";
      actionAct = "attempt";
    } else if (st === "taken") {
      if (baselineNode) {
        actionLabel = "CURRENT BASELINE";
        actionDisabled = true;
      } else {
        actionLabel = "REMOVE FROM PATH";
      }
    } else if (st === "in-progress") {
      actionLabel = "IN PROGRESS";
      actionDisabled = true;
    } else if (pathInfo.error) {
      actionLabel = "BLOCKED";
      actionDisabled = true;
    } else if (st === "available") {
      actionLabel = isResearchedNode(node) ? "ADD TO PATH" : "TAKE NODE";
    } else {
      actionLabel = "ACTIVATE PATH";
    }

    let status;
    if (node.kind === "root") {
      status = "Root node · always unlocked. " + unlocksText + ".";
    } else if (st === "taken") {
      status = baselineNode
        ? "Current baseline · measured default state. " + requiresText + ". " + unlocksText + "."
        : "Projected path addition vs baseline. " + requiresText + ". " + unlocksText + ". Remove to prune dependents.";
    } else if (extraNode) {
      status = "Projected path addition vs baseline. " + requiresText + ". " + unlocksText + ".";
    } else if (st === "available") {
      const landedNote = isPartialLandedNode(node)
        ? "Partially landed in code · not in current path. "
        : isResearchedNode(node)
          ? "Researched / landed in code · not in current path. "
          : "";
      status = landedNote + "Available · " + requiresText + ". " + unlocksText + ".";
    } else if (st === "locked") {
      status = pathInfo.error
        ? "Blocked · " + pathInfo.error + ". " + unlocksText + "."
        : "Locked · missing " + missing.join(", ") + ". Clicking activates the path to " + node.id + ". " + unlocksText + ".";
    } else if (st === "excluded") {
      status = "Conflict · mutually exclusive with " + blockers.join(", ") + ". Clicking activates this path and replaces the conflict. " + unlocksText + ".";
    } else if (st === "in-progress") {
      status = "In progress · work is underway; not yet shippable and not selectable as taken.";
    } else if (isTrap) {
      status = "Dead end · probe only; path metrics are unchanged. " + requiresText + ". " + unlocksText + ".";
    } else {
      status = "Select an action.";
    }
    if (notice) status = notice;

    const isError = st === "excluded" || Boolean(pathInfo.error) || (notice && /conflict|locked|cascade|blocked|cannot/i.test(notice));
    const ratingClass = /trap/i.test(node.rating) || node.rating.includes("D-Tier")
      ? " is-trap"
      : node.rating === "S-Tier" || node.rating === "S-Tier*" || node.rating === "Endgame"
        ? " is-stier"
        : "";

    const pfDelta = Number(node.prefillDeltaMs) || 0;
    let decodeText;
    if (isTrap) decodeText = "not additive";
    else if (node.decodeDelta === 0 && pfDelta !== 0) decodeText = "prefill only";
    else if (node.decodeDelta === 0 && node.id === "A2") decodeText = "cache only";
    else if (node.decodeDelta === 0) decodeText = "neutral (0.0 ms)";
    else decodeText = node.decodeDelta.toFixed(1) + " ms";
    const pfInfo = node.prefill && node.prefill !== "—" ? node.prefill : "";
    let prefillText;
    if (isTrap) prefillText = "not additive" + (pfInfo ? " · " + pfInfo : "");
    else if (pfDelta !== 0) prefillText = (pfInfo ? pfInfo + " · " : "") + "ΔP " + (pfDelta > 0 ? "+" : "") + pfDelta.toFixed(1) + " ms/tok";
    else if (node.id === "A2") prefillText = (pfInfo || "prefix cache") + " · cache hit only (steady-state ΔP 0.0)";
    else if (pfInfo) prefillText = pfInfo + " · ΔP 0.0 ms/tok @2K";
    else prefillText = "no prefill effect (ΔP 0.0 ms/tok)";

    return { st, isTrap, status, isError, ratingClass, actionLabel, actionAct, actionDisabled, decodeText, prefillText };
  }

  function nodeCardMarkup(node, card) {
    const delta = (key, value) =>
      `<div class="delta-item"><span class="delta-key">${esc(key)}</span><span class="delta-val">${esc(value)}</span></div>`;

    return (
      `<div class="inspector-top">` +
      `<div class="inspector-title-group">` +
      `<span class="inspector-id">${esc(node.id)}</span>` +
      `<h3 class="inspector-name">${esc(node.name)}</h3>` +
      `<span class="inspector-rating${card.ratingClass}">${esc(node.rating)}</span>` +
      `</div>` +
      `<button type="button" class="inspector-action" data-act="${card.actionAct}"${card.actionDisabled ? " disabled" : ""}>${card.actionLabel}</button>` +
      `</div>` +
      `<p class="inspector-summary">${esc(node.verdict || engineSummary())}</p>` +
      `<p class="inspector-status">${esc(node.mechanism || engineCfg(state.engine).note)}</p>` +
      `<p class="inspector-status${card.isError ? " is-error" : ""}">${esc(card.status)}</p>` +
      `<div class="inspector-deltas">` +
      delta("Decode Delta", card.decodeText) +
      delta("Prefill", card.prefillText) +
      delta("VRAM Delta", node.vramMiB ? "+" + node.vramMiB + " MiB" : "0 MiB") +
      delta("RSS Delta", node.rssGiB ? "+" + node.rssGiB.toFixed(1) + " GiB" : "0.0 GiB") +
      delta("PPL Delta", node.pplDelta ? "+" + node.pplDelta.toFixed(3) : "+0.000") +
      delta("Engine", nodeEngines(node).join(" + ")) +
      delta("Effort", node.effort.toFixed(1) + " d") +
      delta("Source", node.source) +
      `</div>`
    );
  }

  function renderInfoOverlay(node, card, html) {
    const overlay = $("#nodeInfoOverlay");
    if (!overlay) return;
    const vp = $("#diagramViewport");
    if (!state.infoOpen || !vp || vp.hidden) {
      overlay.hidden = true;
      return;
    }
    const classes = ["node-info-overlay"];
    if (card.isTrap) classes.push("is-trap");
    else if (isProjectedExtraNode(node.id)) classes.push("is-projected");
    overlay.className = classes.join(" ");
    overlay.setAttribute("aria-label", node.id + " " + node.name + " information");
    overlay.innerHTML =
      `<div class="node-info-head">` +
      `<span class="node-info-label">NODE INFO // ${esc(node.id)}</span>` +
      `<button type="button" class="node-info-close" data-close-info aria-label="Close node information">CLOSE ✕</button>` +
      `</div>` +
      html;
    overlay.hidden = false;
    positionInfoOverlay();
  }

  function positionInfoOverlay() {
    const overlay = $("#nodeInfoOverlay");
    if (!overlay || overlay.hidden) return;
    const cardEl = overlay.closest(".diagram-card");
    const vp = $("#diagramViewport");
    const nodeEl = document.querySelector(`.tech-node[data-id="${state.selectedId}"]`);
    if (!cardEl || !vp || !nodeEl) {
      overlay.hidden = true;
      return;
    }
    const cardRect = cardEl.getBoundingClientRect();
    const vpRect = vp.getBoundingClientRect();
    const nodeRect = nodeEl.getBoundingClientRect();
    const margin = 10;
    const ow = overlay.offsetWidth;
    const oh = overlay.offsetHeight;
    const topBound = Math.max(cardRect.top, vpRect.top);
    const bottomBound = Math.min(cardRect.bottom, vpRect.bottom);
    let left = nodeRect.right + margin;
    if (left + ow > cardRect.right - margin) left = nodeRect.left - ow - margin;
    left = Math.max(cardRect.left + margin, Math.min(left, cardRect.right - ow - margin));
    let top = nodeRect.top;
    top = Math.max(topBound + margin, Math.min(top, bottomBound - oh - margin));
    overlay.style.left = Math.round(left - cardRect.left) + "px";
    overlay.style.top = Math.round(top - cardRect.top) + "px";
  }

  function closeInfoOverlay() {
    if (!state.infoOpen) return;
    state.infoOpen = false;
    const overlay = $("#nodeInfoOverlay");
    if (overlay) overlay.hidden = true;
  }

  function journalIsOpen() {
    const page = $("#journalPage");
    return Boolean(page && page.classList.contains("is-open"));
  }

  function setJournal(open) {
    const page = $("#journalPage");
    if (!page) return;
    if (open) closeInfoOverlay();
    page.classList.toggle("is-open", open);
    page.setAttribute("aria-hidden", open ? "false" : "true");
    if (open) page.removeAttribute("inert");
    else page.setAttribute("inert", "");
    const pill = $("#journalOpen");
    if (pill) pill.setAttribute("aria-expanded", open ? "true" : "false");
    if (open) {
      const closeBtn = $("#journalClose");
      if (closeBtn) closeBtn.focus({ preventScroll: true });
    } else if (pill) {
      pill.focus({ preventScroll: true });
    }
  }

  function renderInspector() {
    const picked = byId[state.selectedId];
    const node = picked && nodeVisible(picked) ? picked : byId[PRIMARY_ROOT];
    if (state.selectedId !== node.id) state.selectedId = node.id;
    const card = nodeCardData(node);
    const html = nodeCardMarkup(node, card);
    renderInfoOverlay(node, card, html);
  }

  function scenarioText(id) {
    if (id !== "A6") return "";
    if (!state.attempted.has("A6")) {
      return "Probe A6 to unlock the workload scenario. The measured B=2..4 table below is always shown.";
    }
    if (state.mode === "coding") {
      return "Coding / JSON scenario: roughly +8-15% at ~80% acceptance. Still not a path metric.";
    }
    return "Prose / Analysis scenario: -4% to +2%; net slowdown at ~55% acceptance. Path metrics unchanged.";
  }

  function trapTable(rows) {
    return (
      `<div class="table-wrap"><table>` +
      `<thead><tr>` +
      `<th>verify</th><th>experts/layer</th><th>CPU ms</th><th>GPU ms</th>` +
      `<th>draft ms</th><th>step ms</th><th>tok/s @0.65</th><th>@0.75</th><th>@0.85</th>` +
      `</tr></thead><tbody>` +
      rows.map((row) =>
        `<tr>` +
        `<td>B=${row.b} / K=${row.k}</td>` +
        `<td>${row.eAct} <span class="muted">(${row.weightX.toFixed(2)}x)</span></td>` +
        `<td>${row.cpu.toFixed(1)}</td>` +
        `<td>${row.gpu.toFixed(1)}</td>` +
        `<td>${row.draft.toFixed(1)}</td>` +
        `<td>${row.step.toFixed(1)}</td>` +
        `<td>${row.tps65.toFixed(1)}</td>` +
        `<td>${row.tps75.toFixed(1)}</td>` +
        `<td>${row.tps85.toFixed(1)}</td>` +
        `</tr>`
      ).join("") +
      `</tbody></table></div>` +
      `<p class="table-note">B=1 reference in the same calibration: 79.5 ms. Dashboard baseline is 75.8 ms.</p>`
    );
  }

  function renderTraps() {
    const traps = visibleTraps();
    if (!traps.length) {
      $("#traps").innerHTML = '<p class="muted">No dead ends for this engine.</p>';
      return;
    }
    $("#traps").innerHTML = traps.map((trap) => {
      const node = byId[trap.id];
      const probed = state.attempted.has(trap.id);
      const body = trap.metrics
        ? trapTable(trap.metrics)
        : `<ul class="trap-list">${trap.bullets.map((bullet) => `<li>${esc(bullet)}</li>`).join("")}</ul>`;
      const scenario = scenarioText(trap.id);
      const scenarioClass = trap.id === "A6" && state.attempted.has("A6") && state.mode === "prose"
        ? "trap-scenario is-warn"
        : "trap-scenario";
      const rescueLink = trap.id === "A6"
        ? '<a class="rescue-link" href="#rescueLab">Open MTP rescue lab →</a>'
        : "";
      return (
        `<article class="trap-card${probed ? " probed" : ""}">` +
        `<div class="trap-head">` +
        `<div>` +
        `<div class="eyebrow">${esc(trap.id)} · ${esc(node.rating)}</div>` +
        `<h3>${esc(trap.title)}</h3>` +
        `<p>${esc(trap.subtitle)}</p>` +
        `</div>` +
        `<span class="hud-badge is-warn">DEAD END</span>` +
        `</div>` +
        body +
        (scenario ? `<p class="${scenarioClass}">${esc(scenario)}</p>` : "") +
        rescueLink +
        `<p class="trap-verdict">${esc(trap.verdict)}</p>` +
        `<p class="muted">${esc(trap.detail)}</p>` +
        `<p class="trap-rec"><strong>Recommendation:</strong> ${esc(trap.recommendation)}</p>` +
        `<div class="trap-foot">` +
        `<span>${esc(node.source)}</span>` +
        `<button type="button" data-trap="${esc(trap.id)}">${probed ? "REMOVE PROBE" : "LOG AS ATTEMPTED"}</button>` +
        `</div>` +
        `</article>`
      );
    }).join("");
  }

  function rescueRows() {
    const m = data.rescues.model;
    return m.budgets.map((budget) => [m.b2, m.b3].map((cfg) => {
      const eAct = Math.min(cfg.eAct, budget);
      const cpu = m.cpuBaseMs * (eAct / m.baselineEAct) + m.cpuMacMs * cfg.b;
      const gpu = m.gpuBaseMs + cfg.b * m.gpuPerTokenMs +
        (m.gpuHeadMs + (cfg.b - 1) * m.gpuHeadStepMs);
      const draft = (cfg.b - 1) * m.draftMs;
      const step = cpu + gpu + draft;
      const eTok75 = cfg.b === 2 ? 1.75 : 2.3125;
      const eTok85 = cfg.b === 2 ? 1.85 : 2.5725;
      const breakEvenTokens = step / m.baselineMs;
      const breakEvenAlpha = cfg.b === 2
        ? breakEvenTokens - 1
        : (-1 + Math.sqrt(1 + 4 * Math.max(0, breakEvenTokens - 1))) / 2;
      return {
        budget,
        b: cfg.b,
        eAct,
        weightX: eAct / m.baselineEAct,
        step,
        breakEvenAlpha: Math.max(0, Math.min(1, breakEvenAlpha)),
        tps75: (eTok75 / step) * 1000,
        tps85: (eTok85 / step) * 1000
      };
    }));
  }

  function alphaClass(alpha) {
    return alpha <= 0.75 ? "alpha-good" : alpha <= 0.85 ? "alpha-warn" : "alpha-bad";
  }

  function rescueTable(rows) {
    return (
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>budget</th><th>experts/layer</th><th>step ms</th>` +
      `<th>break-even α</th><th>tok/s @ .75</th><th>@ .85</th></tr></thead><tbody>` +
      rows.map((row) =>
        `<tr>` +
        `<td>${row.budget === 20 ? "20 / no cap" : row.budget}</td>` +
        `<td>${row.eAct.toFixed(1)} <span class="muted">(${row.weightX.toFixed(2)}x)</span></td>` +
        `<td>${row.step.toFixed(1)}</td>` +
        `<td class="${alphaClass(row.breakEvenAlpha)}">${(row.breakEvenAlpha * 100).toFixed(1)}%</td>` +
        `<td>${row.tps75.toFixed(1)}</td>` +
        `<td>${row.tps85.toFixed(1)}</td>` +
        `</tr>`
      ).join("") +
      `</tbody></table></div>`
    );
  }

  function ideaCards(ideas, labels) {
    return ideas.map((idea) =>
      `<article class="rescue-card status-${esc(idea.status)}">` +
      `<div class="rescue-head">` +
      `<div>` +
      `<div class="eyebrow">${esc(idea.id)} · ${esc(idea.source)}</div>` +
      `<h3>${esc(idea.name)}</h3>` +
      `</div>` +
      `<span class="rescue-status">${esc(labels[idea.status] || idea.status)}</span>` +
      `</div>` +
      `<p><strong>Mechanism.</strong> ${esc(idea.mechanism)}</p>` +
      `<p><strong>Target.</strong> ${esc(idea.targets)}</p>` +
      `<p><strong>Upside.</strong> ${esc(idea.upside)}</p>` +
      `<p><strong>Risk.</strong> ${esc(idea.risk)}</p>` +
      `<p><strong>Gate.</strong> ${esc(idea.gate)}</p>` +
      `<p class="rescue-verdict">${esc(idea.verdict)}</p>` +
      `</article>`
    ).join("");
  }

  function renderRescues() {
    const rescue = data.rescues;
    if (!rescue) return;
    $("#rescueIntro").textContent = rescue.intro;
    const statusLabel = {
      candidate: "CANDIDATE",
      lossy: "CANDIDATE · LOSSY",
      conditional: "CONDITIONAL",
      out: "OUT OF SCOPE"
    };
    $("#rescueIdeas").innerHTML = ideaCards(rescue.ideas, statusLabel);

    const rows = rescueRows();
    $("#rescueSensitivity").innerHTML =
      `<h3>Break-even envelope</h3>` +
      `<p class="rescue-note">The table asks: if capping still yields this acceptance, does the MTP step beat the 75.8 ms baseline? It is a calibration, not a prediction. Capping experts changes the target distribution, so PPL and acceptance must be measured; the +0.000 PPL claim no longer applies.</p>` +
      `<div class="rescue-tables">` +
      `<div><h4>B=2 / K=1</h4>${rescueTable(rows.map((pair) => pair[0]))}</div>` +
      `<div><h4>B=3 / K=2</h4>${rescueTable(rows.map((pair) => pair[1]))}</div>` +
      `</div>`;

    $("#rescuePlan").innerHTML =
      `<h3>Experiment plan</h3><ol>` +
      rescue.experimentPlan.map((step) => `<li>${esc(step)}</li>`).join("") +
      `</ol>`;
  }

  function renderSwap() {
    const swap = data.modelSwap;
    if (!swap) return;
    $("#swapIntro").textContent = swap.intro;

    const benchRows = swap.benchmarks.map((row) => {
      const delta = (row.delta >= 0 ? "+" : "") + row.delta.toFixed(1);
      return `<tr>` +
        `<td>${esc(row.name)}</td>` +
        `<td>${row.base.toFixed(2)}%</td>` +
        `<td>${row.swift.toFixed(2)}%</td>` +
        `<td class="${row.delta >= 0 ? "alpha-good" : "alpha-bad"}">${delta}pp</td>` +
        `<td>${row.meanTok.toFixed(1)}%</td>` +
        `<td>${row.medianTok.toFixed(1)}%</td>` +
        `</tr>`;
    }).join("");
    $("#swapBench").innerHTML =
      `<h3>Reported accuracy / token reduction</h3>` +
      `<p class="swap-headline">${esc(swap.license)} · ${esc(swap.headline)}</p>` +
      `<p class="swap-note">${esc(swap.benchmarkNote)}</p>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>benchmark</th><th>base</th><th>swift</th><th>Δ</th><th>mean tok ↓</th><th>median tok ↓</th></tr></thead>` +
      `<tbody>${benchRows}</tbody></table></div>` +
      `<p class="swap-note">${esc(swap.benchmarkFoot)}</p>`;

    const quantRows = swap.quants.map((row) =>
      `<tr>` +
      `<td>${esc(row.name)}</td>` +
      `<td>${esc(row.size)}</td>` +
      `<td>${row.gpqa.toFixed(2)}%</td>` +
      `<td>${row.meanTok.toLocaleString("en-US")}</td>` +
      `<td>${row.medianTok.toLocaleString("en-US")}</td>` +
      `</tr>`
    ).join("");
    $("#swapQuant").innerHTML =
      `<h3>Quantization check</h3>` +
      `<p class="swap-note">${esc(swap.quantNote)}</p>` +
      `<p class="swap-note">GPQA-Diamond, xhigh, 5 seeds.</p>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>quant</th><th>size</th><th>GPQA-D</th><th>mean tok</th><th>median tok</th></tr></thead>` +
      `<tbody>${quantRows}</tbody></table></div>`;

    const labels = {
      candidate: "CANDIDATE",
      conditional: "CONDITIONAL",
      trap: "TRAP",
      fork: "FORK"
    };
    $("#swapIdeas").innerHTML = ideaCards(swap.ideas, labels);
    $("#swapGates").innerHTML =
      `<h3>Adoption gates</h3><ol>` +
      swap.gates.map((gate) => `<li>${esc(gate)}</li>`).join("") +
      `</ol>`;
  }

  function renderProgress() {
    const progress = data.progress;
    if (!progress) return;
    $("#progressMeta").textContent =
      "updated " + progress.updated + " · main " + progress.head +
      (progress.gates ? " · " + progress.gates : "");
    $("#progressHeadline").textContent = progress.headline;
    $("#progressSummary").textContent = progress.summary;

    const labels = { done: "DONE", ready: "READY", "in-progress": "IN PROGRESS", candidate: "CANDIDATE", blocked: "BLOCKED" };
    $("#progressMilestones").innerHTML = progress.milestones.map((milestone) =>
      `<article class="rescue-card status-${esc(milestone.status)}">` +
      `<div class="rescue-head">` +
      `<div>` +
      `<div class="eyebrow">${esc(milestone.id)} · ${esc(milestone.evidence)}</div>` +
      `<h3>${esc(milestone.title)}</h3>` +
      `</div>` +
      `<span class="rescue-status">${esc(labels[milestone.status] || milestone.status)}</span>` +
      `</div>` +
      `<p>${esc(milestone.detail)}</p>` +
      `</article>`
    ).join("");

    const q4eRows = progress.measurements.q4e.map((row) =>
      `<tr>` +
      `<td>${esc(row.ctx)}</td>` +
      `<td>${row.prose.toFixed(1)}%</td>` +
      `<td>${row.code.toFixed(1)}%</td>` +
      `<td>${row.math.toFixed(1)}%</td>` +
      `<td>${row.trace.toFixed(1)}%</td>` +
      `</tr>`
    ).join("");
    const ggufRows = progress.measurements.gguf.map((row) =>
      `<tr>` +
      `<td>${esc(row.ctx)}</td>` +
      `<td class="${row.order === "balanced" ? "alpha-good" : ""}">${esc(row.order)}</td>` +
      `<td>${row.proseHit.toFixed(1)} / ${row.proseCov.toFixed(1)}%</td>` +
      `<td>${row.codeHit.toFixed(1)} / ${row.codeCov.toFixed(1)}%</td>` +
      `<td>${row.mathHit.toFixed(1)} / ${row.mathCov.toFixed(1)}%</td>` +
      `<td>${row.meanCov.toFixed(1)}%</td>` +
      `</tr>`
    ).join("");
    const marginalRows = progress.measurements.marginal.map((row) =>
      `<tr>` +
      `<td>${esc(row.engine)}</td>` +
      `<td>${row.pin.toFixed(2)}</td>` +
      `<td>${row.nopin.toFixed(2)}</td>` +
      `<td>${row.saved.toFixed(2)}</td>` +
      `<td>${esc(row.hit)}</td>` +
      `<td>${esc(row.per10)}</td>` +
      `</tr>`
    ).join("");

    $("#progressMeasurements").innerHTML =
      `<div>` +
      `<h3>.q4e held-out (all 40 layers)</h3>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>ctx</th><th>prose</th><th>code</th><th>math</th><th>trace</th></tr></thead>` +
      `<tbody>${q4eRows}</tbody></table></div>` +
      `</div>` +
      `<div>` +
      `<h3>GGUF IQ3_XXS (17 pinnable layers)</h3>` +
      `<p class="swap-note">hit% / coverage%; balanced rows are the b3dd507 trace. Mean coverage is over all 40 layers.</p>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>ctx</th><th>order</th><th>prose</th><th>code</th><th>math</th><th>mean cov</th></tr></thead>` +
      `<tbody>${ggufRows}</tbody></table></div>` +
      `</div>` +
      `<div class="progress-marginal">` +
      `<h3>Marginal value of a hit (interleaved A/B, prose, ctx 4096)</h3>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>engine</th><th>pin ms</th><th>nopin ms</th><th>saved ms</th><th>hit</th><th>per 10%</th></tr></thead>` +
      `<tbody>${marginalRows}</tbody></table></div>` +
      `<p class="swap-note">GGUF marginal row is the old-trace A/B; a balanced-trace A/B remains optional.</p>` +
      `</div>`;

    $("#progressConclusion").innerHTML =
      `<h3>What this means</h3><ul>` +
      progress.conclusions.map((line) => `<li>${esc(line)}</li>`).join("") +
      `</ul>` +
      `<h3>Audit notes</h3><ul>` +
      (progress.audit || []).map((line) => `<li>${esc(line)}</li>`).join("") +
      `</ul>` +
      `<p class="progress-next">Next: ${esc(progress.next)}</p>`;
  }

  function render() {
    sanitize();
    renderEngine();
    renderHUD();
    renderPresets();
    renderMode();
    renderPathBar();
    renderTreeList();
    updateGraph();
    renderInspector();
    renderProgress();
    renderTraps();
    renderRescues();
    renderSwap();
    writeHash();
    notice = "";
  }

  function activateNode(id) {
    const node = byId[id];
    if (!node) return;
    const chainInfo = activationChain(id);
    if (chainInfo.error) {
      state.selectedId = id;
      notice = id + " cannot be activated: " + chainInfo.error + ".";
      render();
      return;
    }
    const chain = chainInfo.chain;
    const chainSet = new Set(chain);
    const removed = new Set();
    for (const nid of chain) {
      for (const blocker of blockersFor(nid)) {
        if (!chainSet.has(blocker) && state.completed.has(blocker)) {
          state.completed.delete(blocker);
          removed.add(blocker);
        }
      }
      for (const other of byId[nid].excludes || []) {
        if (!chainSet.has(other) && state.completed.has(other)) {
          state.completed.delete(other);
          removed.add(other);
        }
      }
    }
    const added = [];
    for (const nid of chain) {
      if (!state.completed.has(nid)) {
        state.completed.add(nid);
        added.push(nid);
      }
    }
    pruneInvalid();
    state.selectedId = id;
    const shownAdded = added.filter((nid) => !ROOT_IDS.includes(nid));
    if (shownAdded.length) {
      const label = shownAdded.length === 1 && shownAdded[0] === id
        ? "Activated " + id
        : "Activated path to " + id + ": " + shownAdded.join(" → ");
      notice = label + (removed.size ? "; removed " + Array.from(removed).join(", ") + " (mutually exclusive)." : ".");
    } else if (removed.size) {
      notice = "Activated path to " + id + "; removed " + Array.from(removed).join(", ") + " (mutually exclusive).";
    } else {
      notice = id + " is already in the path.";
    }
    render();
  }

  function handleNodeClick(id) {
    state.selectedId = id;
    const node = byId[id];
    if (!node) return;
    const st = getNodeState(id);
    if (st === "root") {
      notice = id + " is a fixed baseline root.";
      render();
      return;
    }
    if (st === "trap") {
      notice = "Dead end selected. Use the inspector action or the trap card to log a probe.";
      render();
      return;
    }
    if (st === "in-progress") {
      notice = id + " is in progress; not yet shippable.";
      render();
      return;
    }
    if (st === "taken") {
      if (isBaselineNode(id)) {
        notice = id + " is part of the current baseline.";
        render();
        return;
      }
      state.completed.delete(id);
      pruneInvalid();
      notice = id + " removed; dependents were pruned.";
      render();
      return;
    }
    activateNode(id);
  }

  function selectNode(id) {
    if (!byId[id]) return;
    state.selectedId = id;
    notice = "";
    render();
  }

  function toggleUnlock(id) {
    const node = byId[id];
    if (!node) return;
    const st = getNodeState(id);
    if (st === "root") {
      notice = id + " is a fixed baseline root.";
      render();
      return;
    }
    if (st === "trap") {
      toggleAttempt(id);
      return;
    }
    if (st === "taken") {
      if (isBaselineNode(id)) {
        notice = id + " is part of the current baseline.";
        render();
        return;
      }
      state.completed.delete(id);
      pruneInvalid();
      notice = id + " removed; dependents were pruned.";
      render();
      return;
    }
    if (st === "in-progress") {
      notice = id + " is in progress; not yet shippable.";
      render();
      return;
    }
    activateNode(id);
  }

  function toggleAttempt(id) {
    const node = byId[id];
    if (!node || node.kind !== "trap") return;
    if (state.attempted.has(id)) {
      state.attempted.delete(id);
      if (id === "A6") state.mode = "coding";
      notice = id + " probe removed.";
    } else {
      state.attempted.add(id);
      notice = id + " logged as an attempted dead end; metrics are unchanged.";
    }
    render();
  }

  function applyPreset(id) {
    const preset = data.presets.find((candidate) => candidate.id === id);
    if (!preset) return;
    const changedEngine = preset.engine && preset.engine !== state.engine;
    if (preset.engine) state.engine = preset.engine;
    state.completed = new Set(preset.nodes);
    for (const id of ROOT_IDS) state.completed.add(id);
    state.selectedId = preset.nodes[preset.nodes.length - 1] || PRIMARY_ROOT;
    state.infoOpen = false;
    if (changedEngine) {
      state.attempted.clear();
      initSVG();
    }
    notice = preset.name + " applied.";
    render();
  }

  function setEngine(engine) {
    if (!ENGINES[engine] || engine === state.engine) return;
    state.engine = engine;
    const e = engineCfg(engine);
    state.completed = new Set(e.baselineNodes || ROOT_IDS);
    for (const id of ROOT_IDS) state.completed.add(id);
    state.attempted.clear();
    state.selectedId = DEFAULT_SELECTED;
    state.mode = "coding";
    state.infoOpen = false;
    notice = "Engine: " + e.name + ".";
    initSVG();
    render();
  }

  function resetPath() {
    const e = engineCfg(state.engine);
    state.completed = new Set(e.baselineNodes || ROOT_IDS);
    for (const id of ROOT_IDS) state.completed.add(id);
    state.attempted.clear();
    state.selectedId = DEFAULT_SELECTED;
    state.mode = "coding";
    state.infoOpen = false;
    notice = "Reset to " + e.short + " baseline.";
    initSVG();
    render();
  }

  function copyLink() {
    writeHash();
    const done = () => {
      notice = "Path link copied.";
      render();
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(location.href).then(done).catch(() => {
        notice = "Copy failed; the URL hash contains the path.";
        render();
      });
    } else {
      notice = "Clipboard unavailable; the URL hash contains the path.";
      render();
    }
  }

  function renderMeta() {
    $("#subtitle").textContent = data.meta.subtitle;
    $("#branchBadge").textContent = data.meta.branch;
    $("#dateBadge").textContent = data.meta.snapshot;
    $("#provDate").textContent = data.meta.snapshot;
    $("#provBranch").textContent = data.meta.branch;
    $("#provHead").textContent = data.meta.head;
    $("#footerMeta").textContent = data.meta.branch + " · " + data.meta.head + " · " + data.meta.snapshot;
  }

  function applyView() {
    const svg = $("#techSvg");
    const vp = $("#diagramViewport");
    if (!svg) return;
    svg.style.width = Math.round(SVG_BASE_W * zoom) + "px";
    svg.style.transform = `translate(${panX}px, ${panY}px)`;
    if (vp) {
      const unit = (SVG_BASE_W / SVG_VB_W) * zoom;
      const fine = 24 * unit;
      const major = 120 * unit;
      vp.style.backgroundImage =
        "linear-gradient(to right, #1a1c20 1px, transparent 1px), " +
        "linear-gradient(to bottom, #1a1c20 1px, transparent 1px), " +
        "linear-gradient(to right, #131518 1px, transparent 1px), " +
        "linear-gradient(to bottom, #131518 1px, transparent 1px)";
      vp.style.backgroundSize = `${major}px ${major}px, ${major}px ${major}px, ${fine}px ${fine}px, ${fine}px ${fine}px`;
      vp.style.backgroundPosition = `${panX}px ${panY}px, ${panX}px ${panY}px, ${panX}px ${panY}px, ${panX}px ${panY}px`;
    }
    svg.classList.toggle("is-lod", zoom < 0.8);
    const label = $("#zoomLabel");
    if (label) label.textContent = Math.round(zoom * 100) + "%";
  }

  function centerView() {
    const vp = $("#diagramViewport");
    if (!vp) return;
    const w = SVG_BASE_W * zoom;
    const h = w * SVG_ASPECT;
    panX = (vp.clientWidth - w) / 2;
    panY = (vp.clientHeight - h) / 2;
  }

  function applyZoom(next, anchor) {
    const clamped = Math.max(0.35, Math.min(3, next));
    if (anchor) {
      const vp = $("#diagramViewport");
      if (vp) {
        const rect = vp.getBoundingClientRect();
        const cx = anchor.clientX - rect.left;
        const cy = anchor.clientY - rect.top;
        const ux = (cx - panX) / zoom;
        const uy = (cy - panY) / zoom;
        zoom = clamped;
        panX = cx - ux * zoom;
        panY = cy - uy * zoom;
      } else {
        zoom = clamped;
      }
    } else {
      zoom = clamped;
    }
    applyView();
    if (state.infoOpen) requestAnimationFrame(positionInfoOverlay);
  }

  function fitZoom() {
    const vp = $("#diagramViewport");
    if (!vp) return;
    const zW = Math.max(1, vp.clientWidth - 24) / SVG_BASE_W;
    const zH = Math.max(1, vp.clientHeight - 24) / (SVG_BASE_W * SVG_ASPECT);
    zoom = Math.max(0.35, Math.min(1.05, zW, zH));
    centerView();
    applyView();
    if (state.infoOpen) requestAnimationFrame(positionInfoOverlay);
  }

  function wireZoom() {
    const vp = $("#diagramViewport");
    if (!vp) return;
    $("#zoomIn").addEventListener("click", () => applyZoom(zoom * 1.2));
    $("#zoomOut").addEventListener("click", () => applyZoom(zoom / 1.2));
    $("#zoomReset").addEventListener("click", () => applyZoom(1));
    $("#zoomFit").addEventListener("click", fitZoom);
    vp.addEventListener("wheel", (event) => {
      event.preventDefault();
      const factor = event.deltaY < 0 ? 1.1 : 1 / 1.1;
      applyZoom(zoom * factor, { clientX: event.clientX, clientY: event.clientY });
    }, { passive: false });
    let drag = null;
    vp.addEventListener("pointerdown", (event) => {
      if (event.button !== 0 || event.target.closest(".tech-node")) return;
      drag = { x: event.clientX, y: event.clientY, px: panX, py: panY };
      vp.classList.add("is-dragging");
      vp.setPointerCapture(event.pointerId);
    });
    vp.addEventListener("pointermove", (event) => {
      if (!drag) return;
      panX = drag.px + (event.clientX - drag.x);
      panY = drag.py + (event.clientY - drag.y);
      applyView();
      if (state.infoOpen) positionInfoOverlay();
    });
    const endDrag = () => {
      drag = null;
      vp.classList.remove("is-dragging");
    };
    vp.addEventListener("pointerup", endDrag);
    vp.addEventListener("pointercancel", endDrag);
    window.addEventListener("resize", () => {
      if (state.infoOpen) positionInfoOverlay();
    });
    document.addEventListener("keydown", (event) => {
      if (event.target && event.target.closest && event.target.closest("input, textarea, select")) return;
      const journalOpen = journalIsOpen();
      if (journalOpen && event.key !== "Escape") return;
      if (event.key === "+" || event.key === "=") { event.preventDefault(); applyZoom(zoom * 1.15); }
      else if (event.key === "-" || event.key === "_") { event.preventDefault(); applyZoom(zoom / 1.15); }
      else if (event.key === "0") { event.preventDefault(); applyZoom(1); }
      else if (event.key.toLowerCase() === "f") { event.preventDefault(); fitZoom(); }
      else if (event.key.toLowerCase() === "r" && !event.shiftKey && !event.altKey && !event.ctrlKey && !event.metaKey) {
        if (window.confirm("Reset the tree to its baseline path?")) resetPath();
      } else if (event.key === "Escape") {
        if (journalOpen) {
          event.preventDefault();
          setJournal(false);
        } else if (state.infoOpen) {
          event.preventDefault();
          closeInfoOverlay();
        }
      }
    });
    const toggle = $("#viewToggle");
    if (toggle) {
      toggle.addEventListener("click", () => {
        const list = $("#treeList");
        const svg = $("#diagramViewport");
        const showList = !list || list.hidden;
        if (list) list.hidden = !showList;
        if (svg) svg.hidden = showList;
        if (showList) closeInfoOverlay();
        toggle.textContent = showList ? "Graph" : "List";
        toggle.setAttribute("aria-pressed", showList ? "true" : "false");
        renderTreeList();
      });
    }
    applyZoom(1);
    centerView();
    applyView();
  }

  function wireEvents() {
    $("#engineGroup").addEventListener("click", (event) => {
      const button = event.target.closest("[data-engine]");
      if (button) setEngine(button.getAttribute("data-engine"));
    });

    $("#presets").addEventListener("click", (event) => {
      const button = event.target.closest("[data-preset]");
      if (button) applyPreset(button.getAttribute("data-preset"));
    });

    $("#pathBar").addEventListener("click", (event) => {
      const button = event.target.closest("[data-node]");
      if (button) selectNode(button.getAttribute("data-node"));
    });
    $("#treeList").addEventListener("click", (event) => {
      const button = event.target.closest("[data-node]");
      if (button) handleNodeClick(button.getAttribute("data-node"));
    });

    $("#modeGroup").addEventListener("click", (event) => {
      const button = event.target.closest("[data-mode]");
      if (!button || button.disabled) return;
      state.mode = button.getAttribute("data-mode");
      render();
    });

    const handleNodeAction = (event) => {
      const action = event.target.closest("[data-act]");
      if (!action) return;
      if (action.getAttribute("data-act") === "attempt") toggleAttempt(state.selectedId);
      else toggleUnlock(state.selectedId);
    };
    const overlay = $("#nodeInfoOverlay");
    if (overlay) {
      overlay.addEventListener("click", (event) => {
        if (event.target.closest("[data-close-info]")) {
          closeInfoOverlay();
          return;
        }
        handleNodeAction(event);
      });
    }
    document.addEventListener("click", (event) => {
      if (!state.infoOpen) return;
      const path = event.composedPath ? event.composedPath() : [event.target];
      const keepOpen = path.some((el) => el && el.nodeType === 1 && (
        el.id === "nodeInfoOverlay" || el.id === "pathBar" ||
        el.id === "treeList" || el.classList.contains("tech-node") ||
        el.classList.contains("diagram-toolbar")
      ));
      if (!keepOpen) closeInfoOverlay();
    });

    $("#traps").addEventListener("click", (event) => {
      const button = event.target.closest("[data-trap]");
      if (button) toggleAttempt(button.getAttribute("data-trap"));
    });

    const journalOpenBtn = $("#journalOpen");
    if (journalOpenBtn) journalOpenBtn.addEventListener("click", () => setJournal(true));
    const journalCloseBtn = $("#journalClose");
    if (journalCloseBtn) journalCloseBtn.addEventListener("click", () => setJournal(false));
    $("#resetPath").addEventListener("click", () => {
      if (window.confirm("Reset the tree to its baseline path?")) resetPath();
    });
    $("#copyLink").addEventListener("click", copyLink);
  }

  readHash();
  sanitize();
  renderMeta();
  initSVG();
  wireEvents();
  wireZoom();
  render();
})();
