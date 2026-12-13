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
  const $ = (sel, root) => (root || document).querySelector(sel);

  function engineCfg(id) { return ENGINES[id] || ENGINES[DEFAULT_ENGINE]; }
  function nodeEngines(node) { return node.engines || [DEFAULT_ENGINE]; }
  function nodeVisible(node) { return nodeEngines(node).includes(state.engine); }
  function visibleNodes() { return data.nodes.filter(nodeVisible); }
  function visibleTraps() {
    return data.traps.filter((trap) => {
      const node = byId[trap.id];
      return node && nodeVisible(node);
    });
  }

  // Presentation layout for the lane-based SVG. Kept out of data.js so the
  // research model stays independent of where a node is drawn.
  const LAYOUT = {
    T0: { x: 16, y: 244, w: 108, h: 80 },
    A1: { x: 160, y: 64, w: 144, h: 52 },
    A2: { x: 160, y: 128, w: 144, h: 52 },
    A3: { x: 340, y: 64, w: 144, h: 52 },
    A4: { x: 340, y: 128, w: 144, h: 52 },
    A5: { x: 520, y: 64, w: 140, h: 52 },
    A6: { x: 520, y: 128, w: 140, h: 52 },
    B1: { x: 160, y: 216, w: 144, h: 52 },
    B2: { x: 340, y: 216, w: 144, h: 52 },
    B3: { x: 340, y: 280, w: 144, h: 52 },
    B4: { x: 520, y: 280, w: 140, h: 52 },
    B5: { x: 160, y: 280, w: 144, h: 52 },
    C1: { x: 160, y: 372, w: 144, h: 52 },
    C2: { x: 340, y: 372, w: 144, h: 52 },
    C3: { x: 340, y: 436, w: 144, h: 52 },
    C4: { x: 160, y: 436, w: 144, h: 52 },
    D1: { x: 340, y: 532, w: 144, h: 52 },
    D2: { x: 520, y: 532, w: 140, h: 52 }
  };

  const LANES = [
    { y: 40, h: 152, labelY: 58, label: "Branch A · Prefill & UX" },
    { y: 192, h: 152, labelY: 210, label: "Branch B · GPU Core & Launch" },
    { y: 344, h: 152, labelY: 362, label: "Branch C · CPU MoE & Cache" },
    { y: 504, h: 88, labelY: 522, label: "Branch D · Quantization & Endgame" }
  ];

  const TIERS = [
    { x: 70, label: "TIER 0 · BASE" },
    { x: 232, label: "TIER 1 · QUICK WINS" },
    { x: 412, label: "TIER 2 · CORE UPGRADES" },
    { x: 590, label: "TIER 3 · CAPSTONES" }
  ];

  const state = {
    engine: DEFAULT_ENGINE,
    completed: new Set((engineCfg(DEFAULT_ENGINE).baselineNodes || ["T0"])),
    attempted: new Set(),
    selectedId: "T0",
    hoveredId: null,
    mode: "coding"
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
    if (state.engine === "q4e") {
      const a2 = taken.has("A2");
      return {
        tps: "37.0",
        ttft: "~55 s",
        cached: a2,
        foot: a2 ? "warm 2.44 s (256 tok); 13.8 s cold (512 tok)" : "13.8 s cold (512 tok)"
      };
    }
    const a1 = taken.has("A1");
    const a2 = taken.has("A2");
    if (a1) {
      return {
        tps: "13.8",
        ttft: "~148 s",
        cached: a2,
        foot: a2 ? "warm 0.133 s (512 tok); 13.8 tok/s (256 tok) uncached" : "measured 256-token prompt; ~148 s @ 2k (proj.)"
      };
    }
    if (a2) {
      return {
        tps: "13.2",
        ttft: "155 s",
        cached: true,
        foot: "warm 0.133 s (512 tok); 155 s uncached"
      };
    }
    return { tps: "13.2", ttft: "155 s", cached: false, foot: "155 s @ 2k" };
  }

  function computePath() {
    const e = engineCfg(state.engine);
    let ms = e.modelBaseMs;
    let days = 0;
    let vram = 0;
    let rss = 0;
    let ppl = 0;

    for (const id of state.completed) {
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
      prefill: prefillFor(state.completed)
    };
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
        if (id === "T0") continue;
        const node = byId[id];
        if (!node || !node.prereqs.every((p) => state.completed.has(p))) {
          state.completed.delete(id);
          changed = true;
        }
      }
    }
  }

  function sanitize() {
    state.completed.add("T0");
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
      state.completed = new Set(engineCfg(state.engine).baselineNodes || ["T0"]);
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
    if (state.selectedId !== "T0") hash += "&sel=" + encodeURIComponent(state.selectedId);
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

    if (fromId === "T0") {
      const trunk = 136;
      if (toId === "C2") {
        const topY = 350;
        const cx = t.x + t.w / 2;
        return `M ${fx} ${fy} L ${trunk} ${fy} L ${trunk} ${topY} L ${cx} ${topY} L ${cx} ${t.y - 6}`;
      }
      return `M ${fx} ${fy} L ${trunk} ${fy} L ${trunk} ${ty} L ${tx - 6} ${ty}`;
    }

    if (Math.abs((f.x + f.w / 2) - (t.x + t.w / 2)) < 2) {
      const cx = f.x + f.w / 2;
      return `M ${cx} ${f.y + f.h + 2} L ${cx} ${t.y - 6}`;
    }

    if (Math.abs(fy - ty) < 2) {
      return `M ${fx + 6} ${fy} L ${tx - 6} ${ty}`;
    }

    if (fromId === "B1" && toId === "D2") {
      const gutter = 500;
      const doglegY = 272;
      return `M ${fx} ${fy} L ${fx + 6} ${fy} L ${fx + 6} ${doglegY} L ${gutter} ${doglegY} L ${gutter} ${ty} L ${tx - 6} ${ty}`;
    }

    if (t.x >= 500 && f.x < 500) {
      const gutter = 500 + (ty > fy ? 4 : -4);
      return `M ${fx + 6} ${fy} L ${gutter} ${fy} L ${gutter} ${ty} L ${tx - 6} ${ty}`;
    }

    const midX = (fx + tx) / 2;
    return `M ${fx + 6} ${fy} L ${midX} ${fy} L ${midX} ${ty} L ${tx - 6} ${ty}`;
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
    if (upper.x >= 500) {
      const gutter = 504;
      return `M ${startX} ${startY} L ${gutter} ${startY} L ${gutter} ${upperY} L ${upper.x - 6} ${upperY}`;
    }
    const isC3Pair = aId === "C3" || bId === "C3";
    const gutter = isC3Pair ? 500 : 496;
    return `M ${startX} ${startY} L ${gutter} ${startY} L ${gutter} ${upperY} L ${upper.x + upper.w} ${upperY}`;
  }

  function initSVG() {
    const lanes = $("#svgLanes");
    const tiers = $("#svgTiers");
    const edges = $("#svgEdges");
    const nodes = $("#svgNodes");
    if (!lanes || !tiers || !edges || !nodes) return;

    lanes.innerHTML = LANES.map((lane) =>
      `<rect class="lane" x="148" y="${lane.y}" width="520" height="${lane.h}" rx="14"></rect>` +
      `<text class="lane-label" x="160" y="${lane.labelY}">${esc(lane.label)}</text>`
    ).join("");

    tiers.innerHTML = TIERS.map((tier) =>
      `<text class="tier-label" x="${tier.x}" y="20">${esc(tier.label)}</text>`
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
      const lines = node.short || [node.name];
      const top = node.kind === "root"
        ? `<text class="node-id" x="${l.w / 2}" y="20" text-anchor="middle">${esc(node.id)} · ${esc(node.rating)}</text>`
        : `<text class="node-id" x="10" y="14">${esc(node.id)}</text>` +
          `<text class="node-rating" x="${l.w - 8}" y="14" text-anchor="end">${esc(node.rating)}</text>`;
      const titleY = node.kind === "root" ? 42 : 30;
      const title = lines.map((line, i) =>
        `<text class="node-title" x="${l.w / 2}" y="${titleY + i * 14}" text-anchor="middle">${esc(line)}</text>`
      ).join("");
      return (
        `<g class="tech-node" data-id="${esc(node.id)}" transform="translate(${l.x},${l.y})" tabindex="0" role="button" aria-label="${esc(node.id + ": " + node.name)}">` +
        `<rect class="node-box" width="${l.w}" height="${l.h}" rx="14"></rect>` +
        top + title +
        `</g>`
      );
    }).join("");

    nodes.querySelectorAll(".tech-node").forEach((group) => {
      const id = group.getAttribute("data-id");
      group.addEventListener("click", () => handleNodeClick(id));
      group.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          handleNodeClick(id);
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
      if (state.attempted.has(id)) classes.push("is-probed");
      if (state.selectedId === id) classes.push("is-selected");
      if (hovered && id !== hovered && !up.has(id) && !down.has(id)) classes.push("is-dimmed");
      group.setAttribute("class", classes.join(" "));
      group.setAttribute("aria-pressed", st === "taken" ? "true" : "false");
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

  function renderHUD() {
    const calc = computePath();
    const e = engineCfg(state.engine);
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
    cacheBadge.textContent = "Warm: " + (state.engine === "q4e" ? "2.44 s" : "0.133 s");

    $("#hudVram").textContent = Math.round(calc.vram).toLocaleString("en-US") + " MiB";
    $("#hudVramBadge").hidden = calc.vram < 3650;

    $("#hudRss").textContent = calc.rss.toFixed(1) + " GiB";
    $("#hudPpl").textContent = calc.ppl.toFixed(3);
    $("#hudPplDelta").textContent = signed(calc.ppl - e.measured.ppl, 3);

    $("#hudEffort").textContent = calc.days.toFixed(1) + " d";
    $("#hudUnlockedCount").textContent = state.completed.size + " / " + visibleNodes().length + " nodes";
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
    if (row) row.hidden = state.engine !== "gguf";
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

  function renderPathBar() {
    const order = new Map(data.nodes.map((node, index) => [node.id, index]));
    const taken = Array.from(state.completed)
      .filter((id) => id !== "T0")
      .sort((a, b) => (order.get(a) || 0) - (order.get(b) || 0));
    const probes = Array.from(state.attempted)
      .sort((a, b) => (order.get(a) || 0) - (order.get(b) || 0));

    const parts = ['<span class="path-label">PATH TAKEN</span>'];
    parts.push('<button type="button" class="path-chip taken" data-node="T0">T0</button>');
    if (!taken.length) {
      parts.push('<span class="muted" style="font-size:10px">baseline only</span>');
    }
    for (const id of taken) {
      parts.push(
        `<button type="button" class="path-chip taken" data-node="${esc(id)}" title="${esc(byId[id].name)}">${esc(id)}</button>`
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
    $("#pathBar").innerHTML = parts.join("");
  }

  function engineSummary() {
    const e = engineCfg(state.engine);
    return e.name + " baseline · measured " + e.measured.decodeMs.toFixed(1) + " ms / " +
      e.measured.decodeTps.toFixed(2) + " tok/s · PPL " + e.measured.ppl.toFixed(3) + " · " +
      e.measured.rssGb.toFixed(2) + " GB total RSS.";
  }

  function renderInspector() {
    const picked = byId[state.selectedId];
    const node = picked && nodeVisible(picked) ? picked : byId.T0;
    if (state.selectedId !== node.id) state.selectedId = node.id;
    const st = getNodeState(node.id);
    const isTrap = node.kind === "trap";
    const blockers = blockersFor(node.id);
    const missing = node.prereqs.filter((id) => !state.completed.has(id));
    const children = data.nodes.filter((child) => nodeVisible(child) && child.prereqs.includes(node.id)).map((child) => child.id);
    const requiresText = node.prereqs.length ? "requires " + node.prereqs.join(", ") : "no prerequisites";
    const unlocksText = children.length ? "unlocks " + children.join(", ") : "unlocks nothing";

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
      actionLabel = "REMOVE FROM PATH";
    } else if (st === "in-progress") {
      actionLabel = "IN PROGRESS";
      actionDisabled = true;
    } else if (st === "available") {
      actionLabel = "TAKE NODE";
    } else if (st === "excluded") {
      actionLabel = "CONFLICT";
      actionDisabled = true;
    } else {
      actionLabel = "LOCKED";
      actionDisabled = true;
    }

    let status;
    if (node.kind === "root") {
      status = "Root node · always unlocked. " + unlocksText + ".";
    } else if (st === "taken") {
      status = "Taken · " + requiresText + ". " + unlocksText + ". Remove to cascade-lock dependents.";
    } else if (st === "available") {
      status = "Available · " + requiresText + ". " + unlocksText + ".";
    } else if (st === "locked") {
      status = "Locked · missing " + missing.join(", ") + ". " + unlocksText + ".";
    } else if (st === "excluded") {
      status = "Conflict · mutually exclusive with " + blockers.join(", ") + ". " + unlocksText + ".";
    } else if (st === "in-progress") {
      status = "In progress · work is underway; not yet shippable and not selectable as taken.";
    } else if (isTrap) {
      status = "Dead end · probe only; path metrics are unchanged. " + requiresText + ". " + unlocksText + ".";
    } else {
      status = "Select an action.";
    }
    if (notice) status = notice;

    const isError = st === "excluded" || (notice && /conflict|locked|cascade/i.test(notice));
    const ratingClass = /trap/i.test(node.rating) || node.rating.includes("D-Tier")
      ? " is-trap"
      : node.rating === "S-Tier" || node.rating === "S-Tier*" || node.rating === "Endgame"
        ? " is-stier"
        : "";

    const decodeText = isTrap
      ? "not additive"
      : node.decodeDelta === 0
        ? "prefill only"
        : node.decodeDelta.toFixed(1) + " ms";
    const prefillText = node.kind === "root"
      ? (state.engine === "q4e" ? "37.0 tok/s · 13.8 s cold (512 tok)" : node.prefill)
      : node.prefill;

    const delta = (key, value) =>
      `<div class="delta-item"><span class="delta-key">${esc(key)}</span><span class="delta-val">${esc(value)}</span></div>`;

    $("#inspector").innerHTML =
      `<div class="inspector-top">` +
      `<div class="inspector-title-group">` +
      `<span class="inspector-id">${esc(node.id)}</span>` +
      `<h3 class="inspector-name">${esc(node.name)}</h3>` +
      `<span class="inspector-rating${ratingClass}">${esc(node.rating)}</span>` +
      `</div>` +
      `<button type="button" class="inspector-action" data-act="${actionAct}"${actionDisabled ? " disabled" : ""}>${actionLabel}</button>` +
      `</div>` +
      `<p class="inspector-summary">${esc(node.kind === "root" ? engineSummary() : node.verdict)}</p>` +
      `<p class="inspector-status">${esc(node.kind === "root" ? engineCfg(state.engine).note : node.mechanism)}</p>` +
      `<p class="inspector-status${isError ? " is-error" : ""}">${esc(status)}</p>` +
      `<div class="inspector-deltas">` +
      delta("Decode Delta", decodeText) +
      delta("Prefill", prefillText) +
      delta("VRAM Delta", node.vramMiB ? "+" + node.vramMiB + " MiB" : "0 MiB") +
      delta("RSS Delta", node.rssGiB ? "+" + node.rssGiB.toFixed(1) + " GiB" : "0.0 GiB") +
      delta("PPL Delta", node.pplDelta ? "+" + node.pplDelta.toFixed(3) : "+0.000") +
      delta("Engine", nodeEngines(node).join(" + ")) +
      delta("Effort", node.effort.toFixed(1) + " d") +
      delta("Source", node.source) +
      `</div>`;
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

  function parallelVerdictClass(verdict) {
    return {
      drop: "verdict-drop",
      freeze: "verdict-freeze",
      incorporate: "verdict-incorporate",
      archive: "verdict-archive"
    }[verdict] || "";
  }

  function renderParallel() {
    const par = data.parallel;
    if (!par) return;
    $("#parallelIntro").textContent = par.intro;

    $("#parallelDisposition").innerHTML = par.disposition.map((row) =>
      `<article class="verdict-card ${parallelVerdictClass(row.verdict)}">` +
      `<div class="verdict-head">` +
      `<span class="verdict-id">${esc(row.id)}</span>` +
      `<span class="verdict-tag">${esc(row.verdict.toUpperCase())}</span>` +
      `</div>` +
      `<h3>${esc(row.name)}</h3>` +
      `<p>${esc(row.action)}</p>` +
      `</article>`
    ).join("");

    $("#parallelFormat").innerHTML =
      `<h3>Byte-only format ceiling (all routed experts active)</h3>` +
      `<p class="swap-note">active = MB/token, cpu = CPU-read ms at 16.18 GB/s, total adds the ~15 ms GPU term. Measured rows are the shipped engine; the rest are byte-only projections.</p>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>format</th><th>bpw</th><th>active MB/tok</th><th>cpu ms</th><th>total ms</th><th>tok/s</th><th>source</th></tr></thead><tbody>` +
      par.formatTable.map((row) =>
        `<tr>` +
        `<td>${esc(row.format)}</td>` +
        `<td>${esc(row.bpw)}</td>` +
        `<td>${esc(row.active)}</td>` +
        `<td>${esc(row.cpu)}</td>` +
        `<td>${esc(row.total)}</td>` +
        `<td>${esc(row.tps)}</td>` +
        `<td class="${row.measured ? "alpha-good" : "muted"}">${row.measured ? "measured" : "projected"}</td>` +
        `</tr>`
      ).join("") +
      `</tbody></table></div>`;

    $("#parallelSlab").innerHTML =
      `<h3>Fixed-2,430 MiB slab: format × slots × Zipf hit</h3>` +
      `<p class="swap-note">A design target for R2/R3, not current C2 (1,440 Q3_K slots). Hit assumes Zipf α=0.70.</p>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>format</th><th>MiB/expert</th><th>slots</th><th>pool %</th><th>zipf hit</th><th>ddr4 MB/tok</th></tr></thead><tbody>` +
      par.slab.map((row) =>
        `<tr>` +
        `<td>${esc(row.format)}</td>` +
        `<td>${esc(row.expert)}</td>` +
        `<td>${esc(row.slots)}</td>` +
        `<td>${esc(row.pool)}</td>` +
        `<td>${esc(row.hit)}</td>` +
        `<td>${esc(row.ddr4)}</td>` +
        `</tr>`
      ).join("") +
      `</tbody></table></div>`;

    $("#parallelSpeculation").innerHTML =
      `<h3>Speculation expert amplification (coupon collector)</h3>` +
      `<p class="swap-note">Unique experts/layer for a B-token verify batch, top-8 routing. Break-even is accepted tokens needed to match B=1 DDR4 traffic.</p>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>batch B</th><th>uniform</th><th>skewed</th><th>hot</th><th>break-even</th></tr></thead><tbody>` +
      par.speculation.map((row) =>
        `<tr>` +
        `<td>${esc(row.b)}</td>` +
        `<td>${esc(row.uniform)}</td>` +
        `<td>${esc(row.skewed)}</td>` +
        `<td>${esc(row.hot)}</td>` +
        `<td>${esc(row.breakEven)}</td>` +
        `</tr>`
      ).join("") +
      `</tbody></table></div>`;

    $("#parallelSnapshots").innerHTML =
      `<h3>Prefix snapshot budget (DeltaNet + QSA)</h3>` +
      `<p class="swap-note">MiB per cached prefix. DeltaNet/conv is fixed at 62.8 MiB; KV and indexer grow with context. Copy is PCIe transfer time from pinned RAM.</p>` +
      `<div class="table-wrap"><table>` +
      `<thead><tr><th>ctx</th><th>DeltaNet</th><th>QSA KV</th><th>indexer</th><th>total MiB</th><th>copy ms</th></tr></thead><tbody>` +
      par.snapshots.map((row) =>
        `<tr>` +
        `<td>${esc(row.ctx)}</td>` +
        `<td>${esc(row.delta)}</td>` +
        `<td>${esc(row.kv)}</td>` +
        `<td>${esc(row.index)}</td>` +
        `<td>${esc(row.total)}</td>` +
        `<td>${esc(row.copy)}</td>` +
        `</tr>`
      ).join("") +
      `</tbody></table></div>`;

    $("#parallelNotes").innerHTML =
      `<h3>Corrections &amp; caveats</h3><ul class="parallel-notes">` +
      par.notes.map((note) => `<li>${esc(note)}</li>`).join("") +
      `</ul>`;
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
    updateGraph();
    renderInspector();
    renderProgress();
    renderTraps();
    renderRescues();
    renderSwap();
    renderParallel();
    writeHash();
    notice = "";
  }

  function handleNodeClick(id) {
    state.selectedId = id;
    const st = getNodeState(id);
    if (st === "available" || st === "taken") {
      toggleUnlock(id);
      return;
    }
    if (st === "locked") {
      notice = id + " is locked. Requires " + byId[id].prereqs.filter((p) => !state.completed.has(p)).join(", ") + ".";
    } else if (st === "excluded") {
      notice = id + " conflicts with " + blockersFor(id).join(", ") + ".";
    } else if (st === "in-progress") {
      notice = id + " is in progress; not yet shippable.";
    } else if (st === "trap") {
      notice = "Dead end selected. Use the inspector action or the trap card to log a probe.";
    } else {
      notice = "";
    }
    render();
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
      notice = "T0 is the fixed baseline.";
      render();
      return;
    }
    if (st === "trap") {
      toggleAttempt(id);
      return;
    }
    if (st === "taken") {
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
    if (st !== "available") {
      notice = st === "excluded"
        ? id + " conflicts with " + blockersFor(id).join(", ") + "."
        : id + " is locked. Requires " + node.prereqs.filter((p) => !state.completed.has(p)).join(", ") + ".";
      render();
      return;
    }
    state.completed.add(id);
    if (node.excludes) {
      const removed = node.excludes.filter((other) => state.completed.has(other));
      for (const other of removed) state.completed.delete(other);
      pruneInvalid();
      notice = removed.length
        ? id + " selected; removed " + removed.join(", ") + " (mutually exclusive)."
        : id + " added to the path.";
    } else {
      notice = id + " added to the path.";
    }
    render();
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
    state.completed.add("T0");
    state.selectedId = preset.nodes[preset.nodes.length - 1] || "T0";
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
    state.completed = new Set(e.baselineNodes || ["T0"]);
    state.completed.add("T0");
    state.attempted.clear();
    state.selectedId = "T0";
    state.mode = "coding";
    notice = "Engine: " + e.name + ".";
    initSVG();
    render();
  }

  function resetPath() {
    const e = engineCfg(state.engine);
    state.completed = new Set(e.baselineNodes || ["T0"]);
    state.completed.add("T0");
    state.attempted.clear();
    state.selectedId = "T0";
    state.mode = "coding";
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

    $("#modeGroup").addEventListener("click", (event) => {
      const button = event.target.closest("[data-mode]");
      if (!button || button.disabled) return;
      state.mode = button.getAttribute("data-mode");
      render();
    });

    $("#inspector").addEventListener("click", (event) => {
      const action = event.target.closest("[data-act]");
      if (!action) return;
      if (action.getAttribute("data-act") === "attempt") toggleAttempt(state.selectedId);
      else toggleUnlock(state.selectedId);
    });

    $("#traps").addEventListener("click", (event) => {
      const button = event.target.closest("[data-trap]");
      if (button) toggleAttempt(button.getAttribute("data-trap"));
    });

    $("#progressJump").addEventListener("click", () => {
      const target = $("#progressPanel");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    $("#swapJump").addEventListener("click", () => {
      const target = $("#modelSwap");
      if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    $("#resetPath").addEventListener("click", resetPath);
    $("#copyLink").addEventListener("click", copyLink);
  }

  readHash();
  sanitize();
  renderMeta();
  initSVG();
  wireEvents();
  render();
})();
