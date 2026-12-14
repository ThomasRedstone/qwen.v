#!/usr/bin/env node
/*
 * Validate the tech-tree dataset and the canonical additive model.
 * Run: node techtree/validate.mjs
 */
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const data = require("./data.js");

const errors = [];
const warnings = [];
const ids = new Set();
const byId = Object.fromEntries(data.nodes.map((n) => [n.id, n]));
const branchIds = new Set(data.branches.map((b) => b.id));
const BASE = data.meta.baseline;
const engineIds = new Set(Object.keys(data.meta.engines || {}));
if (!engineIds.size) fail("missing meta.engines");
for (const engine of engineIds) {
  const cfg = data.meta.engines[engine];
  if (!Number.isFinite(cfg.prefillBaseMs) || cfg.prefillBaseMs <= 0) {
    fail(`${engine}: prefillBaseMs must be a positive number`);
  }
}
for (const node of data.nodes) {
  if (!Array.isArray(node.engines) || !node.engines.length) {
    fail(`${node.id}: missing engines`);
  } else {
    for (const engine of node.engines) {
      if (!engineIds.has(engine)) fail(`${node.id}: unknown engine ${engine}`);
    }
  }
}

function fail(message) {
  errors.push(message);
}

function warn(message) {
  warnings.push(message);
}

for (const node of data.nodes) {
  if (ids.has(node.id)) fail(`duplicate node id: ${node.id}`);
  ids.add(node.id);
}

for (const node of data.nodes) {
  if (node.branch !== "ROOT" && !branchIds.has(node.branch)) {
    fail(`${node.id}: unknown branch ${node.branch}`);
  }
  if (node.kind === "root" && node.prereqs.length) {
    fail(`${node.id}: root node must have no prerequisites`);
  }
  if (!Number.isFinite(node.effort) || node.effort < 0) {
    fail(`${node.id}: effort must be a non-negative number`);
  }
  if (!Number.isFinite(node.prefillDeltaMs)) {
    fail(`${node.id}: prefillDeltaMs must be numeric`);
  } else if ((node.kind === "root" || node.kind === "trap") && node.prefillDeltaMs !== 0) {
    fail(`${node.id}: ${node.kind} nodes must have prefillDeltaMs 0`);
  }
  for (const prereq of node.prereqs) {
    if (!byId[prereq]) fail(`${node.id}: missing prerequisite ${prereq}`);
  }
  for (const excluded of node.excludes || []) {
    if (!byId[excluded]) fail(`${node.id}: missing exclusion ${excluded}`);
    else if (!(byId[excluded].excludes || []).includes(node.id)) {
      warn(`${node.id} excludes ${excluded}, but ${excluded} does not exclude ${node.id}`);
    }
  }
}

// Cycle detection (three-color DFS).
const color = new Map();
function visit(id, stack) {
  color.set(id, 1);
  const node = byId[id];
  if (!node) return;
  for (const prereq of node.prereqs) {
    if (color.get(prereq) === 1) {
      fail(`cycle: ${stack.concat(prereq).join(" -> ")}`);
    } else if (!color.has(prereq)) {
      visit(prereq, stack.concat(prereq));
    }
  }
  color.set(id, 2);
}
for (const node of data.nodes) if (!color.has(node.id)) visit(node.id, [node.id]);

// Reachability from root nodes.
const roots = data.nodes.filter((node) => node.kind === "root").map((node) => node.id);
if (!roots.length) fail("missing root node");
const reachable = new Set(roots);
let changed = true;
while (changed) {
  changed = false;
  for (const node of data.nodes) {
    if (reachable.has(node.id)) continue;
    if (node.prereqs.every((id) => reachable.has(id))) {
      reachable.add(node.id);
      changed = true;
    }
  }
}
for (const node of data.nodes) {
  if (!reachable.has(node.id)) fail(`${node.id}: unreachable from root`);
}

function computePath(nodeIds, engine) {
  const cfg = (data.meta.engines || {})[engine] || {};
  let ms = Number.isFinite(cfg.modelBaseMs) ? cfg.modelBaseMs : BASE.decodeMs;
  let prefillMs = Number.isFinite(cfg.prefillBaseMs) ? cfg.prefillBaseMs : 0;
  let days = 0;
  for (const id of nodeIds) {
    const node = byId[id];
    if (!node) {
      fail(`path references unknown node ${id}`);
      continue;
    }
    if (node.kind === "trap") fail(`path must not include trap ${id}`);
    ms += node.decodeDelta;
    if (!(node.engines || []).includes(engine)) {
      fail(`${id} is not owned by ${engine}`);
    }
    prefillMs += Number(node.prefillDeltaMs) || 0;
    days += node.effort;
  }
  if (nodeIds.includes("D1") && nodeIds.includes("C1")) ms += 1.5;
  prefillMs = Math.max(2, prefillMs);
  return {
    ms,
    tps: 1000 / ms,
    days,
    prefillMs,
    prefillTps: 1000 / prefillMs,
    ttft2kS: 2.048 * prefillMs
  };
}

const presetIds = new Set();
for (const preset of data.presets) {
  if (presetIds.has(preset.id)) fail(`duplicate preset id: ${preset.id}`);
  presetIds.add(preset.id);
  for (const root of roots) {
    if (!preset.nodes.includes(root)) fail(`${preset.id}: preset must include root ${root}`);
  }
  if (!engineIds.has(preset.engine)) fail(`${preset.id}: unknown engine ${preset.engine}`);
  for (const id of preset.nodes) {
    const node = byId[id];
    if (node && !(node.engines || []).includes(preset.engine)) {
      fail(`${preset.id}: node ${id} is not owned by ${preset.engine}`);
    }
  }

  const actual = computePath(preset.nodes, preset.engine);
  const expected = preset.expected || {};
  for (const [key, tolerance] of [
    ["ms", 0.05],
    ["tps", 0.05],
    ["days", 0.05],
    ["prefillMs", 0.05],
    ["prefillTps", 0.05],
    ["ttft2kS", 0.2]
  ]) {
    if (!Number.isFinite(expected[key])) fail(`${preset.id}: missing expected.${key}`);
    else if (Math.abs(actual[key] - expected[key]) > tolerance) {
      fail(
        `${preset.id}: expected ${key}=${expected[key]} but model gives ${actual[key].toFixed(3)}`
      );
    }
  }
}

if (!data.presets.some((p) => p.id === "baseline")) fail("missing baseline preset");
for (const engine of engineIds) {
  if (!data.presets.some((p) => p.engine === engine)) fail(`no preset for engine ${engine}`);
}

// Per-engine reachability from root nodes through same-engine or shared prerequisites.
for (const engine of engineIds) {
  const inEngine = (id) => {
    const node = byId[id];
    return node && (node.engines || []).includes(engine);
  };
  const reach = new Set(roots.filter(inEngine));
  let grew = true;
  while (grew) {
    grew = false;
    for (const node of data.nodes) {
      if (reach.has(node.id) || !inEngine(node.id)) continue;
      if (node.prereqs.every((p) => reach.has(p))) {
        reach.add(node.id);
        grew = true;
      }
    }
  }
  for (const node of data.nodes) {
    if (inEngine(node.id) && !reach.has(node.id)) {
      fail(`${node.id}: unreachable in ${engine} from root`);
    }
  }
}

if (!data.rescues || !data.rescues.model) {
  fail("missing MTP rescue model");
} else {
  const model = data.rescues.model;
  for (const key of [
    "baselineMs", "baselineEAct", "cpuBaseMs", "cpuMacMs",
    "gpuBaseMs", "gpuPerTokenMs", "gpuHeadMs", "gpuHeadStepMs", "draftMs"
  ]) {
    if (!Number.isFinite(model[key])) fail(`rescue model ${key} must be numeric`);
  }
  if (!Array.isArray(model.budgets) || model.budgets.length < 2) {
    fail("rescue model budgets missing");
  } else {
    for (let i = 1; i < model.budgets.length; i++) {
      if (model.budgets[i] <= model.budgets[i - 1]) {
        fail("rescue budgets must be strictly ascending");
      }
    }
  }
  for (const cfg of [model.b2, model.b3]) {
    if (!cfg || !Number.isFinite(cfg.b) || !Number.isFinite(cfg.eAct)) {
      fail("rescue B=2/B=3 config is incomplete");
    }
  }

  const stepFor = (cfg) => {
    const eAct = cfg.eAct;
    const cpu = model.cpuBaseMs * (eAct / model.baselineEAct) + model.cpuMacMs * cfg.b;
    const gpu = model.gpuBaseMs + cfg.b * model.gpuPerTokenMs +
      (model.gpuHeadMs + (cfg.b - 1) * model.gpuHeadStepMs);
    return cpu + gpu + (cfg.b - 1) * model.draftMs;
  };
  const b1Step = model.cpuBaseMs + model.cpuMacMs +
    model.gpuBaseMs + model.gpuPerTokenMs + model.gpuHeadMs;
  for (const [name, step, expected] of [
    ["B=1 reference", b1Step, 79.5],
    ["B=2 trap", stepFor(model.b2), 130.3],
    ["B=3 trap", stepFor(model.b3), 177.3]
  ]) {
    if (Math.abs(step - expected) > 1.0) {
      fail(`rescue model ${name}: got ${step.toFixed(1)} ms, expected ~${expected}`);
    }
  }
  const rescueIds = new Set();
  const statuses = new Set(["candidate", "lossy", "conditional", "out"]);
  for (const idea of data.rescues.ideas || []) {
    if (rescueIds.has(idea.id)) fail(`duplicate rescue id: ${idea.id}`);
    rescueIds.add(idea.id);
    if (!statuses.has(idea.status)) fail(`rescue ${idea.id}: unknown status ${idea.status}`);
  }
  if ((data.rescues.ideas || []).length < 4) fail("expected at least four rescue ideas");
  if (!Array.isArray(data.rescues.experimentPlan) || !data.rescues.experimentPlan.length) {
    fail("rescue experiment plan missing");
  }
}

if (!data.modelSwap) {
  fail("missing model-swap branch");
} else {
  const swap = data.modelSwap;
  if (!Array.isArray(swap.benchmarks) || swap.benchmarks.length < 5) {
    fail("model swap needs benchmark rows");
  } else {
    for (const row of swap.benchmarks) {
      for (const key of ["base", "swift", "delta", "meanTok", "medianTok"]) {
        if (!Number.isFinite(row[key])) fail(`model swap ${row.name}: ${key} must be numeric`);
      }
      if (Math.abs((row.swift - row.base) - row.delta) > 0.2) {
        fail(`model swap ${row.name}: delta does not match swift - base`);
      }
    }
  }
  if (!Array.isArray(swap.quants) || swap.quants.length < 3) {
    fail("model swap needs quant rows");
  } else {
    for (const row of swap.quants) {
      if (!Number.isFinite(row.gpqa)) fail(`model swap quant ${row.name}: gpqa must be numeric`);
    }
  }
  const swapIds = new Set();
  const swapStatuses = new Set(["candidate", "conditional", "trap", "fork"]);
  for (const idea of swap.ideas || []) {
    if (swapIds.has(idea.id)) fail(`duplicate model-swap id: ${idea.id}`);
    swapIds.add(idea.id);
    if (!swapStatuses.has(idea.status)) fail(`model swap ${idea.id}: unknown status ${idea.status}`);
  }
  if ((swap.ideas || []).length < 4) fail("model swap needs at least four ideas");
  if (!Array.isArray(swap.gates) || !swap.gates.length) fail("model swap adoption gates missing");
}

if (!data.progress) {
  fail("missing measurement progress section");
} else {
  if (data.progress.head !== data.meta.head) {
    fail(`progress head ${data.progress.head} does not match meta head ${data.meta.head}`);
  }

  const pStatuses = new Set(["done", "ready", "in-progress", "candidate", "blocked"]);
  const pIds = new Set();
  for (const milestone of data.progress.milestones || []) {
    if (pIds.has(milestone.id)) fail(`duplicate progress id: ${milestone.id}`);
    pIds.add(milestone.id);
    if (!pStatuses.has(milestone.status)) {
      fail(`progress ${milestone.id}: unknown status ${milestone.status}`);
    }
  }
  if ((data.progress.milestones || []).length < 5) fail("expected at least five progress milestones");
  const m = data.progress.measurements || {};
  if (!Array.isArray(m.q4e) || m.q4e.length < 2) fail("progress q4e measurements missing");
  if (!Array.isArray(m.gguf) || m.gguf.length < 4) {
    fail("progress gguf measurements missing old/balanced rows");
  } else {
    for (const row of m.gguf) {
      if (row.order !== "old" && row.order !== "balanced") {
        fail(`progress gguf row has unknown order: ${row.order}`);
      }
      for (const key of ["proseHit", "proseCov", "codeHit", "codeCov", "mathHit", "mathCov", "meanCov"]) {
        if (!Number.isFinite(row[key])) fail(`progress gguf ${row.ctx}/${row.order}: ${key} must be numeric`);
      }
    }
  }
  if (!Array.isArray(m.marginal) || m.marginal.length < 2) fail("progress marginal measurements missing");
  if (!Array.isArray(data.progress.conclusions) || !data.progress.conclusions.length) {
    fail("progress conclusions missing");
  }
  if (!Array.isArray(data.progress.audit) || !data.progress.audit.length) {
    fail("progress audit notes missing");
  }
  if (typeof data.progress.gates !== "string" || !data.progress.gates.length) {
    fail("progress gate status missing");
  }
}

if (!data.traps || data.traps.length < 2) fail("expected at least two documented traps");
for (const trap of data.traps || []) {
  const node = byId[trap.id];
  if (!node) fail(`trap ${trap.id} has no node`);
  else if (node.kind !== "trap") fail(`trap ${trap.id} must have kind='trap'`);
}

const d1 = byId.D1;
for (const id of ["B3", "B4", "C3"]) {
  if (!d1.excludes || !d1.excludes.includes(id)) {
    fail(`D1 must exclude ${id}`);
  }
}

const report = {
  nodes: data.nodes.length,
  branches: data.branches.length,
  presets: data.presets.length,
  traps: data.traps.length,
  errors,
  warnings
};

console.log(JSON.stringify(report, null, 2));
if (errors.length) process.exitCode = 1;
