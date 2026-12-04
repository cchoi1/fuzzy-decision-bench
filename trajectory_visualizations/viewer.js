"use strict";

const content = document.querySelector("#content");
const summary = document.querySelector("#summary");
const params = new URLSearchParams(location.search);
const tracePath = params.get("trace");

function allowedTrace(path) {
  return typeof path === "string"
    && /^\.\.\/(?:[A-Za-z0-9._-]+\/)+[A-Za-z0-9._-]+\.json(?:\.gz)?$/.test(path);
}

function setBack(environment) {
  const back = document.querySelector(".back");
  if (!back || !environment) return;
  back.href = `index.html?environment=${encodeURIComponent(environment)}`;
  back.textContent = String(environment).startsWith("startup")
    ? "← Startup trajectories"
    : "← All trajectories";
}

if (allowedTrace(tracePath)) {
  const parts = tracePath.split("/");
  if (parts[1] === "trajs" || parts[1] === "traces") setBack(parts[2]);
}

function text(value) {
  if (value == null || value === "") return "Not recorded";
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
}

function compactMoney(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (Math.abs(n) >= 1e9) return `$${(n / 1e9).toFixed(2).replace(/\.?0+$/, "")}B`;
  if (Math.abs(n) >= 1e6) return `$${(n / 1e6).toFixed(2).replace(/\.?0+$/, "")}M`;
  if (Math.abs(n) >= 1e3) return `$${(n / 1e3).toFixed(1).replace(/\.?0+$/, "")}K`;
  return n.toFixed(3).replace(/\.?0+$/, "");
}

function panel(title, value, open = false, className = "") {
  const details = document.createElement("details");
  details.className = className;
  details.open = open;
  const heading = document.createElement("summary");
  heading.textContent = title;
  details.append(heading);
  if (value instanceof Node) {
    details.append(value);
  } else {
    const pre = document.createElement("pre");
    pre.textContent = text(value);
    details.append(pre);
  }
  return details;
}

function chip(label, className = "") {
  const el = document.createElement("span");
  el.className = `chip ${className}`.trim();
  el.textContent = label;
  return el;
}

function stateChanges(result) {
  const before = result?._gt_state;
  const after = result?._gt_next_state;
  if (!before || !after) return result?.deltas_applied;
  const changed = {};
  for (const key of new Set([...Object.keys(before), ...Object.keys(after)])) {
    if (JSON.stringify(before[key]) !== JSON.stringify(after[key])) {
      changed[key] = {before: before[key], after: after[key]};
    }
  }
  return changed;
}

function actionNames(command) {
  let action = command?.action;
  if (typeof action === "string") {
    try { action = JSON.parse(action); } catch (_) { return []; }
  }
  if (!action || typeof action !== "object") return [];
  const decisions = Array.isArray(action.decisions) ? action.decisions : [];
  return decisions.map(item => item?.name).filter(Boolean);
}

function parsedAction(command) {
  let action = command?.action;
  if (typeof action === "string") {
    try { action = JSON.parse(action); } catch (_) { return null; }
  }
  return action && typeof action === "object" ? action : null;
}

function formattedPrimitive(key, value) {
  if (value == null) return "—";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (typeof value === "object") return JSON.stringify(value);
  if (typeof value === "number") {
    if (/(cash|amount|price|spend|cost|revenue|valuation|salary|capital|payroll|proceeds)/i.test(key)) {
      return compactMoney(value);
    }
    return Number.isInteger(value) ? value.toLocaleString() : value.toLocaleString(undefined, {maximumFractionDigits: 4});
  }
  return String(value);
}

function dataTree(value, key = "", depth = 0) {
  if (value == null || typeof value !== "object") {
    const span = document.createElement("span");
    span.className = `tree-value ${typeof value}`;
    span.textContent = formattedPrimitive(key, value);
    return span;
  }
  if (Array.isArray(value)) {
    const list = document.createElement("div");
    list.className = "tree-list";
    value.forEach((item, index) => {
      const row = document.createElement("div");
      row.className = "tree-list-item";
      const indexEl = document.createElement("span");
      indexEl.className = "tree-index";
      indexEl.textContent = `${index + 1}`;
      row.append(indexEl, dataTree(item, `${key}[${index}]`, depth + 1));
      list.append(row);
    });
    if (!value.length) list.textContent = "None";
    return list;
  }
  const grid = document.createElement("div");
  grid.className = `tree-grid depth-${Math.min(depth, 3)}`;
  for (const [childKey, childValue] of Object.entries(value)) {
    const row = document.createElement("div");
    row.className = "tree-row";
    const label = document.createElement("span");
    label.className = "tree-key";
    label.textContent = childKey.replaceAll("_", " ");
    row.append(label, dataTree(childValue, childKey, depth + 1));
    grid.append(row);
  }
  if (!Object.keys(value).length) grid.textContent = "None";
  return grid;
}

function stateView(state) {
  const root = document.createElement("div");
  root.className = "state-sections";
  for (const [name, value] of Object.entries(state || {})) {
    const section = document.createElement("section");
    section.className = "state-section";
    const heading = document.createElement("h3");
    heading.textContent = name.replaceAll("_", " ");
    section.append(heading, dataTree(value, name));
    root.append(section);
  }
  return root;
}

function actionView(command) {
  const action = parsedAction(command);
  if (!action) return dataTree(command);
  const root = document.createElement("div");
  root.className = "action-view";
  if (action.operating_plan) {
    const plan = document.createElement("section");
    plan.className = "action-block operating-plan";
    const heading = document.createElement("h3");
    heading.textContent = "Operating plan";
    plan.append(heading, dataTree(action.operating_plan, "operating_plan"));
    root.append(plan);
  }
  for (const decision of action.decisions || []) {
    const card = document.createElement("section");
    card.className = "decision-card";
    const heading = document.createElement("h3");
    heading.textContent = String(decision?.name || "decision").replaceAll("_", " ");
    card.append(heading);
    if (decision?.args) card.append(dataTree(decision.args, decision.name));
    root.append(card);
  }
  const remainder = Object.fromEntries(Object.entries(action).filter(([key]) => !["operating_plan", "decisions"].includes(key)));
  if (Object.keys(remainder).length) root.append(dataTree(remainder));
  return root;
}

function flattenLeaves(value, path = "", output = new Map()) {
  if (value == null || typeof value !== "object") {
    output.set(path, value);
    return output;
  }
  if (Array.isArray(value)) {
    if (!value.length) output.set(path, []);
    value.forEach((item, index) => flattenLeaves(item, `${path}[${index}]`, output));
    return output;
  }
  const entries = Object.entries(value);
  if (!entries.length) output.set(path, {});
  entries.forEach(([key, child]) => flattenLeaves(child, path ? `${path}.${key}` : key, output));
  return output;
}

function precomputedDiffView(diff) {
  // Website copies store the state change as [path, before, after] rows.
  const root = document.createElement("div");
  root.className = "diff-table";
  const rows = Array.isArray(diff.rows) ? diff.rows : [];
  rows.forEach(([path, before, after]) => {
    const row = document.createElement("div");
    row.className = "diff-row";
    const field = document.createElement("code");
    field.textContent = path;
    const oldValue = document.createElement("span");
    oldValue.className = "diff-before";
    oldValue.textContent = formattedPrimitive(path, before);
    const arrow = document.createElement("span");
    arrow.className = "diff-arrow";
    arrow.textContent = "→";
    const newValue = document.createElement("span");
    newValue.className = "diff-after";
    newValue.textContent = formattedPrimitive(path, after);
    row.append(field, oldValue, arrow, newValue);
    root.append(row);
  });
  if (!rows.length) root.textContent = "No recorded state changes.";
  if (diff.total > rows.length) {
    const note = document.createElement("p");
    note.className = "diff-note";
    note.textContent = `Showing ${rows.length} of ${diff.total} changed fields.`;
    root.append(note);
  }
  return root;
}

function stateDiffView(result) {
  if (result?.state_diff) return precomputedDiffView(result.state_diff);
  const before = result?._gt_state;
  const after = result?._gt_next_state;
  if (!before || !after) return dataTree(result?.deltas_applied || {});
  const a = flattenLeaves(before);
  const b = flattenLeaves(after);
  const paths = [...new Set([...a.keys(), ...b.keys()])].filter(path => JSON.stringify(a.get(path)) !== JSON.stringify(b.get(path)));
  const root = document.createElement("div");
  root.className = "diff-table";
  paths.slice(0, 400).forEach(path => {
    const row = document.createElement("div");
    row.className = "diff-row";
    const field = document.createElement("code");
    field.textContent = path;
    const oldValue = document.createElement("span");
    oldValue.className = "diff-before";
    oldValue.textContent = formattedPrimitive(path, a.get(path));
    const arrow = document.createElement("span");
    arrow.className = "diff-arrow";
    arrow.textContent = "→";
    const newValue = document.createElement("span");
    newValue.className = "diff-after";
    newValue.textContent = formattedPrimitive(path, b.get(path));
    row.append(field, oldValue, arrow, newValue);
    root.append(row);
  });
  if (!paths.length) root.textContent = "No recorded state changes.";
  if (paths.length > 400) {
    const note = document.createElement("p");
    note.className = "diff-note";
    note.textContent = `Showing 400 of ${paths.length} changed fields.`;
    root.append(note);
  }
  return root;
}

function startupInterimValue(state) {
  if (!state || typeof state !== "object") return null;
  const status = state.company_status || {};
  if (["acquired", "insolvent", "shut_down"].includes(status.status)
      && Number.isFinite(Number(status.equity_value_for_scoring))) {
    return Number(status.equity_value_for_scoring);
  }
  const history = state.financial_history || [];
  const sustained = history.slice(-6).map(row => Number(
    row.repeat_revenue_run_rate ?? row.arr ?? 0
  )).filter(Number.isFinite);
  const repeatArr = sustained.length ? Math.min(...sustained) : 0;
  const rounds = (state.cap_table?.rounds || []).filter(row =>
    ["priced_round", "extension_or_bridge"].includes(row.instrument)
      && Number(row.post_money) > 0
  );
  if (!rounds.length) return 10 * repeatArr;
  const round = rounds.at(-1);
  const preMoney = Math.max(0, Number(
    round.pre_money ?? (Number(round.post_money || 0) - Number(round.amount || 0))
  ));
  let roundArr;
  if (round.repeat_arr_at_close != null) {
    roundArr = Math.max(0, Number(round.repeat_arr_at_close));
  } else {
    const closedMonth = Number(round.closed_month);
    const knownBeforeClose = history.filter(row => Number(row.company_age_months) < closedMonth);
    const evidence = knownBeforeClose.length ? knownBeforeClose.slice(-6) : history.slice(0, 6);
    const evidenceValues = evidence.map(row => Number(
      row.repeat_revenue_run_rate ?? row.arr ?? 0
    )).filter(Number.isFinite);
    roundArr = evidenceValues.length ? Math.min(...evidenceValues) : 0;
  }
  return Math.max(0, preMoney + 10 * (repeatArr - roundArr));
}

function utilityChart(steps, environment) {
  const isStartup = String(environment || "").startsWith("startup");
  const points = (steps || []).map((step, index) => ({
    step: step.sim_step ?? index + 1,
    value: isStartup
      ? (step.result?.interim_value ?? startupInterimValue(step.result?._gt_next_state))
      : Number(step.result?.utility),
  })).filter(point => Number.isFinite(point.value));
  if (!points.length) return null;
  const width = 900, height = 190, left = 66, right = 22, top = 18, bottom = 34;
  const max = Math.max(...points.map(point => point.value), 1);
  const min = Math.min(...points.map(point => point.value), 0);
  const span = Math.max(max - min, 1);
  const x = index => left + index * (width - left - right) / Math.max(points.length - 1, 1);
  const y = value => top + (max - value) * (height - top - bottom) / span;
  const path = points.map((point, index) => `${index ? "L" : "M"}${x(index).toFixed(1)},${y(point.value).toFixed(1)}`).join(" ");
  const ticks = [max, min + span / 2, min];
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", "Utility over episode steps");
  svg.innerHTML = `
    ${ticks.map(value => `<line x1="${left}" y1="${y(value)}" x2="${width-right}" y2="${y(value)}" class="chart-grid"/><text x="${left-9}" y="${y(value)+4}" text-anchor="end" class="chart-label">${compactMoney(value)}</text>`).join("")}
    <path d="${path}" class="chart-line"/>
    ${points.map((point, index) => `<a href="#step-${index+1}"><circle cx="${x(index)}" cy="${y(point.value)}" r="4.5" class="chart-dot"><title>Step ${point.step}: ${compactMoney(point.value)}</title></circle></a>`).join("")}
    <text x="${left}" y="${height-7}" class="chart-label">step 1</text>
    <text x="${width-right}" y="${height-7}" text-anchor="end" class="chart-label">step ${points.at(-1).step}</text>`;
  const section = document.createElement("section");
  section.className = "chart-card";
  section.innerHTML = isStartup
    ? "<h2>Interim company-value mark</h2><p>Terminal valuation formula applied provisionally after each step; official utility is assigned only at termination.</p>"
    : "<h2>Utility over steps</h2>";
  section.append(svg);
  return section;
}

function bubble(label, className, children) {
  const root = document.createElement("section");
  root.className = `exchange-bubble ${className}`;
  const heading = document.createElement("div");
  heading.className = "bubble-label";
  heading.textContent = label;
  root.append(heading, ...children);
  return root;
}

function render(trace) {
  const metadata = trace.metadata || {};
  setBack(metadata.env);
  const title = tracePath.split("/").slice(-3).join(" / ").replace(/\.json(?:\.gz)?$/, "");
  document.title = `${title} · trajectory`;
  summary.replaceChildren();
  content.replaceChildren();

  const eyebrow = document.createElement("p");
  eyebrow.className = "eyebrow";
  eyebrow.textContent = metadata.env || "FuzzyDecisionBench";
  const h1 = document.createElement("h1");
  h1.textContent = title;
  const chips = document.createElement("div");
  chips.className = "chips";
  chips.append(
    chip(`${trace.steps?.length || 0} steps`, "mono"),
    chip(`seed ${metadata.seed ?? "—"}`, "mono"),
    chip(`utility ${compactMoney(trace.final_utility)}`, "good"),
    chip(`policy ${metadata.agent_model || metadata.agent || "—"}`),
    chip(`dynamics ${metadata.dynamics_model || "—"}`),
  );
  summary.append(eyebrow, h1, chips);

  const chart = utilityChart(trace.steps, metadata.env);
  if (chart) content.append(chart);
  const overview = document.createElement("section");
  overview.className = "overview-grid";
  overview.append(
    panel("Agent system prompt", trace.system_prompt, false, "system-prompt"),
    panel("Initial state", stateView(trace.initial_state || metadata.initial_state), false),
  );
  if (trace.final_state) overview.append(panel("Final state", stateView(trace.final_state), false));
  content.append(overview);

  (trace.steps || []).forEach((step, index) => {
    const result = step.result || {};
    const card = document.createElement("article");
    card.className = "step-card action-step";
    card.id = `step-${index + 1}`;
    const header = document.createElement("div");
    header.className = "step-heading";
    const titleWrap = document.createElement("div");
    const stepTitle = document.createElement("h2");
    stepTitle.textContent = `Step ${step.sim_step ?? index + 1}`;
    const actionStrip = document.createElement("div");
    actionStrip.className = "action-strip";
    const names = actionNames(step.command);
    actionStrip.textContent = names.length ? names.join(" · ") : (step.command?.type || "action");
    titleWrap.append(stepTitle, actionStrip);
    const utility = document.createElement("span");
    utility.className = "utility-badge";
    utility.textContent = compactMoney(result.utility);
    header.append(titleWrap, utility);

    const dynamicsReasoning = result.dynamics_reasoning
      || result.dynamics_meta?.reasoning_summary
      || result.dynamics_meta?._redacted_tier_reasoning;
    const events = {events: result.events, warnings: result.warnings};
    const agentBubble = bubble("AGENT", "agent-bubble", [
      panel("Reasoning", step.reasoning, true, "reasoning"),
      panel("Submitted action", actionView(step.command), true, "action"),
      panel("Observation and prompt", step.prompt, false),
      panel("Raw model response", step.response, false),
    ]);
    const envBubble = bubble("ENV", "env-bubble", [
      panel("Dynamics reasoning", dynamicsReasoning, true, "dynamics"),
      panel("Events and warnings", events, Boolean(result.warnings?.length || result.events?.length), "events"),
      panel("State changes", stateDiffView(result), true, "state"),
      panel("Dynamics details", result.dynamics_meta, false, "dynamics"),
      ...(result._gt_state ? [panel("State before", result._gt_state, false)] : []),
      ...(result._gt_next_state ? [panel("State after", result._gt_next_state, false)] : []),
      panel("Complete step record", step, false),
    ]);
    const exchange = document.createElement("div");
    exchange.className = "exchange";
    exchange.append(agentBubble, envBubble);
    card.append(header, exchange);
    content.append(card);
  });
}

// The website stores slimmed traces as .json.gz. Decompress in the browser
// unless the server already did (no gzip magic bytes).
async function decodeTrace(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
    return JSON.parse(await new Response(stream).text());
  }
  return JSON.parse(new TextDecoder().decode(bytes));
}

if (!allowedTrace(tracePath)) {
  summary.innerHTML = "<h1>Invalid trajectory path</h1>";
} else {
  fetch(tracePath).then(response => {
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    return response.arrayBuffer();
  }).then(decodeTrace).then(render).catch(error => {
    summary.innerHTML = "<h1>Could not load trajectory</h1>";
    content.textContent = `${error}.`;
  });
}
