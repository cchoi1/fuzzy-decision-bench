"use strict";

const labels = {
  career_planning: "Career planning",
  startup: "Startup strategy",
  nfl_head_coach: "NFL head coaching",
};
const startupCaseLabels = {
  research_lead_post_training: "Research lead, post-training",
  voice_infra_founders: "Voice infrastructure founders",
  district_science_program: "District science program",
  open_source_maintainer_enterprise: "Open-source maintainer, enterprise",
  commerce_platform_squeeze: "Commerce platform squeeze",
  simulation_founders: "Simulation founders",
};
const referenceLabels = {
  lower_bound_scripted: "Lower bound · scripted policy",
  "upper_bound_gpt-6-astra_3-agents_codex": "Upper bound · GPT-6 Astra + 3 Codex agents",
  upper_bound_privileged: "Upper bound · privileged search",
};
const environmentOrder = ["career_planning", "startup", "nfl_head_coach"];

const formatUtility = value => value == null || value === "" ? "—" : Number(value).toFixed(4);
const environmentName = env => labels[env] || String(env).replaceAll("_", " ");

function compareModels(a, b, roster) {
  const rank = model => {
    if (String(model).startsWith("lower_bound")) return -1;
    const index = roster.indexOf(model);
    if (index >= 0) return index;
    if (String(model).startsWith("upper_bound")) return roster.length + 1;
    return roster.length;
  };
  return rank(a) - rank(b) || String(a).localeCompare(String(b));
}

function traceLink(row, title) {
  const link = document.createElement("a");
  link.className = "trace-link";
  link.href = `viewer.html?trace=${encodeURIComponent(row.path)}`;
  const heading = document.createElement("strong");
  heading.textContent = title;
  const detail = document.createElement("small");
  detail.textContent = `seed ${row.seed ?? "—"} · ${row.steps} steps · utility ${formatUtility(row.utility)}`;
  link.append(heading, detail);
  return link;
}

function group(title, count, cards) {
  const section = document.createElement("section");
  section.className = "model-group";
  const heading = document.createElement("h2");
  const tally = document.createElement("span");
  tally.textContent = count;
  heading.append(document.createTextNode(title), tally);
  const grid = document.createElement("div");
  grid.className = "trace-grid";
  cards.forEach(card => grid.append(card));
  section.append(heading, grid);
  return section;
}

function renderByModel(root, rows, roster) {
  const models = [...new Set(rows.map(row => row.model))].sort((a, b) => compareModels(a, b, roster));
  models.forEach(model => {
    const modelRows = rows.filter(row => row.model === model);
    root.append(group(
      referenceLabels[model] || model,
      String(modelRows.length),
      modelRows.map(row => traceLink(row, row.case)),
    ));
  });
}

function renderByCase(root, rows, roster) {
  const present = [...new Set(rows.map(row => row.case))];
  const caseIds = [
    ...Object.keys(startupCaseLabels).filter(id => present.includes(id)),
    ...present.filter(id => !Object.hasOwn(startupCaseLabels, id)).sort(),
  ];
  caseIds.forEach(caseId => {
    const caseRows = rows
      .filter(row => row.case === caseId)
      .sort((a, b) => compareModels(a.model, b.model, roster));
    root.append(group(
      startupCaseLabels[caseId] || caseId,
      `${caseRows.length} trajectories`,
      caseRows.map(row => traceLink(row, referenceLabels[row.model] || row.model)),
    ));
  });
}

function render(environment, manifest) {
  const root = document.querySelector("#groups");
  root.replaceChildren();
  const rows = (manifest.trajectories || []).filter(row => row.environment === environment);
  const status = document.querySelector("#status");
  status.className = "status";
  const models = new Set(rows.map(row => row.model));
  status.textContent = `${environmentName(environment)} · ${rows.length} trajectories · ${models.size} models`;
  const roster = manifest.models || [];
  if (String(environment).startsWith("startup")) renderByCase(root, rows, roster);
  else renderByModel(root, rows, roster);
}

async function main() {
  const response = await fetch("manifest.json");
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  const manifest = await response.json();
  const present = [...new Set((manifest.trajectories || []).map(row => row.environment))];
  const environments = [
    ...environmentOrder.filter(env => present.includes(env)),
    ...present.filter(env => !environmentOrder.includes(env)).sort(),
  ];
  const status = document.querySelector("#status");
  if (!environments.length) {
    status.textContent = "No trajectories indexed. Run fuzzy-bench viz on a trajectory directory.";
    return;
  }
  const requested = new URLSearchParams(location.search).get("environment");
  const initial = environments.includes(requested) ? requested : environments[0];
  const filters = document.querySelector("#filters");
  environments.forEach(env => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = environmentName(env);
    button.className = env === initial ? "active" : "";
    button.addEventListener("click", () => {
      filters.querySelectorAll("button").forEach(other => other.classList.remove("active"));
      button.classList.add("active");
      history.replaceState(null, "", `?environment=${encodeURIComponent(env)}`);
      render(env, manifest);
    });
    filters.append(button);
  });
  render(initial, manifest);
}

main().catch(error => {
  document.querySelector("#status").textContent =
    `Could not load manifest: ${error}. Run fuzzy-bench viz from the repository root.`;
});
