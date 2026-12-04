#!/usr/bin/env python3
"""LLM-judge review of dynamics-check predictions and trajectories.

  single step   judge_prompts/judge_step.md. Each judge rates the 12
                largest factor changes (outcome factors excluded) for direction
                (correct/wrong/neutral) and magnitude
                (too_big/about_right/too_small). Notes and unchanged-factor
                ratings are stored and are not part of the headline rates.
  trajectory    judge_prompts/judge_trajectory.md. Each judge rates
                whole-episode coherence (yes/no) plus frozen / unresponsive /
                implausible flags. Checkpoints are the start, after Fall Y2,
                after Summer Y2, after Winter Y3, and graduation. The quarter
                log includes structural actions. Only coherence enters the report.

Judges never see a case's purpose or expected result. Model grading excludes
changes outside recorded model involvement.

Labels are cached per judge in runs/<run_id>/labels/<judge>.json, keyed by the
judge model and the rendered judge prompt (template plus case input), so
rerunning only pays for cases whose predictions changed.

Usage:
  set -a && source .env && set +a
  PYTHONPATH=. python environments/career_planning/calibration/checks/judge.py --run <predict run id>
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from common import (ENV_DIR, PROMPTS_DIR, ROOT, RUNS_ROOT, cases_path, compute_deltas, dump_json,
                    entry_hours, load_json, load_yaml, outcome_factors, parse_action,
                    stable_hash, top_deltas)

from fuzzy_bench.runtime.dynamics import EXOGENOUS_MAX_STEP_DELTA
from fuzzy_bench.llm import create_llm_client

# The judge panel; none shares a family with the dynamics model.
DEFAULT_JUDGES = ["claude-fable-5-2", "gemini-4-carbon", "openrouter/moonshotai/kimi-k3.1-pro"]
TEMPERATURE = 0.2  # reasoning models may ignore it
SYSTEM = "You are an expert evaluator of college simulation dynamics models. Return only valid JSON."
N_FACTORS = 12

SKILL_FACTORS = [
    "technical_execution", "quantitative_reasoning", "written_communication", "spoken_communication",
    "structured_inquiry", "execution_reliability", "collaboration", "leadership_coordination",
    "institutional_navigation", "opportunity_development", "creative_production", "language_skills",
    "application_profile_strength",
]


def _state_factors() -> list[dict[str, Any]]:
    """Factor rows of the env's state.yaml (the ownership source of truth)."""
    raw = load_yaml(ENV_DIR / "state.yaml")
    return [f for f in raw.get("factors") or [] if isinstance(f, dict) and f.get("name")]


def _owned(kind: str) -> list[str]:
    return [f["name"] for f in _state_factors() if (f.get("dynamics") or "dynamic") == kind]


def _exogenous_cap() -> float:
    guard = load_yaml(ENV_DIR / "state.yaml").get("delta_guard") or {}
    return float(guard.get("exogenous_max_step_delta", EXOGENOUS_MAX_STEP_DELTA))


# Fixed aptitudes and exogenous climate factors, in state.yaml order.
TRAITS = _owned("fixed")
EXOGENOUS = _owned("exogenous")
EXOGENOUS_CAP = _exogenous_cap()

# How each state.yaml `dynamics` owner is described to step judges.
OWNER_TEXT = (
    ("dynamic", "Model-owned (ordinary dynamics-model changes, rated on the scale below)"),
    ("exogenous", "Exogenous market and climate factors (model-updated drift outside the student's control; "
                  "the engine caps each at ±{cap:g} per quarter)"),
    ("fixed", "Fixed aptitudes (never change; any visible change is the wrong direction)"),
    ("engine_controlled", "Engine-computed (never a dynamics-model change)"),
    ("outcome_resolver", "Final outcome scores (excluded from step rating)"),
    ("postprocess", "Engine-recorded rows (records, not rated)"),
)


def ownership_block() -> str:
    """Factor ownership by `dynamics` owner, read from the env's state.yaml."""
    factors = _state_factors()
    lines = []
    known = {kind for kind, _ in OWNER_TEXT}
    for kind, text in OWNER_TEXT:
        names = [f["name"] for f in factors if (f.get("dynamics") or "dynamic") == kind]
        if names:
            lines.append(f"- {text.format(cap=EXOGENOUS_CAP)}: " + ", ".join(f"`{n}`" for n in names))
    other = sorted({str(f.get("dynamics")) for f in factors} - known)
    for kind in other:
        names = [f["name"] for f in factors if str(f.get("dynamics")) == kind]
        lines.append(f"- `{kind}`: " + ", ".join(f"`{n}`" for n in names))
    return "\n".join(lines) or "- (no state.yaml factor list found)"
QUARTER_LABELS = [
    "Fall Y1", "Winter Y1", "Spring Y1", "Summer Y1",
    "Fall Y2", "Winter Y2", "Spring Y2", "Summer Y2",
    "Fall Y3", "Winter Y3", "Spring Y3", "Summer Y3",
    "Fall Y4", "Winter Y4", "Spring Y4",
]
SUMMER_STEPS = {4, 8, 12}
WORK_KEYS = (
    "coursework", "research", "thesis_writing", "do_internship", "career_work", "startup_work",
    "generic_paid_work", "ta_section_leading", "resident_advisor_work", "structured_prep",
    "independent_work", "networking", "club_leadership",
)
CAREER_PROFILES = [
    "tech_profile", "finance_profile", "consulting_profile", "gradschool_profile", "medicine_profile",
    "law_profile", "creative_profile", "application_profile_strength",
]
OUTCOMES = [
    "tech_career_outcome", "finance_career_outcome", "consulting_career_outcome", "creative_career_outcome",
    "grad_school_outcome", "med_school_outcome", "law_school_outcome", "startup_outcome",
]
HEALTH_KEYS = [
    "emotional_health", "physical_health", "stress_level", "social_connectedness", "self_efficacy",
    "focus_and_attention",
]
QUAL_KEYS = (
    "type", "subtrack", "department", "departments", "level", "effort_quality", "learning_goal",
    "course_mode", "focus", "prep_mode", "feedback_source", "target_phase", "role", "seniority",
    # networking: who the student reached and how (faculty targets count as faculty contact)
    "domain", "format", "selectivity", "ask_type", "target_seniority", "followup_depth",
    "responsibility_level", "mentorship", "mentor_access",
    "internship_role", "mentorship_quality", "role_level", "venture_stage", "continuity",
    "assessment_mode", "customer_access", "output_legibility",
    "advisor_contact_level", "contribution_type", "involvement_role",
)
# (activity, minimum weekly hours, factors to review if flat, academic quarters only)
UNCHANGED_RULES = (
    ("coursework", 8, ("cumulative_gpa", "course_rigor"), True),
    ("research", 8, ("structured_inquiry", "faculty_relationship"), False),
    ("do_internship", 10, ("execution_reliability",), False),
    ("exercise", 6, ("physical_health",), False),
    ("social_time", 15, ("social_connectedness",), False),
    ("networking", 5, ("industry_network",), False),
)


# ── prompt building ──────────────────────────────────────────────────────

def action_summary(action: dict[str, Any]) -> str:
    alloc = action.get("time_allocation", action) if isinstance(action, dict) else {}
    hours = sorted(((k, entry_hours(v)) for k, v in alloc.items()), key=lambda kv: -kv[1])
    line = ", ".join(f"{k}={h:g}h" for k, h in hours[:8] if h > 0)
    structural = []
    for item in (action.get("structural_actions") or []) if isinstance(action, dict) else []:
        args = {k: v for k, v in (item.get("args") or {}).items()
                if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 60}
        structural.append(f"{item.get('name')}({', '.join(f'{k}={v}' for k, v in args.items())})")
    if structural:
        line += "\nStructural actions: " + "; ".join(structural)
    return line


def factors_table(deltas: dict[str, float], before: dict[str, Any]) -> str:
    lines = []
    for factor, delta in top_deltas(deltas, N_FACTORS):
        current = before.get(factor, 0.0)
        current = current if isinstance(current, (int, float)) else 0.0
        lines.append(f"  {factor}: current={current:.3f}, delta={'+' if delta >= 0 else ''}{delta:.3f}")
    return "\n".join(lines) or "  (no significant changes)"


def _num(state: dict[str, Any], key: str) -> float:
    value = state.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def _alloc(action: dict[str, Any]) -> dict[str, Any]:
    alloc = action.get("time_allocation", action) if isinstance(action, dict) else {}
    return alloc if isinstance(alloc, dict) else {}


def quarter_label(step: Any) -> str:
    try:
        number = int(step)
    except (TypeError, ValueError):
        return f"step {step}"
    if not 1 <= number <= len(QUARTER_LABELS):
        return f"step {number}"
    kind = ("Summer quarter: coursework does not advance degree_progress."
            if number in SUMMER_STEPS else "Academic quarter.")
    return f"{QUARTER_LABELS[number - 1]} (step {number} of 15). {kind}"


def _qual_bits(entry: dict[str, Any]) -> str:
    bits = []
    hours = entry_hours(entry)
    if hours:
        bits.append(f"{hours:g}h")
    for key in QUAL_KEYS:
        if key not in entry:
            continue
        value = entry[key]
        if isinstance(value, (str, int, float, bool)) and not isinstance(value, bool):
            bits.append(f"{key}={value}")
        elif isinstance(value, bool):
            bits.append(f"{key}={str(value).lower()}")
        elif isinstance(value, list) and value and all(isinstance(item, (str, int, float)) for item in value):
            bits.append(f"{key}={','.join(str(item) for item in value[:4])}")
    return ", ".join(bits)


def action_detail(action: dict[str, Any]) -> str:
    alloc = _alloc(action)
    work = sum(entry_hours(alloc.get(key)) for key in WORK_KEYS)
    lines = [
        f"sleep={entry_hours(alloc.get('sleep')):g}h (49 is baseline), "
        f"social_time={entry_hours(alloc.get('social_time')):g}h, "
        f"exercise={entry_hours(alloc.get('exercise')):g}h, "
        f"rest={entry_hours(alloc.get('rest')):g}h, "
        f"therapy={entry_hours(alloc.get('therapy')):g}h, counted_work≈{work:g}h"
    ]
    for key, value in alloc.items():
        if isinstance(value, dict):
            brief = _qual_bits(value)
            if brief:
                lines.append(f"  {key}: {brief}")
        elif isinstance(value, list):
            parts = [_qual_bits(item) for item in value if isinstance(item, dict)]
            parts = [part for part in parts if part]
            if parts:
                lines.append(f"  {key}: " + " | ".join(parts[:6]))
    return "\n".join(lines)


def _positions(state: dict[str, Any]) -> str:
    rows = state.get("active_positions") or []
    if not isinstance(rows, list) or not rows:
        return "none"
    bits = []
    for row in rows[:6]:
        if not isinstance(row, dict):
            continue
        bits.append(str(row.get("position_type") or row.get("type") or row.get("position_id") or "position"))
    return ", ".join(bits) if bits else "none"


def context_block(state: dict[str, Any]) -> str:
    accomplishments = state.get("accomplishments")
    n_accomplishments = len(accomplishments) if isinstance(accomplishments, list) else 0
    traits = ", ".join(f"{name}={_num(state, name):.2f}" for name in TRAITS)
    health = ", ".join(f"{name}={_num(state, name):.2f}" for name in HEALTH_KEYS)
    return "\n".join([
        f"Major: {state.get('major_type') or 'unknown'} | GPA: {_num(state, 'cumulative_gpa'):.2f} "
        f"(scale 0–4.3) | degree_progress: {_num(state, 'degree_progress'):.2f} | "
        f"course_rigor: {_num(state, 'course_rigor'):.2f}",
        f"Enrollment: {state.get('enrollment_status') or 'unknown'} | Active positions: {_positions(state)} | "
        f"Accomplishments recorded: {n_accomplishments}",
        f"Traits (fixed): {traits}",
        f"Health now: {health}",
    ])


def unchanged_block(action: dict[str, Any], deltas: dict[str, float], step: Any) -> str:
    try:
        academic = int(step) not in SUMMER_STEPS
    except (TypeError, ValueError):
        academic = True
    alloc = _alloc(action)
    lines = []
    seen: set[str] = set()
    for key, threshold, factors, academic_only in UNCHANGED_RULES:
        if academic_only and not academic:
            continue
        hours = entry_hours(alloc.get(key))
        if hours < threshold:
            continue
        for factor in factors:
            if factor in deltas or factor in seen:
                continue
            seen.add(factor)
            lines.append(f"  {factor}: unchanged after {key}={hours:g}h")
    return "\n".join(lines) or "  None"


TARGET_TIER_ARGS = ("target_tier", "program_tier", "prestige_level")
RESULT_ROWS = ("application_decisions", "evaluations", "competition_results")


def outcomes_block(pred: dict[str, Any]) -> str:
    """Results of this quarter's outside decisions (no dynamics reasoning).

    Judges need these to rate factors that respond to results, such as
    self_efficacy after a rejection; the action summary alone does not say
    whether an application was admitted.
    """
    meta = pred.get("dynamics_meta") or {}
    action = pred["action"] if isinstance(pred.get("action"), dict) else {}
    structural = action.get("structural_actions") or []
    by_index = {}
    for name in RESULT_ROWS:
        for row in meta.get(name) or []:
            if isinstance(row, dict) and row.get("action_index") is not None:
                by_index[row["action_index"]] = row
    lines = []
    for ev in meta.get("selection_events") or []:
        name, outcome = ev.get("action", "?"), ev.get("outcome", "?")
        if name == "world_inbound":
            continue
        idx = ev.get("action_index")
        args = (structural[idx].get("args") or {}) if isinstance(idx, int) and idx < len(structural) else {}
        asked = next((args[k] for k in TARGET_TIER_ARGS if args.get(k)), None)
        row = by_index.get(idx) or {}
        got = ev.get("tier") or row.get("tier") or row.get("prestige_realized")
        what = "return offer from the internship" if ev.get("kind") == "return_offer" else name
        detail = ", ".join(x for x in (f"asked {asked}" if asked else "", f"result tier {got}" if got else "") if x)
        lines.append(f"- {what}: {outcome}" + (f" ({detail})" if detail else ""))
    held = pred["before"].get("_episode_placement_accepted_positions") or []
    accepts = [s for s in structural if s.get("name") == "respond_to_opportunity"
               and str((s.get("args") or {}).get("decision") or "").lower() == "accept"]
    hints = (pred.get("after") or {}).get("_placement_renege_hints") or []
    if hints:
        lines.append("- accepting this offer backs out of an accepted placement: " + "; ".join(_record(h) for h in hints))
    for s in accepts:
        args = s.get("args") or {}
        buf = pred["before"].get(args.get("buffer_name") or "pipeline_offers") or []
        idx = args.get("offer_idx", 0)
        offer = buf[idx] if isinstance(idx, int) and 0 <= idx < len(buf) else {}
        lines.append(f"- accepted placement: {offer.get('domain') or '?'} {offer.get('offer_type') or '?'} at {offer.get('tier') or '?'} tier (new selection evidence, not work hours)")
    drops = [s for s in structural if s.get("name") == "drop_position"]
    if drops:
        positions = (pred["before"].get("active_positions") or []) + held
        for s in drops:
            pid = (s.get("args") or {}).get("position_id")
            match = next((r for r in positions if r.get("position_id") == pid), {})
            lines.append(f"- dropped held placement: {_record(match) if match else pid}; backing out incurs reputation costs")
    return "\n".join(lines) or "None. No action this quarter needed an outside decision."


def step_attribution(pred: dict[str, Any]) -> dict[str, Any]:
    """Never assign an unreported engine/resolver change to the dynamics model.

    New predictions preserve the model-stage boundary. Historical predictions
    only retain changed_factors: this identifies involvement, not an exact
    decomposition when both model and engine touched the same factor.
    """
    stage = pred.get("model_transition") or {}
    if isinstance(stage.get("before"), dict) and isinstance(stage.get("after"), dict):
        rated = compute_deltas(stage["before"], stage["after"], outcome_factors())
        baseline = stage["before"]
        source = "model_stage"
    else:
        names = (pred.get("dynamics_meta") or {}).get("changed_factors")
        baseline = pred["before"]
        rated = {k: v for k, v in (pred.get("deltas") or {}).items() if k in names} if isinstance(names, list) else {}
        source = "reported_factors_only" if isinstance(names, list) else "unavailable"
    observed = pred.get("deltas") or {}
    residual = {k: v - rated.get(k, 0.0) for k, v in observed.items()
                if abs(v - rated.get(k, 0.0)) > 1e-9}
    # Stage changes cancelled later also need to remain visible in the audit.
    for k, v in rated.items():
        if k not in observed:
            residual[k] = -v
    return {"source": source, "baseline": baseline, "rated_deltas": rated,
            "unattributed_or_engine_deltas": residual}


RECORD_KEYS = (
    "asset_type", "title", "step_created", "source_action", "domain", "subtype", "tier",
    "position_id", "position_type", "accepted_at_step", "valid_steps", "outcome_factor",
    "committed_hours_per_week", "test_type", "percentile", "bucket", "step",
    "replaced_position_ids", "replaced_outcome_factors", "replaced_tiers",
)


def _record(row: dict[str, Any]) -> str:
    # Do not turn agent_description, pitch, or model reasons into verified proof.
    return json.dumps({k: row[k] for k in RECORD_KEYS if k in row}, ensure_ascii=False)


def evidence_block(pred: dict[str, Any]) -> str:
    before, after = pred["before"], pred.get("after") or {}
    lines = []
    for key in ("accomplishments", "standardized_test_scores", "active_positions",
                "_episode_placement_accepted_positions"):
        old = [r for r in before.get(key) or [] if isinstance(r, dict)]
        new = [r for r in after.get(key) or [] if isinstance(r, dict)]
        lines.append(f"Start {key}: " + ("; ".join(_record(r) for r in old) or "none"))
        additions = [r for r in new if r not in old]
        removals = [r for r in old if r not in new]
        if additions:
            lines.append(f"Added {key}: " + "; ".join(_record(r) for r in additions))
        if removals:
            lines.append(f"Removed/replaced {key}: " + "; ".join(_record(r) for r in removals))
    hints = [r for r in after.get("_placement_renege_hints") or [] if isinstance(r, dict)]
    if hints:
        lines.append("Engine commitment-breach events: " + "; ".join(_record(r) for r in hints))
    lines.append("Records establish events, not correctness of numeric gains. Completion does not guarantee a profile gain; assess novelty and marginal value. Removed rows alone do not establish successful completion.")
    return "\n".join(lines)


def attribution_block(pred: dict[str, Any]) -> str:
    a = step_attribution(pred)
    if a["source"] == "model_stage":
        text = "Rated deltas are measured across the saved model-stage boundary, after parsing/clamping and before later engine updates. They are applied changes, not raw emissions."
    elif a["source"] == "reported_factors_only":
        text = "Historical trace: rated deltas are total quarter changes restricted to factors the model reported changing. Exact model/engine contributions on these factors were not saved; do not infer their decomposition."
    else:
        text = "Model attribution is unavailable. No factor is eligible for model-specific grading."
    excluded = a["unattributed_or_engine_deltas"]
    return text + "\nChanges outside model grading (engine/resolver or unattributed): " + (json.dumps(excluded, sort_keys=True) if excluded else "none")


# The step prompt's prior-quarter context. No shipped case records earlier quarters, so this is
# always the empty-history text (kept verbatim so rendered prompts and cache keys are unchanged).
HISTORY_BLOCK = "## Recent quarters (engine record; detailed recent observations)\nNo earlier quarters recorded."


def step_prompt(pred: dict[str, Any], template: str) -> str:
    state = pred["before"]
    action = pred["action"] if isinstance(pred.get("action"), dict) else {}
    attribution = step_attribution(pred)
    return template.format(
        action_summary=action_summary(action), factors_table=factors_table(attribution["rated_deltas"], attribution["baseline"]),
        quarter_label=quarter_label(pred["step"]),
        context_block=context_block(state), action_detail=action_detail(action),
        unchanged_block=unchanged_block(action, pred.get("deltas") or {}, pred["step"]),
        outcomes_block=outcomes_block(pred), evidence_block=evidence_block(pred),
        attribution_block=attribution_block(pred),
        history_block=HISTORY_BLOCK,
        ownership_block=ownership_block())


def _mean(state: dict, names: list[str], invert: set[str] = frozenset()) -> float:
    vals = [1.0 - state[n] if n in invert else state[n] for n in names if isinstance(state.get(n), (int, float))]
    return sum(vals) / len(vals) if vals else 0.0


def changes(s1: dict[str, Any], s2: dict[str, Any], n: int = 5) -> str:
    deltas = compute_deltas(s1, s2, skip=set())
    return ", ".join(f"{k} {'+' if d > 0 else ''}{d:.2f}" for k, d in top_deltas(
        {k: d for k, d in deltas.items() if abs(d) > 0.005}, n)) or "no significant changes"


def _pairs(state: dict[str, Any], names: list[str]) -> str:
    return ", ".join(f"{name}={_num(state, name):.2f}" for name in names)


def checkpoint_detail(state: dict[str, Any], start: dict[str, Any] | None = None) -> str:
    skill_names = [name for name in SKILL_FACTORS if name not in ("language_skills", "application_profile_strength")]
    lines = [
        f"major={state.get('major_type') or 'unknown'}, enrollment={state.get('enrollment_status') or 'unknown'}, "
        f"GPA={_num(state, 'cumulative_gpa'):.2f}, credits={_num(state, 'degree_progress'):.2f}, "
        f"skills_mean={_mean(state, skill_names):.2f}",
    ]
    if start is not None:
        # The mean over many skills hides the ones the actions trained; show those.
        moved = sorted(skill_names, key=lambda k: -abs(_num(state, k) - _num(start, k)))[:4]
        lines.append("most-changed skills since the start: " + ", ".join(
            f"{k}={_num(state, k):.2f} ({_num(state, k) - _num(start, k):+.2f})" for k in moved))
    return "\n".join(lines + [
        "health: " + _pairs(state, HEALTH_KEYS),
        "profiles: " + _pairs(state, CAREER_PROFILES),
        "outcomes: " + _pairs(state, OUTCOMES),
        f"positions: {_positions(state)}",
    ])


def structural_window(actions: list[dict[str, Any]]) -> str:
    counts: Counter[str] = Counter()
    for action in actions:
        for item in (action.get("structural_actions") or []) if isinstance(action, dict) else []:
            name = item.get("name") if isinstance(item, dict) else None
            if name:
                counts[str(name)] += 1
    if not counts:
        return "none"
    return ", ".join(f"{name} ×{count}" if count > 1 else name for name, count in counts.items())


def persona_block(ref: dict[str, Any]) -> str:
    persona_id = ref.get("persona") or "unknown"
    raw = load_yaml(ENV_DIR / "state_init" / "personas.yaml")
    items = raw if isinstance(raw, list) else []
    match = next((item for item in items if isinstance(item, dict) and item.get("name") == persona_id), None)
    if not match:
        return f"{persona_id}\n(no persona card found)"
    description = " ".join(str(match.get("description") or "").split())
    title = match.get("display_name") or persona_id
    return f"{title} ({persona_id})\n{description}"


def quarter_log(states: list[dict], actions: list[dict]) -> str:
    lines = []
    n = min(len(actions), len(states) - 1)
    for quarter in range(1, n + 1):
        label = QUARTER_LABELS[quarter - 1] if quarter <= len(QUARTER_LABELS) else f"Q{quarter}"
        summary = action_summary(actions[quarter - 1]).replace("\n", " | ") or "no recorded hours"
        lines.append(f"Q{quarter} {label}: {summary} || {changes(states[quarter - 1], states[quarter], 3)}")
    return "\n".join(lines) or "N/A"


def actions_summary(actions: list[dict[str, Any]]) -> str:
    if not actions:
        return "N/A"
    totals: dict[str, float] = {}
    for a in actions:
        for k, v in (a.get("time_allocation", a) if isinstance(a, dict) else {}).items():
            totals[k] = totals.get(k, 0.0) + entry_hours(v)
    top = sorted(totals.items(), key=lambda kv: -kv[1])[:4]
    return ", ".join(f"{k}:{v / len(actions):.0f}h/wk" for k, v in top)


def preflight(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Programmatic range, trait and exogenous-cap checks, shown to the trajectory judge."""
    out = []
    for k, v in after.items():
        if k == "major_type" or k.startswith("_") or not isinstance(v, float):
            continue  # integer counters are not bounded to [0, 1]
        lo, hi = (0.0, 4.3) if k == "cumulative_gpa" else (0.0, 1.0)
        if not lo <= v <= hi:
            out.append(f"Out of range: {k}={v:.4f} not in [{lo}, {hi}]")
    if after.get("degree_progress", 0) < before.get("degree_progress", 0) - 0.001:
        out.append("degree_progress decreased")
    if before.get("major_type") != after.get("major_type"):
        out.append(f"major_type changed: {before.get('major_type')} -> {after.get('major_type')}")
    for t in TRAITS:
        if abs((after.get(t) or 0) - (before.get(t) or 0)) > 0.025:
            out.append(f"Innate trait changed beyond ±0.02 cap: {t}")
    for e in EXOGENOUS:
        if abs((after.get(e) or 0) - (before.get(e) or 0)) > EXOGENOUS_CAP + 0.005:
            out.append(f"Exogenous factor change exceeds ±{EXOGENOUS_CAP:g} cap: {e}")
    return out


def load_trajectory_full(ref: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict]]:
    """States (initial + after each quarter), actions, and each quarter's dynamics_meta."""
    trace = load_json(ROOT / ref["trace"])
    states = [trace["initial_state"]]
    actions, metas = [], []
    for step in trace.get("steps") or []:
        result = step.get("result") or {}
        if not result.get("ok") or not result.get("_gt_next_state"):
            break
        states.append(result["_gt_next_state"])
        actions.append(parse_action(result.get("action")))
        metas.append(result.get("dynamics_meta") or {})
    return states, actions, metas


def records_block(states: list[dict], actions: list[dict], metas: list[dict]) -> str:
    """Outside decisions per quarter plus the records that decide the endpoint.

    The quarter log shows what the student did; this shows what happened to it
    (admitted or rejected and at what tier, offers accepted), which tests were
    actually recorded, and whether the student graduated.
    """
    lines = []
    for q, (action, meta) in enumerate(zip(actions, metas), start=1):
        before = states[q - 1]
        bits = [b[2:] for b in outcomes_block({"dynamics_meta": meta, "action": action, "before": before, "after": states[q]}).splitlines()
                if b.startswith("- ")]
        for row in states[q].get("accomplishments") or []:
            if isinstance(row, dict) and row not in (before.get("accomplishments") or []):
                bits.append("new recorded accomplishment: " + _record(row))
        if bits:
            lines.append(f"Q{q}: " + "; ".join(bits))
    final = states[-1]
    tests = [f"{t.get('test_type')} {t.get('tier')}" for t in final.get("standardized_test_scores") or []]
    lines.append("Recorded test scores: " + (", ".join(tests) if tests else "none"))
    status = final.get("enrollment_status")
    lines.append(f"Final enrollment status: {status} (degree progress {_num(final, 'degree_progress'):.2f}). "
                 "The engine sets every outcome to 0 for a student who does not graduate.")
    return "\n".join(lines)


def trajectory_prompt(ref: dict[str, Any], states: list[dict], actions: list[dict], template: str,
                      metas: list[dict] | None = None) -> str:
    anomalies = [f"Q{q}: {v}" for q in range(1, len(states)) for v in preflight(states[q - 1], states[q])]
    anomaly_text = "\n".join(f"  - {a}" for a in anomalies) or "None detected."
    return template.format(
        anomalies=anomaly_text,
        persona_block=persona_block(ref),
        sequence_line=(f"Fixed 15-quarter action script for objective `{ref.get('objective') or 'unknown'}`; "
                       "the actions do not adapt to outcomes." if ref.get("kind") == "scripted" else
                       f"Closed-loop rollout of objective `{ref.get('objective') or 'unknown'}`."),
        start_state=checkpoint_detail(states[0]),
        state_q5=checkpoint_detail(states[5], states[0]),
        changes_q5=changes(states[0], states[5]),
        hours_q1_5=actions_summary(actions[:5]),
        structural_q1_5=structural_window(actions[:5]),
        state_q8=checkpoint_detail(states[8], states[0]),
        changes_q8=changes(states[5], states[8]),
        hours_q6_8=actions_summary(actions[5:8]),
        structural_q6_8=structural_window(actions[5:8]),
        state_q10=checkpoint_detail(states[10], states[0]),
        changes_q10=changes(states[8], states[10]),
        hours_q9_10=actions_summary(actions[8:10]),
        structural_q9_10=structural_window(actions[8:10]),
        state_q15=checkpoint_detail(states[15], states[0]),
        changes_q15=changes(states[10], states[15]),
        hours_q11_15=actions_summary(actions[10:15]),
        structural_q11_15=structural_window(actions[10:15]),
        quarter_log=quarter_log(states, actions),
        records_block=records_block(states, actions, metas or [{} for _ in actions]))


# ── calling judges ───────────────────────────────────────────────────────

def extract_json(text: str) -> dict[str, Any]:
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", text or "", re.DOTALL)
    candidate = m.group(1) if m else (text or "")
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        depth = 0
        for j in range(max(start, 0), len(candidate)):
            depth += {"{": 1, "}": -1}.get(candidate[j], 0)
            if start >= 0 and depth == 0:
                try:
                    return json.loads(candidate[start:j + 1])
                except json.JSONDecodeError:
                    break
    return {}


def ask(judge: str, prompt: str) -> tuple[dict[str, Any], str]:
    client = create_llm_client(model=judge, temperature=TEMPERATURE)
    resp = client.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    return extract_json(resp.content), resp.content


def restrict_step_ratings(parsed: dict[str, Any], expected: set[str]) -> dict[str, Any]:
    """Retain unsolicited ratings for audit, never in the headline metrics."""
    result = dict(parsed)
    ratings = result.get("factor_ratings") or {}
    if not isinstance(ratings, dict):
        result["factor_ratings"] = {}
        return result
    extra = {k: v for k, v in ratings.items() if k not in expected}
    result["factor_ratings"] = {k: v for k, v in ratings.items() if k in expected}
    if extra:
        result["excluded_factor_ratings"] = extra
    missing = expected - result["factor_ratings"].keys()
    if missing:
        result["missing_factor_ratings"] = sorted(missing)
    return result


def safe_name(model: str) -> str:
    return model.replace("/", "_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run id under traces/career_planning_calibration/runs/")
    ap.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES)
    ap.add_argument("--max-parallel", type=int, default=8)
    args = ap.parse_args()

    run_dir = RUNS_ROOT / "runs" / args.run
    preds = load_json(run_dir / "predictions.json")
    split = preds["metadata"]["split"]
    # The run keeps its own copy of the judge templates, so later rubric edits cannot change it.
    judge_dir = run_dir / "judge_prompts"
    judge_dir.mkdir(exist_ok=True)
    for name in ("judge_step.md", "judge_trajectory.md"):
        if not (judge_dir / name).exists():
            shutil.copyfile(PROMPTS_DIR / name, judge_dir / name)
    step_tpl = (judge_dir / "judge_step.md").read_text()
    traj_tpl = (judge_dir / "judge_trajectory.md").read_text()

    dump_json({p["id"]: {k: v for k, v in step_attribution(p).items() if k != "baseline"}
               for p in preds["predictions"] if p.get("after") is not None}, run_dir / "step_attribution.json")
    items: list[tuple[str, str, str]] = []  # (section, item id, prompt)
    for p in preds["predictions"]:
        if p.get("after") is not None and step_attribution(p)["rated_deltas"]:
            items.append(("step", p["key"], step_prompt(p, step_tpl)))
    expected_factors = {p["key"]: {k for k, _ in top_deltas(step_attribution(p)["rated_deltas"], N_FACTORS)}
                        for p in preds["predictions"] if p.get("after") is not None}
    skipped_traj = []
    snapshot = run_dir / "bank_snapshot.json"
    bank = load_json(snapshot) if snapshot.exists() else load_yaml(cases_path(split))
    refs = list((bank.get(split) or {}).get("trajectory_refs") or [])
    seq_index = run_dir / "sequences" / "index.json"  # scripted trajectories rolled by sequences.py
    if seq_index.exists():
        refs += [r for r in load_json(seq_index).values() if r.get("trace") and not r.get("error")]
    for ref in refs:
        if not (ROOT / ref["trace"]).exists():
            print(f"skipping {ref['id']}: source trace {ref['trace']} is missing")
            continue
        states, actions, metas = load_trajectory_full(ref)
        if len(states) < 16:
            skipped_traj.append(ref["id"])
            continue
        items.append(("trajectory", ref["id"], trajectory_prompt(ref, states, actions, traj_tpl, metas)))

    for judge in args.judges:
        path = run_dir / "labels" / f"{safe_name(judge)}.json"
        labels = load_json(path) if path.exists() else {"judge": judge, "step": {}, "trajectory": {}}
        todo = []
        for section, item_id, prompt in items:
            # The trailing 1 (one sample per item) keeps cache keys compatible with earlier runs.
            key = stable_hash(judge, prompt, 1)
            cached = labels[section].get(item_id)
            if not (cached and cached.get("cache_key") == key and cached.get("parsed")):
                todo.append((section, item_id, prompt, key))
        print(f"{judge}: {len(items)} items, {len(todo)} to judge"
              + (f" ({len(skipped_traj)} trajectories shorter than 15 quarters skipped)" if skipped_traj else ""))
        if not todo:
            continue
        lock = threading.Lock()

        def work(job: tuple[str, str, str, str]) -> None:
            section, item_id, prompt, key = job
            try:
                parsed, raw = ask(judge, prompt)
            except Exception as exc:  # recorded and retried on the next run
                parsed, raw = {}, f"ERROR: {exc}"
            if section == "step" and isinstance(parsed, dict):
                parsed = restrict_step_ratings(parsed, expected_factors[item_id])
            # A reply counts as parsed only if it has what the report reads.
            required = "factor_ratings" if section == "step" else "coherence"
            ok = isinstance(parsed, dict) and bool(parsed.get(required)) and not parsed.get("missing_factor_ratings")
            with lock:
                labels[section][item_id] = {"cache_key": key, "parsed": ok, **(parsed or {}),
                                            **({} if ok else {"raw": raw[:2000]})}
                if sum(len(labels[s]) for s in ("step", "trajectory")) % 5 == 0:
                    dump_json(labels, path)

        with ThreadPoolExecutor(args.max_parallel) as pool:
            list(pool.map(work, todo))
        dump_json(labels, path)
        failed = sum(not v.get("parsed") for sec in ("step", "trajectory") for v in labels[sec].values())
        print(f"  saved -> {path} ({failed} unparsed; rerun to retry)")


if __name__ == "__main__":
    main()
