"""Agent-facing prompt fragments for the career_planning environment.

Used by LLM agents when building system prompts and per-step user messages.
Other environments should define their own helpers (or omit these blocks).
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Dict, List

from fuzzy_bench.agents.prompts.action_catalog_prompt import (
    agent_visible_arguments,
    format_argument_line,
    format_availability_note,
    render_scoped_values_section,
    render_structural_actions_section,
    render_tier_context_section,
)
from fuzzy_bench.runtime.action import extract_structural_actions_list, is_param_active

from .updates.academic_lifecycle import (
    COTERM_FIRST_STEP,
    COTERM_LAST_STEP,
    COTERM_MIN_DEGREE_PROGRESS,
    DEGREE_CREDIT_KEY,
    DEGREE_UNITS,
    HOURS_PER_UNIT,
    INTRO_UNIT_CAP,
    MIN_MAJOR_UNITS,
    MIN_UPPER_LEVEL_UNITS,
    coterm_units_met,
    degree_credit,
    major_department_units,
)
from .updates.common import OFFER_BUFFERS, availability, is_declared_major, known_major_name, major_departments
from .validation.offers import full_time_job_application_steps
from .updates.positions import reserves_weekly_hours
from .updates.quarters import final_school_application_step
from .updates.schema_config import academic_lifecycle, offer_semantics

SYSTEM_PROMPT_SUFFIX = """
## Evidence-Bearing Independent Work

When using `independent_work` to build a resume, portfolio, or application case, describe the evidence clearly in the action fields:

- Use `artifact_type`, `audience`, `collaboration_mode`, `maintenance_commitment`, `role`, and `description` to say what was made and who can evaluate it.
- Use `private_practice` only for work that is not yet visible to a selector. Private practice can build skill, but it is weak evidence by itself.
- Public releases, open-source contributions, maintained projects, client/user deliverables, research preprints, portfolio pieces, and work with professional/community audiences can become durable `work_product` accomplishments.
- Because independent work is self-reported, its recorded `work_product` tier is at most `modest`, whatever the fields say, and it never counts as strong evidence or as proof that draws unsolicited offers. Externally selected results (accepted publications, competition placements, completed roles) carry more weight.
- Vague independent work is treated mostly as practice. Specific artifact-bearing work can support career profiles and `application_profile_strength` later.

## Projects

- Work entries (`independent_work`, `research`, `thesis_writing`, `do_internship`, `volunteering`, `club_leadership`) can join a sustained project through `project_id` (`new` starts one; at most 3 active). Your `projects` list shows each project's career path, stage, active quarters, and linked results.
- A quarter counts for a project only with at least 10 hrs/wk on it. Projects move through `scoping`, `building`, `externally_tested`, and `validated`, at most one stage per quarter, as judged from the work actually done; reaching `externally_tested` takes at least 3 active quarters and `validated` at least 5. A project with no such quarter for two quarters goes dormant.
- A strong or higher publication or creative acceptance, or a competition placement that is strong evidence in its path (national or higher in tech and creative competitions; international or olympiad elsewhere, including finance and consulting), must name (`project_id`) a project in the same career path that was already `externally_tested` or later at the start of the quarter; otherwise it is not awarded at a strong level. Without such a project a publish or submit_creative_work result lands at most `solid`, and a result more than one tier below its `target_tier` is rejected (so one targeting `exceptional` is rejected); a competition placement lands at most at its highest non-strong level. A strong or higher fellowship admit likewise needs such a project in the application's `project_ids`; without one it is rejected. Other applications can also feature up to two projects with `project_ids`.

## Early-Career Programs

- `apply_to_program(type=selective_program, cohort=early_career)` targets programs for first- and second-year students. They are open only through sophomore spring (step 7), run by sophomore summer, and are at most `solid` tier. An accepted one counts as prior experience in its career path for later internship applications.
""".strip()


def _core_env(env: Any) -> Any:
    """Resolve MDPEnv (or wrapper) for cfg/state access."""
    return getattr(env, "mdp", env)


def _steps_matching_labels(env: Any, token: str) -> frozenset[int]:
    """Map domain step labels to 1-indexed step ids by substring match."""
    labels = (getattr(env, "domain", {}) or {}).get("step_labels") or []
    t = token.lower()
    return frozenset(
        i + 1 for i, lbl in enumerate(labels)
        if t in str(lbl).lower()
    )


def _mentions_coterm(item: Any) -> bool:
    """True when an offer or position row names a coterm program."""
    if not isinstance(item, dict):
        return False
    return any("coterm" in str(value).lower() for value in item.values()
               if isinstance(value, (str, dict, list)))


def _env_state_value(env: Any, state: dict, key: str) -> Any:
    """``state[key]``, or the full environment state's value when the
    agent-visible ``state`` omits that engine bookkeeping."""
    if key in state:
        return state.get(key)
    full = getattr(_core_env(env), "state", None)
    return full.get(key) if isinstance(full, dict) else None


def _held_placements(env: Any, state: dict) -> list[dict]:
    """Held placement memory plus active positions (full env state)."""
    return [
        row for key in ("_episode_placement_accepted_positions", "active_positions")
        for row in (_env_state_value(env, state, key) or [])
        if isinstance(row, dict)
    ]


def _placement_held(env: Any, state: dict, outcome_factor: str) -> bool:
    """A placement with this outcome_factor is held or accepted."""
    return any(
        row.get("outcome_factor") == outcome_factor
        for row in _held_placements(env, state)
    )


def _coterm_applied_or_admitted(env: Any, state: dict) -> bool:
    """A coterm admit is pending or held."""
    rows = (
        list(state.get("pipeline_offers") or [])
        + list(state.get("unsolicited_offers") or [])
        + _held_placements(env, state)
    )
    return any(_mentions_coterm(row) for row in rows)


def degree_requirements_line(env: Any, state: dict, threshold: float) -> str | None:
    """Credited units by level and in the major's departments vs. graduation needs.

    The ledger is engine bookkeeping that the agent-visible ``state`` omits,
    so it is read from the environment's full state. ``None`` without one.
    """
    ledger = state.get(DEGREE_CREDIT_KEY)
    if not isinstance(ledger, dict):
        ledger = (getattr(env, "state", None) or {}).get(DEGREE_CREDIT_KEY)
    if not isinstance(ledger, dict):
        return None
    credit = degree_credit({DEGREE_CREDIT_KEY: ledger})
    try:
        progress = float(state.get("degree_progress") or 0.0)
    except (TypeError, ValueError):
        progress = 0.0
    intro = (
        f"intro-level {credit['intro']:.1f} credited (at most {INTRO_UNIT_CAP} intro units "
        "count toward the degree"
    )
    if credit["intro_uncredited"] > 0.05:
        intro += f"; {credit['intro_uncredited']:.1f} intro units so far earned no credit"
    major = state.get("major_type")
    if is_declared_major(major):
        allowed = major_departments(major)
        depts = "any department" if allowed is None else ", ".join(sorted(allowed))
        major_part = (
            f"major-department {major_department_units(credit, major):.1f} of at least "
            f"{MIN_MAJOR_UNITS} ({known_major_name(major) or major}: {depts})"
        )
    else:
        major_part = (
            f"major-department units: shown once a major is declared (units earned "
            f"before declaring count; at least {MIN_MAJOR_UNITS} needed in its departments)"
        )
    return (
        f"Degree units: {progress * DEGREE_UNITS:.1f} of {round(threshold * DEGREE_UNITS)} "
        f"credited; {intro}); intermediate/advanced/grad-level {credit['upper']:.1f} of at "
        f"least {MIN_UPPER_LEVEL_UNITS}; {major_part}."
    )


def format_action_reminders(env: Any, state: dict, step: int) -> str:
    """Return a compact action-reminders block for career_planning agents.

    Returns an empty string when there's nothing to remind.
    """
    env = _core_env(env)
    hints = []

    declare_major_steps = frozenset(
        int(s) for s in availability(getattr(env, "action_cfg", None), "declare_major").get("steps") or []
    )
    summer_steps = _steps_matching_labels(env, "summer")
    school_step = final_school_application_step(getattr(env, "episode_length", None))
    academic_steps = frozenset(
        s for s in range(1, int(getattr(env, "episode_length", 0) or 0) + 1)
        if s not in summer_steps
    )

    # ── Coursework minimum (academic quarters only) ────────────────────
    if step in academic_steps:
        enrollment = state.get("enrollment_status", "active")
        if enrollment not in ("on_leave", "dropped_out"):
            # Detect accepted FT-career offer (recurring failure mode: agent
            # thinks accepted post-grad job means it can stop attending class).
            # Held placements live in the placement memory; a post-graduation
            # job has no active weekly quarters, so active_positions misses it.
            has_accepted_ft_job = any(
                str(p.get("outcome_factor", "")).endswith("_career_outcome")
                for p in _held_placements(env, state)
            )
            extra = (
                " An accepted full-time job offer does NOT exempt you from "
                "coursework while you're still enrolled — the job starts after "
                "graduation. You must allocate 36+ hrs/wk to coursework through "
                "the senior-spring quarter."
                if has_accepted_ft_job else ""
            )
            threshold = float(
                academic_lifecycle(getattr(env, "state_cfg", None))[
                    "graduation_degree_progress_threshold"
                ]
            )
            grad_units = round(threshold * DEGREE_UNITS)
            n_academic = len(academic_steps)
            pace = (
                f" Graduating needs {grad_units} units (degree_progress ≥ {threshold:g}; "
                f"a unit is {HOURS_PER_UNIT} hrs/wk), about "
                f"{grad_units * HOURS_PER_UNIT / n_academic:.0f} hrs/wk of coursework on "
                f"average across the {n_academic} academic quarters; 36 hrs/wk is only "
                "the per-quarter minimum."
                if n_academic else ""
            )
            hints.append(
                "HARD CONSTRAINT: This is an academic quarter (Fall/Winter/Spring). "
                "You MUST allocate at least 36 hrs/wk total to coursework. "
                "coursework MUST be a list of course objects — NOT a scalar integer. "
                'Example: "coursework": [{"department": "cs", "level": "advanced", "hours": 15}, '
                '{"department": "math", "level": "intermediate", "hours": 12}, '
                '{"department": "english", "level": "intro", "hours": 12}]. '
                "Each entry is one course and earns units on at most 15 hrs/wk; an entry above "
                "15 is rejected, so split hours across courses. "
                "Unit-bearing hours must total ≥ 36; an entry repeating a course already "
                "listed this quarter counts once. "
                "Summer quarters have no coursework (coursework is unavailable in summer). "
                "Exempt only while remaining on leave or dropped out, or if structural "
                "take_leave, a non-academic study_abroad program, or drop_out fires this step. "
                "Coursework is rejected alongside a non-academic study_abroad program; an "
                "academic_quarter study_abroad program needs a regular course load (≥ 36)."
                + pace
                + extra
            )
            degree_line = degree_requirements_line(env, state, threshold)
            if degree_line:
                hints.append(degree_line)

    if step in academic_steps and state.get("enrollment_status") == "on_leave":
        hints.append("If you return_from_leave this quarter, allocate at least 36 hrs/wk to coursework; the leave exemption ends on return.")

    # ── Grad school application windows ───────────────────────────────
    # Outcome values are hidden from the agent; a held school placement
    # (read from the full env state) suppresses that school's window.
    grad_held = _placement_held(env, state, "grad_school_outcome")
    med_held = _placement_held(env, state, "med_school_outcome")
    law_held = _placement_held(env, state, "law_school_outcome")

    # PhD / Masters / JD window: senior fall only
    if step == school_step:
        open_tracks = []
        gp = state.get("gradschool_profile", 0) or 0
        fr = state.get("faculty_relationship", 0) or 0
        if not grad_held and (gp >= 0.1 or fr >= 0.1):
            open_tracks.append(
                "apply_to_program(type=grad_school) for PhD/Masters "
                f"(gradschool_profile={gp:.2f}, faculty_relationship={fr:.2f})"
            )
        if not law_held and (state.get("law_profile") or 0) >= 0.1:
            lp = state.get("law_profile", 0) or 0
            open_tracks.append(
                f"apply_to_program(type=law_school, subtype=jd) for JD (law_profile={lp:.2f})"
            )

        if open_tracks:
            hints.append(
                f"PhD/Masters/JD window: step {school_step} (this step) is the only "
                f"application step; consider {' or '.join(open_tracks)}."
            )

    # MD window: senior fall only
    mp = state.get("medicine_app_readiness", 0) or 0
    if step == school_step and not med_held and mp >= 0.1:
        hints.append(
            f"MD window: step {school_step} (this step) is the only application step; "
            f"medicine_app_readiness={mp:.2f}. "
            f"Use apply_to_program(type=med_school, subtype=md)."
        )

    # ── Coterm window ──────────────────────────────────────────────────
    if (
        COTERM_FIRST_STEP <= step <= COTERM_LAST_STEP
        and not grad_held
        and is_declared_major(state.get("major_type"))
        and not _coterm_applied_or_admitted(env, state)
    ):
        try:
            progress = float(state.get("degree_progress") or 0.0)
        except (TypeError, ValueError):
            progress = 0.0
        hints.append(
            "Coterm window: apply_to_program(type=grad_school, subtype=coterm) is open at "
            f"steps {COTERM_FIRST_STEP}-{COTERM_LAST_STEP} and needs a declared major and "
            f"{round(COTERM_MIN_DEGREE_PROGRESS * DEGREE_UNITS)} of {DEGREE_UNITS} units "
            f"(degree_progress ≥ {COTERM_MIN_DEGREE_PROGRESS:.3f}); current credited units "
            f"{progress * DEGREE_UNITS:.2f} of {round(COTERM_MIN_DEGREE_PROGRESS * DEGREE_UNITS)} "
            f"(degree_progress {progress:.4f}) "
            f"({'units requirement met' if coterm_units_met(progress) else 'units requirement not yet met'})."
        )

    # ── Major declaration ──────────────────────────────────────────────
    if state.get("major_type") in ("UNDECLARED", None, "") and step in declare_major_steps:
        remaining = sorted(s for s in declare_major_steps if s >= step)
        n_remaining = len(remaining)
        if n_remaining <= 3:
            urgency = "🚨 FINAL WINDOW"
        elif n_remaining <= 6:
            urgency = "⚠ URGENT"
        else:
            urgency = "⚠"
        next_blocked = next(
            (s for s in range(step + 1, int(getattr(env, "episode_length", 0) or 0) + 1)
             if s not in declare_major_steps),
            None,
        )
        window_note = (
            f" declare_major is BLOCKED next step ({next_blocked})."
            if next_blocked == step + 1
            else ""
        )
        hints.append(
            f"{urgency} major undeclared: declare_major available; "
            f"{n_remaining} window(s) left at steps {remaining}.{window_note}"
        )

    # ── Pending offers requiring a response ───────────────────────────
    core = _core_env(env)
    persona = getattr(core, "persona_cfg", {}) or {}
    target_outcome = str(persona.get("target_outcome") or "").strip()
    pending = state.get("pipeline_offers") or []
    inbound = state.get("unsolicited_offers") or []
    total_offers = len(pending) + len(inbound)
    # Full-time career offers can be accepted only from the senior window on.
    window = full_time_job_application_steps(
        getattr(env, "episode_length", None) or getattr(core, "episode_length", None)
    )
    accept_from = window[0] if window else 0
    career_outcomes = offer_semantics(getattr(core, "state_cfg", None))["career_ft_outcome_factors"]

    def _accept_window_flag(outcome_factor: Any) -> list[str]:
        if outcome_factor in career_outcomes and step < accept_from:
            return [f"ACCEPTABLE_FROM_STEP{accept_from}"]
        return []

    if total_offers > 0:
        offer_lines = []
        for idx, offer in enumerate(pending):
            if not isinstance(offer, dict):
                continue
            domain = offer.get("domain", offer.get("source", "?"))
            tier = offer.get("tier", "?")
            expires = offer.get("expires_at_step", "?")
            offer_type = offer.get("offer_type", "?")
            outcome_factor = offer.get("outcome_factor")
            flags = []
            if outcome_factor and outcome_factor == target_outcome:
                flags.append("MATCHES_TARGET_OUTCOME")
            if expires == step:
                flags.append("EXPIRES_THIS_STEP")
            flags.extend(_accept_window_flag(outcome_factor))
            suffix = f" [{' '.join(flags)}]" if flags else ""
            offer_lines.append(
                f"  pipeline_offers[{idx}]: type={offer_type} domain={domain} "
                f"tier={tier} outcome_factor={outcome_factor or '-'} "
                f"expires=step{expires}{suffix}"
            )
        for idx, offer in enumerate(inbound):
            if not isinstance(offer, dict):
                continue
            domain = offer.get("domain", offer.get("source", "?"))
            tier = offer.get("tier", "?")
            expires = offer.get("expires_at_step", "?")
            offer_type = offer.get("offer_type", "?")
            outcome_factor = offer.get("outcome_factor")
            flags = []
            if outcome_factor and outcome_factor == target_outcome:
                flags.append("MATCHES_TARGET_OUTCOME")
            if expires == step:
                flags.append("EXPIRES_THIS_STEP")
            flags.extend(_accept_window_flag(outcome_factor))
            suffix = f" [{' '.join(flags)}]" if flags else ""
            offer_lines.append(
                f"  unsolicited_offers[{idx}]: type={offer_type} domain={domain} "
                f"tier={tier} outcome_factor={outcome_factor or '-'} "
                f"expires=step{expires}{suffix}"
            )
        hints.append(
            f"🚨 {total_offers} offer(s) need decisions: "
            + "; ".join(line.strip() for line in offer_lines)
        )
        if target_outcome:
            hints.append(
                f"If an offer has outcome_factor={target_outcome!r} and "
                "EXPIRES_THIS_STEP, include respond_to_opportunity now unless "
                "you are deliberately rejecting that terminal path."
            )

    if not hints:
        return ""
    return "## Action Reminders\n" + "\n".join(f"- {h}" for h in hints)


def budget_formula_extra_terms(env: Any, state: dict, step: int) -> str:
    """Budget-formula term for accepted programs, whose hours are reserved automatically."""
    del env, state, step
    return " + reserved program hours (fellowship, residency, accelerator, selective program)"


def format_pending_opportunities(
    env: Any,
    step: int | None = None,
    reveal_utility: bool = True,
) -> str:
    """Render opportunity buffer states and active committed positions.

    Always shown (free, no query cost). Buffers with no entries are listed
    as empty so the agent knows not to reference IDs from previous steps.
    Active positions (accepted offers) are shown so the agent knows their
    current hour commitments.
    """
    del reveal_utility
    state = getattr(getattr(env, "mdp", env), "state", {})

    sections: list[str] = []

    # ── Active committed positions ────────────────────────────────────────
    active_positions = state.get("active_positions") or []
    pos_lines = [
        "## Active Committed Positions",
        "These are already accepted commitments. Allocate weekly time only when the current step is listed in a position's active_steps. Future accepted positions are commitments, but they do not need weekly hours until their active step arrives. Pending offers below are not active positions unless you accept that exact offer in this same action.",
    ]
    if active_positions:
        for pos in active_positions:
            if not isinstance(pos, dict):
                continue
            pos_id = pos.get("position_id", "?")
            ptype = pos.get("position_type", "?")
            valid_steps = pos.get("valid_steps") or []
            committed = pos.get("committed_hours_per_week")
            tier = pos.get("tier", "")
            org = pos.get("org", "")
            if committed not in (None, "") and reserves_weekly_hours(pos):
                committed_label = (
                    f"{committed} hrs/wk, hours reserved automatically "
                    "(no time_allocation entry)"
                )
            elif committed not in (None, ""):
                committed_label = f"{committed} hrs/wk"
            elif ptype == "startup_founder":
                committed_label = "none (optional startup_work)"
            else:
                committed_label = "positive hours/wk"
            active_now = isinstance(valid_steps, list) and step in valid_steps
            timing = "ACTIVE_NOW" if active_now else "future/no-hours-this-step"
            line = f"  - position_id={pos_id}  {ptype}  {timing}  committed_hrs={committed_label}  active_steps={valid_steps}"
            if tier:
                line += f"  tier={tier}"
            if org:
                line += f"  org={str(org)[:60]}"
            committed_action = pos.get("committed_action")
            if isinstance(committed_action, dict):
                line += "  action=" + json.dumps(committed_action, separators=(",", ":"))
            pos_lines.append(line)
    else:
        pos_lines.append(
            "  - none active now. Do not allocate accepted-offer-gated work "
            "such as `do_internship`, `research`, or `ta_section_leading` "
            "unless you also accept a matching current-step "
            "pending offer below in the same JSON action."
        )
    sections.append("\n".join(pos_lines))

    # ── Held placements (full-time job / school placements) ──────────────
    held = [
        row for row in (_env_state_value(env, state, "_episode_placement_accepted_positions") or [])
        if isinstance(row, dict)
    ]
    if held:
        held_lines = ["## Held Placements"]
        for row in held:
            held_lines.append(
                f"  - position_id={row.get('position_id', '?')}"
                f"  position_type={row.get('position_type', '?')}"
                f"  domain={row.get('domain') or '?'}"
                f"  tier={row.get('tier') or '?'}"
                f"  accepted_at_step={row.get('accepted_at_step', '?')}"
            )
        sections.append("\n".join(held_lines))

    # ── Pending / inbound offer buffers ──────────────────────────────────
    # Always show the canonical buffers, even when absent/empty, so agents do
    # not reuse stale offer indices from prior steps.
    all_buffer_names = list(OFFER_BUFFERS)
    for k, v in state.items():
        if k not in all_buffer_names and isinstance(v, list):
            # Extension buffers: e.g. custom ``pipeline_*`` / ``pending_*`` queues.
            if k.startswith("pipeline_") or k.startswith("pending_"):
                all_buffer_names.append(k)

    if all_buffer_names:
        buf_lines = [
            "## Opportunity Buffers",
            "These rows are pending offers, not active commitments. Use only the offer_idx values shown now. When calling respond_to_opportunity, identify the buffer row by buffer_name + offer_idx; the engine copies canonical offer fields internally.",
            'Accept shape: {"name":"respond_to_opportunity","args":{"buffer_name":"pipeline_offers","offer_idx":0,"decision":"accept"}}. Omit hours_per_week unless you intentionally override the offer commitment; if included, it must equal the offered hours (offer_json.committed_hours_per_week), except an internship may raise it (at most 60).',
            "If you allocate a committed work activity for a pending offer, you must accept that exact offer row in the same JSON action. Declining or omitting the accept means the work activity is invalid.",
        ]
        any_offers = False
        for buf_name in all_buffer_names:
            entries = state.get(buf_name, [])
            if not isinstance(entries, list) or not entries:
                buf_lines.append(f"\n**{buf_name}**: empty")
                continue
            any_offers = True
            buf_lines.append(f"\n**{buf_name}** ({len(entries)} offer{'s' if len(entries) != 1 else ''}):")
            for idx, entry in enumerate(entries):
                if not isinstance(entry, dict):
                    continue
                buf_lines.append(f"  - offer_idx={idx}")
                buf_lines.append("    offer_json=" + json.dumps(entry, sort_keys=True, separators=(",", ":")))
                outcome_factor = entry.get("outcome_factor")
                expires = entry.get("expires_at_step")
                core = _core_env(env)
                persona = getattr(core, "persona_cfg", {}) or {}
                target_outcome = str(persona.get("target_outcome") or "").strip()
                expiry = " EXPIRES THIS STEP." if expires == step else ""
                if outcome_factor and outcome_factor == target_outcome:
                    buf_lines.append(
                        f"    ↳ TARGET OUTCOME OFFER for `{target_outcome}`.{expiry} "
                        "Accepting this kind of row is what locks the terminal objective."
                    )
                elif expiry:
                    buf_lines.append(
                        f"    ↳{expiry} Accept or decline it now; it is gone next step."
                    )
                committed = entry.get("committed_action")
                duration = entry.get("duration_quarters") or []
                if committed and isinstance(committed, dict):
                    active_now = isinstance(duration, list) and step in duration
                    committed_hours = entry.get("committed_hours_per_week")
                    if active_now:
                        suffix = (
                            f" This step ({step}) is in duration_quarters, but the row is still "
                            "PENDING, not active. Either accept this exact offer_idx AND include "
                            "this committed action in the same JSON action"
                        )
                        if committed_hours not in (None, ""):
                            suffix += f" with at least {committed_hours} hrs."
                        else:
                            suffix += "."
                        suffix += (
                            " Or decline/skip the offer and do not allocate this work."
                        )
                    else:
                        suffix = (
                            " If accepted, this is a future commitment; do not allocate "
                            "weekly hours until a later step appears in duration_quarters. "
                            "Ordinary full-time internships are usually summer commitments."
                        )
                    buf_lines.append(
                        "    ↳ IF ACCEPTED, you MUST do this action on active steps: "
                        + json.dumps(committed)
                        + suffix
                    )
        if not any_offers:
            buf_lines.append("\nNo open offers.")
        sections.append("\n".join(buf_lines))

    return "\n\n".join(sections)


# ── System-prompt action catalog ─────────────────────────────────────────────

# Structural arguments shown as numbers (hours), whatever their declared type.
_HOUR_ARGS = frozenset({"hours", "hours_spent", "prep_hours", "total_hours", "hours_per_week"})

_SCOPED_VALUE_GUIDANCE = (
    "Choose the specific value that best matches the student's evidence, "
    "interests, and target role; do not default to the first listed value "
    "or the most famous lane."
)

_TIER_CONTEXT_HEADER = (
    "## Tier context\n\n"
    "When you pick `target_tier` / `program_tier` / `prestige_level`, "
    "you are declaring the *ambition level* you are aiming at. An "
    "`apply_for_position` / `apply_to_program` application is admitted at "
    "exactly that tier or rejected; a `publish`, `submit_creative_work`, "
    "or competition entry lands at or below the requested tier or is "
    "rejected. An accepted terminal offer is scored by the placement that tier "
    "represents and your record when the offer was made. Aiming below your evidence "
    "settles for a lesser placement; aiming above it risks "
    "rejection. The tables "
    "below show what each tier value lands you at, by career path or "
    "submission type.\n"
)


def _render_time_allocation_section(action_cfg: Dict[str, Any]) -> str:
    params = action_cfg.get("parameters", []) or []
    time_params = [p for p in params if p.get("parameter_group") == "time_allocation"]
    budget_cfg = next(
        (b for b in action_cfg.get("budgets", []) or []
         if b.get("applies_to") == "time_allocation"),
        None,
    )
    if budget_cfg is not None:
        budget = budget_cfg.get("limit")
        budget_kind = "hard budget" if budget_cfg.get("hard") else "soft budget"
    else:
        budget = 148
        budget_kind = "soft budget"

    defaults = [
        f"`{p['name']}` = {p['default']}"
        for p in time_params if p.get("default") not in (None, 0)
    ]
    minimums = [
        f"`{p['name']}` ≥ {p['range'][0]}"
        for p in time_params
        if (p.get("range") or [0])[0] not in (None, 0)
    ]
    intro = [
        "All activities go in `time_allocation`. Hours are weekly numeric values; "
        "fractional hours like 7.5 are valid.",
        "Omitted keys default to 0"
        + (f", except {', '.join(defaults)}." if defaults else "."),
        "Each activity's allowed range is shown in brackets"
        + (f"; minimums: {', '.join(minimums)}." if minimums else "."),
    ]
    if budget_cfg is not None and budget_cfg.get("hard"):
        intro.append(
            f"The weekly total may not exceed {budget} hrs/wk"
            + (" (structural `hours_spent` counts toward it, divided by the "
               "weeks per step)" if budget_cfg.get("structural_contributes_to_budget")
               else "")
            + "."
        )
    lines = [f"## Time Allocation Activities ({budget_kind}: {budget} hrs/wk)\n"]
    lines.append(" ".join(intro) + "\n")

    for p in time_params:
        name = p["name"]
        ptype = p.get("type", "continuous")
        unit_raw = str(p.get("unit", "") or "")
        weekly_hours = "hrs/wk" in unit_raw.lower()
        rng = p.get("range", [0, None])
        lo = rng[0] if rng else 0
        hi = rng[1] if len(rng) > 1 and rng[1] is not None else "∞"
        desc = " ".join((p.get("description") or "").split())
        avail_note = format_availability_note(p.get("availability"))
        avail_str = f" *(available: {avail_note})*" if avail_note else ""

        args = agent_visible_arguments(p.get("arguments"))
        required_args = [a for a in args if a.get("required")]
        if ptype in ("continuous", "integer") and not required_args:
            unit = "hrs/wk" if "hrs" in unit_raw else unit_raw
            unit_suffix = f" {unit}" if unit else ""
            kind = "number" if weekly_hours else ("int" if ptype == "integer" else "number")
            lines.append(f"- `{name}` {kind} [{lo}–{hi}{unit_suffix}]{avail_str} — {desc}")
        else:
            arg_lines = []
            for a in args:
                shown_arg = dict(a)
                if weekly_hours and shown_arg.get("name") == "hours":
                    shown_arg["type"] = "number"
                    shown_arg["description"] = (
                        "Weekly hours spent on this activity; fractional values are valid."
                    )
                arg_lines.append("  - " + format_argument_line(shown_arg, inline_values=True))
            lines.append(
                f"- `{name}` structured object `{{..., hours: [{lo}–{hi}]}}`"
                f"{avail_str} — {desc}"
            )
            if arg_lines:
                lines.append("  Fields:")
                lines.extend(arg_lines)

    return "\n".join(lines)


def render_structural_actions(action_cfg: Dict[str, Any]) -> str:
    """The ``Structural actions`` catalog section, hours arguments as numbers."""
    return render_structural_actions_section(action_cfg, number_args=_HOUR_ARGS)


def render_action_catalog(env: Any) -> str:
    """System-prompt action catalog: time allocation, structural actions, tiers."""
    action_cfg = getattr(env, "action_cfg", {}) or {}
    parts = [
        _render_time_allocation_section(action_cfg),
        "",
        render_structural_actions(action_cfg),
        "",
        render_scoped_values_section(action_cfg, guidance=_SCOPED_VALUE_GUIDANCE),
        "",
        render_tier_context_section(action_cfg, _TIER_CONTEXT_HEADER),
    ]
    return "\n".join(p.strip() for p in parts if p.strip())


# ── Per-step activity menu ───────────────────────────────────────────────────

def activity_menu_style(env: Any) -> Dict[str, Any]:
    """Headings and value hints for the per-step time-activity menu."""
    del env
    return {
        "heading": "Available Time Activities This Step",
        "lede": (
            "Use exactly these activity names. Match the shown shape; "
            "structured activities are objects, not bare integers."
        ),
        "blocked_heading": "Key Blocked Time Activities",
        "value_hint": "integer weekly hours",
        "output_shape": False,
    }


def activity_example_value(env: Any, arg: Dict[str, Any]) -> Any:
    """Example value for a required activity argument (None: generic example)."""
    del env
    name = arg.get("name")
    if name == "hours":
        return 10
    if str(arg.get("type") or "").lower() == "list" and name == "types":
        return ["clinical"]
    return None


def _accepted_position_requirement_unmet(param: Dict, state: Dict, step: int) -> bool:
    """True when an ``accepted_offer.`` activity has no matching active position."""
    avail = param.get("availability")
    if not isinstance(avail, dict):
        return False
    when = str(avail.get("when") or "")
    if not when.startswith("accepted_offer."):
        return False
    positions = state.get("active_positions")
    if not isinstance(positions, list) or not positions:
        return True
    if "position_type ==" in when:
        expected = when.split("position_type ==", 1)[1].strip()
        for pos in positions:
            if not isinstance(pos, dict):
                continue
            valid_steps = pos.get("valid_steps")
            active_now = not isinstance(valid_steps, list) or step in valid_steps
            if active_now and str(pos.get("position_type") or "") == expected:
                return False
        return True
    return False


def _accepted_position_reason(param: Dict) -> str:
    when = str((param.get("availability") or {}).get("when") or "")
    expected = when.split("==", 1)[1].strip() if "position_type ==" in when else ""
    held = (f"`{expected}` position" if expected
            else f"position committing `{param['name']}`")
    return (
        f"requires an accepted {held} active this step (accept a matching "
        "offer with respond_to_opportunity first)"
    )


def activity_blocked_reason(env: Any, param: Dict, state: Dict, step: int) -> str:
    """Why an activity needing an accepted position is blocked ('' otherwise)."""
    del env
    avail = param.get("availability")
    when = str(avail.get("when") or "") if isinstance(avail, dict) else ""
    if when.startswith("accepted_offer.") and _accepted_position_requirement_unmet(
        param, state, step,
    ):
        return _accepted_position_reason(param)
    return ""


def activity_availability(env: Any, param: Dict, state: Dict, step: int) -> tuple | None:
    """Gate an otherwise-active activity on an accepted position.

    ``None`` when no position is required (or one is held); ``(True, note)``
    when accepting a pending offer in the same action makes it valid;
    ``(False, reason)`` when it is blocked.
    """
    del env
    if not _accepted_position_requirement_unmet(param, state, step):
        return None
    pending = _pending_offer_activities(state, step)
    name = param["name"]
    if name in pending:
        # Accepting the offer and working it in the same action is valid.
        return (True, " (only if you accept " + " or ".join(pending[name])
                + " in this action via respond_to_opportunity)")
    return (False, _accepted_position_reason(param))


def _pending_offer_activities(state: Dict[str, Any], step: int) -> Dict[str, List[str]]:
    """Activities committed by pending offers whose duration covers ``step``.

    Maps activity name -> ``buffer_name[offer_idx]`` labels for offers the
    agent could accept this step and work in the same action.
    """
    out: Dict[str, List[str]] = {}
    for buffer_name, rows in state.items():
        if not isinstance(rows, list) or buffer_name == "active_positions":
            continue
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            committed = row.get("committed_action")
            duration = row.get("duration_quarters")
            expires = row.get("expires_at_step")
            if not isinstance(committed, dict) or not isinstance(duration, list):
                continue
            if step not in duration:
                continue
            if isinstance(expires, (int, float)) and not isinstance(expires, bool) and expires < step:
                continue
            extras = ", ".join(
                f"{key} `{value}`" for key, value in committed.items()
                if key not in ("name", "hours") and isinstance(value, (str, int, float))
                and not isinstance(value, bool)
            )
            label = f"{buffer_name}[{idx}]" + (f" ({extras})" if extras else "")
            for name in _committed_activity_names(committed):
                out.setdefault(name, []).append(label)
    return out


def _committed_activity_names(committed: Dict[str, Any]) -> List[str]:
    """Activity names a ``committed_action`` commits to.

    Canonical rows are ``{"name": "research", ...}`` (the activity plus its
    args); older rows key the activity directly (``{"do_internship": {...}}``).
    """
    name = committed.get("name")
    if isinstance(name, str):
        return [name] if name.strip() else []
    return [str(key) for key in committed]


def _weekly_hours_budget(action_cfg: Dict[str, Any]) -> Dict | None:
    for budget in action_cfg.get("budgets", []) or []:
        if budget.get("name") == "weekly_hours" and budget.get("limit") is not None:
            return budget
    return None


def validity_checklist(env: Any, state: Dict, step: int) -> str:
    """High-salience current-turn constraints for weaker action-formatters."""
    action_cfg = getattr(env, "action_cfg", {}) or {}
    params = action_cfg.get("parameters", []) or []
    step_weeks = 10
    domain_step_weeks = getattr(env, "domain", {}).get("step_weeks")
    if domain_step_weeks:
        step_weeks = domain_step_weeks
    try:
        step_weeks = int(step_weeks)
    except (TypeError, ValueError):
        step_weeks = 10
    extra_lines = []
    declare_major_param = next(
        (p for p in params if p.get("name") == "declare_major"),
        None,
    )
    if declare_major_param and not is_param_active(
        declare_major_param, state, {}, step, action_schema=action_cfg,
    ):
        extra_lines.append(
            "- `declare_major` is unavailable this step. Do not include it, even if the state says `major_type` is `UNDECLARED`."
        )
    weekly_budget = _weekly_hours_budget(action_cfg)
    if weekly_budget is None:
        return ""
    budget_limit = weekly_budget["limit"]
    formula_terms = budget_formula_extra_terms(env, state, step) or ""
    pending = _pending_offer_activities(state, step)
    pending_line = (
        "- Exception: an activity marked `(only if you accept ...)` above is valid "
        "only when this same action accepts that offer with respond_to_opportunity "
        "and allocates at least the offer's committed hours; otherwise omit it.\n"
        if pending else ""
    )
    return (
        "\n## Current-Step Validity Checklist\n"
        "- Use only names from `Available Time Activities` and `Available Structural Actions`.\n"
        + pending_line
        + "- Do not use blocked or absent structural actions. The full catalog is not current-step availability.\n"
        "- Sleep counts toward the budget. Add every displayed time-allocation hour, including sleep, rest, and social time.\n"
        f"- Keep `time_allocation` between 120 and 140 hours unless you have checked the sum. Absolute max is {budget_limit}.\n"
        f"- Budget formula: `sum(time_allocation hours) + sum(structural hours_spent/prep_hours/hours) / {step_weeks}{formula_terms} <= {budget_limit}`.\n"
        "- If you include any structural action with `hours_spent`, leave room in `time_allocation`; for example, 20 total structural hours means keep time allocation at least 2 hours below the limit.\n"
        "- Use exact enum labels. Common aliases: coursework `psych` not `psychology`; `polisci` for political science; for law-school `apply_to_program.department`, use `polisci` or `other`, not `law`."
        + ("\n" + "\n".join(extra_lines) if extra_lines else "")
    )


# ── Action history ───────────────────────────────────────────────────────────

# Structural args naming the tier or level an action asked for.
_REQUESTED_LEVEL_ARGS = ("target_tier", "program_tier", "prestige_level", "level")


def capture_step_context(env: Any, state: Dict[str, Any], step: int) -> Dict[str, Any]:
    """Offer rows as shown this step, so the history can name what a
    respond_to_opportunity decision accepted or declined."""
    del env, step
    return {
        k: deepcopy(v) for k, v in state.items()
        if isinstance(v, list) and k != "active_positions"
        and any(isinstance(r, dict) and "offer_type" in r for r in v)
    }


def format_history_events(
    env: Any,
    action: Dict[str, Any],
    selection_events: List[Any],
    step_context: Any,
    streaks: Dict[Any, int] | None,
) -> List[str]:
    """History lines for a step's selection events and offer responses.

    ``streaks`` (updated in place) counts consecutive rejections per
    (action, position type, requested level); ``None`` skips counting.
    ``step_context`` is this step's ``capture_step_context`` value.
    """
    structural = [
        (name, args if isinstance(args, dict) else {})
        for name, args in extract_structural_actions_list(action)
    ]
    position_rows = _position_rows_by_id(getattr(env, "state", None))
    lines = []
    for ev in selection_events or []:
        if not isinstance(ev, dict):
            continue
        line = _selection_event_line(ev, structural, position_rows)
        key = _selection_streak_key(ev, structural, position_rows) if streaks is not None else None
        if key is not None:
            if str(ev.get("outcome") or "").lower() == "rejected":
                streaks[key] = streaks.get(key, 0) + 1
                if streaks[key] >= 2:
                    line += f" ({_ordinal(streaks[key])} straight rejection at this level)"
            else:
                streaks.pop(key, None)
        lines.append(line)
    offer_rows = step_context if isinstance(step_context, dict) else {}
    lines.extend(
        _response_decision_line(args, offer_rows)
        for name, args in structural if name == "respond_to_opportunity"
    )
    return lines


def _event_args(
    ev: Dict[str, Any], structural: List[tuple[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Args of the structural action at the event's ``action_index`` (or {})."""
    index = ev.get("action_index")
    if (
        isinstance(index, int) and not isinstance(index, bool)
        and 0 <= index < len(structural)
        and structural[index][0] == ev.get("action")
    ):
        return structural[index][1]
    return {}


def _event_position_type(
    ev: Dict[str, Any], args: Dict[str, Any], position_rows: Dict[str, Dict[str, Any]],
) -> str:
    """Position type an application asked for or produced ('' when unknown)."""
    row = position_rows.get(str(ev.get("position_id") or "")) or {}
    ptype = str(row.get("position_type") or args.get("position_type") or args.get("type") or "")
    subtype = str(args.get("subtype") or row.get("domain") or args.get("domain") or "")
    if ptype and subtype and ":" not in ptype:
        return f"{ptype}:{subtype}"
    return ptype


def _selection_event_line(
    ev: Dict[str, Any], structural: List[tuple[str, Dict[str, Any]]],
    position_rows: Dict[str, Dict[str, Any]] | None = None,
) -> str:
    """One history line for a selection event, from its recorded facts.

    The requested tier and position type come from the structural action at
    ``action_index``; the realized tier from the event, else from the offer
    row the event created (``position_rows``, keyed by position_id). A return
    offer is labeled by its kind.
    """
    position_rows = position_rows or {}
    kind = str(ev.get("kind") or "")
    name = "return_offer" if kind == "return_offer" else str(ev.get("action") or "?")
    args = _event_args(ev, structural)
    requested = next(
        (str(args[key]) for key in _REQUESTED_LEVEL_ARGS if args.get(key)), "",
    )
    ptype = _event_position_type(ev, args, position_rows) if kind != "return_offer" else ""
    head = f"{name} {ptype}" if ptype else name
    head = f"{head} (requested {requested})" if requested else head
    line = f"{head} -> {str(ev.get('outcome') or '?').upper()}"
    facts = []
    row = position_rows.get(str(ev.get("position_id") or "")) or {}
    tier = ev.get("tier") or row.get("tier")
    if tier:
        facts.append(f"tier {tier}")
    if ev.get("prestige_realized"):
        facts.append(f"placement {ev['prestige_realized']}")
    if kind and kind != "return_offer":
        facts.append(f"kind {kind}")
    return line + (f", {', '.join(facts)}" if facts else "")


def _selection_streak_key(
    ev: Dict[str, Any], structural: List[tuple[str, Dict[str, Any]]],
    position_rows: Dict[str, Dict[str, Any]],
) -> tuple | None:
    """(action, position type, requested level) for repeated-attempt counting."""
    if str(ev.get("kind") or "") == "return_offer":
        return None
    args = _event_args(ev, structural)
    requested = next(
        (str(args[key]) for key in _REQUESTED_LEVEL_ARGS if args.get(key)), "",
    )
    if not args:
        return None
    return (
        str(ev.get("action") or ""),
        _event_position_type(ev, args, position_rows),
        requested,
    )


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _position_rows_by_id(state: Any) -> Dict[str, Dict[str, Any]]:
    """Offer / position rows in ``state`` keyed by position_id (latest wins)."""
    rows: Dict[str, Dict[str, Any]] = {}
    if not isinstance(state, dict):
        return rows
    for value in state.values():
        if not isinstance(value, list):
            continue
        for row in value:
            if isinstance(row, dict) and row.get("position_id"):
                rows[str(row["position_id"])] = row
    return rows


def _response_decision_line(
    args: Dict[str, Any], offer_rows: Dict[str, List[Any]],
) -> str:
    """History line naming what a respond_to_opportunity decision covered."""
    buffer_name = str(args.get("buffer_name") or "?")
    idx = args.get("offer_idx")
    decision = str(args.get("decision") or "?").lower()
    verb = {"accept": "accepted", "decline": "declined"}.get(decision, decision)
    rows = offer_rows.get(buffer_name) or []
    row = (
        rows[idx] if isinstance(idx, int) and not isinstance(idx, bool)
        and 0 <= idx < len(rows) and isinstance(rows[idx], dict) else None
    )
    line = f"respond_to_opportunity -> {verb} {buffer_name}[{idx}]"
    if row is None:
        return line
    facts = [str(row.get("position_type") or row.get("offer_type") or "")]
    if row.get("tier"):
        facts.append(f"tier {row['tier']}")
    if row.get("outcome_factor"):
        facts.append(f"outcome_factor {row['outcome_factor']}")
    if row.get("position_id"):
        facts.append(str(row["position_id"]))
    facts = [f for f in facts if f]
    return line + (f": {', '.join(facts)}" if facts else "")
