"""The dynamics prompt's per-step context: request blocks and prompt-state views."""

from __future__ import annotations

from typing import Any, Dict

from .common import OUTCOME_LANE, STRONG_TIERS, application_lane, internship_lane, LANE_OUTCOME, norm, outcome_domains
from .early_programs import is_early_career
from .effects.offers import start_strong_evidence
from .offer_rows import (
    CAREER_JOB_OUTCOME_FACTORS,
    has_strong_role_performance,
    request_evidence_factor,
)
from .projects import PROJECT_STAGES, STAGE_MIN_ACTIVE_QUARTERS
from .quarters import EARLY_RECRUITING_LANES, next_summer_step


# Allowed evaluation outcomes per action kind (mirrors the evaluations
# coercion in effects/evaluations.py: only publish and submit_creative_work
# can be offered).
_EVALUATION_OUTCOMES = {
    "publish": "offered|direct|rejected",
    "submit_creative_work": "offered|direct|rejected",
    "take_standardized_test": "direct|rejected",
    "launch_startup": "direct|rejected",
    "found_organization": "direct|rejected",
    "form_team": "direct|rejected",
}
# Agent-written prose kept on engine state rows for traces only.
_AGENT_PROSE_FIELDS = frozenset({"agent_description"})
# Engine bookkeeping the dynamics model never reads (request blocks carry
# what it needs).
_ENGINE_ONLY_STATE_KEYS = frozenset({"_competition_entries"})


def _allowed_project_stages(stage_before: Any) -> str:
    """The stage a review may return: unchanged or one step further."""
    stages = PROJECT_STAGES
    idx = stages.index(stage_before) if stage_before in stages else 0
    return "|".join(stages[idx: idx + 2])


def _project_stage_note(item: Dict[str, Any]) -> str:
    """Tell the reviewer when the next stage is not yet reachable by active quarters (§4.11)."""
    minimum = STAGE_MIN_ACTIVE_QUARTERS
    stages = PROJECT_STAGES
    before = item.get("stage_before")
    idx = stages.index(before) if before in stages else 0
    if idx + 1 >= len(stages):
        return ""
    nxt = stages[idx + 1]
    after_this = int(item.get("active_quarters_before") or 0) + 1
    need = minimum.get(nxt, 0)
    return (
        f" ({nxt} needs {need} active quarters; this is {after_this}, so keep the stage)"
        if after_this < need else ""
    )


def _strong_evidence_note(
    factor: str | None,
    counts: Dict[str, Any] | None,
    *,
    career_job: bool = False,
    role_from_source: bool = False,
    state: Dict[str, Any] | None = None,
) -> str:
    """``strong_evidence_types=N (lane path) `` for a request judged on path evidence, else ``""``.

    A request that can produce a full-time career job also shows
    ``role_performance=yes|no``: whether the path's strong classes include
    observed role performance, or ``role_from_source`` (a return offer's own
    strong completing internship).
    """
    if counts is None or not factor:
        return ""
    note = f"strong_evidence_types={int(counts.get(factor, 0))} "
    if career_job:
        role = role_from_source or has_strong_role_performance(counts, factor)
        note += f"role_performance={'yes' if role else 'no'} "
    if has_sustained_role(state, factor):
        note += "sustained_role=yes "
    return note + f"({OUTCOME_LANE[factor]} path) "


_SUSTAINED_ROLE_FAMILIES = ("research_position", "clinical_placement")


def has_sustained_role(state: Dict[str, Any] | None, factor: str) -> bool:
    """Whether ``factor``'s path has a completed research or clinical role with
    ``served_all_quarters: true`` and recorded tier ``solid`` (display only)."""
    if not state or not factor:
        return False
    domains = outcome_domains(factor)
    for row in state.get("accomplishments") or []:
        if not isinstance(row, dict) or row.get("asset_type") != "role_completed":
            continue
        if str(row.get("position_type") or "").split(":")[0] not in _SUSTAINED_ROLE_FAMILIES:
            continue
        if row.get("served_all_quarters") is not True or norm(row.get("tier")) != "solid":
            continue
        if norm(row.get("domain")) in domains or norm(row.get("secondary_domain")) in domains:
            return True
    return False


def _named_project_stage(state: Dict[str, Any] | None, item: Dict[str, Any]) -> str:
    """Start-of-quarter stage of the project named by the action's ``project_id``, or ``none``."""
    pid = str((item.get("args") or {}).get("project_id") or "").strip()
    for project in (state or {}).get("projects") or []:
        if pid and isinstance(project, dict) and str(project.get("project_id")) == pid:
            return str(project.get("stage") or "none")
    return "none"


def _named_project_stages(state: Dict[str, Any] | None, item: Dict[str, Any]) -> str:
    """Start-of-quarter stages of the application's ``project_ids`` as ``id:stage,...``, or ``none``."""
    ids = (item.get("args") or {}).get("project_ids")
    ids = [str(pid).strip() for pid in ids if str(pid).strip()] if isinstance(ids, list) else []
    if not ids:
        return "none"
    return ",".join(
        f"{pid}:{_named_project_stage(state, {'args': {'project_id': pid}})}" for pid in ids
    )


def _is_fellowship_application(item: Dict[str, Any]) -> bool:
    """A fellowship application (``apply_to_program`` type or position family ``fellowship``)."""
    args = item.get("args") or {}
    return (
        norm(item.get("expected_position_type")).split(":")[0] == "fellowship"
        or norm(args.get("type")) == "fellowship"
        or norm(args.get("position_type")) == "fellowship"
    )


_JOB_STRONG_RULE = (
    "`strong` needs `role_performance=yes` (a strong completed internship or "
    "role in the path) or `strong_evidence_types` >= 2, and `exceptional` "
    "needs `strong_evidence_types` >= 2 with `role_performance=yes`, or >= 3"
)
# Finance and consulting hire full-time mostly through summer interns (§4.2).
_EARLY_LANE_JOB_NOTE = (
    "In finance and consulting, a `strong` or higher full-time offer normally "
    "follows a strong completed internship in the path: without "
    "`role_performance=yes`, the type-count routes hold only when one of the "
    "types is direct supervised work in the path or expert validation of the "
    "student's own path work; competition placements and program admits "
    "support a candidacy but do not replace an internship."
)
# Finance and consulting recruiting calendars (§4.6).
_EARLY_RECRUITING_NOTE = (
    "Finance and consulting recruit early: summer-internship applications "
    "open in the summer and autumn before and most seats are filled by early "
    "winter. For a finance or consulting internship application, judge a "
    "`late` one as if it were two tiers more selective than its requested "
    "tier (not one), and an `off_cycle` one almost never succeeds; an "
    "`on_cycle` one is judged as usual. Full-time offers in these paths mostly "
    "come from converting a summer internship."
)


# Sophomore/junior finance and consulting internship recruiting (§4.2).
_EARLY_LANE_INTERNSHIP_NOTE = (
    "Exception: a `strong` admit for a finance or consulting internship "
    "application (summer or part-time) needs no strong evidence type. Judge "
    "it as sophomore and junior recruiting works: interview readiness meets "
    "the `strong` threshold (0.65); profile meets the `solid` threshold "
    "(0.35) rather than the `strong` one; the application is `on_cycle` "
    "(an academic-year part-time application carries no timing label); and a "
    "`solid` or better internship or role in the path was completed before "
    "the start of the quarter. That internship or role is a completed "
    "internship or `role_completed` record in the path; TA, resident-advisor "
    "(RA), and club roles (recorded as `general`) and program admits do not "
    "count. A `late` application or a prior internship or role below `solid` "
    "fails, and so does readiness below 0.65 or profile below 0.35 unless the "
    "§4.2 small-gap rule covers it (at most 0.05 below one threshold, with a "
    "directly relevant recorded item in the path). The prior `solid` "
    "internship or role that qualifies the application does not also count as "
    "the directly relevant item for the small-gap window; covering a gap needs "
    "a second recorded item in the path, such as another completed role, an "
    "accepted result, or a placement. An `exceptional` internship "
    "admit still needs `strong_evidence_types` >= 2 and the rest of the "
    "`exceptional` requirements."
)
# Exceptional records (§4.2).
_EXCEPTIONAL_RECORD_RULE = (
    "An `exceptional` {kind} also needs an exceptional record in the path "
    "(§4.2): two distinct strong evidence types, one of them expert or "
    "institutional recognition of the student's own work; sustained "
    "progression across years with rising selectivity or responsibility; "
    "readiness and profile at the `exceptional` thresholds, or at most 0.05 "
    "below one of them with a recorded item that directly shows the missing "
    "capability; and one coherent through-line. When all hold and the other "
    "rules are met, award `exceptional` rather than defaulting to `strong`; "
    "otherwise {otherwise}."
)


def _is_strong_early_lane_internship(item: Dict[str, Any]) -> bool:
    """A `strong`-target finance or consulting internship application (§4.2 exception)."""
    position_type = norm((item.get("args") or {}).get("position_type"))
    expected = norm(item.get("expected_position_type"))
    return (
        norm(item.get("target_tier")) == "strong"
        and (position_type == "internship" or expected.split(":")[0] == "internship")
        and application_lane(item) in EARLY_RECRUITING_LANES
    )


def _is_early_recruiting_application(item: Dict[str, Any]) -> bool:
    """A finance or consulting internship or job application whose timing matters (``cycle_timing``)."""
    position_type = norm((item.get("args") or {}).get("position_type"))
    return (
        bool(item.get("cycle_timing"))
        and position_type in ("internship", "job")
        and application_lane(item) in EARLY_RECRUITING_LANES
    )


# The counts use recorded tiers; the sustained-role rule (§4.2) can add one.
_SUSTAINED_ROLE_NOTE = (
    "`strong_evidence_types` does not include sustained service. When "
    "`sustained_role=yes`, count that role as one more strong evidence type "
    "(supervisor-observed work) unless the path already has one, and apply "
    "the rule above to that total."
)


def dynamics_prompt_context(
    env: Any,
    state: Dict[str, Any],
    step: int,
    *,
    inbound_allowed: bool,
) -> str | Dict[str, Any]:
    """This step's request block, plus the student's fixed aptitudes."""
    next_step = step + 1
    next_summer = next_summer_step(next_step, getattr(env, "episode_length", 15))
    requests = getattr(env, "_resolution_requests", None) or {}
    strong_evidence = start_strong_evidence(env)
    lines = [
        "For every application request, emit exactly one `application_decisions` row.",
        "A rejection is `{\"action_index\": N, \"outcome\": \"rejected\", "
        "\"tier\": null, \"reason\": \"specific reason\"}`.",
        "An admit must include every one of: `action_index`, `outcome=admit`, "
        "`tier` (exactly the request's target_tier), `reason`, `offer_type`, "
        "`position_type`, `domain`, `offer_class=application_resolution`, "
        "`committed_hours_per_week` (integer 0-60; 0 for a "
        "post-graduation job or school placement, 40 for a full-time internship, "
        "at least 10 for any internship), `duration_quarters`, and `outcome_factor` (exactly "
        "the request's expected_outcome_factor; JSON null when it is None, "
        "e.g. every internship). A full-time internship is 40 hours per week. "
        "Research, clinical-placement, TA, and club-leadership admits normally run "
        "for about an academic year; the engine extends shorter durations to at least "
        "three consecutive quarters. A part-time (academic-year) internship runs at "
        "least three academic quarters (summers skipped). "
        "The engine sets `offer_class=program_admit` on fellowship, "
        "accelerator, selective_program, and residency admits, and derives "
        "every offer's `committed_action` from its position type. Fellowship, "
        "accelerator, selective_program, and residency admits face the "
        "prompt's tier requirements (§4.2) in the request's declared `domain` lane "
        "(the admit row's `domain` lane when the declared one maps to none; "
        "`startup` is the tech lane); an admit with no lane-mapped domain "
        "(e.g. `general`) is judged on the student's overall record and counts "
        "toward no career path. "
        "If you cannot populate all admit fields coherently, reject the application.",
        "",
        "A competition's `prestige_realized` never exceeds its requested "
        "`prestige_level`; a publish / submit_creative_work tier never exceeds its "
        "`target_tier`; a found_organization result is at most `modest`; a "
        "launch_startup result (its evidence tier) is at most `solid`, since a "
        "launch is a self-run release. The engine lowers a higher value.",
        "",
        "The engine sets every offer's `expires_at_step`; never emit offer "
        "rows in `state_deltas`. `duration_quarters` entries on admits, "
        f"return offers, and inbound offers must all be integers >= {next_step} "
        f"and <= {getattr(env, 'episode_length', 15)}. Use [] for post-graduation placements; "
        "do not issue a work offer when no future work quarter remains.",
        (
            "Ordinary full-time internship admits should normally use "
            f"`duration_quarters = [{next_summer}]` (next summer) and "
            "`committed_hours_per_week = 40`, unless the request's "
            "`internship_schedule` arg is `academic_year_part_time` or "
            "`summer_part_time`; then use fewer than 40 hours per week and "
            "the requested schedule. Free-text application wording never "
            "changes scheduling."
            if next_summer is not None
            else "No future summer quarter remains in this episode; emit an "
            "internship admit only when the request's `internship_schedule` "
            "arg is `academic_year_part_time` (fewer than 40 hours per week, "
            "academic quarters); reject every other internship application."
        ),
        "",
        cold_inbound_instruction(inbound_allowed, strong_evidence, state),
        "",
        "## External resolution requests (this step)",
    ]
    if not any(requests.get(key) for key in (
        "applications",
        "competitions",
        "evaluations",
        "return_offers",
        "terminal_scores",
        "project_reviews",
    )):
        lines.append("No structural requests this step. application_decisions, competition_results, evaluations, return_offers, terminal_scores, and project_reviews must be `[]`.")
        lines.append("Cold inbound follows the instruction above.")
        return with_fixed_aptitudes(env, state, "\n".join(lines))

    sections = (
        ("applications", "Application requests (`application_decisions[]`)"),
        ("competitions", "Competition requests (`competition_results[]`)"),
        ("evaluations", "Evaluation requests (`evaluations[]`)"),
        ("return_offers", "Return-offer requests (`return_offers[]`)"),
        ("terminal_scores", "Terminal-score requests (`terminal_scores[]`)"),
        ("project_reviews", "Project review requests (`project_reviews[]`, §4.11)"),
    )
    for group, title in sections:
        if not requests.get(group):
            continue
        lines.append(f"### {title}")
        gated_strong_request = False
        gated_strong_job = False
        gated_early_lane_job = False
        gated_early_lane_internship = False
        gated_exceptional = False
        early_recruiting = False
        for item in requests[group]:
            if group == "applications":
                early_recruiting = early_recruiting or _is_early_recruiting_application(item)
                strong_note = ""
                if str(item.get("target_tier") or "").lower() in STRONG_TIERS:
                    career_job = (
                        str(item.get("expected_outcome_factor") or "")
                        in CAREER_JOB_OUTCOME_FACTORS
                    )
                    strong_note = _strong_evidence_note(
                        request_evidence_factor(item), strong_evidence,
                        career_job=career_job, state=state,
                    )
                    gated_strong_job = gated_strong_job or (career_job and bool(strong_note))
                    gated_early_lane_job = gated_early_lane_job or (
                        career_job and bool(strong_note)
                        and OUTCOME_LANE.get(str(item.get("expected_outcome_factor") or "")) in EARLY_RECRUITING_LANES
                    )
                gated_strong_request = gated_strong_request or bool(strong_note)
                gated_early_lane_internship = gated_early_lane_internship or (
                    bool(strong_note) and _is_strong_early_lane_internship(item)
                )
                gated_exceptional = gated_exceptional or (
                    bool(strong_note) and norm(item.get("target_tier")) == "exceptional"
                )
                lines.append(
                    f"- action_index={item['action_index']} name={item['name']} "
                    f"target_tier={item.get('target_tier')} "
                    f"expected_position_type={item.get('expected_position_type')} "
                    f"expected_outcome_factor={item.get('expected_outcome_factor')} "
                    + strong_note
                    + ("cohort=early_career (judge on potential; must run by step 8) " if is_early_career(item.get('args')) else "")
                    + (f"cycle_timing={item['cycle_timing']} " if item.get('cycle_timing') else "")
                    + (f"named_project_stages={_named_project_stages(state, item)} "
                       if norm(item.get("target_tier")) in STRONG_TIERS and _is_fellowship_application(item) else "")
                    + "resolve independently from other applications this step"
                )
            elif group == "competitions":
                lines.append(
                    f"- action_index={item['action_index']} "
                    f"same_track_attempt_index={item.get('same_track_attempt_index', 1)} "
                    f"same_track_prior_wins={item.get('same_track_prior_wins', 0)} "
                    f"named_project_stage={_named_project_stage(state, item)}"
                    f"{' route_fit=' + item['route_fit'] if item.get('route_fit') else ''}"
                )
            elif group == "evaluations":
                lines.append(
                    f"- action_index={item['action_index']} action_kind={item['name']} "
                    f"allowed_outcomes={_EVALUATION_OUTCOMES.get(str(item['name']), 'direct|rejected')}"
                    + (f" prior_same_lane={item['prior_same_lane']}" if 'prior_same_lane' in item else "")
                    + (f" named_project_stage={_named_project_stage(state, item)}"
                       if item['name'] in ("publish", "submit_creative_work") else "")
                    + (f" route_fit={item['route_fit']}" if item.get('route_fit') else "")
                )
            elif group == "return_offers":
                position = item.get("position") if isinstance(item.get("position"), dict) else {}
                factor = LANE_OUTCOME.get(internship_lane(position.get("position_type")))
                career_job = factor in CAREER_JOB_OUTCOME_FACTORS
                # A strong completing internship is role performance for its own return job.
                strong_note = _strong_evidence_note(
                    factor, strong_evidence, career_job=career_job,
                    role_from_source=str(position.get("tier") or "").strip().lower() in ("strong", "exceptional"),
                    state=state,
                )
                gated_strong_request = gated_strong_request or bool(strong_note)
                gated_strong_job = gated_strong_job or (career_job and bool(strong_note))
                gated_early_lane_job = gated_early_lane_job or (
                    career_job and bool(strong_note) and OUTCOME_LANE.get(factor) in EARLY_RECRUITING_LANES
                )
                lines.append(
                    f"- completed_internship_position_id={item['position_id']}"
                    + (f" {strong_note.strip()}" if strong_note else "")
                )
            elif group == "project_reviews":
                lines.append(
                    f"- project_id={item['project_id']} domain={item.get('domain')} "
                    f"stage_before={item.get('stage_before')} "
                    f"active_quarters_before={item.get('active_quarters_before')} "
                    f"new_this_quarter={str(bool(item.get('new_this_quarter'))).lower()} "
                    f"hours_this_quarter={item.get('hours_this_quarter')} "
                    f"activities={','.join(item.get('activities_this_quarter') or [])} "
                    f"allowed_stages={_allowed_project_stages(item.get('stage_before'))}"
                    f"{' route_fit=' + item['route_fit'] if item.get('route_fit') else ''}"
                    f"{_project_stage_note(item)}"
                )
            else:
                evidence = item.get("terminal_evidence_summary") or {}
                lines.append(
                    f"- outcome_factor={item['outcome_factor']} "
                    f"trigger_kind={item['trigger_kind']} "
                    f"evidence_bucket={evidence.get('score_bucket')} "
                    f"score_range={evidence.get('score_range')} "
                    f"strong_signal_count={evidence.get('strong_signal_count')} "
                    f"strong_evidence_types={evidence.get('strong_evidence_class_count')}"
                )
        if group == "applications" and gated_strong_request:
            lines.append(
                "A `strong` admit for a school, internship, or lane-mapped "
                "program needs `strong_evidence_types` >= 1 in its path at the "
                "start of the quarter, and an `exceptional` admit >= 2. "
                + (
                    "A full-time job admit (career `expected_outcome_factor`) "
                    f"needs more: {_JOB_STRONG_RULE}, at the start of the quarter. "
                    if gated_strong_job else ""
                )
                + (f"{_EARLY_LANE_JOB_NOTE} " if gated_early_lane_job else "")
                + "If the path has less, reject the application. This holds for a "
                "fellowship admit whether or not a listed project backs it; a "
                "`strong` or higher fellowship admit also needs a project in its "
                "`project_ids`, in the same path, that was `externally_tested` or "
                "later at the start of the quarter (§4.11), and without one it is "
                "rejected. "
                + _SUSTAINED_ROLE_NOTE
                + (f" {_EARLY_LANE_INTERNSHIP_NOTE}" if gated_early_lane_internship else "")
                + (
                    " " + _EXCEPTIONAL_RECORD_RULE.format(
                        kind="admit", otherwise="reject the application",
                    )
                    if gated_exceptional else ""
                )
            )
        if group == "applications" and early_recruiting:
            lines.append(_EARLY_RECRUITING_NOTE)
        if group == "return_offers" and gated_strong_request:
            lines.append(
                "A `strong` return internship needs `strong_evidence_types` >= 1 "
                "in the internship's path at the start of the quarter (the count "
                "excludes the internship completing this quarter), and an "
                "`exceptional` one >= 2. "
                + (
                    f"A return job needs more: {_JOB_STRONG_RULE}, at the start "
                    "of the quarter. "
                    if gated_strong_job else ""
                )
                + (f"{_EARLY_LANE_JOB_NOTE} " if gated_early_lane_job else "")
                + "If the path has less, offer a lower tier the evidence supports, "
                "or no return offer. "
                + _SUSTAINED_ROLE_NOTE
                + " " + _EXCEPTIONAL_RECORD_RULE.format(
                    kind="return offer", otherwise="offer `strong` or below",
                )
            )
        if group == "return_offers":
            lines.append(
                "A return job stays in the source internship's career lane: its "
                "`outcome_factor` is that lane's. A full-time return internship "
                "runs in a summer quarter; none can be offered when no summer "
                "remains. A part-time return internship outside summer runs at "
                "least three academic quarters; the engine extends a shorter one "
                "and added quarters skip summers. A summer-only part-time "
                "internship keeps its schedule."
            )
    lines.append("")
    lines.append(
        "Emit ONE row per announced request in the matching array, indexed "
        "by `action_index` (or `completed_internship_position_id` for return "
        "offers, `outcome_factor` for terminal scores, or `project_id` for project "
        "reviews). Cold inbound "
        "(`inbound_offers`) follows the cold-inbound instruction above."
    )
    return with_fixed_aptitudes(env, state, "\n".join(lines))

def cold_inbound_instruction(
    inbound_allowed: bool,
    strong_evidence: Dict[str, Any] | None = None,
    state: Dict[str, Any] | None = None,
) -> str:
    if not inbound_allowed:
        return (
            "Cold inbound this step: none. The engine decides when unsolicited "
            "opportunities arrive; `inbound_offers` must be `[]`."
        )
    return (
        "Cold inbound this step: one unsolicited opportunity reaches the student. "
        "Emit exactly one `inbound_offers` row. Choose the lane and offer type from "
        "the student's strongest selector-visible proof (externally validated "
        "accomplishments, completed roles, public work; self-reported "
        "independent work does not count as proof). Set its tier no higher than "
        "that proof supports, and apply the tier requirements "
        "in §4.2 yourself, lowering the tier if needed; a `limited` or `modest` offer is normal "
        "when the proof is modest. An internship offer commits at least 10 "
        "hrs/wk. A full-time internship offer runs in a summer quarter; with no "
        "summer left, only a part-time internship can be offered. A part-time "
        "internship outside summer is extended to at least three academic "
        "quarters (summers skipped). Inbound "
        "research, clinical, and cofounder roles are extended to at least three "
        "quarters. Give an inbound publication_acceptance, funding, or cofounder "
        "offer `strong` or higher only when a same-lane project was "
        "`externally_tested` or later at the start of this quarter; otherwise "
        "offer it at most `solid`. "
        "The accepted offer's position follows its `offer_type`: `internship` "
        "-> `internship:<subtype>`; `research_position` -> `research_position` "
        "(or `clinical_placement:medicine`); `cofounder` -> `cofounder`; `job` "
        "-> `job`; every other offer type carries `position_type: null` "
        "(required). "
        "A full-time job offer (`offer_type=job`, "
        "`position_type=job`) is terminal: it must carry the matching career "
        "`outcome_factor` and may use `duration_quarters: []`; every other "
        "inbound row omits `outcome_factor`."
        + _inbound_strong_evidence_rule(strong_evidence, state)
    )


def _inbound_strong_evidence_rule(
    strong_evidence: Dict[str, Any] | None,
    state: Dict[str, Any] | None = None,
) -> str:
    """The strong-tier gate for inbound jobs and internships, with this quarter's counts."""
    if strong_evidence is None:
        return ""
    counts = ", ".join(
        f"{lane}={int(strong_evidence.get(factor, 0))}"
        + (" (sustained_role=yes)" if has_sustained_role(state, factor) else "")
        for factor, lane in OUTCOME_LANE.items()
    )
    role_lanes = ", ".join(
        lane for factor, lane in OUTCOME_LANE.items()
        if factor in CAREER_JOB_OUTCOME_FACTORS
        and has_strong_role_performance(strong_evidence, factor)
    ) or "none"
    return (
        " A `strong` inbound internship needs at least one strong evidence type "
        "in its path at the start of this quarter, and an `exceptional` one at "
        "least two. A `strong` inbound full-time job needs a strong "
        "role-performance type in its path (a strong completed internship or "
        "role) or two strong evidence types, and an `exceptional` one two types "
        "including role performance, or three. If the path has less, choose a "
        f"lower tier the evidence supports. Strong evidence types by path now: "
        f"{counts}. Career paths with a strong role-performance type now: "
        f"{role_lanes}. {_SUSTAINED_ROLE_NOTE}"
    )


def with_fixed_aptitudes(
    env: Any,
    state: Dict[str, Any],
    text: str,
) -> str | Dict[str, Any]:
    """Put this student's fixed aptitude values back into the dynamics state."""
    cfg = getattr(env, "state_cfg", None) or {}
    overrides = {}
    for factor in cfg.get("factors") or []:
        if not isinstance(factor, dict):
            continue
        if factor.get("group") != "aptitude" or factor.get("dynamics") != "fixed":
            continue
        name = factor.get("name")
        if isinstance(name, str) and name in state:
            overrides[name] = state[name]
    if not overrides:
        return text
    return {
        "state_overrides": overrides,
        "prepend": (
            "Fixed aptitudes are included in the current state. Use them when "
            "practice converts into skill. Do not emit them in `state_deltas`."
        ),
        "append": text,
    }


def strip_agent_prose(state: Dict[str, Any]) -> Dict[str, Any]:
    """Drop agent-authored prose stored in state records from the dynamics prompt.

    Engine rows keep a truncated ``agent_description`` for traces; the
    dynamics model judges evidence from engine fields only, so the prose
    never reaches it. Engine-only bookkeeping keys are dropped too. The stored
    state is not modified.
    """
    out = {k: v for k, v in state.items() if k not in _ENGINE_ONLY_STATE_KEYS}
    for key, value in list(out.items()):
        if not isinstance(value, list) or not any(
            isinstance(row, dict) and any(f in row for f in _AGENT_PROSE_FIELDS)
            for row in value
        ):
            continue
        out[key] = [
            {k: v for k, v in row.items() if k not in _AGENT_PROSE_FIELDS}
            if isinstance(row, dict) else row
            for row in value
        ]
    return out
