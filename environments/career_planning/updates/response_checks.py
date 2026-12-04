"""The unified dynamics response: parsing, cross-field checks, and engine caps.

Retry-time checks (``response_rule_issues``) ask the dynamics model to fix a
slip once; after the retry, ``resolve_response`` and the caps repair what
remains. Readiness/profile eligibility is prompt-owned.
"""

from __future__ import annotations
from typing import Any, Dict, List, Tuple
from fuzzy_bench.runtime.issues import ValidationIssue, issue
from ..dynamics.output_schema import OUTPUT_CONTRACT, normalize_unified_response_payload
from .common import COMPETITION_PRESTIGE_ORDER, TIER_ORDER, append_warnings, is_internship_row, norm
from .positions import MIN_INTERNSHIP_WEEKLY_HOURS, committed_weekly_hours
from .quarters import DEFAULT_EPISODE_LENGTH
from .offer_rows import build_offer_row, offer_invariant_issues
from .ventures import effective_launch_requests
from .evidence.rows import LAUNCH_TIER_CAP
from .evidence.terminal import terminal_score_bucket_issues
from .early_programs import clip_early_career_durations, early_career_timing_issues
from .schema_config import offer_semantics


# --- Parsing -----------------------------------------------------------------


def resolve_response(
    dynamics_meta: Dict[str, Any],
    requests: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, List[Dict[str, Any]]]]:
    """Parse the response and resolve it against this step's requests.

    Returns the resolved payload and the effective requests (a rejected
    launch drops its terminal-score obligation).
    """
    parsed = normalize_unified_response_payload(
        dynamics_meta,
        log_prefix="career-planning parse",
    )
    parsed, requests = effective_launch_requests(parsed, requests)
    return OUTPUT_CONTRACT.resolve_payload(parsed, requests), requests


def response_rule_issues(
    dynamics_meta: Dict[str, Any] | None,
    requests: Dict[str, List[Dict[str, Any]]],
    state: Dict[str, Any],
    step: int,
    *,
    episode_length: int,
    inbound_allowed: bool = True,
    state_cfg: Dict[str, Any] | None = None,
) -> tuple[ValidationIssue, ...]:
    """Retry-time issues: every game rule.

    Only the inbound row the engine keeps is checked: ``inbound_offers[:1]``
    when a cold inbound arrival was drawn this step, none otherwise
    (``gate_cold_inbound`` drops the rest). When an arrival was drawn and the response has
    no ``inbound_offers`` row, ``inbound_arrival_missing`` is flagged.
    """
    parsed = normalize_unified_response_payload(
        dynamics_meta or {},
        log_prefix="career-planning response-contract parse",
    )
    parsed = _kept_inbound_rows(parsed, inbound_allowed)
    arrival = _inbound_arrival_issues(parsed, inbound_allowed)
    return arrival + check_unified_response_rules(
        parsed,
        requests,
        state,
        step,
        episode_length=episode_length,
        state_cfg=state_cfg,
    )


def _inbound_arrival_issues(parsed: Any, inbound_allowed: bool) -> tuple[ValidationIssue, ...]:
    """Flag a drawn cold-inbound arrival that the response left without a row."""
    rows = parsed.get("inbound_offers") if isinstance(parsed, dict) else None
    if not inbound_allowed or rows:
        return ()
    return (issue(
        "a cold inbound opportunity reaches the student this step; emit exactly one "
        "`inbound_offers` row",
        path="inbound_offers",
        code="inbound_arrival_missing",
    ),)


def _kept_inbound_rows(parsed: Any, inbound_allowed: bool) -> Any:
    """``parsed`` with ``inbound_offers`` cut to the rows ``gate_cold_inbound`` keeps."""
    if not isinstance(parsed, dict) or not isinstance(parsed.get("inbound_offers"), list):
        return parsed
    return {**parsed, "inbound_offers": parsed["inbound_offers"][:1] if inbound_allowed else []}


def check_unified_response_rules(
    parsed: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
    state: Dict[str, Any],
    step: int,
    *, episode_length: int = DEFAULT_EPISODE_LENGTH,
    state_cfg: Dict[str, Any] | None = None,
) -> tuple[ValidationIssue, ...]:
    """Validate schema relations and request-shape invariants."""
    parsed, requests = effective_launch_requests(parsed, requests)
    issues = list(OUTPUT_CONTRACT.validate_relations(parsed, requests))
    issues.extend(terminal_score_bucket_issues(parsed, requests, state))
    issues.extend(_offer_row_rule_issues(parsed, requests, step=step, episode_length=episode_length,
                                         state_cfg=state_cfg))
    issues.extend(early_career_timing_issues(parsed, requests))
    return tuple(issues)


def _joined_rows(
    group: str,
    rows: List[Any],
    requests: Dict[str, List[Dict[str, Any]]] | None,
) -> List[tuple[int, Dict[str, Any]]]:
    """``(index, row)`` pairs, each row joined with its request as materialization sees it.

    Matches ``OUTPUT_CONTRACT.resolve_payload``: request fields first, row
    fields overlaid. A row with no matching request (an orphan, flagged by
    ``validate_relations``) is checked as emitted.
    """
    relation = (OUTPUT_CONTRACT.arrays.get(group) or {}).get("join")
    by_key: Dict[Any, Dict[str, Any]] = {}
    row_key = request_key = ""
    if isinstance(relation, dict) and requests:
        row_key = str(relation.get("row_key") or relation.get("key") or "")
        request_key = str(relation.get("request_key") or relation.get("key") or "")
        for request in requests.get(str(relation.get("request_group") or "")) or []:
            if isinstance(request, dict) and request_key:
                by_key.setdefault(str(request.get(request_key)), request)
    out: List[tuple[int, Dict[str, Any]]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        request = by_key.get(str(row.get(row_key))) if row_key else None
        out.append((idx, {**request, **row} if request else dict(row)))
    return out


def _offer_row_rule_issues(
    parsed: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]] | None = None,
    *, step: int | None = None, episode_length: int = DEFAULT_EPISODE_LENGTH,
    state_cfg: Dict[str, Any] | None = None,
) -> List[ValidationIssue]:
    """Repairable slips on offer-producing rows (retried once, then repaired).

    - Offer identity and schedule invariants run on ``build_offer_row``'s
      output, the same canonical row materialization stores (return
      internships take the source subtype, application admits the request's
      position subtype and lane, inbound rows their derived position), so a
      row that storage would drop is flagged here and one storage would
      repair is not. An inbound row storage would reject is flagged too.
    - An offered return row needs a canonical tier and a ``job`` or
      ``internship`` position_type; a job needs a career ``outcome_factor``.
    - Every internship admit, return internship, or inbound internship
      commits at least ``MIN_INTERNSHIP_WEEKLY_HOURS`` hours per week; a row
      under that which storage repairs (``repair_internship_hours`` in
      ``build_offer_row``) is not flagged.
    """

    issues: List[ValidationIssue] = []
    career = set(offer_semantics(state_cfg)["career_ft_outcome_factors"])
    groups = ("return_offers", "inbound_offers", "application_decisions")
    joined = {group: _joined_rows(group, parsed.get(group) or [], requests) for group in groups}
    # Weekly hours of each internship row as stored, after the engine repair.
    stored_hours: Dict[str, Any] = {}
    # Rows the engine stores as something other than an internship (e.g. a
    # clinical_placement admit emitted with offer_type=internship).
    stored_non_internship: set = set()

    for group in groups:
        for idx, row in joined[group]:
            path = f"{group}[{idx}]"
            offer, rejection = build_offer_row(
                group, row,
                current_step=step if step is not None else 0,
                episode_length=episode_length,
                path=path,
                career_ft_factors=career,
            )
            if rejection is not None:
                issues.append(rejection)
            if offer is None:
                continue
            if str(offer.get("position_type") or "").startswith("internship"):
                stored_hours[path] = committed_weekly_hours(offer)
            elif not is_internship_row(offer):
                stored_non_internship.add(path)
            issues.extend(offer_invariant_issues(offer, path=path,
                                                  current_step=step, episode_length=episode_length))

    def _hours_issue(row: Dict[str, Any], path: str) -> None:
        stored = stored_hours.get(path)
        if stored is not None and stored >= MIN_INTERNSHIP_WEEKLY_HOURS:
            return
        hours = row.get("committed_hours_per_week")
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or hours < MIN_INTERNSHIP_WEEKLY_HOURS:
            issues.append(issue(
                f"internship offers must commit at least {MIN_INTERNSHIP_WEEKLY_HOURS} "
                f"hrs/wk (40 for a full-time internship); got {hours!r}",
                path=f"{path}.committed_hours_per_week",
                code="internship_hours_below_minimum",
            ))

    for idx, row in enumerate(parsed.get("return_offers") or []):
        if not isinstance(row, dict) or str(row.get("outcome") or "").lower() != "offered":
            continue
        path = f"return_offers[{idx}]"
        tier = norm(row.get("tier"))
        if tier not in TIER_ORDER:
            issues.append(issue(
                f"an offered return row needs a tier in {list(TIER_ORDER)}; "
                f"got {row.get('tier')!r}",
                path=f"{path}.tier",
                code="return_offer_missing_tier",
            ))
        family = norm(row.get("position_type")).partition(":")[0]
        if family not in ("job", "internship"):
            issues.append(issue(
                "a return offer's position_type must be 'job' (full-time return) or "
                f"'internship' (return internship); got {row.get('position_type')!r}",
                path=f"{path}.position_type",
                code="return_offer_bad_position_type",
            ))
        if family == "job" and str(row.get("outcome_factor") or "").strip() not in career:
            issues.append(issue(
                "a full-time return job needs its career outcome_factor "
                f"(one of {sorted(career)}); got {row.get('outcome_factor')!r}",
                path=f"{path}.outcome_factor",
                code="return_offer_missing_outcome_factor",
            ))
        if is_internship_row(row):
            _hours_issue(row, path)
    for idx, row in enumerate(parsed.get("application_decisions") or []):
        if (
            isinstance(row, dict)
            and str(row.get("outcome") or "").lower() == "admit"
            and is_internship_row(row)
            and f"application_decisions[{idx}]" not in stored_non_internship
        ):
            _hours_issue(row, f"application_decisions[{idx}]")
    for idx, row in enumerate(parsed.get("inbound_offers") or []):
        if isinstance(row, dict) and is_internship_row(row):
            _hours_issue(row, f"inbound_offers[{idx}]")
    return issues


# --- Engine caps on resolved rows --------------------------------------------


UNSELECTED_RESULT_TIER_CAP = "modest"


def _clamped(realized: Any, cap: Any, order: tuple[str, ...]) -> str | None:
    """``cap`` when ``realized`` ranks above it on ``order``, else ``None``."""
    realized_key = norm(realized)
    cap_key = norm(cap)
    if realized_key in order and cap_key in order and order.index(realized_key) > order.index(cap_key):
        return cap_key
    return None


def clamp_resolved_tiers(
    resolved: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    """Cap realized tiers at what the action asked for or can support.

    - A competition's ``prestige_realized`` never exceeds the requested
      ``prestige_level``; a publish / creative submission's tier never
      exceeds its ``target_tier``.
    - A ``found_organization`` result is capped at ``modest`` (no external
      selection), and a ``launch_startup`` result at ``solid`` (a self-run
      release).
    Other rows, including application decisions and program admits, keep
    their judged tier.
    Returns one warning per clamped row.
    """
    warnings: List[str] = []

    def _by_index(group: str) -> Dict[Any, Dict[str, Any]]:
        return {
            item.get("action_index"): item
            for item in requests.get(group) or []
            if isinstance(item, dict)
        }

    competitions = _by_index("competitions")
    for idx, row in enumerate(resolved.get("competition_results") or []):
        request = competitions.get(row.get("action_index")) if isinstance(row, dict) else None
        if request is None:
            continue
        cap = _clamped(
            row.get("prestige_realized"),
            (request.get("args") or {}).get("prestige_level"),
            COMPETITION_PRESTIGE_ORDER,
        )
        if cap:
            warnings.append(
                f"tier_clamp: competition_results[{idx}] prestige_realized "
                f"{row['prestige_realized']} -> {cap} (requested prestige_level)"
            )
            row["prestige_realized"] = cap

    evaluations = _by_index("evaluations")
    for idx, row in enumerate(resolved.get("evaluations") or []):
        request = evaluations.get(row.get("action_index")) if isinstance(row, dict) else None
        if request is None:
            continue
        name = str(request.get("name") or "")
        if name in ("publish", "submit_creative_work"):
            cap_value, why = (request.get("args") or {}).get("target_tier"), "requested target_tier"
        elif name == "found_organization":
            cap_value, why = UNSELECTED_RESULT_TIER_CAP, "found_organization cap"
        elif name == "launch_startup":
            cap_value, why = LAUNCH_TIER_CAP, "launch_startup cap"
        else:
            continue
        cap = _clamped(row.get("tier"), cap_value, TIER_ORDER)
        if cap:
            warnings.append(f"tier_clamp: evaluations[{idx}] {name} tier {row['tier']} -> {cap} ({why})")
            row["tier"] = cap

    return warnings


def apply_result_caps(
    resolved: Dict[str, List[Dict[str, Any]]],
    requests: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    """Requested-tier caps, then early-career clipping."""
    warnings = clamp_resolved_tiers(resolved, requests)
    warnings.extend(clip_early_career_durations(resolved, requests))
    return warnings


def gate_cold_inbound(
    resolved: Dict[str, List[Dict[str, Any]]],
    inbound_allowed: bool,
    transition: Any,
) -> None:
    """Keep at most one inbound row, and none unless the engine drew an arrival.

    A drawn arrival the response left without a row is warned about
    (``inbound_arrival_missing``).
    """
    inbound_rows = list(resolved.get("inbound_offers") or [])
    allowed_rows = inbound_rows[:1] if inbound_allowed else []
    if inbound_allowed and not inbound_rows:
        append_warnings(transition, [
            "cold_inbound_gate: inbound_arrival_missing: a cold inbound arrival was drawn "
            "this step but the response has no inbound_offers row"
        ])
    if len(inbound_rows) > len(allowed_rows):
        append_warnings(transition, [
            f"cold_inbound_gate: dropped {len(inbound_rows) - len(allowed_rows)} "
            f"inbound row(s) (inbound allowed this step: {inbound_allowed})"
        ])
    resolved["inbound_offers"] = allowed_rows


# --- Redaction ---------------------------------------------------------------

_NARRATIVE_META_KEYS = ("tier_reasoning", "what_happened", "factor_by_factor")
_REASONED_ARRAY_KEYS = (
    "selection_events",
    "application_decisions",
    "evaluations",
    "competition_results",
    "terminal_scores",
    "return_offers",
    "inbound_offers",
    "project_reviews",
)


def redact_verbose_reasoning(meta: Any) -> None:
    """Move agent-facing dynamics narratives under ``_redacted_*`` keys.

    Runs on every step. The agent renderer and trace viewer only read the
    non-prefixed names, so moving them out of view keeps hidden factor values
    and resolver calibration (return-offer, inbound, startup-review, and
    narrative reasoning) out of the agent prompt. The underscored copies stay
    in the trace JSON for offline review.
    """
    if not isinstance(meta, dict):
        return
    for key in _NARRATIVE_META_KEYS:
        if meta.get(key):
            meta[f"_redacted_{key}"] = meta.pop(key)
    for arr_key in _REASONED_ARRAY_KEYS:
        rows = meta.get(arr_key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if "reason" in row:
                row["_redacted_reason"] = row.pop("reason")
            if arr_key == "terminal_scores" and "factor_analysis" in row:
                row["_redacted_factor_analysis"] = row.pop("factor_analysis")
