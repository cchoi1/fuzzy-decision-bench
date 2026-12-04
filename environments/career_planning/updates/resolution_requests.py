"""Build action requests before acceptance, then completion reviews after acceptance."""

from __future__ import annotations
from typing import Any, Dict, List
from .common import (
    ORGANIZATION_TYPE_DOMAIN,
    action_def,
    domain_lane,
    dropped_position_ids,
    internship_lane,
    lookup_offer,
    norm,
    structural_args,
    structural_items,
)
from .evidence.rows import publication_domain
from .positions import completed_internship_positions
from .projects import collect_project_review_requests
from .quarters import annotate_cycle_timing
from .routes import annotate_route_fit
from .schema_config import action_resolution_specs
from .ventures import startup_launched
from .evidence.terminal import (
    TERMINAL_SCORE_BUCKET_RANGES,
    WIND_DOWN_BUCKET,
    WIND_DOWN_TRIGGER_KIND,
    terminal_evidence_summary,
)


def collect_step_requests(
    env: Any,
    action: Dict[str, Any],
    step: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Action requests and project reviews, annotated with route fit and cycle timing."""
    requests = collect_resolution_requests(env, action, step)
    requests["project_reviews"] = collect_project_review_requests(env.state, action, step)
    annotate_route_fit(env.state, requests, action)
    annotate_cycle_timing(requests, step)
    return requests


def collect_resolution_requests(
    env: Any,
    action: Dict[str, Any],
    step: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build action requests before accepted offers change placement state.

    Completion reviews are added after acceptances and drops are resolved.
    """
    state = env.state
    structural = structural_items(action)

    applications: List[Dict[str, Any]] = []
    competitions: List[Dict[str, Any]] = []
    evaluations: List[Dict[str, Any]] = []
    terminal_scores: List[Dict[str, Any]] = []
    track_attempt_counts: Dict[str, int] = {}
    specs = action_resolution_specs(getattr(env, "action_cfg", None))
    competition_track_map = _competition_track_map(specs)
    prior_wins_by_track = _prior_wins_by_track(
        state.get("accomplishments") or [],
        competition_track_map,
    )
    prior_entries_by_track = _prior_entries_by_track(state, step)
    accomplishments = state.get("accomplishments") or []
    has_launch_startup_action = False

    for action_index, item in enumerate(structural):
        name = item.get("name")
        args = dict(item.get("args") or {})
        spec = specs.get(str(name))
        group = str(spec.get("group") or "") if isinstance(spec, dict) else ""

        if group == "applications":
            applications.append({
                "action_index": action_index,
                "name": name,
                "args": args,
                "target_tier": _application_target_tier(name, args),
                "expected_position_type": _application_position_type(
                    name,
                    args,
                    getattr(env, "action_cfg", None),
                ),
                "expected_outcome_factor": _application_outcome_factor(
                    name,
                    args,
                    getattr(env, "action_cfg", None),
                ),
            })
            continue

        if group == "competitions":
            track_arg = str(spec.get("track_arg") or "type")
            track = _competition_track(str(args.get(track_arg) or ""), competition_track_map)
            track_attempt_counts[track] = track_attempt_counts.get(track, 0) + 1
            competitions.append({
                "action_index": action_index,
                "args": args,
                # Counted across the episode: earlier quarters' entries on this
                # track plus this entry's position within the quarter.
                "same_track_attempt_index": (
                    prior_entries_by_track.get(track, 0) + track_attempt_counts[track]
                ),
                "same_track_prior_wins": prior_wins_by_track.get(track, 0),
            })
            continue

        if group == "evaluations":
            if name == "launch_startup":
                has_launch_startup_action = True
            evaluation: Dict[str, Any] = {
                "action_index": action_index,
                "name": name,
                "args": args,
            }
            # Only kinds with recorded same-path result types get a count.
            if spec.get("prior_same_lane_asset_types"):
                evaluation["prior_same_lane"] = _count_prior_same_lane(
                    spec, accomplishments, _evaluation_lane(str(name), args),
                )
            evaluations.append(evaluation)
            terminal_spec = spec.get("terminal_score")
            if isinstance(terminal_spec, dict):
                outcome_factor = str(terminal_spec.get("outcome_factor") or "")
                terminal_scores.append({
                    "outcome_factor": outcome_factor,
                    "trigger_kind": terminal_spec.get("trigger_kind") or name,
                    "offer": None,
                    "terminal_evidence_summary": terminal_evidence_summary(
                        outcome_factor,
                        state,
                        offer=None,
                    ),
                })
            continue

        if name != "respond_to_opportunity":
            continue
        decision = str(args.get("decision") or "").lower()
        if decision != "accept":
            continue
        try:
            offer_idx = int(args.get("offer_idx"))
        except (TypeError, ValueError):
            continue
        offer = lookup_offer(state, str(args.get("buffer_name") or ""), offer_idx)
        outcome_factor = offer.get("outcome_factor") if offer else None
        if outcome_factor:
            terminal_scores.append({
                "outcome_factor": outcome_factor,
                "trigger_kind": "respond_to_opportunity_accept",
                "offer": offer,
                "terminal_evidence_summary": terminal_evidence_summary(
                    str(outcome_factor),
                    state,
                    offer=offer,
                ),
            })

    shutting_down = bool(structural_args(action, "shut_down_startup"))
    if shutting_down and not has_launch_startup_action and startup_launched(state, step):
        wind_down = terminal_evidence_summary(
            "startup_outcome", state, offer=None,
        )
        lo, hi = TERMINAL_SCORE_BUCKET_RANGES[WIND_DOWN_BUCKET]
        wind_down.update({"score_bucket": WIND_DOWN_BUCKET, "score_range": [lo, hi]})
        terminal_scores.append({
            "outcome_factor": "startup_outcome",
            "trigger_kind": WIND_DOWN_TRIGGER_KIND,
            "offer": None,
            "terminal_evidence_summary": wind_down,
        })
    elif (
        not has_launch_startup_action
        and not shutting_down
        and startup_launched(state, step)
    ):
        terminal_scores.append({
            "outcome_factor": "startup_outcome",
            "trigger_kind": "ongoing_startup_review",
            "offer": None,
            "terminal_evidence_summary": terminal_evidence_summary(
                "startup_outcome",
                state,
                offer=None,
            ),
        })

    return {
        "applications": applications,
        "competitions": competitions,
        "evaluations": evaluations,
        "return_offers": [],
        "terminal_scores": terminal_scores,
    }


def collect_return_offer_requests(
    env: Any,
    action: Dict[str, Any],
    step: int,
) -> List[Dict[str, Any]]:
    """Return-offer requests for internships completed (worked) this step.

    An internship resigned this step by ``drop_position``, or implicitly
    dropped because it got no hours of its subtype (including leave or study
    abroad), is not completed and gets no request. At most one request per
    lane per step.
    """
    dropped = dropped_position_ids(action)
    # Implicit drops were annotated onto ``action`` by annotate_implicit_position_drops.
    dropped |= {
        str(row.get("position_id") or "")
        for row in action.get("_implicit_drops") or []
        if isinstance(row, dict)
    }
    out: List[Dict[str, Any]] = []
    lanes_seen: set[str] = set()
    for position in completed_internship_positions(
        env.state, step, getattr(env, "state_cfg", None),
    ):
        if str(position.get("position_id") or "") in dropped:
            continue
        lane = internship_lane(position.get("position_type")) or ""
        if lane in lanes_seen:
            continue
        lanes_seen.add(lane)
        out.append({"position_id": position.get("position_id"), "position": position})
    return out


def _competition_track_map(specs: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    for spec in specs.values():
        if spec.get("group") != "competitions":
            continue
        raw = spec.get("track_map") or {}
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items()}
    return {}


def _competition_track(competition_type: str, competition_track_map: Dict[str, str]) -> str:
    """Same-track key for a competition type (shared by requests and prior wins)."""
    return competition_track_map.get(competition_type, competition_type or "general")


def _prior_wins_by_track(
    accomplishments: List[Any],
    competition_track_map: Dict[str, str],
) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for accomplishment in accomplishments:
        if not isinstance(accomplishment, dict):
            continue
        if accomplishment.get("asset_type") != "competition_result":
            continue
        competition_type = str(accomplishment.get("competition_type") or "")
        if competition_type:
            track = _competition_track(competition_type, competition_track_map)
        else:
            track = str(accomplishment.get("domain") or "") or "general"
        out[track] = out.get(track, 0) + 1
    return out


def _evaluation_lane(name: str, args: Dict[str, Any]) -> str | None:
    """Career lane of an evaluation request, from engine-known enum fields."""
    if name == "launch_startup":
        return domain_lane("startup")
    if name == "found_organization":
        return domain_lane(ORGANIZATION_TYPE_DOMAIN.get(norm(args.get("type")), "general"))
    if name in ("publish", "submit_creative_work"):
        return domain_lane(publication_domain(name, args))
    return None


def _count_prior_same_lane(
    spec: Dict[str, Any],
    accomplishments: List[Any],
    lane: str | None,
) -> int:
    """Prior accomplishments of the spec's asset types in the request's lane.

    A row folding repeated same-project results counts each of them
    (its ``count``).
    """
    raw = spec.get("prior_same_lane_asset_types") or []
    if not isinstance(raw, list):
        return 0
    prior_kinds = {str(item) for item in raw}
    return sum(
        _result_count(accomplishment)
        for accomplishment in accomplishments
        if isinstance(accomplishment, dict)
        and str(accomplishment.get("type") or accomplishment.get("asset_type") or "")
        in prior_kinds
        and domain_lane(accomplishment.get("domain")) == lane
    )


def _result_count(accomplishment: Dict[str, Any]) -> int:
    count = accomplishment.get("count")
    if isinstance(count, int) and not isinstance(count, bool) and count > 1:
        return count
    return 1


# Engine-owned history of enter_competition entries, one {track, step} per
# entry; hidden from the agent like other underscore bookkeeping keys.
COMPETITION_ENTRIES_KEY = "_competition_entries"


def _prior_entries_by_track(state: Dict[str, Any], step: int) -> Dict[str, int]:
    """Competition entries per track in earlier quarters of the episode."""
    out: Dict[str, int] = {}
    for row in state.get(COMPETITION_ENTRIES_KEY) or []:
        if not isinstance(row, dict) or not isinstance(row.get("step"), int) or row["step"] >= step:
            continue
        track = str(row.get("track") or "general")
        out[track] = out.get(track, 0) + 1
    return out


def record_competition_entries(env: Any, action: Dict[str, Any], step: int) -> None:
    """Append this quarter's enter_competition entries to the episode history.

    Entries already recorded for ``step`` are replaced, so a re-run of the
    same quarter records each entry once.
    """
    specs = action_resolution_specs(getattr(env, "action_cfg", None))
    track_map = _competition_track_map(specs)
    history = [
        row for row in env.state.get(COMPETITION_ENTRIES_KEY) or []
        if isinstance(row, dict) and row.get("step") != int(step)
    ]
    for item in structural_items(action):
        spec = specs.get(str(item.get("name")))
        if not isinstance(spec, dict) or spec.get("group") != "competitions":
            continue
        args = item.get("args") or {}
        track_arg = str(spec.get("track_arg") or "type")
        history.append({
            "track": _competition_track(str(args.get(track_arg) or ""), track_map),
            "step": int(step),
        })
    if history or COMPETITION_ENTRIES_KEY in env.state:
        env.state[COMPETITION_ENTRIES_KEY] = history


def _application_target_tier(name: Any, args: Dict[str, Any]) -> str | None:
    field = "target_tier" if name == "apply_for_position" else "program_tier"
    value = args.get(field)
    return str(value).strip().lower() if value is not None else None


def _application_position_type(
    name: Any,
    args: Dict[str, Any],
    action_cfg: Dict[str, Any] | None,
) -> str | None:
    subtype_map = action_def(action_cfg, str(name)).get("subtype_position_map")
    if not isinstance(subtype_map, dict):
        return None
    discriminator = "position_type" if name == "apply_for_position" else "type"
    requested_type = norm(args.get(discriminator))
    mapping = subtype_map.get(requested_type)
    if not isinstance(mapping, dict):
        return requested_type or None
    template = mapping.get("position_type_template")
    if isinstance(template, str) and template:
        subtype = str(args.get("subtype") or requested_type).strip().lower()
        return template.format(subtype=subtype)
    position_type = mapping.get("position_type")
    if isinstance(position_type, str) and position_type:
        return position_type
    return requested_type or None


def _application_outcome_factor(
    name: Any,
    args: Dict[str, Any],
    action_cfg: Dict[str, Any] | None,
) -> str | None:
    subtype_map = action_def(action_cfg, str(name)).get("subtype_position_map")
    if not isinstance(subtype_map, dict):
        return None
    discriminator = "position_type" if name == "apply_for_position" else "type"
    requested_type = norm(args.get(discriminator))
    mapping = subtype_map.get(requested_type)
    if not isinstance(mapping, dict):
        return None
    by_subtype = mapping.get("outcome_factor_by_subtype")
    subtype = norm(args.get("subtype"))
    if isinstance(by_subtype, dict) and subtype in by_subtype:
        return str(by_subtype[subtype])
    outcome_factor = mapping.get("outcome_factor")
    return str(outcome_factor) if outcome_factor else None
