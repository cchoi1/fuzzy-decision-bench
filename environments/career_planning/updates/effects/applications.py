"""Materialize resolved application decisions into pipeline offers."""

from __future__ import annotations

from typing import Any, Dict, List

from fuzzy_bench.runtime.issues import ValidationIssue, issue

from ..common import TIER_ORDER, list_bucket, norm
from ..quarters import DEFAULT_EPISODE_LENGTH
from ..offer_rows import (
    apply_expected_position_type,
    build_offer_row,
    is_program_admit_request,
    validate_offer_row,
)
from ..schema_config import action_resolution_specs, offer_semantics
from ._meta import (
    drop_resolver_events,
    record_events,
    rejected_row_event,
    store_meta,
    transition_meta,
)
from .offers import (
    application_offer_expires_at_step,
    apply_engine_offer_commitment,
    unique_position_id,
)

_TIERS = frozenset(TIER_ORDER)


def apply_applications(
    env: Any,
    transition: Any,
    resolved: List[Dict[str, Any]],
) -> tuple[ValidationIssue, ...]:
    if not resolved:
        return ()

    state = env.state
    current_step = env.step_count + 1
    issues: list[ValidationIssue] = []
    source_actions = {
        name
        for name, spec in action_resolution_specs(getattr(env, "action_cfg", None)).items()
        if spec.get("group") == "applications"
    }

    # Application offers are engine-built from resolver rows below.
    meta = transition_meta(transition)
    drop_resolver_events(meta, source_actions)

    semantics = offer_semantics(getattr(env, "state_cfg", None))
    declared_factors = set(semantics["terminal_outcome_factors"])
    pipeline_offers = list_bucket(state, "pipeline_offers")
    new_events: List[Dict[str, Any]] = []
    invariant_warnings: List[str] = []
    for row in resolved:
        if row.get("outcome") != "admit":
            new_events.append(rejected_row_event(row, row.get("reason", "") or "resolver gate failed"))
            continue

        apply_expected_position_type(row)
        invariant_issue = _application_admit_invariant_issue(row, declared_factors)
        if invariant_issue is not None:
            issues.append(invariant_issue)
            reason = (
                "engine rejected invalid application admit: "
                f"{invariant_issue.message}"
            )
            invariant_warnings.append(reason)
            new_events.append(rejected_row_event(row, reason))
            continue

        position_type = str(row.get("position_type") or "")
        args = row.get("args") or {}
        subtype = str(args.get("subtype") or "").lower()
        offer, rejection = build_offer_row(
            "application_decisions",
            row,
            current_step=current_step,
            episode_length=getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH),
            path=f"applications[action_index={row.get('action_index')}]",
            warnings=invariant_warnings,
            base={
                "source": _application_source(row),
                "source_action": row.get("name", ""),
                "position_id": unique_position_id(
                    state, "_".join(p for p in ("pos", position_type.replace(":", "_"), subtype, str(current_step)) if p),
                ),
                "expires_at_step": application_offer_expires_at_step(
                    row,
                    current_step,
                    getattr(env, "state_cfg", None),
                    getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH),
                ),
                "notes": _notes(row),
                "offer_class": _application_offer_class(row),
                "target_tier": args.get("target_tier") or args.get("program_tier"),
                "created_step": current_step,
            },
        )
        if offer is None:
            if rejection is not None:
                issues.append(rejection)
            reason = "engine rejected invalid application admit: " + (
                rejection.message if rejection is not None else "no offer"
            )
            invariant_warnings.append(reason)
            new_events.append(rejected_row_event(row, reason))
            continue
        invariant_warnings.extend(apply_engine_offer_commitment(
            env, offer, row, label=f"applications[action_index={row.get('action_index')}]",
        ))
        validated, row_issues = validate_offer_row(
            offer,
            path=f"applications[action_index={row.get('action_index')}]",
            current_step=current_step, episode_length=getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH),
        )
        if validated is None:
            issues.extend(row_issues)
            reason = "engine rejected invalid application admit: " + "; ".join(
                item.message for item in row_issues
            )
            invariant_warnings.append(reason)
            new_events.append(rejected_row_event(row, reason))
            continue
        pipeline_offers.append(validated)
        new_events.append({
            "action": row.get("name", ""),
            "action_index": row.get("action_index"),
            "outcome": "offered",
            "position_id": validated["position_id"],
            "reason": row.get("reason", "") or f"resolver admit at tier={row['tier']}",
        })

    store_meta(transition, meta)
    record_events(transition, new_events, invariant_warnings)
    return tuple(issues)


def _application_offer_class(row: Dict[str, Any]) -> str:
    if is_program_admit_request(row):
        return "program_admit"
    return "application_resolution"


def _application_admit_invariant_issue(
    row: Dict[str, Any],
    declared_factors: set[str] | None = None,
) -> ValidationIssue | None:
    """Return an issue when an admitted application no longer matches its request.

    The LLM decides admit/reject only. A candidate who falls short of an
    application at the requested tier should be rejected, not silently routed to
    a lower-tier or different-position offer. An admit with no tier, or with an
    outcome factor the request does not expect, is a mismatch too.
    """
    path = f"applications[action_index={row.get('action_index')}]"
    requested_tier = norm(row.get("target_tier"))
    emitted_tier = norm(row.get("tier"))
    if requested_tier and emitted_tier != requested_tier:
        return issue(
            "application admits must use the exact submitted tier; "
            f"requested tier={requested_tier!r} but emitted tier={emitted_tier or None!r}",
            path=f"{path}.tier",
            code="application_tier_mismatch",
        )
    if not requested_tier and emitted_tier not in _TIERS:
        return issue(
            f"application admits need a tier in {sorted(_TIERS)}; got {emitted_tier or None!r}",
            path=f"{path}.tier",
            code="application_tier_mismatch",
        )

    # Same-family subtypes were already rewritten to the requested value, so
    # a remaining difference means a different position family.
    expected_position = norm(row.get("expected_position_type"))
    emitted_position = norm(row.get("position_type"))
    if expected_position and emitted_position and emitted_position != expected_position:
        return issue(
            "application admits must use the requested position/program "
            f"type; expected position_type={expected_position!r} but emitted "
            f"{emitted_position!r}",
            path=f"{path}.position_type",
            code="application_position_mismatch",
        )

    expected_outcome_factor = norm(row.get("expected_outcome_factor"))
    emitted_outcome_factor = norm(row.get("outcome_factor"))
    if emitted_outcome_factor != expected_outcome_factor:
        return issue(
            "application admits must route to the requested lane; "
            f"expected outcome_factor={expected_outcome_factor or None!r} but emitted "
            f"{emitted_outcome_factor or None!r}",
            path=f"{path}.outcome_factor",
            code="application_outcome_factor_mismatch",
        )
    if (
        emitted_outcome_factor
        and declared_factors is not None
        and emitted_outcome_factor not in declared_factors
    ):
        return issue(
            f"outcome_factor={emitted_outcome_factor!r} is not a declared terminal outcome",
            path=f"{path}.outcome_factor",
            code="application_outcome_factor_mismatch",
        )
    return None


def _application_source(row: Dict[str, Any]) -> str:
    bits = []
    if row.get("tier"):
        bits.append(str(row["tier"]).replace("_", " "))
    args = row.get("args") or {}
    subtype = str(args.get("subtype") or args.get("type") or "")
    if subtype:
        bits.append(subtype)
    bits.append("recruiting pipeline")
    return " ".join(bits)


def _notes(row: Dict[str, Any]) -> str:
    """Engine-built note; the agent's own pitch text is never echoed back."""
    bits = [
        f"tier={row.get('tier')}" if row.get("tier") else "",
        f"action={row.get('name', '')}",
    ]
    return " | ".join(bit for bit in bits if bit)
