"""Engine-built offer rows: ids, commitments, schedules, and expiry.

Shared by every offer-producing path; also materializes cold inbound and
return offers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from fuzzy_bench.runtime.issues import ValidationIssue, issue

from ..common import canonical_offer_tier, list_bucket
from ..offer_rows import (
    build_offer_row,
    committed_weekly_hours as _committed_weekly_hours,
    internship_hours_repair_warning,
    repair_internship_hours,
    validate_offer_row,
)
from ..positions import (
    canonicalize_position_type,
    engine_committed_action,
    split_position_type,
)
from ..evidence.terminal import strong_evidence_record
from ..quarters import DEFAULT_EPISODE_LENGTH, school_admit_expires_at_step
from ..schema_config import offer_semantics
from ._meta import record_events, rejected_event

# Plugin attribute holding the start-of-quarter strong evidence record
# (``evidence.terminal.strong_evidence_record``); ``None`` when hardcoded rules are disabled.
STRONG_EVIDENCE_ATTR = "_strong_evidence_at_start"


def start_strong_evidence(env: Any) -> Dict[str, Any] | None:
    """Strong evidence classes per outcome factor at the start of this quarter.

    The plugin records them before dynamics (``None`` when hardcoded rules
    are disabled, so the request block omits the counts); an env without the
    record counts its current state. Only the dynamics prompt's request
    block reads them.
    """
    counts = getattr(env, STRONG_EVIDENCE_ATTR, _MISSING)
    if counts is None:
        return None
    if isinstance(counts, Mapping):
        return dict(counts)
    return strong_evidence_record(getattr(env, "state", None) or {})


_MISSING = object()


def unique_position_id(state: Dict[str, Any], base: str) -> str:
    """Deterministic ``<base>_<n>`` id not used by any offer or position yet.

    Same state and same resolution rows give the same ids, so seeded runs
    replay exactly.
    """
    used = {
        str(row.get("position_id"))
        for key in (
            "pipeline_offers",
            "unsolicited_offers",
            "active_positions",
            "_episode_placement_accepted_positions",
            "accomplishments",
        )
        for row in (state.get(key) or [] if isinstance(state.get(key), list) else [])
        if isinstance(row, dict) and row.get("position_id")
    }
    base = "_".join(part for part in str(base).replace(" ", "_").split("_") if part)
    n = 1
    while f"{base}_{n}" in used:
        n += 1
    return f"{base}_{n}"


def apply_engine_offer_commitment(
    env: Any,
    offer: Dict[str, Any],
    row: Dict[str, Any] | None,
    *,
    label: str,
) -> List[str]:
    """Set engine-owned commitment fields on a position-bearing offer row; return warnings.

    Called only for offers with a ``position_type``; a non-position inbound
    offer gets ``committed_action = {}`` in ``apply_inbound`` instead.
    ``committed_action`` is derived from the position type (and its action's
    ``time_allocation_key``), never copied from the resolver. Internship
    hours are already repaired by ``build_offer_row`` (before its schedule
    normalization, so part-time vs full-time is classified on stored hours);
    the same :func:`~..offer_rows.repair_internship_hours` runs here again as
    a guard for offers built some other way.
    """

    warnings: List[str] = []
    position_type = canonicalize_position_type(
        offer.get("position_type"), domain=offer.get("domain"),
    ) or offer.get("position_type")
    pos_map = getattr(getattr(env, "_plugin", None), "_pos_type_to_ta_key", {}) or {}
    offer["committed_action"] = engine_committed_action(position_type, pos_map)
    repaired = repair_internship_hours(dict(offer, position_type=position_type), row)
    if repaired is None:
        return warnings
    hours = _committed_weekly_hours(offer, row)
    offer["committed_hours_per_week"] = repaired
    warnings.append(internship_hours_repair_warning(label, hours, repaired))
    return warnings


FT_OFFER_QUARTERS_BEFORE_END = 2


def _school_or_next_step_expiry(
    current_step: int,
    outcome_factor: Any,
    state_cfg: Dict[str, Any] | None,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
) -> int:
    """Next-step expiry, or spring of that academic year for a school admit."""
    base = current_step + 1
    semantics = offer_semantics(state_cfg)
    if str(outcome_factor or "") not in semantics["school_outcome_factors"]:
        return base
    return school_admit_expires_at_step(current_step, episode_length)


def application_offer_expires_at_step(
    row: Dict[str, Any],
    current_step: int,
    state_cfg: Dict[str, Any] | None = None,
    episode_length: int = DEFAULT_EPISODE_LENGTH,
) -> int:
    """Expire application offers after their normal one-step response window.

    A school admit instead stays open through the spring of the academic year
    in which it can be answered, then expires.
    """
    return _school_or_next_step_expiry(
        current_step,
        row.get("outcome_factor"),
        state_cfg,
        episode_length,
    )


def _terminal_offer_expires_at_step(
    current_step: int,
    outcome_factor: Any,
    episode_length: int,
    state_cfg: Dict[str, Any] | None = None,
) -> int:
    """Compute ``expires_at_step`` for return / inbound offers.

    Mirrors :func:`application_offer_expires_at_step` but covers the
    return-offer and inbound-offer paths, which build offers directly
    (not via the application resolver).

    Ordinary offers expire at ``current_step + 1``. Offers carrying a
    terminal outcome factor are extended so the agent still has time to
    accept them:

    - **School admits** stay open through the spring quarter of the academic
      year in which they can be answered (steps 3, 7, 11, or 15), then expire.
    - **Career FT outcomes** (tech / finance / consulting / creative job
      placements): extend through senior fall (``episode_length`` minus
      ``FT_OFFER_QUARTERS_BEFORE_END``), inside the FT-accept window (last 4
      quarters by default), like a real offer deadline. Without
      this, a junior-summer return offer (issued at step 8) would expire
      at step 9 — but the FT-accept gate in ``actions.offers`` only
      opens at step 12, making the offer structurally un-acceptable.

    Both outcome sets are read from ``offer_semantics(state_cfg)`` so the
    fix automatically tracks any future addition to those sets.
    """
    base = current_step + 1
    of = str(outcome_factor or "")
    if not of:
        return base
    semantics = offer_semantics(state_cfg)
    school_outcomes = semantics["school_outcome_factors"]
    career_ft_outcomes = semantics["career_ft_outcome_factors"]
    if of in school_outcomes:
        return _school_or_next_step_expiry(
            current_step, of, state_cfg, episode_length,
        )
    if of in career_ft_outcomes:
        # Full-time return and unsolicited job offers stay open through
        # senior fall (two quarters before the end), like real offer
        # deadlines, rather than for the rest of the episode.
        try:
            return max(base, int(episode_length) - FT_OFFER_QUARTERS_BEFORE_END)
        except (TypeError, ValueError):
            return base
    return base


def apply_inbound(
    env: Any,
    transition: Any,
    parsed_inbound: List[Dict[str, Any]],
) -> tuple[ValidationIssue, ...]:
    state = env.state
    current_step = env.step_count + 1
    issues: list[ValidationIssue] = []
    buf = state.get("unsolicited_offers")
    if not isinstance(buf, list):
        buf = []
    invariant_warnings: List[str] = []
    kept: List[Dict[str, Any]] = [offer for offer in buf if isinstance(offer, dict)]
    state["unsolicited_offers"] = kept

    state_cfg = getattr(env, "state_cfg", None)
    episode_length = getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH)
    career_ft_factors = set(offer_semantics(state_cfg)["career_ft_outcome_factors"])
    new_events: List[Dict[str, Any]] = []
    for idx, spec in enumerate(parsed_inbound or []):
        path = f"inbound_offers[{idx}]"
        offer_type = str(spec.get("offer_type") or "").lower()
        tier = str(spec.get("tier") or "").lower()
        outcome_factor = str(spec.get("outcome_factor") or "").strip() or None
        offer, rejection = build_offer_row(
            "inbound_offers",
            spec,
            current_step=current_step,
            episode_length=episode_length,
            path=path,
            career_ft_factors=career_ft_factors,
            warnings=invariant_warnings,
            base={
                "source": str(spec.get("source_brief") or ""),
                "source_action": "world_inbound",
                "position_id": unique_position_id(
                    state, f"pos_{offer_type}_{tier}_{current_step}",
                ),
                "expires_at_step": _terminal_offer_expires_at_step(
                    current_step, outcome_factor, episode_length, state_cfg,
                ),
                "notes": _inbound_notes(spec),
                "created_step": current_step,
            },
        )
        if offer is None:
            reason = rejection.message if rejection is not None else "no offer"
            if rejection is not None:
                issues.append(rejection)
            invariant_warnings.append(f"inbound invariant: dropped inbound row: {reason}")
            new_events.append(rejected_event(
                "world_inbound",
                f"engine rejected inbound offer: {reason}",
                kind="inbound_offer",
            ))
            continue
        if offer.get("position_type"):
            invariant_warnings.extend(apply_engine_offer_commitment(
                env, offer, None, label=f"inbound_offers[{idx}]",
            ))
        else:
            # A non-position offer (mentor, funding, publication_acceptance,
            # ...) commits no weekly work; the resolver's committed_action is
            # never copied.
            offer["committed_action"] = {}
        validated, row_issues = validate_offer_row(offer, path=f"inbound_offers[{idx}]", current_step=current_step, episode_length=episode_length)
        if validated is None:
            issues.extend(row_issues)
            new_events.append({
                "action": "world_inbound",
                "outcome": "rejected",
                "kind": "inbound_offer",
                "reason": "engine rejected inbound offer: "
                + "; ".join(item.message for item in row_issues),
            })
            continue
        kept.append(validated)
        new_events.append({
            "action": "world_inbound",
            "outcome": "offered",
            "kind": "inbound_offer",
            "position_id": validated["position_id"],
            "tier": validated["tier"],
            "reason": str(spec.get("reason") or ""),
        })

    record_events(transition, new_events, invariant_warnings)
    return tuple(issues)


def _inbound_notes(spec: Dict[str, Any]) -> str:
    """Engine-built note. The resolver's reasoning stays out of agent view."""
    bits = [
        f"tier={spec.get('tier', '')}",
        f"offer_type={spec.get('offer_type', '')}",
    ]
    if spec.get("domain"):
        bits.append(f"domain={spec['domain']}")
    return " | ".join(bits)


def apply_return_offers(
    env: Any,
    transition: Any,
    resolved: List[Dict[str, Any]],
    current_step: int,
) -> tuple[ValidationIssue, ...]:
    if not resolved:
        return ()

    state = env.state
    state_cfg = getattr(env, "state_cfg", None)
    episode_length = getattr(env, "episode_length", DEFAULT_EPISODE_LENGTH)
    pipeline_offers = list_bucket(state, "pipeline_offers")
    issues: list[ValidationIssue] = []
    new_events: List[Dict[str, Any]] = []

    career_ft_factors = set(offer_semantics(state_cfg)["career_ft_outcome_factors"])
    warnings: List[str] = []
    for decision in resolved:
        position_id = str(decision.get("position_id") or "")
        if decision.get("outcome") != "offered":
            new_events.append(rejected_event(
                "do_internship",
                decision.get("reason", "") or "no return offer",
                kind="return_offer",
            ))
            continue
        tier = decision.get("tier")
        domain = decision["domain"]
        position = decision.get("position") or {}
        source_company = (
            position.get("org")
            or position.get("source")
            or "firm"
        )
        is_job = split_position_type(decision.get("position_type"))[0] == "job"
        outcome_factor = str(decision.get("outcome_factor") or "").strip() or None
        rejection = None
        if is_job and outcome_factor not in career_ft_factors:
            rejection = (
                "a full-time return job must carry a declared career outcome_factor "
                f"in {sorted(career_ft_factors)}; got {outcome_factor!r}"
            )
        elif not is_job and outcome_factor:
            warnings.append(
                f"return_offers[{position_id}]: dropped outcome_factor={outcome_factor!r} "
                "from a nonterminal return internship"
            )
            outcome_factor = None
        if rejection is None and canonical_offer_tier(tier) is None:
            rejection = f"offered return rows need a tier; got {tier!r}"
        if rejection is not None:
            issues.append(issue(rejection, path=f"return_offers[{position_id}]", code="bad_return_offer"))
            warnings.append(f"return_offers[{position_id}]: {rejection}")
            new_events.append(rejected_event(
                "do_internship",
                f"engine rejected return offer: {rejection}",
                kind="return_offer",
            ))
            continue
        # A dropped nonterminal outcome_factor is gone before canonicalization.
        offer, rejection = build_offer_row(
            "return_offers",
            {**decision, "outcome_factor": outcome_factor},
            current_step=current_step,
            episode_length=episode_length,
            path=f"return_offers[{position_id}]",
            warnings=warnings,
            base={
                "source": f"{tier} return offer from {source_company}",
                "source_action": "do_internship",
                "target_tier": tier,
                "position_id": unique_position_id(state, f"pos_return_{domain}_{current_step}"),
                "expires_at_step": _terminal_offer_expires_at_step(
                    current_step, outcome_factor, episode_length, state_cfg,
                ),
                "notes": (
                    "return offer from completed internship "
                    f"position_id={position.get('position_id')}"
                ),
                "created_step": current_step,
            },
        )
        if offer is None:
            reason = rejection.message if rejection is not None else "no offer"
            if rejection is not None:
                issues.append(rejection)
            warnings.append(f"return_offers[{position_id}]: {reason}")
            new_events.append(rejected_event(
                "do_internship",
                f"engine rejected return offer: {reason}",
                kind="return_offer",
            ))
            continue
        warnings.extend(apply_engine_offer_commitment(
            env, offer, None, label=f"return_offers[{position_id}]",
        ))
        validated, row_issues = validate_offer_row(
            offer,
            path=f"return_offers[{position_id}]",
            current_step=current_step, episode_length=episode_length,
        )
        if validated is None:
            issues.extend(row_issues)
            new_events.append({
                "action": "do_internship",
                "outcome": "rejected",
                "kind": "return_offer",
                "reason": "engine rejected return offer: "
                + "; ".join(item.message for item in row_issues),
            })
            continue
        pipeline_offers.append(validated)
        new_events.append({
            "action": "do_internship",
            "outcome": "offered",
            "kind": "return_offer",
            "position_id": validated["position_id"],
            "tier": validated["tier"],
            "reason": decision.get("reason", ""),
        })

    record_events(transition, new_events, warnings)
    return tuple(issues)
