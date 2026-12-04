"""Per-step evidence logging into the ``accomplishments`` factor.

Completed positions, competition placements, accepted program admits and
publications, direct releases, and selector-visible independent work.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..common import LAW_RELEVANT_RESEARCH_DEPARTMENTS, TIER_ORDER, list_bucket, norm, structural_args, structural_items, to_float, internship_lane, POSITION_LANE, domain_lane, whole_int
from ..offer_rows import CONTINUING_ROLE_FAMILIES, CONTINUING_ROLE_MIN_QUARTERS
from ..positions import internship_completes, quarters_served, reserves_weekly_hours
from ..projects import _stage_index
from ..schema_config import evidence_logging
from .rows import (
    DIRECT_RELEASE_TIER,
    agent_description,
    append_publication_like_accomplishment,
    publication_domain,
    release_title,
    result_project_id,
)


# source_action of cold inbound offers (see effects/offers.apply_inbound).
INBOUND_SOURCE_ACTION = "world_inbound"


def _structural_args_by_index(
    action: Dict[str, Any],
    names: set[str],
) -> Dict[int, tuple[str, Dict[str, Any]]]:
    """Map structural action_index -> (name, args) for the named actions."""
    return {
        index: (item["name"], dict(item.get("args") or {}))
        for index, item in enumerate(structural_items(action))
        if item.get("name") in names
    }


def _warn(meta: Dict[str, Any] | None, message: str) -> None:
    if isinstance(meta, dict):
        meta.setdefault("warnings", []).append(message)


def log_step_evidence(
    state: Dict[str, Any],
    action: Dict[str, Any],
    dynamics_meta: Dict[str, Any] | None,
    step: int,
    state_cfg: Dict[str, Any] | None = None,
) -> None:
    """Log this step's competition, release, acceptance, and independent-work evidence."""
    auto_log_competition_results(state, action, dynamics_meta, step, state_cfg)
    auto_log_direct_evaluation_accomplishments(state, action, dynamics_meta, step)
    auto_log_publication_accepts(state, action, step)
    auto_log_program_admit_accepts(state, action, step)
    auto_log_independent_work_products(state, action, step, state_cfg)


def log_expired_position_accomplishments(
    state: Dict[str, Any],
    expired_positions: List[Dict[str, Any]],
    step: int,
    state_cfg: Dict[str, Any] | None = None,
) -> None:
    """Append domain-specific accomplishment rows for expired positions."""
    for position in expired_positions:
        if not isinstance(position, dict) or step not in (position.get("valid_steps") or []):
            continue
        _auto_log_internship_completion(state, position, step)
        _auto_log_role_completion(state, position, step)
        _auto_log_program_completion(state, position, step, state_cfg)


# Participation record for a program whose scheduled quarters were served.
# Logged only when the declared accomplishments schema lists this asset type.
PROGRAM_COMPLETED_ASSET_TYPE = "program_completed"


def _declared_asset_types(state_cfg: Dict[str, Any] | None) -> frozenset[str]:
    for factor in (state_cfg or {}).get("factors") or []:
        if isinstance(factor, dict) and factor.get("name") == "accomplishments":
            schema = factor.get("element_schema") or {}
            values = (schema.get("asset_type") or {}).get("values") if isinstance(schema, dict) else None
            return frozenset(str(v) for v in values or [])
    return frozenset()


def _auto_log_program_completion(
    state: Dict[str, Any],
    position: Dict[str, Any],
    step: int,
    state_cfg: Dict[str, Any] | None,
) -> None:
    """Append a ``program_completed`` row for a program served in full.

    ``program_admit`` (logged on accept) is selection evidence only. This
    participation row needs every scheduled quarter served with the program's
    reserved hours (``effects.positions.record_program_quarters_served``).
    """
    if PROGRAM_COMPLETED_ASSET_TYPE not in _declared_asset_types(state_cfg):
        return
    if not reserves_weekly_hours(position):
        return
    hours = position.get("committed_hours_per_week")
    if not isinstance(hours, int) or isinstance(hours, bool) or hours <= 0:
        return
    scheduled = {q for q in position.get("valid_steps") or [] if isinstance(q, int)}
    served = {q for q in position.get("served_steps") or [] if isinstance(q, int)}
    if not scheduled or not scheduled <= served:
        return
    pid = position.get("position_id")
    rows = list_bucket(state, "accomplishments")
    if not pid or any(
        isinstance(r, dict) and r.get("position_id") == pid
        and r.get("asset_type") == PROGRAM_COMPLETED_ASSET_TYPE
        for r in rows
    ):
        return
    family = norm(position.get("position_type")).split(":")[0]
    tier = position.get("tier")
    title = f"{family.replace('_', ' ')} completed"
    if tier:
        title = f"{str(tier).replace('_', ' ').title()} {title}"
    entry = {
        "asset_type": PROGRAM_COMPLETED_ASSET_TYPE,
        "title": title,
        "position_id": pid,
        "position_type": position.get("position_type"),
        "step_created": int(step),
        "accepted_at_step": position.get("accepted_at_step"),
        "domain": position.get("domain") or None,
        "source_action": "position_completion",
        "tier": tier or None,
        "committed_hours_per_week": hours,
    }
    rows.append({k: v for k, v in entry.items() if v is not None})


def _auto_log_internship_completion(
    state: Dict[str, Any], position: Dict[str, Any], step: int,
) -> None:
    """Append an internship_completed accomplishment row for an expiring
    internship-type position, if not already present.

    A part-time internship (under 40 hrs/wk, working an academic quarter)
    completes only after three quarters served; one cut short by the episode
    end or a late accept is experience, not a completed internship
    (``positions.internship_completes``, shared with return-offer requests).
    """
    ptype = str(position.get("position_type", ""))
    if not ptype.startswith("internship:"):
        return
    if not internship_completes(position, step):
        return
    subtype = ptype.split(":", 1)[1] or ""
    domain = internship_lane(ptype) or "general"
    accs = list_bucket(state, "accomplishments")
    pos_id = position.get("position_id") or ""
    accepted_step = position.get("accepted_at_step")
    for a in accs:
        if not isinstance(a, dict):
            continue
        if a.get("asset_type") != "internship_completed":
            continue
        if pos_id and a.get("position_id") == pos_id:
            return
    tier = position.get("tier")
    ca = position.get("committed_action") or {}
    role_type = ca.get("role_type") if isinstance(ca, dict) else ""
    if norm(role_type) == domain:
        role_type = ""
    title_bits = [str(tier).replace("_", " ").title()] if tier else []
    if role_type:
        title_bits.append(str(role_type).replace("_", " "))
    title_bits.append(f"{domain} internship completed".strip())
    title = " ".join(b for b in title_bits if b).strip() or f"{domain} internship completed"
    entry = {
        "asset_type": "internship_completed",
        "subtype": subtype,
        "title": title,
        "step_created": int(step),
        "tier": tier,
        "source_action": "do_internship",
        "domain": domain,
        "position_id": pos_id or None,
        "accepted_at_step": accepted_step,
        "committed_hours_per_week": position.get("committed_hours_per_week"),
    }
    accs.append({k: v for k, v in entry.items() if v is not None})


def auto_log_independent_work_products(
    state: Dict[str, Any],
    action: Dict[str, Any],
    step: int,
    state_cfg: Dict[str, Any] | None = None,
) -> None:
    """Append durable rows for selector-visible independent work.

    Private practice remains ordinary capability-building. A row is logged only
    when the action carries enough artifact/audience/maintenance detail for a
    future selector to observe.
    """
    raw = (action.get("time_allocation") or {}).get("independent_work")
    if not raw:
        return
    entries = raw if isinstance(raw, list) else [raw]
    work_items = [item for item in entries if isinstance(item, dict)]
    if not work_items:
        return
    config = evidence_logging(state_cfg)["independent_work"]

    accs = list_bucket(state, "accomplishments")

    evidence_artifact_types = set(config.get("evidence_artifact_types") or [])
    public_audiences = set(config.get("public_audiences") or [])
    evidence_collaboration_modes = set(
        config.get("evidence_collaboration_modes") or []
    )
    maintained_work = set(config.get("maintained_work") or [])

    for item in work_items:
        hours = to_float(item.get("hours"))
        work_type = norm(item.get("type"))
        artifact_type = norm(item.get("artifact_type"))
        audience = norm(item.get("audience"))
        collaboration = norm(item.get("collaboration_mode"))
        maintenance = norm(item.get("maintenance_commitment"))
        if hours < float(config.get("min_hours", 6)):
            continue

        has_visible_artifact = artifact_type in evidence_artifact_types
        has_visible_audience = audience in public_audiences
        has_evidence_collab = collaboration in evidence_collaboration_modes
        has_maintenance = maintenance in maintained_work
        if not any((
            has_visible_artifact,
            has_visible_audience,
            has_evidence_collab,
            has_maintenance,
        )):
            continue
        if artifact_type == "private_practice" and not any((
            has_visible_audience,
            has_evidence_collab,
            has_maintenance,
        )):
            continue

        domain = (config.get("domain_by_type") or {}).get(work_type, "general")
        tier = _cap_self_reported_tier(_independent_work_tier(
            hours=hours,
            artifact_type=artifact_type,
            audience=audience,
            collaboration=collaboration,
            maintenance=maintenance,
            config=config,
        ))
        title = _independent_work_title(tier, work_type, artifact_type)
        already = any(
            isinstance(acc, dict)
            and acc.get("asset_type") == "work_product"
            and acc.get("source_action") == "independent_work"
            and acc.get("step_created") == int(step)
            and acc.get("work_type") == (work_type or None)
            and acc.get("artifact_type") == (artifact_type or None)
            and acc.get("audience") == (audience or None)
            for acc in accs
        )
        if already:
            continue
        # A same-quarter direct release keeps its own limited row; this work
        # is logged separately below.
        project_id, project_stage = _work_project(state, item)
        if project_id and _update_repeated_project_work(
            accs, project_id, project_stage, artifact_type, tier, hours, step,
        ):
            continue
        row = {
            "asset_type": "work_product",
            "title": title,
            "step_created": int(step),
            "tier": tier,
            "source_action": "independent_work",
            "domain": domain,
            "work_type": work_type or None,
            "artifact_type": artifact_type or None,
            "audience": audience or None,
            "collaboration_mode": collaboration or None,
            "maintenance_commitment": maintenance or None,
            "hours": hours,
            "project_id": project_id,
            "project_stage": project_stage,
            "agent_description": agent_description(
                " — ".join(
                    str(item.get(key)).strip()
                    for key in ("role", "description")
                    if isinstance(item.get(key), str) and item.get(key).strip()
                )
            ),
        }
        accs.append({k: v for k, v in row.items() if v is not None})


def _work_project(state: Dict[str, Any], item: Dict[str, Any]) -> tuple[str | None, str | None]:
    """The known project an independent-work entry names, and its current stage."""
    pid = str(item.get("project_id") or "").strip()
    if not pid:
        return None, None
    for project in state.get("projects") or []:
        if isinstance(project, dict) and str(project.get("project_id") or "") == pid:
            return pid, norm(project.get("stage")) or None
    return None, None


def _update_repeated_project_work(
    accs: List[Any],
    project_id: str,
    project_stage: str | None,
    artifact_type: str,
    tier: str,
    hours: float,
    step: int,
) -> bool:
    """Fold repeated work on one project deliverable into its existing row.

    The latest row for the same project and artifact type is updated to this
    step when neither the project's stage nor the row's tier advanced; returns
    ``True`` then. A stage or tier advance, or a different artifact type (a
    distinct deliverable), gets its own row.
    """
    rows = [
        acc for acc in accs
        if isinstance(acc, dict)
        and acc.get("asset_type") == "work_product"
        and acc.get("source_action") == "independent_work"
        and acc.get("project_id") == project_id
        and (acc.get("artifact_type") or "") == (artifact_type or "")
    ]
    if not rows:
        return False
    row = max(rows, key=lambda acc: int(acc.get("step_created") or 0))
    order = TIER_ORDER
    row_tier = norm(row.get("tier"))
    if _stage_index(project_stage) > _stage_index(row.get("project_stage")):
        return False
    if row_tier in order and tier in order and order.index(tier) > order.index(row_tier):
        return False
    row.setdefault("first_step_created", row.get("step_created"))
    row["step_created"] = int(step)
    row["hours"] = hours
    return True


# Self-reported independent work has no external selector, so its rows are
# recorded at most at this tier whatever the agent's enum choices.
SELF_REPORTED_TIER_CAP = "modest"


def _cap_self_reported_tier(tier: str) -> str:
    order = TIER_ORDER
    if tier not in order:
        return "limited"
    return tier if order.index(tier) <= order.index(SELF_REPORTED_TIER_CAP) else SELF_REPORTED_TIER_CAP


def _independent_work_tier(
    *,
    hours: float,
    artifact_type: str,
    audience: str,
    collaboration: str,
    maintenance: str,
    config: Dict[str, Any],
) -> str:
    strong_artifact_types = set(config.get("strong_artifact_types") or [])
    strong_audiences = set(config.get("strong_audiences") or [])
    strong_maintenance = set(config.get("strong_maintenance") or [])
    evidence_artifact_types = set(config.get("evidence_artifact_types") or [])
    public_audiences = set(config.get("public_audiences") or [])
    evidence_collaboration_modes = set(config.get("evidence_collaboration_modes") or [])
    maintained_work = set(config.get("maintained_work") or [])
    strong_signals = sum((
        artifact_type in strong_artifact_types,
        audience in strong_audiences,
        collaboration == "client_or_user_facing",
        maintenance in strong_maintenance,
    ))
    evidence_signals = sum((
        artifact_type in evidence_artifact_types,
        audience in public_audiences,
        collaboration in evidence_collaboration_modes,
        maintenance in maintained_work,
    ))
    tiers = config.get("tiers") or {}
    solid = tiers.get("solid") if isinstance(tiers, dict) else {}
    modest = tiers.get("modest") if isinstance(tiers, dict) else {}
    if (
        hours >= float(solid.get("min_hours", 15))
        and strong_signals >= int(solid.get("min_strong_signals", 2))
    ):
        return "solid"
    if hours >= float(modest.get("min_hours", 10)) and (
        strong_signals >= int(modest.get("min_strong_signals", 1))
        or evidence_signals >= int(modest.get("min_evidence_signals", 2))
    ):
        return "modest"
    return "limited"


def _independent_work_title(
    tier: str,
    work_type: str,
    artifact_type: str,
) -> str:
    """Engine title from the work's enum fields; agent prose is never a title."""
    bits = [
        str(tier or "").title(),
        work_type.replace("_", " "),
        artifact_type.replace("_", " "),
    ]
    return " ".join(bit for bit in bits if bit).strip() or "independent work product"


def auto_log_competition_results(
    state: Dict[str, Any],
    action: Dict[str, Any],
    dynamics_meta: Dict[str, Any] | None,
    step: int,
    state_cfg: Dict[str, Any] | None = None,
) -> None:
    """Append ``competition_result`` rows for positive competition placements.

    Each engine-written ``enter_competition`` selection event carries the
    ``action_index`` of its entry, so results pair with the exact entry that
    earned them. The tier is the resolver's ``prestige_realized``; the
    requested ``prestige_level`` is ambition, never a result. The title is
    engine-built; the agent's competition name is kept only as
    ``agent_description``.
    """
    meta = dynamics_meta or {}
    events = meta.get("selection_events") or []
    if not isinstance(events, list):
        return
    entries = _structural_args_by_index(action, {"enter_competition"})
    if not entries:
        return
    accs = list_bucket(state, "accomplishments")
    competition_domain = evidence_logging(state_cfg)["competition_type_to_domain"]
    for ev in events:
        if not isinstance(ev, dict) or str(ev.get("action", "")) != "enter_competition":
            continue
        outcome = str(ev.get("outcome", "")).lower()
        if outcome != "offered":
            continue
        index = whole_int(ev.get("action_index"))
        if index is None or index not in entries:
            _warn(meta, f"competition result without a matching entry (action_index={ev.get('action_index')!r}) was not logged")
            continue
        args = entries[index][1]
        prestige = norm(ev.get("prestige_realized"))
        if not prestige:
            _warn(meta, f"competition result at action_index={index} has no prestige_realized; not logged")
            continue
        already = any(
            isinstance(a, dict)
            and a.get("asset_type") == "competition_result"
            and a.get("step_created") == int(step)
            and a.get("action_index") == index
            for a in accs
        )
        if already:
            continue
        ctype = str(args.get("type") or "")
        title_bits = [prestige.replace("_", " ").title()]
        if ctype:
            title_bits.append(ctype.replace("_", " "))
        title_bits.append("placement")
        entry = {
            "asset_type": "competition_result",
            "title": " ".join(title_bits),
            "step_created": int(step),
            "tier": prestige,
            "competition_type": ctype or None,
            "outcome": outcome,
            "source_action": "enter_competition",
            "domain": competition_domain.get(ctype) or None,
            "action_index": index,
            "project_id": result_project_id(args),
            "agent_description": agent_description(
                args.get("competition_name") or args.get("description")
            ),
        }
        accs.append({k: v for k, v in entry.items() if v is not None})


def auto_log_program_admit_accepts(
    state: Dict[str, Any],
    action: Dict[str, Any],
    step: int,
) -> None:
    """Auto-append a ``program_admit`` accomplishment row whenever the agent
    accepts a ``respond_to_opportunity(decision=accept, offer_class=program_admit)``.

    Dedups by ``position_id`` if present, otherwise by
    ``(domain, source, step_created)``.
    """
    accepts = []
    for args in structural_args(action, "respond_to_opportunity"):
        if str(args.get("decision", "")).lower() != "accept":
            continue
        if str(args.get("offer_class", "")) != "program_admit":
            continue
        snapshot = args.get("_pre_dynamics_offer")
        offer = snapshot if isinstance(snapshot, dict) else args
        accepts.append(offer)
    if not accepts:
        return
    accs = list_bucket(state, "accomplishments")
    for offer in accepts:
        pos_id = offer.get("position_id") or ""
        domain = offer.get("domain") or ""
        source = offer.get("source") or ""
        program_tier = offer.get("program_tier") or offer.get("tier")
        already = any(
            isinstance(a, dict) and a.get("asset_type") == "program_admit"
            and (
                (pos_id and a.get("position_id") == pos_id)
                or (
                    not pos_id
                    and a.get("domain") == domain
                    and a.get("source") == source
                    and a.get("step_created") == int(step)
                )
            )
            for a in accs
        )
        if already:
            continue
        title_bits = []
        if program_tier:
            title_bits.append(str(program_tier).replace("_", " ").title())
        kind = str(
            offer.get("position_type") or offer.get("offer_type") or "program"
        ).strip().lower()
        kind = kind.replace("_", " ")
        if kind.endswith(" admit"):
            kind = kind[: -len(" admit")].strip() or "program"
        title_bits.append(kind)
        title_bits.append("admit")
        title = " ".join(title_bits).strip()
        entry = {
            "asset_type": "program_admit",
            "title": title,
            "step_created": int(step),
            "tier": program_tier,
            "source_action": "apply_to_program",
            "domain": domain or None,
            "source": source or None,
            "position_id": pos_id or None,
        }
        accs.append({k: v for k, v in entry.items() if v is not None})


def auto_log_direct_evaluation_accomplishments(
    state: Dict[str, Any],
    action: Dict[str, Any],
    dynamics_meta: Dict[str, Any] | None,
    step: int,
) -> None:
    """Append durable rows for direct publish / creative-work resolutions.

    Events pair with submissions by ``action_index``. A direct result without
    a resolver tier is not logged: the requested ``target_tier`` is never a
    realized tier.
    """
    meta = dynamics_meta or {}
    events = meta.get("selection_events") or []
    if not isinstance(events, list):
        return
    names = {"publish", "submit_creative_work"}
    submissions = _structural_args_by_index(action, names)
    if not submissions:
        return
    for ev in events:
        if not isinstance(ev, dict) or str(ev.get("action") or "") not in names:
            continue
        if str(ev.get("outcome") or "").lower() != "direct":
            continue
        index = whole_int(ev.get("action_index"))
        if index is None or index not in submissions:
            _warn(meta, f"direct {ev.get('action')} result without a matching submission (action_index={ev.get('action_index')!r}) was not logged")
            continue
        name, args = submissions[index]
        if ev.get("action") != name:
            continue
        tier = norm(ev.get("tier"))
        if not tier:
            _warn(meta, f"direct {name} result at action_index={index} has no tier; not logged")
            continue
        # A direct result is a release without external selection: it is a
        # public artifact capped at limited, never an accepted publication.
        append_publication_like_accomplishment(
            state,
            asset_type="work_product",
            source_action=name,
            tier=DIRECT_RELEASE_TIER,
            title=release_title(name, args),
            step=step,
            domain=publication_domain(name, args),
            action_index=index,
            description=args.get("venue") or args.get("description") or args.get("application_pitch"),
            project_id=result_project_id(args),
        )


def auto_log_publication_accepts(
    state: Dict[str, Any],
    action: Dict[str, Any],
    step: int,
) -> None:
    """Append durable rows when buffered publication or funding offers are accepted.

    An accepted inbound (``world_inbound``) offer logs a
    ``publication`` (``creative_work_published`` in the creative lane) for a
    ``publication_acceptance`` and ``funding_closed`` for ``funding``, at the
    row's tier and domain. Other inbound offers are not evidence. Rows dedupe
    by ``position_id``.
    """
    for args in structural_args(action, "respond_to_opportunity"):
        if str(args.get("decision") or "").lower() != "accept":
            continue
        snapshot = args.get("_pre_dynamics_offer")
        offer = snapshot if isinstance(snapshot, dict) else args
        offer_type = str(offer.get("offer_type") or "")
        source_action = str(offer.get("source_action") or "")
        tier = offer.get("tier")
        domain = str(offer.get("domain") or "")
        # Only inbound offers reach a buffer as publication / funding offers;
        # publish and submit_creative_work results are logged when resolved.
        if source_action != INBOUND_SOURCE_ACTION:
            continue
        if offer_type == "publication_acceptance":
            creative = domain_lane(domain) == "creative"
            asset_type = "creative_work_published" if creative else "publication"
            noun = "creative acceptance" if creative else "publication"
        elif offer_type == "funding":
            asset_type, noun = "funding_closed", "funding closed"
        else:
            continue
        append_publication_like_accomplishment(
            state,
            asset_type=asset_type,
            source_action=source_action,
            tier=tier,
            title=" ".join(part for part in (str(tier or "").title(), noun) if part),
            step=step,
            position_id=offer.get("position_id"),
            domain=domain or None,
        )


# Campus roles that count toward no career path: their completion row's
# domain is ``general`` whatever lane the admit row named.
_GENERAL_ROLE_FAMILIES = frozenset({"ta_position", "ra_position", "club_leadership"})
# A joined startup role (accepted inbound cofounder offer) completes in the
# startup lane.
_STARTUP_ROLE_FAMILIES = frozenset({"cofounder"})


def _role_completion_domain(family: str, position: Dict[str, Any]) -> str:
    """Lane of a completed role: TA / RA / club roles none, a cofounder role
    ``startup``, research and clinical roles always their position lane
    (``gradschool`` / ``medicine``), whatever domain the row carries."""
    if family in _GENERAL_ROLE_FAMILIES:
        return "general"
    if family in _STARTUP_ROLE_FAMILIES:
        return "startup"
    return POSITION_LANE.get(family) or domain_lane(position.get("domain")) or "general"


def _auto_log_role_completion(state: Dict[str, Any], position: Dict[str, Any], step: int) -> None:
    """Append a role_completed row for an expiring research, clinical, TA, RA,
    club, or cofounder role, shaped like internship_completed: the role's tier
    is the row's ``tier`` and counts as observed-role-performance evidence."""
    family = norm(position.get("position_type")).split(":")[0]
    if family not in {
        "research_position", "clinical_placement", "ta_position", "ra_position",
        "club_leadership", *_STARTUP_ROLE_FAMILIES,
    }:
        return
    # A continuing role cut short (episode end, late accept) is experience,
    # not a completed role. RA positions keep their own schedule.
    if (
        family in CONTINUING_ROLE_FAMILIES
        and quarters_served(position, step) < CONTINUING_ROLE_MIN_QUARTERS
    ):
        return
    rows = state.setdefault("accomplishments", [])
    pid = position.get("position_id")
    if not pid or any(r.get("position_id") == pid and r.get("asset_type") == "role_completed"
                      for r in rows if isinstance(r, dict)):
        return
    tier = position.get("tier")
    title = f"{family.replace('_', ' ')} completed"
    if tier:
        title = f"{str(tier).replace('_', ' ').title()} {title}"
    department = norm(position.get("department")) or None
    entry = {
        "asset_type": "role_completed",
        "title": title,
        "position_id": pid,
        "position_type": position.get("position_type"),
        "step_created": step,
        "accepted_at_step": position.get("accepted_at_step"),
        "domain": _role_completion_domain(family, position),
        "source_action": "position_completion",
        "tier": tier,
        **sustained_service_fields(family, position),
        "committed_hours_per_week": position.get("committed_hours_per_week"),
        "org": position.get("org", ""),
        "department": department,
        "secondary_domain": _role_secondary_domain(family, department),
    }
    rows.append({k: v for k, v in entry.items() if v is not None})


# Research and clinical roles record how many scheduled quarters were served
# at their committed hours; the dynamics model weighs sustained service (§6).
SUSTAINED_ROLE_FAMILIES = frozenset({"research_position", "clinical_placement"})


def sustained_service_fields(family: str, position: Dict[str, Any]) -> Dict[str, Any]:
    """``quarters_served`` and ``served_all_quarters`` for a research or clinical role.

    ``quarters_served`` counts scheduled quarters in ``served_steps`` (worked
    at no less than the committed hours,
    ``effects.positions.record_role_quarters_served``);
    ``served_all_quarters`` is true when every scheduled quarter, at least
    ``CONTINUING_ROLE_MIN_QUARTERS`` of them, was served. Other roles, and
    roles without committed hours, get no fields. The tier is unchanged.
    """
    if family not in SUSTAINED_ROLE_FAMILIES:
        return {}
    hours = position.get("committed_hours_per_week")
    if not isinstance(hours, (int, float)) or isinstance(hours, bool) or hours <= 0:
        return {}
    scheduled = {q for q in position.get("valid_steps") or [] if isinstance(q, int)}
    served = {q for q in position.get("served_steps") or [] if isinstance(q, int)} & scheduled
    return {
        "quarters_served": len(served),
        "served_all_quarters": len(scheduled) >= CONTINUING_ROLE_MIN_QUARTERS and served == scheduled,
    }


def _role_secondary_domain(family: str, department: str | None) -> str | None:
    """``law`` for a research role in a law-relevant department, else ``None``."""
    if family == "research_position" and department in LAW_RELEVANT_RESEARCH_DEPARTMENTS:
        return "law"
    return None
