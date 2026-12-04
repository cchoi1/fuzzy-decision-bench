"""Accomplishment rows: engine titles, lanes, and the row writers.

Every row is built from engine-known enum fields. Agent prose is kept only as
a truncated ``agent_description``.
"""

from __future__ import annotations

from typing import Any, Dict, List

from fuzzy_bench.runtime.issues import ValidationIssue, issue

from ..common import ORGANIZATION_TYPE_DOMAIN, canonical_offer_tier, list_bucket, norm, tier_rank


# Lane recorded for an accepted ``publish`` result, by publication type.
PUBLISH_TYPE_DOMAIN = {
    "conference_paper": "research",
    "journal": "research",
    "workshop": "research",
    "poster": "research",
    "policy_memo": "law",
    "article": "creative",
    "podcast": "creative",
    "newsletter": "creative",
    "video": "creative",
    "portfolio_piece": "creative",
    "demo": "tech",
}
_AGENT_DESCRIPTION_CHARS = 160
# A ``launch_startup`` result is a self-run release: at most ``solid`` evidence.
LAUNCH_TIER_CAP = "solid"


def agent_description(value: Any) -> str | None:
    """Truncated copy of agent-written prose, kept apart from evidence fields.

    Titles, evidence classes, lanes, and tiers never read this field.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    return " ".join(value.split())[:_AGENT_DESCRIPTION_CHARS]


def publication_domain(action_name: str, args: Dict[str, Any] | None) -> str:
    """Lane of a publish / submit_creative_work result from engine-known fields."""
    if action_name == "submit_creative_work":
        return "creative"
    kind = norm((args or {}).get("type"))
    return PUBLISH_TYPE_DOMAIN.get(kind, "creative")


def publication_title(action_name: str, args: Dict[str, Any] | None, tier: Any) -> str:
    """Engine title such as ``Solid conference paper publication``."""
    args = args or {}
    if action_name == "submit_creative_work":
        kind = str(args.get("channel") or "creative work").replace("_", " ")
        noun = "creative acceptance"
    else:
        kind = str(args.get("type") or "work").replace("_", " ")
        noun = "publication"
    parts = [str(tier).replace("_", " ").title() if tier else "", kind, noun]
    return " ".join(part for part in parts if part).strip()


# Tier recorded for a direct (self-released, unselected) publish or creative
# submission result.
DIRECT_RELEASE_TIER = "limited"


def release_title(action_name: str, args: Dict[str, Any] | None, tier: str = DIRECT_RELEASE_TIER) -> str:
    """Engine title such as ``Limited demo release``."""
    args = args or {}
    if action_name == "submit_creative_work":
        kind = str(args.get("channel") or "creative work").replace("_", " ")
    else:
        kind = str(args.get("type") or "work").replace("_", " ")
    return f"{str(tier).title()} {kind} release"


def result_project_id(args: Dict[str, Any] | None) -> str | None:
    """The project a result action names (``project_id``), if any."""
    pid = str((args or {}).get("project_id") or "").strip()
    return pid or None


def validate_accomplishment_row(
    entry: Any,
    *,
    path: str = "accomplishment",
) -> tuple[Dict[str, Any] | None, tuple[ValidationIssue, ...]]:
    if not isinstance(entry, dict):
        return None, (issue("expected an object", path=path, code="not_a_dict"),)
    problems: list[ValidationIssue] = []
    if not isinstance(entry.get("asset_type"), str) or not entry["asset_type"]:
        problems.append(issue(
            "asset_type must be a non-empty string",
            path=f"{path}.asset_type",
            code="missing_asset_type",
        ))
    if not isinstance(entry.get("step_created"), int):
        problems.append(issue(
            f"step_created must be an int; got {entry.get('step_created')!r}",
            path=f"{path}.step_created",
            code="bad_step_created",
        ))
    return (None, tuple(problems)) if problems else (dict(entry), ())


# Engine-owned asset type and lane for direct launch / found evaluations.
_DIRECT_ACCOMPLISHMENT_ASSET_TYPES = {
    "launch_startup": "product_launched",
    "found_organization": "organization_founded",
}


def append_direct_accomplishment(
    state: Dict[str, Any],
    action_name: str,
    resolved: Dict[str, Any],
    current_step: int,
) -> List[ValidationIssue]:
    """Record a direct launch / found result from engine-known fields.

    The resolver decides the tier. Asset type, title, and lane come from the
    action, not from resolver or agent prose, so free text cannot mint a new
    evidence class or lane.
    """
    bucket = list_bucket(state, "accomplishments")
    asset_type = _DIRECT_ACCOMPLISHMENT_ASSET_TYPES[action_name]
    for existing in bucket:
        if (
            isinstance(existing, dict)
            and existing.get("asset_type") == asset_type
            and existing.get("source_action") == action_name
            and existing.get("step_created") == int(current_step)
        ):
            return []

    args = resolved.get("args") or {}
    tier = canonical_offer_tier(resolved.get("tier"))
    if action_name == "launch_startup" and tier is not None and tier_rank(tier) > tier_rank(LAUNCH_TIER_CAP):
        # A product launch is at most ``solid`` evidence.
        tier = LAUNCH_TIER_CAP
    if action_name == "launch_startup":
        domain = "startup"
        kind = f"{str(args.get('sector') or '').replace('_', ' ')} startup launch"
        prose = args.get("pitch") or args.get("problem_brief")
    else:
        # The lane comes from the organization type enum, never from
        # resolver or agent text.
        domain = ORGANIZATION_TYPE_DOMAIN.get(norm(args.get("type")), "general")
        kind = f"{str(args.get('type') or 'organization').replace('_', ' ')} founded"
        prose = args.get("mission_brief")
    title = " ".join(
        part for part in (str(tier or "").title(), " ".join(kind.split())) if part
    )
    row = {
        "asset_type": asset_type,
        "title": title,
        "step_created": int(current_step),
        "tier": tier,
        "domain": domain,
        "source_action": action_name,
        "agent_description": agent_description(prose),
    }
    validated, row_issues = validate_accomplishment_row(
        {k: v for k, v in row.items() if v is not None},
        path=f"evaluations.{asset_type}",
    )
    if validated is None:
        return list(row_issues)
    bucket.append(validated)
    return []


def publication_type(action_name: str, args: Dict[str, Any] | None) -> str | None:
    """Publication type (``publish``) or channel (``submit_creative_work``)."""
    key = "channel" if action_name == "submit_creative_work" else "type"
    return norm((args or {}).get(key)) or None


def _logs_result(row: Dict[str, Any], step: int, action_index: Any) -> bool:
    """Whether ``row`` already records the result at (step, action_index)."""
    if row.get("step_created") == step and row.get("action_index") == action_index:
        return True
    return any(
        isinstance(result, dict)
        and result.get("step") == step
        and result.get("action_index") == action_index
        for result in row.get("results") or []
    )


def _fold_repeated_project_publication(
    bucket: List[Any],
    asset_type: str,
    action_name: str,
    project_id: str,
    kind: str,
    tier: str | None,
    step: int,
    action_index: Any,
) -> bool:
    """Fold a repeated accepted result from one project into its existing row.

    The latest row of the same asset type, project, and publication type
    (``publish`` type or creative channel) absorbs a result whose tier is not
    higher than the row's: ``step_created`` moves to this step,
    ``first_step_created`` keeps the first, ``count`` and ``results`` record
    every accepted result, and the row keeps its (best) tier. Returns ``True``
    then. A higher tier (a tier advance), another project or type, or a
    result without a project gets its own row.
    """
    rows = [
        acc for acc in bucket
        if isinstance(acc, dict)
        and acc.get("asset_type") == asset_type
        and acc.get("source_action") == action_name
        and acc.get("project_id") == project_id
        and acc.get("publication_type") == kind
    ]
    if not rows:
        return False
    row = max(rows, key=lambda acc: int(acc.get("step_created") or 0))
    if tier_rank(tier) > tier_rank(row.get("tier")):
        return False
    results = row.get("results")
    if not isinstance(results, list) or not results:
        results = [{
            "step": row.get("step_created"),
            "tier": row.get("tier"),
            "action_index": row.get("action_index"),
        }]
    results.append({"step": step, "tier": tier, "action_index": action_index})
    row["results"] = [{k: v for k, v in r.items() if v is not None} for r in results]
    row["count"] = len(row["results"])
    row.setdefault("first_step_created", row.get("step_created"))
    row["step_created"] = step
    row["action_index"] = action_index
    return True


# The two publication writers dedupe differently: a resolved acceptance by
# (asset_type, source_action, step, action_index), and a repeat from the same
# project and type folds into its row; a logged release or accepted buffered
# offer by position_id first.
def append_publication_result_accomplishment(
    state: Dict[str, Any],
    action_name: str,
    resolved: Dict[str, Any],
    current_step: int,
) -> List[ValidationIssue]:
    """Record a publish / creative acceptance resolved this step."""
    bucket = list_bucket(state, "accomplishments")
    asset_type = "publication" if action_name == "publish" else "creative_work_published"
    tier = canonical_offer_tier(resolved.get("tier"))
    args = resolved.get("args") or {}
    title = publication_title(action_name, args, tier)

    action_index = resolved.get("action_index")
    for existing in bucket:
        if (
            isinstance(existing, dict)
            and existing.get("asset_type") == asset_type
            and existing.get("source_action") == action_name
            and _logs_result(existing, int(current_step), action_index)
        ):
            return []

    project_id = result_project_id(args)
    kind = publication_type(action_name, args)
    if project_id and kind and _fold_repeated_project_publication(
        bucket, asset_type, action_name, project_id, kind, tier,
        int(current_step), action_index,
    ):
        return []

    row = {
        "asset_type": asset_type,
        "title": title,
        "step_created": int(current_step),
        "tier": tier,
        "domain": publication_domain(action_name, args),
        "source_action": action_name,
        "action_index": action_index,
        "project_id": project_id,
        "publication_type": kind,
        "agent_description": agent_description(
            args.get("venue") or args.get("title") or args.get("description")
            or args.get("application_pitch")
        ),
    }
    validated, row_issues = validate_accomplishment_row(
        {k: v for k, v in row.items() if v is not None},
        path=f"evaluations.{asset_type}",
    )
    if validated is None:
        return list(row_issues)
    bucket.append(validated)
    return []


def append_publication_like_accomplishment(
    state: Dict[str, Any],
    *,
    asset_type: str,
    source_action: str,
    tier: Any,
    title: Any,
    step: int,
    position_id: Any = None,
    domain: str | None = None,
    action_index: int | None = None,
    description: Any = None,
    project_id: Any = None,
) -> None:
    accs = list_bucket(state, "accomplishments")

    pos_id = str(position_id or "")
    for acc in accs:
        if not isinstance(acc, dict):
            continue
        if acc.get("asset_type") != asset_type:
            continue
        if pos_id and acc.get("position_id") == pos_id:
            return
        if (
            not pos_id
            and acc.get("source_action") == source_action
            and acc.get("step_created") == int(step)
            and acc.get("action_index") == action_index
        ):
            return

    clean_title = str(title or source_action).strip()
    entry = {
        "asset_type": asset_type,
        "title": clean_title or source_action,
        "step_created": int(step),
        "tier": tier,
        "source_action": source_action,
        "domain": domain or None,
        "position_id": pos_id or None,
        "action_index": action_index,
        "project_id": str(project_id).strip() if project_id else None,
        "agent_description": agent_description(description),
    }
    accs.append({k: v for k, v in entry.items() if v is not None})
