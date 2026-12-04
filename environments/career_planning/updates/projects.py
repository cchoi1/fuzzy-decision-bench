"""Multi-quarter projects: engine bookkeeping and review requests.

The engine records which work belongs to which project, hours, active
quarters, dormancy, and linked results. The dynamics model judges each worked
project's stage through ``project_reviews``; the engine allows at most one
stage advance per quarter and never lowers a stage. Stage minimums and the
project backing that strong results need are prompt rules (§4.11).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

from .common import (
    list_bucket,
    time_allocation_entries,
    domain_lane,
    norm,
    structural_items,
    subtype_lane,
    to_float,
)
from .schema_config import evidence_logging


PROJECT_ACTIVITIES = (
    "independent_work",
    "research",
    "thesis_writing",
    "do_internship",
    "volunteering",
    "club_leadership",
)
PROJECT_STAGES = ("scoping", "building", "externally_tested", "validated")
PROJECT_DOMAINS = frozenset({"tech", "finance", "consulting", "creative", "law", "medicine", "gradschool"})
NEW_PROJECT = "new"
ACTIVE_QUARTER_HOURS = 10.0
MAX_ACTIVE_PROJECTS = 3
DORMANT_AFTER_QUARTERS = 2
# Active quarters (counting this one) a project needs to reach a stage. The
# dynamics prompt states these requirements (§4.11 and the review request
# note); the engine does not enforce them.
STAGE_MIN_ACTIVE_QUARTERS = {"externally_tested": 3, "validated": 5}
_RESULT_ACTIONS = ("publish", "submit_creative_work", "enter_competition")
_APPLICATION_ACTIONS = ("apply_for_position", "apply_to_program")


def _by_id(state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    return {
        str(p.get("project_id")): p
        for p in state.get("projects") or []
        if isinstance(p, dict) and p.get("project_id")
    }


def _entries(action: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    raw = (action.get("time_allocation") or {}).get(name) if isinstance(action, dict) else None
    return time_allocation_entries(raw)


def project_work_entries(action: Dict[str, Any]) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Yield ``(activity, entry)`` for every time-allocation entry naming a project."""
    for name in PROJECT_ACTIVITIES:
        for entry in _entries(action, name):
            if str(entry.get("project_id") or "").strip():
                yield name, entry


def activity_domain(name: str, entry: Dict[str, Any], state_cfg: Dict[str, Any] | None = None) -> str | None:
    """Career path an activity feeds, from engine-known enum fields only."""
    if name in ("research", "thesis_writing"):
        return "gradschool"
    if name == "independent_work":
        mapping = evidence_logging(state_cfg)["independent_work"].get("domain_by_type") or {}
        return domain_lane(mapping.get(norm(entry.get("type"))))
    if name == "do_internship":
        kind = entry.get("type")
        return subtype_lane(kind) or domain_lane(kind)
    if name == "volunteering":
        types = entry.get("types") or []
        types = types if isinstance(types, list) else [types]
        return "medicine" if "clinical" in {norm(t) for t in types} else None
    return None


def new_project_domain(name: str, entry: Dict[str, Any], state_cfg: Dict[str, Any] | None = None) -> str | None:
    domain = activity_domain(name, entry, state_cfg)
    if domain in PROJECT_DOMAINS:
        return domain
    declared = norm(entry.get("project_domain"))
    return declared if declared in PROJECT_DOMAINS else None


def _is_new(value: Any) -> bool:
    return norm(value) == NEW_PROJECT


def validate_project_references(
    action: Dict[str, Any],
    state: Dict[str, Any],
    errors: List[str],
    *,
    state_cfg: Dict[str, Any] | None = None,
) -> None:
    """Reject unknown project ids, undeterminable new-project paths, and too many active projects."""
    known = _by_id(state)
    active = {pid for pid, p in known.items() if p.get("status") != "dormant"}
    worked_existing: set[str] = set()
    new_count = 0
    for name, entry in project_work_entries(action):
        pid = str(entry.get("project_id")).strip()
        if _is_new(pid):
            new_count += 1
            if new_project_domain(name, entry, state_cfg) is None:
                errors.append(
                    f"{name}(project_id=new): this activity does not determine a career path; "
                    f"add project_domain (one of {sorted(PROJECT_DOMAINS)})."
                )
        elif pid not in known:
            errors.append(
                f"{name}(project_id={pid!r}): unknown project. Use an id listed in `projects` or `new`."
            )
        else:
            worked_existing.add(pid)
    # A dormant project becomes active again only with an active quarter
    # (ACTIVE_QUARTER_HOURS+ hrs/wk on it), as ``apply_project_updates`` records.
    hours = project_hours(action)
    reactivated = {pid for pid in worked_existing if hours.get(pid, (0.0, []))[0] >= ACTIVE_QUARTER_HOURS}
    projected_active = len(active | reactivated) + new_count
    if new_count and projected_active > MAX_ACTIVE_PROJECTS:
        errors.append(
            f"projects: at most {MAX_ACTIVE_PROJECTS} active projects; this action would have "
            f"{projected_active}. Continue an existing project or let one go dormant first."
        )
    for item in structural_items(action):
        name = item.get("name")
        args = item.get("args") if isinstance(item.get("args"), dict) else {}
        if name in _RESULT_ACTIONS and str(args.get("project_id") or "").strip():
            pid = str(args.get("project_id")).strip()
            if pid not in known:
                errors.append(
                    f"{name}(project_id={pid!r}): name an existing project from `projects` "
                    "(a project started this quarter cannot back a result yet)."
                )
        if name in _APPLICATION_ACTIONS and args.get("project_ids"):
            ids = args.get("project_ids") if isinstance(args.get("project_ids"), list) else []
            for pid in ids:
                if str(pid).strip() not in known:
                    errors.append(f"{name}(project_ids): unknown project {pid!r}.")


def start_new_projects(
    state: Dict[str, Any],
    action: Dict[str, Any],
    step: int,
    state_cfg: Dict[str, Any] | None = None,
) -> List[str]:
    """Create ``new`` projects and rewrite those entries to the assigned id. Returns new ids."""
    rows = list_bucket(state, "projects")
    created: List[str] = []
    for name, entry in project_work_entries(action):
        if not _is_new(entry.get("project_id")):
            continue
        domain = new_project_domain(name, entry, state_cfg)
        if domain is None:
            entry.pop("project_id", None)
            continue
        pid = f"proj_{domain}_{int(step)}_{len(rows) + 1}"
        rows.append({
            "project_id": pid,
            "domain": domain,
            "started_step": int(step),
            "last_active_step": None,
            "active_quarters": 0,
            "total_weekly_hours": 0.0,
            "activities": [],
            "stage": PROJECT_STAGES[0],
            "status": "active",
            "linked_results": [],
        })
        entry["project_id"] = pid
        created.append(pid)
    return created


def project_hours(action: Dict[str, Any]) -> Dict[str, Tuple[float, List[str]]]:
    """Weekly hours and contributing activities per project id this quarter."""
    out: Dict[str, Tuple[float, List[str]]] = {}
    for name, entry in project_work_entries(action):
        pid = str(entry.get("project_id")).strip()
        hours, names = out.get(pid, (0.0, []))
        if name not in names:
            names = names + [name]
        out[pid] = (hours + max(0.0, to_float(entry.get("hours"))), names)
    return out


def collect_project_review_requests(state: Dict[str, Any], action: Dict[str, Any], step: int) -> List[Dict[str, Any]]:
    """One review request per project with an active quarter (10+ hrs/wk) this step."""
    known = _by_id(state)
    requests: List[Dict[str, Any]] = []
    for pid, (hours, names) in project_hours(action).items():
        project = known.get(pid)
        if project is None or hours < ACTIVE_QUARTER_HOURS:
            continue
        requests.append({
            "project_id": pid,
            "domain": project.get("domain"),
            "stage_before": project.get("stage"),
            "active_quarters_before": int(project.get("active_quarters") or 0),
            "started_step": project.get("started_step"),
            "new_this_quarter": project.get("started_step") == int(step),
            "hours_this_quarter": round(hours, 1),
            "activities_this_quarter": names,
            "linked_results": list(project.get("linked_results") or [])[-3:],
        })
    return requests


def _stage_index(stage: Any) -> int:
    value = norm(stage)
    return PROJECT_STAGES.index(value) if value in PROJECT_STAGES else 0


def apply_project_updates(
    state: Dict[str, Any],
    action: Dict[str, Any],
    resolved: Dict[str, List[Dict[str, Any]]],
    step: int,
) -> List[str]:
    """Update hours, active quarters, dormancy, and reviewed stages (one stage per quarter at most)."""
    warnings: List[str] = []
    known = _by_id(state)
    hours_by_project = project_hours(action)
    for pid, project in known.items():
        hours, names = hours_by_project.get(pid, (0.0, []))
        if hours > 0:
            project["total_weekly_hours"] = round(to_float(project.get("total_weekly_hours")) + hours, 1)
            project["activities"] = sorted(set(project.get("activities") or []) | set(names))
        if hours >= ACTIVE_QUARTER_HOURS:
            project["active_quarters"] = int(project.get("active_quarters") or 0) + 1
            project["last_active_step"] = int(step)
            project["status"] = "active"
        else:
            last = project.get("last_active_step")
            reference = last if isinstance(last, int) else int(project.get("started_step") or step)
            if int(step) - reference >= DORMANT_AFTER_QUARTERS:
                project["status"] = "dormant"
    for row in resolved.get("project_reviews") or []:
        if not isinstance(row, dict):
            continue
        pid = str(row.get("project_id") or "")
        project = known.get(pid)
        if project is None:
            continue
        before = _stage_index(row.get("stage_before", project.get("stage")))
        wanted = row.get("stage")
        if wanted is None:
            continue
        after = _stage_index(wanted)
        if after > before + 1:
            warnings.append(
                f"project_stage_clamp: {pid} {PROJECT_STAGES[before]} -> {norm(wanted)} "
                f"clamped to {PROJECT_STAGES[before + 1]} (one stage per quarter)"
            )
            after = before + 1
        elif after < before:
            warnings.append(f"project_stage_clamp: {pid} stage never moves back; kept {PROJECT_STAGES[before]}")
            after = before
        project["stage"] = PROJECT_STAGES[after]
    return warnings


def _recorded_release(
    state: Dict[str, Any], name: str, step: int, action_index: Any,
) -> Dict[str, Any] | None:
    """The ``work_product`` row logged for a direct release this step, or ``None``."""
    for acc in state.get("accomplishments") or []:
        if (
            isinstance(acc, dict)
            and acc.get("asset_type") == "work_product"
            and acc.get("source_action") == name
            and acc.get("step_created") == int(step)
            and acc.get("action_index") == action_index
        ):
            return acc
    return None


def link_project_results(
    state: Dict[str, Any],
    resolved: Dict[str, List[Dict[str, Any]]],
    step: int,
) -> None:
    """Record successful results produced with a ``project_id`` on that project."""
    known = _by_id(state)
    for group, level_key, default_name in (
        ("competition_results", "prestige_realized", "enter_competition"),
        ("evaluations", "tier", "evaluation"),
    ):
        for row in resolved.get(group) or []:
            if not isinstance(row, dict) or norm(row.get("outcome")) not in ("offered", "direct"):
                continue
            args = row.get("args") if isinstance(row.get("args"), dict) else {}
            project = known.get(str(args.get("project_id") or "").strip())
            if project is None:
                continue
            name = str(row.get("name") or row.get("action_kind") or default_name)
            level = norm(row.get(level_key)) or "?"
            if name in ("publish", "submit_creative_work") and norm(row.get("outcome")) == "direct":
                # A direct release links at the tier its own work_product row
                # records (always limited; same-quarter independent work is a
                # separate row); no row recorded means nothing to link.
                release = _recorded_release(state, name, step, row.get("action_index"))
                if release is None:
                    continue
                level = norm(release.get("tier")) or "?"
            label = f"Q{int(step)} {name} {level} ({norm(row.get('outcome'))})"
            links = list(project.get("linked_results") or [])
            if label not in links:
                links.append(label)
            project["linked_results"] = links
