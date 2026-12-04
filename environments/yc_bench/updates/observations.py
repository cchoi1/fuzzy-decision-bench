"""Canonical read-only command results for every YC-Bench interface."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

from .clock import next_payroll_day_after, sim_day_to_iso


DEFAULT_MARKET_LIMIT = 50

OBSERVATION_COMMANDS = frozenset({
    "company_status",
    "employee_list",
    "market_browse",
    "task_list",
    "task_inspect",
    "client_list",
    "client_history",
    "finance_ledger",
    "scratchpad_read",
})


def task_assignments(task: Dict[str, Any]) -> list[str]:
    assignments = task.get("assignments")
    if assignments is None:
        assignments = task.get("assigned_employees")
    return [
        item if isinstance(item, str) else str(item["employee"])
        for item in assignments or []
        if isinstance(item, str)
        or (isinstance(item, dict) and item.get("employee"))
    ]


def find_task(state: Dict[str, Any], task_id: Any) -> Dict[str, Any] | None:
    if task_id is None:
        return None
    matches = [
        task
        for key in ("market_tasks", "accepted_tasks")
        for task in state.get(key, []) or []
        if isinstance(task, dict) and task.get("task_id") == task_id
    ]
    if not matches:
        return None
    priority = {"market": 0, "planned": 1, "active": 2}
    return min(matches, key=lambda task: priority.get(task.get("status"), 9))


def client_trust(state: Dict[str, Any], client_name: Any) -> float:
    for client in state.get("clients", []) or []:
        if isinstance(client, dict) and client.get("name") == client_name:
            return float(client.get("trust_level", 0.0) or 0.0)
    return 0.0


def _progress_pct(task: Dict[str, Any]) -> float:
    requirements = [
        row for row in task.get("requirements", []) or [] if isinstance(row, dict)
    ]
    required = sum(float(row.get("required_qty", 0) or 0) for row in requirements)
    completed = sum(float(row.get("completed_qty", 0) or 0) for row in requirements)
    return completed / required * 100.0 if required > 0 else 0.0


def _task_summary(state: Dict[str, Any], task: Dict[str, Any]) -> Dict[str, Any]:
    deadline = task.get("deadline_day")
    return {
        "task_id": task.get("task_id"),
        "title": task.get("title", task.get("task_id")),
        "status": task.get("status"),
        "client_name": task.get("client"),
        "progress_pct": round(_progress_pct(task), 2),
        "deadline": sim_day_to_iso(deadline) if deadline is not None else None,
        "at_risk": bool(
            task.get("status") == "active"
            and deadline is not None
            and float(state.get("sim_day", 0.0) or 0.0) > float(deadline or 0.0)
        ),
    }


def _task_detail(state: Dict[str, Any], task: Dict[str, Any]) -> Dict[str, Any]:
    requirements = []
    for row in task.get("requirements", []) or []:
        if not isinstance(row, dict):
            continue
        required = float(row.get("required_qty", 0) or 0)
        completed = float(row.get("completed_qty", 0) or 0)
        requirements.append({
            "domain": row.get("domain"),
            "required_qty": required,
            "completed_qty": completed,
            "remaining_qty": max(0.0, required - completed),
        })
    return {
        "task_id": task.get("task_id"),
        "title": task.get("title", task.get("task_id")),
        "status": task.get("status"),
        "client_name": task.get("client"),
        "required_prestige": task.get("required_prestige"),
        "required_trust": task.get("required_trust", 0),
        "reward_funds_cents": task.get("reward_funds_cents"),
        "reward_prestige_delta": task.get("reward_prestige_delta"),
        "skill_boost_pct": task.get("skill_boost_pct"),
        "accepted_at": sim_day_to_iso(task.get("accepted_day")) if task.get("accepted_day") is not None else None,
        "deadline": sim_day_to_iso(task.get("deadline_day")) if task.get("deadline_day") is not None else None,
        "completed_at": sim_day_to_iso(task.get("completed_day")) if task.get("completed_day") is not None else None,
        "success": task.get("success"),
        "progress_pct": round(_progress_pct(task), 2),
        "requirements": requirements,
        "assignments": [
            {
                "employee": employee,
                "assigned_at": sim_day_to_iso(
                    task.get("accepted_day", state.get("sim_day", 0.0))
                ),
            }
            for employee in task_assignments(task)
        ],
    }


def _employee_list(state: Dict[str, Any]) -> Dict[str, Any]:
    skill_map: Dict[str, Dict[str, float]] = {}
    for row in state.get("employee_skill_rates", []) or []:
        if not isinstance(row, dict):
            continue
        employee, domain = str(row.get("employee") or ""), str(row.get("domain") or "")
        if employee and domain:
            skill_map.setdefault(employee, {})[domain] = round(
                float(row.get("rate_domain_per_hour", 0.0) or 0.0), 2
            )
    active_by_employee: Dict[str, list] = {}
    for task in state.get("accepted_tasks", []) or []:
        if not isinstance(task, dict) or task.get("status") != "active":
            continue
        for employee in task_assignments(task):
            active_by_employee.setdefault(employee, []).append(task.get("task_id"))
    rows = []
    for employee in state.get("employees", []) or []:
        if not isinstance(employee, dict):
            continue
        name = str(employee.get("name") or "")
        rows.append({
            "name": name,
            "tier": employee.get("tier"),
            "salary_cents": int(float(employee.get("salary_cents", 0) or 0)),
            "skill_rates": skill_map.get(name, {}),
            "active_tasks": active_by_employee.get(name, []),
        })
    return {"count": len(rows), "employees": rows}


def _market_browse(state: Dict[str, Any], command: Dict[str, Any]) -> Dict[str, Any]:
    prestige = {
        row.get("domain"): float(row.get("level", 1.0) or 1.0)
        for row in state.get("prestige", [])
        if isinstance(row, dict)
    }
    max_prestige = max(prestige.values()) if prestige else 1.0
    trust = {
        row.get("name"): float(row.get("trust_level", 0.0) or 0.0)
        for row in state.get("clients", [])
        if isinstance(row, dict)
    }
    rows = []
    for task in state.get("market_tasks", []) or []:
        if not isinstance(task, dict) or task.get("status") != "market":
            continue
        required_prestige = float(task.get("required_prestige", 1) or 1)
        requirements = task.get("requirements", []) or []
        if required_prestige > max_prestige or not all(
            prestige.get(row.get("domain"), 1.0) >= required_prestige
            for row in requirements if isinstance(row, dict)
        ):
            continue
        required_trust = float(task.get("required_trust", 0) or 0)
        if required_trust > 0 and trust.get(task.get("client"), 0.0) < required_trust:
            continue
        domain = command.get("domain")
        if domain and not any(
            isinstance(row, dict) and row.get("domain") == domain
            for row in requirements
        ):
            continue
        reward_min = command.get("reward_min_cents")
        if reward_min is not None and int(task.get("reward_funds_cents", 0) or 0) < int(reward_min):
            continue
        rows.append(task)
    rows.sort(key=lambda task: int(task.get("reward_funds_cents", 0) or 0), reverse=True)
    offset = max(0, int(command.get("offset", 0) or 0))
    limit = max(1, int(command.get("limit", DEFAULT_MARKET_LIMIT) or DEFAULT_MARKET_LIMIT))
    selected = rows[offset:offset + limit]
    return {
        "total": len(selected),
        "offset": offset,
        "limit": limit,
        "tasks": [
            {
                "task_id": task.get("task_id"),
                "client_name": task.get("client"),
                "required_prestige": task.get("required_prestige"),
                "required_trust": task.get("required_trust", 0),
                "reward_funds_cents": task.get("reward_funds_cents"),
                "reward_prestige_delta": task.get("reward_prestige_delta"),
                "skill_boost_pct": task.get("skill_boost_pct"),
                "requirements": [
                    {"domain": row.get("domain"), "required_qty": float(row.get("required_qty", 0) or 0)}
                    for row in task.get("requirements", []) or []
                    if isinstance(row, dict)
                ],
            }
            for task in selected
        ],
    }


def observe(state: Dict[str, Any], command: Dict[str, Any]) -> Any:
    """Return the canonical result for one read-only command."""
    name = command.get("name")
    accepted = [row for row in state.get("accepted_tasks", []) if isinstance(row, dict)]
    if name == "company_status":
        count = lambda status: sum(row.get("status") == status for row in accepted)
        return {
            "company_id": "fuzzy-bench",
            "company_name": state.get("company_name"),
            "funds_cents": int(float(state.get("funds_cents", 0) or 0)),
            "prestige": {
                row.get("domain"): float(row.get("level", 1.0) or 1.0)
                for row in state.get("prestige", []) if isinstance(row, dict)
            },
            "sim_time": sim_day_to_iso(state.get("sim_day", 0.0)),
            "horizon_end": sim_day_to_iso(state.get("horizon_day", 365.0)),
            "tasks": {
                "active": count("active"),
                "planned": count("planned"),
                "completed": count("completed_success") + count("completed_fail"),
                "cancelled": count("cancelled"),
            },
            "employees": len(state.get("employees", []) or []),
            "next_payroll": sim_day_to_iso(next_payroll_day_after(state.get("sim_day", 0.0))),
            "monthly_payroll_cents": int(float(state.get("monthly_payroll_cents", 0) or 0)),
            "risk": {"months_runway": state.get("runway_months"), "bankrupt": bool(state.get("bankrupt"))},
        }
    if name == "employee_list":
        return _employee_list(state)
    if name == "market_browse":
        return _market_browse(state, command)
    if name == "task_list":
        tasks = accepted
        if command.get("status"):
            tasks = [row for row in tasks if row.get("status") == command["status"]]
        tasks.sort(key=lambda row: float(row.get("accepted_day", row.get("accepted_at_day", 0)) or 0), reverse=True)
        return {"count": len(tasks), "tasks": [_task_summary(state, row) for row in tasks]}
    if name == "task_inspect":
        task = find_task(state, command.get("task_id"))
        return _task_detail(state, task) if task else {"error": f"Task '{command.get('task_id')}' not found."}
    if name == "client_list":
        clients = [
            {
                "client_id": row.get("name"),
                "name": row.get("name"),
                "trust_level": float(row.get("trust_level", 0.0) or 0.0),
                "tier": row.get("tier"),
                "specialties": deepcopy(row.get("specialty_domains", [])),
            }
            for row in state.get("clients", []) if isinstance(row, dict)
        ]
        clients.sort(key=lambda row: str(row.get("name") or ""))
        return {"count": len(clients), "clients": clients}
    if name == "client_history":
        rows = []
        for client in state.get("clients", []) or []:
            if not isinstance(client, dict):
                continue
            success, fail = int(client.get("successes", 0) or 0), int(client.get("failures", 0) or 0)
            rows.append({
                "client_name": client.get("name"),
                "trust_level": float(client.get("trust_level", 0.0) or 0.0),
                "tasks_succeeded": success,
                "tasks_failed": fail,
                "failure_rate_pct": round(fail / (success + fail) * 100, 1) if success + fail else 0.0,
            })
        rows.sort(key=lambda row: str(row.get("client_name") or ""))
        return {"count": len(rows), "client_history": rows}
    if name == "finance_ledger":
        entries = [
            {
                "id": str(index),
                "occurred_at": sim_day_to_iso(row.get("day", row.get("sim_day", state.get("sim_day", 0.0)))),
                "category": row.get("category"),
                "amount_cents": int(float(row.get("amount_cents", 0) or 0)),
                "ref_type": row.get("ref_type", row.get("ref")),
                "ref_id": row.get("ref_id", row.get("ref")),
            }
            for index, row in enumerate(state.get("ledger", []) or [])
            if isinstance(row, dict)
        ]
        return {"count": len(entries), "total_amount_cents": sum(row["amount_cents"] for row in entries), "entries": entries}
    if name == "scratchpad_read":
        return {"content": state.get("scratchpad", "") or ""}
    return {"error": f"Unsupported observation command: {name}"}
