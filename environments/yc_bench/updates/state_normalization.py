"""Post-processing for the YC-Bench environment."""

from __future__ import annotations

from typing import Any

TRUST_MIN = 0.0
TRUST_MAX = 5.0
SKILL_RATE_MIN = 0.0
SKILL_RATE_MAX = 10.0


def reset(env: Any) -> None:
    """Normalize generated initial states immediately after reset."""
    _normalize(env.state)


def apply(env: Any, action: dict, old_state: dict) -> None:
    """Normalize derived summaries after LLM or code dynamics."""
    _normalize(env.state)


def _assigned_employee_names(task: dict[str, Any]) -> list[str]:
    raw = task.get("assignments")
    if raw is None:
        raw = task.get("assigned_employees")
    names: list[str] = []
    for item in raw or []:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and item.get("employee"):
            names.append(str(item.get("employee")))
    return names


def _normalize(state: dict[str, Any]) -> None:
    state.setdefault("last_events", [])
    state.setdefault("ledger", [])
    state.setdefault("accepted_tasks", [])
    state.setdefault("market_tasks", [])
    state.setdefault("employees", [])
    state.setdefault("employee_skill_rates", [])
    state.setdefault("clients", [])
    state.setdefault("client_private", [])

    active_counts = {
        str(emp.get("name")): 0
        for emp in state.get("employees", [])
        if isinstance(emp, dict)
    }
    for task in state.get("accepted_tasks", []):
        if not isinstance(task, dict) or task.get("status") != "active":
            continue
        for emp_name in _assigned_employee_names(task):
            if emp_name in active_counts:
                active_counts[emp_name] += 1
    for emp in state.get("employees", []):
        if isinstance(emp, dict):
            emp["active_task_count"] = active_counts.get(emp.get("name"), 0)

    payroll = sum(
        int(emp.get("salary_cents", 0) or 0)
        for emp in state.get("employees", [])
        if isinstance(emp, dict)
    )
    funds = float(state.get("funds_cents", 0.0) or 0.0)
    state["monthly_payroll_cents"] = float(payroll)
    state["runway_months"] = round(funds / payroll, 3) if payroll else 120.0

    if funds < 0 and not state.get("horizon_reached"):
        state["bankrupt"] = True
        state["terminal_reason"] = "bankruptcy"
    if float(state.get("sim_day", 0.0) or 0.0) >= float(state.get("horizon_day", 365.0) or 365.0):
        state["horizon_reached"] = True
        if not state.get("bankrupt"):
            state["terminal_reason"] = "horizon_end"

    for row in state.get("prestige", []):
        if isinstance(row, dict):
            row["level"] = max(1.0, min(10.0, float(row.get("level", 1.0) or 1.0)))

    for row in state.get("clients", []):
        if isinstance(row, dict):
            row["trust_level"] = max(
                TRUST_MIN,
                min(TRUST_MAX, float(row.get("trust_level", TRUST_MIN) or TRUST_MIN)),
            )

    for row in state.get("employee_skill_rates", []):
        if isinstance(row, dict):
            row["rate_domain_per_hour"] = max(
                SKILL_RATE_MIN,
                min(
                    SKILL_RATE_MAX,
                    float(row.get("rate_domain_per_hour", SKILL_RATE_MIN) or SKILL_RATE_MIN),
                ),
            )
