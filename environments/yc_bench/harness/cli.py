"""Canonical-ish YC-Bench CLI adapter backed by ``MDPEnv``.

The agent sees and calls ``yc-bench ...`` commands through a ``run_command``
tool, matching upstream YC-Bench. Observation and scratchpad commands execute
deterministically. Simulator-mutating task/time commands are forwarded to
``env.step`` so LLM dynamics supplies the backend transition.
"""

from __future__ import annotations

import json
import shlex
from copy import deepcopy
from datetime import timedelta
from typing import Any, Dict

from ..updates.clock import (
    START_TIME,
    first_business_of_month,
    next_month,
    sim_day_to_iso,
)
from ..updates.observations import (
    OBSERVATION_COMMANDS,
    client_trust,
    find_task,
    observe,
    task_assignments,
)

SCRATCHPAD_COMMANDS = {
    "scratchpad_read",
    "scratchpad_write",
    "scratchpad_append",
    "scratchpad_clear",
}

MUTATING_COMMANDS = {
    "task_accept",
    "task_assign",
    "task_dispatch",
    "task_cancel",
    "sim_resume",
}


def snapshot_for_prompt(state: Dict[str, Any]) -> Dict[str, Any]:
    """Return kwargs for canonical prompt builders."""
    accepted = [t for t in state.get("accepted_tasks", []) if isinstance(t, dict)]
    active = [t for t in accepted if t.get("status") == "active"]
    planned = [t for t in accepted if t.get("status") == "planned"]
    return {
        "sim_time": sim_day_to_iso(state.get("sim_day", 0.0)),
        "horizon_end": sim_day_to_iso(state.get("horizon_day", 365.0)),
        "funds_cents": int(float(state.get("funds_cents", 0) or 0)),
        "active_tasks": len(active),
        "planned_tasks": len(planned),
        "employee_count": len(state.get("employees", []) or []),
        "monthly_payroll_cents": int(float(state.get("monthly_payroll_cents", 0) or 0)),
        "bankrupt": bool(state.get("bankrupt")),
        "scratchpad": state.get("scratchpad") or None,
    }


def parse_cli_command(command: str) -> Dict[str, Any] | None:
    """Parse a canonical ``yc-bench`` command string into an action command."""
    try:
        parts = shlex.split(command)
    except ValueError:
        return None
    if not parts or parts[0] != "yc-bench" or len(parts) < 3:
        return None
    if any(part in {"&&", "||", ";", "|"} for part in parts):
        return None

    group, subcmd = parts[1], parts[2]
    rest = parts[3:]

    def _opt(flag: str, cast=str):
        try:
            idx = rest.index(flag)
            return cast(rest[idx + 1])
        except (ValueError, IndexError, TypeError):
            return None

    if group == "sim" and subcmd == "resume":
        return {"name": "sim_resume"}
    if group == "company" and subcmd == "status":
        return {"name": "company_status"}
    if group == "employee" and subcmd == "list":
        return {"name": "employee_list"}
    if group == "market" and subcmd == "browse":
        parsed: Dict[str, Any] = {"name": "market_browse"}
        domain = _opt("--domain")
        reward_min = _opt("--reward-min-cents", int)
        limit = _opt("--limit", int)
        offset = _opt("--offset", int)
        if domain:
            parsed["domain"] = domain
        if reward_min is not None:
            parsed["reward_min_cents"] = reward_min
        if limit is not None:
            parsed["limit"] = limit
        if offset is not None:
            parsed["offset"] = offset
        return parsed

    if group == "task":
        task_id = _opt("--task-id")
        if subcmd == "accept" and task_id:
            return {"name": "task_accept", "task_id": task_id}
        if subcmd == "assign" and task_id:
            emp_raw = _opt("--employees")
            if emp_raw:
                employees = [e.strip() for e in emp_raw.split(",") if e.strip()]
                return {"name": "task_assign", "task_id": task_id, "employees": employees}
        if subcmd == "assign-all" and task_id:
            return {"name": "task_assign_all", "task_id": task_id}
        if subcmd == "dispatch" and task_id:
            return {"name": "task_dispatch", "task_id": task_id}
        if subcmd == "cancel" and task_id:
            parsed = {"name": "task_cancel", "task_id": task_id}
            reason = _opt("--reason")
            if reason:
                parsed["reason"] = reason
            return parsed
        if subcmd == "list":
            parsed = {"name": "task_list"}
            status = _opt("--status")
            if status:
                parsed["status"] = status
            return parsed
        if subcmd == "inspect" and task_id:
            return {"name": "task_inspect", "task_id": task_id}

    if group == "client":
        if subcmd == "list":
            return {"name": "client_list"}
        if subcmd == "history":
            return {"name": "client_history"}
    if group == "finance" and subcmd == "ledger":
        return {"name": "finance_ledger"}
    if group == "scratchpad":
        content = _opt("--content")
        if subcmd == "read":
            return {"name": "scratchpad_read"}
        if subcmd == "write" and content is not None:
            return {"name": "scratchpad_write", "content": content}
        if subcmd == "append" and content is not None:
            return {"name": "scratchpad_append", "content": content}
        if subcmd == "clear":
            return {"name": "scratchpad_clear"}

    return None


class YCBenchCommandExecutor:
    """Execute canonical CLI strings against a Fuzzy-Bench YC environment."""

    def __init__(self, env: Any):
        self.env = env

    def __call__(self, command: str) -> Dict[str, Any]:
        parsed = parse_cli_command(command)
        if parsed is None:
            return self._result(
                command,
                ok=False,
                stderr=(
                    "Unrecognized command. Expected a yc-bench CLI command, "
                    "for example `yc-bench market browse`."
                ),
            )
        name = parsed.get("name")
        if name == "task_assign_all":
            return self._command_error(
                command,
                "assign-all is not available. Use `task assign --task-id <ID> "
                "--employees Emp_1,Emp_4,Emp_7` to assign specific employees.",
            )
        if name in SCRATCHPAD_COMMANDS:
            return self._result(command, stdout_obj=self._run_scratchpad(parsed))
        if name in OBSERVATION_COMMANDS:
            observed = self._observe(parsed)
            if isinstance(observed, dict) and "error" in observed:
                return self._command_error(command, str(observed["error"]))
            return self._result(command, stdout_obj=observed)
        if name in MUTATING_COMMANDS:
            err = self._precheck_mutating(parsed)
            if err:
                return self._command_error(command, err)
            return self._run_mutating(command, parsed)
        return self._result(command, ok=False, stderr=f"Unsupported command: {name}")

    def _result(
        self,
        command: str,
        *,
        ok: bool = True,
        stdout_obj: Any | None = None,
        stderr: str = "",
    ) -> Dict[str, Any]:
        return {
            "ok": ok,
            "exit_code": 0 if ok else 1,
            "stdout": (
                json.dumps(stdout_obj, indent=2, default=str) + "\n"
                if stdout_obj is not None
                else ""
            ),
            "stderr": stderr,
            "sim_time": sim_day_to_iso(self.env.state.get("sim_day", 0.0)),
            "command": command,
        }

    def _command_error(self, command: str, message: str) -> Dict[str, Any]:
        return self._result(command, ok=False, stdout_obj={"error": message})

    def _run_mutating(self, command: str, parsed: Dict[str, Any]) -> Dict[str, Any]:
        before = deepcopy(self.env.state)
        try:
            next_state, _reward, _done, info = self.env.step({"commands": [parsed]})
        except Exception as exc:
            return self._result(command, ok=False, stderr=str(exc))
        if not info.get("valid_action", True):
            return self._command_error(command, "; ".join(info.get("errors") or []))
        payload = self._mutation_payload(parsed, before, next_state)
        return self._result(command, stdout_obj=payload)

    def _precheck_mutating(self, parsed: Dict[str, Any]) -> str | None:
        name = parsed.get("name")
        if name == "task_accept":
            task_id = parsed.get("task_id")
            task = find_task(self.env.state, task_id)
            if task is None:
                return f"Task '{task_id}' not found."
            if task.get("status") != "market":
                return (
                    f"Task {task_id} is not in market status "
                    f"(current: {task.get('status')})."
                )
            prestige = {
                row.get("domain"): float(row.get("level", 1.0) or 1.0)
                for row in self.env.state.get("prestige", [])
                if isinstance(row, dict)
            }
            required = float(task.get("required_prestige", 1) or 1)
            for req in task.get("requirements", []) or []:
                if not isinstance(req, dict):
                    continue
                domain = req.get("domain")
                level = prestige.get(domain, 1.0)
                if required > level:
                    return (
                        f"Company prestige in {domain} ({level:.1f}) "
                        f"does not meet task requirement ({required:g})."
                    )
            trust_required = float(task.get("required_trust", 0) or 0)
            if trust_required > 0:
                trust = client_trust(self.env.state, task.get("client"))
                if trust < trust_required:
                    return (
                        f"Client trust with {task.get('client') or 'unknown'} "
                        f"({trust:.1f}) does not meet task requirement ({trust_required:g})."
                    )
        elif name == "task_assign":
            task_id = parsed.get("task_id")
            task = find_task(self.env.state, task_id)
            if task is None:
                return f"Task '{task_id}' not found."
            if task.get("status") not in {"planned", "active"}:
                return (
                    f"Task {task_id} must be planned or active to assign "
                    f"(current: {task.get('status')})."
                )
            employees = parsed.get("employees") or []
            if not employees:
                return "task assign requires --employees."
            known = {
                emp.get("name")
                for emp in self.env.state.get("employees", []) or []
                if isinstance(emp, dict)
            }
            for emp in employees:
                if emp not in known:
                    return f"Employee '{emp}' not found."
        elif name == "task_dispatch":
            task_id = parsed.get("task_id")
            task = find_task(self.env.state, task_id)
            if task is None:
                return f"Task '{task_id}' not found."
            if task.get("status") != "planned":
                return (
                    f"Task {task_id} must be planned to dispatch "
                    f"(current: {task.get('status')})."
                )
            if not task_assignments(task):
                return (
                    "No employees assigned. Use `task assign-all` or "
                    "`task assign --employee-id Emp_1` first."
                )
        elif name == "task_cancel":
            task_id = parsed.get("task_id")
            task = find_task(self.env.state, task_id)
            if task is None:
                return f"Task '{task_id}' not found."
            if task.get("status") not in {"planned", "active"}:
                return (
                    f"Task {task_id} cannot be cancelled "
                    f"(current: {task.get('status')})."
                )
            if not parsed.get("reason"):
                return "task cancel requires --reason."
        elif name == "sim_resume":
            active = [
                t for t in self.env.state.get("accepted_tasks", []) or []
                if isinstance(t, dict) and t.get("status") == "active"
            ]
            if not active:
                return (
                    "No active tasks. Accept and dispatch a task before calling "
                    "sim resume. Use: market browse → task accept → task dispatch "
                    "→ sim resume"
                )
        return None

    def _run_scratchpad(self, parsed: Dict[str, Any]) -> Dict[str, Any]:
        name = parsed.get("name")
        current = self.env.state.get("scratchpad", "") or ""
        if name == "scratchpad_read":
            return {"content": current}
        if name == "scratchpad_write":
            self.env.state["scratchpad"] = str(parsed.get("content", ""))
            return {"ok": True, "content": self.env.state["scratchpad"]}
        if name == "scratchpad_append":
            content = str(parsed.get("content", ""))
            self.env.state["scratchpad"] = f"{current}\n{content}" if current else content
            return {"ok": True, "content": self.env.state["scratchpad"]}
        if name == "scratchpad_clear":
            self.env.state["scratchpad"] = ""
            return {"ok": True}
        return {"ok": False}

    def _observe(self, parsed: Dict[str, Any]) -> Any:
        return observe(self.env.state, parsed)

    def _mutation_payload(
        self,
        parsed: Dict[str, Any],
        before: Dict[str, Any],
        after: Dict[str, Any],
    ) -> Dict[str, Any]:
        name = parsed.get("name")
        task = find_task(after, parsed.get("task_id"))
        if name == "task_accept" and task:
            return {
                "task_id": task.get("task_id"),
                "status": task.get("status"),
                "accepted_at": sim_day_to_iso(task.get("accepted_day", after.get("sim_day", 0.0))),
                "deadline": sim_day_to_iso(task.get("deadline_day")),
                "replacement_task_id": self._replacement_task_id(before, after),
            }
        if name == "task_assign" and task:
            assigned = task_assignments(task)
            return {
                "task_id": task.get("task_id"),
                "status": task.get("status"),
                "newly_assigned": list(parsed.get("employees", []) or []),
                "total_assigned": assigned,
            }
        if name == "task_dispatch" and task:
            assigned = task_assignments(task)
            return {
                "task_id": task.get("task_id"),
                "status": task.get("status"),
                "assignment_count": len(assigned),
                "assigned_employees": assigned,
            }
        if name == "task_cancel" and task:
            return {
                "task_id": task.get("task_id"),
                "status": task.get("status"),
                "reason": parsed.get("reason", ""),
                "bankrupt": bool(after.get("bankrupt")),
            }
        if name == "sim_resume":
            return self._resume_payload(before, after)
        return {"ok": True}

    def _resume_payload(self, before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
        events = after.get("last_events", [])
        if not isinstance(events, list):
            events = []
        balance_delta = int(float(after.get("funds_cents", 0) or 0) - float(before.get("funds_cents", 0) or 0))
        return {
            "ok": True,
            "old_sim_time": sim_day_to_iso(before.get("sim_day", 0.0)),
            "new_sim_time": sim_day_to_iso(after.get("sim_day", 0.0)),
            "checkpoint_event_type": self._checkpoint_event_type(events, after),
            "events_processed": len(events),
            "payrolls_applied": self._payrolls_between(before, after),
            "balance_delta": balance_delta,
            "wake_events": deepcopy(events),
            "bankrupt": bool(after.get("bankrupt")),
            "horizon_reached": bool(after.get("horizon_reached")),
            "terminal_reason": after.get("terminal_reason") if after.get("terminal_reason") != "none" else None,
        }

    @staticmethod
    def _checkpoint_event_type(events: list, state: Dict[str, Any]) -> str | None:
        if events and isinstance(events[-1], dict):
            return events[-1].get("type")
        if state.get("bankrupt"):
            return "bankruptcy"
        if state.get("horizon_reached"):
            return "horizon_end"
        return None

    @staticmethod
    def _payrolls_between(before: Dict[str, Any], after: Dict[str, Any]) -> int:
        old = float(before.get("sim_day", 0.0) or 0.0)
        new = float(after.get("sim_day", old) or old)
        old_dt = START_TIME + timedelta(days=old)
        new_dt = START_TIME + timedelta(days=new)
        cursor = old_dt.replace(day=1, hour=9, minute=0, second=0, microsecond=0)
        count = 0
        while cursor <= new_dt:
            boundary = first_business_of_month(cursor)
            if old_dt < boundary <= new_dt:
                count += 1
            cursor = next_month(cursor)
        return count

    @staticmethod
    def _replacement_task_id(before: Dict[str, Any], after: Dict[str, Any]) -> str | None:
        before_ids = {
            t.get("task_id")
            for t in before.get("market_tasks", []) or []
            if isinstance(t, dict)
        }
        for task in after.get("market_tasks", []) or []:
            if isinstance(task, dict) and task.get("task_id") not in before_ids:
                return task.get("task_id")
        return None

__all__ = [
    "YCBenchCommandExecutor",
    "parse_cli_command",
    "snapshot_for_prompt",
    "sim_day_to_iso",
]
