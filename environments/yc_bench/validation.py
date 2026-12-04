"""YC-Bench command-batch validation."""

from __future__ import annotations

from typing import Any

MUTATING_COMMANDS = {
    "task_accept",
    "task_assign",
    "task_dispatch",
    "task_cancel",
    "scratchpad_write",
    "scratchpad_append",
    "scratchpad_clear",
    "sim_resume",
}


def apply_yc_bench_rules(
    action: dict[str, Any],
    step: int,
    state: dict[str, Any],
    active_structural: dict[str, dict],
    errors: list[str],
) -> None:
    """Validate YC command batches beyond generic structural arg checks."""
    commands = action.get("commands")
    if not isinstance(commands, list) or not commands:
        errors.append("YC-Bench actions require a non-empty 'commands' list.")
        return

    mutating = 0
    dispatched_in_batch = False
    for idx, command in enumerate(commands):
        if not isinstance(command, dict):
            errors.append(f"commands[{idx}] must be a dict with a 'name'.")
            continue
        name = command.get("name")
        if not isinstance(name, str) or not name:
            errors.append(f"commands[{idx}] missing string 'name'.")
            continue
        if name in MUTATING_COMMANDS:
            mutating += 1

        if name == "task_assign":
            employees = command.get("employees")
            if not isinstance(employees, list) or not employees:
                errors.append("task_assign requires a non-empty employees list.")
            elif not all(isinstance(emp, str) and emp for emp in employees):
                errors.append("task_assign employees must be non-empty strings.")
        elif name == "market_browse":
            limit = command.get("limit")
            if limit is not None and (not isinstance(limit, int) or limit <= 0):
                errors.append("market_browse.limit must be a positive integer.")
        elif name in {"scratchpad_write", "scratchpad_append"}:
            if not isinstance(command.get("content"), str):
                errors.append(f"{name} requires string content.")
        elif name == "task_dispatch":
            dispatched_in_batch = True
        elif name == "sim_resume":
            active_count = sum(
                1
                for task in state.get("accepted_tasks", [])
                if isinstance(task, dict) and task.get("status") == "active"
            )
            if active_count <= 0 and not dispatched_in_batch:
                errors.append("sim_resume requires an active task or a prior task_dispatch in the same batch.")

    if mutating > 4:
        errors.append("Command batch is too large: use at most 4 mutating commands per step.")
