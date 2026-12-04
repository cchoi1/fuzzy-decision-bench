"""Agent-facing prompt fragments for the yc_bench environment."""

from __future__ import annotations

from typing import Any, List


def command_batch_example(env: Any) -> List[str]:
    """Example command objects for the system-prompt command catalog."""
    del env
    return [
        '{"name": "market_browse", "domain": "research", "limit": 50}',
        '{"name": "task_accept", "task_id": "Task-42"}',
        '{"name": "task_assign", "task_id": "Task-42", "employees": ["Emp_1", "Emp_4"]}',
        '{"name": "task_dispatch", "task_id": "Task-42"}',
    ]


def command_batch_checklist(env: Any) -> List[str]:
    """Per-step command-batch checklist lines after the generic one."""
    del env
    return [
        "- Observation commands are useful for canonical YC-Bench parity; include them when you need fresh task, employee, client, finance, or scratchpad information.",
        "- Use `scratchpad_write` or `scratchpad_append` for durable strategy notes after learning from failures, client behavior, or scope changes.",
        "- Do not call `sim_resume` unless at least one active task exists, or the same batch dispatches a task first.",
    ]
