"""Deterministic YC-Bench simulation-clock helpers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any


START_TIME = datetime(2025, 1, 1, 9, 0, 0, tzinfo=timezone.utc)


def sim_day_to_iso(day: Any) -> str:
    try:
        offset = float(day or 0.0)
    except (TypeError, ValueError):
        offset = 0.0
    return (START_TIME + timedelta(days=offset)).isoformat()


def first_business_of_month(dt: datetime) -> datetime:
    first = dt.replace(day=1, hour=9, minute=0, second=0, microsecond=0)
    while first.weekday() >= 5:
        first = (first + timedelta(days=1)).replace(
            hour=9, minute=0, second=0, microsecond=0
        )
    return first


def next_month(dt: datetime) -> datetime:
    if dt.month == 12:
        return dt.replace(year=dt.year + 1, month=1, day=1)
    return dt.replace(month=dt.month + 1, day=1)


def next_payroll_day_after(day: Any) -> float:
    try:
        sim_dt = START_TIME + timedelta(days=float(day or 0.0))
    except (TypeError, ValueError):
        sim_dt = START_TIME
    boundary = first_business_of_month(
        next_month(sim_dt).replace(hour=9, minute=0, second=0, microsecond=0)
    )
    return round((boundary - START_TIME).total_seconds() / 86400, 4)
