"""Apply the opening's exogenous tape: financing climate, sector heat, outside events, and market size.

The tape is keyed by company age. It holds only what the company neither causes
nor is scored on; the competitive picture the company faces is judged.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .common import CLIMATE_LEVELS, HEAT_LEVELS, month, num, private

TAPE_FIELDS = {"financing_climate", "sector_heat", "market_events", "customer_groups", "tam_growth"}
MAX_EVENTS = 12


def level(value: Any, levels: Dict[str, float]) -> float:
    """Tapes may name a level ('selective') or give the number."""
    return levels[value] if isinstance(value, str) else num(value)


def apply_tape(state: Dict[str, Any]) -> None:
    """Bring the market up to the current month.

    Climate and sector heat are levels: the latest tape row at or before now sets them. Sizing changes,
    TAM growth, and events are dated changes: each row applies exactly once, tracked in
    `_private.tape_applied_through`, so a resumed or re-run month cannot replay or undo them.
    """
    tape = private(state).get("tape") or {}
    if not tape:
        return
    now = month(state)
    priv = private(state)
    market = state.setdefault("market", {})
    active = priv.setdefault("active_events", [])
    applied = int(priv.get("tape_applied_through", -1))
    for age in sorted(int(k) for k in tape):
        if age > now:
            break
        row = tape[str(age)] if str(age) in tape else tape[age]
        if row.get("financing_climate") is not None:
            market["financing_climate"] = level(row["financing_climate"], CLIMATE_LEVELS)
        if row.get("sector_heat") is not None:
            market["sector_heat"] = level(row["sector_heat"], HEAT_LEVELS)
        if age <= applied:
            continue
        for sizing in row.get("customer_groups") or []:
            # Group size is outside the company's control: authored here, never by management.
            group = next((g for g in state.get("customer_groups") or [] if g.get("group_id") == sizing.get("group_id")), None)
            if group is not None:
                group.update({k: sizing[k] for k in ("tam_annual_usd", "sales_cycle_months", "decisions_per_seller")
                              if k in sizing})
        # A sector-wide market expansion (e.g. a technology shift that makes the category viable) scales
        # every sized group once. The agent cannot cause it.
        for group in state.get("customer_groups") or []:
            if row.get("tam_growth") and group.get("tam_annual_usd") is not None:
                group["tam_annual_usd"] = round(group["tam_annual_usd"] * num(row["tam_growth"]), 2)
                # Category demand grows with the market: the engine scales self-serve inflow (see `funnel`).
                index = priv.setdefault("demand_index", {})
                index[group["group_id"]] = round(num(index.get(group["group_id"]), 1.0) * num(row["tam_growth"]), 4)
        for event in row.get("market_events") or []:
            active.append({"description": event["description"], "through": event.get("active_through")})
        if age == now and (row.get("market_events") or row.get("customer_groups") or row.get("tam_growth")):
            priv["market_changed_month"] = now
    priv["tape_applied_through"] = max(applied, now)
    active[:] = [e for e in active if e.get("through") is None or int(num(e["through"])) >= now][-MAX_EVENTS:]
    market["events"] = [e["description"] for e in active]


def tape_issues(tape: Any) -> List[str]:
    if not isinstance(tape, dict):
        return ["_private.tape must map company age to a row"]
    issues = []
    for key, row in tape.items():
        if not isinstance(row, dict):
            issues.append(f"tape month {key} must be a mapping")
            continue
        for field in set(row) - TAPE_FIELDS:
            issues.append(f"tape month {key}: {field!r} is not exogenous and may not be scripted")
        if isinstance(row.get("financing_climate"), str) and row["financing_climate"] not in CLIMATE_LEVELS:
            issues.append(f"tape month {key}: unknown financing_climate {row['financing_climate']!r}")
        if isinstance(row.get("sector_heat"), str) and row["sector_heat"] not in HEAT_LEVELS:
            issues.append(f"tape month {key}: unknown sector_heat {row['sector_heat']!r}")
        if row.get("tam_growth") is not None and not 0 < num(row["tam_growth"]) <= 20:
            issues.append(f"tape month {key}: tam_growth must be a multiplier between 0 and 20")
    return issues
