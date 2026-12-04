"""Salary-cap accounting helpers for nfl_head_coach."""

from __future__ import annotations

from typing import Any, Dict, List

from .common import DEAD_MONEY_SCHEDULE, SEASON_INDEX, coerce_float, coerce_int


class CapAccountingInvariantError(RuntimeError):
    """Raised when deterministic cap accounting produces an illegal book."""


def _cap_space_or_raise(
    raw_cap: float,
    cap_space_safety_floor: float,
    *,
    season: int | None,
    star_cap_total: float,
    dead_cap: float,
) -> float:
    """Return cap space or raise if the safety floor would bind."""
    if raw_cap >= cap_space_safety_floor:
        return raw_cap
    season_label = "reset" if season is None else f"season {season}"
    raise CapAccountingInvariantError(
        "nfl_head_coach cap accounting invariant breached at "
        f"{season_label}: raw cap ${raw_cap:.1f}M is below the "
        f"${cap_space_safety_floor:.1f}M safety floor "
        f"(stars ${star_cap_total:.1f}M + dead ${dead_cap:.1f}M). "
        "Action validation and acquisition blocking should prevent this."
    )


def compute_cap_space(
    *,
    base_league_cap: float,
    roster_floor: float,
    cap_space_safety_floor: float,
    star_cap_total: float,
    dead_cap: float,
) -> float:
    """Compute cap_space_current from normalized cap components."""
    return _cap_space_or_raise(
        base_league_cap - roster_floor - star_cap_total - dead_cap,
        cap_space_safety_floor,
        season=None,
        star_cap_total=star_cap_total,
        dead_cap=dead_cap,
    )


def enforce_offseason_cap_space(
    state: Dict[str, Any],
    current_roster: List[Dict[str, Any]],
    acquisitions: List[Dict[str, Any]],
    report: List[str],
    *,
    base_league_cap: float,
    roster_floor: float,
    cap_space_safety_floor: float,
    star_cap_hit_fn,
) -> List[Dict[str, Any]]:
    """Keep only acquisitions that fit above the cap-space safety floor."""
    next_year = int(coerce_float(state.get(SEASON_INDEX, 0), 0.0)) + 1
    dead_next = sum(
        coerce_float(e.get("amount"), 0.0)
        for e in (state.get(DEAD_MONEY_SCHEDULE) or [])
        if isinstance(e, dict) and coerce_int(e.get(SEASON_INDEX), -1) == next_year
    )
    existing_cap = sum(star_cap_hit_fn(s) for s in current_roster if isinstance(s, dict))
    room = base_league_cap - roster_floor - dead_next - existing_cap - cap_space_safety_floor
    kept: List[Dict[str, Any]] = []
    for star in sorted(acquisitions, key=star_cap_hit_fn, reverse=True):
        hit = star_cap_hit_fn(star)
        if hit <= room:
            kept.append(star)
            room -= hit
        else:
            report.append(
                f"- Signing blocked by cap: {star.get('talent_tier')} "
                f"{star.get('position')} (${hit:.0f}M cap hit)."
            )
    return kept


def roll_dead_cap_and_roster_cap(
    state: Dict[str, Any],
    *,
    base_league_cap: float,
    roster_floor: float,
    cap_space_safety_floor: float,
    star_cap_hit_fn,
) -> None:
    """Roll dead-money ledger and recompute roster-cap space for next season."""
    next_season = int(coerce_float(state.get(SEASON_INDEX, 0), 0.0))
    ledger = [
        e
        for e in (state.get(DEAD_MONEY_SCHEDULE) or [])
        if isinstance(e, dict) and coerce_int(e.get(SEASON_INDEX), -1) >= next_season
    ]
    state[DEAD_MONEY_SCHEDULE] = ledger

    dead_this_year = sum(
        coerce_float(e.get("amount"), 0.0)
        for e in ledger
        if coerce_int(e.get(SEASON_INDEX), -1) == next_season
    )
    state["dead_cap"] = dead_this_year

    star_cap_total = sum(star_cap_hit_fn(s) for s in state.get("named_stars") or [])
    raw_cap = base_league_cap - roster_floor - star_cap_total - dead_this_year
    state["cap_space_current"] = _cap_space_or_raise(
        raw_cap,
        cap_space_safety_floor,
        season=next_season,
        star_cap_total=star_cap_total,
        dead_cap=dead_this_year,
    )
