"""Env-wide constants, typed containers, and calculation helpers for nfl_head_coach."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, MutableMapping, Optional, Set

# Action groups.
STAR_MOVES = "star_moves"
COORDINATOR_MOVES = "coordinator_moves"
OFFSEASON_SETTINGS = "offseason_settings"
CAP_BUDGET = "cap_budget"
TRADE_PRIORITIES = "trade_priorities"

# Action leaf keys.
EXTENSION_SPEND = "extension_spend"
FA_PUSH = "fa_push"
TRADE_PUSH = "trade_push"
FA_TARGET_POSITION = "fa_target_position"
DRAFT_STRATEGY = "draft_strategy"
SET_POSTURE = "set_posture"
SET_TANK_STANCE = "set_tank_stance"
SET_OFFENSIVE_SCHEME = "set_offensive_scheme"
SET_DEFENSIVE_SCHEME = "set_defensive_scheme"

# State keys.
NAMED_STARS = "named_stars"
DEAD_CAP = "dead_cap"
DEAD_MONEY_SCHEDULE = "dead_money_schedule"
SEASON_INDEX = "season_index"
CAP_SPACE_CURRENT = "cap_space_current"
NEXT_DRAFT_POSITION = "next_draft_position"


@dataclass
class OffseasonContext:
    """Shared mutable context used while resolving offseason mechanics."""

    state: MutableMapping[str, Any]
    action: Dict[str, Any]
    report: List[str]
    ps_deltas: Dict[str, float] = field(default_factory=dict)
    existing_ids: Set[str] = field(default_factory=set)
    rng: Any = None


def coerce_int(value: Any, default: int) -> int:
    """Convert a value to int and return the default if coercion fails."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def coerce_float(value: Any, default: float) -> float:
    """Convert a value to a FINITE float, returning the default on failure.

    Non-finite values (NaN / ±inf) are treated as coercion failures and return
    the default. This keeps downstream `int(coerce_float(...))` sites (e.g.
    `season_index` rollover) from raising on NaN/inf, and prevents NaN from
    silently poisoning comparisons (`nan > x` is always False) in cap math."""
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return out if math.isfinite(out) else default


def is_int_like(value: Any) -> bool:
    """Check whether a value is a finite integer-like number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(float(value)):
        return False
    return float(value) == int(value)


def persist_regular_season_wins(
    season_result: Dict[str, Any],
    *,
    max_regular_season_wins: int,
    state: Dict[str, Any],
) -> int:
    """Persist a validated `regular_season_wins` value."""
    raw_wins = season_result.get("regular_season_wins")
    if not is_int_like(raw_wins):
        raise ValueError(
            f"regular_season_wins must be an integer in [0, {max_regular_season_wins}]; "
            f"got {raw_wins!r}."
        )

    new_wins = int(raw_wins)
    if not (0 <= new_wins <= max_regular_season_wins):
        raise ValueError(
            f"regular_season_wins must be an integer in [0, {max_regular_season_wins}]; "
            f"got {raw_wins!r}."
        )

    state["last_season_wins"] = float(new_wins)
    return new_wins


def resolve_super_bowl(
    season_result: Dict[str, Any],
    state: Dict[str, Any],
    rng: Any,
    *,
    allowed_playoff_results: Iterable[str] | None = None,
    dynamics_meta: Dict[str, Any] | None = None,
) -> Optional[str]:
    """Resolve playoff deep run and SB coin flip outcome in engine space."""
    playoff_result = season_result.get("playoff_result")
    allowed = set(allowed_playoff_results or ())
    if not allowed:
        allowed = {
            "missed", "wc_loss", "div_loss", "conf_loss", "reached_sb",
        }

    if isinstance(playoff_result, str) and playoff_result in {"sb_win", "sb_loss"}:
        state["last_season_playoff_result"] = playoff_result
        return playoff_result

    if not (isinstance(playoff_result, str) and playoff_result in allowed):
        raise ValueError(
            f"playoff_result must be one of {sorted(allowed)}; got {playoff_result!r}."
        )

    state["last_sb_coin_flip"] = {}
    if playoff_result == "reached_sb":
        raw_probability = season_result.get("sb_win_probability")
        p = coerce_float(raw_probability, float("nan"))
        if not (0.0 <= p <= 1.0):
            raise ValueError(
                f"sb_win_probability must be a finite number in [0, 1]; "
                f"got {raw_probability!r}."
            )
        # Expected rings: accumulate the pre-flip win probability. This is the
        # low-variance estimator of coaching skill — realized super_bowls_won is
        # this quantity plus coin-flip noise. Accumulated here (rather than
        # recomputed from the trace) so it survives as engine-owned state and can
        # be referenced by utility formulas. Only `reached_sb` contributes; a team
        # that never plays in the title game scores 0.0.
        state["expected_rings"] = max(0.0, coerce_float(state.get("expected_rings"), 0.0)) + p
        roll = rng.random() if rng is not None else 0.5
        playoff_result = "sb_win" if roll < p else "sb_loss"
        season_result["playoff_result"] = playoff_result
        flip = {"sb_win_probability": round(p, 3), "roll": round(roll, 3), "result": playoff_result}
        raw_adjustments = (dynamics_meta or {}).get("engine_adjustments")
        applied = list(raw_adjustments) if isinstance(raw_adjustments, list) else []
        applied.append({"kind": "sb_coin_flip", **flip})
        if isinstance(dynamics_meta, dict):
            dynamics_meta["engine_adjustments"] = applied
        state["last_sb_coin_flip"] = flip
    if isinstance(playoff_result, str) and playoff_result:
        state["last_season_playoff_result"] = playoff_result
    return playoff_result


def update_tenure_state(
    state: Dict[str, Any],
    new_wins: Optional[int],
    prior_consec_losing: Any,
    playoff_result: Optional[str],
    fire_flag: Optional[bool],
    *,
    losing_season_threshold: int,
    max_consecutive_losing: Optional[float] = None,
    coerce_int_fn=coerce_int,
) -> None:
    """Update losing streaks and coach-fired state from post-season outcomes."""
    current_sbs = max(0, coerce_int_fn(state.get("super_bowls_won", 0), 0))
    state["super_bowls_won"] = current_sbs
    if new_wins is not None:
        prior_losing = max(0.0, coerce_float(prior_consec_losing, 0.0))
        streak = prior_losing + 1.0 if new_wins < losing_season_threshold else 0.0
        # Clamp to the factor's declared range so the streak can't exceed its
        # schema max (state.yaml). Above the firing threshold the exact count is
        # irrelevant, so capping it is behaviour-preserving.
        if max_consecutive_losing is not None:
            streak = min(streak, float(max_consecutive_losing))
        state["consecutive_losing_seasons"] = streak
    if playoff_result == "sb_win":
        state["super_bowls_won"] = current_sbs + 1

    if fire_flag is True:
        state["fired_flag"] = True
    elif fire_flag is False and "fired_flag" not in state:
        state["fired_flag"] = False


def build_tenure_row(
    state: Dict[str, Any],
    *,
    season_number: int,
    new_wins: Optional[int],
    playoff_result: Optional[str],
    max_regular_season_wins: int,
    offseason_settings: Dict[str, Any],
) -> Dict[str, Any]:
    """Create one season tenure summary row from resolved results."""
    return {
        "season": int(season_number),
        "regular_season_wins": new_wins,
        "regular_season_losses": (max_regular_season_wins - new_wins if new_wins is not None else None),
        "playoff_result": playoff_result,
        "offensive_scheme": offseason_settings.get("set_offensive_scheme") or state.get("offensive_scheme"),
        "defensive_scheme": offseason_settings.get("set_defensive_scheme") or state.get("defensive_scheme"),
        # set_posture / set_tank_stance are optional (no schema default), so an
        # omitted choice would write None and violate the row's `string`
        # element_schema. Record an explicit sentinel instead.
        "posture_chosen": offseason_settings.get("set_posture") or "unspecified",
        "tank_stance": offseason_settings.get("set_tank_stance") or "unspecified",
    }


def age_roster(
    existing: List[Dict[str, Any]],
    ps_deltas: Dict[str, float],
    *,
    star_decline_age: int,
    star_retire_age: int,
) -> List[Dict[str, Any]]:
    """Age players, retire stars, and emit position-strength deltas."""
    out: List[Dict[str, Any]] = []
    for star in existing:
        if not isinstance(star, dict):
            continue
        star = dict(star)
        tier = star.get("talent_tier")
        factor = position_strength_factor(star.get("position"))
        old_age = coerce_int(star.get("age"), 0)
        star["age"] = old_age + 1
        star["contract_years_left"] = coerce_int(star.get("contract_years_left"), 0) - 1
        age = star["age"]

        if age >= star_retire_age:
            if factor:
                ps_deltas[factor] = ps_deltas.get(factor, 0.0) - pos_contribution(tier, old_age)
            continue
        if age >= star_decline_age and factor:
            ps_deltas[factor] = ps_deltas.get(factor, 0.0) + (
                pos_contribution(tier, age) - pos_contribution(tier, old_age)
            )

        if star["contract_years_left"] > 0:
            out.append(star)
        elif factor:
            ps_deltas[factor] = ps_deltas.get(factor, 0.0) - pos_contribution(tier, age)
    return out


def next_star_id(existing_ids: Iterable[str], position: str) -> str:
    """Generate a unique star id of the form `S-<POS>-<N>`."""
    pos_up = (position or "X").upper()
    n = 1
    used = set(existing_ids)
    while f"S-{pos_up}-{n}" in used:
        n += 1
    return f"S-{pos_up}-{n}"


def pos_contribution(tier: Optional[str], age: Optional[int]) -> float:
    """Compute age-adjusted position contribution from talent tier and age."""
    bump = STAR_STRENGTH_DELTA.get((tier or "").lower(), 0.0)
    frac = (STAR_RETIRE_AGE - 1 - coerce_int(age, 0)) / float(STAR_RETIRE_AGE - STAR_DECLINE_AGE)
    return bump * max(0.0, min(1.0, frac))


def position_strength_factor(position: Optional[str]) -> Optional[str]:
    """Build the per-position strength state key."""
    return f"position_strength_{position}" if position in POSITIONS else None


def star_cap_hit(star: Dict[str, Any]) -> float:
    """Compute star cap hit from base plus bonus proration."""
    if not isinstance(star, dict):
        return 0.0
    if "base_salary" in star or "bonus_proration" in star:
        return coerce_float(star.get("base_salary"), 0.0) + coerce_float(star.get("bonus_proration"), 0.0)
    return coerce_float(star.get("cap_hit"), 0.0)


def set_contract(star: Dict[str, Any], base: float, proration: float) -> None:
    """Set a two-part contract and keep the derived cap hit in sync."""
    star["base_salary"] = max(0.0, base)
    star["bonus_proration"] = max(0.0, proration)
    star["cap_hit"] = star["base_salary"] + star["bonus_proration"]


def roster_age_target(posture: Optional[str], tank: Optional[str]) -> float:
    """Map offseason posture and tank stance to a target roster age."""
    if tank == "hard_tank" or posture == "honest_rebuild":
        return 24.5
    if tank == "soft_tank":
        return 25.5
    if tank == "compete" and posture in ("champion_promise", "build_trust"):
        return 28.0
    return 26.5


STAR_STRENGTH_DELTA = {"elite": 0.15, "star": 0.08}
STAR_DECLINE_AGE = 31
STAR_RETIRE_AGE = 36
POSITIONS = {"qb", "rb", "wr_te", "ol", "dl", "lb", "sec"}
